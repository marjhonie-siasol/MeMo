"""
MeMo vs. Standard RAG: Side-by-Side Arena
----------------------------------------
Compares Standard RAG (BM25 Top-3 chunk retrieval + 1-shot LLM) against
MeMo (Executive LLM interviewing a Memory Model across turns).

Supports TWO modes:
  [A] Built-in 16-Document Archive (quick synthetic mystery test)
  [B] Real 42-Page PDF Paper: Searle (1980) "Minds, brains, and programs"
      - RAG indexes ALL 42 pages (~400 overlapping chunks) and pulls Top-3.
      - MeMo queries a compiled Memory Digest (like MeMo's Step 1) across turns.

NO API KEYS ARE STORED IN THIS FILE.
"""

import argparse
import math
import os
import re
import time
from collections import Counter

from evaluation_pipeline.general_eval_prompt_utils import (
    _compute_dead_ends,
    format_LM_final_answer,
    generate_grounding_subquestions,
)
from live_memo import (
    call_gemini,
    call_groq,
    extract_json_block,
    get_groq_models,
)

# 16-document archive with real facts + realistic decoy/noise documents
ARCHIVE_DOCS = [
    {
        "id": "Doc 01",
        "text": "Station Borealis Annual Report (1998): Dr. Elena Rostova led the Arctic underwater acoustics team at Station Borealis, funded by the Meridian Ocean Foundation.",
    },
    {
        "id": "Doc 02",
        "text": "Station Borealis Equipment Invoice #INV-4920-B (May 1998): Purchased 4 hydrophone arrays from SubSea Instruments for an exact total of $47,912.35.",
    },
    {
        "id": "Doc 03",
        "text": "Station Polaris Field Log (1999): Dr. Julian Vance (no relation to Borealis staff) led thermal vent mapping near Oslo for the Northern Sea Trust.",
    },
    {
        "id": "Doc 04",
        "text": "Project Horizon Signal Memo (April 1998): Dr. Rostova's team at Station Borealis recorded an anomalous 14 Hz underwater signal nicknamed 'Echo-7'.",
    },
    {
        "id": "Doc 05",
        "text": "Station Borealis HR Notice (May 1998): Lead acoustics engineer Marcus Vance resigned two weeks after the Echo-7 recording and relocated to Reykjavik.",
    },
    {
        "id": "Doc 06",
        "text": "Station Australis Budget Summary (2001): Antarctic ice-shelf monitoring costs reached $1,840,000, managed by Director Hannah Sato.",
    },
    {
        "id": "Doc 07",
        "text": "Arctic Marine Registry (2003): Former Station Polaris diver Julian Vance opened a coastal salvage depot in Bergen, Norway.",
    },
    {
        "id": "Doc 08",
        "text": "Icelandic Tech Startup Directory (2003): After settling in Iceland, Marcus Vance founded an autonomous marine robotics firm named DeepCurrent Labs.",
    },
    {
        "id": "Doc 09",
        "text": "Meridian Ocean Foundation Grant Ledger (2004): Awarded $320,000 to University of Tromso for kelp-forest sonar imaging.",
    },
    {
        "id": "Doc 10",
        "text": "Nordic Marine Systems Press Release (2009): Nordic Marine Systems expanded its Oslo shipyard and acquired Arctic Sonar Ltd. for $12 million.",
    },
    {
        "id": "Doc 11",
        "text": "Nordic Marine Systems Annual Filing (2011): Completed the acquisition of autonomous robotics maker DeepCurrent Labs; deal price remains undisclosed.",
    },
    {
        "id": "Doc 12",
        "text": "Echo-7 Follow-Up Study (2014): Re-analysis of the 1998 Station Borealis acoustic tapes suggested Echo-7 came from calving sub-glacial icebergs.",
    },
    {
        "id": "Doc 13",
        "text": "SubSea Instruments Catalog (2015): Updated hydrophone array Model H-9 replaced the legacy 1998 units used at Arctic stations.",
    },
    {
        "id": "Doc 14",
        "text": "Nordic Marine Systems Safety Audit (2018): Zero hull incidents reported across 14 autonomous vessels operating in the North Atlantic.",
    },
    {
        "id": "Doc 15",
        "text": "Oslo Maritime Symposium Notes (2020): Keynote speaker Dr. Elena Rostova reviewed two decades of Meridian Ocean Foundation expeditions.",
    },
    {
        "id": "Doc 16",
        "text": "Reykjavik Robotics Review (2022): Highlighted the legacy of early 2000s marine startups, noting DeepCurrent Labs' early autonomous glider patents.",
    },
]

PDF_TEXT_PATH = os.path.join("papers", "minds-brains-and-programs.txt")
PDF_DIGEST_PATH = os.path.join("papers", "minds-brains-and-programs_memo_digest.txt")


def load_pdf_chunks(chunk_words: int = 160, overlap: int = 30) -> list[dict]:
    """Splits the extracted 42-page PDF text into overlapping chunks tagged by page."""
    with open(PDF_TEXT_PATH, "r", encoding="utf-8") as f:
        raw = f.read()

    page_blocks = re.split(r"=== PAGE (\d+) ===", raw)
    chunks = []
    # page_blocks is ['', '1', text1, '2', text2, ...]
    for i in range(1, len(page_blocks), 2):
        page_num = page_blocks[i]
        words = page_blocks[i + 1].split()
        if not words:
            continue
        step = max(chunk_words - overlap, 50)
        part = 1
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + chunk_words])
            chunks.append({"id": f"Page {page_num} (Chunk {part})", "text": piece})
            part += 1
            if start + chunk_words >= len(words):
                break
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_retrieve(query: str, docs: list[dict], top_k: int = 3) -> list[tuple[dict, float]]:
    """Pure-Python BM25 keyword retriever simulating standard chunk-based RAG."""
    tokenized_docs = [tokenize(d["text"]) for d in docs]
    N = len(docs)
    avgdl = sum(len(td) for td in tokenized_docs) / max(N, 1)
    df = Counter()
    for td in tokenized_docs:
        for term in set(td):
            df[term] += 1

    k1, b = 1.5, 0.75
    q_terms = tokenize(query)
    scored = []
    for doc, td in zip(docs, tokenized_docs):
        tf = Counter(td)
        dl = len(td)
        score = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            idf = math.log((N - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            freq = tf[term]
            score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / avgdl))
        scored.append((doc, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def run_rag(
    question: str, docs: list[dict], ask_exec, allow_general: bool = False
) -> tuple[str, float, list[tuple[dict, float]]]:
    """Side A: Standard Top-3 BM25 RAG + single-shot LLM call."""
    t0 = time.time()
    hits = bm25_retrieve(question, docs, top_k=3)
    context_block = "\n\n".join(f"[{d['id']}] {d['text']}" for d, _ in hits)

    if allow_general:
        rule_line = (
            "Use the retrieved document chunks below first and cite their source ID(s). "
            "If the chunks do not contain the answer, clearly state '[General Knowledge]' "
            "and answer using your general knowledge."
        )
    else:
        rule_line = (
            "Answer using ONLY the retrieved document chunks below. "
            "If the retrieved chunks do not contain enough information to answer, reply strictly: \"I don't know.\""
        )

    rag_prompt = (
        f"You are a helpful assistant. {rule_line}\n\n"
        f"Retrieved Chunks:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely and cite which source ID(s) you used if applicable:"
    )
    answer = ask_exec(rag_prompt, "", 450)
    return answer, time.time() - t0, hits


def run_memo_structured(
    question: str, memo_knowledge_text: str, ask_exec, ask_mem, allow_general: bool = False
) -> dict:
    """Side B: MeMo 3-Stage protocol returning structured trace + answer for CLI or API."""
    t0 = time.time()
    mem_system = (
        "You are a compact MeMo Memory Model. Answer the single sub-question concisely in 1-2 sentences "
        "using ONLY your memorized knowledge below. If the answer is not in your memory, reply strictly: "
        "\"I don't know.\"\n\nMEMORIZED KNOWLEDGE:\n" + memo_knowledge_text
    )

    raw_grounding = ask_exec(generate_grounding_subquestions(question), "", 850)
    items = extract_json_block(raw_grounding).get("grounding_questions", [])
    sub_questions = [x["question"] for x in items if x.get("question")] or [question]

    turns = []
    all_sm_responses = []
    conversation_history = []
    for i, sq in enumerate(sub_questions[:3], 1):
        ans = ask_mem(sq, mem_system, 160)
        turns.append({"label": f"Turn {i}", "question": sq, "answer": ans, "is_followup": False})
        qa = {"question": sq, "answer": ans}
        all_sm_responses.append(qa)
        conversation_history.append({"sm_responses": [qa]})

    if any("i don't know" not in x["answer"].lower() for x in all_sm_responses):
        qa_summary = "\n".join(f"- Q: {x['question']}\n  A: {x['answer']}" for x in all_sm_responses)
        followup_prompt = (
            f'Original Question: "{question}"\n\n'
            f"Clues gathered so far:\n{qa_summary}\n\n"
            "If you discovered new entity names (people, companies, places) and need 1-2 factual follow-up "
            "questions for the Memory Model using those exact names to finish answering, return JSON: "
            '{"follow_ups": ["question 1", ...]}. Do NOT ask user-clarification questions. '
            'Otherwise return {"follow_ups": []}.'
        )
        follow_ups = extract_json_block(ask_exec(followup_prompt, "", 250)).get("follow_ups", [])
        for j, fq in enumerate(follow_ups[:2], 1):
            ans = ask_mem(fq, mem_system, 160)
            turns.append({"label": f"Follow-up {j}", "question": fq, "answer": ans, "is_followup": True})
            qa = {"question": fq, "answer": ans}
            all_sm_responses.append(qa)
            conversation_history.append({"sm_responses": [qa]})

    dead_ends = _compute_dead_ends(conversation_history, dead_end_threshold=1)
    has_memory_facts = any("i don't know" not in x["answer"].lower() for x in all_sm_responses)

    if not has_memory_facts and not allow_general:
        return {
            "answer": "I don't know. (No relevant facts found in Memory Model.)",
            "elapsed": time.time() - t0,
            "sub_questions": sub_questions,
            "turns": turns,
            "dead_ends": len(dead_ends),
            "justification": "Memory Model returned 'I don't know' for all sub-questions; outside guessing is disabled in Paper-Only mode.",
            "used_general_knowledge": False,
        }

    raw_final = ask_exec(format_LM_final_answer(all_sm_responses, question), "", 600)
    parsed = extract_json_block(raw_final)
    final_ans = parsed.get("final_answer") or raw_final
    return {
        "answer": final_ans,
        "elapsed": time.time() - t0,
        "sub_questions": sub_questions,
        "turns": turns,
        "dead_ends": len(dead_ends),
        "justification": parsed.get("justification", ""),
        "used_general_knowledge": not has_memory_facts and allow_general,
    }


def run_memo(question: str, memo_knowledge_text: str, ask_exec, ask_mem) -> tuple[str, float, list[str]]:
    """Side B CLI wrapper returning formatted trace lines."""
    res = run_memo_structured(question, memo_knowledge_text, ask_exec, ask_mem, allow_general=False)
    trace = [f"Stage 1 sub-questions ({len(res['sub_questions'])}): " + " | ".join(res["sub_questions"])]
    for t in res["turns"]:
        pad = "         " if not t["is_followup"] else "              "
        trace.append(f"{t['label']} Q: {t['question']}\n{pad}A: {t['answer']}")
    return res["answer"], res["elapsed"], trace


def print_rag_run(question: str, docs: list[dict], ask_exec) -> None:
    print("\n\033[93m" + "-" * 68)
    print(f"  STANDARD RAG (BM25 Top-3 out of {len(docs)} chunks -> 1-Shot Answer)")
    print("-" * 68 + "\033[0m")
    rag_ans, rag_sec, hits = run_rag(question, docs, ask_exec)
    print("Retrieved Chunks Sent to LLM:")
    for doc, score in hits:
        preview = doc["text"][:160].replace("\n", " ")
        print(f"  • {doc['id']} (score={score:.2f}): {preview}...")
    print(f"\n\033[96mRAG Answer ({rag_sec:.2f}s):\033[0m\n  {rag_ans}\n")


def print_memo_run(question: str, memo_knowledge: str, ask_exec, ask_mem) -> None:
    print("\n\033[93m" + "-" * 68)
    print("  MeMo (Executive Interviews Memory Model Across Turns)")
    print("-" * 68 + "\033[0m")
    memo_ans, memo_sec, trace = run_memo(question, memo_knowledge, ask_exec, ask_mem)
    for line in trace:
        print(f"  {line}")
    print(f"\n\033[92mMeMo Answer ({memo_sec:.2f}s):\033[0m\n  {memo_ans}\n")


def main():
    parser = argparse.ArgumentParser(description="Run Standard RAG, MeMo, or both side-by-side.")
    parser.add_argument(
        "--mode",
        choices=["both", "rag", "memo"],
        default="both",
        help="Run 'rag' only, 'memo' only, or 'both' side-by-side.",
    )
    args = parser.parse_args()

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    titles = {
        "both": "SHOWDOWN: Standard RAG vs. MeMo",
        "rag": "STANDALONE TERMINAL: Standard RAG Only",
        "memo": "STANDALONE TERMINAL: MeMo Only",
    }
    print("\n" + "=" * 68)
    print(f"  {titles[args.mode]}")
    print("=" * 68 + "\n")

    if groq_key:
        exec_model, mem_model = get_groq_models(groq_key)
        ask_exec = lambda p, s="", mt=500: call_groq(p, groq_key, exec_model, s, mt)
        ask_mem = lambda p, s="", mt=160: call_groq(p, groq_key, mem_model, s, mt)
        if args.mode == "rag":
            print(f"\033[92m✔ Connected to Groq\033[0m (RAG Answerer: {exec_model})\n")
        else:
            print(f"\033[92m✔ Connected to Groq\033[0m (Boss: {exec_model} | Memory: {mem_model})\n")
    elif gemini_key:
        ask_exec = lambda p, s="", mt=500: call_gemini(p, gemini_key, s)
        ask_mem = ask_exec
        print("\033[92m✔ Connected to Gemini\033[0m\n")
    else:
        print("\033[91m[!] No API key found in this terminal.\033[0m")
        print('Run: $env:GROQ_API_KEY = "gsk_..." in this PowerShell window first.')
        return

    pdf_ready = os.path.exists(PDF_TEXT_PATH) and os.path.exists(PDF_DIGEST_PATH)
    print("Choose which document corpus to load:")
    print("  [1] Built-in 16-Document Archive (Quick mystery & invoice test)")
    if pdf_ready:
        print("  [2] Real 42-Page PDF: Searle (1980) 'Minds, brains, and programs'")
    print()

    corpus_choice = input("Choose corpus [1 or 2] (Default is 2 if PDF ready): ").strip()
    use_pdf = pdf_ready and (corpus_choice != "1")

    if use_pdf:
        docs = load_pdf_chunks()
        with open(PDF_DIGEST_PATH, "r", encoding="utf-8") as f:
            memo_knowledge = f.read()
        print(f"\n\033[96m✔ Loaded Searle (1980) PDF:\033[0m {len(docs)} chunks (42 pages) ready.\n")
        rounds = [
            ("Round 1 (Exact Detail from Page 42 - Where RAG shines)",
             "How much were the membership dues for students at the 1981 Society for Philosophy and Psychology annual meeting?"),
            ("Round 2 (Cross-Page Debate Across Commentators - Where MeMo shines)",
             "Which commentator called Searle's Chinese Room a 'Great Roe', who used the 'clockwork dancing doll' in Coppelia, and how did Searle reply to Wilensky and McCarthy?"),
            ("Round 3 (Missing Fact Trap - Anti-hallucination check)",
             "What did Searle say about OpenAI's GPT-4 and Transformer attention heads in his 1980 paper?"),
        ]
    else:
        docs = ARCHIVE_DOCS
        memo_knowledge = "\n".join(f"- {d['text']}" for d in ARCHIVE_DOCS)
        rounds = [
            ("Round 1 (Exact Detail - Where RAG shines)",
             "What was the exact invoice ID and dollar amount for the hydrophone arrays purchased for Station Borealis in May 1998?"),
            ("Round 2 (3-Hop + Decoy Noise - Where MeMo shines)",
             "Which city did the founder of the robotics company acquired by Nordic Marine Systems in 2011 move to after resigning in 1998?"),
            ("Round 3 (Missing Fact Trap - Anti-hallucination check)",
             "How much money did Nordic Marine Systems pay to acquire DeepCurrent Labs in 2011?"),
        ]

    print("Sample questions you can pick (or type your own anytime):\n")
    for idx, (label, q) in enumerate(rounds, 1):
        print(f"  [{idx}] {label}")
        print(f"      \"{q}\"\n")

    while True:
        raw = input("Enter [1-3], type your own question, or 'exit' to quit: ").strip()
        if raw.lower() in ("exit", "quit", "q"):
            break
        if raw in ("1", "2", "3"):
            question = rounds[int(raw) - 1][1]
        elif raw:
            question = raw
        else:
            question = rounds[1][1]

        print(f"\n\033[1mQuestion:\033[0m \"{question}\"")
        if args.mode in ("both", "rag"):
            print_rag_run(question, docs, ask_exec)
        if args.mode in ("both", "memo"):
            print_memo_run(question, memo_knowledge, ask_exec, ask_mem)
        print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
