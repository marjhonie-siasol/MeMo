"""
MeMo Live 3-Stage End-to-End Demo (Powered by Groq or Gemini)
-------------------------------------------------------------
Runs the full MeMo protocol from start to final English answer using
the real prompt builders and dead-end detector from the MeMo repository:
  Stage 1: Executive Model breaks your question into sub-questions
  Stage 2: Executive Model interviews the Memory Model & checks dead ends
  Stage 3: Executive Model synthesizes the final plain-English answer

NO API KEYS ARE STORED IN THIS FILE OR REPOSITORY.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

from evaluation_pipeline.general_eval_prompt_utils import (
    _compute_dead_ends,
    format_LM_final_answer,
    generate_grounding_subquestions,
)

# Built-in sample "Secret Knowledge Base" that ONLY the Memory Model knows.
# The Executive Model NEVER sees this text directly — it must interview the Memory Model!
SAMPLE_SECRET_MEMORY = """
Project Horizon Archive (Internal Memo, 1998):
- In April 1998, Dr. Elena Rostova led an underwater acoustics team at Station Borealis.
- Station Borealis was secretly funded by the Meridian Ocean Foundation.
- During the expedition, Elena's team recorded a strange low-frequency signal nicknamed "Echo-7".
- Her lead engineer, Marcus Vance, resigned two weeks later and moved to Reykjavik.
- Marcus Vance later founded a marine robotics company called DeepCurrent Labs in 2003.
- In 2011, DeepCurrent Labs was acquired by Nordic Marine Systems.
"""


def extract_json_block(text: str) -> dict:
    """Extracts the first JSON object from an LLM response (with fallback if truncated)."""
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    # Fallback: recover "final_answer" cleanly even if "justification" was cut off
    fa_match = re.search(r'"final_answer"\s*:\s*"((?:\\.|[^"\\])*)"', cleaned, re.DOTALL)
    if fa_match:
        try:
            return {"final_answer": json.loads(f'"{fa_match.group(1)}"')}
        except json.JSONDecodeError:
            return {"final_answer": fa_match.group(1).replace("\\n", "\n")}
    return {}


def get_groq_models(api_key: str) -> tuple[str, str]:
    """Queries Groq once to select the Executive (120B) and Memory (smaller) models."""
    url = "https://api.groq.com/openai/v1/models"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }
    exec_model = "openai/gpt-oss-120b"
    mem_model = "qwen/qwen3.8-27b"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode("utf-8"))
            active = [
                m["id"]
                for m in data.get("data", [])
                if not any(x in m["id"].lower() for x in ["whisper", "guard", "vision", "embed", "tts", "orpheus"])
            ]
            if active:
                if "openai/gpt-oss-120b" in active:
                    exec_model = "openai/gpt-oss-120b"
                else:
                    exec_model = active[0]
                for cand in ["qwen/qwen3.8-27b", "openai/gpt-oss-20b", "allam-2-7b"]:
                    if cand in active:
                        mem_model = cand
                        break
                else:
                    mem_model = exec_model
    except Exception:
        pass
    return exec_model, mem_model


def call_groq(prompt: str, api_key: str, model_name: str, system_prompt: str = "", max_tokens: int = 650) -> str:
    """Calls Groq chat completions API with reasoning_effort & 429 rate-limit handling."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    if "gpt-oss" in model_name.lower():
        payload["reasoning_effort"] = "low"

    for attempt in range(1, 5):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode("utf-8"))
                msg = result["choices"][0]["message"]
                return (msg.get("content") or msg.get("reasoning") or "").strip()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8")
            if e.code == 400 and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                continue
            if e.code == 429 and attempt < 4:
                wait_sec = 20
                print(f"  [Notice] Groq free-tier quota reached (429). Waiting {wait_sec}s to continue...")
                time.sleep(wait_sec)
                continue
            raise RuntimeError(f"Groq API Error ({e.code}): {body}")


def call_gemini(prompt: str, api_key: str, system_prompt: str = "") -> str:
    """Calls Gemini API with automatic retry on 503 traffic spikes."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={api_key}"
    full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
    payload = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result["candidates"][0]["content"]["parts"][0]["text"].strip()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8")
            if e.code == 503 and attempt < 3:
                wait = attempt * 2
                print(f"  [Notice] Gemini busy (503). Retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise RuntimeError(f"Gemini API Error ({e.code}): {body}")


def main():
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    print("\n" + "=" * 64)
    print("  MeMo: Full 3-Stage Live Pipeline (Ask -> Interview -> Answer)")
    print("=" * 64 + "\n")

    if groq_key:
        exec_model, mem_model = get_groq_models(groq_key)
        ask_exec = lambda prompt, sys_msg="", max_tok=650: call_groq(prompt, groq_key, exec_model, sys_msg, max_tok)
        ask_mem = lambda prompt, sys_msg="", max_tok=180: call_groq(prompt, groq_key, mem_model, sys_msg, max_tok)
        print(f"\033[92m✔ Connected to Groq!\033[0m")
        print(f"  • Executive Model (Boss):   \033[1m{exec_model}\033[0m")
        print(f"  • Memory Model (Specialist): \033[1m{mem_model}\033[0m\n")
    elif gemini_key:
        ask_exec = lambda prompt, sys_msg="", max_tok=650: call_gemini(prompt, gemini_key, sys_msg)
        ask_mem = ask_exec
        print(f"\033[92m✔ Connected to Gemini (gemini-3.8-flash)\033[0m\n")
    else:
        print("\033[91m[!] No API key found in terminal memory.\033[0m")
        print('Set one in PowerShell:  $env:GROQ_API_KEY = "gsk_..."  (or GEMINI_API_KEY)')
        return

    print("Choose how the Memory Model gets its knowledge:")
    print("  [1] General World Knowledge (ask anything — tech, history, movies)")
    print("  [2] Secret Archive Test (ONLY the Memory Model knows this private file;")
    print("      the Executive Model does NOT see the file and must interview Memory!)\n")

    mode = input("Enter [1] or [2] (Default is 1): ").strip()
    use_secret_archive = mode == "2"

    if use_secret_archive:
        default_q = "Which company eventually bought the startup founded by the engineer who resigned from Station Borealis?"
        print("\n\033[96m[Secret File loaded ONLY into Memory Model — hidden from Executive Model!]\033[0m")
        print(f"Sample Question: \"{default_q}\"\n")
        mem_system_prompt = (
            "You are a compact MeMo Memory Model. Answer the single question concisely in 1-2 sentences "
            "using ONLY the memorized facts below. If the answer is not in your memory, reply strictly: "
            "\"I don't know.\"\n\nMEMORIZED FACTS:\n" + SAMPLE_SECRET_MEMORY
        )
    else:
        default_q = "Who is the company that launched the first commercial computer AI or pioneered early computing and is still operating today?"
        print(f"\nDefault Question: \"{default_q}\"\n")
        mem_system_prompt = (
            "You are a compact MeMo Memory Model. Answer the single sub-question concisely and factually "
            "in 1-2 sentences. If you are unsure, reply strictly: \"I don't know.\""
        )

    user_q = input("Press ENTER for sample question, or type your own question: ").strip()
    question = user_q if user_q else default_q

    # ---------------------------------------------------------
    # STAGE 1: EXECUTIVE MODEL BREAKS DOWN THE QUESTION
    # ---------------------------------------------------------
    print(f"\n\033[93m▶ STAGE 1: Executive Model plans sub-questions...\033[0m")
    raw_grounding = ask_exec(generate_grounding_subquestions(question), "", 900)
    parsed_grounding = extract_json_block(raw_grounding)
    grounding_items = parsed_grounding.get("grounding_questions", [])

    if not grounding_items:
        print("  (Fallback: using original question directly)")
        sub_questions = [question]
    else:
        sub_questions = [item["question"] for item in grounding_items if item.get("question")]

    print(f"  Executive Model created {len(sub_questions)} focused sub-questions:")
    for i, sq in enumerate(sub_questions, 1):
        print(f"    {i}. {sq}")

    # ---------------------------------------------------------
    # STAGE 2: EXECUTIVE INTERVIEWS MEMORY MODEL
    # ---------------------------------------------------------
    print(f"\n\033[93m▶ STAGE 2: Executive Model interviews the Memory Model...\033[0m")
    all_sm_responses = []
    conversation_history = []

    for i, sq in enumerate(sub_questions, 1):
        print(f"\n  [Turn {i}] Executive asks: \"{sq}\"")
        sm_answer = ask_mem(sq, mem_system_prompt, 180)
        print(f"  \033[96m↳ Memory replies:\033[0m {sm_answer}")
        qa_pair = {"question": sq, "answer": sm_answer}
        all_sm_responses.append(qa_pair)
        conversation_history.append({"sm_responses": [qa_pair]})

    # Follow-up investigation turn (only if Memory actually gave real clues!)
    has_real_clues = any("i don't know" not in x["answer"].lower() for x in all_sm_responses)
    if has_real_clues:
        qa_summary = "\n".join(f"- Q: {x['question']}\n  A: {x['answer']}" for x in all_sm_responses)
        followup_prompt = (
            f'Original Question: "{question}"\n\n'
            f"Clues gathered so far from Memory Model:\n{qa_summary}\n\n"
            "If specific entity names (people, companies, places) were discovered in the clues above "
            "and you need 1-2 factual follow-up questions directed at the Memory Model using those exact names "
            "to finish answering the Original Question, return JSON: {\"follow_ups\": [\"question 1\", ...]}.\n"
            "Do NOT ask clarification questions to the user. If no follow-up is needed, return {\"follow_ups\": []}."
        )
        followup_items = extract_json_block(ask_exec(followup_prompt, "", 300)).get("follow_ups", [])
        for j, fq in enumerate(followup_items[:2], 1):
            print(f"\n  [Follow-up {j}] Executive digs deeper: \"{fq}\"")
            sm_answer = ask_mem(fq, mem_system_prompt, 180)
            print(f"  \033[96m↳ Memory replies:\033[0m {sm_answer}")
            qa_pair = {"question": fq, "answer": sm_answer}
            all_sm_responses.append(qa_pair)
            conversation_history.append({"sm_responses": [qa_pair]})

    dead_ends = _compute_dead_ends(conversation_history, dead_end_threshold=1)
    if dead_ends:
        print(f"\n  \033[91m[Dead-End Detector]:\033[0m Memory didn't know {len(dead_ends)} sub-question(s).")

    # In strict Secret Archive mode, block general-knowledge guessing if Memory knew nothing
    if use_secret_archive and not any("i don't know" not in x["answer"].lower() for x in all_sm_responses):
        print("\n\033[92m" + "=" * 64)
        print("  FINAL ANSWER (Strict Secret Archive Mode)")
        print("=" * 64 + "\033[0m\n")
        print("  I don't know. (The Secret Archive contains no facts matching your question,")
        print("  and guessing from outside knowledge is disabled in Archive mode.)\n")
        print("=" * 64 + "\n")
        return

    # ---------------------------------------------------------
    # STAGE 3: EXECUTIVE SYNTHESIZES FINAL ENGLISH ANSWER
    # ---------------------------------------------------------
    print(f"\n\033[93m▶ STAGE 3: Executive Model combines clues into final answer...\033[0m")
    final_prompt = format_LM_final_answer(all_sm_responses, question)
    raw_final = ask_exec(final_prompt, "", 650)
    parsed_final = extract_json_block(raw_final)

    final_answer = parsed_final.get("final_answer") or raw_final
    justification = parsed_final.get("justification", "")

    print("\n\033[92m" + "=" * 64)
    print("  FINAL ANSWER")
    print("=" * 64 + "\033[0m\n")
    print(f"  {final_answer}\n")
    if justification:
        print("\033[90m  [Reasoning / Clue Check]: " + justification + "\033[0m\n")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
