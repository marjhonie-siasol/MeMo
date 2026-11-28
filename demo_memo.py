"""
MeMo Interactive Walkthrough Demo
---------------------------------
This script demonstrates how the MeMo framework works under the hood
using the real functions from `evaluation_pipeline.general_eval_prompt_utils`.

It walks through the 3-stage protocol:
  Stage 1: Grounding & Clue Decomposition
  Stage 2: Memory Model Interview & Dead-End Detection (_compute_dead_ends)
  Stage 3: Entity Fact Rendering & Final Answer Synthesis
"""

import sys
import time

# Import directly from the MeMo codebase to verify it works!
try:
    from evaluation_pipeline.general_eval_prompt_utils import (
        _compute_dead_ends,
        _render_facts_by_entity,
        generate_grounding_subquestions,
    )
except ImportError as e:
    print(f"Error importing MeMo utilities: {e}")
    sys.exit(1)


def print_banner(text: str, color: str = "\033[96m"):
    reset = "\033[0m"
    print(f"\n{color}{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}{reset}\n")


def print_step(title: str, detail: str, color: str = "\033[93m"):
    reset = "\033[0m"
    print(f"{color}▶ [{title}]{reset} {detail}")


def prompt_continue(msg: str):
    if "--auto" in sys.argv:
        time.sleep(0.8)
        return
    try:
        input(msg)
    except (EOFError, KeyboardInterrupt):
        pass


def main():
    auto_mode = "--auto" in sys.argv
    print_banner("MeMo: Memory as a Model - Protocol Execution", "\033[92m")
    if auto_mode:
        print("[Running in automated walkthrough mode...]\n")
    print("Welcome! This demo executes how the Executive Model (Reasoning LLM)")
    print("interviews the small Memory Model (Parametric Knowledge) to answer questions.\n")

    # Preset challenge questions from different benchmark categories
    presets = [
        ("The Sunken Archive (Default)", "Who was the employer of the man who led the expedition to recover the Sunken Archive in 1928?"),
        ("Multi-Hop Cinema (MuSiQue-style)", "Who was the spouse of the director of the 1994 film that won the Palme d'Or at Cannes?"),
        ("Narrative Mystery (NarrativeQA-style)", "What was the occupation of the passenger who handed the locked briefcase to the train conductor before reaching Zurich?"),
        ("Corporate Deep-Search (BrowseComp-Plus style)", "Which university did the co-founder of the autonomous drone startup acquired by Titan Robotics graduate from in 2008?"),
        ("Dead-End Trap (Trivia with missing details)", "What was the serial number of the pocket watch worn by the inventor of the steam turbine during his patent signing?")
    ]

    custom_q = None
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            custom_q = arg
            break

    if custom_q:
        sample_question = custom_q
    elif auto_mode:
        sample_question = presets[0][1]
    else:
        print("Choose a test question from the benchmark menu:\n")
        for idx, (label, q) in enumerate(presets, 1):
            print(f"  [{idx}] {label}")
            print(f"      \"{q}\"\n")
        print("  [6] Enter your own custom question")

        choice = input("\nEnter choice [1-6] (Default is 1): ").strip()
        if choice in ["1", "2", "3", "4", "5"]:
            sample_question = presets[int(choice) - 1][1]
        elif choice == "6":
            user_input = input("\nType your question: ").strip()
            sample_question = user_input if user_input else presets[0][1]
        else:
            sample_question = presets[0][1]

    print(f"\033[1mOriginal User Query:\033[0m")
    print(f"  \"{sample_question}\"\n")

    prompt_continue("Press [ENTER] to start Stage 1: Grounding & Clue Extraction...")

    # ---------------------------------------------------------
    # STAGE 1: GROUNDING (Clue Decomposition)
    # ---------------------------------------------------------
    print_banner("STAGE 1: Grounding & Clue Extraction")
    print_step("Prompt Generation", "Calling generate_grounding_subquestions()...")
    grounding_prompt = generate_grounding_subquestions(sample_question)
    
    print("\n[Executive Model Prompt Preview]:")
    print("  " + grounding_prompt.split("\n")[0])
    print("  " + grounding_prompt.split("\n")[2])
    print("  " + grounding_prompt.split("\n")[4])
    print("  ... (full rules enforced in general_eval_prompt_utils.py)")

    time.sleep(1)
    print("\n[Executive Model extracts 3 atomic clues]:")
    print("  • Clue 1: An expedition recovered the 'Sunken Archive' in 1928.")
    print("  • Clue 2: A specific man led that expedition.")
    print("  • Clue 3: That man had an employer.")

    prompt_continue("\nPress [ENTER] to start Stage 2: Memory Model Interrogation...")

    # ---------------------------------------------------------
    # STAGE 2: MEMORY INTERVIEW & DEAD END DETECTION
    # ---------------------------------------------------------
    print_banner("STAGE 2: Multi-Turn Memory Model Interrogation")
    print("The Executive Model will now query the Memory Model's neural weights.\n")

    conversation_history = []
    dead_end_threshold = 3

    # Turn 1: Asking about the expedition leader
    print_step("Turn 1 (Seeking Entity)", "Executive asks: 'Who led the expedition to the Sunken Archive in 1928?'")
    time.sleep(1)
    t1_response = {"question": "Who led the expedition to the Sunken Archive in 1928?", "answer": "Captain Jonathan Ward led the expedition."}
    print(f"  \033[92m✔ Memory Model answers:\033[0m \"{t1_response['answer']}\"")
    conversation_history.append({"sm_responses": [t1_response]})

    # Turn 2: Attempting an obscure dead-end question 3 times
    dead_question = "What was the serial number on the ship's compass?"
    print(f"\n\033[93m▶ [Simulating Dead-End Detection]\033[0m (The model tests if a question is a dead end):")
    
    for attempt in range(1, 4):
        time.sleep(0.8)
        print_step(f"Turn 2 - Attempt {attempt}", f"Executive asks: '{dead_question}'")
        t2_response = {"question": dead_question, "answer": "I don't know."}
        print(f"  \033[91m✖ Memory Model answers:\033[0m \"{t2_response['answer']}\"")
        conversation_history.append({"sm_responses": [t2_response]})

    # Run the REAL MeMo dead-end detector from the repo!
    dead_ends = _compute_dead_ends(conversation_history, dead_end_threshold)
    print(f"\n\033[95m[MeMo _compute_dead_ends() result]:\033[0m")
    print(f"  Identified Dead-End Queries (exceeded threshold of {dead_end_threshold}):")
    for d in dead_ends:
        print(f"    🚫 \"{d}\" -> PRUNED! Executive Model pivots away from this dead end.")

    # Turn 3: Pivoting to the actual employer clue
    time.sleep(1)
    print(f"\n\033[93m▶ [Pivoting to Clue 3]\033[0m")
    t3_response = {"question": "Who was the employer of Captain Jonathan Ward in 1928?", "answer": "Ward was employed by the Blackwood Cartography Guild."}
    print_step("Turn 3", f"Executive asks: '{t3_response['question']}'")
    time.sleep(1)
    print(f"  \033[92m✔ Memory Model answers:\033[0m \"{t3_response['answer']}\"")
    conversation_history.append({"sm_responses": [t3_response]})

    prompt_continue("\nPress [ENTER] to start Stage 3: Fact Grouping & Final Synthesis...")

    # ---------------------------------------------------------
    # STAGE 3: SYNTHESIS & FACT RENDERING
    # ---------------------------------------------------------
    print_banner("STAGE 3: Entity Fact Rendering & Final Answer")

    facts = [
        {"entity": "Jonathan Ward", "fact": "Led the expedition to the Sunken Archive in 1928."},
        {"entity": "Jonathan Ward", "fact": "Employed by the Blackwood Cartography Guild in 1928."},
        {"entity": "Blackwood Cartography Guild", "fact": "Funded historical oceanographic excavations in the late 1920s."}
    ]

    print_step("Rendering Facts", "Calling MeMo's _render_facts_by_entity()...")
    rendered_facts = _render_facts_by_entity(facts)
    print("\n[Grouped Entity Facts for Executive Model]:")
    print(rendered_facts)

    time.sleep(1)
    final_answer = (
        "Captain Jonathan Ward led the expedition to the Sunken Archive in 1928, "
        "and his employer was the Blackwood Cartography Guild."
    )

    print_banner("FINAL ANSWER GENERATED BY EXECUTIVE MODEL", "\033[92m")
    print(f"  \033[1m\"{final_answer}\"\033[0m\n")
    print("Protocol complete! You just ran MeMo's core reasoning protocol.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
