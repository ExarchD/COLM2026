"""
annotate.py
────────────────────────────────────────────────────────────────────────────────
Interactive annotation tool. For each sampled latent it shows:
  • GPT's label, category, explanation
  • The sentences that activated it (highlighted)
Then prompts you to enter 1 (correct) or 0 (incorrect).

Progress is saved after every response so you can quit (Ctrl+C) and resume.

Usage:
    python annotate.py               # work through latent_labels_sample100.csv
    python annotate.py --reset       # clear all existing annotations and start over

Outputs:
    ./latent_analysis/latent_labels_sample100.csv   (adds/updates 'correct' column in-place)
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR    = Path("./latent_analysis")
SAMPLE_CSV    = OUTPUT_DIR / "latent_labels_sample100.csv"
SENTENCES_CSV = OUTPUT_DIR / "all_latents_marked_sentences.csv"

MAX_SENTENCES = 20   # max sentences to display per latent

# ──────────────────────────────────────────────────────────────────────────────
# ANSI colours
# ──────────────────────────────────────────────────────────────────────────────
YELLOW = "\033[1;33m"
CYAN   = "\033[1;36m"
GREEN  = "\033[1;32m"
RED    = "\033[1;31m"
DIM    = "\033[2m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def highlight(sentence: str) -> str:
    """Replace *span* with colour-highlighted [span]."""
    return re.sub(r'\*([^*]+)\*', rf'{YELLOW}[\1]{RESET}', sentence)


def clear_screen():
    print("\033[2J\033[H", end="")


def print_header(current: int, total: int, latent_id: int):
    progress = f"{current}/{total}"
    bar_len  = 30
    filled   = int(bar_len * current / total)
    bar      = "█" * filled + "░" * (bar_len - filled)
    print(f"\n{BOLD}  [{bar}] {progress}  —  Latent {latent_id}{RESET}\n")


def print_gpt_hypothesis(row: pd.Series):
    label       = row.get("label", "N/A")
    category    = row.get("category", "N/A")
    confidence  = row.get("confidence", "N/A")
    explanation = row.get("explanation", "N/A")

    try:
        conf_int    = int(confidence)
        conf_colour = GREEN if conf_int >= 6 else (YELLOW if conf_int >= 4 else RED)
    except (ValueError, TypeError):
        conf_colour = RESET

    print(f"  {'─'*60}")
    print(f"  {BOLD}GPT Hypothesis{RESET}")
    print(f"  {'─'*60}")
    print(f"  {BOLD}Label      :{RESET}  {CYAN}{label}{RESET}")
    print(f"  {BOLD}Category   :{RESET}  {category}")
    print(f"  {BOLD}Confidence :{RESET}  {conf_colour}{confidence}/7{RESET}")
    print(f"  {BOLD}Explanation:{RESET}  {explanation}")
    print(f"  {'─'*60}\n")


def print_sentences(latent_id: int, sentences_df: pd.DataFrame):
    rows = (
        sentences_df[sentences_df["latent_id"] == latent_id]
        .sort_values("activation_strength", ascending=False)
        .head(MAX_SENTENCES)
    )

    if rows.empty:
        print(f"  {RED}No sentences found for latent {latent_id}.{RESET}\n")
        return

    total_available = (sentences_df["latent_id"] == latent_id).sum()
    print(f"  {BOLD}Activating sentences{RESET}  {DIM}(top {len(rows)} of {total_available} by activation strength){RESET}")
    print()

    for i, (_, row) in enumerate(rows.iterrows(), 1):
        sentence = row.get("marked_sentence", "")
        strength = row.get("activation_strength", None)
        strength_str = f"{strength:.4f}" if strength is not None else "?"
        print(f"  {DIM}{i:>2}.{RESET} {DIM}[{strength_str}]{RESET}  {highlight(sentence)}")

    print()


def prompt_annotation(current: int, total: int) -> int | None:
    """
    Prompt the user for 1/0. Returns the integer, or None if they want to quit.
    Loops until valid input is given.
    """
    while True:
        try:
            raw = input(f"  {BOLD}Correct? [1=yes / 0=no / q=quit]:{RESET}  ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None

        if raw == "q":
            return None
        if raw in ("1", "0"):
            return int(raw)
        print(f"  {RED}Please enter 1, 0, or q.{RESET}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true",
                        help="Clear all existing annotations and start from the beginning")
    args = parser.parse_args()

    for path in (SAMPLE_CSV, SENTENCES_CSV):
        if not path.exists():
            print(f"{RED}File not found: {path}{RESET}")
            sys.exit(1)

    sample_df    = pd.read_csv(SAMPLE_CSV)
    sentences_df = pd.read_csv(SENTENCES_CSV)

    # Ensure 'correct' column exists
    if "correct" not in sample_df.columns or args.reset:
        sample_df["correct"] = pd.NA

    # Only annotate rows not yet done
    todo = sample_df[sample_df["correct"].isna()].index.tolist()
    total     = len(sample_df)
    n_done    = total - len(todo)

    if not todo:
        print(f"\n{GREEN}✅ All {total} latents already annotated!{RESET}")
        accuracy = sample_df["correct"].mean()
        print(f"   Accuracy: {accuracy:.1%}  ({int(sample_df['correct'].sum())}/{total})\n")
        sys.exit(0)

    print(f"\n{BOLD}Annotation session{RESET}  —  {n_done}/{total} already done, {len(todo)} remaining")
    print(f"{DIM}Press Ctrl+C or type 'q' to save and quit at any time.{RESET}\n")

    for position, idx in enumerate(todo, start=n_done + 1):
        row       = sample_df.loc[idx]
        latent_id = int(row["latent_id"])

        clear_screen()
        print_header(position, total, latent_id)
        print_gpt_hypothesis(row)
        print_sentences(latent_id, sentences_df)

        answer = prompt_annotation(position, total)

        if answer is None:
            print(f"\n{YELLOW}⏸  Saving progress and quitting…{RESET}")
            break

        sample_df.at[idx, "correct"] = answer
        sample_df.to_csv(SAMPLE_CSV, index=False)

        verdict = f"{GREEN}✓ Correct{RESET}" if answer == 1 else f"{RED}✗ Incorrect{RESET}"
        print(f"  {verdict}  —  saved.\n")

    # Summary
    annotated = sample_df["correct"].notna()
    n_annotated = annotated.sum()
    if n_annotated > 0:
        accuracy = sample_df.loc[annotated, "correct"].mean()
        print(f"\n{BOLD}Session summary:{RESET}  {n_annotated}/{total} annotated  |  "
              f"Accuracy so far: {GREEN}{accuracy:.1%}{RESET}\n")


if __name__ == "__main__":
    main()