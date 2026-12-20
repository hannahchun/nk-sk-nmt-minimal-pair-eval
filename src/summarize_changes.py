"""
Summarize how the LLM changed each NK sentence, per prompt mode and per textbook.
 
For every pair (NK source, SK output) the script puts the pair in one of three groups:
  unchanged : the output is exactly the source
  spacing only : the output differs from the source, but is identical once all spaces are removed (e.g. 할수 있는것 -> 할 수 있는 것)
  other change : anything else: spelling, vocabulary, endings
 
It also reports rho (SequenceMatcher similarity) averaged over the changed pairs,
and how often the zero-shot and few-shot outputs are identical.
"""

import json
import re
import statistics
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

RUN_TAG = "full1"  # must match RUN_TAG in generate_SK.py
MODES = ["zero_shot", "few_shot"]
DATA_DIR = Path("../output/generated_data")

def load(mode):
    """Read every per-textbook output file of one prompt mode."""
    rows = []
    for path in sorted(DATA_DIR.glob(f"raw_{mode}_*_{RUN_TAG}.jsonl")):
        with open(path, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows

def no_spaces(text):
    """Remove all whitespace, so two strings that differ only in spacing become equal."""
    return re.sub(r"\s+", "", text)

def change_type(source, output):
    """Which of the three groups a pair belongs to."""
    if output == source:
        return "unchanged"
    if no_spaces(output) == no_spaces(source):
        return "spacing only"
    return "other change"

def rho(source, output):
    """Character similarity in [0, 1]"""
    return SequenceMatcher(None, source, output, autojunk=False).ratio()

def main():
    data = {mode: load(mode) for mode in MODES}
 
    for mode, rows in data.items():
        print(f"\n=== {mode}: {len(rows)} sentences")
        print(f"{'textbook':24s} {'n':>5s} {'failed':>6s} {'unchanged':>10s} {'spacing':>8s} "
              f"{'other':>7s} {'rho mean':>9s} {'rho min':>8s}")
 
        # group the records by textbook, keeping the order in which textbooks appear
        by_book = defaultdict(list)
        for r in rows:
            by_book[r["textbook"]].append(r)
 
        for book, records in by_book.items():
            # failed conversions are counted but left out of the percentages
            ok = [r for r in records if r["output"]]
            failed = len(records) - len(ok)

            # what changed in each sentence
            counts = Counter(change_type(r["source"], r["output"]) for r in ok)
            pct = {k: counts[k] / len(ok) for k in ["unchanged", "spacing only", "other change"]}
 
            # rho over changed pairs only, as in the filtering step (unchanged pairs would all be 1.0)
            rhos = [rho(r["source"], r["output"]) for r in ok if r["output"] != r["source"]]
 
            print(f"{book:24s} {len(records):5d} {failed:6d} {pct['unchanged']:10.1%} "
                  f"{pct['spacing only']:8.1%} {pct['other change']:7.1%} "
                  f"{statistics.mean(rhos):9.3f} {min(rhos):8.3f}")
 
        # list the failed sentences so they can be dropped or rerun
        for r in rows:
            if not r["output"]:
                print(f"  failed: {r['textbook']} line {r['line']}: {r['source']}")
 
    # agreement between the two prompts: same sentence (textbook + line), identical output
    if all(data.get(m) for m in MODES):
        outputs = {mode: {(r["textbook"], r["line"]): r["output"] for r in rows} for mode, rows in data.items()}
        a, b = MODES
        shared = outputs[a].keys() & outputs[b].keys()
        same = sum(outputs[a][k] == outputs[b][k] for k in shared)
        print(f"\nidentical outputs, {a} vs {b}: {same}/{len(shared)} = {same / len(shared):.1%}")
 
if __name__ == "__main__":
    main()