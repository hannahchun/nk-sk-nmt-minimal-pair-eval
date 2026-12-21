"""
Collect the conversions that need a closer look in the first round of human audit, into one CSV:
1. self-corrected: the model wrote two answers ("... Wait — ..."), and generate_SK.py kept the last one
2. no usable output: the conversion failed (output is null)

- The self-corrections are not stored in the .jsonl files
- Since generate_SK.py printed the self-corrections only in the terminal log, 
match each such line back to its record by prompt mode, textbook, and the first 30 characters of the source sentence
- Failed conversions are found directly in the .jsonl files (status != "ok")

Output: ../output/flagged_for_audit_{RUN_TAG}.csv, with the zero-shot and few-shot outputs side by side.
"""

import csv
import json
import re
from pathlib import Path

RUN_TAG = "full1"                        # must match RUN_TAG in generate_SK.py
MODES = ["zero_shot", "few_shot"]
OUTPUT_DIR = Path("../output/generated_data")
LOG_FILE = Path("generate_SK_log.txt")   # the terminal output of generate_SK.py, saved to a file
PREFIX_LEN = 30                          # generate_SK.py prints the first 30 characters of the source

def load_records():
    """All records, keyed by (mode, textbook, line)."""
    records = {}
    for mode in MODES:
        for path in sorted(OUTPUT_DIR.glob(f"raw_{mode}_*_{RUN_TAG}.jsonl")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        records[(mode, r["textbook"], r["line"])] = r
    return records

def read_self_corrections():
    """(mode, textbook, source prefix) for every '2 answers, kept the last' line in the log."""
    found = []
    mode = book = None
    for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
        # a header like "[zero_shot] ArtTextbook1: converting 279 sentences ..." tells which mode and textbook the following lines belong to
        header = re.match(r"\[(\w+)\] (\w+):", line)
        if header:
            mode, book = header.groups()
            continue
        # the line printed when the model gave more than one <sk> answer
        hit = re.match(r"\s+\d+ answers, kept the last \| (.*?) \| reply:", line)
        if hit:
            found.append((mode, book, hit.group(1)))
    return found

def main():
    records = load_records()
    if not records:
        raise SystemExit(f"No raw_*_{RUN_TAG}.jsonl files in {OUTPUT_DIR.resolve()}")
    flagged = []  # (mode, flag, record)

    # 1. self-corrections from the log, matched back to their records
    for mode, book, prefix in read_self_corrections():
        matches = [r for (m, b, _), r in records.items()
                   if m == mode and b == book and r["source"][:PREFIX_LEN].rstrip() == prefix.rstrip()]
        if len(matches) != 1:
            # 0 = sentence not found; 2+ = several sentences start with the same 30 characters
            print(f"  check by hand ({len(matches)} matches): [{mode}] {book} | {prefix}")
        flagged += [(mode, "self-corrected (2 answers)", r) for r in matches]

    # 2. failed conversions, straight from the records
    flagged += [(mode, "no usable output", r) for (mode, _, _), r in records.items() if not r["output"]]

    # 3. write one row per flag, with both modes' outputs for the same sentence side by side
    path = OUTPUT_DIR / f"flagged_for_audit_{RUN_TAG}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["textbook", "line", "flag", "mode", "source"] + [f"{m}_output" for m in MODES])
        for mode, flag, r in sorted(flagged, key=lambda x: (x[2]["textbook"], x[2]["line"], x[0])):
            # .get: a sentence dropped from one mode's file simply shows an empty cell
            outputs = [(records.get((m, r["textbook"], r["line"])) or {}).get("output") for m in MODES]
            writer.writerow([r["textbook"], r["line"], flag, mode, r["source"]] + outputs)

    n_self = sum(flag.startswith("self") for _, flag, _ in flagged)
    print(f"self-corrected: {n_self}, failed: {len(flagged) - n_self}")
    print(f"saved: {path}")

if __name__ == "__main__":
    main()