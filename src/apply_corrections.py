"""
Apply the audit decisions to the LLM outputs and write the curated test set candidates.

Inputs
  ../output/raw_{MODE}_{textbook}_{RUN_TAG}.jsonl    : the LLM outputs (left unchanged)
  ../output/audit_decisions_full1.xlsx (or .csv)     : audit sheet, with columns
        textbook, line, decision, final_sk (or final_sk_output)
        decision: keep / use_other / edit / drop
        final_sk: the sentence to use (ignored for drop)

Output
  ../output/audited_data/curated_{MODE}_{textbook}_{RUN_TAG}.jsonl, one record per kept sentence:
    {"textbook", "line", "source",
     "output":     the final SK sentence (what later steps use),
     "llm_output": what the LLM produced in MODE (kept for reference),
     "origin":     "current_mode" final = MODE's output
                   "other_mode"   final = the other prompt's output
                   "manual"       final = auditor's own correction (matches neither output)
     "audited":    true if the sentence was in the audit sheet}

  origin is worked out by comparing final_sk with the two outputs
"""

import csv
import json
from collections import Counter
from pathlib import Path

RUN_TAG = "full1"
MODE = "few_shot"                 # the prompt whose outputs form the test set
OTHER = "zero_shot" if MODE == "few_shot" else "few_shot"
GENERATED_DIR = Path("../output/generated_data")   # raw LLM outputs (read only)
AUDITED_DIR = Path("../output/audited_data")       # audit sheet in, curated files out
AUDIT_FILE = AUDITED_DIR / "audit_decisions_full1.xlsx"   # .xlsx or .csv
VALID = {"keep", "use_other", "edit", "drop"}

def read_audit(path):
    """Audit rows as dicts with lower-case column names."""
    if path.suffix == ".xlsx":
        from openpyxl import load_workbook  # pip install openpyxl, if missing
        rows = list(load_workbook(path, read_only=True).active.iter_rows(values_only=True))
        header = [str(h).strip().lower() for h in rows[0]]
        return [dict(zip(header, r)) for r in rows[1:] if any(c is not None for c in r)]
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k.strip().lower(): v for k, v in row.items()} for row in csv.DictReader(f)]

def load_outputs(mode):
    """LLM outputs of one mode, keyed by (textbook, line)."""
    records = {}
    for path in sorted(GENERATED_DIR.glob(f"raw_{mode}_*_{RUN_TAG}.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    records[(r["textbook"], int(r["line"]))] = r
    return records

def main():
    main_out, other_out = load_outputs(MODE), load_outputs(OTHER)
    if not main_out:
        raise SystemExit(f"No raw_{MODE}_*_{RUN_TAG}.jsonl files in {GENERATED_DIR.resolve()}")

    # 1. one decision per sentence; a sentence flagged in both modes has two rows, which must agree
    decisions = {}
    for row in read_audit(AUDIT_FILE):
        key = (row["textbook"], int(row["line"]))
        decision = str(row["decision"]).strip().lower()
        # the column may be called final_sk or final_sk_output
        final = (row.get("final_sk") or row.get("final_sk_output") or "").strip() or None
        if decision not in VALID:
            raise SystemExit(f"{key}: unknown decision {decision!r}")
        if decision != "drop" and not final:
            raise SystemExit(f"{key}: decision {decision!r} but final_sk is empty")
        if key in decisions and decisions[key] != (decision, final):
            raise SystemExit(f"{key}: the rows for this sentence disagree")
        decisions[key] = (decision, final)

    # 2. build the curated records, one output file per textbook
    by_book, counts = {}, Counter()
    for key, r in main_out.items():
        llm = r["output"]
        other = (other_out.get(key) or {}).get("output")
        if key in decisions:
            decision, final = decisions[key]
            if decision == "drop":
                counts["dropped"] += 1
                continue
            origin = "current_mode" if final == llm else "other_mode" if final == other else "manual"
            audited = True
        else:
            if not llm:  # a failed conversion that was not in the audit sheet
                counts["failed, not audited (left out)"] += 1
                continue
            final, origin, audited = llm, "current_mode", False
        counts[origin] += 1
        by_book.setdefault(r["textbook"], []).append({
            "textbook": r["textbook"], "line": r["line"], "source": r["source"],
            "output": final, "llm_output": llm, "origin": origin, "audited": audited})

    for book, records in by_book.items():
        records.sort(key=lambda x: x["line"])
        path = AUDITED_DIR / f"curated_{MODE}_{book}_{RUN_TAG}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"saved: {path} ({len(records)} sentences)")

    # 3. numbers for the report
    print(f"\naudit decisions applied to {MODE}: {dict(counts)}")
    print(f"total kept: {sum(len(v) for v in by_book.values())}")

if __name__ == "__main__":
    main()