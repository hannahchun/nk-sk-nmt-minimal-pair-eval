"""
Measure how similar each NK source sentence is to its SK conversion, filter the pairs, and plot the similarity distribution.

Two uses, chosen with DATA below:
  "curated" : the audited few-shot files (apply_corrections.py)  -> the final minimal-pair test set
              ../output/audited_data/curated_few_shot_{textbook}_{RUN_TAG}.jsonl
  "raw"     : the LLM outputs of both prompts (generate_SK.py)   -> statistics for the prompt comparison
              ../output/generated_data/raw_{mode}_{textbook}_{RUN_TAG}.jsonl
  each line has at least {"textbook", "line", "source", "output"}

Output:
  {DATA}_similarity_{mode}_{RUN_TAG}.csv : every pair with its similarity and filter label (least similar first)
  {DATA}_candidates_{mode}_{RUN_TAG}.tsv : the test-set pairs as NK/SK columns: every changed pair, or only those
                                           above the cutoff if APPLY_CUTOFF = True (for DATA = "curated": the minimal-pair test set)
  {DATA}_fig_rho_cutoff_{RUN_TAG}.png    : histogram of similarity with the mu - 2 sigma cutoff

Filtering:
  1. pairs with no output (failed conversions) are set aside
  2. pairs where the output is identical to the source contain no NK-SK difference are removed
  3. on the remaining pairs, compute the mean (mu) and standard deviation (sigma) of the similarity
  4. decide whether pairs below mu - 2 sigma are likely paraphrases and should be removed
"""

import csv
import json
import statistics
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to a file without a screen (needed on BlueHive)
import matplotlib.pyplot as plt

# Settings
RUN_TAG = "full1"  # must match RUN_TAG in generate_SK.py
DATA = "curated"   # "curated" = audited few-shot test set, "raw" = both prompts before the audit

if DATA == "curated":
    INPUT_DIR = Path("../output/audited_data")
    MODES = {"few_shot": "Few-shot"}
else:
    INPUT_DIR = Path("../output/generated_data")
    MODES = {"zero_shot": "Zero-shot", "few_shot": "Few-shot"}
RESULT_DIR = Path("../output/pair_similarity_statistics") # where the csv, tsv and figure are saved
RESULT_DIR.mkdir(parents=True, exist_ok=True)
X_MIN = 0.75   # left edge of the histogram; the few pairs below it are counted in a note instead

APPLY_CUTOFF = False
# True: the test set keeps only pairs above mu - 2 sigma
# False: the test set keeps every changed pair. The cutoff is still computed, plotted and labelled in the CSV,
#        but not used, because low similarity reflects frequent dialect conversion rather than paraphrase

# figure colors and style
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True})

# similarity
def similarity(nk, sk):
    """Character-level similarity in [0, 1]: 2 x matched characters / total characters of both strings.
    1 = identical; lower = more characters changed."""
    # autojunk=False: otherwise difflib ignores frequent characters in strings of 200+ characters
    return SequenceMatcher(None, nk, sk, autojunk=False).ratio()

# load one prompt mode and apply the filter
def load_mode(mode):
    # the conversion script writes one file per textbook: read them all
    paths = sorted(INPUT_DIR.glob(f"{DATA}_{mode}_*_{RUN_TAG}.jsonl"))
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    if not rows:
        return None  # this mode was not run (or its files are empty)

    # similarity for every pair; None if the conversion failed (output is null)
    # r["line"] (line in the textbook) and r["status"] (API result) are kept as they are
    for r in rows:
        r["rho"] = similarity(r["source"], r["output"]) if r["output"] else None

    # statistics use only the changed pairs: unchanged pairs (rho = 1) would pull the mean up
    changed = [r for r in rows if r["output"] and r["source"] != r["output"]]
    if len(changed) < 2:
        raise ValueError(f"[{mode}] only {len(changed)} changed pair(s): too few to compute a cutoff")
    rhos = [r["rho"] for r in changed]
    mean = statistics.mean(rhos)
    sd = statistics.stdev(rhos)
    cutoff = mean - 2 * sd

    # the filter label goes in its own field, so the API "status" is not overwritten
    for r in rows:
        if not r["output"]:
            r["filter"] = "failed"
        elif r["source"] == r["output"]:
            r["filter"] = "unchanged"
        else:
            r["filter"] = "below_cutoff" if r["rho"] < cutoff else "kept"
    return rows, changed, mean, sd, cutoff

def robust_cutoff(values, k=3):
    """For comparison only: median - k x MAD, a cutoff that a long tail of paraphrases cannot drag down.
    MAD is scaled by 1.4826 so it matches the standard deviation for normally distributed data."""
    med = statistics.median(values)
    mad = 1.4826 * statistics.median(abs(v - med) for v in values)
    return med - k * mad

# report, files, figure
def main():
    # load every mode that has output files; skip the ones that were not run
    data = {}
    for mode in MODES:
        result = load_mode(mode)
        if result is None:
            print(f"[{mode}] no {DATA}_{mode}_*_{RUN_TAG}.jsonl files in {INPUT_DIR.resolve()}: skipped")
        else:
            data[mode] = result
    if not data:
        raise SystemExit("Nothing to analyze: check DATA, RUN_TAG and INPUT_DIR.")

    for mode, (rows, changed, mean, sd, cutoff) in data.items():
        rhos = [r["rho"] for r in changed]

        # 1. summary in the terminal
        print(f"[{mode}] {dict(Counter(r['filter'] for r in rows))}")
        print(f"  changed pairs: mean {mean:.3f}, SD {sd:.3f}, cutoff (mean - 2 SD) {cutoff:.3f}, min {min(rhos):.3f}")
        # if this differs a lot from the cutoff above, the distribution is skewed
        print(f"  for comparison, median - 3 MAD cutoff: {robust_cutoff(rhos):.3f}")
        # per textbook: a subject with a much lower mean may be paraphrased more often
        for book in dict.fromkeys(r["textbook"] for r in rows):
            values = [r["rho"] for r in changed if r["textbook"] == book]
            if values:
                print(f"  {book}: n = {len(values)}, mean {statistics.mean(values):.3f}, min {min(values):.3f}")
            else:
                print(f"  {book}: no changed pairs")

        # 2. every pair, least similar first (the most suspicious pairs come first for the audit);
        #    failed conversions (no rho) go to the end
        path = RESULT_DIR / f"{DATA}_similarity_{mode}_{RUN_TAG}.csv"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Korean shows correctly in Excel
            writer = csv.writer(f)
            # raw files have "status" (API result); curated files have "origin" (current_mode / other_mode / manual)
            writer.writerow(["textbook", "line", "rho", "filter", "status_or_origin", "source", "output"])
            for r in sorted(rows, key=lambda r: (r["rho"] is None, r["rho"] or 0)):
                rho = "" if r["rho"] is None else f"{r['rho']:.4f}"
                writer.writerow([r["textbook"], r["line"], rho, r["filter"], r.get("origin", r.get("status", "")),
                                 r["source"], r["output"]])
        print(f"  saved: {path}")

        # 3. the pairs that pass the filter, in textbook order, with the NK/SK column names
        #    the D-chrF3 evaluation code reads (for DATA = "curated": the minimal-pair test set)
        path = RESULT_DIR / f"{DATA}_candidates_{mode}_{RUN_TAG}.tsv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["NK", "SK", "textbook", "line", "rho", "filter"])
            selected = ("kept",) if APPLY_CUTOFF else ("kept", "below_cutoff")
            for r in rows:
                if r["filter"] in selected:
                    writer.writerow([r["source"], r["output"], r["textbook"], r["line"], f"{r['rho']:.4f}", r["filter"]])
        n_written = sum(r["filter"] in selected for r in rows)
        print(f"  saved: {path} ({n_written} pairs, cutoff {'applied' if APPLY_CUTOFF else 'not applied'})")

    # 4. figure: one panel per mode, sharing both axes so the modes can be compared directly
    fig, axes = plt.subplots(len(data), 1, figsize=(6.4, 2.9 * len(data)), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    axes = axes[:, 0]
    # bins 0.01 wide from X_MIN up to 1; pairs below X_MIN fall outside the bins and are not drawn
    # the long, nearly empty tail would otherwise squeeze the peak into a narrow strip
    bins = [i / 100 for i in range(round(X_MIN * 100), 101)]
    for ax, (mode, (_, changed, mean, sd, cutoff)) in zip(axes, data.items()):
        kept = [r["rho"] for r in changed if r["rho"] >= cutoff]
        flagged = [r["rho"] for r in changed if r["rho"] < cutoff]
        # stacked histogram: kept pairs in blue, pairs below the cutoff in orange
        ax.hist([kept, flagged], bins=bins, stacked=True, color=[BLUE, ORANGE], edgecolor="white", linewidth=1.5,
                label=[f"Kept ({len(kept)})", f"Below cutoff ({len(flagged)})"])
        # dashed line at the cutoff, with its value written just left of it
        ax.axvline(cutoff, color=INK, linewidth=1.2, linestyle="--")
        # cutoff value written just right of the line, near the top
        ax.text(cutoff + 0.002, 0.95, f"μ - 2σ = {cutoff:.3f}", transform=ax.get_xaxis_transform(),
                ha="left", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_title(f"{MODES[mode]}: {len(changed)} changed pairs, μ = {mean:.3f}, σ = {sd:.3f}",
                     loc="left", fontsize=10)
        # note how many pairs lie left of the visible range (they are still counted in the legend)
        hidden = sum(r["rho"] < X_MIN for r in changed)
        if hidden:
            ax.text(0.375, 0.46, f"{hidden} more pairs with ρ < {X_MIN}\nnot shown (below cutoff)", transform=ax.transAxes,
                    ha="left", va="top", fontsize=9, color=MUTED)
        ax.set_xlim(X_MIN, 1.0)
        ax.set_ylabel("Pairs")
        ax.grid(True, axis="y")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.36, 0.82))
    axes[-1].set_xlabel("ρ, character similarity between NK source and SK output (unchanged pairs excluded)")
    fig.suptitle("Similarity of NK sentences and their SK conversions", x=0.01, ha="left", fontweight="bold")
    path = RESULT_DIR / f"{DATA}_fig_rho_cutoff_{RUN_TAG}.png"
    fig.savefig(path, dpi=200)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()