"""
chrF3 for every system on both test sets.

Input : ../output/model_translation_results/{testset}/{system}_{testset}.tsv

Two versions of chrF3 are reported, because they answer different questions:
1. chrF3_corpus
sacrebleu's corpus-level chrF3 with default settings (spaces ignored).
same as the earlier back-translation paper, so its numbers can be compared directly.

2. chrF3_sent_ws  
chrF3 computed for each sentence with spaces counted as characters, then averaged.

Output: ../output/model_translation_evaluation/chrf3_scores.csv 
"""

from pathlib import Path

import pandas as pd
from sacrebleu.metrics import CHRF

RESULTS_DIR = Path("../output/model_translation_results")
EVAL_DIR = Path("../output/model_translation_evaluation")
SYSTEMS = ["copy", "baseline", "aug_1.0x", "aug_2.0x", "aug_3.0x", "aug_4.0x"]
TESTSETS = ["minimal_pair_testset", "original_testset"]

# word_order=0: character n-grams only (chrF, not chrF++); beta=3: recall weighted 3x precision
CHRF_CORPUS = CHRF(word_order=0, beta=3)                    # spaces removed before counting (default)
CHRF_SENT_WS = CHRF(word_order=0, beta=3, whitespace=True)  # spaces kept as characters, like D-chrF3

def score_file(path):
    """Both chrF3 versions for one translation file."""
    df = pd.read_csv(path, sep="\t", keep_default_na=False)  # keep_default_na: an empty output stays ""
    refs = df["ref_SK"].astype(str).tolist()
    hyps = df["hyp_SK"].astype(str).tolist()

    corpus = CHRF_CORPUS.corpus_score(hyps, [refs]).score
    sent = [CHRF_SENT_WS.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]
    return {"n": len(df), "chrF3_corpus": corpus, "chrF3_sent_ws": sum(sent) / len(sent)}

def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for testset in TESTSETS:
        for system in SYSTEMS:
            path = RESULTS_DIR / testset / f"{system}_{testset}.tsv"
            if not path.exists():
                print(f"missing (not translated yet?): {path}")
                continue
            rows.append({"testset": testset, "system": system, **score_file(path)})

    if not rows:
        raise SystemExit(f"No translation files found under {RESULTS_DIR.resolve()}")

    table = pd.DataFrame(rows)
    path = EVAL_DIR / "chrf3_scores.csv"
    table.to_csv(path, index=False, float_format="%.2f")

    # print one block per test set, systems in the fixed order
    for testset, part in table.groupby("testset", sort=False):
        print(f"\n{testset}")
        print(part.drop(columns="testset").to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()