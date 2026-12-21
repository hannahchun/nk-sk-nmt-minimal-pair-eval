"""
Translate a test set NK -> SK with one fine-tuned KoBART model (or the copy baseline).

Input : a TSV with an NK (source) column and an SK (reference) column.
Output: a TSV with one row per input row, in the same order:
            id      1, 2, 3, ...
            NK      source sentence
            ref_SK  reference
            hyp_SK  model output

--model_path copy  writes the NK input unchanged as the output (copy baseline: no model, no GPU).

Same decoding settings as the earlier back-translation project: beam 5, max_length 128, batch 16.
"""

import argparse

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input_file", type=str, required=True)
parser.add_argument("--output_file", type=str, required=True)
parser.add_argument("--model_path", type=str, required=True, help='model folder, or "copy" for the copy baseline')
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--max_length", type=int, default=128)
parser.add_argument("--num_beams", type=int, default=5)
args = parser.parse_args()

# load data
print("Loading data from:", args.input_file)
df = pd.read_csv(args.input_file, sep="\t")
missing = {"NK", "SK"} - set(df.columns)
if missing:
    raise SystemExit(f"Input file has no column(s) {missing}; columns are {list(df.columns)}")

# rows must not be dropped silently: the output row order has to match the test set (and its metadata ids).
bad = df["NK"].isna() | df["SK"].isna()
if bad.any():
    raise SystemExit(f"{bad.sum()} row(s) with an empty NK or SK cell, e.g. rows {list(df.index[bad][:5] + 1)}. "
                     "Fix the test set first.")
df["NK"] = df["NK"].astype(str).str.strip()
df["SK"] = df["SK"].astype(str).str.strip()
print("Total sentences:", len(df))

# translate
if args.model_path == "copy":
    # copy baseline: the output is the NK input itself (shows whether a metric rewards doing nothing)
    print("Copy baseline: output = input")
    results = df["NK"].tolist()
else:
    import torch
    from kobart import get_kobart_tokenizer
    from tqdm import tqdm
    from transformers.models.bart import BartForConditionalGeneration

    print("Loading model from:", args.model_path)
    model = BartForConditionalGeneration.from_pretrained(args.model_path)
    tokenizer = get_kobart_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model.to(device)
    model.eval()

    # inputs longer than max_length tokens are cut off; report how many, so it can be stated in the paper
    n_long = sum(len(tokenizer(s)["input_ids"]) > args.max_length for s in df["NK"])
    print(f"Inputs longer than {args.max_length} tokens (truncated): {n_long}")

    results = []
    for i in tqdm(range(0, len(df), args.batch_size)):
        batch = df["NK"].iloc[i:i + args.batch_size].tolist()
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                           max_length=args.max_length)
        with torch.no_grad():  # no gradients needed: faster, less memory
            outputs = model.generate(
                inputs["input_ids"].to(device),
                attention_mask=inputs["attention_mask"].to(device),  # ignore padding in the batch
                max_length=args.max_length,  # prevents endless generation
                num_beams=args.num_beams,    # beam search, keeps the 5 best candidates
                eos_token_id=1,              # KoBART's end-of-sentence token
            )
        results.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))

# save
assert len(df) == len(results), f"Mismatch: {len(df)} inputs, {len(results)} outputs"
out = pd.DataFrame({
    "id": range(1, len(df) + 1),
    "NK": df["NK"].tolist(),
    "ref_SK": df["SK"].tolist(),
    "hyp_SK": [r.strip() for r in results],
})
out.to_csv(args.output_file, sep="\t", index=False)
print(f"Saved {len(out)} rows to: {args.output_file}")