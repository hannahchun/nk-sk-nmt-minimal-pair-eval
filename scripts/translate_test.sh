#!/bin/bash
#SBATCH --job-name=nk_to_sk_translate_all
#SBATCH --output=../output/model_translation_results/logs/translate_%j.out
#SBATCH --error=../output/model_translation_results/logs/translate_%j.err
#SBATCH --time=10:00:00
#SBATCH --mem=16G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

# translates both test sets with all six systems (copy baseline, baseline, BT 1-4x)
echo "Job ID: $SLURM_JOB_ID | Node: $(hostname) | Start: $(date)"

# activate conda; unset PYTHONPATH so the shared miniforge packages do not mix in
eval "$(conda shell.bash hook)"
conda activate DSCC451Project # use the conda environment from the previous BT project (transformers, kobart, torch already installed)
unset PYTHONPATH
echo "Python: $(which python) | Conda env: $CONDA_DEFAULT_ENV"

ROOT=/scratch/hchun7/nk-sk-nmt-minimal-pair-eval
cd "$ROOT/src"

declare -A MODELS=(
  [copy]="copy"
  [baseline]="../model/original_bilingual/kobart_translation-model_final"
  [aug_1.0x]="../model/augmented_bilingual/aug_1.0x/kobart_translation-model_final"
  [aug_2.0x]="../model/augmented_bilingual/aug_2.0x/kobart_translation-model_final"
  [aug_3.0x]="../model/augmented_bilingual/aug_3.0x/kobart_translation-model_final"
  [aug_4.0x]="../model/augmented_bilingual/aug_4.0x/kobart_translation-model_final"
)

SYSTEMS="copy baseline aug_1.0x aug_2.0x aug_3.0x aug_4.0x"
TESTSETS="minimal_pair_testset original_testset"

for TESTSET in $TESTSETS; do
  OUT_DIR=../output/model_translation_results/$TESTSET
  mkdir -p "$OUT_DIR"
  for SYSTEM in $SYSTEMS; do
    OUT_FILE=$OUT_DIR/${SYSTEM}_${TESTSET}.tsv
    if [ -f "$OUT_FILE" ]; then
      echo "skip (already done): $OUT_FILE"      # delete the file to redo it
      continue
    fi
    echo "=== $SYSTEM on $TESTSET ($(date)) ==="
    python translate_test.py \
      --input_file ../data/bilingual/${TESTSET}.tsv \
      --output_file "$OUT_FILE" \
      --model_path "${MODELS[$SYSTEM]}" \
      --batch_size 16 \
      --max_length 128 \
      --num_beams 5 || echo "FAILED: $SYSTEM on $TESTSET"
  done
done

echo "End: $(date)"