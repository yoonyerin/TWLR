#!/bin/bash
# Adapter training recipe used for the paper's 30 subject LoRAs (supplement Part A).
# Standard diffusers DreamBooth-LoRA on FLUX.1-dev; nothing TWLR-specific is
# trained.  Every subject uses the same settings:
#   rank 16, 1500 steps, lr 1e-4 constant, batch 1 x grad-accum 4, 512^2, bf16, seed 42
#   instance prompt "a photo of <trigger> <class>"   (triggers: benchmarks/trigger_map.tsv)
#
# Usage: CONCEPTS="cat dog" DATA_ROOT=refs OUT_ROOT=adapters bash configs/train_dreambooth_lora_flux.sh
# Requires the diffusers repository checked out next to this one (for the training script).
set -euo pipefail
CONCEPTS=${CONCEPTS:?space-separated concept names}
DATA_ROOT=${DATA_ROOT:?folder with one sub-folder of photographs per concept}
OUT_ROOT=${OUT_ROOT:-adapters}
MAP=${MAP:-benchmarks/trigger_map.tsv}
SCRIPT=${SCRIPT:-../diffusers/examples/dreambooth/train_dreambooth_lora_flux.py}
GPU=${GPU:-0}
mkdir -p "$OUT_ROOT"
cp -n "$MAP" "$OUT_ROOT/trigger_map.tsv" 2>/dev/null || true
for C in $CONCEPTS; do
  TRIGGER=$(awk -F'\t' -v c="$C" '$1==c{print $2}' "$MAP")
  CLASS=$(awk -F'\t' -v c="$C" '$1==c{print $3}' "$MAP")
  OUT="$OUT_ROOT/$C"
  if [ -f "$OUT/pytorch_lora_weights.safetensors" ]; then echo "skip $C (exists)"; continue; fi
  mkdir -p "$OUT"
  echo "[$(date +%H:%M)] train $C  (\"a photo of $TRIGGER $CLASS\")"
  CUDA_VISIBLE_DEVICES=$GPU accelerate launch --num_processes 1 --mixed_precision bf16 \
    "$SCRIPT" \
    --pretrained_model_name_or_path="black-forest-labs/FLUX.1-dev" \
    --instance_data_dir="$DATA_ROOT/$C" \
    --instance_prompt="a photo of ${TRIGGER} ${CLASS}" \
    --output_dir="$OUT" --resolution=512 --train_batch_size=1 \
    --gradient_accumulation_steps=4 --learning_rate=1e-4 \
    --lr_scheduler=constant --lr_warmup_steps=0 --max_train_steps=1500 \
    --rank=16 --validation_epochs=999 --seed=42 --gradient_checkpointing \
    > "$OUT/train.log" 2>&1
  echo "[$(date +%H:%M)] done $C"
done
