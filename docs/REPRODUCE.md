# Reproducing the paper

All headline numbers come from FLUX.1-dev at 28 steps, guidance 3.5, 512x512,
text sequence length 512, probe block 14, tau 0.3, Overlap Gate threshold
0.9275, with the 30 subject adapters of `scripts/download_adapters.py` and
the references of `scripts/prepare_refs.py`.  Seeds are `--seed + s` for
sample `s`, so every arm of a comparison shares prompts and seeds and the
statistics are paired on `(key, prompt_idx, seed)`.

The commands below write to `out/<arm>`; `scripts/evaluate.py` scores any
set of arms together.  One image takes about 15 s (linear merge), 19 s
(Random Split only) or 24 s (8-step preview) on an RTX A6000; the full main
benchmark (28 prompts x 10 seeds) is therefore 1-2 hours per arm.

```bash
# one-time
python scripts/download_adapters.py --dest adapters
python scripts/prepare_refs.py --dreambooth /path/to/dreambooth/dataset --cc101 /path/to/benchmark_dataset --dest refs
K="multi_concept_disjoint multi_concept_overlapping attribute_level_mixing"
G="--lora_root adapters --prompts_json benchmarks/prompts_main.json --keys $K --samples_per_prompt 10 --seed 100"
```

## Table 1, main benchmark (prompts_main, seeds 100-109)

| paper row | command |
|---|---|
| Base, no LoRA | `python scripts/generate.py $G --outdir out/base --mode base` |
| Linear 1/K merge | `python scripts/generate.py $G --outdir out/linear --mode linear` |
| LoRA Switch | `python scripts/generate.py $G --outdir out/switch --mode switch` |
| LoRA Composite | see the ComposLoRA code (`compose_lora.py --method composite`) at lora_scale 0.8 |
| TWLR: Random Split only | `python scripts/generate.py $G --outdir out/twlr_random --mode twlr --mask_source random` |
| TWLR: Layout Preview always | `python scripts/generate.py $G --outdir out/twlr_attn --mode twlr --mask_source attn --preview_steps 0` |
| TWLR: full | `python scripts/generate.py $G --outdir out/twlr --mode twlr --mask_source auto --preview_steps 0` |

Then

```bash
python scripts/evaluate.py --dirs out/base out/linear out/switch out/twlr_random out/twlr_attn out/twlr \
    --labels base linear switch twlr_random twlr_attn twlr --prompts_json benchmarks/prompts_main.json \
    --ref_root refs --out eval_main.json
python scripts/add_imagereward.py --json eval_main.json      # separate environment, see the script
```

`--preview_steps 0` runs the Layout Preview for the full 28 steps, which is
how the Table 1 TWLR rows were generated.  The method text and the cost table
use the 8-step preview (the default of `generate.py`), which preserves the
effect (supplement Part B: +0.098 vs +0.095 over the linear merge).  The
published "full" row was assembled from the two forced arms by the gate's
per-(prompt, seed) decision; `--mask_source auto` makes the same decision
inside one run, from the same maps.

## Confirmation cohort (prompts_confirmation, seeds 400-409)

Same commands with `--prompts_json benchmarks/prompts_confirmation.json
--seed 400`.

## Third-party adapters (Table 4; prompts_third_party_pairs, seeds 700-709)

```bash
python scripts/download_third_party.py --dest third_party_adapters
python scripts/generate.py --lora_root third_party_adapters --prompts_json benchmarks/prompts_third_party_pairs.json \
    --keys pairs --samples_per_prompt 10 --seed 700 --outdir out/ext_twlr --mode twlr --preview_steps 8
python scripts/generate.py ... --outdir out/ext_linear --mode linear
```

These adapters have no reference photographs of their own; the paper scores
them with the reference sets described in supplement Part F (`ref_ext20`),
built from each adapter's own sample renders.  LoRAShop and SSR-Merge were
run with their official code at their released settings (supplement Part F
lists commits and flags).

## Controls worth running first

```bash
# null control: the routing wrappers installed with routing disabled must
# reproduce the linear merge byte for byte
python scripts/generate.py $G --samples_per_prompt 2 --outdir out/linear_w --mode linear --warmup_gen
python scripts/generate.py $G --samples_per_prompt 2 --outdir out/null --mode null --warmup_gen
cmp out/null/multi_concept_disjoint/prompt0000/sample000.png out/linear_w/multi_concept_disjoint/prompt0000/sample000.png
```

A `cmp` difference means the setup is not the one the paper ran (library
versions, attention backend or GPU kernels differ); fix that before reading
any metric.  Exact library versions are in `requirements.txt`.

## Other backbones

```bash
python scripts/generate.py --arch sd35 --lora_root adapters_sd35 ... --mode twlr        # SD3.5-medium
python scripts/generate.py --arch qwen --lora_root adapters_qwen ... --mode twlr        # Qwen-Image (CPU offload, ~40 GB)
```

The SD3.5 and Qwen-Image adapters of the generality section were trained
with the same recipe (`configs/train_dreambooth_lora_flux.sh` with the
backbone's diffusers training script); they are not part of the main
release.  Each port must pass the null control before any comparison.

## Statistics

Pair records on `(key, prompt_idx, seed)`, drop pairs where either arm has
no segmentation score, and report mean difference, paired t and n; the paper
uses `scipy.stats.ttest_rel` on the paired vectors.
