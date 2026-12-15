<h1 align="center">TWLR: One Adapter per Token</h1>
<h3 align="center">Plug-and-Play Multi-Concept LoRA Composition on Multimodal Diffusion Transformers</h3>

<p align="center"><b>AAAI 2027</b></p>

<p align="center">
  Yerin Yoon<sup>1</sup> &nbsp;&nbsp; Ho Bae<sup>2</sup><br>
  <sup>1</sup>Division of Artificial Intelligence &amp; Software, Ewha Womans University<br>
  <sup>2</sup>Department of Cyber Security, Ewha Womans University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.21383"><img src="https://img.shields.io/badge/arXiv-2612.21383-b31b1b.svg" alt="arXiv"></a>
  <a href="extended.pdf"><img src="https://img.shields.io/badge/paper-extended%20version-8A2BE2" alt="Extended version"></a>
  <a href="https://huggingface.co/yemoo/twlr-flux-dreambooth-adapters"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hub-adapters-yellow" alt="Adapters"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python">
</p>

<p align="center"><img src="assets/fig1_teaser.jpg" width="100%" alt="Figure 1"></p>

**TWLR** (Token-Wise Exclusive LoRA Routing) composes several independently trained subject LoRAs on FLUX.1-dev at generation time, with no retraining, no merged checkpoint and no user-drawn layout. Every adapted layer applies one adapter per token at the strength it was trained with, so each subject keeps the identity its training bought. The prompt alone picks which adapters act: adapters it never names leave the image bit-identical, so a whole library can stay loaded (Figure 1 of the paper, above).

## Same prompt, same seed, every method

<p align="center"><img src="assets/demo_all_methods.gif" width="100%" alt="All methods on Figure 1's prompts"></p>

Each frame is one row of Figure 8 of the extended version: the subjects' reference photos, then the base model, the linear 1/K merge, LoRA Switch, LoRA Composite and TWLR at the same seed. The first three frames are Figure 1's prompts.

## How it works

<p align="center"><img src="assets/fig2_method.png" width="100%" alt="Figure 2: method"></p>

1. **Token to concept.** The prompt is matched against each loaded adapter's trigger phrase. The matched tokens form the adapter's identifier span; an adapter the prompt never names gets no span, no mask and no update, so the output is bit-identical at any pool size.
2. **Concept to space.** A short *Layout Preview* (8 steps, routing off) reads where the model's own attention puts each named subject. An *Overlap Gate* decides whether that layout can be trusted: subjects that sit apart or merely touch keep the preview's winner-take-all masks; subjects whose attention collapses onto one object fall back to the *Random Split*, a seeded per-token partition.
3. **Exclusive composition.** At all 342 adapted layers of FLUX.1-dev the output is `h(x) = W0 x + Σ_k M_k ⊙ Δ_k(x)` with disjoint ownership lists `M_k`: an owned token receives exactly one adapter's update at native scale, an unowned token receives the base model.

<table>
<tr>
<td width="44%"><img src="assets/fig4_levels.jpg" alt="Figure 4: output blending vs update-level routing"></td>
<td width="56%"><img src="assets/fig3_transport.jpg" alt="Figure 3: layout first, any injection site works"></td>
</tr>
<tr>
<td valign="top"><b>Routing inside the update, not after it.</b> Regional baselines blend block outputs once every adapter has run on every token. TWLR gives each token one owner inside every adapted layer and leaves the shared attention untouched (Figure 4 of the extended version).</td>
<td valign="top"><b>Why even a random split works.</b> The backbone decides the layout early and its attention carries each update's content to the subject's place, so the injection site need not be the output site (Figure 3 of the extended version).</td>
</tr>
</table>

The method, including the gate's statistic and its frozen threshold, is in `twlr/` with docstrings that map each function to the paper's equations.

## News

- **2026-12** Paper accepted at AAAI 2027; code, the 30 paper adapters and the benchmark prompts released.

## Installation

```bash
conda create -n twlr python=3.12 -y && conda activate twlr
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
git clone https://github.com/yoonyerin/TWLR && cd TWLR
pip install -r requirements.txt            # exact versions the results were verified with
pip install -e .                           # optional: `import twlr` from anywhere
hf auth login                              # FLUX.1-dev is gated: accept its license on the Hub first
```

Tested with Python 3.12, torch 2.5.1 (CUDA 12.1), diffusers 0.37.1, transformers 5.4.0, peft 0.19.1 on an NVIDIA RTX A6000 (48 GB).  FLUX.1-dev in bf16 needs about 38 GB with everything resident; `--cpu_offload` brings a run down to about 30 GB.

## Quick start

```bash
python scripts/demo.py            # downloads the paper adapters, renders the teaser's cat + clock prompt and seed
```

Python:

```python
from twlr import load_pipeline, AdapterPool, TWLRComposer

pipe = load_pipeline("flux")                                   # black-forest-labs/FLUX.1-dev, bf16
pool = AdapterPool("adapters")                                 # from scripts/download_adapters.py
composer = TWLRComposer(pipe, pool)

r = composer.generate("A photo of dog holding duck_toy.", seed=100)
r.image.save("dog_duck.png")
print(r.concepts, r.gate.state, round(r.gate.c, 3))            # called adapters, gate decision, overlap c

baseline = composer.generate_linear("A photo of dog holding duck_toy.", seed=100)   # 1/K merge, same seed
```

Prompts name subjects by the folder names of the pool (`cat`, `car_A`, `duck_toy`, …); TWLR rewrites them to the trained triggers (`sks15 cat`) before encoding.  `generate()` takes `mask_source="attn"` (Layout Preview always) or `"random"` (Random Split only) to force one branch of the gate, and `preview_steps=0` to run the preview for the full schedule.

Command line, for benchmarks:

```bash
python scripts/generate.py --lora_root adapters --prompts_json benchmarks/prompts_main.json \
    --keys multi_concept_disjoint multi_concept_overlapping attribute_level_mixing \
    --outdir out/twlr --mode twlr                 # also: linear | base | switch | null
python scripts/evaluate.py --dirs out/linear out/twlr --labels linear twlr \
    --prompts_json benchmarks/prompts_main.json --ref_root refs --out eval_main.json
```

## Adapters

| pool | contents | how to get it |
|---|---|---|
| Paper adapters | 30 subject LoRAs on FLUX.1-dev (rank 16, 1500 steps; 10 DreamBooth-dataset subjects + 20 CustomConcept101 subjects), `trigger_map.tsv` | `python scripts/download_adapters.py --dest adapters` ([Hub](https://huggingface.co/yemoo/twlr-flux-dreambooth-adapters)) |
| Third-party adapters | the 24 community FLUX LoRAs of the external cohort, fetched from their original repositories and SHA-256 verified; not redistributed | `python scripts/download_third_party.py --dest third_party_adapters` |
| Your own | any `diffusers` DreamBooth LoRA; one folder per subject plus a `trigger_map.tsv` line (`concept<TAB>trigger<TAB>class`) | `configs/train_dreambooth_lora_flux.sh` is the recipe we used |

Reference photographs for scoring are not redistributed either; `scripts/prepare_refs.py` rebuilds them from the two public datasets (`benchmarks/subjects.tsv` records every source file).

## Results

Main benchmark (28 prompts × 10 seeds) and the held-out confirmation cohort (20 unseen prompts, unseen seeds), FLUX.1-dev, 512², paired on prompt and seed.  Numbers from the paper (Table 2); `docs/REPRODUCE.md` gives the command behind every row. The main-benchmark DINO column pools the 28 prompts with the 30-prompt broad cohort (n = 580 per method); the other main-benchmark columns are the 28 prompts (n = 280).

| method | DINO ↑ | Seg DINO ↑ | CLIP-T ↑ | ImageReward ↑ | held-out DINO ↑ | held-out Seg DINO ↑ | s / image |
|---|---|---|---|---|---|---|---|
| Base model, no LoRA | .351 | .333 | .245 | .610 | .288 | .318 | — |
| Linear 1/K merge | .396 | .347 | .240 | .225 | .348 | .368 | 15.2 |
| LoRA Switch | .403 | .363 | .241 | .370 | .352 | .386 | 17.9 |
| LoRA Composite | .404 | .352 | .242 | .419 | .352 | .384 | 19.1 |
| TWLR: Random Split only | .430 | .405 | .243 | .552 | .395 | .434 | 19.1 |
| TWLR: preview masks always | .436 | .415 | .243 | .536 | .405 | .452 | 23.6 |
| **TWLR: full** | .435 | .415 | .243 | .549 | .405 | .455 | 23.6 |

<p align="center"><img src="assets/fig8_qualitative.jpg" width="80%" alt="Figure 8: qualitative comparison, every method"></p>

Figure 8 of the extended version: every method on seven prompts across the three scenarios, same seed within a row. Rows 3, 5 and 7 are Figure 1's prompts beside their same-seed baselines.

## Reproducing and verifying

* `docs/REPRODUCE.md` maps every paper row to a command, with the exact flags each cohort used (the Table 2 TWLR rows ran the Layout Preview for the full 28 steps; the method text and the cost column use the 8-step preview, which preserves the effect).
* **Null control.** `--mode null` installs TWLR's wrappers with routing disabled; its images must equal `--mode linear` byte for byte.  If they do not, the environment differs from the paper's and no metric should be read.
* **Byte-exact reproduction.** With the pinned versions on an RTX A6000, `scripts/generate.py` at the paper's flags reproduces the paper's archived images byte for byte: checked on prompts of all three scenarios, two seeds each, for the three TWLR rows of Table 2 (the gate's per-image decisions included), the linear merge and the null control.
* `tests/` (`pytest`) checks the identifier spans against the spans the paper's runs used for all 96 benchmark prompts, the mask invariants, the Random Split draw, the gate statistic and the masked forward on a synthetic layer.

## What is in the repository

```
twlr/            the method: routing.py (Eq. 1), probe.py (Layout Preview), gate.py (Overlap Gate),
                 spans.py (identifier spans), ports.py (FLUX / SD3.5 / Qwen-Image), adapters.py, compose.py (API)
scripts/         generate.py, evaluate.py, add_imagereward.py, demo.py,
                 download_adapters.py, download_third_party.py, prepare_refs.py
benchmarks/      prompt sets (main 28, confirmation 20, third-party pairs), trigger maps, subject provenance
configs/         the adapter training recipe
docs/            REPRODUCE.md: the command behind every row of the paper's tables
tests/           pytest suite
```

## Limitations

* **Attribute fusion.** When a prompt asks for one object that fuses two subjects' identities (texture of A, color of B), TWLR binds the requested traits to the requested object better than merging does but does not fuse two identities into one; the gate detects this case and falls back to the Random Split.
* **Many adapters.** The advantage over merging and LoRA Switch persists to K = 8 but shrinks with K; above K = 4 no method we tested beats the adapter-free base on identity.
* **Prompts must name the subjects.** Routing is driven by trigger phrases (and the aliases in `trigger_map.tsv`); free paraphrases that avoid them are not routed.
* **Cost.** The 8-step preview costs 1.55× a linear merge; the Random Split alone costs 1.26×.

## Citation

```bibtex
@inproceedings{yoon2027twlr,
  title     = {One Adapter per Token: Plug-and-Play Multi-Concept LoRA Composition on Multimodal Diffusion Transformers},
  author    = {Yoon, Yerin and Bae, Ho},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2612.21383},
  archivePrefix = {arXiv}
}
```

## Acknowledgments

Built on [diffusers](https://github.com/huggingface/diffusers) and [PEFT](https://github.com/huggingface/peft) with [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev).  Subject photographs come from the [DreamBooth dataset](https://github.com/google/dreambooth) and [CustomConcept101](https://github.com/adobe-research/custom-diffusion).  Baselines were run with the official code of [LoRA Switch / Composite](https://github.com/maszhongming/Multi-LoRA-Composition), [LoRAShop](https://github.com/gemlab-vt/LoRAShop) and [SSR-Merge](https://github.com/nagara214/SSR-Merge).

## License

Code: MIT (see `LICENSE`).  The paper adapters are released for research use under the terms of FLUX.1-dev and of the photograph datasets they were trained on; see the model card on the Hub.
