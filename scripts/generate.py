#!/usr/bin/env python3
"""Benchmark generation for TWLR and its baselines.

Writes ``{outdir}/{key}/prompt{i:04d}/sample{s:03d}.png`` and a
``metadata_rank0.jsonl`` that records, per prompt, the rewritten prompt, the
called adapters, the seeds, the full command line and, for TWLR, the Overlap
Gate's decision for every sample.  ``scripts/evaluate.py`` reads this file.

Modes:
  twlr     the method (Layout Preview + Overlap Gate + exclusive routing)
  linear   linear merge at uniform weight 1/K
  base     the adapter-free base model (same prompt rewriting, weight 0)
  switch   LoRA Switch (Zhong et al., 2024) at its official hyperparameters
  null     TWLR's wrappers installed with routing disabled; outputs must be
           byte-identical to ``linear`` (implementation-artifact control)

Paper settings (docs/REPRODUCE.md): FLUX.1-dev, 28 steps, guidance 3.5,
512x512, max sequence 512, probe block 14, tau 0.3, gate threshold 0.9275.
Table 1 was generated with a full-length Layout Preview (``--preview_steps 0``);
the method text and the cost table use the 8-step preview (the default here),
which preserves the effect (supplement Part B).

Examples:
  python scripts/generate.py --lora_root adapters --prompts_json benchmarks/prompts_main.json \
      --keys multi_concept_disjoint multi_concept_overlapping attribute_level_mixing \
      --outdir out/twlr --mode twlr
  python scripts/generate.py ... --outdir out/linear --mode linear
  python scripts/generate.py ... --outdir out/null --mode null --warmup_gen   # then cmp with linear
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twlr import ARCH, AdapterPool, TWLRComposer, load_pipeline  # noqa: E402
from twlr.gate import DEFAULT_THRESHOLD  # noqa: E402

log = logging.getLogger("twlr.generate")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=sorted(ARCH), default="flux")
    ap.add_argument("--model", default=None, help="model id or path; default per --arch")
    ap.add_argument("--lora_root", required=True, help="adapter pool with trigger_map.tsv")
    ap.add_argument("--prompts_json", required=True)
    ap.add_argument("--keys", nargs="+", required=True, help="scenario keys of --prompts_json")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--mode", choices=["twlr", "linear", "base", "switch", "null"], default="twlr")
    ap.add_argument("--mask_source", choices=["auto", "attn", "random"], default="auto",
                    help="twlr only: auto = Overlap Gate (the method), attn = Layout "
                         "Preview always, random = Random Split only")
    ap.add_argument("--samples_per_prompt", type=int, default=10)
    ap.add_argument("--seed", type=int, default=100, help="sample s uses seed + s")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--max_seq", type=int, default=None, help="text sequence length (FLUX: 512)")
    ap.add_argument("--preview_steps", type=int, default=8,
                    help="Layout Preview length; 0 = same as --steps (Table 1 setting)")
    ap.add_argument("--probe_blocks", type=int, nargs="+", default=None)
    ap.add_argument("--tau", type=float, default=0.3, help="winner-take-all confidence threshold")
    ap.add_argument("--gate_threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--scope", choices=["all", "ffn", "attn"], default="all",
                    help="routing coverage ablation")
    ap.add_argument("--merge_weight", type=float, default=None,
                    help="linear/preview merge weight; default 1/K")
    ap.add_argument("--switch_step", type=int, default=5)
    ap.add_argument("--switch_scale", type=float, default=0.8)
    ap.add_argument("--lazy_load", action="store_true",
                    help="load each adapter on first use instead of the whole pool")
    ap.add_argument("--cpu_offload", action="store_true",
                    help="keep only the active component on the GPU (~30 GB for FLUX)")
    ap.add_argument("--warmup_gen", action="store_true",
                    help="one discarded generation first, for byte-exact comparisons")
    ap.add_argument("--time_log", default=None, help="append per-image seconds to this file")
    ap.add_argument("--resume", action="store_true", help="skip prompts whose samples all exist")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    spec = ARCH[args.arch]
    steps = args.steps or spec["gen_kwargs"]["num_inference_steps"]
    guidance = args.guidance if args.guidance is not None else spec["gen_kwargs"][spec["guidance_kwarg"]]
    max_seq = args.max_seq or spec["gen_kwargs"].get("max_sequence_length", 512)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log.info("loading %s pipeline", args.arch)
    pipe = load_pipeline(args.arch, args.model, cpu_offload=args.cpu_offload)
    pool = AdapterPool(args.lora_root)
    if not args.lazy_load:
        pool.load_all(pipe)
    log.info("%d adapters in pool, %d loaded", len(pool), len(pool.loaded))

    composer = TWLRComposer(pipe, pool, arch=args.arch, resolution=args.resolution,
                            max_seq=max_seq, probe_blocks=args.probe_blocks, tau=args.tau,
                            gate_threshold=args.gate_threshold)
    if args.warmup_gen:
        log.info("warmup generation (discarded)")
        composer.warmup(steps, guidance)

    prompts = json.load(open(args.prompts_json))
    meta_path = outdir / "metadata_rank0.jsonl"
    meta_f = open(meta_path, "a" if args.resume else "w")
    argv_str = " ".join(sys.argv[1:])

    for key in args.keys:
        if key not in prompts:
            log.warning("key %r not in %s", key, args.prompts_json)
            continue
        for pi, prompt in enumerate(prompts[key]):
            pdir = outdir / key / f"prompt{pi:04d}"
            if args.resume and len(list(pdir.glob("sample*.png"))) >= args.samples_per_prompt:
                log.info("[%s][%d] complete, skipped", key, pi)
                continue
            pdir.mkdir(parents=True, exist_ok=True)
            for stale in pdir.glob("sample*.png"):
                stale.unlink()
            samples = []
            try:
                for s in range(args.samples_per_prompt):
                    seed = args.seed + s
                    t0 = time.perf_counter()
                    if args.mode == "twlr":
                        r = composer.generate(prompt, seed, steps, guidance,
                                              preview_steps=args.preview_steps,
                                              mask_source=args.mask_source, scope=args.scope,
                                              merge_weight=args.merge_weight)
                    elif args.mode == "null":
                        r = composer.generate(prompt, seed, steps, guidance, null_control=True,
                                              merge_weight=args.merge_weight)
                    elif args.mode == "linear":
                        r = composer.generate_linear(prompt, seed, steps, guidance, weight=args.merge_weight)
                    elif args.mode == "base":
                        r = composer.generate_linear(prompt, seed, steps, guidance, weight=0.0)
                    else:
                        r = composer.generate_switch(prompt, seed, steps, guidance,
                                                     args.switch_step, args.switch_scale)
                    r.image.save(pdir / f"sample{s:03d}.png")
                    rec = {"seed": seed, "seconds": round(time.perf_counter() - t0, 3)}
                    if r.gate is not None:
                        rec.update(gate_state=r.gate.state, gate_c=round(r.gate.c, 4), gate_h=round(r.gate.h, 4))
                    if r.mask_source is not None:
                        rec["mask_source"] = r.mask_source
                    if r.coverage:
                        rec["coverage"] = {a: round(v, 3) for a, v in r.coverage.items()}
                    samples.append(rec)
                    if args.time_log:
                        with open(args.time_log, "a") as tf:
                            tf.write(f"{args.outdir}\t{key}\t{pi}\t{s}\t{rec['seconds']:.3f}\n")
                    if s == 0:
                        extra = f" gate={rec.get('gate_state', '-')} c={rec.get('gate_c', '-')}" if r.gate else ""
                        log.info("[%s][%d] %s -> %s concepts=%s%s", key, pi, prompt, r.rewritten,
                                 r.concepts, extra)
            except ValueError as e:
                log.warning("[%s][%d] skipped: %s", key, pi, e)
                continue
            meta_f.write(json.dumps({
                "key": key, "prompt_index": pi, "prompt": prompt, "rewritten": r.rewritten,
                "selected_loras": r.concepts, "mode": args.mode,
                "mask_source": args.mask_source if args.mode == "twlr" else None,
                "preview_steps": args.preview_steps if args.mode == "twlr" else None,
                "base_seed": args.seed, "seeds": [x["seed"] for x in samples],
                "samples_per_prompt": args.samples_per_prompt, "samples": samples,
                "lora_root": str(pool.root), "arch": args.arch, "steps": steps,
                "guidance": guidance, "resolution": args.resolution, "max_seq": max_seq,
                "argv": argv_str,
            }) + "\n")
            meta_f.flush()
    meta_f.close()
    log.info("done -> %s", outdir)


if __name__ == "__main__":
    main()
