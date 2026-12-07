#!/usr/bin/env python3
"""Reproduce the paper's teaser pair with no arguments.

Downloads the paper's adapters on first use, loads FLUX.1-dev, then renders
the same prompt and seed twice: once with the linear 1/K merge and once with
TWLR.  Writes ``demo_linear.png`` and ``demo_twlr.png`` next to each other.

    python scripts/demo.py                       # cat + clock, seed 406 (Figure 1)
    python scripts/demo.py --prompt "A photo of dog holding duck_toy duck_toy." --seed 100
    python scripts/demo.py --cpu_offload         # ~30 GB of GPU memory instead of ~38 GB

FLUX.1-dev is a gated model: accept its license on the Hub and log in with
``hf auth login`` once.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twlr import AdapterPool, TWLRComposer, download_paper_adapters, load_pipeline  # noqa: E402
from twlr.adapters import PAPER_ADAPTERS_REPO, WEIGHT_NAME  # noqa: E402

DEFAULT_PROMPT = "A photo of cat on the left and clock on the right."
DEFAULT_SEED = 406


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--adapters", default="adapters", help="pool folder; downloaded if missing")
    ap.add_argument("--preview_steps", type=int, default=8)
    ap.add_argument("--mask_source", choices=["auto", "attn", "random"], default="auto")
    ap.add_argument("--out", default=".", help="output folder")
    ap.add_argument("--cpu_offload", action="store_true")
    ap.add_argument("--skip_linear", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    pool_dir = Path(args.adapters)
    if not (pool_dir / "trigger_map.tsv").exists():
        print(f"adapters not found under {pool_dir}; downloading {PAPER_ADAPTERS_REPO} ...")
        download_paper_adapters(pool_dir)
    pool = AdapterPool(pool_dir)
    rewritten, used = pool.rewrite(args.prompt)
    if not used:
        sys.exit(f"no known concept in the prompt; concepts are: {', '.join(sorted(pool.trigger_map))}")
    concepts = [c for c, _ in used]
    missing = [c for c in concepts if not (pool_dir / c / WEIGHT_NAME).exists()]
    if missing:
        sys.exit(f"missing adapter weights for {missing}; run scripts/download_adapters.py")
    print(f"prompt   : {args.prompt}\nencoded  : {rewritten}\nadapters : {concepts}  seed {args.seed}")

    pipe = load_pipeline("flux", cpu_offload=args.cpu_offload)
    composer = TWLRComposer(pipe, pool)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_linear:
        r = composer.generate_linear(args.prompt, args.seed)
        r.image.save(out / "demo_linear.png")
        print(f"linear merge  -> {out / 'demo_linear.png'}  ({r.seconds:.1f}s)")
    r = composer.generate(args.prompt, args.seed, preview_steps=args.preview_steps,
                          mask_source=args.mask_source)
    r.image.save(out / "demo_twlr.png")
    gate = f"gate={r.gate.state} (c={r.gate.c:.3f})" if r.gate else f"mask_source={r.mask_source}"
    print(f"TWLR          -> {out / 'demo_twlr.png'}  ({r.seconds:.1f}s, {gate}, "
          f"coverage={ {k: round(v, 2) for k, v in r.coverage.items()} })")


if __name__ == "__main__":
    main()
