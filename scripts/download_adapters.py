#!/usr/bin/env python3
"""Download the paper's 30 subject adapters from the Hugging Face Hub.

    python scripts/download_adapters.py --dest adapters

The pool is laid out as scripts/generate.py expects: one folder per concept
with ``pytorch_lora_weights.safetensors`` plus ``trigger_map.tsv``.  Pass
``--repo`` to fetch a different pool with the same layout.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twlr.adapters import PAPER_ADAPTERS_REPO, WEIGHT_NAME, download_paper_adapters, load_trigger_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="adapters")
    ap.add_argument("--repo", default=PAPER_ADAPTERS_REPO)
    ap.add_argument("--token", default=None, help="Hub token if the repository is private")
    args = ap.parse_args()
    dest = download_paper_adapters(args.dest, repo_id=args.repo, token=args.token)
    tmap = load_trigger_map(dest / "trigger_map.tsv")
    present = [c for c in tmap if (dest / c / WEIGHT_NAME).exists()]
    print(f"{len(present)}/{len(tmap)} adapters present under {dest}")
    missing = sorted(set(tmap) - set(present))
    if missing:
        print("missing:", ", ".join(missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
