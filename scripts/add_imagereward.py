#!/usr/bin/env python3
"""Add ImageReward scores to an evaluation JSON written by scripts/evaluate.py.

Kept separate because the ``image-reward`` package pins an older
``transformers``; run it in its own environment::

    pip install image-reward
    python scripts/add_imagereward.py --json eval_main.json

Records already carry ``prompt`` and ``img_path``, so nothing is regenerated.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True, help="evaluation JSON of the form {label: [records]}")
    ap.add_argument("--out", default=None, help="output path (default: overwrite input)")
    args = ap.parse_args()
    out_path = args.out or args.json

    data = json.load(open(args.json))
    print(f"[ir] {len(data)} arms, {sum(len(v) for v in data.values())} records", flush=True)
    import ImageReward as RM
    model = RM.load("ImageReward-v1.0").to(DEVICE).eval()
    for label, records in data.items():
        print(f"[ir] scoring {label} ({len(records)} images)", flush=True)
        for r in records:
            if "imagereward" in r:
                continue
            with torch.no_grad():
                r["imagereward"] = float(model.score(r["prompt"], r["img_path"]))
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[ir] saved {out_path}\n")
    print(f"{'arm':<18} {'scenario':<28} {'n':>4} {'IR':>9}")
    for label, records in data.items():
        per = defaultdict(list)
        for r in records:
            if "imagereward" in r:
                per[r["key"]].append(r["imagereward"])
        for k, v in per.items():
            print(f"{label:<18} {k:<28} {len(v):>4} {np.mean(v):>9.4f}")
        allv = [r["imagereward"] for r in records if "imagereward" in r]
        if allv:
            print(f"{label:<18} {'ALL':<28} {len(allv):>4} {np.mean(allv):>9.4f}")


if __name__ == "__main__":
    main()
