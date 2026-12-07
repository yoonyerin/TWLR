#!/usr/bin/env python3
"""Fetch the third-party community adapters used in the paper's external cohort.

The paper tests TWLR on adapters trained by other creators with unseen
recipes (supplement Part F).  We do not redistribute them; this script
downloads each one from its original Hub repository, verifies the SHA-256
recorded in ``benchmarks/third_party/MANIFEST.tsv`` (so you test exactly the
files we tested) and lays them out as a pool for scripts/generate.py.

    python scripts/download_third_party.py --dest third_party_adapters

Several of these adapters depict real people.  They are used here only as
test artifacts for composition fidelity, at their creators' published
settings; please respect each repository's license and the subjects'
likeness rights.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "benchmarks" / "third_party" / "MANIFEST.tsv"
TRIGGERS = ROOT / "benchmarks" / "third_party" / "trigger_map.tsv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="third_party_adapters")
    ap.add_argument("--only", nargs="*", default=None, help="subset of short names")
    ap.add_argument("--token", default=None)
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    if args.only:
        rows = [r for r in rows if r["short"] in set(args.only)]
    ok, bad = 0, []
    for r in rows:
        target = dest / r["short"] / "pytorch_lora_weights.safetensors"
        if target.exists() and sha256(target) == r["sha256"]:
            ok += 1
            continue
        try:
            src = hf_hub_download(repo_id=r["repo_id"], filename=r["source_file"], token=args.token)
        except Exception as e:  # noqa: BLE001
            bad.append((r["short"], f"download failed: {e}"))
            continue
        digest = sha256(Path(src))
        if digest != r["sha256"]:
            bad.append((r["short"], f"sha256 mismatch: got {digest[:12]}..., expected {r['sha256'][:12]}..."))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        ok += 1
        print(f"  {r['short']:<16} {r['repo_id']}  ok")
    shutil.copyfile(TRIGGERS, dest / "trigger_map.tsv")
    print(f"{ok}/{len(rows)} adapters verified under {dest}")
    for short, why in bad:
        print(f"  FAILED {short}: {why}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
