#!/usr/bin/env python3
"""Assemble the 30-subject reference photographs used for scoring.

The testbed's subjects come from two public datasets; we do not redistribute
the photographs.  ``benchmarks/subjects.tsv`` records, for every subject, the
source dataset, the source folder and the exact files, so this script can
rebuild ``{ref_root}/{concept}/`` from local copies of:

* DreamBooth dataset  -- https://github.com/google/dreambooth  (``dataset/`` folder)
* CustomConcept101    -- https://github.com/adobe-research/custom-diffusion/tree/main/customconcept101
                         (the ``benchmark_dataset`` folder of its data archive)

    python scripts/prepare_refs.py --dreambooth /path/to/dreambooth/dataset \
        --cc101 /path/to/benchmark_dataset --dest refs

scripts/evaluate.py averages the first five files of each folder in sorted
order, which is the order recorded in the table.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUBJECTS = ROOT / "benchmarks" / "subjects.tsv"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dreambooth", required=True, help="DreamBooth repo 'dataset' folder")
    ap.add_argument("--cc101", required=True, help="CustomConcept101 'benchmark_dataset' folder")
    ap.add_argument("--dest", default="refs")
    args = ap.parse_args()
    roots = {"dreambooth": Path(args.dreambooth), "customconcept101": Path(args.cc101)}
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    missing = []
    for row in csv.DictReader(open(SUBJECTS), delimiter="\t"):
        src_dir = roots[row["source"]] / row["source_folder"]
        out = dest / row["concept"]
        out.mkdir(exist_ok=True)
        for item in row["files"].split(";"):
            name, _, src_name = item.partition("=")
            src = src_dir / (src_name or name)
            if not src.exists():
                missing.append(str(src))
                continue
            shutil.copyfile(src, out / name)
        print(f"  {row['concept']:<16} <- {row['source']}/{row['source_folder']}")
    if missing:
        print(f"{len(missing)} files missing, e.g. {missing[0]}")
        sys.exit(1)
    print(f"references ready under {dest}")


if __name__ == "__main__":
    main()
