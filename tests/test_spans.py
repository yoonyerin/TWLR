"""Identifier spans must match the spans the paper's runs used (golden file).

The golden file was produced by the paper's own span builder for every prompt
of the released benchmarks.  This test needs the FLUX.1-dev T5 tokenizer
(``tokenizer_2``); it is skipped when the tokenizer cannot be loaded.
"""
import json
from pathlib import Path

import pytest

from twlr.adapters import designations, load_trigger_map, rewrite_prompt
from twlr.spans import identifier_spans

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.load(open(ROOT / "tests" / "data" / "spans_golden.json"))


@pytest.fixture(scope="module")
def tokenizer():
    try:
        from transformers import T5TokenizerFast
        return T5TokenizerFast.from_pretrained("black-forest-labs/FLUX.1-dev", subfolder="tokenizer_2")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"FLUX.1-dev tokenizer unavailable: {e}")


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: f"{c['prompt_file']}:{c['key']}[{c['index']}]")
def test_spans_match_golden(case, tokenizer):
    tmap = load_trigger_map(ROOT / "benchmarks" / case["trigger_map"])
    rw, used = rewrite_prompt(case["prompt"], tmap)
    assert rw == case["rewritten"]
    assert [c for c, _ in used] == case["concepts"]
    ids, classes = designations(used, tmap, case["prompt"])
    spans = identifier_spans(rw, tokenizer, ids, GOLDEN["max_len"], concept_classes=classes)
    got = {a: spans[a].nonzero().squeeze(-1).tolist() for a in spans}
    assert got == case["spans"]
