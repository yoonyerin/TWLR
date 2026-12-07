"""Prompt rewriting and designation rules (twlr.adapters)."""
from pathlib import Path

from twlr.adapters import designations, load_trigger_map, rewrite_prompt

ROOT = Path(__file__).resolve().parent.parent
TMAP = load_trigger_map(ROOT / "benchmarks" / "trigger_map.tsv")


def test_concept_class_pattern_rewrites_in_one_step():
    rw, used = rewrite_prompt("A photo of car_A car on the left and car_B car on the right.", TMAP)
    assert rw == "A photo of sks04 car on the left and sks05 car on the right."
    assert used == [("car_A", "sks04"), ("car_B", "sks05")]


def test_bare_concept_gets_its_class_noun():
    rw, used = rewrite_prompt("A photo of cat and clock.", TMAP)
    assert rw == "A photo of sks15 cat and sks17 clock."
    # call order is match order (longest concept names first), not prompt order
    assert {c for c, _ in used} == {"cat", "clock"}


def test_longer_names_match_first_and_underscore_variant():
    rw, used = rewrite_prompt("A photo of duck toy next to a purse_B purse.", TMAP)
    assert rw == "A photo of sks22 duck_toy next to a sks25 purse."
    assert {c for c, _ in used} == {"duck_toy", "purse_B"}


def test_unnamed_adapters_are_not_called():
    _rw, used = rewrite_prompt("A photo of a dog.", TMAP)
    assert [c for c, _ in used] == ["dog"]
    assert len(TMAP) == 30


def test_unique_triggers_designate_by_trigger():
    _rw, used = rewrite_prompt("A photo of cat and clock.", TMAP)
    ids, classes = designations(used, TMAP, "A photo of cat and clock.")
    assert ids == {"sks15": "cat", "sks17": "clock"}
    assert classes == {"sks15": "cat", "sks17": "clock"}


def test_shared_trigger_designates_by_phrase_then_occurrence():
    tmap = {"ext_cat": ("sks", "cat"), "ext_dog": ("sks", "dog"), "cat2": ("sks", "cat")}
    prompt = "A photo of ext_cat cat and ext_dog dog."
    rw, used = rewrite_prompt(prompt, tmap)
    ids, _ = designations(used, tmap, prompt)
    assert ids == {"sks cat": "ext_cat", "sks dog": "ext_dog"}
    prompt = "A photo of cat2 cat next to ext_cat cat."
    rw, used = rewrite_prompt(prompt, tmap)
    ids, _ = designations(used, tmap, prompt)
    # both designate "sks cat": the first occurrence binds to the concept named first
    assert ids == {"sks cat": "cat2", "sks cat@@1": "ext_cat"}
