"""Mask construction invariants (twlr.routing)."""
import torch

from twlr.routing import build_exclusive_masks, exclusive_text_masks, random_partition


def _maps():
    a = torch.zeros(4, 4)
    b = torch.zeros(4, 4)
    a[:, :2] = 0.9          # adapter a owns the left half confidently
    b[:, 2:] = 0.9          # adapter b the right half
    a[0, 2] = 0.95          # one contested token: a wins
    b[0, 2] = 0.6
    a[3, 3] = 0.1           # below tau on both: base model
    b[3, 3] = 0.2
    return {"a": a, "b": b}


def _spans(n=16):
    sa = torch.zeros(n); sa[2:4] = 1
    sb = torch.zeros(n); sb[3:6] = 1   # overlaps token 3 with a
    return {"a": sa, "b": sb}


def test_image_masks_are_exclusive_and_respect_tau():
    img, _txt = build_exclusive_masks(_maps(), _spans(), tau=0.3, txt_len=16)
    total = img["a"] + img["b"]
    assert total.max() <= 1.0                       # no token has two owners
    assert img["a"][0 * 4 + 2] == 1 and img["b"][0 * 4 + 2] == 0   # contested token to the stronger map
    assert total[3 * 4 + 3] == 0                    # below tau: unowned
    assert img["a"].sum() == 9 and img["b"].sum() == 6


def test_text_masks_first_claim_wins():
    txt = exclusive_text_masks(_spans(), ["a", "b"], 16)
    assert txt["a"].squeeze().tolist()[2:4] == [1.0, 1.0]
    assert txt["b"].squeeze()[3] == 0 and txt["b"].squeeze()[4] == 1
    assert (txt["a"] + txt["b"]).max() <= 1.0


def test_random_partition_is_seeded_exclusive_and_sorted():
    p1 = random_partition(["b", "a"], 1024, seed=100)
    p2 = random_partition(["a", "b"], 1024, seed=100)
    p3 = random_partition(["a", "b"], 1024, seed=101)
    assert torch.equal(p1["a"], p2["a"]) and torch.equal(p1["b"], p2["b"])
    assert not torch.equal(p2["a"], p3["a"])
    assert torch.equal(p2["a"] + p2["b"], torch.ones(1024, 1))     # every token owned exactly once
    # the draw is the one the paper's generator made: torch.randint over sorted names
    g = torch.Generator().manual_seed(100)
    owner = torch.randint(0, 2, (1024,), generator=g)
    assert torch.equal(p2["a"].squeeze(), (owner == 0).float())
