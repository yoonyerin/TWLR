"""Overlap Gate statistics (twlr.gate)."""
import torch

from twlr.gate import hdr_region, overlap_coefficient, overlap_gate


def test_hdr_region_holds_requested_mass():
    m = torch.rand(32, 32)
    region, p = hdr_region(m, 0.9)
    assert p[region].sum() >= 0.9
    # dropping the weakest member of the region goes below q
    weakest = p[region].min()
    assert p[region].sum() - weakest < 0.9 + 1e-6


def test_separated_maps_do_not_fire():
    a = torch.zeros(32, 32); a[:, :16] = 1.0
    b = torch.zeros(32, 32); b[:, 16:] = 1.0
    d = overlap_gate({"a": a, "b": b}, threshold=0.9275)
    assert d.c == 0.0 and not d.fused and d.state == "routed"


def test_identical_maps_fire():
    a = torch.rand(32, 32)
    d = overlap_gate({"a": a, "b": a.clone()}, threshold=0.9275)
    assert d.c == 1.0 and d.fused and d.state == "fused"


def test_coefficient_is_max_over_pairs_and_scale_invariant():
    a = torch.zeros(32, 32); a[:, :16] = 1.0
    b = torch.zeros(32, 32); b[:, 16:] = 1.0
    c = a * 5.0                                     # same layout as a, different mass
    assert overlap_coefficient({"a": a, "b": b, "c": c}) == 1.0
    assert overlap_coefficient({"a": a, "c": c}) == overlap_coefficient({"a": a, "c": a})


def test_single_map_never_fires():
    d = overlap_gate({"a": torch.rand(8, 8)})
    assert not d.fused and d.c == 0.0
