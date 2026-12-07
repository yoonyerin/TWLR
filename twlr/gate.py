"""The Overlap Gate (paper Sec. 3.3): does the preview show a layout?

The Layout Preview returns one soft map per named subject.  The gate reads
how much the subjects' high-density regions share and decides which image
masks the synthesis pass obeys:

* **routed** -- subjects sit apart or merely touch: the Layout Preview's
  winner-take-all masks are kept;
* **fused** -- the subjects' mass sits on one object (a mixing request):
  the layout is declared absent and the masks fall back to the Random Split.

Statistic.  Each map is normalised to a distribution ``p_k = m_k / sum m_k``;
``R_k`` is its smallest region holding a fraction ``q`` of the mass
(highest-density region); the overlap coefficient is the Szymkiewicz-Simpson
index, maximised over subject pairs:

    c = max_{i<j} |R_i & R_j| / min(|R_i|, |R_j|).

The gate fires when ``c > threshold``.  ``q = 0.9`` was fixed a priori and
``threshold = 0.9275`` was frozen on the screening benchmark before the
confirmation cohort was scored (paper supplement, Part A).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

DEFAULT_Q = 0.9
DEFAULT_THRESHOLD = 0.9275


def hdr_region(map_k: torch.Tensor, q: float = DEFAULT_Q) -> Tuple[torch.Tensor, torch.Tensor]:
    """Highest-density region holding mass ``q`` of the normalised map.

    Returns ``(region, p)``: a boolean mask over tokens and the normalised
    distribution it was taken from.
    """
    p = map_k.reshape(-1).float().cpu()
    p = p / p.sum().clamp_min(1e-9)
    v, idx = p.sort(descending=True)
    n = int((v.cumsum(0) < q).sum()) + 1
    region = torch.zeros_like(p, dtype=torch.bool)
    region[idx[:n]] = True
    return region, p


def overlap_coefficient(maps: Dict[str, torch.Tensor], q: float = DEFAULT_Q) -> float:
    """Max pairwise Szymkiewicz-Simpson overlap of the maps' HDR(q) regions."""
    names = sorted(maps)
    regions = [hdr_region(maps[n], q)[0] for n in names]
    c = 0.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = float((regions[i] & regions[j]).sum())
            denom = max(min(int(regions[i].sum()), int(regions[j].sum())), 1)
            c = max(c, inter / denom)
    return c


def histogram_intersection(maps: Dict[str, torch.Tensor], q: float = DEFAULT_Q) -> float:
    """Secondary statistic, logged for robustness: max pairwise sum(min(p_i, p_j))."""
    names = sorted(maps)
    ps = [hdr_region(maps[n], q)[1] for n in names]
    h = 0.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            h = max(h, float(torch.minimum(ps[i], ps[j]).sum()))
    return h


@dataclass
class GateDecision:
    fused: bool
    c: float
    h: float
    threshold: float

    @property
    def state(self) -> str:
        return "fused" if self.fused else "routed"


def overlap_gate(maps: Dict[str, torch.Tensor], threshold: float = DEFAULT_THRESHOLD,
                 q: float = DEFAULT_Q) -> GateDecision:
    """Decide between the Layout Preview's masks and the Random Split."""
    if len(maps) < 2:
        return GateDecision(False, 0.0, 0.0, threshold)
    c = overlap_coefficient(maps, q)
    h = histogram_intersection(maps, q)
    return GateDecision(c > threshold, c, h, threshold)
