"""The exclusive composition rule (paper Sec. 3.1, Eq. 1).

Every PEFT-adapted linear layer of the transformer is wrapped so that its
output becomes

    h(x) = W_0 x + sum_k  M_k * Delta_k(x),            (Eq. 1)

where ``Delta_k(x) = s_k B_k A_k x`` is adapter *k*'s update at its native
scale ``s_k`` and ``M_k`` is its ownership list: a 1 on every token the
adapter owns, a 0 elsewhere.  The lists never overlap, so an owned token
receives exactly one update at full strength (single-adapter equivalence)
and an unowned token receives the frozen base computation.

Coverage spans every adapted layer.  On FLUX.1-dev that is 342 layers:

    dual-stream attention  to_q / to_k / to_v / to_out.0, ff            -> image mask
    dual-stream attention  add_{q,k,v}_proj / to_add_out, ff_context    -> text mask
    single-stream attention to_{q,k,v}                                  -> [text; image] mask

The text half ``M_k^txt`` comes from identifier spans (:mod:`twlr.spans`),
the image half ``M_k^img`` from the Layout Preview (:mod:`twlr.probe`) or
from the Random Split (:func:`random_partition`), as the Overlap Gate decides
(:mod:`twlr.gate`).

The **null control** keeps the whole wrapper installed but applies no masks
and multiplies every update by one uniform weight, which reproduces the
plain PEFT accumulation.  Its output must be byte-identical to an unwrapped
run; use it to rule out implementation artifacts before trusting any
comparison.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, Optional, Tuple

import torch

log = logging.getLogger(__name__)

Mask = torch.Tensor                 # (seq_len, 1) float in {0, 1}
MaskDict = Dict[str, Mask]          # adapter name -> mask

# (substring test on the module name, token stream it carries) for FLUX.
_FLUX_STREAM_RULES = [
    (lambda n: ".ff_context." in n, "txt"),
    (lambda n: ".ff." in n, "img"),
    (lambda n: "single_transformer_blocks" in n and ".attn.to_" in n, "cat"),
    (lambda n: ".attn.add_" in n or n.endswith(".attn.to_add_out"), "txt"),
    (lambda n: ".attn.to_" in n, "img"),
]


def stream_of_flux(name: str) -> Optional[str]:
    """Map a FLUX module name to its token stream: ``img``, ``txt`` or ``cat``."""
    for test, stream in _FLUX_STREAM_RULES:
        if test(name):
            return stream
    return None


class RoutingContext:
    """Per-image routing state shared by every wrapped layer.

    Attributes:
        img_masks: ``{adapter: (img_len, 1)}`` image-token ownership.
        txt_masks: ``{adapter: (txt_len, 1)}`` text-token ownership.
        cat_masks: ``{adapter: (txt_len + img_len, 1)}`` for single-stream
            blocks, built by :meth:`set_masks`.
        null_w: ``None`` for routing; a float enables the null control, in
            which every update is added unmasked with this weight.
        scale_mult: multiplier on every masked update.  ``1.0`` when the
            pipeline's adapter weights are already at the native scale; the
            scoped ablations set it to ``K`` to undo a ``1/K`` merge weight
            on the wrapped layers only.
    """

    def __init__(self) -> None:
        self.img_masks: MaskDict = {}
        self.txt_masks: MaskDict = {}
        self.cat_masks: MaskDict = {}
        self.null_w: Optional[float] = None
        self.scale_mult: float = 1.0

    def set_masks(self, img_masks: MaskDict, txt_masks: MaskDict) -> None:
        self.img_masks = img_masks
        self.txt_masks = txt_masks
        self.cat_masks = {
            a: torch.cat([txt_masks[a], img_masks[a]], dim=0)
            for a in img_masks if a in txt_masks
        }

    def masks_for(self, stream: Optional[str]) -> Optional[MaskDict]:
        return {"img": self.img_masks, "txt": self.txt_masks,
                "cat": self.cat_masks}.get(stream)


def build_exclusive_masks(maps: Dict[str, torch.Tensor],
                          spans: Dict[str, torch.Tensor],
                          tau: float = 0.3,
                          txt_len: int = 512) -> Tuple[MaskDict, MaskDict]:
    """Turn soft layout maps and identifier spans into exclusive masks.

    Image side (paper Sec. 3.3): token *p* goes to the adapter whose map is
    strongest there, provided that map clears ``tau``; otherwise it stays
    with the base model.  Text side (Sec. 3.2): each adapter owns its
    identifier span; the first claim wins, so no text token has two owners.

    Args:
        maps: ``{adapter: (H, W) float map in [0, 1]}`` from the Layout
            Preview.
        spans: ``{adapter: (>= txt_len,) 0/1 indicator}`` of identifier
            tokens.
        tau: confidence threshold on the winning map value.
        txt_len: text sequence length the masks are built at.
    Returns:
        ``(img_masks, txt_masks)``, each ``{adapter: (len, 1)}``.
    """
    names = sorted(maps.keys())
    flat = torch.stack([maps[n].reshape(-1).float().cpu() for n in names])
    winner = flat.argmax(dim=0)
    valid = flat.max(dim=0).values > tau
    img_masks = {n: ((winner == i) & valid).float().unsqueeze(-1)
                 for i, n in enumerate(names)}
    txt_masks = exclusive_text_masks(spans, names, txt_len)
    return img_masks, txt_masks


def exclusive_text_masks(spans: Dict[str, torch.Tensor], names, txt_len: int) -> MaskDict:
    """First-claim-wins text ownership from identifier-span indicators."""
    txt_masks: MaskDict = {}
    claimed = torch.zeros(txt_len)
    for n in names:
        r = (spans[n][:txt_len].float().cpu() > 0.5).float()
        r = r * (1.0 - claimed)
        claimed = torch.clamp(claimed + r, 0, 1)
        txt_masks[n] = r.unsqueeze(-1)
    return txt_masks


def random_partition(names, n_tokens: int, seed: int) -> MaskDict:
    """The Random Split (paper Sec. 3.3): one fair draw per image token.

    Each token is assigned to one of the ``K`` named adapters by a seeded
    draw that is made once and kept for the whole generation.  Adapters are
    taken in sorted order so the draw is reproducible from ``seed`` alone.
    """
    names = sorted(names)
    g = torch.Generator().manual_seed(int(seed))
    owner = torch.randint(0, len(names), (n_tokens,), generator=g)
    return {n: (owner == i).float().unsqueeze(-1) for i, n in enumerate(names)}


def _crop_or_pad(m: torch.Tensor, length: int) -> torch.Tensor:
    """Text masks are built at the encoder's maximum length; fit the actual one."""
    if m.shape[0] == length:
        return m
    if m.shape[0] > length:
        return m[:length]
    return torch.cat([m, m.new_zeros(length - m.shape[0], 1)], dim=0)


def _make_forward(layer, name: str, ctx: RoutingContext, stream_fn: Callable):
    stream = stream_fn(name)
    orig_forward = layer.forward

    def routed_forward(x, *args, **kwargs):
        if not hasattr(layer, "lora_A"):
            return orig_forward(x, *args, **kwargs)
        result = layer.base_layer(x)
        active = getattr(layer, "active_adapters", None) or list(layer.lora_A.keys())
        for aname in active:
            if aname not in layer.lora_A:
                continue
            scaling = float(layer.scaling[aname])
            delta = layer.lora_B[aname](layer.lora_A[aname](x)) * scaling
            if ctx.null_w is not None:
                result = result + delta * ctx.null_w
                continue
            masks = ctx.masks_for(stream)
            if masks is None or aname not in masks:
                continue                       # unrouted adapter: no update
            delta = delta * ctx.scale_mult
            m = _crop_or_pad(masks[aname], delta.shape[-2])
            m = m.to(device=delta.device, dtype=delta.dtype)
            result = result + delta * m
        return result

    return routed_forward, orig_forward


def _in_scope(name: str, scope: str) -> bool:
    if scope == "ffn":
        return ".ff." in name or ".ff_context." in name
    if scope == "attn":
        return ".attn." in name
    return True


def install_routing(pipe, ctx: RoutingContext, scope: str = "all",
                    stream_fn: Optional[Callable] = None) -> dict:
    """Wrap every adapted linear layer of ``pipe.transformer``.

    Args:
        ctx: the :class:`RoutingContext` the wrappers read at every call.
        scope: ``all`` (the method), or ``ffn`` / ``attn`` for the coverage
            ablation.
        stream_fn: module-name -> stream rule; FLUX by default, see
            :mod:`twlr.ports` for other backbones.
    Returns:
        A handle for :func:`restore_routing`.
    """
    sfn = stream_fn or stream_of_flux
    originals = {}
    for name, mod in pipe.transformer.named_modules():
        if hasattr(mod, "lora_A") and sfn(name) is not None and _in_scope(name, scope):
            new_f, orig_f = _make_forward(mod, name, ctx, sfn)
            originals[name] = (mod, orig_f)
            mod.forward = new_f
    log.debug("routing installed on %d adapted layers (scope=%s)", len(originals), scope)
    return originals


def restore_routing(handle: dict) -> None:
    """Undo :func:`install_routing`."""
    for _name, (mod, orig_f) in handle.items():
        mod.forward = orig_f
