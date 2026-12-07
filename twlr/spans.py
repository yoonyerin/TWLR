"""Token to concept (paper Sec. 3.2): identifier spans in the encoded prompt.

Each loaded adapter has a trigger phrase (``sks04``) and a class noun
(``car``).  The tokens of the matched phrase, plus the class noun that
immediately follows it, form the adapter's identifier span ``S_k``.  Two
matchers cover the tokenizers in use:

* :func:`identifier_spans` matches on the concatenation of cleaned subword
  tokens.  It works for SentencePiece and CLIP-style tokenizers (FLUX, SD3.5).
* :func:`char_offset_spans` matches on character offsets, for byte-level BPE
  tokenizers whose cleaned tokens do not concatenate back to the surface
  string (Qwen-Image).

Repeated or nested phrases bind per occurrence in prompt order: a phrase
already owned by an earlier adapter advances to its next free occurrence,
and a designation suffixed ``@@k`` binds to its *k*-th occurrence.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


def _clean_token(t: str) -> str:
    """Strip subword markers: CLIP ``</w>`` / ``#``, SentencePiece ``▁``, BPE ``_``."""
    return t.replace("</w>", "").replace("#", "").replace("▁", "").replace("_", "").strip()


def _find_span(tokens: List[str], target: str, start: int = 0) -> Optional[Tuple[int, int]]:
    """First token span at or after ``start`` whose cleaned concatenation equals ``target``."""
    target_clean = target.lower().replace("_", "").replace(" ", "")
    if not target_clean:
        return None
    cleaned = [_clean_token(t).lower() for t in tokens]
    n = len(cleaned)
    for i in range(start, n):
        acc = ""
        for j in range(i, min(i + 6, n)):
            acc += cleaned[j]
            if acc == target_clean:
                return (i, j + 1)
            if len(acc) > len(target_clean):
                break
    return None


def _find_span_occurrence(tokens: List[str], target: str, occurrence: int) -> Optional[Tuple[int, int]]:
    pos = 0
    span = None
    for _ in range(occurrence + 1):
        span = _find_span(tokens, target, start=pos)
        if span is None:
            return None
        pos = span[1]
    return span


def _extend_with_class(mask: torch.Tensor, cleaned: List[str], end: int,
                       class_name: str, max_len: int) -> None:
    """Mark the class noun that directly follows a matched identifier."""
    target = class_name.lower().replace("_", "").replace(" ", "")
    acc, jj = "", end
    while jj < max_len and len(acc) < len(target):
        acc += cleaned[jj]
        jj += 1
    if acc == target:
        mask[end:jj] = 1.0


def identifier_spans(prompt: str, tokenizer, identifiers: Dict[str, str], max_len: int,
                     concept_classes: Optional[Dict[str, str]] = None) -> Dict[str, torch.Tensor]:
    """Per-adapter identifier-span indicators.

    Args:
        prompt: the prompt as encoded (triggers already substituted).
        tokenizer: the text encoder's tokenizer (FLUX: ``pipe.tokenizer_2``).
        identifiers: ``{designation: adapter}``; a designation is the trigger
            (``"sks04"``), or ``"trigger class"`` when triggers repeat, or
            ``"phrase@@k"`` for the *k*-th occurrence of a repeated phrase.
        max_len: text sequence length the masks are built at.
        concept_classes: ``{designation: class noun}``; the noun directly
            after the identifier joins the span.
    Returns:
        ``{adapter: (max_len,) float 0/1 tensor}``.
    """
    tok = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt")
    ids = tok["input_ids"][0].tolist()[:max_len]
    tokens = tokenizer.convert_ids_to_tokens(ids)
    cleaned = [_clean_token(t).lower() for t in tokens]

    # Claim-aware, in order of first appearance: an occurrence already owned
    # by an earlier designation is skipped.
    first_pos = {}
    for desig in identifiers:
        base = desig.rsplit("@@", 1)[0] if "@@" in desig else desig
        span = _find_span(tokens, base)
        first_pos[desig] = span[0] if span is not None else max_len + len(first_pos)
    claimed = torch.zeros(max_len, dtype=torch.bool)
    out: Dict[str, torch.Tensor] = {}
    for desig in sorted(identifiers, key=lambda d: first_pos[d]):
        adapter = identifiers[desig]
        mask = torch.zeros(max_len)
        if "@@" in desig:
            base, occ = desig.rsplit("@@", 1)
            span = _find_span_occurrence(tokens, base, int(occ))
            if span is not None and bool(claimed[span[0]:span[1]].any()):
                span = None
        else:
            pos, span = 0, None
            while True:
                cand = _find_span(tokens, desig, start=pos)
                if cand is None:
                    break
                if not bool(claimed[cand[0]:cand[1]].any()):
                    span = cand
                    break
                pos = cand[1]
        if span is not None:
            end = min(span[1], max_len)
            mask[span[0]:end] = 1.0
            class_name = (concept_classes or {}).get(desig)
            if class_name:
                _extend_with_class(mask, cleaned, span[1], class_name, max_len)
            claimed |= mask.bool()
        out[adapter] = mask
    return out


def char_offset_spans(prompt: str, tokenizer, identifiers: Dict[str, str], max_len: int,
                      concept_classes: Optional[Dict[str, str]] = None) -> Dict[str, torch.Tensor]:
    """Character-offset span matching for byte-level BPE tokenizers (Qwen-Image)."""
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    out: Dict[str, torch.Tensor] = {}
    for desig, adapter in identifiers.items():
        ident = desig.rsplit("@@", 1)[0] if "@@" in desig else desig
        phrase = ident
        if concept_classes and concept_classes.get(desig):
            phrase = f"{ident} {concept_classes[desig]}"
        lo = prompt.find(phrase)
        if lo < 0:
            lo = prompt.find(ident)
            phrase = ident
        if lo < 0:
            out[adapter] = torch.zeros(max_len)
            continue
        hi = lo + len(phrase)
        m = torch.zeros(max_len)
        for ti, (a, b) in enumerate(offsets):
            if ti >= max_len:
                break
            if a < hi and b > lo:
                m[ti] = 1.0
        out[adapter] = m
    return out
