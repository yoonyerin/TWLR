"""Backbone registry and ports: FLUX.1-dev (primary), SD3.5-medium, Qwen-Image.

Porting TWLR to a new MMDiT backbone needs two things: a rule that maps each
adapted module name to the token stream it carries, and an attention probe
that matches the backbone's joint-attention layout.  Verified layout facts:

* FLUX ``FluxTransformerBlock``: dual-stream attention and FFNs, then
  single-stream blocks over the concatenation ``[TEXT, IMAGE]``.
* SD3 ``JointTransformerBlock``: ``attn.{to_q,to_k,to_v,to_out.0}`` (image),
  ``attn.{add_q_proj,add_k_proj,add_v_proj,to_add_out}`` (text), ``ff``
  (image), ``ff_context`` (text).  Joint order ``[IMAGE, TEXT]``, the
  opposite of FLUX.  The text axis is ``[CLIP(77) | T5]``; identifier spans
  live in the T5 part.
* ``QwenImageTransformerBlock``: ``attn.{to_q,...}`` (image),
  ``attn.{add_q_proj,...}`` (text), ``img_mlp`` / ``txt_mlp`` FFNs.  Joint
  order ``[TEXT, IMAGE]`` like FLUX; byte-level BPE tokenizer.

Each port must pass the same gates as the primary backbone before any
comparison: a byte-exact null control and a measurable single-adapter lift.
"""
from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.nn.functional as F

from .probe import AttentionProbe
from .routing import stream_of_flux
from .spans import char_offset_spans, identifier_spans


# ---------------- stream rules ----------------

def stream_of_sd35(name: str) -> Optional[str]:
    if ".ff_context." in name:
        return "txt"
    if ".ff." in name:
        return "img"
    if ".attn.add_" in name or name.endswith(".attn.to_add_out"):
        return "txt"
    if ".attn.to_" in name:
        return "img"
    return None


def stream_of_qwen(name: str) -> Optional[str]:
    if ".txt_mlp." in name:
        return "txt"
    if ".img_mlp." in name:
        return "img"
    if ".attn.add_" in name or name.endswith(".attn.to_add_out"):
        return "txt"
    if ".attn.to_" in name:
        return "img"
    return None


# ---------------- attention probes ----------------

class SD3AttentionProbe:
    """Joint-attention probe for SD3.5 (concatenation order [IMAGE, TEXT])."""

    def __init__(self, block_idx: int, storage: dict, probe_blocks: Iterable[int]):
        self.block_idx = block_idx
        self.storage = storage
        self.active = block_idx in set(probe_blocks)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, *args, **kwargs):
        bsz = hidden_states.shape[0]
        img_len = hidden_states.shape[1]
        q = attn.to_q(hidden_states)
        k = attn.to_k(hidden_states)
        v = attn.to_v(hidden_states)
        hd = k.shape[-1] // attn.heads
        q = q.view(bsz, -1, attn.heads, hd).transpose(1, 2)
        k = k.view(bsz, -1, attn.heads, hd).transpose(1, 2)
        v = v.view(bsz, -1, attn.heads, hd).transpose(1, 2)
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        txt_len = 0
        if encoder_hidden_states is not None:
            eq = attn.add_q_proj(encoder_hidden_states)
            ek = attn.add_k_proj(encoder_hidden_states)
            ev = attn.add_v_proj(encoder_hidden_states)
            eq = eq.view(bsz, -1, attn.heads, hd).transpose(1, 2)
            ek = ek.view(bsz, -1, attn.heads, hd).transpose(1, 2)
            ev = ev.view(bsz, -1, attn.heads, hd).transpose(1, 2)
            if attn.norm_added_q is not None:
                eq = attn.norm_added_q(eq)
            if attn.norm_added_k is not None:
                ek = attn.norm_added_k(ek)
            txt_len = eq.shape[2]
            q = torch.cat([q, eq], dim=2)
            k = torch.cat([k, ek], dim=2)
            v = torch.cat([v, ev], dim=2)

        if self.active and txt_len > 0:
            with torch.no_grad():
                q_img = q[:, :, :img_len, :].float()
                k_txt = k[:, :, img_len:, :].float()
                logits = torch.einsum("bhid,bhjd->bhij", q_img, k_txt) / (hd ** 0.5)
                a = F.softmax(logits, dim=-1).mean(dim=(0, 1))
                a = a[:, 77:].cpu()          # keep the T5 columns of [CLIP(77) | T5]
                key = f"avl_{self.block_idx}"
                self.storage[key] = self.storage.get(key, 0) + a
                self.storage[f"n_{self.block_idx}"] = self.storage.get(f"n_{self.block_idx}", 0) + 1

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(bsz, -1, attn.heads * hd).to(q.dtype)
        img_out, txt_out = out[:, :img_len], out[:, img_len:]
        img_out = attn.to_out[0](img_out)
        img_out = attn.to_out[1](img_out)
        if encoder_hidden_states is not None:
            if not attn.context_pre_only:
                txt_out = attn.to_add_out(txt_out)
            return img_out, txt_out
        return img_out


class QwenAttentionProbe:
    """Joint-attention probe for Qwen-Image (order [TEXT, IMAGE], joint RoPE)."""

    def __init__(self, block_idx: int, storage: dict, probe_blocks: Iterable[int]):
        self.block_idx = block_idx
        self.storage = storage
        self.active = block_idx in set(probe_blocks)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 encoder_hidden_states_mask=None, attention_mask=None,
                 image_rotary_emb=None, **kwargs):
        from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen
        img, txt = hidden_states, encoder_hidden_states
        img_q = attn.to_q(img).unflatten(-1, (attn.heads, -1))
        img_k = attn.to_k(img).unflatten(-1, (attn.heads, -1))
        img_v = attn.to_v(img).unflatten(-1, (attn.heads, -1))
        txt_q = attn.add_q_proj(txt).unflatten(-1, (attn.heads, -1))
        txt_k = attn.add_k_proj(txt).unflatten(-1, (attn.heads, -1))
        txt_v = attn.add_v_proj(txt).unflatten(-1, (attn.heads, -1))
        if attn.norm_q is not None:
            img_q = attn.norm_q(img_q)
        if attn.norm_k is not None:
            img_k = attn.norm_k(img_k)
        if attn.norm_added_q is not None:
            txt_q = attn.norm_added_q(txt_q)
        if attn.norm_added_k is not None:
            txt_k = attn.norm_added_k(txt_k)
        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_q = apply_rotary_emb_qwen(img_q, img_freqs, use_real=False)
            img_k = apply_rotary_emb_qwen(img_k, img_freqs, use_real=False)
            txt_q = apply_rotary_emb_qwen(txt_q, txt_freqs, use_real=False)
            txt_k = apply_rotary_emb_qwen(txt_k, txt_freqs, use_real=False)
        txt_len = txt_q.shape[1]
        q = torch.cat([txt_q, img_q], dim=1)
        k = torch.cat([txt_k, img_k], dim=1)
        v = torch.cat([txt_v, img_v], dim=1)

        # skip the near-empty negative prompt of the true-CFG pass
        if self.active and txt_len > 10:
            with torch.no_grad():
                q_img = q[:, txt_len:, :, :].float()       # (B, S, H, D)
                k_txt = k[:, :txt_len, :, :].float()
                hd = q_img.shape[-1]
                logits = torch.einsum("bihd,bjhd->bhij", q_img, k_txt) / (hd ** 0.5)
                a = F.softmax(logits, dim=-1).mean(dim=(0, 1)).cpu()
                key = f"avl_{self.block_idx}"
                self.storage[key] = self.storage.get(key, 0) + a
                self.storage[f"n_{self.block_idx}"] = self.storage.get(f"n_{self.block_idx}", 0) + 1

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).to(img.dtype)
        txt_out, img_out = out[:, :txt_len], out[:, txt_len:]
        img_out = attn.to_out[0](img_out)
        img_out = attn.to_out[1](img_out)
        txt_out = attn.to_add_out(txt_out)
        return img_out, txt_out


# ---------------- install / restore ----------------

_PROBES = {"flux": AttentionProbe, "sd35": SD3AttentionProbe, "qwen": QwenAttentionProbe}


def install_probe_arch(pipe, probe_blocks: Iterable[int], arch: str):
    """Install the right probe for ``arch``; returns ``(storage, handle)``."""
    storage: dict = {}
    originals = {}
    cls = _PROBES[arch]
    for b, blk in enumerate(pipe.transformer.transformer_blocks):
        # SD3's final block is context_pre_only (different return contract);
        # leave its processor untouched
        if getattr(blk, "context_pre_only", False):
            continue
        originals[b] = blk.attn.get_processor()
        blk.attn.set_processor(cls(b, storage, probe_blocks))
    return storage, originals


def restore_probe_arch(pipe, handle: dict) -> None:
    for b, proc in handle.items():
        pipe.transformer.transformer_blocks[b].attn.set_processor(proc)


# ---------------- registry ----------------

ARCH = {
    "flux": {
        "model_id": "black-forest-labs/FLUX.1-dev",
        "pipeline": "FluxPipeline",
        "stream_of": stream_of_flux,
        "tokenizer_attr": "tokenizer_2",         # T5
        "span_fn": identifier_spans,
        "guidance_kwarg": "guidance_scale",
        "gen_kwargs": dict(num_inference_steps=28, guidance_scale=3.5,
                           max_sequence_length=512),
        "probe_blocks": [14],                     # of 19 dual-stream blocks
    },
    "sd35": {
        "model_id": "stabilityai/stable-diffusion-3.5-medium",
        "pipeline": "StableDiffusion3Pipeline",
        "stream_of": stream_of_sd35,
        "tokenizer_attr": "tokenizer_3",         # T5; span matching as on FLUX
        "span_fn": identifier_spans,
        "guidance_kwarg": "guidance_scale",
        "gen_kwargs": dict(num_inference_steps=28, guidance_scale=4.5,
                           max_sequence_length=256),
        "probe_blocks": [11],                     # mid-depth default
    },
    "qwen": {
        "model_id": "Qwen/Qwen-Image",
        "pipeline": "QwenImagePipeline",
        "stream_of": stream_of_qwen,
        "tokenizer_attr": "tokenizer",
        "span_fn": char_offset_spans,            # byte-level BPE needs char offsets
        "guidance_kwarg": "true_cfg_scale",
        "gen_kwargs": dict(num_inference_steps=28, true_cfg_scale=4.0),
        "probe_blocks": [30],                     # of 60 blocks; mid-depth default
    },
}
