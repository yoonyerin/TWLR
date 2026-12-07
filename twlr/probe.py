"""The Layout Preview (paper Sec. 3.3, Eq. 2) for FLUX.

A short generation is run at the target seed with routing off and the named
adapters merged at equal weight.  A probe attention processor records, at the
chosen blocks, how strongly each image token attends to each text token
(the image-query x text-key quadrant of the joint attention, averaged over
heads and steps).  Each named subject's soft layout map is then pooled from
its identifier-token columns:

    A_k(p) = mean_{t in S_k} A_VL[p, t]                         (Eq. 2)
    m_k(p) = sigmoid(kappa * (A_k(p) / max_p A_k(p) - tau_s))

The preview image is discarded; only the maps feed the Overlap Gate and the
synthesis pass.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn.functional as F


class AttentionProbe:
    """Attention processor that records A_VL and defers the math to SDPA.

    LoRA projections still run through the native PEFT calls, so the preview
    trajectory is a plain merged generation; only the bookkeeping differs.
    """

    def __init__(self, block_idx: int, storage: dict, probe_blocks: Iterable[int]):
        self.block_idx = block_idx
        self.storage = storage
        self.active = block_idx in set(probe_blocks)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, image_rotary_emb=None):
        bsz = (hidden_states if encoder_hidden_states is None
               else encoder_hidden_states).shape[0]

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
            q = torch.cat([eq, q], dim=2)
            k = torch.cat([ek, k], dim=2)
            v = torch.cat([ev, v], dim=2)

        if image_rotary_emb is not None:
            from diffusers.models.embeddings import apply_rotary_emb
            q = apply_rotary_emb(q, image_rotary_emb)
            k = apply_rotary_emb(k, image_rotary_emb)

        if self.active and txt_len > 0:
            with torch.no_grad():
                scale = hd ** -0.5
                # image queries x text keys only; the full matrix is not needed
                q_img = q[:, :, txt_len:, :].float()
                k_txt = k[:, :, :txt_len, :].float()
                logits = torch.matmul(q_img * scale, k_txt.transpose(-2, -1))
                # softmax over the text slice is a relative saliency, which is
                # all the rank-based masks need
                a = F.softmax(logits, dim=-1).mean(dim=(0, 1))
                key = f"avl_{self.block_idx}"
                if key in self.storage:
                    self.storage[key] += a
                    self.storage[f"n_{self.block_idx}"] += 1
                else:
                    self.storage[key] = a.clone()
                    self.storage[f"n_{self.block_idx}"] = 1

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask,
                                             dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(bsz, -1, attn.heads * hd).to(q.dtype)

        if encoder_hidden_states is not None:
            text_out, img_out = out[:, :txt_len], out[:, txt_len:]
            img_out = attn.to_out[0](img_out)
            img_out = attn.to_out[1](img_out)
            text_out = attn.to_add_out(text_out)
            return img_out, text_out
        return out


def install_probe(pipe, probe_blocks: Iterable[int]) -> Tuple[dict, dict]:
    """Install the probe on every dual-stream block; returns (storage, handle)."""
    blocks = pipe.transformer.transformer_blocks
    storage: dict = {}
    originals = {}
    for b in range(len(blocks)):
        originals[b] = blocks[b].attn.get_processor()
        blocks[b].attn.set_processor(AttentionProbe(b, storage, probe_blocks))
    return storage, originals


def restore_probe(pipe, handle: dict) -> None:
    for b, proc in handle.items():
        pipe.transformer.transformer_blocks[b].attn.set_processor(proc)


def maps_from_attention(storage: dict, probe_blocks: Iterable[int],
                        token_idx: Dict[str, List[int]],
                        tau_s: float = 0.3, kappa: float = 10.0,
                        grid_hw: Tuple[int, int] = (32, 32)) -> Dict[str, torch.Tensor]:
    """Pool the recorded attention into one soft layout map per adapter.

    Args:
        storage: what :func:`install_probe` filled during the preview.
        probe_blocks: blocks whose attention is summed.
        token_idx: ``{adapter: [identifier token columns]}``.
        tau_s, kappa: the fixed sharpening of Eq. 2.
        grid_hw: packed-latent grid, ``(res // 16, res // 16)``.
    Returns:
        ``{adapter: (H, W) float map in [0, 1]}``.
    """
    avl = None
    for b in probe_blocks:
        key = f"avl_{b}"
        if key not in storage:
            continue
        a = storage[key] / max(storage[f"n_{b}"], 1)
        avl = a if avl is None else avl + a
    if avl is None:
        return {}
    img_len = avl.shape[0]
    hg, wg = grid_hw
    if hg * wg != img_len:
        raise ValueError(f"grid {grid_hw} does not match {img_len} image tokens")
    maps = {}
    for name, idxs in token_idx.items():
        if not idxs:
            continue
        col = avl[:, idxs].mean(dim=1)
        col = col / (col.max() + 1e-8)
        maps[name] = torch.sigmoid(kappa * (col - tau_s)).reshape(hg, wg)
    return maps
