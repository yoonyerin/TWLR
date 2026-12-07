#!/usr/bin/env python3
"""Benchmark evaluation: CLIP-T, Seg CLIP-I, Seg DINO-I and the segmentation-failure rate.

For each generated image, each prompted concept is localised with CLIPSeg;
the masked region is compared with the concept's reference photographs in
CLIP ViT-L/14 and DINOv2-base feature space (up to 5 references averaged).
Images where CLIPSeg finds no region for a concept are recorded as
segmentation failures; these spike exactly when generation degenerates, so
the failure rate doubles as a collapse detector.  Records are keyed by
``(key, prompt_idx, seed)`` so arms can be paired.

Reference layout: ``{ref_root}/{concept}/*.jpg|png`` (see scripts/prepare_refs.py).
ImageReward is added separately by scripts/add_imagereward.py, whose package
pins a different transformers version.

Example:
  python scripts/evaluate.py --dirs out/linear out/twlr --labels linear twlr \
      --prompts_json benchmarks/prompts_main.json --ref_root refs --out eval_main.json
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

log = logging.getLogger("twlr.evaluate")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _extract(o):
    if hasattr(o, "shape"):
        return o
    for k in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(o, k, None)
        if v is not None and hasattr(v, "shape"):
            return v
    return o.last_hidden_state[:, 0]


class CLIP:
    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        self.m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(DEVICE).eval()
        self.p = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    @torch.no_grad()
    def text(self, t):
        i = self.p(text=t, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        f = _extract(self.m.get_text_features(**i))
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()

    @torch.no_grad()
    def image(self, imgs):
        i = self.p(images=imgs if isinstance(imgs, list) else [imgs], return_tensors="pt").to(DEVICE)
        f = _extract(self.m.get_image_features(**i))
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


class DINO:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModel
        self.m = AutoModel.from_pretrained("facebook/dinov2-base").to(DEVICE).eval()
        self.p = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

    @torch.no_grad()
    def image(self, imgs):
        i = self.p(images=imgs if isinstance(imgs, list) else [imgs], return_tensors="pt").to(DEVICE)
        f = self.m(**i).last_hidden_state[:, 0]
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


class CLIPSeg:
    def __init__(self):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        self.p = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
        self.m = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(DEVICE).eval()

    @torch.no_grad()
    def segment(self, img, concept):
        i = self.p(text=[concept.replace("_", " ")], images=[img], padding=True, return_tensors="pt").to(DEVICE)
        return torch.sigmoid(self.m(**i).logits.squeeze(0))


def seg_score(img, concept, encoder, seg, ref_feat):
    """Similarity of the CLIPSeg-masked region to the concept reference; None = segmentation failure."""
    probs = seg.segment(img, concept).cpu()
    binary = probs > 0.5
    if binary.float().mean().item() < 0.001:
        return None
    ih, iw = img.size[1], img.size[0]
    mask = F.interpolate(binary[None, None].float(), size=(ih, iw), mode="nearest").squeeze().bool()
    arr = np.array(img).astype(np.float32)
    masked = (arr * mask.numpy()[..., None]).astype(np.uint8)
    feat = encoder.image(Image.fromarray(masked)).reshape(-1)
    feat = feat / (np.linalg.norm(feat) + 1e-6)
    return float(np.dot(feat, ref_feat))


def parse_meta(method_dir: Path):
    """``{(prompt_idx, key): (concepts, prompt)}``; the metadata prompt is authoritative."""
    m = {}
    for f in sorted(method_dir.glob("metadata_rank*.jsonl")):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            m[(rec["prompt_index"], rec["key"])] = (rec.get("selected_loras", []), rec.get("prompt"))
    return m


def eval_dir(method_dir: Path, prompts, clip, dino, seg, refs_clip, refs_dino):
    cmap = parse_meta(method_dir)
    records = []
    for key, plist in prompts.items():
        d = method_dir / key
        if not d.exists():
            continue
        for p_dir in sorted(d.iterdir()):
            if not p_dir.is_dir():
                continue
            pidx = int(p_dir.name.replace("prompt", ""))
            concepts, meta_prompt = cmap.get((pidx, key), ([], None))
            prompt = meta_prompt or (plist[pidx] if pidx < len(plist) else None)
            if not concepts or not prompt:
                continue
            t_emb = clip.text([prompt]).reshape(-1)
            for img_path in sorted(p_dir.glob("*.png")):
                img = Image.open(img_path).convert("RGB")
                i_emb = clip.image(img).reshape(-1)
                sc, sd = [], []
                for c in concepts:
                    if c in refs_clip:
                        v = seg_score(img, c, clip, seg, refs_clip[c])
                        if v is not None:
                            sc.append(v)
                    if c in refs_dino:
                        v = seg_score(img, c, dino, seg, refs_dino[c])
                        if v is not None:
                            sd.append(v)
                records.append({
                    "key": key, "prompt_idx": pidx, "seed": img_path.stem, "prompt": prompt,
                    "clip_t": float(np.dot(t_emb, i_emb)),
                    "seg_clip_i": float(np.mean(sc)) if sc else None,
                    "seg_dino_i": float(np.mean(sd)) if sd else None,
                    "img_path": str(img_path), "concepts": concepts,
                })
    return records


def load_refs(clip, dino, concepts, ref_root: Path):
    r_clip, r_dino = {}, {}
    for c in concepts:
        d = ref_root / c
        if not d.exists():
            log.warning("no reference folder for %s under %s", c, ref_root)
            continue
        imgs = [Image.open(p).convert("RGB") for p in sorted(d.iterdir())
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")][:5]
        if not imgs:
            continue
        r_clip[c] = clip.image(imgs).mean(axis=0)
        r_clip[c] /= np.linalg.norm(r_clip[c]) + 1e-6
        r_dino[c] = dino.image(imgs).mean(axis=0)
        r_dino[c] /= np.linalg.norm(r_dino[c]) + 1e-6
    return r_clip, r_dino


def summarize(records, name):
    per = defaultdict(lambda: defaultdict(list))
    for r in records:
        s = per[r["key"]]
        s["clip_t"].append(r["clip_t"])
        if r["seg_clip_i"] is not None:
            s["seg_clip_i"].append(r["seg_clip_i"])
        if r["seg_dino_i"] is not None:
            s["seg_dino_i"].append(r["seg_dino_i"])
    print(f"\n=== {name} ===")
    print(f"{'scenario':<28} {'n':>4} {'segN':>5} {'CLIP-T':>8} {'SegCLIP':>8} {'SegDINO':>8} {'segfail':>8}")
    rows = list(per.items()) + [("ALL", {
        "clip_t": [r["clip_t"] for r in records],
        "seg_clip_i": [r["seg_clip_i"] for r in records if r["seg_clip_i"] is not None],
        "seg_dino_i": [r["seg_dino_i"] for r in records if r["seg_dino_i"] is not None]})]
    for k, s in rows:
        if not s["clip_t"]:
            continue
        n, nseg = len(s["clip_t"]), len(s["seg_dino_i"])
        print(f"{k:<28} {n:>4} {nseg:>5} {np.mean(s['clip_t']):>8.4f} "
              f"{(np.mean(s['seg_clip_i']) if s['seg_clip_i'] else float('nan')):>8.4f} "
              f"{(np.mean(s['seg_dino_i']) if s['seg_dino_i'] else float('nan')):>8.4f} "
              f"{1 - nseg / n:>8.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True, help="generation output folders")
    ap.add_argument("--labels", nargs="+", required=True, help="one label per folder")
    ap.add_argument("--prompts_json", required=True)
    ap.add_argument("--ref_root", required=True, help="{ref_root}/{concept}/*.jpg|png")
    ap.add_argument("--out", default="eval_out.json")
    args = ap.parse_args()
    if len(args.dirs) != len(args.labels):
        ap.error("--dirs and --labels must have the same length")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    prompts = json.load(open(args.prompts_json))
    all_concepts = set()
    for d in args.dirs:
        for concepts, _p in parse_meta(Path(d)).values():
            all_concepts.update(concepts)
    log.info("%d unique concepts", len(all_concepts))
    log.info("loading CLIP, DINOv2, CLIPSeg")
    clip, dino, seg = CLIP(), DINO(), CLIPSeg()
    refs_clip, refs_dino = load_refs(clip, dino, all_concepts, Path(args.ref_root))

    all_data = {}
    for d, lbl in zip(args.dirs, args.labels):
        log.info("scoring %s", lbl)
        all_data[lbl] = eval_dir(Path(d), prompts, clip, dino, seg, refs_clip, refs_dino)
    with open(args.out, "w") as f:
        json.dump(all_data, f, indent=2)
    for lbl, recs in all_data.items():
        summarize(recs, lbl)
    log.info("saved %s", args.out)


if __name__ == "__main__":
    main()
