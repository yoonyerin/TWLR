"""High-level API: compose several subject LoRAs in one prompt with TWLR.

    >>> from twlr import load_pipeline, AdapterPool, TWLRComposer
    >>> pipe = load_pipeline("flux")
    >>> composer = TWLRComposer(pipe, AdapterPool("adapters/"))
    >>> result = composer.generate("A photo of cat on the left and clock on the right.", seed=406)
    >>> result.image.save("cat_clock.png"); print(result.gate.state, result.concepts)

One call runs the three stages of the method (paper Sec. 3): the prompt
calls the adapters and binds the words, the Layout Preview and the Overlap
Gate decide the image-side ownership, and the synthesis pass regenerates at
the same seed under the exclusive composition rule.  The baselines the paper
compares against (linear merge, LoRA Switch, the adapter-free base) share
the same prompt rewriting and seeds so that comparisons are paired.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .adapters import AdapterPool, designations
from .gate import DEFAULT_THRESHOLD, GateDecision, overlap_gate
from .ports import ARCH, install_probe_arch, restore_probe_arch
from .routing import (RoutingContext, build_exclusive_masks, exclusive_text_masks,
                      install_routing, random_partition, restore_routing)
from .probe import maps_from_attention

log = logging.getLogger(__name__)


def load_pipeline(arch: str = "flux", model_id: Optional[str] = None,
                  cpu_offload: bool = False, device: str = "cuda",
                  dtype=torch.bfloat16):
    """Load the diffusers pipeline for ``arch`` (``flux`` / ``sd35`` / ``qwen``).

    ``cpu_offload`` keeps only the active component on the GPU (a FLUX.1-dev
    run then fits in about 30 GB); Qwen-Image always offloads.
    """
    import diffusers
    spec = ARCH[arch]
    cls = getattr(diffusers, spec["pipeline"])
    pipe = cls.from_pretrained(model_id or spec["model_id"], torch_dtype=dtype)
    if arch == "qwen" or cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    return pipe


@dataclass
class ComposeResult:
    image: object
    prompt: str
    rewritten: str
    concepts: List[str]
    seed: int
    mode: str
    mask_source: Optional[str] = None       # 'attn' | 'random' | None
    gate: Optional[GateDecision] = None
    coverage: Dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0


class TWLRComposer:
    """Two-pass TWLR composition on one loaded pipeline.

    Args:
        pipe: a pipeline from :func:`load_pipeline`.
        pool: the :class:`AdapterPool` the prompts draw from.
        arch: backbone key of :data:`twlr.ports.ARCH`.
        resolution: square output size; the layout grid is ``resolution / 16``.
        max_seq: text sequence length (FLUX.1-dev: 512).
        probe_blocks: blocks whose attention feeds the Layout Preview.
        tau: winner-take-all confidence threshold on the image side.
        tau_s, kappa: map sharpening of Eq. 2.
        gate_threshold: Overlap Gate threshold on the HDR overlap ``c``.
        device: device of the random generators.
    """

    def __init__(self, pipe, pool: AdapterPool, arch: str = "flux",
                 resolution: int = 512, max_seq: int = 512,
                 probe_blocks: Optional[List[int]] = None, tau: float = 0.3,
                 tau_s: float = 0.3, kappa: float = 10.0,
                 gate_threshold: float = DEFAULT_THRESHOLD, device: str = "cuda"):
        self.pipe = pipe
        self.pool = pool
        self.arch = arch
        self.spec = ARCH[arch]
        self.resolution = resolution
        self.max_seq = max_seq
        self.probe_blocks = list(probe_blocks or self.spec["probe_blocks"])
        self.tau = tau
        self.tau_s = tau_s
        self.kappa = kappa
        self.gate_threshold = gate_threshold
        self.device = device
        self.tokenizer = getattr(pipe, self.spec["tokenizer_attr"])
        self.stream_fn = self.spec["stream_of"]
        self.span_fn = self.spec["span_fn"]

    # ---------------- shared pieces ----------------

    def _gen_kwargs(self, steps: int, guidance: float) -> dict:
        kw = {"num_inference_steps": steps, "height": self.resolution, "width": self.resolution}
        if self.arch == "qwen":
            kw.update(true_cfg_scale=guidance, negative_prompt=" ")
        else:
            kw.update(guidance_scale=guidance, max_sequence_length=self.max_seq)
        return kw

    def _run(self, prompt: str, seed: int, steps: int, guidance: float, callback=None):
        gen = torch.Generator(self.device).manual_seed(int(seed))
        kw = dict(prompt=prompt, generator=gen, **self._gen_kwargs(steps, guidance))
        if callback is not None:
            kw["callback_on_step_end"] = callback
        return self.pipe(**kw).images[0]

    def prepare(self, prompt: str):
        """Rewrite the prompt, load the called adapters, build identifier spans."""
        rewritten, used = self.pool.rewrite(prompt)
        concepts = [c for c, _ in used]
        if not concepts:
            raise ValueError(f"no known concept in prompt: {prompt!r}")
        self.pool.load(self.pipe, concepts)
        identifiers, classes = designations(used, self.pool.trigger_map, prompt)
        spans = self.span_fn(rewritten, self.tokenizer, identifiers, self.max_seq,
                             concept_classes=classes)
        token_idx = {a: spans[a].nonzero().squeeze(-1).tolist() for a in spans}
        return rewritten, concepts, spans, token_idx

    def warmup(self, steps: int = 28, guidance: float = 3.5) -> None:
        """One discarded generation: removes cold-start kernel nondeterminism
        before byte-exact comparisons."""
        self._run("a photo of a cat", 0, steps, guidance)

    # ---------------- the method ----------------

    def preview(self, rewritten: str, token_idx: Dict[str, List[int]], seed: int,
                preview_steps: int, guidance: float) -> Dict[str, torch.Tensor]:
        """The Layout Preview: a short merged generation whose attention is read."""
        storage, handle = install_probe_arch(self.pipe, set(self.probe_blocks), self.arch)
        try:
            self._run(rewritten, seed, preview_steps, guidance)
        finally:
            restore_probe_arch(self.pipe, handle)
        g = self.resolution // 16
        return maps_from_attention(storage, self.probe_blocks, token_idx,
                                   tau_s=self.tau_s, kappa=self.kappa, grid_hw=(g, g))

    @torch.no_grad()
    def generate(self, prompt: str, seed: int, steps: int = 28, guidance: float = 3.5,
                 preview_steps: int = 8, mask_source: str = "auto",
                 scope: str = "all", null_control: bool = False,
                 merge_weight: Optional[float] = None) -> ComposeResult:
        """Compose with TWLR.

        Args:
            prompt: plain prompt naming the concepts.
            seed: seed of both passes (and of the Random Split draw).
            steps, guidance: synthesis-pass sampler settings.
            preview_steps: Layout Preview length; ``0`` uses ``steps``.
            mask_source: ``auto`` (the method: Overlap Gate decides),
                ``attn`` (Layout Preview always), ``random`` (Random Split
                only).
            scope: ``all``, or ``ffn`` / ``attn`` for the coverage ablation.
            null_control: install the wrappers but apply no masks; the
                output must equal the linear merge byte for byte.
            merge_weight: weight of the preview's merge; default ``1/K``.
        """
        t0 = time.perf_counter()
        rewritten, concepts, spans, token_idx = self.prepare(prompt)
        k = len(concepts)
        w = merge_weight if merge_weight is not None else 1.0 / k
        self.pipe.set_adapters(concepts, [w] * k)

        names = sorted(a for a, idx in token_idx.items() if idx)
        n_img = (self.resolution // 16) ** 2
        gate = None
        source = None
        if null_control:
            ctx = RoutingContext()
            ctx.null_w = 1.0
            coverage = {}
        else:
            if mask_source == "random":
                img_m = random_partition(names, n_img, seed)
                txt_m = exclusive_text_masks(spans, names, self.max_seq)
                source = "random"
            else:
                maps = self.preview(rewritten, token_idx, seed, preview_steps or steps, guidance)
                img_m, txt_m = build_exclusive_masks(maps, spans, tau=self.tau, txt_len=self.max_seq)
                source = "attn"
                if mask_source == "auto":
                    gate = overlap_gate(maps, threshold=self.gate_threshold)
                    if gate.fused:
                        img_m = random_partition(sorted(img_m), n_img, seed)
                        source = "random"
                elif mask_source != "attn":
                    raise ValueError(f"unknown mask_source {mask_source!r}")
            ctx = RoutingContext()
            if scope == "all":
                # full-strength updates inside their own regions
                self.pipe.set_adapters(concepts, [1.0] * k)
            else:
                # scoped ablation: unwrapped layers stay at the merge weight
                ctx.scale_mult = 1.0 / w
            ctx.set_masks(img_m, txt_m)
            coverage = {a: float(m.mean()) for a, m in img_m.items()}

        handle = install_routing(self.pipe, ctx, scope=scope, stream_fn=self.stream_fn)
        try:
            image = self._run(rewritten, seed, steps, guidance)
        finally:
            restore_routing(handle)
            self.pipe.set_adapters(concepts, [w] * k)
        if self.arch == "qwen":
            torch.cuda.empty_cache()
        return ComposeResult(image, prompt, rewritten, concepts, seed,
                             mode="null" if null_control else "twlr",
                             mask_source=source, gate=gate, coverage=coverage,
                             seconds=time.perf_counter() - t0)

    # ---------------- baselines (same prompts, same seeds) ----------------

    @torch.no_grad()
    def generate_linear(self, prompt: str, seed: int, steps: int = 28, guidance: float = 3.5,
                        weight: Optional[float] = None) -> ComposeResult:
        """Linear merge at weight ``1/K`` (``weight=0.0`` gives the adapter-free base)."""
        t0 = time.perf_counter()
        rewritten, concepts, _spans, _idx = self.prepare(prompt)
        w = (1.0 / len(concepts)) if weight is None else weight
        self.pipe.set_adapters(concepts, [w] * len(concepts))
        image = self._run(rewritten, seed, steps, guidance)
        return ComposeResult(image, prompt, rewritten, concepts, seed,
                             mode="base" if w == 0.0 else "linear",
                             seconds=time.perf_counter() - t0)

    @torch.no_grad()
    def generate_switch(self, prompt: str, seed: int, steps: int = 28, guidance: float = 3.5,
                        switch_step: int = 5, switch_scale: float = 0.8) -> ComposeResult:
        """LoRA Switch (Zhong et al., 2024) at its official hyperparameters."""
        t0 = time.perf_counter()
        rewritten, concepts, _spans, _idx = self.prepare(prompt)
        names = list(concepts)
        callback = None
        if len(names) > 1:
            def callback(pipe_self, step_i, timestep, kwargs, _n=names):
                idx = ((step_i + 1) // switch_step) % len(_n)
                pipe_self.set_adapters([_n[idx]], [switch_scale])
                return kwargs
        self.pipe.set_adapters([names[0]], [switch_scale])
        try:
            image = self._run(rewritten, seed, steps, guidance, callback=callback)
        finally:
            self.pipe.set_adapters(concepts, [1.0 / len(concepts)] * len(concepts))
        return ComposeResult(image, prompt, rewritten, concepts, seed, mode="switch",
                             seconds=time.perf_counter() - t0)
