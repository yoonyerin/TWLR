"""TWLR: Token-Wise Exclusive LoRA Routing.

Official implementation of *One Adapter per Token: Plug-and-Play
Multi-Concept LoRA Composition on Multimodal Diffusion Transformers*
(AAAI 2027).  Training-free composition of independently trained subject
LoRAs on MMDiT backbones: every adapted layer applies one owner per token at
native scale, the prompt decides the owners of the words, and a short Layout
Preview with an Overlap Gate decides the owners of the image patches.
"""
from .adapters import (PAPER_ADAPTERS_REPO, AdapterPool, designations,
                       download_paper_adapters, load_trigger_map, rewrite_prompt)
from .compose import ComposeResult, TWLRComposer, load_pipeline
from .gate import GateDecision, hdr_region, histogram_intersection, overlap_coefficient, overlap_gate
from .ports import ARCH, install_probe_arch, restore_probe_arch
from .probe import AttentionProbe, install_probe, maps_from_attention, restore_probe
from .routing import (RoutingContext, build_exclusive_masks, exclusive_text_masks,
                      install_routing, random_partition, restore_routing, stream_of_flux)
from .spans import char_offset_spans, identifier_spans

__version__ = "1.0.0"
__all__ = [
    "ARCH", "AdapterPool", "AttentionProbe", "ComposeResult", "GateDecision",
    "PAPER_ADAPTERS_REPO", "RoutingContext", "TWLRComposer", "build_exclusive_masks",
    "char_offset_spans", "designations", "download_paper_adapters", "exclusive_text_masks",
    "hdr_region", "histogram_intersection", "identifier_spans", "install_probe",
    "install_probe_arch", "install_routing", "load_pipeline", "load_trigger_map",
    "maps_from_attention", "overlap_coefficient", "overlap_gate", "random_partition",
    "restore_probe", "restore_probe_arch", "restore_routing", "rewrite_prompt",
    "stream_of_flux",
]
