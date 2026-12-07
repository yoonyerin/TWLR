"""Adapter pool: trigger ledger, prompt rewriting, loading and downloads.

An adapter pool is a directory of standard ``diffusers`` DreamBooth LoRAs,
one sub-directory per concept, plus a tab-separated ledger::

    lora_root/
      trigger_map.tsv                 concept <TAB> trigger <TAB> class
      car_A/pytorch_lora_weights.safetensors
      cat/pytorch_lora_weights.safetensors
      ...

Prompts name concepts in plain words (``"A photo of car_A car and cat"``);
:func:`rewrite_prompt` substitutes each concept's trained trigger
(``"sks04 car"``) before encoding and reports which adapters the prompt
calls.  An adapter the prompt never names receives no span, no mask and no
update, which is what makes the output independent of the pool size.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

WEIGHT_NAME = "pytorch_lora_weights.safetensors"

#: Hugging Face Hub repository holding the paper's 30 subject adapters.
PAPER_ADAPTERS_REPO = "yemoo/twlr-flux-dreambooth-adapters"

TriggerMap = Dict[str, Tuple[str, str]]     # concept -> (trigger, class)


def load_trigger_map(path) -> TriggerMap:
    """Read ``trigger_map.tsv``; a missing class column means the trigger is the whole designation."""
    out: TriggerMap = {}
    with open(path) as f:
        header = next(f)
        if not header.lower().startswith("concept"):
            f.seek(0)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[0]:
                out[parts[0]] = (parts[1], parts[2])
            elif len(parts) == 2 and parts[0]:
                out[parts[0]] = (parts[1], "")
    return out


def rewrite_prompt(prompt: str, trigger_map: TriggerMap) -> Tuple[str, List[Tuple[str, str]]]:
    """Replace concept names with their trained triggers.

    Longer names are matched first (``car_A`` before ``car``); the
    ``"concept class"`` pattern is preferred so ``"car_A car"`` becomes
    ``"sks04 car"`` in one step, and a bare ``"car_A"`` becomes
    ``"sks04 car"`` as well.
    Returns ``(rewritten_prompt, [(concept, trigger), ...])`` in match order.
    """
    used: List[Tuple[str, str]] = []
    rewritten = prompt
    for concept in sorted(trigger_map.keys(), key=lambda x: -len(x)):
        trigger, class_name = trigger_map[concept]
        variants = [re.escape(concept)]
        if "_" in concept:
            variants.append(re.escape(concept.replace("_", " ")))
        alt = "(?:" + "|".join(variants) + ")"
        replacement = f"{trigger} {class_name}".strip()
        if class_name:
            with_class = re.compile(r"\b" + alt + r"\s+" + re.escape(class_name) + r"\b", re.IGNORECASE)
            if with_class.search(rewritten):
                rewritten = with_class.sub(replacement, rewritten)
                used.append((concept, trigger))
                continue
        bare = re.compile(r"\b" + alt + r"\b", re.IGNORECASE)
        if bare.search(rewritten):
            rewritten = bare.sub(replacement, rewritten)
            used.append((concept, trigger))
    seen, dedup = set(), []
    for c, t in used:
        if c not in seen:
            seen.add(c)
            dedup.append((c, t))
    return rewritten, dedup


def designations(used: List[Tuple[str, str]], trigger_map: TriggerMap,
                 prompt: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Map each called adapter to the phrase that designates it in the prompt.

    Returns ``(identifiers, classes)`` for :func:`twlr.spans.identifier_spans`:
    ``{designation: adapter}`` and ``{designation: class noun}``.

    Unique triggers designate by trigger alone.  When several called adapters
    share a trigger (community pools where many adapters use ``sks``), the
    ``"trigger class"`` phrase designates.  When even that collides, the
    *k*-th occurrence of the phrase binds to the adapter whose name appears
    *k*-th in the original prompt (``phrase@@k``).
    """
    t2c = {t: c for c, t in used}
    if len(t2c) == len(used):
        return t2c, {t: trigger_map[c][1] for t, c in t2c.items()}
    t2c = {f"{t} {trigger_map[c][1]}".strip(): c for c, t in used}
    if len(t2c) == len(used):
        return t2c, {d: trigger_map[c][1] for d, c in t2c.items()}

    def prompt_pos(c: str) -> int:
        pl = prompt.lower()
        best = len(prompt) + 1
        for form in (c.lower(), c.replace("_", " ").lower()):
            i = pl.find(form)
            if i >= 0:
                best = min(best, i)
        return best

    seen: Dict[str, int] = {}
    t2c = {}
    for c, t in sorted(used, key=lambda ct: prompt_pos(ct[0])):
        phrase = f"{t} {trigger_map[c][1]}".strip()
        k = seen.get(phrase, 0)
        seen[phrase] = k + 1
        t2c[phrase if k == 0 else f"{phrase}@@{k}"] = c
    log.info("duplicate designations bound positionally: %s", t2c)
    return t2c, {d: trigger_map[c][1] for d, c in t2c.items()}


class AdapterPool:
    """The adapters on disk and which of them the pipeline has loaded."""

    def __init__(self, lora_root, trigger_map_path=None):
        self.root = Path(lora_root)
        tm_path = Path(trigger_map_path) if trigger_map_path else self.root / "trigger_map.tsv"
        if not tm_path.exists():
            raise FileNotFoundError(f"no trigger map at {tm_path}")
        full = load_trigger_map(tm_path)
        self.trigger_map: TriggerMap = {
            c: tc for c, tc in full.items() if (self.root / c / WEIGHT_NAME).exists()
        }
        missing = sorted(set(full) - set(self.trigger_map))
        if missing:
            log.warning("%d ledger entries have no weights on disk: %s", len(missing), missing)
        self.loaded: set = set()

    def __len__(self) -> int:
        return len(self.trigger_map)

    def rewrite(self, prompt: str):
        return rewrite_prompt(prompt, self.trigger_map)

    def load(self, pipe, concepts) -> None:
        """Load the given adapters into ``pipe`` (once each)."""
        for c in concepts:
            if c in self.loaded:
                continue
            if c not in self.trigger_map:
                raise KeyError(f"adapter {c!r} is not in {self.root}")
            pipe.load_lora_weights(str(self.root / c), weight_name=WEIGHT_NAME, adapter_name=c)
            self.loaded.add(c)

    def load_all(self, pipe) -> None:
        self.load(pipe, list(self.trigger_map))


def download_paper_adapters(dest, repo_id: str = PAPER_ADAPTERS_REPO,
                            token: Optional[str] = None) -> Path:
    """Fetch the paper's 30 subject adapters from the Hub into ``dest``."""
    from huggingface_hub import snapshot_download
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(dest), token=token,
                      allow_patterns=["*/pytorch_lora_weights.safetensors",
                                      "trigger_map.tsv", "README.md"])
    return dest
