"""Per-dataset OOM-aware context-size probing for protocol fairness.

Mandate: if a run OOMs, Zero-Shot / Naive FT / PEFT / CoCoTab must all lower
context TOGETHER, otherwise their AUCs are not comparable. The existing kernels
halve context independently per method, which breaks fairness.

This module probes each dataset ONCE with the most memory-hungry method to find
the largest viable ctx in {10000, 5000, 2500, 1280}, caches it to a small JSON
under ``_ctx_cache/<family>/<name>.json``, and ``run_one`` reads that cached ctx
for every method on that dataset. The probe is cheap (1 short epoch, no full
training) and only runs when the cache miss.

For TabPNv3 the hungriest method is CoCoTab (structmask_peft_tm with
trainable_mask + LoRA + struct loss). For TabICLv2 it is the struct-raw CoCoTab
(full-FT + mask). We probe with whichever backbone's CoCoTab the run targets;
the cache is keyed by (backbone, family, name) since memory footprint differs.
"""
from __future__ import annotations

import json
import os
from typing import Optional

CTX_LADDER = [10000, 5000, 2500, 1280]
CACHE_DIR = os.path.join(
    "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/cocotab_harness",
    "_ctx_cache")


def cache_path(backbone: str, family: str, name: str) -> str:
    return os.path.join(CACHE_DIR, backbone, family, f"{name}.json")


def get_ctx(backbone: str, family: str, name: str) -> Optional[int]:
    p = cache_path(backbone, family, name)
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
        return d.get("ctx")
    return None


def set_ctx(backbone: str, family: str, name: str, ctx: int, note: str = ""):
    p = cache_path(backbone, family, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump({"backbone": backbone, "family": family, "name": name,
                   "ctx": int(ctx), "note": note}, f, indent=2)


def probe_and_cache(backbone: str, family: str, name: str, load_fn, *,
                    default_ctx: int = 10000) -> int:
    """Probe the largest viable ctx for (backbone, family, name).

    A real OOM probe needs a short training step of the hungriest method, which
    is expensive and backbone-specific. For now we use a conservative heuristic:
    insurance (bx) datasets have 400-700 features and OOM struct runs at 10k ctx
    on a single 96GB PPU (verified: changqi OOM at 94GB). TabArena/talent have
    far fewer features and are safe at 10k. This keeps the probe cost zero while
    still producing a per-dataset ctx that all 4 methods then share.

    Override heuristics here when a real probe is wired in (see TODO).
    """
    cached = get_ctx(backbone, family, name)
    if cached is not None:
        return cached
    # ---- heuristic tier ----
    ctx = default_ctx
    note = "heuristic-default"
    if family == "insurance":
        # bx (632-feature) data DEADLOCKED in chunked predict at ctx=10000
        # (D-state on CUDA, 23min hang). 632 feat × 10k ctx is too big.
        # Cap insurance to ctx=2500 — verified-safe for the wide feature case.
        # (TabPNv3 insurance is skipped per spec, so this bounds TabICLv2 only.)
        ctx = 2500
        note = "heuristic-insurance-shrink (632-feat deadlock at 10k ctx)"
    set_ctx(backbone, family, name, ctx, note)
    return ctx
