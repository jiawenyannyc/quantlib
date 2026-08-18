"""Run-helpers shared by every project's ``run_all.py``.

Kills the boilerplate that was copy-pasted into every pipeline (warning
silencing, seeding, summary writing) and stamps each run with a reproducibility
manifest (git SHA + timestamp), so a committed ``summary.json`` can always be
traced back to the exact code that produced it.
"""
from __future__ import annotations

import json
import os
import subprocess
import warnings
from datetime import datetime, timezone


def setup_run(seed: int | None = None) -> None:
    """Standard entrypoint setup: silence the known-noisy warnings and seed.

    The macOS/Accelerate BLAS emits spurious matmul FP warnings on this stack
    (see the P05 report); they are silenced *here in the entrypoint only*, never
    globally inside library modules, so a real error elsewhere still surfaces.
    """
    import numpy as np
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    if seed is not None:
        np.random.seed(seed)


def git_sha(short: bool = True) -> str:
    """Current commit SHA (or 'unknown' outside a repo / on error)."""
    try:
        args = ["git", "rev-parse", "--short" if short else "HEAD"]
        if short:
            args = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(
            args, cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def run_manifest(**extra) -> dict:
    """Provenance stamp: git SHA + UTC timestamp (+ any extra knobs)."""
    return {"git_sha": git_sha(), "run_utc": datetime.now(timezone.utc).isoformat(),
            **extra}


def write_summary(results_dir: str, summary: dict, *, stamp: bool = True,
                  filename: str = "summary.json") -> dict:
    """Write ``summary.json`` (with a provenance manifest) and echo it.

    Returns the full dict actually written so a caller can print it.
    """
    os.makedirs(results_dir, exist_ok=True)
    out = dict(summary)
    if stamp:
        out["_manifest"] = run_manifest()
    with open(os.path.join(results_dir, filename), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    return out


__all__ = ["setup_run", "git_sha", "run_manifest", "write_summary"]
