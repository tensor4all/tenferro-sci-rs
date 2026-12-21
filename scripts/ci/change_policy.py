#!/usr/bin/env python3
"""Decide whether a pull request needs the paid RunPod GPU run.

Replaces, for this repository, tensor4all/tenferro-rs `scripts/ci/change_policy.py`
(commit 0409858e3), which classifies tenferro's crates, extension manifests and docs
into several CI lanes. Here only the `run_gpu` and `reason` outputs it gives
`runpod-gpu-test.yml` and `runpod-gpu-execute.yml` are kept, with the same command
line (`--path` repeated, `--base`/`--head` accepted and unused) and the same output:
one JSON object on stdout, and `run_gpu=<bool>`/`reason=<text>` appended to
`$GITHUB_OUTPUT` when that is set.

A change needs the GPU run when it touches code the CUDA run executes or decides:
a crate listed in `scripts/ci/gpu_crates.txt`, the root manifest or lockfile (the
pinned tenferro version), or the RunPod workflows and their helpers. Everything else
(the independent cores, `tenferro-krylov`, docs, reference data) never reaches CUDA.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
CRATES_FILE = ROOT / "scripts" / "ci" / "gpu_crates.txt"

# Files outside the GPU crates whose change alters what the paid run builds or does.
GPU_FILES = frozenset(
    {
        "Cargo.toml",
        "Cargo.lock",
        "scripts/ci/change_policy.py",
        "scripts/ci/cuda_smoke_test.py",
        "scripts/ci/gpu_crates.txt",
        "scripts/ci/install_cuda_runtime_tree.sh",
        "scripts/ci/install_cuda_toolkit_hosted.sh",
        "scripts/ci/install_cutensor.sh",
        "scripts/ci/check_cuda_headers.py",
        "scripts/ci/prepare_gpu_execution_payload.sh",
        "scripts/ci/runpod_config.json",
    }
)
GPU_PREFIXES = (".github/workflows/runpod-", "scripts/ci/runpod_")


def gpu_crates(path: Path = CRATES_FILE) -> list[str]:
    """Package names in `gpu_crates.txt` (`#` starts a comment); each lives in `crates/<name>`."""
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name:
            names.append(name)
    return names


def classify(paths: Sequence[str], crates: Sequence[str]) -> dict[str, str | bool]:
    """Return `{"run_gpu": bool, "reason": str}` for the changed `paths`."""
    if not paths:
        # No path list (for example a failed lookup upstream) keeps the paid run: fail safe.
        return {"run_gpu": True, "reason": "no changed paths given; GPU validation runs"}
    crate_prefixes = tuple(f"crates/{name}/" for name in crates)
    hits = sorted(
        path
        for path in paths
        if path in GPU_FILES or path.startswith(GPU_PREFIXES) or path.startswith(crate_prefixes)
    )
    if hits:
        shown = ", ".join(hits[:5]) + (f" and {len(hits) - 5} more" if len(hits) > 5 else "")
        return {"run_gpu": True, "reason": f"GPU-relevant paths changed: {shown}"}
    return {"run_gpu": False, "reason": "no GPU crate, manifest or RunPod CI file changed"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", action="append", default=[], help="changed path (repeatable)")
    parser.add_argument("--base", help="accepted for tenferro-rs compatibility; unused")
    parser.add_argument("--head", help="accepted for tenferro-rs compatibility; unused")
    args = parser.parse_args(argv)
    policy = classify(args.path, gpu_crates())
    print(json.dumps(policy, sort_keys=True))
    if output_path := os.environ.get("GITHUB_OUTPUT"):
        with Path(output_path).open("a", encoding="utf-8") as stream:
            stream.write(f"run_gpu={str(policy['run_gpu']).lower()}\n")
            stream.write(f"reason={policy['reason']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
