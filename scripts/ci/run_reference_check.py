#!/usr/bin/env python3
"""Run the commands of one check of `scripts/ci/reference_checks.toml`, in order.

The first failing command ends the run with status 1. So does a command that changes a
tracked file: a check compares with the committed data, and one that writes over it
first compares its output with itself (#333). Standard library only.
"""

from __future__ import annotations

import argparse
import subprocess
from typing import Sequence

from select_reference_checks import ROOT, load_manifest


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def tracked_changes() -> bytes:
    """The difference of the tracked files from `HEAD`, staged or not."""
    return git("diff", "HEAD", "--binary", "--no-ext-diff")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="check id in the manifest")
    args = parser.parse_args(argv)
    checks = {check["id"]: check for check in load_manifest()["check"]}
    if args.id not in checks:
        parser.error(f"unknown check {args.id!r}; known: {', '.join(checks)}")
    before = tracked_changes()
    for command in checks[args.id]["commands"]:
        print(f"::group::{command}", flush=True)
        status = subprocess.run(command.split(), cwd=ROOT).returncode
        print("::endgroup::", flush=True)
        if status != 0:
            print(f"::error::`{command}` exited with status {status}")
            return 1
        if tracked_changes() != before:
            names = git("status", "--porcelain", "--untracked-files=no").decode("utf-8", "replace")
            print(f"::error::`{command}` changed tracked files; a check must only read them. Modified now:")
            print(names, end="")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
