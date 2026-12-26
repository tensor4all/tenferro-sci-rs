#!/usr/bin/env python3
"""Choose the reference-data checks that a change can affect.

The checks are listed in `scripts/ci/reference_checks.toml`. A check is selected when a
changed path is one of its scripts, a local module they import (followed through the AST),
or matches one of its declared `paths`. Every case that cannot be decided selects all
checks: CI configuration and shared tooling, a deleted or renamed path, a path that is
neither a dependency of a check nor known not to matter, an empty change list, and a
failed `git diff`.

Prints the job matrix as JSON and appends `matrix`, `count` and `reason` to
`$GITHUB_OUTPUT` when that is set. Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import functools
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "scripts/ci/reference_checks.toml"


def load_manifest(root: Path = ROOT) -> dict:
    with (root / MANIFEST).open("rb") as stream:
        return tomllib.load(stream)


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """`**/` is any number of directories, `**` anything, `*` and `?` stay within one name."""
    parts = []
    for token in re.split(r"(\*\*/|\*\*|\*|\?)", pattern):
        parts.append(
            {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}.get(token, re.escape(token))
        )
    return re.compile("".join(parts))


def matches(path: str, patterns: Sequence[str]) -> bool:
    return any(glob_to_regex(pattern).fullmatch(path) for pattern in patterns)


def command_scripts(check: dict) -> list[str]:
    """The repository scripts named by a check's commands."""
    return [word for command in check["commands"] for word in command.split() if word.endswith(".py")]


@functools.cache
def local_imports(root: Path, script: str) -> frozenset[str]:
    """Repository modules imported by `script`, directly (any statement, at any depth).

    An import is looked up beside the script and in `scripts/`, the two places the
    reference scripts put on `sys.path`.
    """
    tree = ast.parse((root / script).read_text(encoding="utf-8"), filename=script)
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            modules += [base] if base else []
            modules += [f"{base}.{alias.name}".lstrip(".") for alias in node.names]
    found = set()
    for module in modules:
        relative = module.replace(".", "/")
        for directory in {Path(script).parent.as_posix(), "scripts"}:
            for candidate in (f"{directory}/{relative}.py", f"{directory}/{relative}/__init__.py"):
                if (root / candidate).is_file():
                    found.add(candidate)
    return frozenset(found)


def script_closure(root: Path, check: dict) -> set[str]:
    """A check's scripts and every repository module they import, transitively."""
    seen: set[str] = set()
    queue = command_scripts(check)
    while queue:
        script = queue.pop()
        if script not in seen:
            seen.add(script)
            queue.extend(local_imports(root, script))
    return seen


def select(
    changes: Sequence[tuple[str, str]] | None, manifest: dict, root: Path = ROOT
) -> tuple[list[dict], str]:
    """Return the selected checks and the reason.

    `changes` holds `(git status letter, path)` pairs, a rename as one pair per name.
    `None` means that the change list could not be obtained.
    """
    checks = manifest["check"]

    def everything(reason: str) -> tuple[list[dict], str]:
        return list(checks), f"all checks: {reason}"

    if changes is None:
        return everything("the changed paths could not be determined")
    if not changes:
        return everything("no changed path was given")
    for status, path in changes:
        if status not in ("A", "M"):
            return everything(f"{path} was deleted, renamed or changed type (git status {status})")
        if matches(path, manifest["run_all"]):
            return everything(f"{path} is CI configuration or shared tooling")
    try:
        dependencies = {
            check["id"]: script_closure(root, check) for check in checks
        }
    except (OSError, SyntaxError, ValueError) as error:
        return everything(f"the script imports could not be read ({type(error).__name__})")

    selected: set[str] = set()
    for _, path in changes:
        affected = {
            check["id"]
            for check in checks
            if path in dependencies[check["id"]] or matches(path, check.get("paths", []))
        }
        if not affected and not (
            path in manifest["unchecked_scripts"] or matches(path, manifest["no_effect"])
        ):
            return everything(f"{path} is not known to the selector")
        selected |= affected
    chosen = [check for check in checks if check["id"] in selected]
    return chosen, f"{len(chosen)} of {len(checks)} checks for {len(changes)} changed paths"


def parse_name_status(output: str) -> list[tuple[str, str]]:
    """Parse `git diff --name-status -z`; a rename or copy gives both of its names."""
    fields = output.split("\0")
    if fields and fields[-1] == "":
        fields.pop()
    changes = []
    index = 0
    while index < len(fields):
        status = fields[index][:1]
        names = 2 if status in ("R", "C") else 1
        paths = fields[index + 1 : index + 1 + names]
        if not status or len(paths) != names:
            raise ValueError("unexpected git diff output")
        changes += [(status, path) for path in paths]
        index += 1 + names
    return changes


def git_changes(base: str, head: str, merge_base: bool, root: Path = ROOT) -> list[tuple[str, str]] | None:
    """The changes of `base..head`, or from their merge base; `None` when git cannot say."""
    if not base or not head or set(base) == {"0"} or base.startswith("-") or head.startswith("-"):
        return None
    revisions = [f"{base}...{head}"] if merge_base else [base, head]
    command = ["git", "diff", "--name-status", "-z", "--find-renames", *revisions, "--"]
    try:
        output = subprocess.run(command, cwd=root, capture_output=True, check=True).stdout
        return parse_name_status(output.decode("utf-8"))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def matrix(checks: Sequence[dict]) -> dict:
    return {
        "include": [
            {"id": c["id"], "name": c["name"], "timeout": c["timeout_minutes"]} for c in checks
        ]
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="select every check")
    mode.add_argument("--pull-request", action="store_true", help="changes from the merge base of --base and --head")
    mode.add_argument("--push", action="store_true", help="changes from --base to --head")
    parser.add_argument("--base", default="")
    parser.add_argument("--head", default="")
    args = parser.parse_args(argv)

    manifest = load_manifest()
    if args.all:
        chosen, reason = list(manifest["check"]), "all checks: requested"
    else:
        chosen, reason = select(git_changes(args.base, args.head, args.pull_request), manifest)
    result = matrix(chosen)
    print(reason)
    for check in chosen:
        print(f"  {check['id']}")
    if output_path := os.environ.get("GITHUB_OUTPUT"):
        with Path(output_path).open("a", encoding="utf-8") as stream:
            stream.write(f"matrix={json.dumps(result)}\n")
            stream.write(f"count={len(chosen)}\n")
            # The reason quotes a path of the change; keep it on one line.
            stream.write(f"reason={' '.join(reason.split())}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
