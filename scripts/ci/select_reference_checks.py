#!/usr/bin/env python3
"""Choose the reference-data checks that a change can affect.

The checks are listed in `scripts/ci/reference_checks.toml`. A check is selected when a
changed path is one of its scripts, a local module they import (followed through the AST),
or matches one of its declared `paths`. A change of the manifest itself is compared with
its version at the comparison base: the checks whose entries were added or changed are
selected (`manifest_changes`). Every case that cannot be decided selects all checks: CI
configuration and shared tooling, a deleted or renamed path, a path that is neither a
dependency of a check nor known not to matter, an empty change list, a failed `git diff`
and an unreadable old manifest.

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


def runs_all(path: str, manifest: dict) -> bool:
    """Whether a change of `path` selects every check by the `run_all` globs.

    The manifest lies under `scripts/ci/`, which those globs cover, and is the one file
    there that is judged by its content instead (`manifest_changes`).
    """
    return path != MANIFEST and matches(path, manifest["run_all"])


def manifest_changes(old: dict, new: dict) -> tuple[set[str], str | None]:
    """Compare two parsed manifests.

    Returns the ids of the added or changed checks, and `None` or why every check must
    run: a check removed or renamed, duplicate ids, or a changed top-level key.
    `unchecked_scripts` may change without that: it only says that a script no check runs
    or imports affects nothing. Taking a command or script out of a check changes that
    check's entry, which selects it, and removing the whole check selects all. A new key
    of the table must be a Python script, so that it cannot silence a data file.
    """
    try:
        for key in sorted(set(old) | set(new)):
            if key not in ("check", "unchecked_scripts") and old.get(key) != new.get(key):
                return set(), f"`{key}` changed in the manifest"
        added = set(new["unchecked_scripts"]) - set(old["unchecked_scripts"])
        if not all(path.endswith(".py") for path in added):
            return set(), "`unchecked_scripts` gained an entry that is not a Python script"
        before = {check["id"]: check for check in old["check"]}
        after = {check["id"]: check for check in new["check"]}
        if len(before) != len(old["check"]) or len(after) != len(new["check"]):
            return set(), "the manifest has duplicate check ids"
    except (KeyError, TypeError, AttributeError) as error:
        return set(), f"the manifests could not be compared ({type(error).__name__})"
    if removed := sorted(set(before) - set(after)):
        return set(), f"check {removed[0]} was removed or renamed"
    return {name for name, check in after.items() if before.get(name) != check}, None


def select(
    changes: Sequence[tuple[str, str]] | None,
    manifest: dict,
    root: Path = ROOT,
    old_manifest: dict | None = None,
) -> tuple[list[dict], str]:
    """Return the selected checks and the reason.

    `changes` holds `(git status letter, path)` pairs, a rename as one pair per name.
    `None` means that the change list could not be obtained. `old_manifest` is the
    manifest at the comparison base, needed when the manifest is among the changes.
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
        if runs_all(path, manifest):
            return everything(f"{path} is CI configuration or shared tooling")
    try:
        dependencies = {
            check["id"]: script_closure(root, check) for check in checks
        }
    except (OSError, SyntaxError, ValueError) as error:
        return everything(f"the script imports could not be read ({type(error).__name__})")

    selected: set[str] = set()
    old_paths: dict[str, list[str]] = {}
    if any(path == MANIFEST for _, path in changes):
        if old_manifest is None:
            return everything("the old manifest could not be read")
        selected, reason = manifest_changes(old_manifest, manifest)
        if reason:
            return everything(reason)
        # A path dropped from an entry still selects its check when it changes here too.
        old_paths = {check["id"]: check.get("paths", []) for check in old_manifest["check"]}
    for _, path in changes:
        if path == MANIFEST:
            continue
        affected = {
            check["id"]
            for check in checks
            if path in dependencies[check["id"]]
            or matches(path, check.get("paths", []) + old_paths.get(check["id"], []))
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


def usable(base: str, head: str) -> bool:
    """Whether two revisions can be given to git: present, not the null id, not an option."""
    return bool(base and head) and set(base) != {"0"} and not base.startswith("-") and not head.startswith("-")


def git_changes(base: str, head: str, merge_base: bool, root: Path = ROOT) -> list[tuple[str, str]] | None:
    """The changes of `base..head`, or from their merge base; `None` when git cannot say."""
    if not usable(base, head):
        return None
    revisions = [f"{base}...{head}"] if merge_base else [base, head]
    command = ["git", "diff", "--name-status", "-z", "--find-renames", *revisions, "--"]
    try:
        output = subprocess.run(command, cwd=root, capture_output=True, check=True).stdout
        return parse_name_status(output.decode("utf-8"))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def git_old_manifest(base: str, head: str, merge_base: bool, root: Path = ROOT) -> dict | None:
    """The manifest at `base`, or at the merge base with `head`; `None` when unreadable."""
    if not usable(base, head):
        return None

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout.decode("utf-8")

    try:
        revision = git("merge-base", base, head).strip() if merge_base else base
        return tomllib.loads(git("show", f"{revision}:{MANIFEST}"))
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
        revisions = (args.base, args.head, args.pull_request)
        chosen, reason = select(
            git_changes(*revisions), manifest, old_manifest=git_old_manifest(*revisions)
        )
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
