#!/usr/bin/env python3
"""Verify that `<!-- snippet-source: ... -->` blocks in `docs/` match checked sources.

Each marker in a markdown file under `docs/` has the form:

    <!-- snippet-source: relative/path.rs -->
    ```rust
    ...
    ```
    <!-- end-snippet-source -->

or, for a named fragment inside a Rust test/source file:

    <!-- snippet-source: relative/path.rs#region_name -->
    ```rust
    ...
    ```
    <!-- end-snippet-source -->

where the target file delimits the fragment with `// snippet: region_name` and
`// end-snippet` lines.
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"

MARKER_START = re.compile(r"^<!--\s*snippet-source:\s*(\S+)\s*-->$")
MARKER_END = re.compile(r"^<!--\s*end-snippet-source\s*-->$")
SNIPPET_BEGIN = re.compile(r"^\s*//\s*snippet:\s*(\S+)\s*$")
SNIPPET_END = re.compile(r"^\s*//\s*end-snippet\s*$")


def extract_source(root: Path, spec: str) -> str:
    """Resolve `path` or `path#region` under `root` and return the expected code."""

    if "#" in spec:
        rel_path, region = spec.split("#", 1)
    else:
        rel_path, region = spec, None

    resolved_root = root.resolve()
    target = (resolved_root / rel_path).resolve()
    if resolved_root not in target.parents and target != resolved_root:
        raise ValueError(f"snippet source escapes repository root: {spec!r}")
    if not target.is_file():
        raise FileNotFoundError(f"snippet source does not exist: {rel_path}")

    text = target.read_text(encoding="utf-8")
    if region is None:
        return text.rstrip("\n")

    lines = text.splitlines()
    matches: list[str] = []
    idx = 0
    while idx < len(lines):
        begin = SNIPPET_BEGIN.match(lines[idx])
        if begin and begin.group(1) == region:
            body: list[str] = []
            idx += 1
            closed = False
            while idx < len(lines):
                if SNIPPET_END.match(lines[idx]):
                    closed = True
                    break
                body.append(lines[idx])
                idx += 1
            if not closed:
                raise ValueError(
                    f"unclosed `// snippet: {region}` marker in {rel_path}"
                )
            matches.append(textwrap.dedent("\n".join(body)).strip("\n"))
        idx += 1

    if not matches:
        raise ValueError(f"snippet region {region!r} not found in {rel_path}")
    if len(matches) > 1:
        raise ValueError(f"duplicate snippet region {region!r} in {rel_path}")
    return matches[0]


def check_markdown_file(
    root: Path,
    md_path: Path,
    *,
    sync: bool = False,
) -> tuple[int, list[str]]:
    """Check (or sync) every `snippet-source` block in `md_path`.

    Returns `(checked_count, errors)`.
    """

    lines = md_path.read_text(encoding="utf-8").splitlines()
    rel_md = md_path.relative_to(root)
    errors: list[str] = []
    out_lines: list[str] = []
    checked = 0
    changed = False

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        start_match = MARKER_START.match(line.strip())
        if not start_match:
            if MARKER_END.match(line.strip()):
                errors.append(
                    f"{rel_md}:{idx + 1}: unexpected `<!-- end-snippet-source -->`"
                )
            out_lines.append(line)
            idx += 1
            continue

        spec = start_match.group(1)
        start_line = idx + 1
        out_lines.append(line)
        idx += 1

        if idx >= len(lines) or not lines[idx].startswith("```"):
            errors.append(
                f"{rel_md}:{start_line}: expected fenced code block after snippet-source {spec!r}"
            )
            continue

        open_fence = lines[idx]
        idx += 1
        block_lines: list[str] = []
        close_fence: str | None = None
        while idx < len(lines):
            if lines[idx].strip() == "```":
                close_fence = lines[idx]
                idx += 1
                break
            block_lines.append(lines[idx])
            idx += 1

        if close_fence is None:
            errors.append(
                f"{rel_md}:{start_line}: unclosed fenced code block for {spec!r}"
            )
            continue

        if idx >= len(lines) or not MARKER_END.match(lines[idx].strip()):
            errors.append(
                f"{rel_md}:{start_line}: missing `<!-- end-snippet-source -->` for {spec!r}"
            )
            continue
        end_marker = lines[idx]
        idx += 1

        checked += 1
        try:
            expected = extract_source(root, spec)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"{rel_md}:{start_line}: {exc}")
            out_lines.append(open_fence)
            out_lines.extend(block_lines)
            out_lines.append(close_fence)
            out_lines.append(end_marker)
            continue

        actual = "\n".join(block_lines)
        if actual != expected:
            if sync:
                changed = True
                out_lines.append(open_fence)
                out_lines.extend(expected.splitlines())
                out_lines.append(close_fence)
                out_lines.append(end_marker)
            else:
                diff = "\n".join(
                    difflib.unified_diff(
                        actual.splitlines(),
                        expected.splitlines(),
                        fromfile=f"{rel_md}:{start_line}",
                        tofile=spec,
                        lineterm="",
                    )
                )
                errors.append(
                    f"{rel_md}:{start_line}: snippet out of sync with {spec}\n{diff}"
                )
                out_lines.append(open_fence)
                out_lines.extend(block_lines)
                out_lines.append(close_fence)
                out_lines.append(end_marker)
        else:
            out_lines.append(open_fence)
            out_lines.extend(block_lines)
            out_lines.append(close_fence)
            out_lines.append(end_marker)

    if sync and changed:
        md_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    return checked, errors


def check_docs(root: Path = ROOT, *, sync: bool = False) -> tuple[int, list[str]]:
    docs_dir = root / "docs"
    total_checked = 0
    all_errors: list[str] = []
    for md_path in sorted(docs_dir.rglob("*.md")):
        checked, errors = check_markdown_file(root, md_path, sync=sync)
        total_checked += checked
        all_errors.extend(errors)
    return total_checked, all_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sync",
        action="store_true",
        help="rewrite out-of-sync markdown snippets from their checked source files",
    )
    args = parser.parse_args(argv)
    total_checked, errors = check_docs(ROOT, sync=args.sync)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"doc-snippets-ok ({total_checked} snippet(s) verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
