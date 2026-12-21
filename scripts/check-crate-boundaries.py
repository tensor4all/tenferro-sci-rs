#!/usr/bin/env python3
"""Check crate-boundary rules for tenferro-* extension crates (#2694 step 4).

Derived from tensor4all/tenferro-rs `scripts/check-crate-boundaries.py` and the
Rust comment/literal stripper in `scripts/repository-rules-review.py` at commit
c557fc1b07af680627ca3aa3c045788679219150, adapted for the tenferro-sci-rs
workspace layout (extension crates are discovered from the workspace Cargo.toml
as all `tenferro-*` members; independent `tsci-*` cores are out of scope).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib


ROOT = pathlib.Path(__file__).resolve().parents[1]

# Implementation crates: an extension must go through the public engine/runtime API,
# never through the crate that happens to implement it today.
IMPLEMENTATION_PACKAGES = frozenset({"tenferro-cpu-basic"})
INTERNAL_PACKAGE = re.compile(
    r"^tenferro-internal-|^(?:" + "|".join(map(re.escape, IMPLEMENTATION_PACKAGES)) + ")$"
)

# Known Rust library identifiers of upstream internal/implementation crates in tenferro-rs.
# Provenance: the `[lib] name` of each package in tensor4all/tenferro-rs at c557fc1b (the
# commit this script derives from); `tenferro-internal-ops` is published as `tenferro_ops`.
# Re-check against upstream when a tenferro release renames or adds an internal crate.
# Banned as path roots (`tenferro_ops::`, `use tenferro_ops`), not as bare words, so a local
# variable or module of that name is not a false positive.
# Because those crates live outside this workspace, keep their non-obvious lib names here
# so a transitive re-export or raw path in source is still caught without a manifest edge.
KNOWN_INTERNAL_IDENTS: dict[str, str] = {
    "tenferro_ops": "tenferro-internal-ops",
    "tenferro_extension_macros": "tenferro-internal-extension-macros",
    "tenferro_internal_cpu_kernels": "tenferro-internal-cpu-kernels",
    "tenferro_cpu_basic": "tenferro-cpu-basic",
}
# Documented limit: ANY identifier `tenferro_internal_*` in an extension source is reported,
# including a local name that is not a crate path (the prefix is reserved for upstream internals).
INTERNAL_IDENT_RE = re.compile(r"\b(tenferro_internal_[A-Za-z0-9_]*)\b")

# Exceptions to the public-API-only gate (#2694 step 4) live in
# scripts/crate-boundary-allowances.toml, one entry per banned item with the files that still
# use it, the reason, and the issue/step that removes it. An allowance that no longer
# matches a violation FAILS the check (stale), so the list can only shrink: delete the entry
# in the PR that removes the use.
ALLOWANCES_FILE = ROOT / "scripts" / "crate-boundary-allowances.toml"


# --------------------------------------------------------------------------------------
# Rust comment/literal stripping (from tenferro-rs scripts/repository-rules-review.py)
# --------------------------------------------------------------------------------------

RAW_STRING_OPEN = re.compile(r'(?:b?r)(#*)"')
CHAR_LITERAL = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F]{1,6}\}|x[0-9a-fA-F]{2}|.)|[^\\'])'")


def _scan_string_body(line: str, index: int) -> tuple[int, bool]:
    """Consume a normal string from `index`; return (next index, still open)."""
    while index < len(line):
        if line[index] == "\\":
            index += 2
            continue
        if line[index] == '"':
            return index + 1, False
        index += 1
    return index, True


def _strip_code_comments_and_literals(
    line: str, state: tuple[int, bool, int | None]
) -> tuple[str, tuple[int, bool, int | None]]:
    """Drop comments and string/char literal contents while preserving line numbers."""
    block_comment_depth, in_string, raw_hashes = state
    result: list[str] = []
    index = 0
    length = len(line)
    while index < length:
        if block_comment_depth:
            opening = line.find("/*", index)
            closing = line.find("*/", index)
            if closing == -1:
                if opening == -1:
                    return "".join(result), (block_comment_depth, False, None)
                block_comment_depth += 1
                index = opening + 2
                continue
            if opening != -1 and opening < closing:
                block_comment_depth += 1
                index = opening + 2
                continue
            block_comment_depth -= 1
            index = closing + 2
            continue
        if raw_hashes is not None:
            closer = '"' + "#" * raw_hashes
            end = line.find(closer, index)
            if end == -1:
                return "".join(result), (0, False, raw_hashes)
            index = end + len(closer)
            raw_hashes = None
            continue
        if in_string:
            index, in_string = _scan_string_body(line, index)
            continue
        if line.startswith("/*", index):
            block_comment_depth = 1
            index += 2
            continue
        if line.startswith("//", index):
            break
        raw = RAW_STRING_OPEN.match(line, index)
        if raw:
            result.append('""')
            raw_hashes = len(raw.group(1))
            index = raw.end()
            continue
        if line[index] == '"':
            result.append('""')
            index, in_string = _scan_string_body(line, index + 1)
            continue
        if line[index] == "'":
            char = CHAR_LITERAL.match(line, index)
            if char:
                index = char.end()
            else:
                index += 1
            continue
        result.append(line[index])
        index += 1
    return "".join(result), (block_comment_depth, in_string, raw_hashes)


def code_lines(text: str) -> list[str]:
    """Mask Rust comments/literals while preserving diagnostic line numbers."""
    stripped: list[str] = []
    scan_state: tuple[int, bool, int | None] = (0, False, None)
    for line in text.splitlines():
        code, scan_state = _strip_code_comments_and_literals(line, scan_state)
        stripped.append(code)
    return stripped


# --------------------------------------------------------------------------------------
# Allowances & workspace discovery
# --------------------------------------------------------------------------------------


def load_allowances(path: pathlib.Path = ALLOWANCES_FILE) -> dict[tuple[str, str], str]:
    """Map (file, banned item) to `removed_by: reason`."""
    allowances: dict[tuple[str, str], str] = {}
    if not path.is_file():
        return allowances
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    for entry in raw.get("allow", []):
        for required in ("item", "removed_by", "reason", "files"):
            if required not in entry:
                raise ValueError(f"{path}: allowance entry is missing required field `{required}`")
        item = entry["item"]
        removed_by = entry["removed_by"]
        reason = entry["reason"]
        files = entry["files"]
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{path}: allowance `item` must be a non-empty string")
        if not isinstance(removed_by, str) or not removed_by.strip():
            raise ValueError(f"{path}: allowance `{item}` must have a non-empty `removed_by`")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{path}: allowance `{item}` must have a non-empty `reason`")
        if not isinstance(files, list) or not files or not all(isinstance(f, str) and f.strip() for f in files):
            raise ValueError(f"{path}: allowance `{item}` must list at least one file path")
        description = f"{removed_by}: {reason}"
        for file in files:
            key = (file, item)
            if key in allowances:
                raise ValueError(f"{path}: duplicate allowance for ({file!r}, {item!r})")
            allowances[key] = description
    return allowances


def iter_files(path: pathlib.Path):
    if path.is_file():
        yield path
        return
    if not path.exists():
        return
    for candidate in sorted(path.rglob("*")):
        if candidate.is_file():
            yield candidate


def _expand_manifest_patterns(root: pathlib.Path, patterns: list[str]) -> set[pathlib.Path]:
    expanded: set[pathlib.Path] = set()
    for pattern in patterns:
        if any(ch in pattern for ch in "*?["):
            for candidate in root.glob(pattern):
                if candidate.is_dir():
                    expanded.add(candidate.resolve())
        else:
            candidate = (root / pattern).resolve()
            if candidate.is_dir():
                expanded.add(candidate)
    return expanded


def workspace_member_dirs(root: pathlib.Path = ROOT) -> list[pathlib.Path]:
    """Return resolved directories for every member listed in the root Cargo.toml."""
    root_manifest_path = root / "Cargo.toml"
    if not root_manifest_path.is_file():
        return []
    manifest = tomllib.loads(root_manifest_path.read_text(encoding="utf-8"))
    workspace = manifest.get("workspace")
    if not isinstance(workspace, dict):
        return []
    members = workspace.get("members", [])
    excludes = workspace.get("exclude", [])
    excluded_dirs = _expand_manifest_patterns(root, excludes) if isinstance(excludes, list) else set()
    member_dirs = _expand_manifest_patterns(root, members) if isinstance(members, list) else set()
    found = [
        directory
        for directory in member_dirs
        if directory not in excluded_dirs and (directory / "Cargo.toml").is_file()
    ]
    return sorted(found, key=lambda p: p.relative_to(root.resolve()).as_posix())


def workspace_dependencies(root: pathlib.Path = ROOT) -> dict[str, str]:
    """Map `[workspace.dependencies]` aliases to their resolved package names."""
    root_manifest_path = root / "Cargo.toml"
    if not root_manifest_path.is_file():
        return {}
    manifest = tomllib.loads(root_manifest_path.read_text(encoding="utf-8"))
    deps = manifest.get("workspace", {}).get("dependencies", {})
    if not isinstance(deps, dict):
        return {}
    resolved: dict[str, str] = {}
    for alias, spec in deps.items():
        resolved[alias] = spec.get("package", alias) if isinstance(spec, dict) else alias
    return resolved


def extension_crates(root: pathlib.Path = ROOT) -> tuple[str, ...]:
    """Return relative paths of all `tenferro-*` extension crates in the workspace Cargo.toml.

    Discovers every workspace member whose package name starts with `tenferro-`, as well as
    any member that declares a dependency (directly, via workspace inheritance, or via a
    renamed `package = "tenferro-..."`) on a `tenferro-*` package. Independent `tsci-*` cores
    that do not depend on tenferro stay out of scope.
    """
    resolved_root = root.resolve()
    ws_deps = workspace_dependencies(resolved_root)
    crates: list[str] = []
    for member_dir in workspace_member_dirs(resolved_root):
        manifest = tomllib.loads((member_dir / "Cargo.toml").read_text(encoding="utf-8"))
        name = manifest.get("package", {}).get("name", "")
        has_tenferro_dep = any(
            pkg.startswith("tenferro-") for _alias, pkg in dependency_entries(manifest, ws_deps)
        )
        if (isinstance(name, str) and name.startswith("tenferro-")) or has_tenferro_dep:
            crates.append(member_dir.relative_to(resolved_root).as_posix())
    return tuple(sorted(crates))


def dependency_entries(
    manifest: dict,
    workspace_deps: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Return every `(alias, package)` pair across all dependency and target tables.

    Unlike a plain dict keyed by alias, returning every entry prevents a later table
    (for example `[dev-dependencies]` or `[target.*.dependencies]`) from masking a
    renamed banned package declared under the same alias in another table.
    """
    entries: list[tuple[str, str]] = []
    ws = workspace_deps or {}
    for key, value in manifest.items():
        if key in ("dependencies", "dev-dependencies", "build-dependencies") and isinstance(value, dict):
            for alias, spec in value.items():
                if isinstance(spec, dict):
                    if "package" in spec:
                        package = spec["package"]
                    elif spec.get("workspace") is True and alias in ws:
                        package = ws[alias]
                    else:
                        package = alias
                else:
                    package = alias
                entries.append((alias, package))
        elif key == "target" and isinstance(value, dict):
            for target in value.values():
                if isinstance(target, dict):
                    entries.extend(dependency_entries(target, ws))
    return entries


def dependency_packages(
    manifest: dict,
    workspace_deps: dict[str, str] | None = None,
) -> dict[str, str]:
    """Map every dependency alias to its package name, including target tables."""
    return dict(dependency_entries(manifest, workspace_deps))


def check_extension_features_use_public_crates(
    root: pathlib.Path = ROOT,
    crates: tuple[str, ...] | None = None,
) -> list[str]:
    """Extension crates forward a feature of a public crate, never of an internal one."""
    crates = extension_crates(root) if crates is None else crates
    ws_deps = workspace_dependencies(root)
    violations: list[str] = []
    for crate in crates:
        manifest = tomllib.loads((root / crate / "Cargo.toml").read_text(encoding="utf-8"))
        packages_by_alias: dict[str, set[str]] = {}
        for alias, package in dependency_entries(manifest, ws_deps):
            packages_by_alias.setdefault(alias, set()).add(package)
        for feature, items in manifest.get("features", {}).items():
            for item in items:
                if item.startswith("dep:") or "/" not in item:
                    continue
                alias, _, _ = item.partition("/")
                # Dependency aliases are local names: resolve every package mapped to the alias.
                clean_alias = alias.removesuffix("?")
                resolved = packages_by_alias.get(clean_alias, {clean_alias})
                for package in sorted(resolved):
                    if INTERNAL_PACKAGE.match(package):
                        violations.append(
                            f"{crate}/Cargo.toml: feature `{feature}` takes `{item}` from the "
                            f"internal package `{package}`; take it from a public crate (#2694)"
                        )
    return violations


# --------------------------------------------------------------------------------------
# Public-API-only gate (#2694 step 4)
# --------------------------------------------------------------------------------------

ITEM_RE = re.compile(
    r"^\s*pub\s+(?:unsafe\s+|async\s+|const\s+|extern\s+(?:\S+\s+)?)*"
    r"(?:fn|struct|enum|trait|type|const|static|mod|union)\s+(\w+)"
)
PUB_USE_RE = re.compile(r"^\s*pub\s+use\b")
CONTAINER_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:impl|trait)\b")
HIDDEN_ATTR_RE = re.compile(r"^#!?\[\s*doc\s*\(\s*hidden\s*\)\s*\]\s*(.*)$")
IDENT_RE = re.compile(r"[A-Za-z_]\w*")
# An identifier used as a crate path root: `ident::`, `use ident`, `extern crate ident`.
PATH_ROOT_TEMPLATE = r"\b{ident}\s*::|\b(?:use\s+(?:::\s*)?|extern\s+crate\s+){ident}\b"
LEADING_ATTRS_RE = re.compile(r"^\s*(?:#\[[^\]]*\]\s*)+")
# Rust-level crate rename forms: `use [::]src as dst;`, `extern crate src as dst;`,
# `use [::]src::{..., self as dst, ...};`.
CRATE_ALIAS_RE = re.compile(
    r"\b(?:use\s+(?:::\s*)?|extern\s+crate\s+)([A-Za-z_]\w*)\s+as\s+([A-Za-z_]\w*)\b"
)
CRATE_SELF_ALIAS_RE = re.compile(
    r"\buse\s+(?:::\s*)?([A-Za-z_]\w*)\s*::\s*\{[^;{}]*\bself\s+as\s+([A-Za-z_]\w*)\b"
)


def _expand_source_crate_aliases(text: str, mapping: dict[str, object]) -> dict[str, object]:
    """Propagate Rust-level `use <crate> as <alias>` / `extern crate <crate> as <alias>`."""
    expanded = dict(mapping)
    pairs: list[tuple[str, str]] = [
        *CRATE_ALIAS_RE.findall(text),
        *CRATE_SELF_ALIAS_RE.findall(text),
    ]
    changed = True
    while changed:
        changed = False
        for src, dst in pairs:
            if src in expanded and dst not in expanded and dst != "_":
                expanded[dst] = expanded[src]
                changed = True
    return expanded


def package_idents(manifest: dict) -> set[str]:
    """Rust identifiers a crate is reachable by: its lib name or package name."""
    package = manifest.get("package", {}).get("name", "")
    return {manifest.get("lib", {}).get("name", package.replace("-", "_"))}


def canonical_package_ident(manifest: dict) -> str:
    """Primary Rust library identifier for a package."""
    package = manifest.get("package", {}).get("name", "")
    return manifest.get("lib", {}).get("name", package.replace("-", "_"))


def workspace_packages(root: pathlib.Path) -> dict[str, pathlib.Path]:
    """Map package name to crate directory for workspace members and local crates/ext dirs."""
    found: dict[str, pathlib.Path] = {}
    candidates: list[pathlib.Path] = [
        *(member_dir / "Cargo.toml" for member_dir in workspace_member_dirs(root)),
        *sorted(root.glob("crates/*/Cargo.toml")),
        *sorted(root.glob("ext/*/Cargo.toml")),
    ]
    for manifest_path in candidates:
        if not manifest_path.is_file():
            continue
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        name = manifest.get("package", {}).get("name")
        if name and name not in found:
            found[name] = manifest_path.parent
    return found


def _find_cargo() -> str | None:
    cargo = shutil.which("cargo")
    if cargo:
        return cargo
    fallback = pathlib.Path.home() / ".cargo" / "bin" / "cargo"
    return str(fallback) if fallback.is_file() else None


METADATA_TIMEOUT_SECONDS = 120


def _host_triple(cargo: str) -> str | None:
    """The host target triple from `cargo -vV`, or None when it cannot be read."""
    try:
        result = subprocess.run(
            [cargo, "-vV"], capture_output=True, text=True, check=False, timeout=METADATA_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        if line.startswith("host:"):
            return line.split(":", 1)[1].strip() or None
    return None


def resolved_external_packages(
    root: pathlib.Path, errors: list[str] | None = None
) -> dict[str, pathlib.Path]:
    """Resolve external `tenferro-*` dependency directories via `cargo metadata --offline`.

    In tenferro-sci-rs, upstream tenferro crates (such as `tenferro-cpu`,
    `tenferro-gpu`, `tenferro-tensor`, `tenferro-ad`, `tenferro-runtime`) come from
    crates.io or git rather than this workspace. When a workspace `Cargo.lock` and
    `cargo` are present, their unpacked source directories are scanned for
    `#[doc(hidden)] pub` items just like sibling workspace crates in tenferro-rs.

    Only `--offline` is used (never the network, with a timeout as a backstop). Any failure
    to resolve is appended to `errors` and the caller reports every dependency that stays
    unresolved as a failure: a gate that cannot check must be red, not green.
    """
    problems = errors if errors is not None else []
    cargo = _find_cargo()
    manifest_path = root / "Cargo.toml"
    if not cargo:
        problems.append("`cargo` was not found")
        return {}
    if not manifest_path.is_file():
        problems.append("no root Cargo.toml")
        return {}
    if not (root / "Cargo.lock").is_file():
        problems.append("no Cargo.lock")
        return {}
    # `--all-features`: a tenferro dependency behind a feature (`tenferro-gpu-smoke`'s `cuda`)
    # is in the manifest and must be scanned too, but a default-feature resolve omits it.
    # CI runs `cargo fetch` first so that its sources are on disk for `--offline`.
    cmd = [cargo, "metadata", "--format-version", "1", "--offline", "--all-features",
           "--manifest-path", str(manifest_path)]
    # Without a platform filter cargo resolves every target's dependencies (for example
    # `cfg(loom)` ones) and wants their sources, which a host build never downloads, so
    # `--offline` fails on a clean cache. Only host-built sources can be scanned anyway.
    host = _host_triple(cargo)
    if host:
        cmd += ["--filter-platform", host]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=METADATA_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        problems.append(f"`cargo metadata --offline` did not run: {error}")
        return {}
    if result.returncode != 0:
        tail = result.stderr.strip().splitlines()[-1:] or ["no stderr"]
        problems.append(f"`cargo metadata --offline` failed: {tail[0]}")
        return {}
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError:
        problems.append("`cargo metadata --offline` printed invalid JSON")
        return {}
    if not isinstance(metadata, dict):
        problems.append("`cargo metadata --offline` printed no JSON object")
        return {}
    found: dict[str, pathlib.Path] = {}
    for pkg in metadata.get("packages", []):
        name = pkg.get("name", "")
        pkg_manifest = pkg.get("manifest_path")
        if (
            isinstance(name, str)
            and name.startswith("tenferro-")
            and isinstance(pkg_manifest, str)
        ):
            pkg_dir = pathlib.Path(pkg_manifest).parent
            if (pkg_dir / "Cargo.toml").is_file() and (pkg_dir / "src").is_dir():
                found.setdefault(name, pkg_dir)
    return found


def hidden_items(crate_dir: pathlib.Path) -> set[str]:
    """Names of `#[doc(hidden)] pub` items addressable by path (not methods).

    Lexical, not type-checked: it sees `#[doc(hidden)]` followed by a `pub` item that is
    not inside an `impl`/`trait` block. A hidden `pub use` contributes the names it
    re-exports. Methods are not nameable by path, so they are out of scope here.
    """
    names: set[str] = set()
    for file_path in iter_files(crate_dir / "src"):
        if file_path.suffix != ".rs":
            continue
        lines = code_lines(file_path.read_text(encoding="utf-8"))
        stack: list[bool] = []  # True = impl/trait body
        pending = False
        index = 0
        while index < len(lines):
            line = lines[index]
            stripped = line.strip()
            in_container = any(stack)
            hidden_attr = HIDDEN_ATTR_RE.match(stripped)
            inspect_line = line
            inspect_stripped = stripped
            if hidden_attr:
                pending = True
                remainder = hidden_attr.group(1).strip()
                if remainder:
                    inspect_line = remainder
                    inspect_stripped = remainder
                else:
                    inspect_stripped = ""
            if pending and inspect_stripped.startswith("#["):
                # Further attributes (`#[doc(hidden)] #[cfg(..)] pub fn`) before the item.
                inspect_line = LEADING_ATTRS_RE.sub("", inspect_line, count=1)
                inspect_stripped = inspect_line.strip()
            if pending and inspect_stripped and not inspect_stripped.startswith("#["):
                if not in_container:
                    if PUB_USE_RE.match(inspect_line):
                        statement = inspect_line
                        while ";" not in statement and index + 1 < len(lines):
                            index += 1
                            statement += " " + lines[index]
                        tail = statement.split("use", 1)[1]
                        names.update(
                            n for n in IDENT_RE.findall(tail) if n not in {"as", "self", "super", "crate", "pub"}
                        )
                    else:
                        match = ITEM_RE.match(inspect_line)
                        if match:
                            names.add(match.group(1))
                pending = False
            line = lines[index]
            is_container = bool(CONTAINER_RE.match(line))
            for char in line:
                if char == "{":
                    stack.append(is_container)
                    is_container = False
                elif char == "}" and stack:
                    stack.pop()
            index += 1
    return names


def banned_use_sites(
    root: pathlib.Path,
    crate: str,
    *,
    packages: dict[str, pathlib.Path] | None = None,
    ws_deps: dict[str, str] | None = None,
) -> list[tuple[str, str, int, str]]:
    """Return (file, item, line, why) for every reach-in from one extension crate."""
    if packages is None:
        packages = workspace_packages(root)
    ws_deps = workspace_dependencies(root) if ws_deps is None else ws_deps
    crate_dir = root / crate
    manifest = tomllib.loads((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
    own_package = manifest.get("package", {}).get("name", "")
    sites: list[tuple[str, str, int, str]] = []

    # 1. Manifest: any dependency table, resolving renames and workspace inheritance.
    entries = dependency_entries(manifest, ws_deps)
    banned_idents: dict[str, str] = dict(KNOWN_INTERNAL_IDENTS)
    seen_manifest_packages: set[str] = set()
    for alias, package in entries:
        if INTERNAL_PACKAGE.match(package):
            if package not in seen_manifest_packages:
                seen_manifest_packages.add(package)
                sites.append((f"{crate}/Cargo.toml", package, 1, "internal/implementation dependency"))
            banned_idents[alias.replace("-", "_")] = package
            if package in packages:
                other = tomllib.loads((packages[package] / "Cargo.toml").read_text(encoding="utf-8"))
                for ident in package_idents(other):
                    banned_idents[ident] = package
    # Also ban the idents of internal crates even when the manifest edge is absent
    # (a transitive re-export would still be a reach-in).
    for package, directory in packages.items():
        if INTERNAL_PACKAGE.match(package):
            other = tomllib.loads((directory / "Cargo.toml").read_text(encoding="utf-8"))
            for ident in package_idents(other):
                banned_idents.setdefault(ident, package)

    # 2. Hidden items of the public tenferro/workspace crates this crate depends on.
    # Map each reachable crate ident (including Cargo dependency aliases) to
    # (canonical_crate_ident, hidden_item_names).
    hidden: dict[str, tuple[str, set[str]]] = {}
    for alias, package in entries:
        if package != own_package and package in packages and not INTERNAL_PACKAGE.match(package):
            names = hidden_items(packages[package])
            if names:
                other = tomllib.loads((packages[package] / "Cargo.toml").read_text(encoding="utf-8"))
                canonical = canonical_package_ident(other)
                for ident in package_idents(other) | {alias.replace("-", "_")}:
                    hidden[ident] = (canonical, names)

    for file_path in iter_files(crate_dir):
        if file_path.suffix != ".rs":
            continue
        rel = file_path.relative_to(root).as_posix()
        lines = code_lines(file_path.read_text(encoding="utf-8"))
        text = "\n".join(lines)
        file_banned = _expand_source_crate_aliases(text, banned_idents)
        file_hidden = _expand_source_crate_aliases(text, hidden)
        for number, line in enumerate(lines, start=1):
            for ident, package in file_banned.items():
                if re.search(PATH_ROOT_TEMPLATE.format(ident=re.escape(ident)), line):
                    sites.append((rel, package, number, f"uses `{ident}`"))
            for match in INTERNAL_IDENT_RE.finditer(line):
                ident = match.group(1)
                if ident not in file_banned:
                    sites.append((rel, ident.replace("_", "-"), number, f"uses `{ident}`"))
        for ident, (canonical, names) in file_hidden.items():
            for match in re.finditer(r"\b" + re.escape(ident) + r"\s*::", text):
                start = match.start()
                prefix = text[max(0, start - 200) : start]
                last_stmt = re.split(r"[;{}]", prefix)[-1]
                is_use = re.search(r"\buse\b[^;]*$", last_stmt) is not None
                if is_use:
                    end = text.find(";", start)
                    segment_text = text[start : end if end != -1 else len(text)]
                else:
                    path_match = re.match(r"\w+(?:\s*::\s*\w+)*", text[start:])
                    segment_text = path_match.group(0) if path_match else ""
                for found in IDENT_RE.finditer(segment_text):
                    if found.group(0) in names and found.group(0) != ident:
                        line_no = text.count("\n", 0, start + found.start()) + 1
                        why = (
                            "uses a #[doc(hidden)] item"
                            if ident == canonical
                            else f"uses a #[doc(hidden)] item via alias `{ident}`"
                        )
                        sites.append((rel, f"{canonical}::{found.group(0)}", line_no, why))
    return sites


def _public_tenferro_dependencies(
    root: pathlib.Path, crates: tuple[str, ...], ws_deps: dict[str, str]
) -> dict[str, str]:
    """Map each public `tenferro-*` package an extension depends on to one depending crate."""
    wanted: dict[str, str] = {}
    for crate in crates:
        manifest = tomllib.loads((root / crate / "Cargo.toml").read_text(encoding="utf-8"))
        own = manifest.get("package", {}).get("name", "")
        for _alias, package in dependency_entries(manifest, ws_deps):
            if package.startswith("tenferro-") and not INTERNAL_PACKAGE.match(package) and package != own:
                wanted.setdefault(package, crate)
    return wanted


def _collect_packages(
    root: pathlib.Path,
    crates: tuple[str, ...],
    ws_deps: dict[str, str],
    errors: list[str] | None = None,
) -> dict[str, pathlib.Path]:
    packages = workspace_packages(root)
    if any(package not in packages for package in _public_tenferro_dependencies(root, crates, ws_deps)):
        for name, directory in resolved_external_packages(root, errors).items():
            packages.setdefault(name, directory)
    return packages


def allowance_still_used(root: pathlib.Path, rel: str, item: str) -> bool:
    """Whether the allowance's file still names the item.

    The hidden-item scan reports an item only while the resolved dependency marks it
    `#[doc(hidden)]`. This crate pins a release, but `upstream-main.yml` rewrites the pin
    to tenferro-rs `main`: an item that `main` publishes stops being a violation, and
    keying staleness on the scan alone would then demand deletion of an allowance whose
    use is still in the tree (and which the pinned release still needs). The documented
    contract is that an entry goes stale when the *use* is gone, so look for the item's
    last path segment in the file's code, with comments and strings stripped.
    """
    path = root / rel
    if not path.is_file():
        return False
    name = item.rsplit("::", 1)[-1]
    text = "\n".join(code_lines(path.read_text(encoding="utf-8")))
    return re.search(r"\b" + re.escape(name) + r"\b", text) is not None


def check_extensions_use_public_api_only(
    root: pathlib.Path = ROOT,
    crates: tuple[str, ...] | None = None,
    allowances: dict[tuple[str, str], str] | None = None,
    *,
    packages: dict[str, pathlib.Path] | None = None,
) -> list[str]:
    """Extension crates may not depend on internal/implementation crates or hidden items.

    Name-based, not type-checked: `use tenferro_gpu::cuda;` followed by `cuda::Hidden`
    and glob imports are not resolved; a hidden item is recognised by its path segments.
    """
    crates = extension_crates(root) if crates is None else crates
    allowances = load_allowances() if allowances is None else allowances
    ws_deps = workspace_dependencies(root)
    resolve_errors: list[str] = []
    resolved_packages = (
        _collect_packages(root, crates, ws_deps, resolve_errors) if packages is None else packages
    )
    violations: list[str] = []
    # A public tenferro-* dependency whose source is not available cannot be scanned for
    # #[doc(hidden)] items: that is a failure, never a silent pass.
    for package in _public_tenferro_dependencies(root, crates, ws_deps):
        if package not in resolved_packages:
            reason = f" ({'; '.join(resolve_errors)})" if resolve_errors else ""
            violations.append(f"crate-boundary: unresolved {package} (hidden-item check skipped){reason}")
    used: set[tuple[str, str]] = set()
    for crate in crates:
        for rel, item, line_no, why in banned_use_sites(
            root, crate, packages=resolved_packages, ws_deps=ws_deps
        ):
            key = (rel, item)
            if key in allowances:
                used.add(key)
                continue
            violations.append(
                f"{rel}:{line_no}: `{item}` ({why}); extensions use the public API only (#2694)"
            )
    for key, reason in allowances.items():
        if key not in used and not allowance_still_used(root, *key):
            violations.append(
                f"stale allowance {key[0]} / `{key[1]}` ({reason}): the use is gone, delete the entry"
            )
    return violations


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=ROOT,
        help="Workspace root directory to check (default: repository root).",
    )
    parser.add_argument(
        "--allowances",
        type=pathlib.Path,
        default=None,
        help="Path to crate-boundary-allowances.toml (default: <root>/scripts/crate-boundary-allowances.toml).",
    )
    parser.add_argument(
        "--no-allowances",
        action="store_true",
        help="Ignore the allowances file and report every banned use.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    crates = extension_crates(root)
    if args.no_allowances:
        allowances: dict[tuple[str, str], str] = {}
    else:
        allowances_path = (
            args.allowances.resolve()
            if args.allowances is not None
            else root / "scripts" / "crate-boundary-allowances.toml"
        )
        try:
            allowances = load_allowances(allowances_path)
        except (OSError, ValueError, tomllib.TOMLDecodeError) as error:
            print(f"crate-boundary check failed:\n  {error}", file=sys.stderr)
            return 1

    violations = [
        *check_extension_features_use_public_crates(root, crates),
        *check_extensions_use_public_api_only(root, crates, allowances),
    ]
    if violations:
        print(f"crate-boundary check failed ({len(crates)} tenferro-* crate(s) checked):", file=sys.stderr)
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        return 1
    print(f"crate-boundary-ok ({len(crates)} tenferro-* crate(s) checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
