"""Check package-index metadata from `cargo metadata --no-deps` JSON on stdin."""

import json
import sys
from pathlib import Path


CORES = ("tsci-specials", "tsci-optimize", "tsci-interpolate", "tsci-integrate")
MIGRATED_EXTENSIONS = ("tenferro-fft", "tenferro-einsum", "tenferro-ext-tropical")
CHECKED_PACKAGES = (*CORES, *MIGRATED_EXTENSIONS)


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    try:
        metadata = json.load(sys.stdin)
    except json.JSONDecodeError as error:
        fail(f"invalid cargo metadata JSON: {error}")

    packages = {package["name"]: package for package in metadata.get("packages", [])}
    members = set(metadata.get("workspace_members", []))
    errors: list[str] = []

    for name in CHECKED_PACKAGES:
        package = packages.get(name)
        if package is None:
            errors.append(f"{name}: not present in cargo metadata")
            continue

        package_error_count = len(errors)
        manifest_path = Path(package["manifest_path"])
        if manifest_path.parent.name != name:
            errors.append(f"{name}: package name must match its directory")
        if package["id"] not in members:
            errors.append(f"{name}: not a workspace member")

        for field in ("description", "license", "repository", "documentation"):
            value = package.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{name}: missing package.{field}")

        readme = package.get("readme")
        readme_path = (manifest_path.parent / readme).resolve() if isinstance(readme, str) else None
        if (
            readme_path is None
            or not readme_path.is_file()
            or manifest_path.parent.resolve() not in readme_path.parents
        ):
            errors.append(f"{name}: package.readme must point to a file in the crate directory")

        rust_version = package.get("rust_version")
        if not isinstance(rust_version, str) or not rust_version.strip():
            errors.append(f"{name}: missing effective rust-version")

        keywords = package.get("keywords")
        if not isinstance(keywords, list) or not keywords or len(keywords) > 5:
            errors.append(f"{name}: package.keywords must contain between one and five entries")

        categories = package.get("categories")
        if not isinstance(categories, list) or not categories:
            errors.append(f"{name}: package.categories must be non-empty")

        package_metadata = package.get("metadata") or {}
        docs_rs = (package_metadata.get("docs") or {}).get("rs") or {}
        if docs_rs.get("all-features") is not True:
            configured_features = docs_rs.get("features")
            if not isinstance(configured_features, list):
                errors.append(f"{name}: docs.rs must configure all features or list the feature set")
            else:
                features_map = package.get("features") or {}
                enabled = set(configured_features)
                if docs_rs.get("no-default-features") is not True and "default" in features_map:
                    enabled.add("default")
                # Expand transitive same-crate features enabled by `default` or listed features.
                queue = list(enabled)
                while queue:
                    feat = queue.pop()
                    for dep in features_map.get(feat, []):
                        if dep in features_map and dep not in enabled:
                            enabled.add(dep)
                            queue.append(dep)
                # Test-only features (such as `tenferro-einsum`'s `ledger`) are intentionally excluded from docs.rs.
                ignored_test_features = {"default", "ledger"}
                package_features = set(features_map) - ignored_test_features
                missing = package_features - enabled
                if missing:
                    errors.append(f"{name}: docs.rs does not build features: {', '.join(sorted(missing))}")

        if len(errors) == package_error_count:
            docs_build = "all features" if docs_rs.get("all-features") is True else "configured features"
            print(f"{name}: metadata ok (rust-version {rust_version}; docs.rs {docs_build})")

    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
