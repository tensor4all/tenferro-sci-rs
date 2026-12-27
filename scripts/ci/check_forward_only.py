"""Build standalone CPU consumers with and without the adapters' default features."""

import json
import os
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    with (ROOT / "Cargo.toml").open("rb") as stream:
        workspace = tomllib.load(stream)["workspace"]
    cpu_version = json.dumps(workspace["dependencies"]["tenferro-cpu"]["version"])
    tensor_version = json.dumps(workspace["dependencies"]["tenferro-tensor"]["version"])
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", str(ROOT / "target"))

    for adapter in ("tenferro-nn", "tenferro-special"):
        crate = ROOT / "crates" / adapter
        with tempfile.TemporaryDirectory(prefix=f"forward-only-{adapter}-") as directory:
            consumer = Path(directory)
            shutil.copyfile(crate / "tests/fixtures/forward_only.rs", consumer / "main.rs")
            shutil.copyfile(ROOT / "Cargo.lock", consumer / "Cargo.lock")
            manifest = consumer / "Cargo.toml"
            manifest.write_text(
                f"""[package]
name = "forward-only-{adapter}"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[[bin]]
name = "forward-only-{adapter}"
path = "main.rs"

[features]
default = ["{adapter}/default"]

[dependencies]
{adapter} = {{ path = {json.dumps(str(crate), ensure_ascii=False)}, default-features = false }}
tenferro-cpu = {{ version = {cpu_version}, default-features = false, features = ["dtype-f64"] }}
tenferro-tensor = {{ version = {tensor_version}, default-features = false }}

[profile.ci]
inherits = "test"
debug = 0
incremental = false
strip = "symbols"
""",
                encoding="utf-8",
            )
            for mode, flags in (("forward-only", ["--no-default-features"]), ("default", [])):
                config = ["--manifest-path", str(manifest), *flags]
                tree = subprocess.check_output(
                    ["cargo", "tree", "--color", "never", "--edges", "normal", "--prefix", "none", *config],
                    cwd=ROOT,
                    env=env,
                    text=True,
                )
                has_ad = any(line.startswith("tenferro-ad ") for line in tree.splitlines())
                dependency = "present" if has_ad else "absent"
                result = f"{adapter} ({mode}): tenferro-ad {dependency}"
                if has_ad != (mode == "default"):
                    raise SystemExit(f"Unexpected dependency graph: {result}")
                print(result, flush=True)
                subprocess.run(
                    ["cargo", "run", "--quiet", "--profile", "ci", *config],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )


if __name__ == "__main__":
    main()
