"""Tests of scripts/ci/change_policy.py (stdlib only)."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import change_policy as policy  # noqa: E402

CRATES = ["tenferro-gpu-smoke"]


class ClassifyTests(unittest.TestCase):
    def test_gpu_crate_needs_the_gpu_run(self) -> None:
        result = policy.classify(["crates/tenferro-gpu-smoke/tests/cufft_smoke.rs"], CRATES)
        self.assertTrue(result["run_gpu"])

    def test_manifest_lockfile_and_runpod_files_need_the_gpu_run(self) -> None:
        for path in ("Cargo.toml", "Cargo.lock", ".github/workflows/runpod-gpu-test.yml",
                     "scripts/ci/runpod_provision.py", "scripts/ci/install_cutensor.sh"):
            with self.subTest(path=path):
                self.assertTrue(policy.classify([path], CRATES)["run_gpu"])

    def test_cores_docs_and_other_crates_do_not(self) -> None:
        paths = ["crates/tsci-specials/src/lib.rs", "crates/tenferro-krylov/src/lib.rs",
                 "README.md", ".github/workflows/ci.yml", "crates/tenferro-gpu-smoke-other/x.rs"]
        result = policy.classify(paths, CRATES)
        self.assertFalse(result["run_gpu"])

    def test_no_paths_fails_safe(self) -> None:
        self.assertTrue(policy.classify([], CRATES)["run_gpu"])

    def test_committed_crate_list_is_read(self) -> None:
        self.assertEqual(
            policy.gpu_crates(),
            ["tenferro-fft", "tenferro-einsum", "tenferro-ext-tropical", "tenferro-gpu-smoke"],
        )

    def test_main_writes_json_and_github_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "out")
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}), redirect_stdout(stdout):
                self.assertEqual(policy.main(["--path", "README.md", "--base", "a", "--head", "b"]), 0)
            self.assertFalse(json.loads(stdout.getvalue())["run_gpu"])
            lines = output.read_text().splitlines()
            self.assertEqual(lines[0], "run_gpu=false")
            self.assertTrue(lines[1].startswith("reason="))


if __name__ == "__main__":
    unittest.main()
