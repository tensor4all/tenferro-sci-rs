"""Unit tests for `scripts/check_doc_snippets.py`."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import check_doc_snippets as checker  # noqa: E402


class CheckDocSnippetsTests(unittest.TestCase):
    def test_repo_docs_are_in_sync(self) -> None:
        checked, errors = checker.check_docs(ROOT)
        self.assertEqual(errors, [])
        self.assertGreaterEqual(checked, 15)

    def test_missing_source_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "docs" / "guide.md"
            doc.parent.mkdir(parents=True)
            doc.write_text(
                "<!-- snippet-source: crates/missing/examples/a.rs -->\n"
                "```rust\nfn main() {}\n```\n"
                "<!-- end-snippet-source -->\n",
                encoding="utf-8",
            )
            checked, errors = checker.check_docs(root)
            self.assertEqual(checked, 1)
            self.assertEqual(len(errors), 1)
            self.assertIn("does not exist", errors[0])

    def test_drifted_snippet_is_rejected_and_sync_restores_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "crates" / "demo" / "tests" / "snippets.rs"
            src.parent.mkdir(parents=True)
            src.write_text(
                "#[test]\nfn t() {\n    // snippet: demo\n    let x = 2;\n    // end-snippet\n    assert_eq!(x, 2);\n}\n",
                encoding="utf-8",
            )
            doc = root / "docs" / "guide.md"
            doc.parent.mkdir(parents=True)
            doc.write_text(
                "<!-- snippet-source: crates/demo/tests/snippets.rs#demo -->\n"
                "```rust\nlet x = 1;\n```\n"
                "<!-- end-snippet-source -->\n",
                encoding="utf-8",
            )
            checked, errors = checker.check_docs(root)
            self.assertEqual(checked, 1)
            self.assertEqual(len(errors), 1)
            self.assertIn("out of sync", errors[0])

            _, sync_errors = checker.check_docs(root, sync=True)
            self.assertEqual(sync_errors, [])
            checked_after, errors_after = checker.check_docs(root)
            self.assertEqual(checked_after, 1)
            self.assertEqual(errors_after, [])


if __name__ == "__main__":
    unittest.main()
