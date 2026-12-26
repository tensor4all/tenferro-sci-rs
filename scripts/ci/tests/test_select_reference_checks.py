"""Tests of the reference-check selection and of its manifest (stdlib only, plus git)."""

from __future__ import annotations

import ast
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_reference_check  # noqa: E402
import select_reference_checks as selector  # noqa: E402

ROOT = selector.ROOT
MANIFEST = selector.load_manifest()
CHECKS = {check["id"]: check for check in MANIFEST["check"]}
DATA = "crates/tsci-specials/tests/data"


def ids(changes, manifest=MANIFEST, root=ROOT):
    return [check["id"] for check in selector.select(changes, manifest, root)[0]]


def modified(*paths):
    return [("M", path) for path in paths]


ALL = list(CHECKS)


class SelectionTests(unittest.TestCase):
    def test_a_script_selects_its_check(self) -> None:
        self.assertEqual(ids(modified("scripts/gen_krylov_reference.py")), ["krylov"])

    def test_an_imported_module_selects_every_importer(self) -> None:
        chosen = ids(modified("scripts/bessel_ik_oracle.py"))
        self.assertEqual(chosen, ["tsci-specials-bessel-derivative", "tsci-specials-bessel-ik"])
        chosen = ids(modified("scripts/gen_noncentral_reference.py"))
        for check in ("noncentral", "noncentral-inverses", "parameter-inverse", "n-dfd-inverse"):
            self.assertIn(check, chosen)

    def test_a_data_file_and_a_rust_table_select_their_check(self) -> None:
        self.assertEqual(ids(modified(f"{DATA}/boxcox.csv")), ["tsci-specials-boxcox"])
        self.assertEqual(ids(modified("crates/tsci-specials/src/airy_zeros.rs")), ["tsci-specials-airy-kelvin-zeros"])
        self.assertEqual(ids(modified("crates/tsci-optimize/tests/data/bfgs/runs.csv")), ["tsci-optimize"])

    def test_an_added_file_in_a_checked_directory_selects_its_check(self) -> None:
        self.assertEqual(ids([("A", "crates/tsci-interpolate/tests/data/aaa/new.csv")]), ["tsci-interpolate"])

    def test_sources_docs_and_unchecked_scripts_select_nothing(self) -> None:
        paths = [
            "crates/tsci-specials/src/lib.rs",
            "crates/tsci-specials/tests/bessel_findings.rs",
            "docs/specials-audit.md",
            "changelog.d/1-x.md",
            "README.md",
            "Cargo.toml",
            "Cargo.lock",
            "scripts/gen_specials_reference.py",
        ]
        self.assertEqual(ids(modified(*paths)), [])

    def test_the_union_of_several_paths_is_selected(self) -> None:
        chosen = ids(modified(f"{DATA}/boxcox.csv", "README.md", f"{DATA}/lmbda.csv"))
        self.assertEqual(sorted(chosen), ["tsci-specials-boxcox", "tsci-specials-lmbda"])

    def test_configuration_and_shared_tooling_select_all(self) -> None:
        for path in (
            ".github/workflows/ci.yml",
            ".github/workflows/runpod-gpu-test.yml",
            "scripts/ci/select_reference_checks.py",
            "scripts/ci/RUNPOD.md",
            "scripts/reference_data.py",
            "scripts/download.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(ids(modified(path)), ALL)

    def test_an_unknown_path_selects_all(self) -> None:
        for path in ("scripts/gen_new_reference.py", f"{DATA}/new_table.csv", "pyproject.toml",
                     "scripts/mpmath.py", "crates/tsci-specials/build.py"):
            with self.subTest(path=path):
                self.assertEqual(ids([("A", path)]), ALL)
        self.assertEqual(ids(modified("README.md", "uv.toml")), ALL)

    def test_a_deleted_renamed_or_retyped_path_selects_all(self) -> None:
        for status in ("D", "R", "C", "T", "U"):
            with self.subTest(status=status):
                self.assertEqual(ids([(status, "README.md")]), ALL)

    def test_no_change_list_selects_all(self) -> None:
        self.assertEqual(ids([]), ALL)
        self.assertEqual(ids(None), ALL)

    def test_an_unreadable_script_selects_all(self) -> None:
        with mock.patch.object(selector, "script_closure", side_effect=SyntaxError("x")):
            self.assertEqual(ids(modified("README.md")), ALL)

    def test_globs(self) -> None:
        self.assertTrue(selector.matches("a.md", ["**/*.md"]))
        self.assertTrue(selector.matches("a/b/c.md", ["**/*.md"]))
        self.assertTrue(selector.matches("crates/x/src/a/b.rs", ["crates/**/*.rs"]))
        self.assertFalse(selector.matches("crates/x/y/Cargo.toml", ["crates/*/Cargo.toml"]))
        self.assertFalse(selector.matches("axmd", ["**/*.md"]))


def edited(edit) -> dict:
    manifest = copy.deepcopy(MANIFEST)
    edit(manifest, {check["id"]: check for check in manifest["check"]})
    return manifest


def after_manifest_change(old: dict | None, new: dict = MANIFEST, paths: tuple[str, ...] = ()):
    changes = modified(selector.MANIFEST, *paths)
    return [check["id"] for check in selector.select(changes, new, ROOT, old)[0]]


class ManifestChangeTests(unittest.TestCase):
    def test_comments_and_formatting_select_nothing(self) -> None:
        self.assertEqual(after_manifest_change(copy.deepcopy(MANIFEST)), [])

    def test_an_added_check_is_selected(self) -> None:
        old = edited(lambda m, c: m["check"].remove(c["krylov"]))
        self.assertEqual(after_manifest_change(old), ["krylov"])

    def test_a_change_of_any_field_selects_the_check(self) -> None:
        for field, value in (("name", "x"), ("timeout_minutes", 99), ("commands", ["python3 a.py"]),
                             ("paths", []), ("new_field", True)):
            with self.subTest(field=field):
                old = edited(lambda m, c: c["krylov"].update({field: value}))
                self.assertEqual(after_manifest_change(old), ["krylov"])

    def test_the_selection_by_paths_is_added(self) -> None:
        old = edited(lambda m, c: c["krylov"].update(timeout_minutes=99))
        self.assertEqual(after_manifest_change(old, paths=(f"{DATA}/boxcox.csv",)),
                         ["tsci-specials-boxcox", "krylov"])

    def test_a_path_dropped_from_an_entry_still_selects_its_check(self) -> None:
        dropped = f"{DATA}/boxcox.csv"
        new = edited(lambda m, c: c["tsci-specials-boxcox"].update(paths=[]))
        self.assertEqual(after_manifest_change(MANIFEST, new, (dropped,)), ["tsci-specials-boxcox"])

    def test_a_removed_or_renamed_check_selects_all(self) -> None:
        removed = edited(lambda m, c: m["check"].remove(c["krylov"]))
        renamed = edited(lambda m, c: c["krylov"].update(id="krylov-2"))
        for new in (removed, renamed):
            self.assertEqual(after_manifest_change(MANIFEST, new), [c["id"] for c in new["check"]])

    def test_a_changed_top_level_key_selects_all(self) -> None:
        for key, value in (("run_all", []), ("no_effect", []), ("new_key", 1)):
            with self.subTest(key=key):
                old = edited(lambda m, c: m.update({key: value}))
                self.assertEqual(after_manifest_change(old), ALL)

    def test_unchecked_scripts_may_change_for_scripts_only(self) -> None:
        old = edited(lambda m, c: m["unchecked_scripts"].pop("scripts/gen_specials_reference.py"))
        self.assertEqual(after_manifest_change(old), [])
        new = edited(lambda m, c: m["unchecked_scripts"].update({f"{DATA}/new.csv": "x"}))
        self.assertEqual(after_manifest_change(MANIFEST, new), ALL)

    def test_a_command_moved_to_unchecked_scripts_selects_its_check(self) -> None:
        new = edited(lambda m, c: (c["poisson"]["commands"].pop(0),
                                   m["unchecked_scripts"].update({"scripts/x.py": "moved"})))
        self.assertEqual(after_manifest_change(MANIFEST, new), ["poisson"])

    def test_duplicate_ids_and_broken_manifests_select_all(self) -> None:
        duplicate = edited(lambda m, c: m["check"].append(dict(c["krylov"])))
        self.assertEqual(len(after_manifest_change(MANIFEST, duplicate)), len(ALL) + 1)
        for old in (None, duplicate, {}, {**MANIFEST, "check": [{}]}, {**MANIFEST, "unchecked_scripts": 1}):
            with self.subTest(old=type(old)):
                self.assertEqual(after_manifest_change(old), ALL)

    def test_a_manifest_that_is_new_or_gone_selects_all(self) -> None:
        for status in ("A", "D", "R"):
            with self.subTest(status=status):
                old = None if status == "A" else MANIFEST
                chosen = selector.select([(status, selector.MANIFEST)], MANIFEST, ROOT, old)[0]
                self.assertEqual(len(chosen), len(ALL))

    def test_every_other_ci_file_selects_all(self) -> None:
        for path in tracked():
            if path.startswith(("scripts/ci/", ".github/workflows/")) and path != selector.MANIFEST:
                with self.subTest(path=path):
                    self.assertTrue(selector.runs_all(path, MANIFEST))


class ImportTests(unittest.TestCase):
    def test_imports_are_followed_transitively_and_inside_functions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            (root / "scripts/a.py").write_text("import os, b\ndef f():\n    from c import g\n")
            (root / "scripts/b.py").write_text("from d import x\n")
            (root / "scripts/c.py").write_text("")
            (root / "scripts/d.py").write_text("import a\n")
            (root / "scripts/e.py").write_text("")
            closure = selector.script_closure(root, {"commands": ["uv run scripts/a.py --check"]})
        self.assertEqual(closure, {f"scripts/{name}.py" for name in "abcd"})


class GitDiffTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.git("init", "-q", "-b", "main")
        (self.root / "old.txt").write_text("content that stays the same\n")
        (self.root / "gone.txt").write_text("other\n")
        self.base = self.commit("base")

    def git(self, *args: str) -> str:
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
                   GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")
        return subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=self.root, env=env,
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def test_both_names_of_a_rename_and_a_deletion_are_reported(self) -> None:
        (self.root / "old.txt").rename(self.root / "new name.txt")
        (self.root / "gone.txt").unlink()
        head = self.commit("change")
        changes = selector.git_changes(self.base, head, False, self.root)
        self.assertEqual(sorted(changes), [("D", "gone.txt"), ("R", "new name.txt"), ("R", "old.txt")])

    def test_a_pull_request_is_measured_from_the_merge_base(self) -> None:
        self.git("checkout", "-q", "-b", "pr")
        (self.root / "pr.txt").write_text("pr\n")
        head = self.commit("pr")
        self.git("checkout", "-q", "main")
        (self.root / "main.txt").write_text("main\n")
        base = self.commit("main")
        self.assertEqual(selector.git_changes(base, head, True, self.root), [("A", "pr.txt")])

    def test_a_diff_that_git_cannot_make_is_none(self) -> None:
        for base in ("", "0" * 40, "1" * 40, "--output=x"):
            with self.subTest(base=base):
                self.assertIsNone(selector.git_changes(base, self.base, False, self.root))
                self.assertIsNone(selector.git_old_manifest(base, self.base, False, self.root))

    def write_manifest(self, text: str, message: str) -> str:
        path = self.root / selector.MANIFEST
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return self.commit(message)

    def test_the_old_manifest_is_read_at_the_comparison_base(self) -> None:
        fork = self.write_manifest("value = 1\n", "manifest")
        self.git("checkout", "-q", "-b", "pr")
        head = self.write_manifest("value = 2\n", "pr")
        self.git("checkout", "-q", "main")
        (self.root / "main.txt").write_text("main\n")
        self.write_manifest("value = 3\n", "main")
        base = self.git("rev-parse", "main")
        # A pull request reads it at the merge base, a push at `before`.
        self.assertEqual(selector.git_old_manifest(base, head, True, self.root), {"value": 1})
        self.assertEqual(selector.git_old_manifest(base, head, False, self.root), {"value": 3})
        self.assertEqual(selector.git_old_manifest(fork, head, False, self.root), {"value": 1})

    def test_a_missing_or_unreadable_old_manifest_is_none(self) -> None:
        self.assertIsNone(selector.git_old_manifest(self.base, self.base, False, self.root))
        broken = self.write_manifest("not [ toml\n", "broken")
        self.assertIsNone(selector.git_old_manifest(broken, broken, False, self.root))


class CommandLineTests(unittest.TestCase):
    def outputs(self, argv: list[str]) -> dict[str, str]:
        with tempfile.NamedTemporaryFile("r+") as output:
            with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": output.name}), redirect_stdout(io.StringIO()):
                self.assertEqual(selector.main(argv), 0)
            return dict(line.split("=", 1) for line in output.read().splitlines())

    def test_all_and_a_failed_diff_give_the_whole_matrix(self) -> None:
        for argv in (["--all"], ["--push", "--base", "0" * 40, "--head", "HEAD"]):
            with self.subTest(argv=argv):
                outputs = self.outputs(argv)
                include = json.loads(outputs["matrix"])["include"]
                self.assertEqual([item["id"] for item in include], ALL)
                self.assertEqual(outputs["count"], str(len(ALL)))

    def test_an_empty_selection_has_count_zero(self) -> None:
        with mock.patch.object(selector, "git_changes", return_value=[("M", "README.md")]):
            self.assertEqual(self.outputs(["--pull-request"])["count"], "0")

    def test_a_manifest_change_is_compared_with_the_base(self) -> None:
        old = edited(lambda m, c: c["krylov"].update(timeout_minutes=99))
        with mock.patch.object(selector, "git_changes", return_value=modified(selector.MANIFEST)), \
                mock.patch.object(selector, "git_old_manifest", return_value=old) as read:
            self.assertEqual(self.outputs(["--pull-request", "--base", "a", "--head", "b"])["count"], "1")
        read.assert_called_once_with("a", "b", True)

    def test_the_runner_runs_the_commands_and_stops_at_a_failure(self) -> None:
        done = subprocess.CompletedProcess([], 0)
        failed = subprocess.CompletedProcess([], 2)
        unchanged = mock.patch.object(run_reference_check, "tracked_changes", return_value=b"")
        with unchanged, mock.patch.object(subprocess, "run", side_effect=[failed, done]) as run, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(run_reference_check.main(["chi-square"]), 1)
        self.assertEqual(run.call_count, 1)
        with unchanged, mock.patch.object(subprocess, "run", return_value=done) as run, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(run_reference_check.main(["chi-square"]), 0)
        self.assertEqual([" ".join(c.args[0]) for c in run.call_args_list], CHECKS["chi-square"]["commands"])


class RunnerGuardTests(unittest.TestCase):
    """The runner in a temporary repository, with real commands and git."""

    setUp = GitDiffTests.setUp
    git = GitDiffTests.git
    commit = GitDiffTests.commit

    def run_commands(self, *scripts: str) -> tuple[int, str]:
        commands = []
        for number, body in enumerate(scripts):
            (self.root / f"c{number}.py").write_text(body)
            commands.append(f"python3 c{number}.py")
        manifest = {"check": [{"id": "x", "commands": commands}]}
        with tempfile.TemporaryFile("w+") as output:
            with mock.patch.object(run_reference_check, "ROOT", self.root), mock.patch.object(
                run_reference_check, "load_manifest", return_value=manifest
            ), redirect_stdout(output):
                status = run_reference_check.main(["x"])
            output.seek(0)
            return status, output.read()

    def test_reading_and_untracked_files_pass(self) -> None:
        status, _ = self.run_commands("open('old.txt').read()", "open('new.txt', 'w').write('x')")
        self.assertEqual(status, 0)

    def test_a_command_that_writes_a_tracked_file_fails_and_names_it(self) -> None:
        for body in ("open('old.txt', 'w').write('other')", "import os; os.remove('old.txt')"):
            with self.subTest(body=body):
                self.git("checkout", "-q", "--", "old.txt")
                status, output = self.run_commands(body, "open('ran', 'w')")
                self.assertEqual(status, 1)
                self.assertIn("old.txt", output)
                self.assertFalse((self.root / "ran").exists())

    def test_a_write_to_an_already_modified_file_fails(self) -> None:
        (self.root / "old.txt").write_text("edited before the run")
        self.assertEqual(self.run_commands("pass")[0], 0)
        self.assertEqual(self.run_commands("open('old.txt', 'w').write('again')")[0], 1)


def tracked() -> list[str]:
    return subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True,
                          text=True).stdout.split("\0")[:-1]


def modes(path: str) -> set[str]:
    """The check modes a script offers: its string constants `--check` and `--self-test`."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return {node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value in ("--check", "--self-test")}


class ManifestTests(unittest.TestCase):
    def test_entries_are_well_formed(self) -> None:
        self.assertEqual(len(CHECKS), len(MANIFEST["check"]), "duplicate id")
        for check in MANIFEST["check"]:
            with self.subTest(check["id"]):
                self.assertRegex(check["id"], r"^[a-z0-9-]+$")
                self.assertGreater(check["timeout_minutes"], 0)
                self.assertTrue(check["commands"])
                for command in check["commands"]:
                    self.assertRegex(command, r"^(uv run|python3) \S+\.py( |$)")

    def test_every_named_path_exists(self) -> None:
        files = tracked()
        for check in MANIFEST["check"]:
            for pattern in selector.command_scripts(check) + check.get("paths", []):
                with self.subTest(check=check["id"], pattern=pattern):
                    self.assertTrue(any(selector.matches(f, [pattern]) for f in files))
        for script in MANIFEST["unchecked_scripts"]:
            with self.subTest(script=script):
                self.assertIn(script, files)

    def test_every_check_mode_is_run_or_listed_with_a_reason(self) -> None:
        run = {}
        for check in MANIFEST["check"]:
            for command in check["commands"]:
                words = command.split()
                script = next(word for word in words if word.endswith(".py"))
                run.setdefault(script, set()).update(w for w in words if w.startswith("--"))
        unchecked = MANIFEST["unchecked_scripts"]
        for path in tracked():
            if not path.endswith(".py") or path.startswith("scripts/ci/"):
                continue
            with self.subTest(path=path):
                if path in run:
                    self.assertNotIn(path, unchecked)
                    self.assertLessEqual(modes(path), run[path], "a check mode of this script is not run")
                elif modes(path):
                    imported = any(path in selector.script_closure(ROOT, c) for c in MANIFEST["check"])
                    self.assertTrue(path in unchecked and unchecked[path] and not imported,
                                    "add this script to scripts/ci/reference_checks.toml")

    def test_no_effect_globs_cover_no_script_and_no_data(self) -> None:
        for path in tracked():
            data = "/tests/data/" in path and not path.endswith((".md", ".rs", ".py"))
            if data or (path.startswith("scripts/") and path.endswith(".py")):
                with self.subTest(path=path):
                    self.assertFalse(selector.matches(path, MANIFEST["no_effect"]))

    def test_a_data_file_named_by_a_check_script_is_declared_by_that_check(self) -> None:
        by_name: dict[str, list[str]] = {}
        for path in tracked():
            if path.startswith("crates/") and "/tests/data/" in path and path.endswith((".csv", ".txt", ".json")):
                by_name.setdefault(path.rsplit("/", 1)[1], []).append(path)
        for check in MANIFEST["check"]:
            # A check that reads one table of its script (`--only`) does not read the others named there.
            if any("--only" in command.split() for command in check["commands"]):
                table = check["commands"][0].split()[-1]
                self.assertIn(f"{DATA}/{table}", check["paths"])
                continue
            for script in selector.command_scripts(check):
                tree = ast.parse((ROOT / script).read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        paths = by_name.get(node.value, [])
                        # A name used in several directories does not say which file is read.
                        if len(paths) == 1:
                            with self.subTest(check=check["id"], file=paths[0]):
                                self.assertTrue(selector.matches(paths[0], check.get("paths", [])))


if __name__ == "__main__":
    unittest.main()
