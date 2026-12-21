#!/usr/bin/env python3
"""Tests for the public-API-only gate of check-crate-boundaries.py (#2694 step 4).

Derived from tensor4all/tenferro-rs `scripts/test-check-crate-boundaries.py`
at commit c557fc1b07af680627ca3aa3c045788679219150, adapted for tenferro-sci-rs
workspace discovery (`tenferro-*` workspace members; `tsci-*` cores out of scope).

A gate whose failure has not been demonstrated is not a gate: `Violation*` fixtures must be
reported, `Legitimate*` fixtures must not, so an edit that stops the script detecting (or
makes it over-fire) fails here.
"""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("check_crate_boundaries", SCRIPTS / "check-crate-boundaries.py")
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def workspace_toml(members, ws_deps=""):
    members_list = ", ".join(f'"{m}"' for m in members)
    deps_block = f"\n[workspace.dependencies]\n{ws_deps}\n" if ws_deps else ""
    return f"[workspace]\nresolver = \"3\"\nmembers = [{members_list}]\n{deps_block}"


def manifest(name, deps="", lib="", features=""):
    feat_block = f"\n[features]\n{features}\n" if features else ""
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\n{lib}{feat_block}\n[dependencies]\n{deps}\n'


def dep(name):
    return f'{name} = {{ path = "../{name}" }}\n'


# Mock upstream crates placed under crates/ (NOT listed as workspace members, so only
# the extension crate under test is selected by `extension_crates(root)`).
BASE = {
    "crates/tenferro-gpu/Cargo.toml": manifest("tenferro-gpu"),
    "crates/tenferro-gpu/src/lib.rs": (
        "#[doc(hidden)]\npub struct CudaEngine;\n"
        "#[doc(hidden)]\npub mod raw {\n    pub fn with_cuda_engine() {}\n}\n"
        "#[doc(hidden)] pub fn inline_hidden() {}\n"
        "#[doc(hidden)]\npub use inner::ReExportedHidden;\n"
        "pub struct PublicWindow;\n"
        "pub struct Holder;\nimpl Holder {\n    #[doc(hidden)]\n    pub fn internal_method(&self) {}\n}\n"
    ),
    "crates/tenferro-internal-ops/Cargo.toml": manifest(
        "tenferro-internal-ops", lib='[lib]\nname = "tenferro_ops"\n'
    ),
    "crates/tenferro-internal-ops/src/lib.rs": "pub struct Op;\n",
    "crates/tenferro-cpu-basic/Cargo.toml": manifest("tenferro-cpu-basic"),
    "crates/tenferro-cpu-basic/src/lib.rs": "pub struct PooledUninitOutput;\n",
    "crates/tsci-core/Cargo.toml": manifest("tsci-core"),
    "crates/tsci-core/src/lib.rs": "pub fn pure() {}\n",
}


def build(tmp, extra, *, members=("crates/tenferro-krylov", "crates/tsci-core"), ws_deps=""):
    files = {
        "Cargo.toml": workspace_toml(members, ws_deps=ws_deps),
        **BASE,
        **extra,
    }
    for rel, text in files.items():
        path = Path(tmp) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def run(extra, allowances=None, *, members=("crates/tenferro-krylov", "crates/tsci-core"), ws_deps=""):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build(tmp, extra, members=members, ws_deps=ws_deps)
        crates = gate.extension_crates(root)
        return [
            *gate.check_extension_features_use_public_crates(root, crates),
            *gate.check_extensions_use_public_api_only(root, crates, allowances or {}),
        ]


def write_allowances(tmp, item, file):
    path = Path(tmp) / "scripts" / "crate-boundary-allowances.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'[[allow]]\nitem = "{item}"\nremoved_by = "#2694 step 1"\nreason = "test"\nfiles = ["{file}"]\n',
        encoding="utf-8",
    )


def ext_crate(deps, src, *, name="tenferro-krylov", features=""):
    return {
        f"crates/{name}/Cargo.toml": manifest(name, deps, features=features),
        f"crates/{name}/src/lib.rs": src,
    }


class WorkspaceDiscovery(unittest.TestCase):
    def test_discovers_only_tenferro_workspace_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(
                tmp,
                ext_crate("", "pub fn f() {}\n"),
                members=("crates/tenferro-krylov", "crates/tsci-core"),
            )
            self.assertEqual(gate.extension_crates(root), ("crates/tenferro-krylov",))

    def test_empty_extension_set_when_only_tsci_cores_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(tmp, {}, members=("crates/tsci-core",))
            self.assertEqual(gate.extension_crates(root), ())
            self.assertEqual(gate.check_extensions_use_public_api_only(root, (), {}), [])


class ViolationFixtures(unittest.TestCase):
    def test_internal_crate_dependency_is_reported(self):
        found = run(ext_crate(dep("tenferro-internal-ops"), "pub fn f() {}\n"))
        self.assertTrue(any("tenferro-internal-ops" in v and "Cargo.toml" in v for v in found), found)

    def test_renamed_internal_dependency_is_reported(self):
        deps = 'ops = { package = "tenferro-internal-ops", path = "../tenferro-internal-ops" }\n'
        found = run(ext_crate(deps, "pub fn f() {}\n"))
        self.assertTrue(any("tenferro-internal-ops" in v for v in found), found)

    def test_workspace_inherited_renamed_internal_dependency_is_reported(self):
        ws_deps = 'ops = { package = "tenferro-internal-ops", version = "0.13.0" }\n'
        deps = "ops.workspace = true\n"
        found = run(ext_crate(deps, "pub fn f() {}\n"), ws_deps=ws_deps)
        self.assertTrue(any("tenferro-internal-ops" in v and "Cargo.toml" in v for v in found), found)

    def test_feature_forwarding_from_internal_crate_is_reported(self):
        deps = 'ops = { package = "tenferro-internal-ops", path = "../tenferro-internal-ops", optional = true }\n'
        found = run(ext_crate(deps, "pub fn f() {}\n", features='cuda = ["ops?/cuda"]'))
        self.assertTrue(any("feature `cuda`" in v and "tenferro-internal-ops" in v for v in found), found)

    def test_internal_crate_use_in_source_is_reported_by_lib_name(self):
        found = run(ext_crate("", "use tenferro_ops::Op;\n"))
        self.assertTrue(any("lib.rs:1" in v and "tenferro_ops" in v for v in found), found)

    def test_unknown_tenferro_internal_ident_in_source_is_reported(self):
        found = run(ext_crate("", "use tenferro_internal_future::Secret;\n"))
        self.assertTrue(any("lib.rs:1" in v and "tenferro_internal_future" in v for v in found), found)

    def test_implementation_crate_dependency_and_use_are_reported(self):
        found = run(
            ext_crate(
                dep("tenferro-cpu-basic"),
                "fn f() { let _ = tenferro_cpu_basic::PooledUninitOutput; }\n",
            )
        )
        self.assertTrue(any("Cargo.toml" in v and "tenferro-cpu-basic" in v for v in found), found)
        self.assertTrue(any("lib.rs:1" in v for v in found), found)

    def test_hidden_item_in_use_group_is_reported(self):
        found = run(ext_crate(dep("tenferro-gpu"), "use tenferro_gpu::{CudaEngine, PublicWindow};\n"))
        self.assertEqual(sum("CudaEngine" in v for v in found), 1, found)
        self.assertFalse(any("PublicWindow" in v for v in found), found)

    def test_hidden_item_inline_hidden_module_and_pub_use_are_reported(self):
        found = run(
            ext_crate(
                dep("tenferro-gpu"),
                "fn f() {\n"
                "    tenferro_gpu::raw::with_cuda_engine();\n"
                "    let _ = tenferro_gpu::CudaEngine;\n"
                "    tenferro_gpu::inline_hidden();\n"
                "    let _ = tenferro_gpu::ReExportedHidden;\n"
                "}\n",
            )
        )
        self.assertTrue(any("raw" in v and "lib.rs:2" in v for v in found), found)
        self.assertTrue(any("CudaEngine" in v and "lib.rs:3" in v for v in found), found)
        self.assertTrue(any("inline_hidden" in v and "lib.rs:4" in v for v in found), found)
        self.assertTrue(any("ReExportedHidden" in v and "lib.rs:5" in v for v in found), found)

    def test_dev_dependency_is_reported(self):
        text = manifest("tenferro-krylov") + "[dev-dependencies]\n" + dep("tenferro-internal-ops")
        found = run({**ext_crate("", "pub fn f() {}\n"), "crates/tenferro-krylov/Cargo.toml": text})
        self.assertTrue(any("tenferro-internal-ops" in v for v in found), found)

    def test_hidden_module_prefix_bans_anything_under_it(self):
        # B2: a public-looking name below a #[doc(hidden)] module is still banned.
        found = run(ext_crate(dep("tenferro-gpu"), "use tenferro_gpu::raw::SomePublicLookingName;\n"))
        self.assertTrue(any("tenferro_gpu::raw" in v and "lib.rs:1" in v for v in found), found)
        found = run(ext_crate(dep("tenferro-gpu"), "fn f() { let _ = tenferro_gpu::raw::Anything; }\n"))
        self.assertTrue(any("tenferro_gpu::raw" in v for v in found), found)

    def test_hidden_module_declared_in_separate_file_is_banned(self):
        # B2: `#[doc(hidden)] pub mod raw;` with the body in src/raw/mod.rs.
        gpu = {
            "crates/tenferro-gpu/src/lib.rs": "#[doc(hidden)]\npub mod raw;\npub struct PublicWindow;\n",
            "crates/tenferro-gpu/src/raw/mod.rs": "pub struct Anything;\npub fn helper() {}\n",
        }
        for src in (
            "use tenferro_gpu::raw::Anything;\n",
            "fn f() { tenferro_gpu::raw::helper(); }\n",
        ):
            found = run({**gpu, **ext_crate(dep("tenferro-gpu"), src)})
            self.assertTrue(any("tenferro_gpu::raw" in v and "lib.rs:1" in v for v in found), (src, found))
        self.assertEqual(
            run({**gpu, **ext_crate(dep("tenferro-gpu"), "use tenferro_gpu::PublicWindow;\n")}), []
        )

    def test_hidden_item_in_tests_and_benches_is_reported(self):
        # B3: the walk covers tests/ and benches/, not only src/.
        extra = {
            **ext_crate(dep("tenferro-gpu"), "pub fn f() {}\n"),
            "crates/tenferro-krylov/tests/reach_in.rs": "use tenferro_gpu::CudaEngine;\n",
            "crates/tenferro-krylov/benches/reach_in.rs": "fn b() { let _ = tenferro_gpu::CudaEngine; }\n",
        }
        found = run(extra)
        self.assertTrue(any("tests/reach_in.rs:1" in v and "CudaEngine" in v for v in found), found)
        self.assertTrue(any("benches/reach_in.rs:1" in v and "CudaEngine" in v for v in found), found)

    def test_renamed_hidden_reexport_is_reported(self):
        # B3: `pub use ... as Engine` still names the hidden item.
        found = run(ext_crate(dep("tenferro-gpu"), "pub use tenferro_gpu::CudaEngine as Engine;\n"))
        self.assertTrue(any("tenferro_gpu::CudaEngine" in v and "lib.rs:1" in v for v in found), found)

    def test_hidden_item_behind_a_second_attribute_is_reported(self):
        # Non-blocking note: `#[doc(hidden)]` followed by another attribute.
        gpu = {
            "crates/tenferro-gpu/src/lib.rs": (
                "#[doc(hidden)]\n#[cfg(test)]\npub fn two_line() {}\n"
                "#[doc(hidden)] #[cfg(test)] pub fn one_line() {}\n"
                "pub struct PublicWindow;\n"
            ),
        }
        src = "fn f() { tenferro_gpu::two_line(); tenferro_gpu::one_line(); }\n"
        found = run({**gpu, **ext_crate(dep("tenferro-gpu"), src)})
        self.assertTrue(any("two_line" in v for v in found), found)
        self.assertTrue(any("one_line" in v for v in found), found)

    def test_unresolved_public_dependency_fails(self):
        # B1: a public tenferro-* package whose source cannot be found must fail loudly.
        extra = ext_crate('tenferro-tensor = "0.13"\n', "use tenferro_tensor::Tensor;\n")
        found = run(extra)
        self.assertTrue(
            any(v.startswith("crate-boundary: unresolved tenferro-tensor (hidden-item check skipped)") for v in found),
            found,
        )

    def test_unresolved_with_cargo_absent_and_lockfile_present_fails(self):
        # B1/B5: even with a lockfile, no cargo means unresolved => failure.
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, ext_crate('tenferro-tensor = "0.13"\n', "pub fn f() {}\n"))
            (Path(tmp) / "Cargo.lock").write_text("version = 4\n", encoding="utf-8")
            original = gate._find_cargo
            gate._find_cargo = lambda: None
            try:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    code = gate.main(["--root", tmp])
            finally:
                gate._find_cargo = original
            self.assertEqual(code, 1)
            self.assertIn("crate-boundary: unresolved tenferro-tensor (hidden-item check skipped)", err.getvalue())
            self.assertIn("`cargo` was not found", err.getvalue())

    def test_failing_cargo_metadata_is_unresolved_and_offline_only(self):
        # B5: a failing/timeout `cargo metadata` fails the run; only --offline is ever tried.
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return gate.subprocess.CompletedProcess(cmd, 101, "", "error: offline, no cache\n")

        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, ext_crate('tenferro-tensor = "0.13"\n', "pub fn f() {}\n"))
            (Path(tmp) / "Cargo.lock").write_text("version = 4\n", encoding="utf-8")
            saved = (gate._find_cargo, gate.subprocess.run)
            gate._find_cargo = lambda: "/fake/cargo"
            gate.subprocess.run = fake_run
            try:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    code = gate.main(["--root", tmp])
            finally:
                gate._find_cargo, gate.subprocess.run = saved
            self.assertEqual(code, 1)
            metadata_calls = [c for c in calls if "metadata" in c[0]]
            self.assertEqual(len(metadata_calls), 1, calls)
            self.assertIn("--offline", metadata_calls[0][0])
            self.assertTrue(metadata_calls[0][1].get("timeout"), metadata_calls[0][1])
            self.assertIn("unresolved tenferro-tensor", err.getvalue())
            self.assertIn("offline, no cache", err.getvalue())

    def test_bare_word_tenferro_ops_is_not_a_path_root(self):
        # Non-blocking note: a local named like an internal crate is not a reach-in.
        self.assertEqual(run(ext_crate("", "fn f() { let tenferro_ops = 1; let _ = tenferro_ops; }\n")), [])

    def test_renamed_public_dependency_hidden_item_is_reported_canonically(self):
        # #146 comment 1: renaming a public tenferro-* package in Cargo.toml cannot bypass the gate.
        deps = 'my-gpu = { package = "tenferro-gpu", path = "../tenferro-gpu" }\n'
        found = run(ext_crate(deps, "use my_gpu::CudaEngine;\n"))
        self.assertTrue(
            any("tenferro_gpu::CudaEngine" in v and "alias `my_gpu`" in v for v in found),
            found,
        )

    def test_workspace_renamed_public_dependency_hidden_item_is_reported(self):
        ws_deps = 'my-gpu = { package = "tenferro-gpu", path = "crates/tenferro-gpu" }\n'
        found = run(ext_crate("my-gpu.workspace = true\n", "fn f() { let _ = my_gpu::CudaEngine; }\n"), ws_deps=ws_deps)
        self.assertTrue(
            any("tenferro_gpu::CudaEngine" in v and "alias `my_gpu`" in v for v in found),
            found,
        )

    def test_dev_dependency_same_alias_does_not_mask_banned_normal_dependency(self):
        text = (
            manifest(
                "tenferro-krylov",
                'ops = { package = "tenferro-internal-ops", path = "../tenferro-internal-ops" }\n',
            )
            + '[dev-dependencies]\nops = { package = "tsci-core", path = "../tsci-core" }\n'
        )
        found = run({**ext_crate("", "use ops::Op;\n"), "crates/tenferro-krylov/Cargo.toml": text})
        self.assertTrue(any("Cargo.toml" in v and "tenferro-internal-ops" in v for v in found), found)
        self.assertTrue(any("lib.rs:1" in v and "tenferro-internal-ops" in v for v in found), found)

    def test_rust_use_and_extern_crate_aliases_cannot_bypass_hidden_or_internal_ban(self):
        for src in (
            "use tenferro_gpu as g;\nfn f() { let _ = g::CudaEngine; }\n",
            "extern crate tenferro_gpu as g;\nfn f() { let _ = g::CudaEngine; }\n",
            "use tenferro_gpu::{self as g};\nfn f() { let _ = g::CudaEngine; }\n",
        ):
            found = run(ext_crate(dep("tenferro-gpu"), src))
            self.assertTrue(any("tenferro_gpu::CudaEngine" in v for v in found), (src, found))

        found_internal = run(ext_crate("", "use tenferro_ops as o;\nfn f() { let _ = o::Op; }\n"))
        self.assertTrue(any("tenferro-internal-ops" in v for v in found_internal), found_internal)

    def test_non_tenferro_named_member_with_renamed_tenferro_dep_is_checked(self):
        extra = ext_crate(
            'ops = { package = "tenferro-internal-ops", path = "../tenferro-internal-ops" }\n',
            "use ops::Op;\n",
            name="custom-ext",
        )
        found = run(extra, members=("crates/custom-ext", "crates/tsci-core"))
        self.assertTrue(any("custom-ext/Cargo.toml" in v and "tenferro-internal-ops" in v for v in found), found)
        self.assertTrue(any("custom-ext/src/lib.rs:1" in v and "tenferro-internal-ops" in v for v in found), found)


class LegitimateFixtures(unittest.TestCase):
    def test_public_item_of_a_gpu_crate_with_hidden_items_is_accepted(self):
        self.assertEqual(run(ext_crate(dep("tenferro-gpu"), "use tenferro_gpu::PublicWindow;\n")), [])

    def test_hidden_names_in_comments_and_strings_are_accepted(self):
        src = (
            "// tenferro_gpu::CudaEngine\n"
            "/* tenferro_ops::Op /* nested tenferro_cpu_basic */ */\n"
            'const S: &str = "tenferro_gpu::CudaEngine tenferro_ops";\n'
            'const R: &str = r#"tenferro_gpu::raw::with_cuda_engine()"#;\n'
        )
        self.assertEqual(run(ext_crate(dep("tenferro-gpu"), src)), [])

    def test_hidden_method_is_not_a_path_item(self):
        # Documented limit: methods are not nameable by path; only path items are checked.
        self.assertEqual(
            run(ext_crate(dep("tenferro-gpu"), "fn f(h: tenferro_gpu::Holder) { h.internal_method(); }\n")),
            [],
        )

    def test_independent_tsci_core_is_out_of_scope(self):
        extra = {
            **ext_crate("", "pub fn f() {}\n"),
            "crates/tsci-core/src/lib.rs": "// tsci cores are out of scope\npub fn g() {}\n",
        }
        self.assertEqual(run(extra), [])


class Allowances(unittest.TestCase):
    SRC = ext_crate(dep("tenferro-internal-ops"), "pub fn f() {}\n")

    def test_listed_exception_is_accepted(self):
        allow = {("crates/tenferro-krylov/Cargo.toml", "tenferro-internal-ops"): "#2694 step 1: test"}
        self.assertEqual(run(self.SRC, allow), [])

    def test_stale_exception_fails(self):
        allow = {("crates/tenferro-krylov/src/lib.rs", "tenferro-internal-ops"): "#2694 step 1: test"}
        found = run(ext_crate("", "pub fn f() {}\n"), allow)
        self.assertTrue(any("stale allowance" in v for v in found), found)

    def test_allowance_kept_while_the_use_remains_after_upstream_publishes_the_item(self):
        # `upstream-main.yml` rewrites the pin to tenferro-rs `main`, where an item the
        # pinned release marks #[doc(hidden)] can already be public. The use is still in the
        # tree (and the pinned release still needs the exception), so the entry is not stale.
        public_gpu = {
            "crates/tenferro-gpu/src/lib.rs": (
                "pub struct CudaEngine;\npub struct PublicWindow;\npub struct Holder;\n"
            )
        }
        allow = {("crates/tenferro-krylov/src/lib.rs", "tenferro_gpu::CudaEngine"): "#2694 step 1: test"}
        found = run(
            {
                **public_gpu,
                **ext_crate(dep("tenferro-gpu"), "use tenferro_gpu::CudaEngine;\n"),
            },
            allow,
        )
        self.assertEqual(found, [])

    def test_exception_for_one_item_does_not_cover_another(self):
        allow = {("crates/tenferro-krylov/Cargo.toml", "tenferro-internal-ops"): "#2694 step 1: test"}
        found = run(ext_crate(dep("tenferro-internal-ops") + dep("tenferro-cpu-basic"), "pub fn f() {}\n"), allow)
        self.assertTrue(any("tenferro-cpu-basic" in v for v in found), found)

    def test_repository_allowance_file_is_well_formed(self):
        self.assertTrue(gate.ALLOWANCES_FILE.is_file(), gate.ALLOWANCES_FILE)
        allowances = gate.load_allowances()
        for (file, _item), reason in allowances.items():
            self.assertTrue((gate.ROOT / file).is_file(), file)
            self.assertRegex(reason, r"^.+: .+$")


class CliEndToEnd(unittest.TestCase):
    def test_cli_passes_on_clean_extension_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, ext_crate(dep("tenferro-gpu"), "use tenferro_gpu::PublicWindow;\n"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = gate.main(["--root", tmp])
            self.assertEqual(code, 0)
            self.assertIn("crate-boundary-ok", out.getvalue())

    def test_cli_fails_on_forbidden_dep_and_hidden_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(
                tmp,
                ext_crate(
                    dep("tenferro-internal-ops") + dep("tenferro-gpu"),
                    "use tenferro_gpu::CudaEngine;\n",
                ),
            )
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = gate.main(["--root", tmp])
            self.assertEqual(code, 1)
            self.assertIn("tenferro-internal-ops", err.getvalue())
            self.assertIn("tenferro_gpu::CudaEngine", err.getvalue())

    def test_cli_picks_up_default_allowance_file_under_root(self):
        # B4: --root without --allowances reads <root>/scripts/crate-boundary-allowances.toml.
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, ext_crate(dep("tenferro-internal-ops"), "pub fn f() {}\n"))
            write_allowances(tmp, "tenferro-internal-ops", "crates/tenferro-krylov/Cargo.toml")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = gate.main(["--root", tmp])
            self.assertEqual(code, 0)
            self.assertIn("crate-boundary-ok (1 tenferro-* crate(s) checked)", out.getvalue())

    def test_cli_stale_entry_in_default_allowance_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, ext_crate("", "pub fn f() {}\n"))
            write_allowances(tmp, "tenferro-internal-ops", "crates/tenferro-krylov/Cargo.toml")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = gate.main(["--root", tmp])
            self.assertEqual(code, 1)
            self.assertIn("stale allowance", err.getvalue())

    def test_cli_no_allowances_flag_ignores_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, ext_crate(dep("tenferro-internal-ops"), "pub fn f() {}\n"))
            write_allowances(tmp, "tenferro-internal-ops", "crates/tenferro-krylov/Cargo.toml")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = gate.main(["--root", tmp, "--no-allowances"])
            self.assertEqual(code, 1)

    def test_cli_real_member_layout_with_lockfile(self):
        # B6: members = [krylov, tsci-specials], tenferro-gpu with hidden items under crates/,
        # and a lockfile: the "0 crates" -> "1 crate" transition.
        members = ("crates/tenferro-krylov", "crates/tsci-specials")
        specials = {
            "crates/tsci-specials/Cargo.toml": manifest("tsci-specials"),
            "crates/tsci-specials/src/lib.rs": "pub fn pure() {}\n",
            "Cargo.lock": "version = 4\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, {**specials, **ext_crate(dep("tenferro-gpu"), "use tenferro_gpu::PublicWindow;\n")}, members=members)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(gate.main(["--root", tmp]), 0)
            self.assertIn("crate-boundary-ok (1 tenferro-* crate(s) checked)", out.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            build(tmp, {**specials, **ext_crate(dep("tenferro-gpu"), "use tenferro_gpu::CudaEngine;\n")}, members=members)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(gate.main(["--root", tmp]), 1)
            self.assertIn("1 tenferro-* crate(s) checked", err.getvalue())
            self.assertIn("crates/tenferro-krylov/src/lib.rs:1", err.getvalue())
            self.assertIn("tenferro_gpu::CudaEngine", err.getvalue())


if __name__ == "__main__":
    unittest.main()
