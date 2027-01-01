//! Tests for parabolic cylinder functions `pbdv`, `pbvv`, and `pbwa` (#181).
//!
//! Covers:
//! - xsref real tables (`pbdv`, `pbvv`, `pbwa`, value and derivative) through
//!   `src/refdata.rs` at the crate's `gcc-linux-x86_64` tolerance column;
//! - independent mathematical accuracy against the two-precision mpmath columns;
//! - hand-written regression tests ported from `scipy/xsf` at commit
//!   `31177fd9a458539cf05c04d215341245d0245e53` (`tests/xsf_tests/test_par_cyl.cpp`);
//! - cross-check against `few_special_functions::parabolic_cylinder` (MIT);
//! - special values, Wronskian identities, and algorithm-switch boundaries;
//! - bit-for-bit `Df64` fallback verification (behind `--features xprec`).

// Keep upstream regression literals verbatim.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{adjust_tolerance, extended_relative_error, xsref_rows};
use tsci_specials::{parabolic_cylinder, pbdv, pbvv, pbwa, Real};
#[cfg(feature = "xprec")]
use xprec::Df64;

fn eval_f64(name: &str, a: &[f64]) -> f64 {
    match name {
        "pbdv_v" => pbdv(a[0], a[1]).0,
        "pbdv_d" => pbdv(a[0], a[1]).1,
        "pbvv_v" => pbvv(a[0], a[1]).0,
        "pbvv_d" => pbvv(a[0], a[1]).1,
        "pbwa_v" => pbwa(a[0], a[1]).0,
        "pbwa_d" => pbwa(a[0], a[1]).1,
        _ => unreachable!("{name}"),
    }
}

/// xsf's criterion for `pbwa` derivative (`tests/scipy_special_tests/test_pbwa.cpp`):
/// `adjust_tolerance(tol, 1e5)` because `pbwa_ode` (gh-450) and `atan2` (gh-102)
/// improved accuracy relative to the old SciPy fallback values in xsref `out1`.
fn xsref_tolerance(name: &str, tol: f64) -> f64 {
    if name == "pbwa_d" {
        1e5 * f64::EPSILON.max(tol)
    } else {
        adjust_tolerance(tol)
    }
}

/// Known xsref `pbvv_d` parity-only exceptions where xsref `out1` stores
/// SciPy's wrong `~1e258`/`-1e260` fallback derivative (`docs/upstream-issues.md`).
/// Our `pbvv` fixes the reflection blow-up and matches mpmath at these rows.
fn is_known_pbvv_d_xsref_parity_exception(name: &str, v: f64, x: f64) -> bool {
    name == "pbvv_d" && ((v == 10.0 && x == -10.0) || (v == 1.0 && x == -10.0))
}

#[test]
fn f64_matches_xsref() {
    let expected_counts = [
        ("pbdv_v", 146usize),
        ("pbdv_d", 146),
        ("pbvv_v", 137),
        ("pbvv_d", 137),
        ("pbwa_v", 142),
        ("pbwa_d", 142),
    ];

    let mut parity_exceptions = 0usize;
    let mut failures = Vec::new();
    for (name, expected_len) in expected_counts {
        let rows = xsref_rows(name);
        assert_eq!(rows.len(), expected_len, "{name} row count");
        let mut worst_ratio = 0.0_f64;
        for r in &rows {
            let got = eval_f64(name, &r.args);
            if is_known_pbvv_d_xsref_parity_exception(name, r.args[0], r.args[1]) {
                parity_exceptions += 1;
                // Confirm the xsref parity value is SciPy's blow-up while our
                // result matches the two-precision mpmath derivative.
                assert!(
                    r.desired.abs() > 1e200,
                    "expected SciPy blow-up in xsref {name}({:?}), got {:e}",
                    r.args,
                    r.desired
                );
                let mp_hi = r.dd.expect("mpmath value").0;
                let mp_err = extended_relative_error(got, mp_hi);
                assert!(
                    mp_err <= 2e-8,
                    "{name}({:?}) mpmath check: got {got:e}, mpmath {mp_hi:e}, err {mp_err:e}",
                    r.args
                );
                continue;
            }
            let err = extended_relative_error(got, r.desired);
            let tol = xsref_tolerance(name, r.tol);
            if err.is_nan() || err > tol {
                failures.push(format!(
                    "{name} line {} args {:?}: got {got:e}, desired {:e}, error {err:e}, tol {tol:e}",
                    r.line, r.args, r.desired
                ));
            } else if tol.is_finite() && tol > 0.0 {
                worst_ratio = worst_ratio.max(err / tol);
            }
        }
        eprintln!(
            "{name}: {} rows passed, worst error/tol = {worst_ratio:.3}",
            rows.len()
        );
    }
    assert_eq!(
        parity_exceptions, 2,
        "only pbvv_d at (1, -10) and (10, -10) are xsref parity exceptions"
    );
    assert!(
        failures.is_empty(),
        "xsref failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn f64_matches_mpmath_on_xsref_inputs() {
    let mut pbwa_out_of_range_rows = 0usize;
    let mut failures = Vec::new();

    for (name, tol) in [
        ("pbdv_v", 5e-12_f64),
        ("pbdv_d", 2e-12),
        ("pbvv_v", 2e-8),
        ("pbvv_d", 2e-8),
        ("pbwa_v", 1e-13),
        ("pbwa_d", 1e-13),
    ] {
        let rows = xsref_rows(name);
        let mut worst = 0.0_f64;
        for r in &rows {
            let (a0, a1) = (r.args[0], r.args[1]);
            let got = eval_f64(name, &r.args);
            if name.starts_with("pbwa_")
                && !((-5.0..=5.0).contains(&a0) && (-5.0..=5.0).contains(&a1))
            {
                pbwa_out_of_range_rows += 1;
                assert!(got.is_nan(), "{name}({a0}, {a1}) must be NaN, got {got:e}");
                continue;
            }
            let (hi, _lo) = r.dd.expect("every finite xsref row has an mpmath value");
            let err = if hi == 0.0 {
                // At exact zeros (e.g. V_1'(0) = 0), xsf's sin(k*pi) leaves O(eps) absolute noise.
                got.abs()
            } else {
                extended_relative_error(got, hi)
            };
            if err.is_nan() || err > tol {
                failures.push(format!(
                    "{name} line {} args {:?}: got {got:e}, mpmath {hi:e}, error {err:e}, tol {tol:e}",
                    r.line, r.args
                ));
            } else {
                worst = worst.max(err);
            }
        }
        eprintln!("{name}: worst relative error vs mpmath = {worst:.3e} (bound {tol:.1e})");
    }

    assert_eq!(pbwa_out_of_range_rows, 32, "16 rows x 2 outputs");
    assert!(
        failures.is_empty(),
        "mpmath accuracy failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn xsf_regressions_from_test_par_cyl() {
    // Regression test for xsf gh-401: work buffer was one element too short when |v| + 1 rounded up.
    let gh401_cases = [
        (true, 1.9999999999999998_f64, 2.0_f64, 0.367879441171442_f64),
        (true, -1.9999999999999998, 2.0, -0.09715978862055018),
        (false, 0.9999999999999999, 2.0, 0.780820901800019),
        (false, -0.9999999999999999, 2.0, 2.168875102838455),
    ];
    for (is_pbdv, v, x, desired) in gh401_cases {
        let (_, d) = if is_pbdv { pbdv(v, x) } else { pbvv(v, x) };
        let err = extended_relative_error(d, desired);
        assert!(
            err <= 1e-14,
            "gh-401 is_pbdv={is_pbdv} ({v}, {x}): got {d:e}, desired {desired:e}, err {err:e}"
        );
        #[cfg(feature = "xprec")]
        {
            let (_, dd_d) = if is_pbdv {
                pbdv(Df64::from(v), Df64::from(x))
            } else {
                pbvv(Df64::from(v), Df64::from(x))
            };
            assert_eq!(dd_d.hi().to_bits(), d.to_bits());
        }
    }

    // Regression test for xsf gh-418: v = -0.0 must match v = +0.0.
    assert_eq!(pbdv(-0.0_f64, 50.0), pbdv(0.0_f64, 50.0));
    assert_eq!(pbvv(-0.0_f64, 5.0), pbvv(0.0_f64, 5.0));
    #[cfg(feature = "xprec")]
    {
        assert_eq!(
            pbdv(Df64::from(-0.0), Df64::from(50.0)),
            pbdv(Df64::from(0.0), Df64::from(50.0))
        );
        assert_eq!(
            pbvv(Df64::from(-0.0), Df64::from(5.0)),
            pbvv(Df64::from(0.0), Df64::from(5.0))
        );
    }

    // Regression test for xsf gh-450: pbwa cancellation and a = 0 accuracy.
    let gh450_cases = [
        (
            5.0_f64,
            4.5_f64,
            0.00025418079605278414_f64,
            -0.0002554687616971141_f64,
        ),
        (0.0, -5.0, 0.6599633712356283, -1.7552224081475016),
        (0.0, 0.25, 0.9004707748272274, -0.49008286316884153),
    ];
    for (a, x, desired_f, desired_d) in gh450_cases {
        let (f, d) = pbwa(a, x);
        let ef = extended_relative_error(f, desired_f);
        let ed = extended_relative_error(d, desired_d);
        assert!(ef <= 2e-14, "gh-450 pbwa({a}, {x}) f: err {ef:e}");
        assert!(ed <= 2e-14, "gh-450 pbwa({a}, {x}) d: err {ed:e}");
        #[cfg(feature = "xprec")]
        {
            let (df, dd) = pbwa(Df64::from(a), Df64::from(x));
            assert_eq!(df.hi().to_bits(), f.to_bits());
            assert_eq!(dd.hi().to_bits(), d.to_bits());
        }
    }
}

#[test]
fn cross_check_against_few_special_functions() {
    // 1. pbdv(v, x) vs few_special_functions::parabolic_cylinder::{parabolic_cylinder_d, d_parabolic_cylinder_d}
    let mut worst_d = (0.0_f64, 0.0_f64);
    for r in xsref_rows("pbdv_v") {
        let (v, x) = (r.args[0], r.args[1]);
        let (f, d) = pbdv(v, x);
        let fsf_f = parabolic_cylinder::parabolic_cylinder_d(v, x);
        let fsf_d = parabolic_cylinder::d_parabolic_cylinder_d(v, x);
        let ef = if fsf_f == 0.0 {
            f.abs()
        } else {
            extended_relative_error(f, fsf_f)
        };
        let ed = if fsf_d == 0.0 {
            d.abs()
        } else {
            extended_relative_error(d, fsf_d)
        };
        worst_d.0 = worst_d.0.max(ef);
        worst_d.1 = worst_d.1.max(ed);
        assert!(
            ef <= 5e-12 && ed <= 5e-12,
            "pbdv({v}, {x}) vs few_special_functions: ({f:e}, {d:e}) vs ({fsf_f:e}, {fsf_d:e}), err=({ef:e}, {ed:e})"
        );
    }

    // 2. pbvv(v, x) vs few_special_functions::parabolic_cylinder::{v, dv} at a = -v - 1/2
    let mut worst_v = (0.0_f64, 0.0_f64);
    for r in xsref_rows("pbvv_v") {
        let (v, x) = (r.args[0], r.args[1]);
        let a = -v - 0.5;
        let (f, d) = pbvv(v, x);
        let fsf_f = parabolic_cylinder::v(a, x);
        let fsf_d = parabolic_cylinder::dv(a, x);
        let ef = if fsf_f == 0.0 {
            f.abs()
        } else {
            extended_relative_error(f, fsf_f)
        };
        let ed = if fsf_d == 0.0 {
            d.abs()
        } else {
            extended_relative_error(d, fsf_d)
        };
        worst_v.0 = worst_v.0.max(ef);
        worst_v.1 = worst_v.1.max(ed);
        assert!(
            ef <= 2e-8 && ed <= 2e-8,
            "pbvv({v}, {x}) vs few_special_functions: ({f:e}, {d:e}) vs ({fsf_f:e}, {fsf_d:e}), err=({ef:e}, {ed:e})"
        );
    }

    // 3. pbwa(a, x) vs few_special_functions::parabolic_cylinder::{w, dw} on |a| <= 5, |x| <= 5
    let mut worst_w = (0.0_f64, 0.0_f64);
    for r in xsref_rows("pbwa_v") {
        let (a, x) = (r.args[0], r.args[1]);
        if !((-5.0..=5.0).contains(&a) && (-5.0..=5.0).contains(&x)) {
            continue;
        }
        let (f, d) = pbwa(a, x);
        let fsf_f = parabolic_cylinder::w(a, x);
        let fsf_d = parabolic_cylinder::dw(a, x);
        let ef = if fsf_f == 0.0 {
            f.abs()
        } else {
            extended_relative_error(f, fsf_f)
        };
        let ed = if fsf_d == 0.0 {
            d.abs()
        } else {
            extended_relative_error(d, fsf_d)
        };
        worst_w.0 = worst_w.0.max(ef);
        worst_w.1 = worst_w.1.max(ed);
        // few_special_functions::parabolic_cylinder::w(5, 5) has 4.26e-8 error where W decays
        // exponentially (our pbwa matches mpmath to 1.61e-14 on all in-range xsref rows).
        assert!(
            ef <= 1e-7 && ed <= 1e-7,
            "pbwa({a}, {x}) vs few_special_functions: ({f:e}, {d:e}) vs ({fsf_f:e}, {fsf_d:e}), err=({ef:e}, {ed:e})"
        );
    }

    // Extra points across algorithm switch boundaries (x = +-0.5, 2.0, +-5.8, +-7.5).
    for (v, x) in [
        (0.25, 5.79),
        (0.25, 5.81),
        (-2.3, 1.99),
        (-2.3, 2.01),
        (-2.3, -5.79),
        (-2.3, -5.81),
        (3.5, 7.49),
        (3.5, 7.51),
    ] {
        let (f, d) = pbdv(v, x);
        let ef = extended_relative_error(f, parabolic_cylinder::parabolic_cylinder_d(v, x));
        let ed = extended_relative_error(d, parabolic_cylinder::d_parabolic_cylinder_d(v, x));
        assert!(
            ef <= 1e-9 && ed <= 1e-9,
            "switch pbdv({v}, {x}): err=({ef:e}, {ed:e})"
        );

        let (vf, vd) = pbvv(v, x);
        let a = -v - 0.5;
        let evf = extended_relative_error(vf, parabolic_cylinder::v(a, x));
        let evd = extended_relative_error(vd, parabolic_cylinder::dv(a, x));
        // xsf's vvla asymptotic expansion truncates around 1.2e-7 right above the x = 7.5 switch.
        assert!(
            evf <= 5e-7 && evd <= 5e-7,
            "switch pbvv({v}, {x}): err=({evf:e}, {evd:e})"
        );
    }
    for (a, x) in [(-4.9, -0.49), (-4.9, -0.51), (3.7, 0.49), (3.7, 0.51)] {
        let (wf, wd) = pbwa(a, x);
        assert!(extended_relative_error(wf, parabolic_cylinder::w(a, x)) <= 1e-10);
        assert!(extended_relative_error(wd, parabolic_cylinder::dw(a, x)) <= 1e-10);
    }

    eprintln!(
        "few_special_functions cross-check worst rel diff: pbdv=({:.2e}, {:.2e}), pbvv=({:.2e}, {:.2e}), pbwa=({:.2e}, {:.2e})",
        worst_d.0, worst_d.1, worst_v.0, worst_v.1, worst_w.0, worst_w.1
    );
}

#[test]
fn special_values_identities_and_boundaries() {
    // Closed-form elementary cases.
    for x in [-3.5_f64, -0.5, 0.0, 0.75, 4.0] {
        let em = (-0.25 * x * x).exp();
        let (d0, d0p) = pbdv(0.0, x);
        assert!(extended_relative_error(d0, em) <= 2e-15);
        assert!(extended_relative_error(d0p, -0.5 * x * em) <= 2e-15);

        let (d1, d1p) = pbdv(1.0, x);
        assert!(extended_relative_error(d1, x * em) <= 4e-15);
        assert!(extended_relative_error(d1p, (1.0 - 0.5 * x * x) * em) <= 4e-15);

        let ep = (2.0 / core::f64::consts::PI).sqrt() * (0.25 * x * x).exp();
        let (vm1, vm1p) = pbvv(-1.0, x);
        assert!(extended_relative_error(vm1, ep) <= 4e-15);
        assert!(extended_relative_error(vm1p, 0.5 * x * ep) <= 4e-15);
    }

    // Wronskian DLMF 12.2.12: D_v(x) V_v'(x) - D_v'(x) V_v(x) = sqrt(2 / pi).
    let sqrt_2_pi = (2.0 / core::f64::consts::PI).sqrt();
    for v in [-3.5_f64, -1.25, 0.0, 0.5, 2.75] {
        for x in [-3.0_f64, -0.5, 0.0, 1.25, 4.0] {
            let (d, dp) = pbdv(v, x);
            let (vv, vvp) = pbvv(v, x);
            let wronskian = d * vvp - dp * vv;
            let err = (wronskian - sqrt_2_pi).abs() / sqrt_2_pi;
            assert!(
                err <= 1e-12,
                "D/V Wronskian({v}, {x}) = {wronskian:e}, expected {sqrt_2_pi:e}, err {err:e}"
            );
        }
    }

    // Wronskian DLMF 12.14.2: W(a, x) W'(a, -x) + W'(a, x) W(a, -x) = -1.
    for a in [-4.5_f64, -1.0, 0.0, 1.75, 4.5] {
        for x in [0.0_f64, 0.25, 0.5, 1.5, 4.5] {
            let (wp, wpp) = pbwa(a, x);
            let (wm, wmp) = pbwa(a, -x);
            let wronskian = wp * wmp + wpp * wm;
            let err = (wronskian + 1.0).abs();
            assert!(
                err <= 1e-12,
                "W Wronskian({a}, {x}) = {wronskian:e}, expected -1, err {err:e}"
            );
        }
    }

    // Non-finite arguments and huge |v| return NaN cleanly without panic/OOM.
    for (v, x) in [
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (f64::NAN, f64::NAN),
        (f64::INFINITY, 1.0),
        (f64::NEG_INFINITY, 1.0),
        (1e8, 1.0),
        (-1e8, 1.0),
        (f64::MAX, 1.0),
    ] {
        let (df, dd) = pbdv(v, x);
        assert!(df.is_nan() && dd.is_nan(), "pbdv({v}, {x}) = ({df}, {dd})");
        let (vf, vd) = pbvv(v, x);
        assert!(vf.is_nan() && vd.is_nan(), "pbvv({v}, {x}) = ({vf}, {vd})");
        let (wf, wd) = pbwa(v, x);
        assert!(wf.is_nan() && wd.is_nan(), "pbwa({v}, {x}) = ({wf}, {wd})");
    }

    // pbwa boundary: finite on [-5, 5]^2, NaN immediately outside.
    let just_over = 5.0_f64.next_up();
    for (a, x) in [
        (just_over, 0.0),
        (-just_over, 0.0),
        (0.0, just_over),
        (0.0, -just_over),
        (0.0, f64::INFINITY),
        (0.0, f64::NEG_INFINITY),
    ] {
        let (wf, wd) = pbwa(a, x);
        assert!(wf.is_nan() && wd.is_nan(), "pbwa({a}, {x}) = ({wf}, {wd})");
    }
    for (a, x) in [(-5.0, -5.0), (-5.0, 5.0), (5.0, -5.0), (5.0, 5.0)] {
        let (wf, wd) = pbwa(a, x);
        assert!(
            wf.is_finite() && wd.is_finite(),
            "pbwa({a}, {x}) = ({wf}, {wd})"
        );
    }
}

#[test]
fn shifted_order_indexing_matches_scipy_and_mpmath() {
    // Explicit verification of Zhang & Jin's outward-shifted order indexing
    // (`dv[na - 1] = D_v`, `vv[na - 1] = V_v`) across fractional, integer,
    // positive and negative orders, including all cases in (-2, 2).
    // Reference values: mpmath 1.3.0 at 256 bits (verified against SciPy 1.16.3).
    let pbdv_cases = [
        (
            0.5_f64,
            1.0_f64,
            0.8422032440698396_f64,
            -0.09456560868523883_f64,
        ),
        (0.25, 5.79, 0.00035645889278475957, -0.0010168788693545757),
        (-1.25, -1.0, 3.0329599780318848, -2.82942494565671),
        (-1.25, 1.0, 0.4421550078058124, -0.4993224302930283),
        (-1.25, 3.0, 0.023566294807657328, -0.043553744127460096),
        (1.0, 1.0, 0.7788007830714049, 0.38940039153570244),
        (1.5, 1.0, 0.5156672307201586, 1.0054712507446801),
        (-0.5, 1.0, 0.6530720266993619, -0.5156672307201586),
    ];
    for (v, x, want_f, want_d) in pbdv_cases {
        let (f, d) = pbdv(v, x);
        let ef = extended_relative_error(f, want_f);
        let ed = extended_relative_error(d, want_d);
        assert!(
            ef <= 1e-10 && ed <= 1e-10,
            "pbdv({v}, {x}) = ({f:e}, {d:e}), want ({want_f:e}, {want_d:e}), err=({ef:e}, {ed:e})"
        );
    }

    let pbvv_cases = [
        (
            0.5_f64,
            1.0_f64,
            0.22003508652565434_f64,
            0.9226713556199727_f64,
        ),
        (1.0, 1.0, -0.2819655849504879, 0.8835212631783709),
        (1.5, 1.0, -0.541769208238097, 0.49091969064470287),
        (-1.25, 1.0, 0.9652651488581614, 0.7144689423863485),
        (-1.25, -1.0, 0.7463301217011937, -0.4331743619268058),
        (-0.5, 1.0, 1.0326888988828, 0.4063269061785728),
        (0.25, 5.79, 405.93421493342055, 1080.3451480212202),
    ];
    for (v, x, want_f, want_d) in pbvv_cases {
        let (f, d) = pbvv(v, x);
        let ef = extended_relative_error(f, want_f);
        let ed = extended_relative_error(d, want_d);
        assert!(
            ef <= 1e-12 && ed <= 1e-12,
            "pbvv({v}, {x}) = ({f:e}, {d:e}), want ({want_f:e}, {want_d:e}), err=({ef:e}, {ed:e})"
        );
    }
}

#[test]
fn pbvv_nonneg_int_large_neg_x_reflection_regression() {
    // Regression for B1: upstream xsf's vvla reflection blows up to ~1e257..1e262
    // at integer v >= 0 with x < -7.5. Reference values: mpmath 1.3.0 at 256 bits.
    let cases = [
        (
            0.0_f64,
            -7.6_f64,
            -199625.08250123772_f64,
            731308.4254874195_f64,
            1e-9_f64,
        ),
        (0.0, -8.0, -900815.457766133, 3486828.5588366133, 1e-10),
        (1.0, -8.0, 116433.27222791885, -435082.3688544576, 1e-10),
        (1.0, -10.0, 592679670.346765, -2841029363.647317, 1e-12),
        (2.0, -8.0, -15325.360028608895, 55131.832113483266, 1e-10),
        (10.0, -10.0, -1.2381368827969215, 4.602644454766671, 2e-8),
    ];
    for (v, x, want_f, want_d, tol) in cases {
        let (f, d) = pbvv(v, x);
        let ef = extended_relative_error(f, want_f);
        let ed = extended_relative_error(d, want_d);
        assert!(
            ef <= tol && ed <= tol,
            "pbvv({v}, {x}) = ({f:e}, {d:e}), want ({want_f:e}, {want_d:e}), err=({ef:e}, {ed:e}), tol={tol:e}"
        );
        // Exact parity identity: V_n(-x) = (-1)^(n + 1) V_n(x), V_n'(-x) = (-1)^n V_n'(x).
        let (fp, dp) = pbvv(v, -x);
        let sign = if (v as usize).is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        assert_eq!(f, sign * fp);
        assert_eq!(d, -sign * dp);
    }
    // Signed zero v = -0.0 must match v = +0.0 on the reflected branch too.
    assert_eq!(pbvv(-0.0_f64, -8.0), pbvv(0.0_f64, -8.0));
}

#[test]
fn xsf_switch_inaccuracies_pinned() {
    // Pin known xsf algorithm-switch inaccuracies kept by the faithful port
    // (documented in rustdoc and docs/upstream-issues.md) so any future upstream
    // xsf fix is noticed, while verifying that few_special_functions::parabolic_cylinder
    // matches 256-bit mpmath at every point.
    let pbdv_cases = [
        (
            5.5_f64,
            -6.0_f64,
            43.961249433532174_f64,
            -59.281344913953035_f64,
            43.22466079960734_f64,
            -60.706340865198605_f64,
        ),
        (
            10.5,
            -5.9,
            -1708.5732874459645,
            4064.6166872928343,
            -249.47869251198026,
            3946.7239362834566,
        ),
        (
            20.5,
            -10.0,
            46640066670335.46,
            104787235934066.19,
            -6898542497.807295,
            11058976600.301954,
        ),
    ];
    for (v, x, xsf_f, xsf_d, mp_f, mp_d) in pbdv_cases {
        let (f, d) = pbdv(v, x);
        assert!(
            extended_relative_error(f, xsf_f) <= 1e-11
                && extended_relative_error(d, xsf_d) <= 1e-11,
            "pbdv({v}, {x}) drifted from pinned xsf value: got ({f:e}, {d:e}), pinned ({xsf_f:e}, {xsf_d:e})"
        );
        assert!(
            extended_relative_error(parabolic_cylinder::parabolic_cylinder_d(v, x), mp_f) <= 1e-11
                && extended_relative_error(parabolic_cylinder::d_parabolic_cylinder_d(v, x), mp_d)
                    <= 1e-11,
            "few_special_functions::parabolic_cylinder_d({v}, {x}) did not match mpmath"
        );
    }

    let pbvv_cases = [
        (
            15.0_f64,
            8.0_f64,
            6.857216564764691e-7_f64,
            9.138238736974339e-7_f64,
            7.754493259374802e-7_f64,
            7.946458755638958e-7_f64,
        ),
        (
            20.0,
            8.0,
            -4.317969057904261e-10,
            2.379261715741943e-10,
            -2.4626227914129125e-10,
            6.037327621746031e-10,
        ),
    ];
    for (v, x, xsf_f, xsf_d, mp_f, mp_d) in pbvv_cases {
        let (f, d) = pbvv(v, x);
        assert!(
            extended_relative_error(f, xsf_f) <= 1e-11
                && extended_relative_error(d, xsf_d) <= 1e-11,
            "pbvv({v}, {x}) drifted from pinned xsf value: got ({f:e}, {d:e}), pinned ({xsf_f:e}, {xsf_d:e})"
        );
        let a = -v - 0.5;
        assert!(
            extended_relative_error(parabolic_cylinder::v(a, x), mp_f) <= 1e-11
                && extended_relative_error(parabolic_cylinder::dv(a, x), mp_d) <= 1e-11,
            "few_special_functions::parabolic_cylinder::v({a}, {x}) did not match mpmath"
        );
    }
}

#[test]
fn comparator_rejects_wrong_results() {
    let sub = f64::from_bits(0x19e0f);
    assert!(extended_relative_error(0.0, sub) > 2.0 * f64::EPSILON);
    assert!(extended_relative_error(f64::INFINITY, 1.0) > 1e-12);
    assert!(extended_relative_error(f64::NAN, 1.0).is_infinite());
    assert!(extended_relative_error(1.0 + 1e-10, 1.0) > 1e-12);
    assert_eq!(extended_relative_error(f64::NAN, f64::NAN), 0.0);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_f64_fallback_bit_for_bit() {
    fn assert_same_bits(got: Df64, want: f64, label: &str) {
        if want.is_nan() {
            assert!(got.is_nan(), "{label}: expected NaN, got {got:?}");
        } else {
            assert_eq!(
                got.hi().to_bits(),
                want.to_bits(),
                "{label}: hi mismatch ({:?} vs {want:?})",
                got
            );
            assert_eq!(
                got.lo(),
                0.0,
                "{label}: expected zero low word, got {got:?}"
            );
        }
    }

    for r in xsref_rows("pbdv_v") {
        let (v, x) = (r.args[0], r.args[1]);
        let f = pbdv(v, x);
        let d = pbdv(Df64::from(v), Df64::from(x));
        assert_same_bits(d.0, f.0, "pbdv.0");
        assert_same_bits(d.1, f.1, "pbdv.1");
    }
    for r in xsref_rows("pbvv_v") {
        let (v, x) = (r.args[0], r.args[1]);
        let f = pbvv(v, x);
        let d = pbvv(Df64::from(v), Df64::from(x));
        assert_same_bits(d.0, f.0, "pbvv.0");
        assert_same_bits(d.1, f.1, "pbvv.1");
    }
    for r in xsref_rows("pbwa_v") {
        let (a, x) = (r.args[0], r.args[1]);
        let f = pbwa(a, x);
        let d = pbwa(Df64::from(a), Df64::from(x));
        assert_same_bits(d.0, f.0, "pbwa.0");
        assert_same_bits(d.1, f.1, "pbwa.1");
    }

    // Nonzero low words round to hi before evaluating the f64 kernel.
    let v = Df64::new_full(1.5, 1e-25);
    let x = Df64::new_full(2.25, -1e-25);
    assert_eq!(pbdv(v, x), pbdv(Df64::from(1.5), Df64::from(2.25)));
    assert_eq!(pbvv(v, x), pbvv(Df64::from(1.5), Df64::from(2.25)));
    assert_eq!(pbwa(v, x), pbwa(Df64::from(1.5), Df64::from(2.25)));
}
