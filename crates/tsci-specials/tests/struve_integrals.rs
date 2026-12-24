//! `itstruve0`, `it2struve0`, `itmodstruve0`: integrals of the Struve functions
//! of order 0 (#13).
//!
//! * `f64` and `Df64` against the references of
//!   `scripts/gen_struve_integrals_reference.py`, with the documented bounds.
//! * xsf's reference tables (scipy/xsref `c5fde949`, imported by
//!   `scripts/import_xsref.py`): `f64` with xsf's criterion and the
//!   `gcc-linux-x86_64` tolerances, both types against mpmath at those points.
//! * SciPy 1.16.3 parity, and xsf's regression cases
//!   (`tests/xsf_tests/test_itstruve0.cpp`, `test_itmodstruve0.cpp` at
//!   `31177fd9a458539cf05c04d215341245d0245e53`, BSD-3-Clause, see
//!   `LICENSE-BSD-3-Clause-xsf`).
//!
//! Only the `Df64` items are gated on `xprec`.

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{adjust_tolerance, extended_relative_error, xsref_rows};
use tsci_specials::{it2struve0, itmodstruve0, itstruve0, Real, Strategy};

const NAMES: [&str; 3] = ["itstruve0", "it2struve0", "itmodstruve0"];

fn functions<T: Real>() -> [fn(T) -> T; 3] {
    [itstruve0, it2struve0, itmodstruve0]
}

/// The error over the documented bound `16 ε`: relative, but absolute for
/// `it2struve0` below the asymptotic region. Infinite for a wrong class.
fn error<T: Real>(f: usize, x: f64, got: T, want: (f64, f64)) -> f64 {
    let (switch, eps) = match T::STRATEGY {
        Strategy::F64Kernels => (40.0, f64::EPSILON),
        _ => (80.0, f64::EPSILON * f64::EPSILON),
    };
    if got.approx_f64() == want.0 && !want.0.is_normal() {
        return 0.0;
    }
    if !got.is_finite() || !want.0.is_finite() {
        return f64::INFINITY;
    }
    let d = (got - T::from_dd(want.0, want.1)).abs().approx_f64();
    let scale = if f == 1 && x.abs() <= switch {
        1.0
    } else {
        want.0.abs()
    };
    // Four of the smallest subnormals for a subnormal result (or low word).
    (d - 4.0 * f64::from_bits(1)).max(0.0) / scale / (16.0 * eps)
}

fn compare<T: Real>(perturb: f64) -> [f64; 3] {
    let words = match T::STRATEGY {
        Strategy::F64Kernels => 1,
        _ => 2,
    };
    let mut worst = [(0.0, 0.0); 3];
    let mut rows = 0;
    for l in include_str!("data/struve_integrals.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
    {
        let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
        assert_eq!(v.len(), 8);
        if words == 1 && v[1] != 0.0 {
            continue;
        }
        rows += 1;
        for (f, function) in functions::<T>().iter().enumerate() {
            let mut got = function(T::from_dd(v[0], v[1]));
            if perturb != 0.0 {
                got = got + got * T::from_dd(perturb, 0.0);
            }
            let e = error(f, v[0], got, (v[2 + 2 * f], v[3 + 2 * f]));
            if perturb == 0.0 {
                assert!(
                    e <= 1.0,
                    "{}({:e}, {:e}): {got:?}, want {:e}: {e} of the bound",
                    NAMES[f],
                    v[0],
                    v[1],
                    v[2 + 2 * f]
                );
            }
            if e > worst[f].0 {
                worst[f] = (e, v[0]);
            }
        }
    }
    assert!(rows > 200);
    println!("{rows} rows; worst (fraction of the bound, x): {worst:?}");
    worst.map(|w| w.0)
}

#[test]
fn f64_matches_reference() {
    compare::<f64>(0.0);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_reference() {
    compare::<xprec::Df64>(0.0);
}

#[test]
fn comparison_rejects_wrong_results() {
    for (name, e) in NAMES.iter().zip(compare::<f64>(1e-14)) {
        assert!(e > 1.0, "{name}: {e}");
    }
    assert!(error(0, 1.0, 0.0_f64, (5e-322, 0.0)) > 1.0);
    assert!(error(0, 1.0, f64::INFINITY, (1.0, 0.0)) > 1.0);
    assert!(error(0, 1.0, 1.0_f64, (f64::INFINITY, 0.0)) > 1.0);
}

fn special_values<T: Real>() {
    let zero = T::zero();
    let inf = T::infinity();
    for f in functions::<T>() {
        assert!(f(T::nan()).is_nan());
    }
    for x in [zero, -zero] {
        assert_eq!(itstruve0(x), zero);
        assert_eq!(it2struve0(x), T::FRAC_PI_2());
        assert_eq!(itmodstruve0(x), zero);
    }
    for x in [inf, -inf] {
        assert_eq!(itstruve0(x), inf);
        assert_eq!(itmodstruve0(x), inf);
    }
    assert_eq!(it2struve0(inf), zero);
    assert_eq!(it2struve0(-inf), T::PI());
    assert_eq!(itmodstruve0(T::from_dd(-1e300, 0.0)), inf);
}

#[test]
fn special_values_of_both_types() {
    special_values::<f64>();
    #[cfg(feature = "xprec")]
    special_values::<xprec::Df64>();
}

#[test]
fn xsref_tables() {
    for (f, name) in NAMES.iter().enumerate() {
        let rows = xsref_rows(name);
        assert!(rows.len() >= 4);
        let mut worst: f64 = 0.0;
        for r in &rows {
            let x = r.args[0];
            let got = functions::<f64>()[f](x);
            // xsref's it2struve0 table holds the integral over (0, x), with tolerances above 0.5
            // that accept xsf's integral over (x, ∞) (docs/upstream-issues.md).
            let (value, tol) = if f == 1 {
                (core::f64::consts::FRAC_PI_2 - got, 0.0)
            } else {
                (got, r.tol)
            };
            let ratio = extended_relative_error(value, r.desired) / adjust_tolerance(tol);
            assert!(
                ratio <= 1.0,
                "{name}({x:e}) = {got:e}, xsref {:e}: {ratio}",
                r.desired
            );
            worst = worst.max(ratio);
            if let Some(reference) = r.dd {
                let e = error(f, x, got, reference);
                assert!(
                    e <= 1.0,
                    "{name}({x:e}) = {got:e}, mpmath {reference:?}: {e}"
                );
                #[cfg(feature = "xprec")]
                {
                    let got = functions::<xprec::Df64>()[f](xprec::Df64::new(x));
                    let e = error(f, x, got, reference);
                    assert!(
                        e <= 1.0,
                        "{name}({x:e}) = {got:?}, mpmath {reference:?}: {e}"
                    );
                }
            }
        }
        println!(
            "{name}: {} xsref rows, worst {worst:.3} of xsf's criterion",
            rows.len()
        );
    }
}

/// The relative tolerance of the parity with SciPy 1.16.3, by its own errors against the references:
/// its series cancel by `exp(x)`, stop at `1e-12` or change to short asymptotic expansions, and
/// `itstruve0` is wrong above 30 (docs/upstream-issues.md).
fn scipy_tolerance(f: usize, x: f64) -> Option<f64> {
    match (f, x.abs()) {
        (_, x) if x <= 11.0 => Some(1e-12),
        (0, x) if x <= 30.0 => Some(1e-5),
        (0, _) => None,
        (1, _) => Some(2e-7),
        _ => Some(2e-8),
    }
}

#[test]
fn f64_agrees_with_scipy() {
    let mut checked = 0;
    for l in include_str!("data/struve_integrals_scipy.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
    {
        let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
        for (f, function) in functions::<f64>().iter().enumerate() {
            let (x, got, scipy) = (v[0], function(v[0]), v[1 + f]);
            if let Some(tol) = scipy_tolerance(f, x) {
                checked += 1;
                assert!(
                    (got - scipy).abs() <= tol * scipy.abs(),
                    "{}({x}) = {got:e}, SciPy {scipy:e}",
                    NAMES[f]
                );
            }
        }
    }
    assert!(checked > 80);
}

#[test]
fn xsf_regression_cases() {
    for (x, want) in [
        (31.0, 2.946198073862365),
        (40.0, 3.148417627447186),
        (100.0, 3.720914252854685),
        (300.0, 4.47323362427753),
    ] {
        assert!((itstruve0::<f64>(x) / want - 1.0).abs() <= 1e-13, "{x}");
    }
    for (x, want) in [
        (21.3, 158791117.07105565),
        (30.0, 795538858181.7499),
        (45.0, 2.1075225881890097e+18),
    ] {
        assert!((itmodstruve0::<f64>(x) / want - 1.0).abs() <= 1e-15, "{x}");
    }
}
