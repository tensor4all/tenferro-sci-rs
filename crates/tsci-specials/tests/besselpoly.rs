//! `besselpoly(a, λ, ν) = ∫_0^1 t^λ J_ν(2 a t) dt` (#65).
//!
//! * `f64` against xsf's reference table (scipy/xsref `c5fde949`, imported by
//!   `scripts/import_xsref.py`) with xsf's criterion and the
//!   `gcc-linux-x86_64` tolerances, and against mpmath at those points and at
//!   the points of `scripts/gen_specials_reference.py` ([`tolerance`]).
//! * xsf's own regression cases (`tests/xsf_tests/test_besselpoly.cpp` at
//!   `31177fd9a458539cf05c04d215341245d0245e53`, BSD-3-Clause, see
//!   `LICENSE-BSD-3-Clause-xsf`) with their tolerances.
//! * SciPy 1.16.3 where it runs the same power series as xsf (`a < 1.5`);
//!   SciPy 1.16.3 predates xsf #485 and returns the diverging series above.
//! * Both types against the documented special values
//!   (`besselpoly_special_values.csv`), the parity `J_{-n} = (-1)^n J_n`, and
//!   the work limits.
//! * `Df64` against the mpmath double-double values at the same points.
//!
//! Only the `Df64` items are gated on `xprec`, so the `f64` tests also run
//! with `--no-default-features`. Every test prints its worst error
//! (`cargo test --test besselpoly -- --nocapture`).

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{
    adjust_tolerance, besselpoly_special_values, extended_relative_error, rows, same, xsref_rows,
};
use tsci_specials::{besselpoly, Real};

/// Whether `besselpoly` takes its checked path, whose error is bounded by
/// its estimate (at most `2^20 eps` for `f64`, `2^24 eps` for `Df64`) rather
/// than by `C eps (1 + a)`: the recurrence in `λ` for `λ < -1`, or the terms of
/// negative order of the Neumann series for a non-integer `ν < -1`, at
/// `a >= 1.5`, and the power series below where the estimate is large.
fn checked_regime(a: f64, lambda: f64, nu: f64) -> bool {
    let negint = nu < 0.0 && nu == nu.floor();
    a >= 1.5 && (lambda < -1.0 || (nu < -1.0 && !negint))
}

/// The relative tolerance against mpmath for unit roundoff `eps` and checked
/// loss `checked_bits`.
///
/// * `128 eps (1 + a)` in general: Miller's recurrence runs about `2a` steps
///   through the oscillatory region of `J`, each with a rounding error of
///   `eps`. Worst measured on a 1,500-point grid (`a` up to 2000): 94
///   (`f64`) and 76 (`Df64`, units of `2^-104`) times `eps (1 + a)`.
/// * `64 eps 2^checked_bits` in [`checked_regime`], where the value has real
///   cancellation and is returned only if its estimate is below
///   `2^checked_bits`. Worst measured: `2^19` (`f64`), `2^19` (`Df64`) `eps`.
fn tolerance(args: [f64; 3], eps: f64, checked_bits: i32) -> f64 {
    let [a, lambda, nu] = args;
    if checked_regime(a, lambda, nu) {
        64.0 * eps * 2f64.powi(checked_bits)
    } else {
        128.0 * eps * (1.0 + a)
    }
}

/// `|got - reference| / |reference|`; below the smallest normal number in
/// units of `2^-1074` against the tolerance times the smallest normal
/// number (with 4 units of slack for the last bits of a subnormal result).
fn rel_error(got: f64, reference: f64) -> f64 {
    if reference == 0.0 {
        return if got == 0.0 { 0.0 } else { f64::INFINITY };
    }
    if !got.is_finite() {
        return f64::INFINITY;
    }
    let diff = (got - reference).abs();
    if reference.abs() < f64::MIN_POSITIVE {
        return if diff <= 4.0 * f64::from_bits(1) {
            0.0
        } else {
            diff / f64::MIN_POSITIVE
        };
    }
    diff / reference.abs()
}

/// Worst error over tolerance and the failures of one test.
#[derive(Default)]
struct Report {
    worst: f64,
    worst_at: [f64; 3],
    rows: usize,
    fails: Vec<String>,
}

impl Report {
    fn check(&mut self, line: usize, args: [f64; 3], got: f64, reference: f64, tol: f64) {
        let e = rel_error(got, reference);
        self.add(
            line,
            args,
            e,
            tol,
            format!("got {got:e}, reference {reference:e}"),
        );
    }

    fn add(&mut self, line: usize, args: [f64; 3], e: f64, tol: f64, values: String) {
        self.rows += 1;
        if e / tol > self.worst {
            self.worst = e / tol;
            self.worst_at = args;
        }
        if e.is_nan() || e > tol {
            self.fails.push(format!(
                "line {line} {args:?}: {values}, error {e:e} > {tol:e}"
            ));
        }
    }

    fn finish(self, what: &str) {
        println!(
            "{what}: {} rows, worst error {:.3} of the tolerance at {:?}",
            self.rows, self.worst, self.worst_at
        );
        assert!(self.rows > 0, "{what}: no rows");
        assert!(
            self.fails.is_empty(),
            "{what}: {} failures\n{}",
            self.fails.len(),
            self.fails.join("\n")
        );
    }
}

fn args3(v: &[f64]) -> [f64; 3] {
    [v[0], v[1], v[2]]
}

#[test]
fn f64_matches_xsref() {
    let mut worst: f64 = 0.0;
    let (mut checked, mut negative_a, mut poles) = (0, 0, 0);
    let mut fails = vec![];
    for r in xsref_rows("besselpoly") {
        let [a, lambda, nu] = args3(&r.args);
        let got = besselpoly(a, lambda, nu);
        if r.tol.is_infinite() {
            // xsref accepts any value at a < 0, where besselpoly is NaN (as xsf), and at
            // the poles, where it is the expected infinity.
            let ok = if a < 0.0 {
                negative_a += 1;
                got.is_nan()
            } else {
                poles += 1;
                r.desired.is_infinite() && got == r.desired
            };
            if !ok {
                fails.push(format!(
                    "line {} {:?}: {got:e}, desired {:e}",
                    r.line, r.args, r.desired
                ));
            }
            continue;
        }
        checked += 1;
        let e = extended_relative_error(got, r.desired);
        let tol = adjust_tolerance(r.tol);
        worst = worst.max(e / tol);
        if e.is_nan() || e > tol {
            fails.push(format!(
                "line {} {:?}: got {got:e}, desired {:e}, error {e:e} > {tol:e}",
                r.line, r.args, r.desired
            ));
        }
    }
    println!(
        "f64 against xsref: {checked} rows, worst {worst:.3} of xsf's criterion; \
         {negative_a} rows at a < 0, {poles} poles"
    );
    assert_eq!(checked + negative_a + poles, 65);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn f64_matches_mpmath() {
    let mut rep = Report::default();
    for r in rows("besselpoly").into_iter().filter(|r| r.is_f64()) {
        let args = args3(&r.args.iter().map(|p| p.0).collect::<Vec<_>>());
        let got = besselpoly(args[0], args[1], args[2]);
        rep.check(
            r.line,
            args,
            got,
            r.reference.0,
            tolerance(args, f64::EPSILON, 20),
        );
    }
    for r in xsref_rows("besselpoly") {
        if let Some((hi, _)) = r.dd {
            let args = args3(&r.args);
            if hi.is_finite() {
                let got = besselpoly(args[0], args[1], args[2]);
                rep.check(r.line, args, got, hi, tolerance(args, f64::EPSILON, 20));
            }
        }
    }
    rep.finish("f64 against mpmath");
}

/// xsf's `besselpoly large a` (rtol 1e-14) and `besselpoly large integer nu`
/// (rtol 5e-12) cases, with xsf's `extended_relative_error`.
#[test]
fn f64_passes_xsf_regression_tests() {
    for (a, lambda, nu, desired, rtol) in [
        (7.0, 0.0, 0.0, 0.08004841666588781, 1e-14),
        (30.0, 1.0, 0.5, 0.0017697205282620003, 1e-14),
        (42.23, 0.0, 484.0, 3.23801322587164e-309, 5e-12),
        (43.75, 0.0, 490.0, 3.6250468855274235e-308, 5e-12),
    ] {
        let got = besselpoly(a, lambda, nu);
        let e = extended_relative_error(got, desired);
        assert!(
            e <= rtol,
            "besselpoly({a}, {lambda}, {nu}) = {got:e}, desired {desired:e}: {e:e}"
        );
    }
}

/// SciPy 1.16.3 runs the same power series as xsf below `a = 1.5`.
#[test]
fn f64_matches_scipy_where_both_run_the_power_series() {
    let (mut n, mut worst) = (0, 0.0_f64);
    for r in rows("besselpoly").into_iter().filter(|r| r.is_f64()) {
        let [a, lambda, nu] = args3(&r.args.iter().map(|p| p.0).collect::<Vec<_>>());
        let Some(s) = r.scipy else { continue };
        if a >= 1.5 || !s.is_finite() || s.abs() < f64::MIN_POSITIVE || nu + 1.0 > 171.0 {
            continue;
        }
        n += 1;
        let got = besselpoly(a, lambda, nu);
        let e = ((got - s) / s).abs() / f64::EPSILON;
        worst = worst.max(e);
        assert!(
            e <= 8.0,
            "line {} ({a}, {lambda}, {nu}): {got:e} vs SciPy {s:e}: {e} eps",
            r.line
        );
    }
    println!("f64 against SciPy below a = 1.5: {n} rows, worst {worst:.2} eps");
    assert!(n > 20);
}

fn special_values<T: Real>() {
    let table = besselpoly_special_values();
    assert!(table.len() >= 30);
    for ([a, lambda, nu], expected, _) in table {
        let t = |x: f64| T::from_dd(x, 0.0);
        let got = besselpoly(t(a), t(lambda), t(nu));
        assert!(
            same(got, expected),
            "besselpoly({a}, {lambda}, {nu}) = {:?}, expected {expected}",
            got.approx_f64()
        );
    }
}

#[test]
fn f64_special_values() {
    special_values::<f64>();
}

/// `besselpoly(a, λ, -n) = (-1)^n besselpoly(a, λ, n)` exactly, in each branch.
fn negative_integer_order<T: Real>() {
    for a in [0.3, 1.5, 7.0, 600.0] {
        for lambda in [-2.5, 0.0, 3.0] {
            for n in 1..=6 {
                let t = |x: f64| T::from_dd(x, 0.0);
                let p = besselpoly(t(a), t(lambda), t(f64::from(n)));
                let m = besselpoly(t(a), t(lambda), t(-f64::from(n)));
                let expect = if n % 2 == 1 { -p } else { p };
                assert!(
                    m == expect || (m.is_nan() && p.is_nan()),
                    "a {a} lambda {lambda} n {n}: {:?} vs {:?}",
                    m.approx_f64(),
                    p.approx_f64()
                );
            }
        }
    }
}

#[test]
fn f64_negative_integer_order() {
    negative_integer_order::<f64>();
}

/// Beyond the work limits: NaN, quickly. The Neumann series runs at most
/// 131,072 recurrence steps (`2a + ν + 1 <= 65,536`) and the recurrence in `λ`
/// at most 4,096 steps; where the power series cancels too there, the value is
/// NaN.
fn work_limits<T: Real>() {
    let t = |x: f64| T::from_dd(x, 0.0);
    let start = std::time::Instant::now();
    // In range: the last a with 2a + 1.5 <= 65536 (generated row), and below the lambda limit.
    assert!(besselpoly(t(32767.25), t(0.0), t(0.5)).is_finite());
    assert!(besselpoly(t(20.0), t(-8000.5), t(1.0)).is_finite());
    for (a, lambda, nu) in [
        (32767.5, 0.0, 0.5),
        (1e5, 1.0, 0.0),
        (1e300, 0.0, 0.0),
        (20.0, -8195.5, 1.0),
    ] {
        let v = besselpoly(t(a), t(lambda), t(nu));
        assert!(
            v.is_nan(),
            "besselpoly({a}, {lambda}, {nu}) = {:?}, expected NaN",
            v.approx_f64()
        );
    }
    assert!(
        start.elapsed().as_secs_f64() < 5.0,
        "the work limits took {:?}",
        start.elapsed()
    );
}

#[test]
fn f64_work_limits() {
    work_limits::<f64>();
}

/// The comparison rejects a wrong value, a zero for a subnormal reference
/// and an infinity for a finite one.
#[test]
fn comparison_rejects_wrong_results() {
    let tol = tolerance([1.0, 0.0, 0.0], f64::EPSILON, 20);
    let sub = f64::from_bits(0x19e0f);
    assert!(rel_error(0.0, sub) > tol);
    assert!(rel_error(-sub, sub) > tol);
    assert!(rel_error(f64::INFINITY, 0.5) > tol);
    assert!(rel_error(0.5 * (1.0 + 300.0 * f64::EPSILON), 0.5) > tol);
    assert!(rel_error(0.5 * (1.0 + 200.0 * f64::EPSILON), 0.5) <= tol);
    // The checked regime: 64 eps 2^20 for f64.
    let tol = tolerance([5.0, -2.0, 0.0], f64::EPSILON, 20);
    assert!(
        rel_error(1.0 + 2f64.powi(-25), 1.0) > tol && rel_error(1.0 + 2f64.powi(-27), 1.0) <= tol
    );
}

#[cfg(feature = "xprec")]
mod df64 {
    use super::*;
    use xprec::Df64;

    /// Unit roundoff of the tolerance: `2^-104`, as in the measurements of
    /// [`tolerance`].
    const EPS: f64 = 4.930380657631324e-32;

    fn eval(args: &[(f64, f64)]) -> Df64 {
        let t = |p: (f64, f64)| Df64::from_dd(p.0, p.1);
        besselpoly(t(args[0]), t(args[1]), t(args[2]))
    }

    /// Relative error of `got` against the double-double reference.
    fn df64_error(got: Df64, reference: (f64, f64)) -> f64 {
        let r = Df64::from_dd(reference.0, reference.1);
        if reference.0 == 0.0 {
            return if got == Df64::from_dd(0.0, 0.0) {
                0.0
            } else {
                f64::INFINITY
            };
        }
        if !got.is_finite() {
            return f64::INFINITY;
        }
        let diff = (got - r).abs();
        // A low word below 2^-1022 is subnormal: a few units of 2^-1074.
        if diff.approx_f64() <= 4.0 * f64::from_bits(1) {
            return 0.0;
        }
        (diff / r.abs()).approx_f64()
    }

    #[test]
    fn df64_matches_mpmath() {
        let mut rep = Report::default();
        for r in rows("besselpoly") {
            let args = [r.args[0].0, r.args[1].0, r.args[2].0];
            let got = eval(&r.args);
            let e = df64_error(got, r.reference);
            let values = format!("got {:e}, reference {:e}", got.approx_f64(), r.reference.0);
            rep.add(r.line, args, e, tolerance(args, EPS, 24), values);
        }
        for r in xsref_rows("besselpoly") {
            if let Some(dd) = r.dd.filter(|dd| dd.0.is_finite()) {
                let args = args3(&r.args);
                let got = eval(&[(args[0], 0.0), (args[1], 0.0), (args[2], 0.0)]);
                let values = format!("got {:e}, reference {:e}", got.approx_f64(), dd.0);
                rep.add(
                    r.line,
                    args,
                    df64_error(got, dd),
                    tolerance(args, EPS, 24),
                    values,
                );
            }
        }
        rep.finish("Df64 against mpmath");
    }

    #[test]
    fn df64_special_values() {
        special_values::<Df64>();
    }

    #[test]
    fn df64_negative_integer_order() {
        negative_integer_order::<Df64>();
    }

    #[test]
    fn df64_work_limits() {
        work_limits::<Df64>();
    }
}
