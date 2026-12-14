//! Scalar minimizers stop on tolerances in the caller's coordinate (#151).
//!
//! Near `c = 1e308` the coordinate-relative stopping terms and the binary64
//! spacing are far wider than a problem of scale `s = 1e294`; the methods keep
//! SciPy's stopping rules there. Minimizing in the dimensionless coordinate
//! `t = (x - c) / s` recovers the minimum to `xtol` in `t`.

use tsci_optimize::minimize_scalar::{
    bounded, brent, golden, MinimizeScalarConfig, ScalarInput, ScalarMethod, ScalarReport,
    ScalarTermination,
};

const C: f64 = 1e308;
const S: f64 = 1e294;
const XTOL: f64 = 1e-9;

fn objective(x: f64) -> f64 {
    ((x - C) / S).powi(2)
}

fn run(method: ScalarMethod, input: ScalarInput, f: impl FnMut(f64) -> f64) -> ScalarReport {
    let config = MinimizeScalarConfig::new(method, input).with_xtol(XTOL);
    match method {
        ScalarMethod::Brent => brent(f, &config),
        ScalarMethod::Golden => golden(f, &config),
        ScalarMethod::Bounded => bounded(f, &config),
    }
    .unwrap()
}

fn cases(lo: f64, mid: f64, hi: f64) -> [(ScalarMethod, ScalarInput); 3] {
    [
        (ScalarMethod::Brent, ScalarInput::Bracket3(lo, mid, hi)),
        (ScalarMethod::Golden, ScalarInput::Bracket3(lo, mid, hi)),
        (ScalarMethod::Bounded, ScalarInput::Bounds(lo, hi)),
    ]
}

/// SciPy's stopping tests stay as they are in the original coordinate: Brent
/// and golden stop on their first test, bounded after one step (#151).
/// SciPy 1.16.3's golden stops at the same point with the same counts; its
/// Brent and bounded overflow the bracket midpoint here and run to `maxiter`
/// (`docs/upstream-issues.md`).
#[test]
fn original_coordinate_keeps_scipy_stopping() {
    let expected = [
        (2.993_760_464_302_079e-1, 0, 3),
        (2.993_760_464_302_079e-1, 0, 5),
        (-9.979_201_547_673_598e-2, 1, 1),
    ];
    for ((method, input), (t, iterations, calls)) in cases(C - 2.0 * S, C + 0.3 * S, C + 3.0 * S)
        .into_iter()
        .zip(expected)
    {
        let report = run(method, input, objective);
        assert_eq!(
            report.termination,
            ScalarTermination::Converged,
            "{method:?}"
        );
        assert_eq!(
            (report.iterations, report.function_calls),
            (iterations, calls),
            "{method:?}"
        );
        // The f64 spacing near C is 0.02·S, so the scaled error is exact to
        // about 1e-16 relative.
        let scaled = (report.x - C) / S;
        assert!((scaled - t).abs() <= 1e-12, "{method:?}: {scaled} != {t}");
    }
}

/// In `t = (x - C)/S` every method finds the analytic minimum `t = 0` to the
/// tolerance, and mapping back is exact to the f64 spacing at `C`.
#[test]
fn dimensionless_coordinate_finds_the_analytic_minimum() {
    let spacing = C.next_up() - C;
    assert!((spacing / S - 0.02).abs() < 0.001);
    for (method, input) in cases(-2.0, 0.3, 3.0) {
        let report = run(method, input, |t| t * t);
        assert_eq!(
            report.termination,
            ScalarTermination::Converged,
            "{method:?}"
        );
        // xtol bounds the bracket around t = 0; with the absolute floors the
        // result is well inside 1e-8.
        assert!(report.x.abs() <= 1e-8, "{method:?}: t = {}", report.x);
        let x = C + S * report.x;
        assert!((x - C).abs() <= spacing, "{method:?}: x = {x}");
        assert!(objective(x) <= 1e-4, "{method:?}: f(x) = {}", objective(x));
    }
}
