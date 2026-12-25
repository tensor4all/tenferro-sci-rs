//! `wright_bessel` and `log_wright_bessel` (#20): mathematical accuracy at every row of
//! `scripts/gen_wright_bessel_reference.py` (mpmath, two precisions), SciPy 1.16.3 parity
//! separately, and the tests of SciPy (`special/tests/test_wright_bessel.py`, v1.16.3) and xsf
//! (`tests/xsf_tests/test_wright_bessel.cpp`, at `92888e60`) for these two functions.
// The reference literals are kept as upstream writes them, with more digits than `f64` holds.
#![allow(clippy::excessive_precision)]

use tsci_specials::{iv, log_wright_bessel, rgamma, wright_bessel};

const UNIT: f64 = 5e-324;

struct Row {
    /// `(hi, lo)` of `a`, `b`, `x`.
    args: [(f64, f64); 3],
    value: (f64, f64),
    ln: (f64, f64),
    size: f64,
    scipy: f64,
    scipy_ln: f64,
}

fn rows() -> Vec<Row> {
    let rows: Vec<Row> = include_str!("data/wright_bessel.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let c: Vec<f64> = line
                .split(',')
                .map(|s| s.parse().unwrap_or_else(|_| panic!("{s} in {line}")))
                .collect();
            assert_eq!(c.len(), 13, "{line}");
            Row {
                args: [(c[0], c[1]), (c[2], c[3]), (c[4], c[5])],
                value: (c[6], c[7]),
                ln: (c[8], c[9]),
                size: c[10],
                scipy: c[11],
                scipy_ln: c[12],
            }
        })
        .collect();
    assert_eq!(rows.len(), ROWS);
    rows
}

/// The number of rows of the data file.
const ROWS: usize = 640;

/// The error of `got = (hi, lo)` against the reference, as a fraction of the documented bound;
/// infinite for a wrong class or sign.
fn fraction(got: (f64, f64), want: (f64, f64), bound: f64) -> f64 {
    if !want.0.is_finite() || !got.0.is_finite() {
        return if got.0 == want.0 { 0.0 } else { f64::INFINITY };
    }
    let err = ((got.0 - want.0) + (got.1 - want.1)).abs();
    if err == 0.0 {
        0.0
    } else {
        err / bound
    }
}

/// The documented bound of `wright_bessel`, absolute. Subnormal results are judged in units of
/// the smallest subnormal, and a sign is never allowed to differ.
fn value_bound(rel: f64, want: f64) -> f64 {
    rel * want.abs() + 4.0 * UNIT
}

fn value_fraction(got: (f64, f64), want: (f64, f64), rel: f64) -> f64 {
    if got.0.is_sign_negative() && got.0 != 0.0 {
        return f64::INFINITY;
    }
    fraction(got, want, value_bound(rel, want.0))
}

fn f64_bounds(r: &Row) -> (f64, f64) {
    let eps = f64::EPSILON;
    (
        2e-11 + 4.0 * eps * r.size,
        2e-11 * r.ln.0.abs() + 4.0 * eps * r.size + 4.0 * UNIT,
    )
}

#[test]
fn f64_matches_mpmath() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for r in rows() {
        if r.args.iter().any(|p| p.1 != 0.0) {
            continue;
        }
        checked += 1;
        let [a, b, x] = r.args.map(|p| p.0);
        let (value_rel, ln_abs) = f64_bounds(&r);
        let v = wright_bessel(a, b, x);
        let l = log_wright_bessel(a, b, x);
        let fv = value_fraction((v, 0.0), (r.value.0, r.value.1), value_rel);
        let fl = fraction((l, 0.0), r.ln, ln_abs);
        if fv > 1.0 || fl > 1.0 {
            failures.push(format!(
                "({a:e}, {b:e}, {x:e}): value {v:e} want {:e} ({fv:.2e}); ln {l:e} want {:e} ({fl:.2e})",
                r.value.0, r.ln.0
            ));
        }
    }
    assert_eq!(checked, ROWS - 6);
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
mod df64 {
    use super::*;
    use xprec::Df64;

    const EPS: f64 = 1.232595164407831e-32; // 2^-106

    /// `Df64` returns a number of the same class as `f64`, with a finite low word.
    #[test]
    fn df64_agrees_in_class_where_ln_gamma_overflows() {
        let mut bad = Vec::new();
        for (a, b, x) in overflow_grid() {
            let [p, q, r] = [a, b, x].map(Df64::new);
            for (what, got, want) in [
                ("value", wright_bessel(p, q, r), wright_bessel(a, b, x)),
                ("ln", log_wright_bessel(p, q, r), log_wright_bessel(a, b, x)),
            ] {
                if class(got.hi()) != class(want) || got.lo().is_nan() {
                    bad.push(format!(
                        "{what}({a:e}, {b:e}, {x:e}): ({:e}, {:e}) f64 {want:e}",
                        got.hi(),
                        got.lo()
                    ));
                }
            }
        }
        assert!(
            bad.is_empty(),
            "{} points:\n{}",
            bad.len(),
            bad.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
        );
        for (a, b, x, want) in ln_at_the_edge() {
            let [p, q, r] = [a, b, x].map(Df64::new);
            close(log_wright_bessel(p, q, r).hi(), want, 1e-14, 0.0, "ln");
            assert_eq!(wright_bessel(p, q, r).hi(), value_of(want));
        }
    }

    #[test]
    fn df64_matches_mpmath() {
        let mut failures = Vec::new();
        let mut worst = (0.0_f64, 0.0_f64);
        for r in rows() {
            let [a, b, x] = r.args.map(|p| Df64::new_full(p.0, p.1));
            let v = wright_bessel(a, b, x);
            let l = log_wright_bessel(a, b, x);
            let value_rel = EPS * (64.0 + 4.0 * r.size);
            let ln_abs = EPS * (64.0 * r.ln.0.abs() + 4.0 * r.size) + 4.0 * UNIT;
            let fv = value_fraction((v.hi(), v.lo()), r.value, value_rel);
            let fl = fraction((l.hi(), l.lo()), r.ln, ln_abs);
            worst = (worst.0.max(fv), worst.1.max(fl));
            if !(fv <= 1.0 && fl <= 1.0) {
                failures.push(format!(
                    "({:e}, {:e}, {:e}): value {:e} want {:e} ({fv:.2e}); ln {:e} want {:e} ({fl:.2e})",
                    r.args[0].0, r.args[1].0, r.args[2].0, v.hi(), r.value.0, l.hi(), r.ln.0
                ));
            }
        }
        println!(
            "worst fraction of the Df64 bound: value {}, ln {}",
            worst.0, worst.1
        );
        assert!(
            failures.is_empty(),
            "{} rows:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    /// The comparison of the double-double results can fail: a result in `f64` precision only,
    /// a few times the bound, and swapped `a` and `b`.
    #[test]
    fn df64_comparison_rejects_wrong_results() {
        let (a, b, x) = (Df64::new(0.5), Df64::new(1.5), Df64::new(3.0));
        let v = wright_bessel(a, b, x);
        let rel = EPS * (64.0 + 4.0 * 8.0);
        let want = (v.hi(), v.lo());
        assert!(value_fraction((v.hi(), 0.0), want, rel) > 1.0);
        let off = v * (Df64::new(1.0) + Df64::new(4.0 * rel));
        assert!(value_fraction((off.hi(), off.lo()), want, rel) > 1.0);
        let swapped = wright_bessel(b, a, x);
        assert!(value_fraction((swapped.hi(), swapped.lo()), want, rel) > 1.0);
    }
}

#[test]
fn comparison_rejects_wrong_results() {
    let rows = rows();
    let row = rows
        .iter()
        .find(|r| {
            r.args.map(|p| p.0) == [0.5, 30.0, 4e4] || r.args.map(|p| p.0) == [1.5, 0.1, 500.0]
        })
        .unwrap();
    let [a, b, x] = row.args.map(|p| p.0);
    let (value_rel, ln_abs) = f64_bounds(row);
    let want = row.value;
    let v = wright_bessel(a, b, x);
    assert!(value_fraction((v, 0.0), want, value_rel) <= 1.0);
    assert!(value_fraction((v * (1.0 + 4.0 * value_rel), 0.0), want, value_rel) > 1.0);
    assert!(
        fraction(
            (log_wright_bessel(a, b, x) + 4.0 * ln_abs, 0.0),
            row.ln,
            ln_abs
        ) > 1.0
    );
    assert!(value_fraction((wright_bessel(b, a, x), 0.0), want, value_rel) > 1.0);
    // Subnormal references reject zero, a sign flip and a neighbor ten units away.
    let tiny = (1000.0 * UNIT, 0.0);
    for wrong in [0.0, -1000.0 * UNIT, 1010.0 * UNIT] {
        assert!(value_fraction((wrong, 0.0), tiny, 1e-11) > 1.0, "{wrong:e}");
    }
    // A finite reference rejects infinity and NaN, and conversely.
    for wrong in [f64::INFINITY, f64::NAN] {
        assert!(value_fraction((wrong, 0.0), want, value_rel) > 1.0);
    }
    assert!(value_fraction((v, 0.0), (f64::INFINITY, 0.0), value_rel) > 1.0);
}

/// SciPy 1.16.3 against the same references: its disagreements are recorded, not copied.
#[test]
fn scipy_is_wrong_where_it_differs() {
    let (mut nan, mut wrong) = (0, 0);
    for r in rows() {
        if r.args.iter().any(|p| p.1 != 0.0) {
            continue;
        }
        let [a, b, x] = r.args.map(|p| p.0);
        let (value_rel, _) = f64_bounds(&r);
        let parity = |scipy: f64, ours: f64| {
            scipy == ours || (scipy - ours).abs() <= (1e-10 + value_rel) * ours.abs() + 4.0 * UNIT
        };
        let v = wright_bessel(a, b, x);
        let l = log_wright_bessel(a, b, x);
        if r.scipy.is_nan() || r.scipy_ln.is_nan() {
            nan += 1;
        } else if !(parity(r.scipy, v) && parity(r.scipy_ln, l)) {
            wrong += 1;
        }
    }
    assert_eq!((nan, wrong), SCIPY_NAN_AND_DIFFERENT);
}

/// Rows of the data file where SciPy gives NaN, and where it otherwise differs from the
/// reference by more than `1e-10`.
const SCIPY_NAN_AND_DIFFERENT: (usize, usize) = (103, 76);

/// Named rows where SciPy 1.16.3 is wrong (the value on the right is its result).
#[test]
fn named_scipy_defects() {
    let inf = f64::INFINITY;
    let cases = [
        (135.0, 0.0, 0.5, 2.508852805546062e-229, 0.0),
        (
            4.946,
            9.55e-241,
            1.955e6,
            39239598.833430104,
            39247113.03373659,
        ),
        (2.119, 105.8, 2.08e8, 7.900273140153375e83, inf),
        (4.054, 154.2, 1.631e10, 6.884305708828607e-265, 0.0),
        (5e-6, 3.0, 709.782712893384, 8.959055423803037e307, inf),
        (1.0, 100.0, 1e5, 1.0269334596230763e22, f64::NAN),
    ];
    for (a, b, x, want, scipy) in cases {
        let got = wright_bessel(a, b, x);
        assert!(
            (got - want).abs() <= 1e-10 * want,
            "({a}, {b}, {x}): {got:e} want {want:e}"
        );
        // SciPy's value, as recorded, is far outside that tolerance.
        let off = (scipy - want).abs();
        assert!(off.is_nan() || off > 1e-6 * want, "({a}, {b}, {x})");
    }
    let got: f64 = log_wright_bessel(5.0, 1.0, 1e100);
    assert!((got / 7.283546772035005e16 - 1.0).abs() < 1e-14, "{got:e}");
}

#[test]
fn special_values() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    for args in [
        (nan, 1.0, 1.0),
        (1.0, nan, 1.0),
        (1.0, 1.0, nan),
        (-1.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, -1.0),
        (inf, 1.0, 1.0),
        (1.0, inf, 1.0),
        (inf, 1.0, inf),
        (1.0, inf, inf),
        (1.0, 1.0, -inf),
    ] {
        assert!(wright_bessel(args.0, args.1, args.2).is_nan(), "{args:?}");
        assert!(
            log_wright_bessel(args.0, args.1, args.2).is_nan(),
            "{args:?}"
        );
    }
    assert_eq!(wright_bessel(1.0, 1.0, inf), inf);
    assert_eq!(log_wright_bessel(1.0, 1.0, inf), inf);
    for zero in [0.0, -0.0] {
        for a in [zero, 0.7] {
            assert_eq!(wright_bessel(a, 1.0, zero), 1.0);
            assert_eq!(log_wright_bessel(a, 1.0, zero), 0.0);
            assert_eq!(wright_bessel(a, zero, zero).to_bits(), 0);
            assert_eq!(log_wright_bessel(a, zero, zero), -inf);
        }
        assert_eq!(wright_bessel(zero, zero, 5.0).to_bits(), 0);
        assert_eq!(log_wright_bessel(zero, zero, 5.0), -inf);
    }
    // ln Φ below the range of f64.
    assert_eq!(log_wright_bessel(1.0, 1e308, 1.0), -inf);
    assert_eq!(wright_bessel(1.0, 1e308, 1.0), 0.0);
}

/// Arguments around the overflow of `ln Γ`, which is at about `2.556e305`: a huge `b`, a huge
/// `a` with `b = 0`, and `a k + b` huge at the largest term of a huge `x`.
fn overflow_grid() -> Vec<(f64, f64, f64)> {
    let mut out = Vec::new();
    let edge = [1e300, 1e305, 2.5e305, 2.55e305, 2.6e305, 1e307, f64::MAX];
    for x in [0.0, 1e-5, 1.0, 1e10, 1e300, 1e308, f64::MAX] {
        for b in edge {
            for a in [0.0, 1e-300, 1e-3, 1.0, 100.0, 1e300, f64::MAX] {
                out.push((a, b, x));
            }
        }
        for a in edge.into_iter().chain([1e306]) {
            out.push((a, 0.0, x));
            out.push((a, 1.0, x));
        }
    }
    for x in [1e300, 1e308, f64::MAX] {
        for a in [1e-300, 1e-10, 1e-3, 0.01, 0.5, 1.0, 5.0, 1e3, 1e100] {
            for b in [0.0, 1.0] {
                out.push((a, b, x));
            }
        }
    }
    out
}

#[cfg(feature = "xprec")]
fn class(v: f64) -> &'static str {
    match v {
        v if v.is_nan() => "nan",
        v if v == f64::INFINITY => "inf",
        v if v == f64::NEG_INFINITY => "-inf",
        0.0 => "zero",
        _ => "finite",
    }
}

#[test]
fn no_nan_where_ln_gamma_overflows() {
    let bad: Vec<_> = overflow_grid()
        .into_iter()
        .filter(|&(a, b, x)| wright_bessel(a, b, x).is_nan() || log_wright_bessel(a, b, x).is_nan())
        .collect();
    assert!(
        bad.is_empty(),
        "{} points, first {:?}",
        bad.len(),
        bad.first()
    );
}

/// `ln Φ(0, b, x) = x - ln Γ(b)`, mpmath 1.3.0 at 60 digits; `ln Γ(b)` alone overflows in the
/// first two rows and the value is representable.
const LN_AT_A_ZERO: [(f64, f64, f64); 4] = [
    (2.6e305, 1e308, -8.258343085013494e307),
    (2.6e305, 1.7e308, -1.2583430850134952e307),
    (2.6e305, 1e300, f64::NEG_INFINITY),
    (1e307, 1e308, f64::NEG_INFINITY),
];

/// `ln Φ(a, 0, x)` for a huge `a`: the term `k = 1`, `ln x - ln Γ(a)`.
const LN_AT_HUGE_A: [(f64, f64, f64); 4] = [
    (2.5e305, 1.0, -1.7555118602376452e308),
    (2.5e305, 1e300, -1.7555118602376452e308),
    (2.6e305, 1.0, f64::NEG_INFINITY),
    (1e307, 1e300, f64::NEG_INFINITY),
];

/// `ln Φ(1e-300, b, f64::MAX)`: the factor `b^-a` of the largest term is one to double-double
/// accuracy here, so this is `x - ln Γ(b)` too.
const LN_AT_TINY_A: [(f64, f64); 2] = [
    (2.5e305, 4.2181274624670456e+306),
    (2.6e305, -2.814117363903374e+306),
];

fn ln_at_the_edge() -> impl Iterator<Item = (f64, f64, f64, f64)> {
    let zero = LN_AT_A_ZERO.iter().map(|&(b, x, l)| (0.0, b, x, l));
    let huge = LN_AT_HUGE_A.iter().map(|&(a, x, l)| (a, 0.0, x, l));
    let tiny = LN_AT_TINY_A.iter().map(|&(b, l)| (1e-300, b, f64::MAX, l));
    zero.chain(huge).chain(tiny)
}

/// `Φ` for the huge logarithms above: it overflows or underflows.
fn value_of(ln: f64) -> f64 {
    if ln > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

#[test]
fn values_where_ln_gamma_overflows() {
    for (a, b, x, want) in ln_at_the_edge() {
        close(log_wright_bessel(a, b, x), want, 1e-14, 0.0, "ln");
        assert_eq!(
            wright_bessel(a, b, x),
            value_of(want),
            "({a:e}, {b:e}, {x:e})"
        );
    }
}

/// `actual` within `rtol |desired| + atol` of `desired`.
fn close(actual: f64, desired: f64, rtol: f64, atol: f64, what: &str) {
    assert!(
        actual == desired || (actual - desired).abs() <= rtol * desired.abs() + atol,
        "{what}: {actual:e} want {desired:e}"
    );
}

// SciPy's tests.

#[test]
fn scipy_test_wright_bessel_zero() {
    for a in [0.0, 1e-6, 0.1, 0.5, 1.0, 10.0] {
        for b in [0.0, 1e-6, 0.1, 0.5, 1.0, 10.0] {
            assert_eq!(wright_bessel(a, b, 0.0), rgamma(b));
            close(
                log_wright_bessel(a, b, 0.0),
                -tsci_specials::lgamma(b),
                1e-15,
                0.0,
                "log at x = 0",
            );
        }
    }
}

#[test]
fn scipy_test_wright_bessel_iv() {
    for b in [0.0, 1e-6, 0.1, 0.5, 1.0, 10.0] {
        for x in [1e-6, 0.1, 0.5, 1.0_f64] {
            let v = b - 1.0;
            let wb = wright_bessel(1.0, v + 1.0, x * x / 4.0);
            close((x / 2.0).powf(v) * wb, iv(v, x), 1e-11, 1e-11, "iv");
        }
    }
}

#[test]
fn scipy_test_wright_functional() {
    for a in [0.0, 1e-6, 0.1, 0.5, 1.0, 10.0] {
        for b in [1.0, 1.0 + 1e-3, 2.0, 5.0, 10.0] {
            for x in [0.0, 1e-6, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0] {
                close(
                    wright_bessel(a, b - 1.0, x),
                    a * x * wright_bessel(a, b + a, x) + (b - 1.0) * wright_bessel(a, b, x),
                    1e-8,
                    1e-8,
                    "functional relation",
                );
            }
        }
    }
}

/// SciPy's grid of rows `[a, b, x, value]` where it does not reach `1e-11` (it expects NaN at
/// the rows marked there); here all are held to `1e-11`.
#[test]
fn scipy_test_wright_data_grid() {
    let max_exp = 709.782_712_893_384_1;
    for (a, b, x, phi) in [
        (0.1, 100.0, max_exp, 8.026353022981087e+34),
        (0.5, 10.0, max_exp, 2.680788404494657e+48),
        (0.5, 10.0, 1000.0, 2.005901980702872e+64),
        (0.5, 100.0, 1000.0, 3.4112367580445246e-117),
        (1.0, 20.0, 100000.0, 1.7717158630699857e+225),
        (1.0, 100.0, 100000.0, 1.0269334596230763e+22),
        (1.0000000000000222, 20.0, 100000.0, 1.7717158630001672e+225),
        (1.0000000000000222, 100.0, 100000.0, 1.0269334595866202e+22),
        (1.5, 0.0, 500.0, 15648961196.432373),
        (1.5, 2.220446049250313e-14, 500.0, 15648961196.431465),
        (1.5, 1e-10, 500.0, 15648961192.344728),
        (1.5, 1e-05, 500.0, 15648552437.334162),
        (1.5, 0.1, 500.0, 12049870581.10317),
        (1.5, 20.0, 100000.0, 7.81930438331405e+43),
        (1.5, 100.0, 100000.0, 9.653370857459075e-130),
    ] {
        close(
            wright_bessel(a, b, x),
            phi,
            1e-11,
            0.0,
            &format!("grid ({a}, {b}, {x})"),
        );
    }
}

#[test]
fn scipy_test_log_wright_bessel_same_as_wright_bessel() {
    for a in [0.0, 0.1, 0.5, 1.5, 5.0, 10.0] {
        for b in [1.0, 2.0] {
            for x in [1e-3, 1.0, 1.5, 5.0, 10.0] {
                // The absolute part is the rounding of Φ itself, which `ln` of a value
                // next to one inherits; `log_wright_bessel` does not.
                close(
                    log_wright_bessel(a, b, x),
                    wright_bessel(a, b, x).ln(),
                    1e-8,
                    2.0 * f64::EPSILON,
                    "log",
                );
            }
        }
    }
}

/// SciPy's `test_log_wright_bessel`. SciPy expects NaN at four rows and reaches only `1e-3`,
/// `1e-4` and `2e-6` at three; here all are held to `1e-11`.
#[test]
fn scipy_test_log_wright_bessel() {
    let ninf = f64::NEG_INFINITY;
    for (a, b, x, phi) in [
        (0.0, 0.0, 0.0, ninf),
        (0.0, 0.0, 1.0, ninf),
        (0.0, 1.0, 1.23, 1.23),
        (0.0, 1.0, 1e50, 1e50),
        (1e-5, 0.0, 700.0, 695.0421608273609),
        (1e-5, 0.0, 1e3, 995.40052566540066),
        (1e-5, 100.0, 1e3, 640.8197935670078),
        (1e-3, 0.0, 1e4, 9987.2229532297262),
        (1e-3, 0.0, 1e5, 99641.920687169507),
        (1e-3, 0.0, 1e6, 994118.55560054416),
        (1e-3, 10.0, 1e5, 99595.47710802537),
        (1e-3, 50.0, 1e5, 99401.240922855647),
        (1e-3, 100.0, 1e5, 99143.465191656527),
        (0.5, 0.0, 1e5, 4074.1112442197941),
        (0.5, 0.0, 1e7, 87724.552120038896),
        (0.5, 100.0, 1e5, 3350.3928746306163),
        (0.5, 100.0, 1e7, 86696.109975301719),
        (1.0, 0.0, 1e5, 634.06765787997266),
        (1.0, 0.0, 1e8, 20003.339639312035),
        (1.5, 0.0, 1e5, 197.01777556071194),
        (1.5, 0.0, 1e8, 3108.987414395706),
        (1.5, 100.0, 1e8, 2354.8915946283275),
        (5.0, 0.0, 1e5, 9.8980480013203547),
        (5.0, 0.0, 1e8, 33.642337258687465),
        (5.0, 0.0, 1e12, 157.53704288117429),
        (5.0, 100.0, 1e5, -359.13419630792148),
        (5.0, 100.0, 1e12, -337.07722086995229),
        (5.0, 100.0, 1e20, 2588.2471229986845),
        (100.0, 0.0, 1e5, -347.62127990460517),
        (100.0, 0.0, 1e20, -313.08250350969449),
        (100.0, 100.0, 1e5, -359.1342053695754),
        (100.0, 100.0, 1e20, -359.1342053695754),
    ] {
        close(
            log_wright_bessel(a, b, x),
            phi,
            1e-11,
            0.0,
            &format!("log ({a}, {b}, {x})"),
        );
    }
}

// xsf's tests.

/// `log_wright_bessel result close to 0`.
#[test]
fn xsf_log_wright_bessel_near_zero() {
    let b1 = 0.999_999_999_999_999_9; // the largest double below 1
    for (a, b, x, desired) in [
        (20.0, 1.0, 2.5, 1.0275794058280412e-18),
        (100.0, 1.0, 1.5, 1.6072654321882003e-158),
        (10.0, 2.0, 1e-3, 2.5052108385127925e-11),
        (1e-4, 1.0, 1e-10, 1.0000577150076675e-10),
        (10.0, b1, 3.63e-10, 3.594925664826874e-17),
        (100.0, b1, 2.5, -6.408381213480008e-17),
        (1e-4, b1, 1e-20, -6.407381155765e-17),
    ] {
        close(
            log_wright_bessel(a, b, x),
            desired,
            1e-12,
            0.0,
            &format!("near zero ({a}, {b}, {x})"),
        );
    }
}

/// `wright_bessel a * x overflow`.
#[test]
fn xsf_wright_bessel_product_overflow() {
    for (a, b, x, desired) in [
        (2.0, 30.0, 1e308, 8.772053214638599e+102),
        (1.5, 0.3, 1.5e308, 3.6536063790548135e+123),
    ] {
        close(log_wright_bessel(a, b, x), desired, 1e-12, 0.0, "a x");
        assert_eq!(wright_bessel(a, b, x), f64::INFINITY);
    }
}

/// `wright_bessel asymptotic overflow` (xsf asks `1e-6`; here `1e-11`).
#[test]
fn xsf_wright_bessel_asymptotic_overflow() {
    for (a, b, x, desired) in [
        (0.75, 20.0, 10.0_f64.powf(4.5), 1.1535485239328934e271),
        (2.0, 30.0, 1e8, 3.9803565273026949e298),
        (2.0, 30.0, 1.077e8, 6.652307057991812e307),
        (4.9, 80.0, 5e15, 3.3341486964665926e91),
        (4.9, 150.0, 4.9e18, f64::INFINITY),
    ] {
        close(wright_bessel(a, b, x), desired, 1e-11, 0.0, "overflow");
    }
}
