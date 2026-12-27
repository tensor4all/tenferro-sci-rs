//! `tklmbda`, `nrdtrimn`, `nrdtrisd` (#98): accuracy at every reference input of
//! `scripts/gen_tukey_normal_reference.py` (mpmath, two precisions), SciPy 1.16.3 parity
//! separately, SciPy's own tests of these names, and the conventions at the edges.
//!
//! Tolerances, derived before the values were compared (`ε = 2^-52`, `u = 5e-324`):
//!
//! * `tklmbda`: `8 ε (1 + κ) p + 4 u`, `p` the smaller tail, plus `ε` for a value above 1/2.
//!   `κ` is the condition number of the equation the code solves: `abs(x / (p Q'(p)))`, or
//!   next to the end of the support (`lmbda > 0`, `lmbda abs(x) > 1/2`) that of `p` in
//!   `1 - lmbda abs(x)`, which the code forms with one rounding.
//! * `nrdtrimn`: absolute, `ε (8 std abs(z) + abs(mean)) + 2 u`, `z = Φ^-1(p)`: Cephes states
//!   a peak relative error of `7.2e-16` (3.3 ε) for `ndtri`, and `x - std z` rounds once.
//! * `nrdtrisd`: `8 ε abs(std) + 2 u`.
// Reference values are written with more digits than `f64` holds.
#![allow(clippy::excessive_precision)]
use tsci_specials::{nrdtrimn, nrdtrisd, tklmbda};

const EPS: f64 = f64::EPSILON;
const TINY: f64 = 5e-324;

#[derive(Clone)]
struct Row {
    name: &'static str,
    args: Vec<f64>,
    value: f64,
    small: f64,
    kappa: f64,
    scipy: f64,
}

fn rows() -> Vec<Row> {
    let rows: Vec<Row> = include_str!("data/tukey_normal.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let c: Vec<&str> = line.split(',').collect();
            assert_eq!(c.len(), 8, "{line}");
            let num = |s: &str| s.parse::<f64>().unwrap_or_else(|_| panic!("{s} in {line}"));
            Row {
                name: c[0],
                args: c[1..4]
                    .iter()
                    .filter(|s| !s.is_empty())
                    .map(|s| num(s))
                    .collect(),
                value: num(c[4]),
                small: num(c[5]),
                kappa: num(c[6]),
                scipy: num(c[7]),
            }
        })
        .collect();
    for (name, n) in [("tklmbda", 1491), ("nrdtrimn", 376), ("nrdtrisd", 340)] {
        let found = rows.iter().filter(|r| r.name == name).count();
        assert_eq!(found, n, "{name}");
    }
    rows
}

fn eval(name: &str, a: &[f64]) -> f64 {
    match name {
        "tklmbda" => tklmbda(a[0], a[1]),
        "nrdtrimn" => nrdtrimn(a[0], a[1], a[2]),
        _ => nrdtrisd(a[0], a[1], a[2]),
    }
}

/// The documented bound, absolute.
fn bound(r: &Row) -> f64 {
    match r.name {
        "tklmbda" => {
            let above = if r.value > 0.5 { EPS } else { 0.0 };
            8.0 * EPS * (1.0 + r.kappa) * r.small + above + 4.0 * TINY
        }
        "nrdtrimn" => EPS * (8.0 * r.small) + EPS * r.value.abs() + 2.0 * TINY,
        _ => 8.0 * EPS * r.value.abs() + 2.0 * TINY,
    }
}

/// The error as a fraction of the bound; 0 for the same non-finite value and infinite for
/// any other disagreement about NaN or infinity.
fn fraction(got: f64, want: f64, limit: f64) -> f64 {
    if !want.is_finite() || !got.is_finite() {
        return if got == want || (got.is_nan() && want.is_nan()) {
            0.0
        } else {
            f64::INFINITY
        };
    }
    (got - want).abs() / limit
}

#[test]
fn matches_mpmath() {
    let mut failures = Vec::new();
    for name in ["tklmbda", "nrdtrimn", "nrdtrisd"] {
        let mut worst = (0.0, Vec::new());
        let mut loose = 0;
        for r in rows().iter().filter(|r| r.name == name) {
            let got = eval(name, &r.args);
            let limit = bound(r);
            let f = fraction(got, r.value, limit);
            if f > 1.0 {
                failures.push(format!(
                    "{name}{:?} = {got:e}, expected {:e} (kappa {:e}): {f:.3e} of bound",
                    r.args, r.value, r.kappa
                ));
            }
            if f >= worst.0 {
                worst = (f, r.args.clone());
            }
            let size = r.value.abs();
            if size >= f64::MIN_POSITIVE && size.is_finite() && limit > 1e-6 * size {
                loose += 1;
                // Only the mean can cancel; there the backward error in x stays small.
                assert_eq!(name, "nrdtrimn", "{:?}", r.args);
                let x = r.args[2];
                let backward = (got - r.value).abs() / (r.small + x.abs());
                assert!(backward <= 8.0 * EPS, "{:?}: {backward:e}", r.args);
            }
        }
        println!(
            "{name}: worst {:.3} of bound at {:?}; {loose} rows with a bound above 1e-6",
            worst.0, worst.1
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Negative controls: a few times the bound, the other tail and swapped arguments are
/// rejected.
#[test]
fn comparison_rejects_wrong_values() {
    let all = rows();
    let mut swapped_tail = 0;
    let mut swapped_args = 0;
    for r in &all {
        let limit = bound(r);
        if !r.value.is_finite() || r.value.abs() < 1e-290 || limit > 1e-6 * r.value.abs() {
            continue;
        }
        assert!(fraction(r.value, r.value, limit) == 0.0);
        assert!(
            fraction(r.value + 4.0 * limit, r.value, limit) > 1.0,
            "{:?}",
            r.args
        );
        assert!(fraction(f64::NAN, r.value, limit) > 1.0);
        assert!(fraction(f64::INFINITY, r.value, limit) > 1.0);
        if r.name == "tklmbda" && (r.value - 0.5).abs() > 1e-3 {
            assert!(fraction(1.0 - r.value, r.value, limit) > 1.0);
            swapped_tail += 1;
        }
        let mut args = r.args.clone();
        args.swap(0, 1);
        if fraction(eval(r.name, &args), r.value, limit) > 1.0 {
            swapped_args += 1;
        }
    }
    assert!(swapped_tail > 300, "{swapped_tail}");
    assert!(swapped_args > 600, "{swapped_args}");
}

/// SciPy 1.16.3 next to the recorded values. Its `tklmbda` is a bisection to an absolute
/// width of `1e-14` on `p^l - (1-p)^l`, and the logistic function for `abs(lmbda) < 1e-4`,
/// ignoring `lmbda`. The rows that differ by more fall under the rules named here;
/// `matches_mpmath` shows that ours are right there.
#[test]
fn matches_scipy() {
    let mut exceptions = [0_usize; 7];
    for r in rows() {
        let got = eval(r.name, &r.args);
        let same = (got.is_nan() && r.scipy.is_nan()) || got == r.scipy;
        if r.name == "tklmbda" {
            let l = r.args[1];
            // SciPy's subtraction of the two powers costs a few ε / abs(l).
            if same || (got - r.scipy).abs() <= 3e-14 + 4.0 * EPS / l.abs().max(1e-4) {
                continue;
            }
            if l.abs() < 1e-4 {
                // The logistic stand-in.
                exceptions[0] += 1;
            } else {
                // The powers overflow or underflow.
                let huge_x = l < 0.0 && r.args[0].abs() > 1e300;
                assert!(
                    l <= -1e10 || l >= 1e8 || huge_x,
                    "{:?}: {got:e} {:e}",
                    r.args,
                    r.scipy
                );
                exceptions[1] += 1;
            }
        } else {
            if same || got.is_finite() && (got - r.scipy).abs() <= 1e-12 * (r.small + got.abs()) {
                continue;
            }
            let p = if r.name == "nrdtrimn" {
                r.args[0]
            } else {
                r.args[1]
            };
            if r.name == "nrdtrisd" && (r.args[2] - r.args[0]).is_infinite() {
                // x - mn overflows before the division.
                exceptions[5] += 1;
            } else if p < f64::MIN_POSITIVE {
                // CDFLIB's quantile of a subnormal p.
                exceptions[2] += 1;
            } else if r.name == "nrdtrisd" && r.scipy <= 0.0 && p != 0.5 {
                // A negative or zero std where there is none.
                assert!(got.is_nan(), "{:?}: {got:e}", r.args);
                exceptions[3] += 1;
            } else if (p - 0.5).abs() < 1e-3 && (p != 0.5 || r.name == "nrdtrimn") {
                // CDFLIB's quantile has absolute accuracy only next to p = 1/2.
                let close = if r.name == "nrdtrimn" {
                    (got - r.scipy).abs() <= 1e-15 * (r.args[1] + got.abs())
                } else {
                    // Closer than 1e-12 to 1/2, CDFLIB's quantile has no correct digit.
                    (got / r.scipy - 1.0).abs() < 1e-5 || (p - 0.5).abs() < 1e-12
                };
                assert!(close, "{:?}: {got:e} {:e}", r.args, r.scipy);
                exceptions[6] += 1;
            } else {
                // The junk quantile at p = 1/2.
                assert!(
                    r.name == "nrdtrisd" && p == 0.5,
                    "{:?}: {got:e} {:e}",
                    r.args,
                    r.scipy
                );
                exceptions[4] += 1;
            }
        }
    }
    println!("rows where SciPy differs, by rule: {exceptions:?}");
    assert_eq!(exceptions, [55, 116, 40, 147, 10, 30, 31]);
}

/// The defects of SciPy 1.16.3 recorded in `docs/upstream-issues.md`, with mpmath values.
#[test]
fn scipy_defects() {
    let close = |got: f64, want: f64| assert!((got / want - 1.0).abs() < 1e-12, "{got:e} {want:e}");
    // SciPy: 7.105427357601002e-15.
    close(tklmbda(-1e300, -1.0), 1e-300);
    // SciPy: 0.9999999999999929; the limit and the value at every huge negative lmbda.
    assert_eq!(tklmbda(1.0, f64::NEG_INFINITY), 0.5);
    assert_eq!(tklmbda(1.0, -1e300), 0.5);
    // SciPy: 0; the median.
    assert_eq!(tklmbda(0.0, f64::INFINITY), 0.5);
    // The double next to 1/3 lies inside the support [-1/3, 1/3]; SciPy returns 0.
    close(tklmbda(-1.0 / 3.0, 3.0), 1.850_371_707_708_594e-17);
    // SciPy: 0.9999999290217332.
    assert_eq!(tklmbda(50.0, -1e10), 0.5);
    // SciPy: 38.46697905909965.
    close(nrdtrimn(5e-324, 1.0, 0.0), 38.467_405_617_144_34);
    // SciPy: 1.374269579910403e16.
    close(
        nrdtrisd(0.0, 0.499_999_999_999_999_94, -1.0),
        7.186_705_221_432_912e15,
    );
    // SciPy: inf.
    close(nrdtrisd(1e308, 1e-300, -1e308), 5.398_533_757_784_644e306);
    // SciPy: -1.5064802559157704e16 and a negative number.
    assert_eq!(nrdtrisd(1.0, 0.5, 0.0), f64::INFINITY);
    assert!(nrdtrisd(0.0, 0.025, 1.0).is_nan());
}

/// SciPy's `test_basic.py` (`test_tklmbda`, `test_nrdtrimn`, `test_nrdtrisd`) and
/// `test_cdflib.py` (`test_tklmbda_lmbda1`, the zero-shape and quantile round trips).
/// SciPy asserts `nrdtrisd(0.5, 0.5, 0.5) == 0`, from its nonzero quantile at 1/2; every
/// `std` solves that case, so it is NaN here.
#[test]
fn scipy_own_tests() {
    assert!((tklmbda(1.0, 1.0) - 1.0).abs() < 1e-7);
    assert!((nrdtrimn(0.5, 1.0, 1.0) - 1.0).abs() < 1e-7);
    assert!(nrdtrisd(0.5, 0.5, 0.5).is_nan());
    for l in [0.5, 1.0, 8.0] {
        assert_eq!(tklmbda(-1.0 / l, l), 0.0);
        assert_eq!(tklmbda(1.0 / l, l), 1.0);
    }
    for x in [
        -1e300_f64, -700.0, -30.0, -1.0, 0.0, 1e-10, 2.0, 50.0, 1e300,
    ] {
        let want = 1.0 / ((-x).exp() + 1.0);
        assert!((tklmbda(x, 0.0) - want).abs() <= 1e-15 * want, "{x}");
    }
    // Quantile round trips for negative and positive shapes (SciPy xfails the latter).
    for l in [-25.0, -5.0, -1.0, -0.1, 0.1, 1.0, 5.0, 100.0] {
        for p in [1e-6, 0.1, 0.4, 0.6, 0.9, 1.0 - 1e-6] {
            let x = (f64::powf(p, l) - f64::powf(1.0 - p, l)) / l;
            // For a large positive l the outer quantiles round to the end of the support.
            if l < 5.0 || (0.05..0.95).contains(&p) {
                assert!((tklmbda(x, l) - p).abs() <= 1e-9, "{p} {l}");
            }
        }
    }
    // test_cdflib's mpmath round trips of nrdtrimn and nrdtrisd (rtol 1e-5).
    for (p, std, x) in [(0.1, 3.0, -1e10), (0.9, 0.2, 5.0), (1e-10, 1e5, 1e10)] {
        let mean = nrdtrimn(p, std, x);
        assert!(
            (nrdtrisd(mean, p, x) / std - 1.0).abs() < 1e-5,
            "{p} {std} {x}"
        );
    }
}

/// `(1-p)^lmbda` next to the subnormals, where the comparison is made in logarithms.
#[test]
fn large_lmbda_subnormal_x() {
    let got = tklmbda(-5e-324, 1e8);
    assert!(
        (got / 7.260_167_556_630_252e-6 - 1.0).abs() < 1e-13,
        "{got:e}"
    );
}

/// `p^lmbda` beyond `f64::MAX` at a finite `p^lmbda / abs(lmbda)`: the review's values, to
/// their documented bound `8 ε (1 + 1 / abs(lmbda))`.
#[test]
fn huge_x_where_the_power_overflows() {
    for (x, l, want) in [
        (-1.5e308, -2.0, 5.773_502_691_896_257_65e-155),
        (-1.5e308, -1.5, 2.703_200_886_921_511_13e-206),
        (-1.7e308, -1.1, 5.660_714_697_251_666_06e-281),
        (-1e308, -3.0, 1.493_801_582_185_721_46e-103),
        (-2e307, -10.0, 1.478_757_636_628_313_78e-31),
    ] {
        let got = tklmbda(x, l);
        let bound = 8.0 * EPS * (1.0 - 1.0 / l);
        assert!((got / want - 1.0).abs() <= bound, "{x:e} {l}: {got:e}");
    }
}

#[test]
fn edges() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for (x, l) in [(nan, 1.0), (1.0, nan), (0.0, nan), (inf, nan)] {
        assert!(tklmbda(x, l).is_nan(), "{x} {l}");
    }
    for l in [-inf, -2.0, -0.0, 0.0, 0.5, 1e308, inf] {
        assert_eq!(tklmbda(-inf, l), 0.0, "{l}");
        assert_eq!(tklmbda(inf, l), 1.0, "{l}");
        assert_eq!(tklmbda(0.0, l), 0.5, "{l}");
        assert_eq!(tklmbda(-0.0, l), 0.5, "{l}");
    }
    assert_eq!(tklmbda(-1e-300, inf), 0.0);
    assert_eq!(tklmbda(1e-300, inf), 1.0);
    assert_eq!(tklmbda(-3.0, -inf), 0.5);
    // Monotone in x across the change of equation at lmbda abs(x) = 1/2 and at its ends.
    for l in [-3.0, -0.5, -1e-9, 1e-9, 0.3, 1.0, 2.0, 7.0, 1e4] {
        let end = if l > 0.0 { 1.0 / l } else { 40.0 };
        let mut last = tklmbda(-end * 1.01, l);
        for i in -1000..=1000 {
            let got = tklmbda(end * f64::from(i) / 1000.0, l);
            assert!(got >= last && (0.0..=1.0).contains(&got), "{l} {i}");
            last = got;
        }
    }

    assert_eq!(nrdtrimn(0.0, 1.0, 3.0), inf);
    assert_eq!(nrdtrimn(1.0, 1.0, 3.0), -inf);
    assert_eq!(nrdtrimn(0.5, inf, 3.0), 3.0);
    assert_eq!(nrdtrimn(0.3, inf, 3.0), inf);
    assert_eq!(nrdtrimn(0.7, inf, 3.0), -inf);
    assert_eq!(nrdtrimn(0.3, 1.0, -inf), -inf);
    for (p, std, x) in [
        (nan, 1.0, 1.0),
        (0.3, nan, 1.0),
        (0.3, 1.0, nan),
        (-0.1, 1.0, 1.0),
        (1.1, 1.0, 1.0),
        (0.3, 0.0, 1.0),
        (0.3, -1.0, 1.0),
        (0.0, 1.0, -inf),
    ] {
        assert!(nrdtrimn(p, std, x).is_nan(), "{p} {std} {x}");
    }

    // p = 0 and 1: std = +0 where the sign allows it.
    assert_eq!(nrdtrisd(1.0, 0.0, 0.0).to_bits(), 0);
    assert_eq!(nrdtrisd(0.0, 1.0, 1.0).to_bits(), 0);
    assert_eq!(nrdtrisd(0.0, 0.5, 1.0), inf);
    assert_eq!(nrdtrisd(1.0, 0.5, 0.0), inf);
    assert_eq!(nrdtrisd(0.0, 0.7, inf), inf);
    assert_eq!(nrdtrisd(inf, 0.3, 0.0), inf);
    for (mn, p, x) in [
        (nan, 0.3, 1.0),
        (0.0, nan, 1.0),
        (0.0, 0.3, nan),
        (0.0, -0.1, 1.0),
        (0.0, 1.1, 1.0),
        (inf, 0.3, inf),
        (1.0, 0.5, 1.0),
        (1.0, 0.3, 1.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, -1.0),
        (0.0, 0.7, -inf),
        (0.0, 1.0, inf),
    ] {
        assert!(nrdtrisd(mn, p, x).is_nan(), "{mn} {p} {x}");
    }
}
