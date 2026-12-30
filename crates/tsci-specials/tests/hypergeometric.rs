//! `hyp2f1`, `hyp1f1`, `hyperu` and `hyp0f1` against mpmath (`tests/data/hyp2f1.csv`, `hyp1f1.csv`,
//! `hyperu.csv`, `hyp0f1.csv`, written by `scripts/gen_specials_reference.py hyp`) and SciPy's
//! non-finite and zero results (`tests/data/hypergeometric_special_values.csv`).
//!
//! Every row carries the arguments as double-double pairs, the mpmath value, and `scale = |f| +
//! Σ |p ∂f/∂p|` (the generator evaluates the derivatives at 500 bits, skipping arguments that are
//! exact integers). A row with `lo == 0` in every argument is also an `f64` row and carries SciPy's
//! value. **The tolerance is a priori**: `C 2^-104 scale` for `Df64` with `C = 256`
//! (`common_hyp::CONSTANT_DF64`) and `C 2^-52 scale` for `f64` with `C = 64` (`CONSTANT`), plus the
//! recurrence term `m |f|` of both, or the documented tolerance of a region defined by a
//! predicate on the arguments (`f64_region`, the SciPy mapping table of `lib.rs`). No row is
//! skipped and no row has its own tolerance; the `kind` column of the CSV is not read.
//!
//! * `f64_matches_mpmath`, `df64_matches_mpmath` (feature `xprec`): the mathematical check.
//! * `f64_matches_scipy`: parity with SciPy 1.16.3 where xsf and SciPy agree.
//! * `special_values_*`: non-finite and zero results, for both types.
//! * `comparator_*`: the comparison rejects deliberately wrong results.

#[path = "common_hyp/mod.rs"]
mod common_hyp;
#[cfg(feature = "xprec")]
#[path = "common_hyp/counted.rs"]
mod counted;

#[cfg(feature = "xprec")]
use counted::{count, Counted};
use tsci_specials::Real;
#[cfg(feature = "xprec")]
use xprec::Df64;

/// Shifted contiguous-relation terms can leave the f64 range even when the result is normal.
/// References: mpmath 1.3.0, 500-bit precision, evaluated at the exact binary f64 inputs.
/// Regenerate with `python3 tests/data/gen_hyp2f1_intermediate_range.py` from the crate.
#[test]
#[allow(clippy::excessive_precision)] // Retain the supplied mpmath reference digits.
fn hyp2f1_small_c_intermediate_range() {
    let cases = [
        (20.0, 20.0, 1e-300, -1e16, 1.9999999999999159e-19),
        (250.0, 250.0, 1e-200, -20.0, -3.8528700138418432e-130),
        (300.0, 300.0, 1e-250, -10.0, 4.7772430924242495e-62),
        (
            1e-100,
            20.0,
            0.1,
            1.0 - f64::EPSILON,
            2.2661230753635862e212,
        ),
        (1e-300, 160.0, 0.2, 0.99, 6.6416073159033464e19),
        (1e-100, 350.0, 0.1, 0.9, 4.2519851501573981e250),
    ];
    for (a, b, c, x, expected) in cases {
        for (a, b) in [(a, b), (b, a)] {
            let actual = tsci_specials::hyp2f1::<f64>(a, b, c, x);
            let relative_error = ((actual - expected) / expected).abs();
            println!("hyp2f1({a}, {b}, {c:e}, {x}) = {actual:.17e}; reference={expected:.17e}; rel={relative_error:.3e}");
            assert!(
                actual.is_finite(),
                "nonfinite result for ({a}, {b}, {c}, {x})"
            );
            assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
            assert!(relative_error <= 1e-11, "relative error {relative_error:e}");
        }
    }
}

/// The constant `C` of the a priori bound `C ε scale`.
const CONSTANT: f64 = 64.0;

/// One reference row.
#[derive(Debug, Clone)]
struct Row {
    args: Vec<(f64, f64)>,
    reference: (f64, f64),
    /// `scale` as written (it can exceed the range of `f64`: [`Row::scaled`]).
    scale: &'static str,
    scipy: Option<f64>,
    line: usize,
}

impl Row {
    /// The `hi` parts of the arguments.
    fn hi(&self) -> Vec<f64> {
        self.args.iter().map(|&(h, _)| h).collect()
    }

    /// `factor * scale` (`factor` such as `2^-52`), without passing through `scale` as a double,
    /// which overflows for `hyp1f1(1.5, 1.5, 709.78)` (`scale = 1.27e311`).
    fn scaled(&self, factor: f64) -> f64 {
        scaled_num(self.scale, factor)
    }

    /// Whether every argument is a double (`lo == 0`).
    fn is_f64(&self) -> bool {
        self.args.iter().all(|&(_, lo)| lo == 0.0)
    }
}

/// `factor * s` for the decimal `s`, with the decimal exponent applied last and in two halves.
fn scaled_num(s: &str, factor: f64) -> f64 {
    let s = s.trim();
    match s.split_once(['e', 'E']) {
        Some((m, e)) => {
            // An exponent beyond `i32` (an overflowing reference): the scale is infinite. A finite
            // reference then fails on its non-finite tolerance (`compare`).
            let digits = e.trim_start_matches('+');
            if digits.len() > 9 && digits.bytes().all(|c| c.is_ascii_digit()) {
                return f64::INFINITY;
            }
            let e: i32 = e
                .parse()
                .unwrap_or_else(|err| panic!("bad exponent {s:?}: {err}"));
            num(m) * factor * 10f64.powi(e / 2) * 10f64.powi(e - e / 2)
        }
        None => num(s) * factor,
    }
}

fn num(s: &str) -> f64 {
    s.trim()
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))
}

fn rows(name: &str) -> Vec<Row> {
    let (text, nargs): (&'static str, usize) = match name {
        "hyp2f1" => (include_str!("data/hyp2f1.csv"), 4),
        "hyp1f1" => (include_str!("data/hyp1f1.csv"), 3),
        "hyperu" => (include_str!("data/hyperu.csv"), 3),
        "hyp0f1" => (include_str!("data/hyp0f1.csv"), 2),
        _ => panic!("no data for {name}"),
    };
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            // kind, arguments (hi, lo), ref_hi, ref_lo, scale, scipy
            assert_eq!(f.len(), 1 + 2 * nargs + 4, "line {}: {l}", i + 1);
            Row {
                args: (0..nargs)
                    .map(|j| (num(f[1 + 2 * j]), num(f[2 + 2 * j])))
                    .collect(),
                reference: (num(f[1 + 2 * nargs]), num(f[2 + 2 * nargs])),
                scale: f[3 + 2 * nargs],
                scipy: (!f[4 + 2 * nargs].trim().is_empty()).then(|| num(f[4 + 2 * nargs])),
                line: i + 1,
            }
        })
        .collect()
}

fn eval<T: Real>(name: &str, a: &[T]) -> T {
    match name {
        "hyp2f1" => tsci_specials::hyp2f1(a[0], a[1], a[2], a[3]),
        "hyp1f1" => tsci_specials::hyp1f1(a[0], a[1], a[2]),
        "hyperu" => tsci_specials::hyperu(a[0], a[1], a[2]),
        "hyp0f1" => tsci_specials::hyp0f1(a[0], a[1]),
        _ => unreachable!("{name}"),
    }
}

/// Absolute tolerance of the `Df64` result (`common_hyp::df64_tolerance`).
#[cfg(feature = "xprec")]
fn df64_tol(name: &str, row: &Row) -> f64 {
    common_hyp::df64_tolerance(
        name,
        &row.hi(),
        row.reference.0,
        row.scaled(2.0_f64.powi(-104)),
    )
}

/// Absolute tolerance of the `f64` result: `C 2^-52 scale`, or the relative tolerance of a documented
/// region of xsf's own inaccuracy (`f64_region`) if that is larger.
fn f64_tol(name: &str, row: &Row) -> f64 {
    let m = recurrence_steps(name, &row.hi());
    let a =
        CONSTANT * (row.scaled(2.0_f64.powi(-52)) + 2.0_f64.powi(-52) * m * row.reference.0.abs());
    let r = f64_region(name, &row.hi()).map_or(0.0, |(_, rtol, on_scale)| {
        if on_scale {
            row.scaled(rtol)
        } else {
            rtol * row.reference.0.abs()
        }
    });
    a.max(r)
}

/// The regions of `f64` `hyp2f1` with a stated relative tolerance (xsf's kernel for
/// `max(|a|, |b|, |c|) <= 20`, the adaptive algorithms in `f64` above, both within it; `f64`
/// `hyp1f1` and `hyperu` have no such region; `hyp0f1` has the one of its logarithmic prefactor):
/// `(name of the region, relative tolerance)`, defined by predicates on the arguments. The same
/// regions and tolerances are in the SciPy mapping table of `lib.rs`.
fn f64_region(name: &str, a: &[f64]) -> Option<(&'static str, f64, bool)> {
    let dist = |d: f64| (d - d.round()).abs();
    match name {
        "hyp2f1" => {
            let (x, d1) = (a[3], dist(a[2] - a[0] - a[1]));
            if x > 0.5 && x < 1.0 && d1 > 0.0 && d1 < 0.05 {
                // The two terms of 15.3.6 have poles in `d1` that cancel: `2^-52 / d1`.
                Some((
                    "0.5<x<1, c-a-b near an integer",
                    (2.0_f64.powi(-52) / d1).min(1e-6),
                    false,
                ))
            } else if (x > 0.9 && x < 1.0) || x < -9.0 {
                // Pfaff's `x / (x - 1)` is above 0.9 for `x < -9`.
                Some(("0.9<x<1 or x<-9", 1e-12, false))
            } else {
                None
            }
        }
        _ => None,
    }
}

use common_hyp::recurrence_steps;

/// The comparison: `got` against the double-double `reference`, absolute tolerance `tol`.
///
/// Non-finite references must be matched exactly (the same infinity, or NaN); a finite reference
/// rejects an infinity or NaN. A reference below `1e-292` (a subnormal low word in double-double,
/// a subnormal in `f64`) is compared in units of the smallest subnormal and relatively at `f64`
/// precision: `4` units, `1e-15`, or the a priori tolerance `tol` (`f64` is that accurate down to
/// the subnormals only above `1e-292`). For a finite non-zero reference, a tolerance that is not a
/// finite non-negative number is an error of the harness and fails the row (`+inf` would accept any
/// finite value; an infinite reference makes the tolerance infinite but is matched exactly).
/// Returns the fraction of the tolerance used.
fn compare<T: Real>(got: T, reference: (f64, f64), tol: f64) -> Result<f64, String> {
    let r = T::from_dd(reference.0, reference.1);
    if !reference.0.is_finite() {
        let ok = (reference.0.is_nan() && got.is_nan()) || got == r;
        return if ok {
            Ok(0.0)
        } else {
            Err(format!("got {got:?}, reference {r:?}"))
        };
    }
    if !got.is_finite() {
        return Err(format!("got non-finite {got:?} for finite reference {r:?}"));
    }
    if reference.0 == 0.0 {
        return if got == T::zero() {
            Ok(0.0)
        } else {
            Err(format!("got {got:?}, reference 0"))
        };
    }
    if !(tol.is_finite() && tol >= 0.0) {
        return Err(format!("tolerance {tol:e} is not finite"));
    }
    let diff = (got - r).abs().approx_f64();
    if reference.0.abs() < 1e-292 {
        let units = diff / f64::from_bits(1);
        let rel = diff / reference.0.abs();
        return if units <= 4.0 || rel <= 1e-15 || diff <= tol {
            Ok((rel / 1e-15).min(diff / tol))
        } else {
            Err(format!("got {got:?}, reference {r:?} ({units} units)"))
        };
    }
    if diff <= tol {
        Ok(diff / tol)
    } else {
        Err(format!(
            "got {got:?}, reference {r:?}, error {diff:e} > tolerance {tol:e}"
        ))
    }
}

#[derive(Default)]
struct Report {
    lines: Vec<String>,
    worst: std::collections::BTreeMap<String, f64>,
}

impl Report {
    fn add(&mut self, key: String, row: &Row, name: &str, result: Result<f64, String>) {
        match result {
            Ok(e) => {
                let w = self.worst.entry(key).or_insert(0.0);
                if e > *w {
                    *w = e;
                }
            }
            Err(msg) => self
                .lines
                .push(format!("{name} line {} {:?}: {msg}", row.line, row.args)),
        }
    }

    fn print(&self, what: &str) {
        if std::env::var("HYP_REPORT").is_ok() {
            for (k, v) in &self.worst {
                println!("{what} worst fraction of tolerance {k}: {v:.3}");
            }
            for l in &self.lines {
                println!("{l}");
            }
        }
    }

    fn assert_empty(&self, what: &str) {
        self.print(what);
        assert!(
            self.lines.is_empty(),
            "{what}: {} failures\n{}",
            self.lines.len(),
            self.lines.join("\n")
        );
    }
}

const NAMES: [&str; 4] = ["hyp2f1", "hyp1f1", "hyperu", "hyp0f1"];

#[test]
fn f64_matches_mpmath() {
    let mut report = Report::default();
    let mut checked = 0;
    for name in NAMES {
        for row in rows(name) {
            if !row.is_f64() {
                continue; // not an f64 row: the arguments are not doubles
            }
            checked += 1;
            let got = eval::<f64>(name, &row.hi());
            let region = f64_region(name, &row.hi()).map_or("general", |(r, _, _)| r);
            report.add(
                format!("{name}/{region}"),
                &row,
                name,
                compare(got, row.reference, f64_tol(name, &row)),
            );
        }
    }
    assert!(checked > 0, "no row selected");
    report.assert_empty("f64 against mpmath");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath() {
    let mut report = Report::default();
    let mut checked = 0;
    for name in NAMES {
        for row in rows(name) {
            checked += 1;
            let a: Vec<Df64> = row.args.iter().map(|&(h, l)| Df64::from_dd(h, l)).collect();
            let got = eval::<Df64>(name, &a);
            report.add(
                name.to_string(),
                &row,
                name,
                compare(got, row.reference, df64_tol(name, &row)),
            );
        }
    }
    assert!(checked > 0, "no row selected");
    report.assert_empty("Df64 against mpmath");
}

/// The comparator rejects deliberately wrong results (audit guide).
#[test]
fn comparator_rejects_wrong_results() {
    // A finite reference rejects infinity and NaN; an infinite reference rejects a finite value.
    assert!(compare(f64::INFINITY, (1.0, 0.0), 1e-3).is_err());
    assert!(compare(f64::NAN, (1.0, 0.0), 1e-3).is_err());
    assert!(compare(1e300, (f64::INFINITY, 0.0), 1e-3).is_err());
    assert!(compare(f64::NEG_INFINITY, (f64::INFINITY, 0.0), 1e-3).is_err());
    assert!(compare(f64::NAN, (f64::NAN, 0.0), 1e-3).is_ok());
    // A subnormal reference rejects zero, the wrong sign and a result a few units away.
    let tiny = f64::from_bits(0x19e0f);
    assert!(compare(0.0, (tiny, 0.0), 0.0).is_err());
    assert!(compare(-tiny, (tiny, 0.0), 0.0).is_err());
    assert!(compare(f64::from_bits(0x19e0f + 5), (tiny, 0.0), 0.0).is_err());
    assert!(compare(f64::from_bits(0x19e0f + 3), (tiny, 0.0), 0.0).is_ok());
    // A zero reference rejects a nonzero result.
    assert!(compare(1e-300, (0.0, 0.0), 1e-3).is_err());
    // A non-finite tolerance (an overflowing `scale`) rejects even the right value.
    assert!(compare(1.0, (1.0, 0.0), f64::INFINITY).is_err());
    assert!(compare(1.0, (1.0, 0.0), f64::NAN).is_err());
    // An infinite reference is matched exactly, whatever its (infinite) tolerance.
    assert!(compare(f64::INFINITY, (f64::INFINITY, 0.0), f64::INFINITY).is_ok());
    assert!(compare(1e308, (f64::INFINITY, 0.0), f64::INFINITY).is_err());
    // A scale beyond the range of f64 gives a finite tolerance.
    let t = scaled_num("1.268000e+311", 2.0_f64.powi(-52));
    assert!(t.is_finite() && (t / (1.268 * 2.0_f64.powi(-52) * 1e300 * 1e11) - 1.0).abs() < 1e-12);
    // The relative tolerance is enforced.
    assert!(compare(1.0 + 2e-3, (1.0, 0.0), 1e-3).is_err());
    assert!(compare(1.0 + 5e-4, (1.0, 0.0), 1e-3).is_ok());
}

/// Each data file has the rows the generator writes (a truncated file would be a silent gap).
#[test]
fn data_files_are_complete() {
    for (name, min) in [
        ("hyp2f1", 450),
        ("hyp1f1", 250),
        ("hyperu", 400),
        ("hyp0f1", 1000),
    ] {
        let n = rows(name).len();
        assert!(n >= min, "{name}: {n} rows, expected at least {min}");
    }
}

// ------------------------------------------------------------------ special values

fn special_values() -> Vec<(String, Vec<f64>, f64, f64)> {
    include_str!("data/hypergeometric_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 7, "special value row {l:?}");
            let name = f[0].to_string();
            let n = match name.as_str() {
                "hyp2f1" => 4,
                "hyp0f1" => 2,
                _ => 3,
            };
            assert!(
                name == "hyp2f1" || f[3].trim().is_empty(),
                "{name} has no argument c: {l:?}"
            );
            assert!(
                name != "hyp0f1" || f[2].trim().is_empty(),
                "hyp0f1 has no argument b: {l:?}"
            );
            // Layout: function,a,b,c,x,expected,scipy (c empty for hyp1f1 and hyperu; hyp0f1(v, x)
            // has `v` in the column of `a` and leaves b and c empty).
            let args: Vec<f64> = match name.as_str() {
                "hyp2f1" => f[1..5].iter().map(|s| num(s)).collect(),
                "hyp0f1" => vec![num(f[1]), num(f[4])],
                _ => vec![num(f[1]), num(f[2]), num(f[4])],
            };
            assert_eq!(args.len(), n);
            (name, args, num(f[5]), num(f[6]))
        })
        .collect()
}

/// `got` has the value of `expected` (NaN matches NaN, zeros keep their sign); a zero is matched in
/// full, the low word of a double-double included (other finite values are `f64` values, and a
/// double-double may correctly carry a low word: `U(1, 1, 1e300)`).
fn same<T: Real>(got: T, expected: f64) -> bool {
    let g = got.approx_f64();
    if expected.is_nan() {
        return got.is_nan();
    }
    g == expected
        && g.is_sign_negative() == expected.is_sign_negative()
        && (expected != 0.0 || got == T::zero())
}

fn special_values_for<T: Real>() {
    let rows = special_values();
    let mut bad = vec![];
    assert!(rows.len() > 40, "{} special-value rows", rows.len());
    let mut checked = 0;
    for (name, args, expected, _scipy) in rows {
        checked += 1;
        let a: Vec<T> = args.iter().map(|&v| T::from_dd(v, 0.0)).collect();
        let got = eval::<T>(&name, &a);
        if !same(got, expected) {
            bad.push(format!(
                "{name}{args:?}: got {got:?}, expected {expected:e}"
            ));
        }
    }
    assert!(checked > 0, "no special value selected");
    assert!(
        bad.is_empty(),
        "{} special values differ:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn special_values_f64() {
    special_values_for::<f64>();
}

#[cfg(feature = "xprec")]
#[test]
fn special_values_df64() {
    special_values_for::<Df64>();
}

/// Overflowing values where this crate returns the limit and xsf does not (`HYP_LIMITS` in the
/// generator, each sign and overflow checked against mpmath): `2F1` with `c` just below 0 is `a b x /
/// c` and beyond (xsf's pole within `1e-13` of 0 gives `+inf`), and `M` for `x = 1e150` and `1e300`
/// grows like `e^x` (SciPy 1.16.3 is not evaluated there: it did not return within 60 s).
const LIMITS: &[(&str, &[f64])] = &[
    ("hyp2f1", &[0.25, 0.75, -5e-324, 0.5]),
    ("hyp1f1", &[0.25, 2.5, 1e150]),
    ("hyp1f1", &[0.25, 2.5, 1e300]),
    ("hyp1f1", &[-0.25, 2.5, 1e150]),
    // The review of PR #115: `-inf` past the overflow of `h(0)` (xsf: `+inf`), and an underflow to
    // `+0` checked by Pfaff's transformation (DLMF 15.8.7's prefactor overflowed to `+inf`).
    ("hyp2f1", &[1000.0, 1000.0, -1e-305, 0.95]),
    ("hyp2f1", &[2000.5, 1501.5, 1.5, -1e6]),
    // hyp0f1: values below the range of `f64` (xsf: NaN where `Gamma(v)` overflows; the sign is that
    // of mpmath's value) and one above it (`v = -3000.5`).
    ("hyp0f1", &[1000.0, -1e6]),
    ("hyp0f1", &[500.0, -1e6]),
    ("hyp0f1", &[-3000.5, -1e7]),
];

/// Where xsf's value is SciPy 1.16.3's value, the `expected` column equals the `scipy` column; the
/// rows where they differ are the ones xsf changed after SciPy 1.16.3 (hyperu at `x = 0`, gh-542),
/// poles and infinite arguments, and the [`LIMITS`].
#[test]
fn special_values_scipy_differences_are_the_known_ones() {
    for (name, args, expected, scipy) in special_values() {
        let same_value = (expected.is_nan() && scipy.is_nan()) || expected == scipy;
        if !same_value {
            // hyperu at x = 0 (gh-542), or a pole / an infinite argument (XSF_HYP_OVERRIDES in the generator).
            let at_zero = name == "hyperu" && args[2] == 0.0 && args[1] > 1.0;
            // A pole is in a parameter (`a`, `b`, `c`), not in `x`, the last argument.
            let params = &args[..args.len() - 1];
            let pole_or_inf = args.iter().any(|v| v.is_infinite())
                || params.iter().any(|v| *v == v.trunc() && *v <= 0.0);
            let limit = LIMITS.iter().any(|(n, a)| {
                *n == name
                    && a.len() == args.len()
                    && a.iter().zip(&args).all(|(p, q)| p.to_bits() == q.to_bits())
            });
            assert!(at_zero || pole_or_inf || limit, "{name}{args:?}");
        }
    }
}

/// The xsf revision the SciPy values of the data files come from (SciPy 1.16.3 bundles xsf at this
/// revision, and the `f64` kernels are ports of it).
const XSF_REVISION: &str = "31177fd9a458539cf05c04d215341245d0245e53";

/// Inputs where SciPy 1.16.3 (xsf `XSF_REVISION`) differs from the `f64` kernel of this crate by more
/// than 1e-9 relative, with the reason. Keyed by the function and the bits of the arguments; they
/// qualify only the SciPy parity check, never the mpmath assertion (`f64_matches_mpmath` holds every
/// row to the mathematical value). Each is a reproducer in `docs/upstream-issues.md` or an
/// inaccuracy region of the mapping table.
const SCIPY_DIFFERS: &[(&str, &[f64], &str)] = &[
    (
        "hyp0f1",
        &[-5e-324, 3.0],
        "xsf gives NaN next to the pole v = 0, the value is infinite",
    ),
    (
        "hyp0f1",
        &[5e-324, 3.0],
        "xsf gives NaN next to the pole v = 0, the value is infinite",
    ),
    (
        "hyp0f1",
        &[-1e-323, 3.0],
        "xsf gives NaN next to the pole v = 0, the value is infinite",
    ),
    (
        "hyp0f1",
        &[1e-323, 3.0],
        "xsf gives NaN next to the pole v = 0, the value is infinite",
    ),
    (
        "hyp0f1",
        &[5e-324, 0.5],
        "xsf gives NaN next to the pole v = 0, the value is infinite",
    ),
    (
        "hyp0f1",
        &[-5e-324, 0.5],
        "xsf gives NaN next to the pole v = 0, the value is infinite",
    ),
    (
        "hyp0f1",
        &[-2300.5, 1.5e6],
        "xsf loses the dominant I part (6.6e-254 for -3e994)",
    ),
    (
        "hyp0f1",
        &[1000.0, -1e6],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp0f1",
        &[-500.5, -1e6],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp0f1",
        &[-1000.5, -1e6],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[-30.5, -5.5, 40.5, -1.25],
        "xsf is wrong by 48% here (3.85e-3 for 2.60e-3)",
    ),
    (
        "hyp1f1",
        &[2.5, 1.5, -1e300],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, -0.249, 0.9999999999999999],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, -0.24999999906867743, 0.9999999999999999],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.749, 0.9999999999999999],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.7499999990686774, 0.999],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.7499999990686774, 0.9999999999990905],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.7499999990686774, 0.9999999999999999],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.75, 0.9999999999999999],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.7500000009313226, 0.999],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.7500000009313226, 0.9999999999990905],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.7500000009313226, 0.9999999999999999],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.3125, 0.4375, 0.751, 0.9999999999999999],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.5, 0.75, 1.25, 0.9999999999999999],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.7, 1.3, -1e-300, 0.3],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[0.7, 1.3, 1e-300, 0.3],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[100.5, 50.25, 200.75, 0.99],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyp2f1",
        &[2.0, 2.0, 3.5, -1e100],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[-0.5, 0.0, 0.01],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[-0.5, 0.0, 0.7],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[-0.5, 0.0, 3.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[-0.9999999999999999, 0.5, 200.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[-1e-17, 0.5, 100.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[-1e-20, 15.0, 0.1],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[-60.0, 1.5, 3.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[-60.0, 1.5, 50.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[0.1, 3.7, 25.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.25, 0.0, 0.01],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.25, 0.0, 0.7],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.25, 0.0, 3.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.5, 0.0, 0.01],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.5, 0.0, 0.7],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.5, 0.0, 3.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, -0.999, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, -0.999999, 0.3],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[0.75, -1.000001, 0.3],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[0.75, -1e-13, 3.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[0.75, -1e-6, 0.3],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[0.75, -1e-6, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, -9.313225746154785e-10, 0.3],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, -9.313225746154785e-10, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 0.001, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 0.999999, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 0.9999999990686774, 0.3],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 0.9999999990686774, 2.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[0.75, 1.0000000009313226, 0.3],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 1.0000000009313226, 2.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[0.75, 1.000001, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 1.9999999990686774, 0.3],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 1.9999999990686774, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 1e-6, 0.3],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[0.75, 1e-6, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 2.0000000009313226, 0.3],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 2.0000000009313226, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 9.313225746154785e-10, 0.3],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[0.75, 9.313225746154785e-10, 2.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[1.25, -0.75, 10.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[1.25, -0.75, 25.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[1.5, 0.0, 0.01],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[1.5, 0.0, 0.7],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[1.5, 0.0, 3.0],
        "xsf inaccurate here (relative error 1e-9 to 1e-6)",
    ),
    (
        "hyperu",
        &[1.5, 12.0, 0.01],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[1e-15, 0.5, 50.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[1e-17, 0.5, 100.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[1e-20, 10.0, 0.01],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[1e-40, 20.0, 0.002],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[2.5, -1e-12, 15.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    (
        "hyperu",
        &[2.5, 1e-12, 15.0],
        "xsf returns inf, NaN or a grossly wrong value here",
    ),
    // #158: the terminated sum at a pole of `c` is exactly 0, so the parity check cannot arbitrate
    // against mpmath; xsf's value is not the terminated sum (`docs/upstream-issues.md`).
    (
        "hyp2f1",
        &[-5.0, 1.0, -5.0, -1.0],
        "the terminated sum is 0; xsf returns 0.5 (#158)",
    ),
    (
        "hyp2f1",
        &[-9.0, -10.0, -10.0, 1.0],
        "the terminated sum (1 - x)^9 is 0; xsf returns NaN (#158)",
    ),
    (
        "hyp2f1",
        &[-12.0, -11.0, -12.0, 1.0],
        "the terminated sum (1 - x)^11 is 0; xsf returns 4.1e-14 (#158)",
    ),
];

fn scipy_differs(name: &str, a: &[f64]) -> bool {
    SCIPY_DIFFERS.iter().any(|(n, args, _)| {
        *n == name
            && args.len() == a.len()
            && args.iter().zip(a).all(|(x, y)| x.to_bits() == y.to_bits())
    })
}

/// SciPy 1.16.3 parity of the `f64` rows: the same value to 1e-9 relative, a listed difference, or a
/// row where SciPy is off the mpmath value by more than 1e-9 and this crate is 16 times closer, or
/// where SciPy is non-finite for a finite mpmath value and this crate is within 1e-9 of it.
#[test]
fn f64_matches_scipy() {
    let mut report = Report::default();
    let mut compared = 0;
    for name in NAMES {
        for row in rows(name) {
            let Some(s) = row.scipy else { continue };
            if scipy_differs(name, &row.hi()) {
                continue;
            }
            let got = eval::<f64>(name, &row.hi());
            compared += 1;
            // Against mpmath, where SciPy is the one off by more than 1e-9 or non-finite for a
            // finite value (xsf's `chgu` and `chgm`, and its `hyp2f1` for large parameters, are
            // replaced by the algorithms of `generic`, see the mapping table).
            let exact = row.reference.0 + row.reference.1;
            let err = |v: f64| ((v - exact) / exact).abs();
            let arbitrated = exact.is_finite() && exact != 0.0 && got.is_finite();
            let r = if got == s || (got.is_nan() && s.is_nan()) {
                Ok(0.0)
            } else if got.is_finite() && s.is_finite() {
                let rel = ((got - s) / s).abs();
                if rel <= 1e-9 {
                    Ok(rel / 1e-9)
                } else if arbitrated && err(s) > 1e-9 && err(got) < err(s) / 16.0 {
                    Ok(0.0)
                } else if name == "hyp0f1" && (got - s).abs() <= 2.0 * f64_tol(name, &row) {
                    // Both values are within the a priori bound of the exact one (`f64_matches_mpmath`
                    // asserts ours): next to a zero of `J_(v-1)` and at a huge phase `2 sqrt(-x)`,
                    // where the condition number is large, the two agree only to that bound.
                    Ok((got - s).abs() / (2.0 * f64_tol(name, &row)))
                } else {
                    Err(format!("got {got:e}, scipy {s:e}, relative {rel:e} > 1e-9"))
                }
            } else if arbitrated && !s.is_finite() && err(got) <= 1e-9 {
                Ok(0.0)
            } else {
                Err(format!("got {got:e}, scipy {s:e}"))
            };
            report.add(format!("{name}/scipy"), &row, name, r);
        }
    }
    assert!(compared > 500, "{compared} rows compared");
    report.assert_empty(&format!("f64 against SciPy (xsf {XSF_REVISION})"));
}

// ------------------------------------------------------------------ bounded work

/// Runs `f` with at most `limit` operations and names the call if it needs more.
#[cfg(feature = "xprec")]
fn bounded(limit: u64, call: std::fmt::Arguments, f: impl FnOnce() -> Counted<Df64>) {
    let run = std::panic::AssertUnwindSafe(|| count(limit, f));
    assert!(
        std::panic::catch_unwind(run).is_ok(),
        "{call} panicked or took more than {limit} operations"
    );
}

/// Extreme parameters take a bounded number of `Df64` operations. The most expensive call of this
/// grid, `hyperu(-1e5, 3000.5, 1e5)`, takes 6.2e7 of them, in the integration of the differential
/// equation; most calls take fewer than 2,000. The bound is on operations and not on the time, which
/// depends on the load of the machine (#369).
///
/// The `f64` kernels, to which some of these calls fall back, are not counted. Those of xsf have
/// unbounded loops for huge integer arguments (see `docs/upstream-issues.md`).
#[cfg(feature = "xprec")]
#[test]
fn df64_extreme_parameters_finish() {
    const LIMIT: u64 = 100_000_000;
    let big = [
        1e5, 1e9, 1e15, 1e300, -1e5, -1e9, -1e15, -1e300, 12345.0, -12345.5, 0.5, -0.5,
    ];
    let xs = [0.999999_f64, -0.999999, 0.5, -3.0, 1e5, -1e5, 1e-300];
    let d = |v: f64| Counted(Df64::from(v));
    for &a in &big {
        for &b in &[0.75, -2.0, 1e9, 3000.5] {
            for &x in &xs {
                bounded(LIMIT, format_args!("hyp1f1({a:e}, {b}, {x:e})"), || {
                    tsci_specials::hyp1f1(d(a), d(b), d(x))
                });
                // `hyperu` takes `|x|`: only the negative `x` whose `|x|` is not in the grid.
                if x > 0.0 || !xs.contains(&-x) {
                    let x = x.abs();
                    bounded(LIMIT, format_args!("hyperu({a:e}, {b}, {x:e})"), || {
                        tsci_specials::hyperu(d(a), d(b), d(x))
                    });
                }
                let x = x.min(1.0);
                bounded(
                    LIMIT,
                    format_args!("hyp2f1({a:e}, {b}, 1.5, {x:e})"),
                    || tsci_specials::hyp2f1(d(a), d(b), d(1.5), d(x)),
                );
                bounded(
                    LIMIT,
                    format_args!("hyp2f1(0.5, {a:e}, {b}, {x:e})"),
                    || tsci_specials::hyp2f1(d(0.5), d(a), d(b), d(x)),
                );
            }
        }
    }
}

/// The terminated sum at a pole of `c` (#158) runs at most 20,000 terms of 27 operations; a larger
/// degree takes the `f64` kernel (review of PR #185: `hyp2f1(-1e300, 1, -1e300, -1)` looped
/// `usize::MAX` times).
#[cfg(feature = "xprec")]
#[test]
fn df64_terminated_sum_at_a_pole_is_bounded() {
    const LIMIT: u64 = 1_000_000;
    let d = |v: f64| Counted(Df64::from(v));
    for m in [1e300, 1e15, 1e9, 20_001.0, 20_000.0] {
        for (b, x) in [(1.0, -1.0), (-m, 0.5), (0.25, 0.999999), (-0.5, -3.0)] {
            let call = format_args!("hyp2f1 with the parameters -{m:e}, {b:e}, -{m:e}, {x}");
            bounded(LIMIT, call, || {
                tsci_specials::hyp2f1(d(-m), d(b), d(-m), d(x))
            });
            bounded(LIMIT, call, || {
                tsci_specials::hyp2f1(d(b), d(-m), d(-m), d(x))
            });
        }
    }
}

/// `2F1(-m, b; c; x)` with `b = c + n`, `0 <= n < m`: Euler's transformation (DLMF 15.8.1) gives
/// `(1 - x)^(m - n)` times a polynomial of degree `n`, for `n = 0` exactly `(1 - x)^m`, and so for
/// `a` and `b` exchanged. The inputs are exact, so the value is exact, although a perturbation of `b`
/// alone moves it by up to `1e97` times its size (the a priori bound of the data rows allows that).
/// The review of PR #115 (round 1): the recurrence in the degree returned `-4.0e-19` for `0.2^50`.
fn polynomial_identities_for<T: Real>() {
    let t = |v: f64| T::from_dd(v, 0.0);
    let one = T::one();
    // (a, b, c, x, n): b - c = n (or a - c = n with a and b exchanged).
    let cases: [(f64, f64, f64, f64, i32, bool); 6] = [
        (-50.0, 1.5, 1.5, 0.8, 0, false),
        (-100.0, 1.5, 1.5, 0.9, 0, false),
        (-20.0, 1.5, 1.5, 0.95, 0, false),
        (1.5, -50.0, 1.5, 0.8, 0, true),
        (-100.0, 2.5, 1.5, 0.8, 1, false),
        (-40.0, 0.25, 0.25, 0.3, 0, false),
    ];
    let rtol = 1e3 * T::epsilon().approx_f64();
    for (a, b, c, x, n, swapped) in cases {
        let got = tsci_specials::hyp2f1(t(a), t(b), t(c), t(x));
        let m = -(if swapped { b } else { a });
        let w = one - t(x); // exact: 1/2 <= x < 1 or a small x
        let (ca, cc) = (t(c) - t(-m), t(c));
        // (1 - x)^(m - n) * 2F1(c + m, -n; c; x): for n = 1, 1 - (c + m) x / c.
        let poly = if n == 0 { one } else { one - ca * t(x) / cc };
        let want = w.powi(m as i32 - n) * poly;
        let rel = ((got - want) / want).abs().approx_f64();
        assert!(
            rel <= rtol,
            "hyp2f1({a}, {b}, {c}, {x}) = {got:?}, want {want:?} ({rel:e} > {rtol:e})"
        );
    }
}

#[test]
fn polynomial_identities_f64() {
    polynomial_identities_for::<f64>();
}

#[cfg(feature = "xprec")]
#[test]
fn polynomial_identities_df64() {
    polynomial_identities_for::<Df64>();
}

/// Integer arguments at the limit of a 32-bit `int` (xsf's `(int)` casts): no overflow panic (the
/// tests run with `overflow-checks`), and never a finite wrong value. The review of PR #115 (round
/// 1): `hyperu(-2^31, 1.5, 1)` returned `1.0` for `-2.2e19107526497` (mpmath 1.3.0 at 2000 bits).
/// A NaN is the declared result beyond the caps of the recurrences (the mapping table of `lib.rs`).
#[test]
fn extreme_integer_arguments() {
    let two31 = 2_147_483_648.0_f64;
    // (value, the mathematical value from mpmath 1.3.0 at 2000 bits)
    let cases = [
        (tsci_specials::hyperu(-two31, 1.5, 1.0), f64::NEG_INFINITY),
        (tsci_specials::hyperu(0.5, -two31, 1.0), 2.1579186e-5),
        (
            tsci_specials::hyperu(0.5, -(two31 - 1.0), 1.0),
            2.1579186e-5,
        ),
        (tsci_specials::hyp1f1(two31 + 0.5, 2.5, 0.5), f64::INFINITY),
        (tsci_specials::hyp1f1(3e9, -2.5, 0.5), f64::NEG_INFINITY),
    ];
    for (i, (got, want)) in cases.into_iter().enumerate() {
        let ok = got.is_nan()
            || (want.is_infinite() && got == want)
            || (want.is_finite() && ((got - want) / want).abs() < 1e-7);
        assert!(ok, "case {i}: got {got:e}, the value is {want:e}");
    }
}

/// #143: `hyperu(a, b, 0)` for `b > 1` and a non-positive integer `a = -m` is `(-1)^m (b)_m` (xsf
/// stops the product at 171 factors, so beyond `Γ`'s range it is infinite). The parity was read
/// from the `f64` rounding of `m`, which is even for every double-double `a` below `-2^53`.
#[cfg(feature = "xprec")]
#[test]
fn hyperu_at_zero_reads_the_parity_of_a_double_double_degree() {
    let two54 = 2.0_f64.powi(54);
    let (b, x) = (Df64::from(1.0001), Df64::from(0.0));
    for (hi, lo, want) in [
        (-two54, -1.0, f64::NEG_INFINITY),
        (-two54, 1.0, f64::NEG_INFINITY),
        (-two54, -2.0, f64::INFINITY),
        (-two54, 0.0, f64::INFINITY),
    ] {
        let got = tsci_specials::hyperu(Df64::new_full(hi, lo), b, x);
        assert_eq!(
            got.hi(),
            want,
            "hyperu(({hi:e}, {lo:e}), 1.0001, 0) = {got:?}"
        );
    }
}

/// #143: Pfaff's prefactor `(1 - x)^(-a)` of the recurrence in a negative parameter was formed
/// from the rounded `1 - x`, which costs up to `|a| 2^-106` relative (`2.2e-27` here);
/// `one_minus_pow` keeps the low word of `x`. Reference: mpmath 1.3.0 at 600 bits. Bound: the a
/// priori one without its recurrence term, `256 2^-104 scale` with `scale / |f| = 21.6`
/// (central differences as in the generator).
#[cfg(feature = "xprec")]
#[test]
fn pfaff_prefactor_keeps_the_low_word_of_x() {
    let x = Df64::new_full(-1e-5, -7.1e-23);
    let got = tsci_specials::hyp2f1(Df64::from(400000.25), Df64::from(30.5), Df64::from(2.0), x);
    let want = Df64::new_full(0.001970176962086342, 8.784122695044811e-20);
    let rel = ((got - want) / want).abs().hi();
    let bound = 256.0 * 2.0_f64.powi(-104) * 21.6;
    assert!(
        rel <= bound,
        "got {got:?} for {want:?}: relative {rel:e} > {bound:e}"
    );
}

/// #138: `hyp1f1(a, b, x)` with `|a| > 2^22` returned NaN in both `f64` and `Df64`, and just below
/// `2^22` `f64` lost accuracy (`rel = 1.3e-7`, 2.2x the a priori bound). Reference: mpmath 1.3.0
/// (2000 bits). Also checks explicit overflow (`±inf`) and `NaN` / pole cases for large `|a|`.
#[test]
fn issue138_hyp1f1_large_a_f64() {
    let cases = [
        (
            -(2.0_f64.powi(22) + 2.0_f64.powi(-30)),
            2.5_f64,
            0.5_f64,
            -4.462276479150152e-7_f64,
            1e-10_f64,
        ),
        (
            -(2.0_f64.powi(22) - 2.0_f64.powi(-31)),
            2.5_f64 + 2.0_f64.powi(-32),
            0.5_f64,
            -4.462276471922378e-7_f64,
            1e-10_f64,
        ),
    ];
    for (a, b, x, want, rtol) in cases {
        let got = tsci_specials::hyp1f1(a, b, x);
        assert!(
            got.is_finite(),
            "hyp1f1({a:e}, {b:e}, {x:e}) = {got:?}, want {want:e}"
        );
        let rel = ((got - want) / want).abs();
        assert!(
            rel <= rtol,
            "hyp1f1({a:e}, {b:e}, {x:e}) = {got:e}, want {want:e} (rel {rel:e} > {rtol:e})"
        );
    }
    // Explicit overflow and non-finite / pole cases at large |a|.
    assert_eq!(tsci_specials::hyp1f1(1e10_f64, 2.5, 0.5), f64::INFINITY);
    assert_eq!(
        tsci_specials::hyp1f1(1e10_f64, -2.5, 0.5),
        f64::NEG_INFINITY
    );
    assert_eq!(tsci_specials::hyp1f1(-1e10_f64, 2.5, -0.5), f64::INFINITY);
    assert!(tsci_specials::hyp1f1(f64::NAN, 2.5, 0.5).is_nan());
    assert!(tsci_specials::hyp1f1(-1e7_f64, 2.5, f64::NAN).is_nan());
    assert!(tsci_specials::hyp1f1(-1e7_f64, 0.0, 0.5).is_nan());
}

/// #138 in `Df64`: `|a| > 2^22` must not return NaN and must hold `Df64` accuracy.
#[cfg(feature = "xprec")]
#[test]
fn issue138_hyp1f1_large_a_df64() {
    let a = Df64::from(-(2.0_f64.powi(22) + 2.0_f64.powi(-30)));
    let b = Df64::from(2.5);
    let x = Df64::from(0.5);
    let got = tsci_specials::hyp1f1(a, b, x);
    let want = Df64::new_full(-4.462276479150152e-7, 7.8565066668885e-24);
    assert!(got.is_finite(), "hyp1f1({a:?}, {b:?}, {x:?}) = {got:?}");
    let rel = ((got - want) / want).abs().hi();
    assert!(
        rel <= 1e-24,
        "hyp1f1({a:?}, {b:?}, {x:?}) = {got:?}, want {want:?} (rel {rel:e})"
    );
    assert_eq!(
        tsci_specials::hyp1f1(Df64::from(1e10), Df64::from(2.5), Df64::from(0.5)).hi(),
        f64::INFINITY
    );
    assert!(tsci_specials::hyp1f1(Df64::from(f64::NAN), Df64::from(2.5), Df64::from(0.5)).is_nan());
}

/// #139 / PR #205: every `f64` `hyp2f1` row in `tests/data/hyp2f1.csv` that hits the small-`|c|`
/// path (`0 < |c| < 0.25`, `x < 1`, `a, b != c`) — including negative-numerator `x > 0` rows,
/// zero-vicinity rows, `x < -2`, and `x > 0.99` — must stay inside the crate's strict a priori
/// bound `64 * 2^-52 * (scale + m * |f|)` (with no `f64_region` relaxation) for both `(a, b)` and
/// `(b, a)`.
#[test]
fn small_c_f64_meets_a_priori_bound() {
    let mut checked = 0usize;
    let mut neg_num_pos_x = 0usize;
    let mut saw_review1 = false;
    for row in rows("hyp2f1") {
        if !row.is_f64() {
            continue;
        }
        let h = row.hi();
        let (a, b, c, x) = (h[0], h[1], h[2], h[3]);
        if !(c != 0.0 && c.abs() < 0.25 && x < 1.0 && a != c && b != c) {
            continue;
        }
        // Exclude rows in the documented `c - a - b` or `b - a` near-integer pole-cancellation
        // regions whose stated tolerance is `2^-52 / dist` (checked by `f64_matches_mpmath`).
        let dist = |d: f64| (d - d.round()).abs();
        let pole_region = (x > 0.5 && x < 1.0 && dist(c - a - b) > 0.0 && dist(c - a - b) < 0.05)
            || (x < -1.0 && dist(b - a) < 0.05);
        if pole_region {
            continue;
        }
        checked += 1;
        if x > 0.0 && (a < 0.0 || b < 0.0) {
            neg_num_pos_x += 1;
        }
        if (a, b, c, x) == (-14.2746, 12.8641, -5.804065879971913e-18, 0.8715) {
            saw_review1 = true;
        }
        let m = recurrence_steps("hyp2f1", &h);
        let strict_bound = CONSTANT
            * (row.scaled(2.0_f64.powi(-52)) + 2.0_f64.powi(-52) * m * row.reference.0.abs());
        for (p, q) in [(a, b), (b, a)] {
            let got = tsci_specials::hyp2f1(p, q, c, x);
            if let Err(msg) = compare(got, row.reference, strict_bound) {
                panic!("line {} ({p}, {q}, {c}, {x}): {msg}", row.line);
            }
        }
    }
    // Reviewer's blocking-1 example (x > 0, negative numerator; mpmath 1.3.0 at 256/500 bits via
    // `scripts/gen_specials_reference.py`: ref = (-2736890200171274.0, 0.09750969306316068),
    // scale = 1.934365e+17). Asserted directly here because Df64 at x <= 0.5 hits the recurrence
    // (rel 1.06e-26, within lib.rs's 5e-24 bound but above common_hyp's x <= 0.5 non-cancelling
    // bound).
    {
        let (a, b, c, x) = (
            -4.2340468182392925_f64,
            12.102461160687742_f64,
            -1.820781541250837e-15_f64,
            0.4721548278352543_f64,
        );
        let reference = (-2736890200171274.0_f64, 0.09750969306316068_f64);
        let m = recurrence_steps("hyp2f1", &[a, b, c, x]);
        let strict_bound = CONSTANT
            * (scaled_num("1.934365e+17", 2.0_f64.powi(-52))
                + 2.0_f64.powi(-52) * m * reference.0.abs());
        for (p, q) in [(a, b), (b, a)] {
            let got = tsci_specials::hyp2f1(p, q, c, x);
            if let Err(msg) = compare(got, reference, strict_bound) {
                panic!("review2 ({p}, {q}, {c}, {x}): {msg}");
            }
        }
    }
    assert!(
        checked >= 20 && neg_num_pos_x >= 6 && saw_review1,
        "incomplete small-c coverage: checked={checked}, neg_num_pos_x={neg_num_pos_x}, saw_review1={saw_review1}"
    );
}

/// #139: `f64` `hyp2f1(a, b, c, x)` with `|c| << 1` lost the low bits of `c` when recurring down
/// from `c + n` (2.1% off at `c = 1e-14`). Reference: mpmath 1.3.0. Also checks explicit `NaN` and
/// pole/overflow (`±inf`) cases around `c = 0`.
#[test]
fn issue139_hyp2f1_small_c_f64() {
    let got = tsci_specials::hyp2f1(0.25_f64, 0.75, 1e-14, 0.5);
    let want = 1.9849721357881182e13_f64;
    assert!(got.is_finite(), "got non-finite {got:?}");
    let rel = ((got - want) / want).abs();
    assert!(
        rel <= 1e-13,
        "hyp2f1(0.25, 0.75, 1e-14, 0.5) = {got:.17e}, want {want:.17e} (rel {rel:e})"
    );
    // Explicit pole, overflow, and NaN cases near c = 0.
    assert_eq!(
        tsci_specials::hyp2f1(0.25_f64, 0.75, 0.0, 0.5),
        f64::INFINITY
    );
    assert_eq!(
        tsci_specials::hyp2f1(0.25_f64, 0.75, -5e-324, 0.5),
        f64::NEG_INFINITY
    );
    assert_eq!(
        tsci_specials::hyp2f1(0.25_f64, 0.75, 5e-324, 0.5),
        f64::INFINITY
    );
    assert!(tsci_specials::hyp2f1(0.25_f64, 0.75, f64::NAN, 0.5).is_nan());
    assert!(tsci_specials::hyp2f1(f64::INFINITY, 0.75, 1e-14, 0.5).is_nan());
    assert_eq!(
        tsci_specials::hyp2f1(0.25_f64, 0.75, 1e-14, f64::NEG_INFINITY),
        0.0
    );
    assert_eq!(
        tsci_specials::hyp2f1(0.25_f64, 0.75, 1e-14, 1.5),
        f64::INFINITY
    );
}

/// `b` so close to 0 that `1 / b` overflows: the finite sum is not used (#362).
#[test]
fn hyperu_polynomial_with_a_tiny_negative_b() {
    let (a, b, x) = (-5.0, -5e-324, 1e-20);
    let hi = 1.2e-18;
    assert!(((tsci_specials::hyperu(a, b, x) - hi) / hi).abs() < 1e-15);
    #[cfg(feature = "xprec")]
    {
        let lo = -3.6135186457260675e-35;
        let v = tsci_specials::hyperu(Df64::from(a), Df64::from(b), Df64::from(x));
        assert!((((v.hi() - hi) + (v.lo() - lo)) / hi).abs() < 1e-30);
    }
}

/// `U(-m, b, x)` for `b` next to a negative integer, down to a distance of `2^-1074`, as `(a, b, low word
/// of b, x, value, low word of the value)`; references by mpmath at 4000 bits (review of PR #377).
#[test]
fn hyperu_polynomial_next_to_a_negative_integer_b() {
    let points: [(f64, f64, f64, f64, f64, f64); 10] = [
        (
            -35.0,
            -10.0,
            -5e-324,
            5.0,
            -8.986589856742528e+35,
            5.077562138326932e+19,
        ),
        (
            -35.0,
            -10.0,
            5e-324,
            5.0,
            -8.986589856742528e+35,
            5.077562138326932e+19,
        ),
        (
            -35.0,
            -10.0,
            -1e-310,
            5.0,
            -8.986589856742528e+35,
            5.077562138326932e+19,
        ),
        (
            -35.0,
            -10.0,
            1e-310,
            5.0,
            -8.986589856742528e+35,
            5.077562138326932e+19,
        ),
        (
            -130.0,
            -123.0,
            5.293955920339377e-23,
            45.71375007267838,
            1.881601977001594e+217,
            2.7667313974871865e+200,
        ),
        (
            -77.0,
            -69.0,
            -3.2311742677852644e-27,
            21.896013412247775,
            -5.772619294772042e+105,
            -3.0687387079351925e+89,
        ),
        (
            -130.0,
            -71.0,
            4.243991582e-314,
            9.577153481744958,
            7.2412505457226e+182,
            -4.746645152646056e+166,
        ),
        (
            -205.0,
            -100.0,
            5e-324,
            1.0,
            1.0297999577845927e+226,
            -2.9408576023057257e+209,
        ),
        (
            -205.0,
            -100.0,
            -5e-324,
            0.5,
            6.814915558090412e+195,
            1.3501016321698673e+179,
        ),
        (
            -130.0,
            -3.0,
            0.0,
            4.226031016819031e-06,
            8.593426846018662e+196,
            -1.545218769269305e+180,
        ),
    ];
    for (a, b, b_lo, x, hi, lo) in points {
        // In `f64` the low word is lost and `b` is the integer; the value there is the same only for a
        // tiny low word.
        if b_lo.abs() < 1e-300 {
            let v = tsci_specials::hyperu(a, b, x);
            assert!(((v - hi) / hi).abs() < 1e-14, "f64 {a} {b} {x}: {v:e}");
        }
        #[cfg(feature = "xprec")]
        {
            let b = Df64::from(b) + Df64::from(b_lo);
            let v = tsci_specials::hyperu(Df64::from(a), b, Df64::from(x));
            let error = ((v.hi() - hi) + (v.lo() - lo)) / hi;
            assert!(error.abs() < 1e-29, "Df64 {a} {b:?} {x}: {v:?}, {error:e}");
        }
        #[cfg(not(feature = "xprec"))]
        let _ = (b_lo, lo);
    }
    // `x / b` overflows, and `m > 200`: the value is outside the range, not NaN.
    #[cfg(feature = "xprec")]
    assert_eq!(
        tsci_specials::hyperu(Df64::from(-250.0), Df64::from(-5e-324), Df64::from(1e-20)).hi(),
        f64::NEG_INFINITY
    );
}

/// The prefactor `(c - b)_m / (c)_m` of a polynomial at `x = 1` with a subnormal `c`, whose
/// reciprocal is infinite, and the sign of an overflowing value where a denominator of the series
/// in `1 / (1 - x)` is subnormal (review of PR #365). References: the product of DLMF 15.4.24 for
/// `x = 1`; Arb and mpmath 1.4.1 for the others, `-2.43e901`, `2.43e901` and `-1.43e593`.
#[test]
fn hyp2f1_subnormal_denominators() {
    fn check<T: Real>() {
        let f = |a: f64, b: f64, c: f64, x: f64| {
            let t = |v| T::from_dd(v, 0.0);
            tsci_specials::hyp2f1(t(a), t(b), t(c), t(x)).approx_f64()
        };
        let tiny = f64::from_bits(1);
        for c in [tiny, f64::MIN_POSITIVE / 4.0, f64::MIN_POSITIVE] {
            // (c - b) / c is 1, -1 and -2, the other factors 1 within 1e-300.
            assert_eq!(f(-21.0, 2.0 * c, c, 1.0), -1.0, "c = {c:e}");
            assert_eq!(f(-21.0, 2.0 * c, -c, 1.0), 3.0, "c = -{c:e}");
            assert_eq!(f(-2.0, 3.0 * c, c, 1.0), -2.0, "c = {c:e}");
        }
        let (inf, x) = (f64::INFINITY, -1.7e308);
        for (a, b, c, want) in [
            ((-3.0_f64).next_up(), tiny, -1e-300, -inf),
            ((-3.0_f64).next_down(), tiny, -1e-300, -inf),
            ((-3.0_f64).next_up(), -tiny, -1e-300, inf),
            ((-3.0_f64).next_up(), tiny, 1e-300, inf),
            ((-2.0_f64).next_up(), tiny, -1e-300, -inf),
        ] {
            assert_eq!(f(a, b, c, x), want, "({a:?}, {b:e}; {c:e}; {x:e})");
            assert_eq!(f(b, a, c, x), want, "({b:e}, {a:?}; {c:e}; {x:e})");
        }
        // `a` and `c` next to -1, `b = 1`: finite, and not proportional to a rounded `a + 1`.
        // Arb: -3.000000000000461e300 and -29999999997.000163.
        let (a, c) = ((-1.0_f64).next_down(), (-1.0_f64).next_up());
        for (x, want) in [
            (-1e300, -3.000000000000461e300),
            (-1e10, -29999999997.000163),
        ] {
            let got = f(a, 1.0, c, x);
            assert!((got / want - 1.0).abs() < 1e-12, "{x:e}: {got:e}");
        }
        // A difference `c - b` that rounds to an integer; both parameters tiny; a huge `c`.
        let got = f(-7.0, (-1.0_f64).next_down(), (-3.0_f64).next_down(), -0.7);
        assert!((got / 6.75945183333333 - 1.0).abs() < 1e-12, "{got:e}");
        assert_eq!(f(-1e-305, -1e-300, 1e300, -1e300), 1.0);
        assert_eq!(f(1e-310, 1.0, 1e300, -1e300), 1.0);
        // A huge `c`: 1 within 1e-7, 1 + 1e-2 and `(1 - x / 2)^(-3 / 2)` within 1e-300.
        let huge = 2.0_f64.powi(1022);
        for (a, b, c, x, want) in [
            (0.5, -2.25, huge, -1e300, 1.0 + 0.5 * 2.25 * (1e300 / huge)),
            (0.5, 1.5, 1.7e308, 0.999, 1.0),
            (1.5, -0.5 * huge, -huge, 0.0625, 0.96875_f64.powf(-1.5)),
            (1.5, 0.5 * huge, huge, -0.75, 1.375_f64.powf(-1.5)),
        ] {
            for got in [f(a, b, c, x), f(b, a, c, x)] {
                assert!(
                    (got / want - 1.0).abs() < 1e-13,
                    "({a}, {b:e}; {c:e}; {x:e}): {got:e}"
                );
            }
        }
        // `b = 2 c` next to the largest number, where `1.5 b` overflows: `(1 - 2 x)^(-a)` within 3e-310.
        for c in [7.0 * 2.0_f64.powi(1020), 2.0_f64.powi(1022)] {
            for got in [f(1.5, 2.0 * c, c, 0.0625), f(2.0 * c, 1.5, c, 0.0625)] {
                assert!(
                    (got / 1.22176567731394 - 1.0).abs() < 1e-13,
                    "{c:e}: {got:e}"
                );
            }
        }
    }
    check::<f64>();
    #[cfg(feature = "xprec")]
    check::<Df64>();
}

/// Regression tests for real `hyp2f1` extreme parameters (tensor4all/tenferro-sci-rs#367):
/// tiny `a` where `xsf::hyp_f64` took the `a -> 0` limit at `x < 1`, near-integer differences
/// around `-3` and `1` at `x < -1` and `x == 1`, `tiny_c` when `a + 1` rounds onto `2`, large `b`
/// at negative `x`, large negative-integer polynomials (`m = 10^6`), slow `PickSlow` series, and
/// positive-term overflow. References cross-checked with both Arb and mpmath.
#[test]
fn hyp2f1_extreme_parameters_issue367() {
    let sub = f64::from_bits(1);
    let cases = [
        (
            (1e-17, 20.0, 1.0, 0.8999999999999999),
            6.884_533_702_744_568_6_f64,
        ),
        ((-2.9999999999999996, 1.0, 1e6, -1e8), 6_060_282.940_042_044),
        (
            (20.0, 20.000000000000004, 1000.5, -225.0),
            2.488_777_893_902_949e-12,
        ),
        ((1.0, 1e6, 2.5, -0.5), 2.999_999_999_991e-6),
        ((0.5, 2.5, 1e6, -1e8), 0.074_861_228_451_340_04),
        (
            (0.9999999999999999, 20.0, f64::MIN_POSITIVE, -1e8),
            -2.626_105_673_358_322_3e282,
        ),
        (
            (0.9999999999999999, 20.000000000000004, sub, -1e300),
            -1_182_692.851_883_193_2,
        ),
        (
            (-1000.5, 20.000000000000004, -2.9999999999999996, 1.0),
            -3.919_641_986_643_536_5e-38,
        ),
        (
            (-1000.5, 20.0, 1.0000000000000002, 1.0),
            -3.237_492_709_696_295_7e-59,
        ),
        (
            (1e-17, 1.0, 1.0000000000000002, 1.0),
            1.047_159_888_852_326_6,
        ),
        (
            (-1e6, 20.0, 1e6, 0.8999999999999999),
            2.660_033_177_149_888_7e-6,
        ),
        (
            (-1e6, 20.000000000000004, sub, 1.0),
            -1.749_811_919_589_628e207,
        ),
    ];
    for ((a, b, c, x), want) in cases {
        let got = tsci_specials::hyp2f1(a, b, c, x);
        let rel = (got - want).abs() / want.abs();
        assert!(
            rel < 1e-12,
            "f64 ({a}, {b}, {c}, {x}): got {got:e}, want {want:e}, rel={rel:e}"
        );
        #[cfg(feature = "xprec")]
        {
            let got_d =
                tsci_specials::hyp2f1(Df64::from(a), Df64::from(b), Df64::from(c), Df64::from(x));
            let rel_d = (got_d.hi() - want).abs() / want.abs();
            assert!(
                rel_d < 1e-14,
                "Df64 ({a}, {b}, {c}, {x}): got {got_d:?}, want {want:e}"
            );
        }
    }
    for (a, b, c, x) in [(-1e6, 20.0, 1000.5, -0.5), (1e6, 20.0, 1000.5, 0.99999)] {
        assert_eq!(
            tsci_specials::hyp2f1(a, b, c, x),
            f64::INFINITY,
            "ovf ({a}, {b}, {c}, {x})"
        );
        #[cfg(feature = "xprec")]
        assert_eq!(
            tsci_specials::hyp2f1(Df64::from(a), Df64::from(b), Df64::from(c), Df64::from(x)).hi(),
            f64::INFINITY
        );
    }
    #[cfg(feature = "xprec")]
    {
        // Double-double low word of `2^-1074` next to -3 keeps the logarithmic branch instead of
        // cancelling in DLMF 15.8.4 `unit_two_terms`.
        let a = Df64::from(-3.0) + Df64::from(sub);
        let got =
            tsci_specials::hyp2f1(a, Df64::from(20.0), Df64::from(1000.5), Df64::from(-225.0));
        let want = Df64::from(182.93065996275283) + Df64::from(1.1824438637035965e-14);
        let err = (got - want).abs().approx_f64() / want.abs().approx_f64();
        assert!(
            err < 1e-28,
            "Df64 (-3 + 2^-1074): got {got:?}, want {want:?}, rel={err:e}"
        );

        // #383 review cases: sinpi threshold in `chu_vandermonde_large`, `pow_sc` near `w = 1`,
        // and `x = 1` low-word retention (`c + m`, `c - b + m`, `c - a`, `c - b`, `c - a - b`).
        let review_cases = [
            (
                (-3000.0, 2.25, 6e-11, 1.0),
                (-143.7487672156435, 1.3302019646618627e-14),
            ),
            (
                (-1e6, 1.5, 5e-11, 1.0),
                (8.462859620532054, 6.792046413004545e-16),
            ),
            (
                (1000000.5, 2000000.5, 2000000.5, -1e-8),
                (0.9900498288484214, 3.525943389107211e-18),
            ),
            (
                (-20000.0, 1.3, 2.7, 1.0),
                (4.460716759340464e-06, 3.19335174317181e-22),
            ),
            (
                (
                    -10.823882575514354,
                    10.397718559623364,
                    76664.35094223073,
                    1.0,
                ),
                (0.9985330660556645, 1.6839668016081366e-17),
            ),
        ];
        for ((a, b, c, x), (whi, wlo)) in review_cases {
            let want = Df64::from(whi) + Df64::from(wlo);
            let got_f = tsci_specials::hyp2f1(a, b, c, x);
            let rel_f = (got_f - whi).abs() / whi.abs();
            assert!(
                rel_f < 1e-14,
                "f64 review ({a}, {b}, {c}, {x}): got {got_f:e}, want {whi:e}, rel={rel_f:e}"
            );
            let got_d =
                tsci_specials::hyp2f1(Df64::from(a), Df64::from(b), Df64::from(c), Df64::from(x));
            let rel_d = (got_d - want).abs().approx_f64() / want.abs().approx_f64();
            assert!(
                rel_d < 1e-29,
                "Df64 review ({a}, {b}, {c}, {x}): got {got_d:?}, want {want:?}, rel={rel_d:e}"
            );
        }
    }
}

/// Review of PR #382: `b - x` overflowed for `a = -1`, and the recurrence was not used for a larger `-a`.
#[test]
fn polynomials_with_huge_arguments_f64() {
    let big = 1.5e308;
    assert_eq!(tsci_specials::hyp1f1(-1.0, big, -big), 2.0);
    assert_eq!(tsci_specials::hyp1f1(-1.0, -big, big), 2.0);
    assert_eq!(tsci_specials::hyp1f1(-2.0, big, -big), 4.0);
    assert_eq!(tsci_specials::hyp1f1(-2.0, -big, big), 4.0);
    // Next to `x = b`: `1 - x / b = 2^-53`.
    let b = 2.0_f64.powi(1023);
    let ulp = 2.0_f64.powi(-53);
    assert_eq!(tsci_specials::hyp1f1(-1.0, b, b.next_down()), ulp);
    assert_eq!(tsci_specials::hyp1f1(-1.0, -b, -b.next_down()), ulp);
    // Out of range, with the sign of `(-1)^m (x / b)^m`.
    assert_eq!(tsci_specials::hyp1f1(-2.0, 0.5, big), f64::INFINITY);
    assert_eq!(tsci_specials::hyp1f1(-5.0, 0.5, big), f64::NEG_INFINITY);
    assert_eq!(tsci_specials::hyp1f1(-5.0, 0.5, -big), f64::INFINITY);
    // `U(-1, b, x) = x - b`.
    assert_eq!(tsci_specials::hyperu(-1.0, 4.5e250, f64::MAX), f64::MAX);
}

#[cfg(feature = "xprec")]
#[test]
fn polynomials_with_huge_arguments_df64() {
    let d = xprec::Df64::from;
    let h = |a: f64, b: f64, x: f64| tsci_specials::hyp1f1(d(a), d(b), d(x));
    let big = 1.5e308;
    for (a, value) in [(-1.0, 2.0), (-2.0, 4.0)] {
        for b in [big, -big] {
            let v = h(a, b, -b);
            assert!((v - d(value)).abs().hi() < 1e-30, "a {a}, b {b}: {v:?}");
        }
    }
    let b = 2.0_f64.powi(1023);
    assert_eq!(h(-1.0, b, b.next_down()).hi(), 2.0_f64.powi(-53));
    assert_eq!(h(-2.0, 0.5, big).hi(), f64::INFINITY);
    assert_eq!(h(-5.0, 0.5, big).hi(), f64::NEG_INFINITY);
}
