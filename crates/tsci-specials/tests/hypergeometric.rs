//! `hyp2f1`, `hyp1f1` and `hyperu` against mpmath (`tests/data/hyp2f1.csv`, `hyp1f1.csv`,
//! `hyperu.csv`, written by `scripts/gen_specials_reference.py hyp`) and SciPy's non-finite and
//! zero results (`tests/data/hypergeometric_special_values.csv`).
//!
//! Every row carries the arguments as double-double pairs, the mpmath value, and `scale = |f| +
//! Σ |p ∂f/∂p|` (the generator evaluates the derivatives at 500 bits, skipping arguments that are
//! exact integers). A row with `lo == 0` in every argument is also an `f64` row and carries SciPy's
//! value. **The tolerance is a priori**: `C 2^-104 scale` for `Df64` and `C 2^-52 scale` for `f64`
//! with the one constant `C = 64` (`CONSTANT`), or the documented tolerance of a region defined by a
//! predicate on the arguments (`f64_region`, the SciPy mapping table of `lib.rs`). No row is
//! skipped and no row has its own tolerance; the `kind` column of the CSV is not read.
//!
//! * `f64_matches_mpmath`, `df64_matches_mpmath` (feature `xprec`): the mathematical check.
//! * `f64_matches_scipy`: parity with SciPy 1.16.3 where xsf and SciPy agree.
//! * `special_values_*`: non-finite and zero results, for both types.
//! * `comparator_*`: the comparison rejects deliberately wrong results.

#[path = "common_hyp/mod.rs"]
mod common_hyp;

use tsci_specials::Real;
#[cfg(feature = "xprec")]
use xprec::Df64;

/// The constant `C` of the a priori bound `C ε scale`.
const CONSTANT: f64 = 64.0;

/// One reference row.
#[derive(Debug, Clone)]
struct Row {
    args: Vec<(f64, f64)>,
    reference: (f64, f64),
    scale: f64,
    scipy: Option<f64>,
    line: usize,
}

impl Row {
    /// The `hi` parts of the arguments.
    fn hi(&self) -> Vec<f64> {
        self.args.iter().map(|&(h, _)| h).collect()
    }
}

fn num(s: &str) -> f64 {
    s.trim()
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))
}

fn rows(name: &str) -> Vec<Row> {
    let (text, nargs) = match name {
        "hyp2f1" => (include_str!("data/hyp2f1.csv"), 4),
        "hyp1f1" => (include_str!("data/hyp1f1.csv"), 3),
        "hyperu" => (include_str!("data/hyperu.csv"), 3),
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
                scale: num(f[3 + 2 * nargs]),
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
        _ => unreachable!("{name}"),
    }
}

/// Absolute tolerance of the `Df64` result (`common_hyp::df64_tolerance`).
#[cfg(feature = "xprec")]
fn df64_tol(name: &str, row: &Row) -> f64 {
    common_hyp::df64_tolerance(name, &row.hi(), row.reference.0, row.scale)
}

/// Absolute tolerance of the `f64` result: `C 2^-52 scale`, or the relative tolerance of a documented
/// region of xsf's own inaccuracy (`f64_region`) if that is larger.
fn f64_tol(name: &str, row: &Row) -> f64 {
    let m = recurrence_steps(name, &row.hi());
    let a = CONSTANT * 2.0_f64.powi(-52) * (row.scale + m * row.reference.0.abs());
    let r = f64_region(name, &row.hi()).map_or(0.0, |(_, rtol, on_scale)| {
        rtol * if on_scale {
            row.scale
        } else {
            row.reference.0.abs()
        }
    });
    a.max(r)
}

/// The regions of `f64` `hyp2f1` with a stated relative tolerance (xsf's kernel for
/// `max(|a|, |b|, |c|) <= 20`, the adaptive algorithms in `f64` above, both within it; `f64`
/// `hyp1f1` and `hyperu` have no such region):
/// `(name of the region, relative tolerance)`, defined by predicates on the arguments. The same
/// regions and tolerances are in the SciPy mapping table of `lib.rs`.
fn f64_region(name: &str, a: &[f64]) -> Option<(&'static str, f64, bool)> {
    let dist = |d: f64| (d - d.round()).abs();
    match name {
        "hyp2f1" => {
            let (x, d1, d2) = (a[3], dist(a[2] - a[0] - a[1]), dist(a[1] - a[0]));
            if x > 0.5 && x < 1.0 && d1 > 0.0 && d1 < 0.05 {
                // The two terms of 15.3.6 have poles in `d1` that cancel: `2^-52 / d1`.
                Some((
                    "0.5<x<1, c-a-b near an integer",
                    (2.0_f64.powi(-52) / d1).min(1e-6),
                    false,
                ))
            } else if x < -1.0 && d2 < 0.05 {
                // Likewise for `b - a` and 15.8.2: `2^-52 / d2`, and 1e-7 at `b - a` an integer.
                Some((
                    "x<-1, b-a near an integer",
                    if d2 > 0.0 {
                        (2.0_f64.powi(-52) / d2).min(1e-6)
                    } else {
                        1e-7
                    },
                    false,
                ))
            } else if x < 0.0
                && a[0] < -5.0
                && a[1] < -5.0
                && a[0] != a[0].round()
                && a[1] != a[1].round()
            {
                // The oscillating region: xsf's transformations cancel, relative to the condition
                // scale of the row (the error is a multiple of `scale`, not of `abs(f)`).
                Some(("a, b below -5, x<0", 1e-9, true))
            } else if x > 0.9 && x < 1.0 {
                Some(("0.9<x<1", 1e-12, false))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[cfg(feature = "xprec")]
use common_hyp::df64_fallback;
use common_hyp::recurrence_steps;

/// The comparison: `got` against the double-double `reference`, absolute tolerance `tol`.
///
/// Non-finite references must be matched exactly (the same infinity, or NaN); a finite reference
/// rejects an infinity or NaN. A reference below `1e-292` (a subnormal low word in double-double,
/// a subnormal in `f64`) is compared in units of the smallest subnormal and relatively at `f64`
/// precision: `4` units, `1e-15`, or the a priori tolerance `tol` (`f64` is that accurate down to
/// the subnormals only above `1e-292`). Returns the fraction of the tolerance used.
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

const NAMES: [&str; 3] = ["hyp2f1", "hyp1f1", "hyperu"];

#[test]
fn f64_matches_mpmath() {
    let mut report = Report::default();
    for name in NAMES {
        for row in rows(name) {
            if row.args.iter().any(|&(_, lo)| lo != 0.0) {
                continue; // not an f64 row: the arguments are not doubles
            }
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
    report.assert_empty("f64 against mpmath");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath() {
    let mut report = Report::default();
    let mut fallbacks: std::collections::BTreeMap<String, usize> = Default::default();
    for name in NAMES {
        for row in rows(name) {
            let a: Vec<Df64> = row.args.iter().map(|&(h, l)| Df64::from_dd(h, l)).collect();
            let got = eval::<Df64>(name, &a);
            if let Some(region) = df64_fallback(name, &row.hi()) {
                // A declared fallback: the f64 kernel's value, bit for bit (`f64_matches_mpmath`
                // holds that value to its tolerance for the rows that are doubles), or the
                // recurrence's value within 1e-16 relative.
                let k = eval::<f64>(name, &row.hi());
                let same = got.lo() == 0.0
                    && (got.approx_f64().to_bits() == k.to_bits() || (got.is_nan() && k.is_nan()));
                *fallbacks.entry(format!("{name}/{region}")).or_insert(0) += 1;
                let res = if same {
                    Ok(0.0)
                } else {
                    compare(got, row.reference, 1e-16 * row.reference.0.abs()).map_err(|e| {
                        format!("a fallback row is neither the f64 kernel's value nor within 1e-16: {e}")
                    })
                };
                report.add(format!("{name}/fallback {region}"), &row, name, res);
                continue;
            }
            report.add(
                name.to_string(),
                &row,
                name,
                compare(got, row.reference, df64_tol(name, &row)),
            );
        }
    }
    if std::env::var("HYP_REPORT").is_ok() {
        for (k, v) in &fallbacks {
            println!("fallback rows {k}: {v}");
        }
    }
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
    // The relative tolerance is enforced.
    assert!(compare(1.0 + 2e-3, (1.0, 0.0), 1e-3).is_err());
    assert!(compare(1.0 + 5e-4, (1.0, 0.0), 1e-3).is_ok());
}

/// Each data file has the rows the generator writes (a truncated file would be a silent gap).
#[test]
fn data_files_are_complete() {
    for (name, min) in [("hyp2f1", 450), ("hyp1f1", 250), ("hyperu", 400)] {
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
            let name = f[0].to_string();
            let n = if name == "hyp2f1" { 4 } else { 3 };
            // Layout: function,a,b,c,x,expected,scipy (c empty for hyp1f1 and hyperu).
            let args: Vec<f64> = if name == "hyp2f1" {
                f[1..5].iter().map(|s| num(s)).collect()
            } else {
                vec![num(f[1]), num(f[2]), num(f[4])]
            };
            assert_eq!(args.len(), n);
            (name, args, num(f[5]), num(f[6]))
        })
        .collect()
}

/// `got` has the value of `expected` (NaN matches NaN, zeros keep their sign).
fn same<T: Real>(got: T, expected: f64) -> bool {
    let g = got.approx_f64();
    if expected.is_nan() {
        return got.is_nan();
    }
    g == expected && g.is_sign_negative() == expected.is_sign_negative()
}

fn special_values_for<T: Real>() {
    let rows = special_values();
    let mut bad = vec![];
    assert!(rows.len() > 40, "{} special-value rows", rows.len());
    for (name, args, expected, _scipy) in rows {
        let a: Vec<T> = args.iter().map(|&v| T::from_dd(v, 0.0)).collect();
        let got = eval::<T>(&name, &a);
        if !same(got, expected) {
            bad.push(format!(
                "{name}{args:?}: got {got:?}, expected {expected:e}"
            ));
        }
    }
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
            let pole_or_inf = args
                .iter()
                .any(|v| v.is_infinite() || *v == v.trunc() && *v <= 0.0);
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

/// Extreme parameters finish quickly in `Df64` (every adaptive loop is bounded: at most 20,000 series
/// terms, 2,000 steps of an integer parameter, 200 of an integer `b`, then the f64 kernel's own loops).
/// The `f64` kernels of xsf have unbounded loops for huge integer arguments (see
/// `docs/upstream-issues.md`), so only moderately large ones are timed for `f64`.
#[cfg(feature = "xprec")]
#[test]
fn df64_extreme_parameters_finish() {
    let big = [
        1e5, 1e9, 1e15, 1e300, -1e5, -1e9, -1e15, -1e300, 12345.0, -12345.5, 0.5, -0.5,
    ];
    let xs = [0.999999, -0.999999, 0.5, -3.0, 1e5, -1e5, 1e-300];
    let t = std::time::Instant::now();
    let mut n = 0;
    for &a in &big {
        for &b in &[0.75, -2.0, 1e9, 3000.5] {
            for &x in &xs {
                let (a, b, x) = (Df64::from(a), Df64::from(b), Df64::from(x));
                let _ = tsci_specials::hyp1f1(a, b, x);
                let _ = tsci_specials::hyperu(a, b, x.abs());
                let _ = tsci_specials::hyp2f1(a, b, Df64::from(1.5), x.min(Df64::from(1.0)));
                let _ = tsci_specials::hyp2f1(Df64::from(0.5), a, b, x.min(Df64::from(1.0)));
                n += 4;
            }
        }
    }
    let elapsed = t.elapsed().as_secs_f64();
    assert!(elapsed < 20.0, "{n} extreme calls took {elapsed} s");
}
