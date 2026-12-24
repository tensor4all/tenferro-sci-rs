//! `gdtrib`, the shape of the gamma distribution (#14).
//!
//! References and the tolerances: `scripts/gen_gdtrib_reference.py` (mpmath),
//! with SciPy 1.16.3 parity kept separate. xsref inputs and results:
//! scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d
//! `tables/scipy_special_tests/gdtrib` (BSD-3-Clause-xsref), which is what xsf's
//! `tests/scipy_special_tests/test_gdtrib.cpp` runs. SciPy regression cases:
//! special/tests/{test_basic.py,test_cdflib.py} of SciPy 1.16.3,
//! b9105ccc2237f57acb1060202cd77f6dd264fb34 (BSD-3-Clause-scipy).
use tsci_specials::{gdtr, gdtrc, gdtrib, Real};

#[path = "../src/refdata.rs"]
mod refdata;

const TINY: f64 = 5e-324;

#[derive(Debug)]
struct Row {
    args: [(f64, f64); 3],
    reference: (f64, f64),
    /// `t / |b dF/db|` and `y f / |b dF/db|` of the generator.
    k: f64,
    s: f64,
    note: &'static str,
    scipy: Option<f64>,
}

fn data_lines(text: &'static str) -> impl Iterator<Item = &'static str> {
    text.lines().filter(|l| !l.starts_with('#'))
}

fn parse(text: &'static str) -> Vec<Row> {
    data_lines(text)
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            assert_eq!(f.len(), 12, "{line}");
            let v = |i: usize| -> f64 { f[i].parse().unwrap() };
            Row {
                args: [(v(0), v(1)), (v(2), v(3)), (v(4), v(5))],
                reference: (v(6), v(7)),
                k: v(8),
                s: v(9),
                note: f[10],
                scipy: (!f[11].is_empty()).then(|| v(11)),
            }
        })
        .collect()
}

fn main_rows() -> Vec<Row> {
    parse(include_str!("data/gdtrib.csv"))
}

fn special_rows() -> Vec<Row> {
    parse(include_str!("data/gdtrib_special_values.csv"))
}

fn xsref_rows() -> Vec<Row> {
    parse(include_str!("data/gdtrib_xsref.csv"))
}

fn f64_row(r: &Row) -> bool {
    r.args.iter().all(|a| a.1 == 0.0)
}

fn eval<T: Real>(r: &Row) -> T {
    let [a, p, x] = r.args.map(|(h, l)| T::from_dd(h, l));
    gdtrib(a, p, x)
}

/// The smaller of `p` and `1 - p`, and whether it is `1 - p`.
fn tail((h, l): (f64, f64)) -> (f64, bool) {
    if h > 0.5 || (h == 0.5 && l > 0.0) {
        ((1.0 - h) - l, true)
    } else {
        (h + l, false)
    }
}

/// `(B + C |ln t|, epsilon, rounding)` of the type.
fn budget(t: f64, wide: bool) -> (f64, f64, f64) {
    let ln_t = if t > 0.0 { t.ln().abs() } else { 0.0 };
    if wide {
        let d = 2f64.powi(-106);
        (2e-29 + 32.0 * d * ln_t, d, 64.0 * d)
    } else {
        let e = f64::EPSILON;
        (2e-13 + 16.0 * e * ln_t, e, 8.0 * e)
    }
}

/// The relative error allowed in the shape.
fn relative_bound(r: &Row, wide: bool) -> f64 {
    let (kernel, eps, rounding) = budget(tail(r.args[1]).0, wide);
    let product = if wide { 32.0 } else { 16.0 };
    r.k * kernel + product * eps * r.s + rounding
}

/// The error as a fraction of the bound; panics if it is above one.
fn check<T: Real>(r: &Row, got: T, wide: bool) -> f64 {
    let want = T::from_dd(r.reference.0, r.reference.1);
    if !want.is_finite() || r.reference.0 == 0.0 {
        assert!(
            refdata::same(got, r.reference.0),
            "gdtrib {:?}: {got:?}, expected {want:?}",
            r.args
        );
        return 0.0;
    }
    assert!(
        got.is_finite() && got > T::zero(),
        "gdtrib {:?}: {got:?}, expected {want:?}",
        r.args
    );
    let bound = relative_bound(r, wide) * r.reference.0 + 4.0 * TINY;
    let error = (got - want).abs().approx_f64();
    assert!(
        error <= bound,
        "gdtrib {:?}: {got:?}, expected {want:?}, error {error:e}, bound {bound:e}",
        r.args
    );
    error / bound
}

/// Where an `f64` row lies, for the reported worst cases.
fn region(r: &Row) -> &'static str {
    let (a, p, x) = (r.args[0].0, r.args[1].0, r.args[2].0);
    let b = r.reference.0;
    if !b.is_finite() || b == 0.0 {
        "boundary"
    } else if a * x < 2f64.powi(-800) {
        "a x below 2^-800"
    } else if b < 2f64.powi(-200) {
        "shape below 2^-200"
    } else if b >= 1e3 {
        "shape 1e3 and above"
    } else if tail((p, r.args[1].1)).1 {
        "p above 1/2"
    } else {
        "p at most 1/2"
    }
}

fn run<T: Real>(name: &str, rows: &[Row], wide: bool) {
    let mut worst = std::collections::BTreeMap::<&str, (usize, f64)>::new();
    let mut failures = Vec::new();
    for r in rows {
        let got = eval::<T>(r);
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(r, got, wide))) {
            Ok(ratio) => {
                let entry = worst.entry(region(r)).or_default();
                entry.0 += 1;
                entry.1 = entry.1.max(ratio);
            }
            Err(_) => failures.push(format!("{:?}: {got:?} / {:?}", r.args, r.reference)),
        }
    }
    for (region, (count, ratio)) in &worst {
        println!("{name}, {region}: {count} rows, max error/bound {ratio:.3}");
    }
    assert!(
        failures.is_empty(),
        "{name}: {} rows outside the bound, first: {:#?}",
        failures.len(),
        &failures[..failures.len().min(20)]
    );
}

#[test]
fn f64_matches_mpmath() {
    let rows: Vec<Row> = main_rows().into_iter().filter(f64_row).collect();
    assert_eq!(rows.len(), 808);
    run::<f64>("f64", &rows, false);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath() {
    let rows = main_rows();
    assert_eq!(
        (rows.len(), rows.iter().filter(|r| !f64_row(r)).count()),
        (933, 125)
    );
    run::<xprec::Df64>("Df64", &rows, true);
}

#[test]
fn boundary_values_match_the_contract() {
    let rows = special_rows();
    assert_eq!(rows.len(), 7 * 8 * 7);
    run::<f64>("f64 special", &rows, false);
    #[cfg(feature = "xprec")]
    run::<xprec::Df64>("Df64 special", &rows, true);
}

/// SciPy parity, on every row outside the class that the generator names:
/// `None` if the row has no parity, else whether it agrees.
fn parity(r: &Row) -> Option<bool> {
    let Some(scipy) = r.scipy else {
        assert!(!f64_row(r), "missing binary64 parity: {:?}", r.args);
        return None;
    };
    if !r.note.is_empty() {
        return None;
    }
    let got = eval::<f64>(r);
    let relative = (2.0 * relative_bound(r, false)).max(2e-12);
    Some(refdata::same(got, scipy) || (got - scipy).abs() <= relative * scipy.abs() + 4.0 * TINY)
}

/// The inputs where SciPy 1.16.3 is wrong (`docs/upstream-issues.md`).
fn known_scipy_differences() -> Vec<[u64; 3]> {
    data_lines(include_str!("data/gdtrib_scipy_differences.csv"))
        .map(|line| {
            let mut f = line.split(',').map(|v| v.parse::<f64>());
            std::array::from_fn(|_| f.next().unwrap().unwrap().to_bits())
        })
        .collect()
}

/// Outside the listed inputs every row agrees with SciPy; every listed input
/// occurs and differs, so the list can hold no unneeded exemption.
#[test]
fn f64_matches_scipy() {
    let known = known_scipy_differences();
    assert_eq!(known.len(), 61);
    let mut compared = 0;
    let mut differing = Vec::new();
    for r in main_rows()
        .iter()
        .chain(&special_rows())
        .filter(|r| f64_row(r))
    {
        if let Some(agrees) = parity(r) {
            compared += 1;
            if !agrees {
                differing.push(r.args.map(|v| v.0));
            }
        }
    }
    println!("{compared} rows compared with SciPy");
    assert!(compared > 1000, "{compared}");
    let bits = |args: &[f64; 3]| args.map(f64::to_bits);
    let unlisted: Vec<_> = differing
        .iter()
        .filter(|a| !known.contains(&bits(a)))
        .collect();
    assert!(
        unlisted.is_empty(),
        "[a, p, x] that differ from SciPy: {unlisted:?}"
    );
    let unneeded: Vec<_> = known
        .iter()
        .filter(|k| !differing.iter().any(|a| bits(a) == **k))
        .map(|k| k.map(f64::from_bits))
        .collect();
    assert!(
        unneeded.is_empty(),
        "listed [a, p, x] that agree with SciPy: {unneeded:?}"
    );
}

#[test]
fn every_xsref_input_has_mathematical_and_original_parity_checks() {
    let rows = xsref_rows();
    let inputs: Vec<&str> = data_lines(include_str!("data/gdtrib_xsref_inputs.csv")).collect();
    assert_eq!(rows.len(), 6831);
    assert_eq!(inputs.len(), rows.len());
    for (line, r) in inputs.iter().zip(&rows) {
        let f: Vec<&str> = line.split(',').collect();
        let v = |i: usize| -> f64 { f[i].parse().unwrap() };
        for (i, arg) in r.args.iter().enumerate() {
            assert_eq!(v(i + 1).to_bits(), arg.0.to_bits(), "{line}");
        }
        if !r.note.is_empty() {
            continue;
        }
        // xsref's own tolerance, but no less than the conditioning allows.
        let tolerance = refdata::adjust_tolerance(v(6).min(v(7))).max(relative_bound(r, false));
        let (got, desired) = (eval::<f64>(r), v(4));
        assert!(
            refdata::extended_relative_error(got, desired) <= tolerance,
            "xsref row {line}: {got:e}, tolerance {tolerance:e}"
        );
    }
    run::<f64>("f64 xsref", &rows, false);
    #[cfg(feature = "xprec")]
    run::<xprec::Df64>("Df64 xsref", &rows, true);
}

/// `gdtr(a, gdtrib(a, p, x), x)` gives `p` back, in the smaller tail.
fn round_trips<T: Real>(name: &str, rows: &[Row], wide: bool) {
    let mut count = 0;
    let mut worst = 0.0_f64;
    for r in rows {
        let b = r.reference.0;
        // Not for boundary rows, subnormal shapes, or shapes so large that the
        // distribution is narrower than their spacing (K below the epsilon).
        let (t, upper) = tail(r.args[1]);
        if !(b.is_finite() && b >= f64::MIN_POSITIVE && r.k > 1e-10 && t > 0.0) {
            continue;
        }
        let [a, p, x] = r.args.map(|(h, l)| T::from_dd(h, l));
        let target = if upper { T::one() - p } else { p };
        let got = gdtrib(a, p, x);
        let back = if upper {
            gdtrc(a, got, x)
        } else {
            gdtr(a, got, x)
        };
        let (kernel, eps, rounding) = budget(t, wide);
        let product = if wide { 64.0 } else { 32.0 };
        let bound = t * (2.0 * kernel + (product * eps * r.s + rounding + 4.0 * TINY / b) / r.k)
            + 4.0 * TINY;
        let error = (back - target).abs().approx_f64();
        assert!(
            error <= bound,
            "{name} round trip {:?}: {back:?} for {target:?}, error {error:e}, bound {bound:e}",
            r.args
        );
        worst = worst.max(error / bound);
        count += 1;
    }
    println!("{name}: {count} round trips, max error/bound {worst:.3}");
    assert!(count > 500);
}

#[test]
fn f64_round_trips() {
    let rows: Vec<Row> = main_rows().into_iter().filter(f64_row).collect();
    round_trips::<f64>("f64", &rows, false);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_round_trips() {
    round_trips::<xprec::Df64>("Df64", &main_rows(), true);
}

#[test]
fn scipy_regressions() {
    // test_basic.py TestCephes.test_gdtrib only calls gdtrib(1, 0, 1).
    assert_eq!(gdtrib(1.0, 0.0, 1.0_f64), f64::INFINITY);
    // test_cdflib.py test_nonfinite / test_nan_propagation for ("gdtrib", 3).
    for i in 0..3 {
        let mut v = [0.5_f64; 3];
        v[i] = f64::NAN;
        assert!(gdtrib(v[0], v[1], v[2]).is_nan());
    }
    // test_cdflib.py test_gdtrib inverts P over a in (0, 100], x in (0, 1000]
    // with rtol 1e-5.
    for a in [1e-3, 0.5, 1.0, 7.0, 100.0] {
        for b in [0.01, 0.5, 1.0, 5.0, 50.0] {
            for x in [1e-3, 0.5, 2.0, 30.0, 1000.0] {
                let p: f64 = gdtr(a, b, x);
                if p > 1e-12 && p < 1.0 - 1e-6 {
                    let got = gdtrib(a, p, x);
                    assert!(
                        (got - b).abs() <= 1e-5 * b,
                        "gdtrib({a}, {p}, {x}) = {got}, shape {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn an_underflowing_product_keeps_its_shape() {
    // mpmath 1.3.0: the root of P(b, 1e-400) = 1/2 is near ln(1/2)/ln(1e-400);
    // xsf and SciPy 1.16.3 return 0. The reference is the table's row.
    let r = main_rows()
        .into_iter()
        .find(|r| r.args == [(1e-200, 0.0), (0.5, 0.0), (1e-200, 0.0)])
        .unwrap();
    assert_eq!(r.note, "ax-below-normal");
    assert_eq!(r.scipy, Some(0.0));
    check(&r, gdtrib(1e-200, 0.5, 1e-200_f64), false);
}

#[test]
fn comparison_rejects_wrong_results() {
    let r = main_rows()
        .into_iter()
        .find(|r| f64_row(r) && r.reference.0 > 0.5 && r.reference.0 < 10.0 && r.note.is_empty())
        .unwrap();
    let b = r.reference.0;
    check(&r, b, false);
    for got in [0.0, -b, f64::INFINITY, f64::NAN, b * (1.0 + 1e-10)] {
        assert!(std::panic::catch_unwind(|| check(&r, got, false)).is_err());
    }
    #[cfg(feature = "xprec")]
    {
        let r = main_rows()
            .into_iter()
            .find(|r| r.reference.0 > 0.5 && r.reference.0 < 10.0 && r.reference.1 != 0.0)
            .unwrap();
        // The f64 rounding of the root is not a double-double result.
        let wrong = xprec::Df64::new(r.reference.0);
        assert!(std::panic::catch_unwind(|| check(&r, wrong, true)).is_err());
    }
}
