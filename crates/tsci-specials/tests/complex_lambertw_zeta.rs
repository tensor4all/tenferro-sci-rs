//! The complex `lambertw` next to its branch point `-1/e` and the complex `riemann_zeta` where
//! Borwein's sum loses digits (#354), against `tests/data/complex_lambertw_zeta.csv`
//! (`scripts/gen_complex_lambertw_zeta.py`: mpmath, two methods).

#[path = "../src/refdata.rs"]
mod refdata;

use num_complex::Complex;
use refdata::{error, error_complex};
use tsci_specials::complex::{lambertw, riemann_zeta};
use tsci_specials::Real;

type Pair = (f64, f64);

struct Row {
    func: String,
    z: (Pair, Pair),
    k: i64,
    reference: (Pair, Pair),
    kind: String,
    line: usize,
}

fn rows() -> Vec<Row> {
    let mut rows = Vec::new();
    for (i, l) in include_str!("data/complex_lambertw_zeta.csv")
        .lines()
        .enumerate()
    {
        if l.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = l.split(',').collect();
        assert_eq!(f.len(), 11, "line {}", i + 1);
        let pair = |j: usize| {
            (
                f[j].parse().expect("number"),
                f[j + 1].parse().expect("number"),
            )
        };
        rows.push(Row {
            func: f[0].to_string(),
            z: (pair(1), pair(3)),
            k: f[5].parse().expect("branch"),
            reference: (pair(6), pair(8)),
            kind: f[10].to_string(),
            line: i + 1,
        });
    }
    rows
}

/// Checks every row that `T` can represent. The error is relative to the modulus, for zeta to
/// `max(|zeta|, 1)` (it has zeros). Returns the number of rows checked.
fn check<T: Real>(two_words: bool, lambertw_tol: f64, zeta_tol: f64) -> usize {
    let mut failures = Vec::new();
    let mut checked = 0;
    for r in rows() {
        let ((re, re_lo), (im, im_lo)) = r.z;
        if !two_words && (re_lo != 0.0 || im_lo != 0.0) {
            continue;
        }
        checked += 1;
        let z = Complex::new(T::from_dd(re, re_lo), T::from_dd(im, im_lo));
        let (got, tol, floor) = match r.func.as_str() {
            "lambertw" => (lambertw(z, r.k, 1e-8), lambertw_tol, 0.0),
            "riemann_zeta" => (riemann_zeta(z), zeta_tol, 1.0),
            other => panic!("{other}"),
        };
        let e = if r.kind == "pole_components" {
            // the pole exceeds the finite part by up to 1e308: compare each component
            let (re, im) = r.reference;
            error(got.re, re, 0.0).max(error(got.im, im, 0.0))
        } else {
            error_complex(got, r.reference, floor)
        };
        if e.is_nan() || e > tol {
            failures.push(format!(
                "{} {} line {} z={:?} k={}: ({:e}, {:e}), reference {:?}, error {e:e} > {tol:e}",
                r.func,
                r.kind,
                r.line,
                r.z,
                r.k,
                got.re.approx_f64(),
                got.im.approx_f64(),
                r.reference
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checked} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
    checked
}

/// Both functions in `f64`. The old kernels fail 1e-15 for `lambertw` by up to 1e-8 (and NaN)
/// and the zeta bound by up to 6e3.
#[test]
fn f64_matches_reference() {
    assert!(check::<f64>(false, 1e-15, 1e-13) > 700);
}

/// `lambertw` in double-double, also for inputs that differ from `-1/e` only in the low word;
/// `riemann_zeta` is the documented `f64` fallback.
#[cfg(feature = "xprec")]
#[test]
fn df64_matches_reference() {
    assert!(check::<xprec::Df64>(true, 1e-30, 1e-13) > 700);
}

/// `zeta(1 + iy) = γ - i/y + O(y)` overflows only where `1/y` does, and only in that component.
fn check_overflow_at_pole<T: Real>() {
    for y in [5e-309, -5e-309, 5e-324, -5e-324] {
        let w = riemann_zeta(Complex::new(T::one(), T::from_dd(y, 0.0)));
        assert!(
            (w.re.approx_f64() - core::f64::consts::EULER_GAMMA).abs() < 1e-13,
            "y={y:e}: {:e}",
            w.re.approx_f64()
        );
        assert_eq!(w.im.approx_f64(), -f64::INFINITY.copysign(y), "y={y:e}");
    }
}

#[test]
fn zeta_overflows_only_in_the_imaginary_part_at_the_pole() {
    check_overflow_at_pole::<f64>();
    #[cfg(feature = "xprec")]
    check_overflow_at_pole::<xprec::Df64>();
}

/// The sum used to run forever where its terms are NaN.
#[test]
fn zeta_returns_for_infinite_and_huge_imaginary_parts() {
    for x in [
        -20.0,
        -2.0,
        0.5,
        1.0,
        6.999999999999999,
        7.0,
        49.99999,
        60.0,
    ] {
        for y in [f64::INFINITY, f64::MAX] {
            for y in [y, -y] {
                let w = riemann_zeta(Complex::new(x, y));
                assert!(w.re.is_nan() || !y.is_infinite(), "zeta({x} + {y}i) = {w}");
            }
        }
    }
}
