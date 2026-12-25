//! `betaincinv`, `betainccinv` and `fdtri` at a tiny shape (#319), and with both
//! shapes small including both sides of the switch at 0.25 (#322), against mpmath. References come from
//! `scripts/gen_incomplete_beta_tiny_shape_reference.py`. The bound is the one
//! documented for `betaincinv`.
// `!(error <= bound)` is deliberate: a NaN error must fail.
#![allow(clippy::neg_cmp_op_on_partial_ord)]
use tsci_specials::{betainccinv, betaincinv, fdtri, Real};

const TINY: &str = include_str!("data/incomplete_beta_tiny_shape.csv");
const SMALL: &str = include_str!("data/incomplete_beta_small_shapes.csv");

fn rows(text: &str) -> Vec<[f64; 10]> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
            v.try_into().unwrap()
        })
        .collect()
}

/// Error in units of the documented bound, relative to the nearer endpoint.
fn units<T: Real>(got: T, reference: (f64, f64), complement: (f64, f64), df64: bool) -> f64 {
    let expected = T::from_dd(reference.0, reference.1);
    let tail = reference.0.min(complement.0);
    let (tol, eps, word) = if df64 {
        (3e-29, 2f64.powi(-106), reference.1)
    } else {
        (4e-13, f64::EPSILON, reference.0)
    };
    let min = f64::from_bits(1);
    let storage = 2. * (word.next_up() - word).abs();
    let bound = (tol + 64. * eps * tail.max(min).ln().abs()) * tail + 4. * min + storage;
    (got - expected).abs().approx_f64() / bound
}

fn check<T: Real>(text: &str, at_least: usize, df64: bool) {
    let mut count = 0;
    let mut failed = Vec::new();
    for r in rows(text) {
        if !df64 && (r[1] != 0. || r[3] != 0. || r[5] != 0.) {
            continue;
        }
        count += 1;
        let [a, b, q] = [0, 2, 4].map(|i| T::from_dd(r[i], r[i + 1]));
        let (x, xc) = ((r[6], r[7]), (r[8], r[9]));
        for (name, u) in [
            ("betainccinv", units(betainccinv(a, b, q), x, xc, df64)),
            ("betaincinv", units(betaincinv(b, a, q), xc, x, df64)),
        ] {
            if !(u <= 1.) {
                failed.push(format!("{name} {:?}: {u:.3e} of the bound", &r[..6]));
            }
        }
    }
    assert!(count >= at_least, "{count} rows");
    assert!(
        failed.is_empty(),
        "{} of {} failed:\n{}",
        failed.len(),
        2 * count,
        failed.join("\n")
    );
}

#[test]
fn f64_inverses() {
    check::<f64>(TINY, 256, false);
}

#[test]
fn f64_inverses_with_small_shapes() {
    check::<f64>(SMALL, 300, false);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_inverses() {
    check::<xprec::Df64>(TINY, 401, true);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_inverses_with_small_shapes() {
    check::<xprec::Df64>(SMALL, 900, true);
}

/// The comparison rejects a NaN and an error of twice the bound.
#[test]
fn the_bound_can_fail() {
    let (x, xc) = ((1e-27, 0.), (1., -1e-27));
    let twice = 2. * (4e-13 + 64. * f64::EPSILON * 1e-27_f64.ln().abs());
    assert!(units(1e-27, x, xc, false) <= 1.);
    assert!(!(units(1e-27 * (1. + twice), x, xc, false) <= 1.));
    assert!(!(units(f64::NAN, x, xc, false) <= 1.));
}

/// The `fdtri` call of #319: `x = (a/b) (1-w)/w` with the first reference row,
/// for degrees of freedom `2b` and `2a`. Four units of the relative error of
/// the inverse cover the quotient.
#[test]
fn fdtri_inherits_the_root() {
    let r = rows(TINY)[0];
    let expected = (r[0] / r[2]) * (r[8] / r[6]);
    let bound = 4. * (4e-13 + 64. * f64::EPSILON * r[6].ln().abs());
    let got = fdtri(2. * r[2], 2. * r[0], r[4]);
    assert!((got / expected - 1.).abs() <= bound, "{got:e} {expected:e}");
    #[cfg(feature = "xprec")]
    {
        let [a, b, q] = [r[0], r[2], r[4]].map(xprec::Df64::new);
        let two = xprec::Df64::new(2.);
        let x = xprec::Df64::from_dd(r[6], r[7]);
        let xc = xprec::Df64::from_dd(r[8], r[9]);
        let expected = (a / b) * (xc / x);
        let got = fdtri(two * b, two * a, q);
        let error = (got / expected - xprec::Df64::new(1.)).abs().approx_f64();
        let bound = 4. * (3e-29 + 64. * 2f64.powi(-106) * r[6].ln().abs());
        assert!(error <= bound, "{got:?} {expected:?} {error:e}");
    }
}
