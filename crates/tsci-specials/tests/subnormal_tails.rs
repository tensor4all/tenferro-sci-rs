//! `#60`: tails whose true value is subnormal must not flush to zero.
//!
//! Truth values are mpmath 1.4.1 (60 digits) rounded to f64; the tolerance is
//! in ulps of the subnormal grid, 2^-1074 (relative error is meaningless there).

#![allow(clippy::excessive_precision)] // subnormal truths are quoted at 16 digits

use tsci_specials::{erfc, expit, ndtr, owens_t};

const SUB_ULP: f64 = f64::from_bits(1);

fn sub_ulps(got: f64, truth: f64) -> f64 {
    (got - truth).abs() / SUB_ULP
}

#[test]
fn erfc_27_is_subnormal_not_zero() {
    assert!(sub_ulps(erfc(27.0), 5.237048923789256e-319) <= 1.0);
    assert!(sub_ulps(erfc(27.2), 1.0189049142703e-323) <= 1.0);
    assert_eq!(erfc(27.3), 0.0);
    assert_eq!(erfc(-27.0), 2.0);
    // 26.65 > sqrt(ln f64::MAX): the old guard returned 0 here.
    assert!(sub_ulps(erfc(26.65), 7.5807114770387934e-311) <= 1.0);
}

#[test]
fn ndtr_minus_38_is_subnormal_not_zero() {
    assert!(sub_ulps(ndtr(-38.0), 2.885428360068784e-316) <= 1.0);
    assert!(sub_ulps(ndtr(-38.4), 6.601599854326768e-323) <= 1.0);
    assert_eq!(ndtr(-38.6), 0.0);
    assert_eq!(ndtr(38.0), 1.0);
}

#[test]
fn expit_minus_710_is_subnormal_not_zero() {
    assert!(sub_ulps(expit(-710.0), 4.47628622567513e-309) <= 1.0);
    assert!(sub_ulps(expit(-740.0), 4.188739880048049e-322) <= 1.0);
    assert_eq!(expit(-746.0), 0.0);
    assert_eq!(expit(f64::NEG_INFINITY), 0.0);
}

#[test]
fn owens_t_38_1_is_subnormal_not_zero() {
    // T(h, 1) = Phi(-h) Phi(h) / 2 = 1.442714180034392e-316 at h = 38.
    assert!(sub_ulps(owens_t(38.0, 1.0), 1.442714180034392e-316) <= 1.0);
    assert!(sub_ulps(owens_t(-38.0, 1.0), 1.442714180034392e-316) <= 1.0);
}
