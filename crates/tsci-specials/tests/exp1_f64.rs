//! Binary64 E1 boundary and accuracy checks for the public API.
//!
//! The fixture stores exact input bits and outputs rounded by mpmath at 120 decimal digits. It
//! covers the interpolation and rescaling switches, the floating-point range boundaries, and
//! the point where the old series missed the four-ULP target. See scripts/gen_exp1_f64.py.

use tsci_specials::{exp1, expi, expn, scaled_exp1};

fn from_hex_bits(field: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(field, 16).unwrap())
}

fn assert_positive_result(got: f64, reference: f64, normal_ulps: u64, x: f64) {
    assert!(
        got.is_finite() && got.is_sign_positive(),
        "x={x:e}, expected positive result, got {got:e}"
    );
    assert_eq!(got == 0.0, reference == 0.0, "zero boundary at x={x:e}");
    let error = got.to_bits().abs_diff(reference.to_bits());
    let bound = if reference.is_normal() {
        normal_ulps
    } else {
        1
    };
    assert!(
        error <= bound,
        "x={x:e}, got {got:e}, reference {reference:e}, error {error} ULP (bound {bound})"
    );
}

#[test]
fn exp1_matches_mpmath_across_switches_and_underflow() {
    let rows = include_str!("data/exp1_f64.csv");
    for row in rows.lines().filter(|line| !line.starts_with('#')).skip(1) {
        let mut fields = row.split(',');
        let x = from_hex_bits(fields.next().unwrap());
        let reference = from_hex_bits(fields.next().unwrap());
        assert_positive_result(exp1(x), reference, 4, x);
        assert_positive_result(-expi(-x), reference, 4, x);
        let scaled = fields.next().unwrap();
        if !scaled.is_empty() {
            assert_positive_result(scaled_exp1(x), from_hex_bits(scaled), 6, x);
        }
    }
}

#[test]
fn exp1_preserves_real_special_values() {
    for zero in [0.0_f64, -0.0] {
        assert_eq!(exp1(zero), f64::INFINITY);
    }
    assert_eq!(exp1(f64::INFINITY).to_bits(), 0);
    for x in [-f64::from_bits(1), -1.0, f64::NEG_INFINITY, f64::NAN] {
        assert!(exp1(x).is_nan());
    }
}

#[test]
fn expn_order_one_matches_e1() {
    let rows = include_str!("data/exp1_f64.csv");
    for row in rows.lines().filter(|line| !line.starts_with('#')).skip(1) {
        let mut fields = row.split(',');
        let x = from_hex_bits(fields.next().unwrap());
        let reference = from_hex_bits(fields.next().unwrap());
        let got = expn(1, x);
        assert_positive_result(got, reference, 4, x);
        assert_eq!(got.to_bits(), exp1(x).to_bits(), "x={x:e}");
    }
    for x in [0.0_f64, -0.0] {
        assert_eq!(expn(1, x), f64::INFINITY);
    }
    assert_eq!(expn(1, f64::INFINITY).to_bits(), 0);
    for x in [-f64::from_bits(1), -1.0, f64::NEG_INFINITY, f64::NAN] {
        assert!(expn(1, x).is_nan());
    }
}

#[test]
fn scaled_exp1_matches_mpmath_across_switches_and_tends_to_one() {
    let rows = include_str!("data/scaled_exp1_f64.csv");
    for row in rows.lines().filter(|line| !line.starts_with('#')).skip(1) {
        let (x, reference) = row.split_once(',').unwrap();
        let x = from_hex_bits(x);
        let reference = from_hex_bits(reference);
        let got = scaled_exp1(x);
        assert_positive_result(got, reference, 2, x);
        assert!(got <= 1.0, "x={x:e}, got {got:e}");
        if x >= 2.0_f64.powi(54) {
            assert_eq!(got, 1.0, "x={x:e}");
        }
    }
}

#[test]
fn scaled_exp1_preserves_real_special_values() {
    for zero in [0.0_f64, -0.0] {
        assert_eq!(scaled_exp1(zero).to_bits(), 0);
    }
    assert_eq!(scaled_exp1(f64::INFINITY), 1.0);
    for x in [-f64::from_bits(1), -1.0, f64::NEG_INFINITY, f64::NAN] {
        assert!(scaled_exp1(x).is_nan());
    }
}
