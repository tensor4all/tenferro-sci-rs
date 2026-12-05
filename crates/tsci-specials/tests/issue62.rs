//! Regression tests for tensor4all/tenferro-sci-rs#62: four wrong-value cases.
//!
//! The expected values are mpmath 80-digit values rounded to `f64`.

use core::f64::consts::FRAC_PI_2;
use tsci_specials::{beta, cosdg, cotdg, ellipj, gamma, rgamma, sindg, tandg};

fn assert_rel(got: f64, want: f64, tol: f64) {
    let err = (got - want).abs();
    assert!(
        err <= tol * want.abs(),
        "got {got:e}, want {want:e}, relative error {:e} > {tol:e}",
        err / want.abs()
    );
}

fn assert_abs(got: f64, want: f64, tol: f64) {
    let err = (got - want).abs();
    assert!(
        err <= tol,
        "got {got:e}, want {want:e}, error {err:e} > {tol:e}"
    );
}

/// Subnormal values are checked on their `f64` grid: the tolerance is a few
/// ulps, never a relative tolerance that would hide a zero.
fn assert_ulps(got: f64, want: f64, ulps: u64) {
    assert_eq!(
        got.is_sign_negative(),
        want.is_sign_negative(),
        "got {got:e}, want {want:e}"
    );
    let d = got.to_bits().abs_diff(want.to_bits());
    assert!(d <= ulps, "got {got:e}, want {want:e}, {d} ulp apart");
}

#[test]
fn gamma_and_rgamma_keep_representable_subnormals() {
    // gamma(172) overflows (correctly), but 1/gamma(172) = 8.0579e-310 does not.
    assert!(gamma(172.0).is_infinite());
    assert_ulps(rgamma(172.0), f64::from_bits(0x9455_373a_92f4), 2);

    // The reflection used to form pi/(q sin(pi q) Gamma(q)), where the
    // product overflows although the quotient does not.
    assert_ulps(gamma(-171.5), f64::from_bits(0x238e_e05c_879e), 2);
    assert!(rgamma(-171.5).is_infinite()); // true value overflows
}

#[test]
fn beta_near_negative_integer() {
    assert_rel(beta(-171.5, 1.0), -0.0058309037900874635, 1e-14);
    assert_rel(beta(-171.5, 10.0), 2.153975928082302e-17, 1e-14);
}

#[test]
fn ellipj_near_and_at_m_one() {
    // m == 1: sn = tanh(u), cn = dn = sech(u).
    let (sn, cn, dn, ph) = ellipj(400.0, 1.0);
    assert_eq!(sn, 1.0);
    assert_rel(cn, 3.8303391934280114e-174, 1e-14);
    assert_rel(dn, 3.8303391934280114e-174, 1e-14);
    assert_eq!(ph, FRAC_PI_2);

    // The expansion in 1 - m is invalid at u = 400; the AGM is accurate in
    // absolute terms here (the tiny cn and dn have a large condition number).
    let (sn, cn, dn, ph) = ellipj(400.0, 0.9999999999);
    assert_abs(sn, -0.999999999999225, 2e-15);
    assert_abs(cn, 1.2450612375216061e-6, 1e-15);
    assert_abs(dn, 1.0077211209410117e-5, 1e-15);
    assert_abs(ph, 48.69468737570303, 1e-13);
}

#[test]
fn degree_functions_reduce_large_finite_arguments() {
    // 1e20 mod 360 = 280, so cosdg(1e20) = cos(280 degrees).
    assert_rel(cosdg(1e20), 0.17364817766693036, 4e-16);
    assert_rel(sindg(4503599627370496.0), 0.27563735581699916, 4e-16);
    assert_rel(tandg(1e20), -5.671281819617709, 1e-14);
    assert_rel(cotdg(1e20), -0.17632698070846498, 1e-14);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_issue62() {
    use tsci_specials::Real;
    use xprec::Df64;

    fn t(x: f64) -> Df64 {
        <Df64 as Real>::from_dd(x, 0.0)
    }

    assert_rel(
        tsci_specials::rgamma(t(172.0)).approx_f64(),
        8.05790039644312e-310,
        1e-13,
    );
    assert_rel(
        tsci_specials::gamma(t(-171.5)).approx_f64(),
        1.9316265431712e-310,
        1e-13,
    );
    assert_rel(
        tsci_specials::beta(t(-171.5), t(1.0)).approx_f64(),
        -0.0058309037900874635,
        1e-14,
    );
    assert_rel(
        tsci_specials::beta(t(-171.5), t(10.0)).approx_f64(),
        2.153975928082302e-17,
        1e-14,
    );

    let (sn, cn, dn, ph) = tsci_specials::ellipj(t(400.0), t(1.0));
    assert_rel(sn.approx_f64(), 1.0, 1e-14);
    assert_rel(cn.approx_f64(), 3.8303391934280114e-174, 1e-13);
    assert_rel(dn.approx_f64(), 3.8303391934280114e-174, 1e-13);
    assert_rel(ph.approx_f64(), FRAC_PI_2, 1e-14);

    let (sn, cn, dn, ph) = tsci_specials::ellipj(t(400.0), t(0.9999999999));
    assert_abs(sn.approx_f64(), -0.999999999999225, 1e-14);
    assert_abs(cn.approx_f64(), 1.2450612375216061e-6, 1e-15);
    assert_abs(dn.approx_f64(), 1.0077211209410117e-5, 1e-15);
    assert_abs(ph.approx_f64(), 48.69468737570303, 1e-13);

    assert_rel(
        tsci_specials::cosdg(t(1e20)).approx_f64(),
        0.17364817766693036,
        1e-14,
    );
    assert_rel(
        tsci_specials::sindg(t(4503599627370496.0)).approx_f64(),
        0.27563735581699916,
        1e-14,
    );
    assert_rel(
        tsci_specials::tandg(t(1e20)).approx_f64(),
        -5.671281819617709,
        1e-14,
    );
    assert_rel(
        tsci_specials::cotdg(t(1e20)).approx_f64(),
        -0.17632698070846498,
        1e-14,
    );
}
