//! Tests of the private steps: the chopping rule on its own, and what the off-grid check is for.

use super::fit::{adapt, standard_chop};
use super::grid::Interval;
use super::ChebyshevConfig;

/// The five examples in the header of chebfun's `standardChop.m` (commit `7574c776`), which its authors give with the results.
#[test]
fn standard_chop_reproduces_the_examples_of_its_source() {
    let coefficients = |noise: f64| -> Vec<f64> {
        (1..=50)
            .map(|k| (10f64.powi(-k) + noise * ((k * k) as f64).cos()).abs())
            .collect()
    };
    let eps = f64::EPSILON;
    assert_eq!(standard_chop(&coefficients(0.0), eps), 18);
    assert_eq!(standard_chop(&coefficients(1e-16), eps), 15);
    assert_eq!(standard_chop(&coefficients(1e-13), eps), 13);
    assert_eq!(standard_chop(&coefficients(1e-10), eps), 50);
    assert_eq!(standard_chop(&coefficients(1e-10), 1e-10), 10);
}

#[test]
fn standard_chop_edge_cases() {
    let eps = f64::EPSILON;
    // fewer than 17 coefficients are never cut, a zero vector and a tolerance of 1 leave one
    assert_eq!(standard_chop(&[1.0; 16], eps), 16);
    assert_eq!(standard_chop(&[0.0; 17], eps), 1);
    assert_eq!(standard_chop(&[1.0; 17], 1.0), 1);
    // an exact polynomial of degree 2 keeps its three coefficients
    let mut c = [0.0; 17];
    c[..3].copy_from_slice(&[1.0, 0.0, 0.25]);
    assert_eq!(standard_chop(&c, eps), 3);
    // tolerances whose power underflows, and coefficients that never decay
    assert_eq!(standard_chop(&[1.0; 33], 1e-300), 33);
    assert_eq!(standard_chop(&[1.0; 33], f64::from_bits(1)), 33);
}

/// `T_128` is 1 at every point of degree 16. Only the two off-grid points tell it from a constant.
#[test]
fn the_off_grid_check_resolves_t128() {
    let interval = Interval::new(-1.0, 1.0).unwrap();
    let config = ChebyshevConfig::default();
    let t128 = |x: f64, out: &mut [f64]| out[0] = (128.0 * x.acos()).cos();

    let checked = adapt(t128, interval, &[], &config, true).unwrap();
    assert!(checked.report().unwrap().converged);
    assert_eq!(checked.degree(), 128);
    assert!((checked.coefficients()[128] - 1.0).abs() < 1e-12);

    // negative control: without the check the answer is the constant 1, reported as converged
    let unchecked = adapt(t128, interval, &[], &config, false).unwrap();
    assert!(unchecked.report().unwrap().converged);
    assert_eq!(unchecked.degree(), 0);
    assert!((unchecked.coefficients()[0] - 1.0).abs() < 1e-12);
}
