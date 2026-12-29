//! Tests of the private steps: the chopping rule on its own, and what the off-grid check is for.

use super::fit::{adapt, standard_chop};
use super::grid::{checked_byte_len, checked_grid_elements, Interval};
use super::nd::{gradient_work_elements, value_work_elements};
use super::scaled::{Scaled, ScaledF64};
use super::{ChebyshevConfig, ChebyshevError};
use crate::c64;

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

#[test]
fn checked_byte_limits_match_isize_max() {
    let max_f64 = (isize::MAX as usize) / core::mem::size_of::<f64>();
    assert_eq!(checked_byte_len::<f64>(max_f64, "test"), Ok(max_f64));
    assert!(matches!(
        checked_byte_len::<f64>(max_f64 + 1, "test"),
        Err(ChebyshevError::SizeOverflow {
            subject: "test",
            ..
        })
    ));

    let max_c64 = (isize::MAX as usize) / core::mem::size_of::<c64>();
    assert_eq!(checked_byte_len::<c64>(max_c64, "test"), Ok(max_c64));
    assert!(matches!(
        checked_byte_len::<c64>(max_c64 + 1, "test"),
        Err(ChebyshevError::SizeOverflow {
            subject: "test",
            ..
        })
    ));

    // Five axes of degree 4095 => 4096^5 = 2^60 elements => 2^63 bytes > isize::MAX
    assert!(matches!(
        checked_grid_elements::<f64>(&[4095; 5], 1),
        Err(ChebyshevError::SizeOverflow {
            subject: "grid buffer",
            ..
        })
    ));

    // Gradient output and work buffer sizing
    let huge_batch = max_f64 / 4;
    let grad_elems = huge_batch * 5; // exceeds max_f64
    assert!(matches!(
        checked_byte_len::<f64>(grad_elems, "gradient output"),
        Err(ChebyshevError::SizeOverflow {
            subject: "gradient output",
            ..
        })
    ));
    let work_val = value_work_elements(5, huge_batch).unwrap();
    assert!(matches!(
        checked_byte_len::<f64>(work_val, "work buffer"),
        Err(ChebyshevError::SizeOverflow {
            subject: "work buffer",
            ..
        })
    ));
    let work_grad = gradient_work_elements(5, huge_batch / 2).unwrap();
    assert!(matches!(
        checked_byte_len::<f64>(work_grad, "work buffer"),
        Err(ChebyshevError::SizeOverflow {
            subject: "work buffer",
            ..
        })
    ));

    // Scaled<T> buffers (derivative, integral, ND scaled_out) and ScaledF64 coordinate buffers
    let max_scaled = (isize::MAX as usize) / core::mem::size_of::<Scaled<f64>>();
    assert_eq!(
        checked_byte_len::<Scaled<f64>>(max_scaled, "derivative work buffer"),
        Ok(max_scaled)
    );
    assert!(matches!(
        checked_byte_len::<Scaled<f64>>(max_scaled + 1, "derivative work buffer"),
        Err(ChebyshevError::SizeOverflow {
            subject: "derivative work buffer",
            ..
        })
    ));
    assert!(matches!(
        checked_byte_len::<Scaled<f64>>(max_scaled + 1, "integral work buffer"),
        Err(ChebyshevError::SizeOverflow {
            subject: "integral work buffer",
            ..
        })
    ));
    let max_coord = (isize::MAX as usize) / core::mem::size_of::<ScaledF64>();
    assert_eq!(
        checked_byte_len::<ScaledF64>(max_coord, "point coordinates"),
        Ok(max_coord)
    );
    assert!(matches!(
        checked_byte_len::<ScaledF64>(max_coord + 1, "point coordinates"),
        Err(ChebyshevError::SizeOverflow {
            subject: "point coordinates",
            ..
        })
    ));
}

#[test]
fn to_unit_scaled_preserves_extreme_coordinates() {
    let c = 2.0_f64.powi(1023);
    let sub = f64::from_bits(1);

    // Wide symmetric interval with tiny x
    let iv_wide = Interval::new(-c, c).unwrap();
    let t = iv_wide.to_unit_scaled(2.0_f64.powi(-100)).unwrap();
    assert_eq!(t.mul_f64(c).to_f64(), 2.0_f64.powi(-100));
    assert_eq!(iv_wide.to_unit_scaled(0.0).unwrap().to_f64(), 0.0);
    assert_eq!(iv_wide.to_unit_scaled(-c).unwrap().to_f64(), -1.0);
    assert_eq!(iv_wide.to_unit_scaled(c).unwrap().to_f64(), 1.0);

    // 1-ulp apart intervals at normal and subnormal scales
    let iv_ulp = Interval::new(1.0, 1.0 + f64::EPSILON).unwrap();
    assert_eq!(iv_ulp.to_unit_scaled(1.0).unwrap().to_f64(), -1.0);
    assert_eq!(
        iv_ulp.to_unit_scaled(1.0 + f64::EPSILON).unwrap().to_f64(),
        1.0
    );

    let iv_sub = Interval::new(sub, f64::from_bits(2)).unwrap();
    assert_eq!(iv_sub.to_unit_scaled(sub).unwrap().to_f64(), -1.0);
    assert_eq!(
        iv_sub.to_unit_scaled(f64::from_bits(2)).unwrap().to_f64(),
        1.0
    );

    // TwoSum preserves exact (hi, lo) for non-overlapping and adjacent values
    let (hi, lo) = ScaledF64::from_f64(1.0).two_sum(ScaledF64::from_f64(2.0_f64.powi(-100)));
    assert_eq!(hi.to_f64(), 1.0);
    assert_eq!(lo.to_f64(), 2.0_f64.powi(-100));
}
