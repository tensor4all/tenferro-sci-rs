//! Sealed value trait for real and complex integrands.

use std::f64::consts::PI;

pub use num_complex::Complex;

use crate::logsumexp::{
    logsumexp_complex, logsumexp_complex_shifted, logsumexp_real, logsumexp_real_shifted,
};

/// Double-precision complex scalar (`Complex<f64>`).
///
/// # Examples
///
/// ```
/// use tsci_integrate::c64;
///
/// let z = c64::new(1.0, 2.0);
/// assert_eq!(z.re, 1.0);
/// assert_eq!(z.im, 2.0);
/// ```
#[allow(non_camel_case_types)]
pub type c64 = Complex<f64>;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for super::Complex<f64> {}
}

/// Sealed trait for integrand output types supported by [`crate::tanhsinh`] and
/// [`crate::TanhSinhState`]: `f64` and [`Complex<f64>`].
///
/// # Examples
///
/// ```
/// use tsci_integrate::{c64, tanhsinh, TanhSinhConfig};
///
/// let real = tanhsinh(|x: f64| x * x, 0.0, 1.0, &TanhSinhConfig::default())?;
/// assert!((real.integral - 1.0 / 3.0).abs() < 1e-12);
///
/// let complex = tanhsinh(|x: f64| c64::new(0.0, x).exp(), 0.0, std::f64::consts::FRAC_PI_4, &TanhSinhConfig::default())?;
/// assert!((complex.integral.re - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
pub trait QuadratureValue: sealed::Sealed + Copy + Default + PartialEq + std::fmt::Debug {
    #[doc(hidden)]
    const SUPPORTS_REVERSED_LOG: bool;
    #[doc(hidden)]
    fn zero() -> Self;
    #[doc(hidden)]
    fn neg_inf() -> Self;
    #[doc(hidden)]
    fn nan() -> Self;
    #[doc(hidden)]
    fn is_nan_val(self) -> bool;
    #[doc(hidden)]
    fn is_finite_val(self) -> bool;
    #[doc(hidden)]
    fn real_part(self) -> f64;
    #[doc(hidden)]
    fn abs_val(self) -> f64;
    #[doc(hidden)]
    fn add_real(self, r: f64) -> Self;
    #[doc(hidden)]
    fn scale_real(self, r: f64) -> Self;
    #[doc(hidden)]
    fn add_val(self, other: Self) -> Self;
    #[doc(hidden)]
    fn sub_val(self, other: Self) -> Self;
    #[doc(hidden)]
    fn neg_val(self) -> Self;
    #[doc(hidden)]
    fn add_i_pi(self) -> Self;
    #[doc(hidden)]
    fn to_complex(self) -> Complex<f64>;
    #[doc(hidden)]
    fn logsumexp_slice(values: &[Self]) -> Self;
    #[doc(hidden)]
    fn logsumexp_shifted_slice(values: &[Self], shift: f64) -> Self;
    #[doc(hidden)]
    fn logsumexp_pair(a: Self, b: Self) -> Self;
}

impl QuadratureValue for f64 {
    const SUPPORTS_REVERSED_LOG: bool = false;
    fn zero() -> Self {
        0.0
    }
    fn neg_inf() -> Self {
        f64::NEG_INFINITY
    }
    fn nan() -> Self {
        f64::NAN
    }
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
    fn real_part(self) -> f64 {
        self
    }
    fn abs_val(self) -> f64 {
        self.abs()
    }
    fn add_real(self, r: f64) -> Self {
        self + r
    }
    fn scale_real(self, r: f64) -> Self {
        self * r
    }
    fn add_val(self, other: Self) -> Self {
        self + other
    }
    fn sub_val(self, other: Self) -> Self {
        self - other
    }
    fn neg_val(self) -> Self {
        -self
    }
    fn add_i_pi(self) -> Self {
        self
    }
    fn to_complex(self) -> Complex<f64> {
        Complex::new(self, 0.0)
    }
    fn logsumexp_slice(values: &[Self]) -> Self {
        logsumexp_real(values)
    }
    fn logsumexp_shifted_slice(values: &[Self], shift: f64) -> Self {
        logsumexp_real_shifted(values, shift)
    }
    fn logsumexp_pair(a: Self, b: Self) -> Self {
        logsumexp_real(&[a, b])
    }
}

impl QuadratureValue for Complex<f64> {
    const SUPPORTS_REVERSED_LOG: bool = true;
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }
    fn neg_inf() -> Self {
        Complex::new(f64::NEG_INFINITY, 0.0)
    }
    fn nan() -> Self {
        Complex::new(f64::NAN, f64::NAN)
    }
    fn is_nan_val(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }
    fn is_finite_val(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn real_part(self) -> f64 {
        self.re
    }
    fn abs_val(self) -> f64 {
        self.norm()
    }
    fn add_real(self, r: f64) -> Self {
        Complex::new(self.re + r, self.im)
    }
    fn scale_real(self, r: f64) -> Self {
        Complex::new(self.re * r, self.im * r)
    }
    fn add_val(self, other: Self) -> Self {
        self + other
    }
    fn sub_val(self, other: Self) -> Self {
        self - other
    }
    fn neg_val(self) -> Self {
        -self
    }
    fn add_i_pi(self) -> Self {
        Complex::new(self.re, self.im + PI)
    }
    fn to_complex(self) -> Complex<f64> {
        self
    }
    fn logsumexp_slice(values: &[Self]) -> Self {
        logsumexp_complex(values)
    }
    fn logsumexp_shifted_slice(values: &[Self], shift: f64) -> Self {
        logsumexp_complex_shifted(values, shift)
    }
    fn logsumexp_pair(a: Self, b: Self) -> Self {
        logsumexp_complex(&[a, b])
    }
}
