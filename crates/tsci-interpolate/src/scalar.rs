//! The scalar types of the crate: `f64` and `Complex<f64>`.
//!
//! SciPy's `AAA` accepts real and complex `x` and `y`, and works in the dtype `np.result_type(x, y, 1.0)`. The same split is
//! made here by one sealed trait, [`Scalar`], with two implementations. Real data stay in real arithmetic (real SVD, real
//! generalized eigenproblem) exactly as SciPy's do; poles, residues and roots are always `Complex<f64>`.
//!
//! The complex division is numpy's (Smith's algorithm, `loops.c.src`), not `num_complex`'s textbook formula, so that the
//! values at huge or tiny arguments, and the non-finite results at support points that the evaluation patches up, agree with
//! SciPy's.

use core::fmt::Debug;
use core::ops::{Add, Mul, Neg, Sub};

pub use num_complex::Complex;

use crate::linalg;

/// The complex scalar of the crate, `num_complex::Complex<f64>` (the type colmat calls `c64`).
///
/// ```
/// use tsci_interpolate::c64;
///
/// let z = c64::new(1.0, 2.0);
/// assert_eq!(z * z.conj(), c64::new(5.0, 0.0));
/// ```
#[allow(non_camel_case_types)]
pub type c64 = Complex<f64>;

/// Construct 2^exponent for -1023 through 1023.
pub(crate) fn power_of_two(exponent: i32) -> f64 {
    if exponent == -1023 {
        f64::from_bits(1 << 51)
    } else {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    }
}

/// Error-free tail of an already rounded finite subtraction.
pub(crate) fn difference_tail<T: Scalar>(a: T, b: T, difference: T) -> T {
    let virtual_b = a - difference;
    (a - (difference + virtual_b)) + (virtual_b - b)
}

/// numpy's complex division `a / b` (Smith's algorithm), including its results for a zero or non-finite divisor.
pub(crate) fn cdiv(a: c64, b: c64) -> c64 {
    let (ar, ai, br, bi) = (a.re, a.im, b.re, b.im);
    let (abs_br, abs_bi) = (br.abs(), bi.abs());
    // Smith's reciprocal scaling overflows for a subnormal real divisor even
    // when the component-wise quotients are representable. Restrict this path
    // to that finite case so the established NaN, infinity, and zero behavior
    // below remains unchanged.
    if bi == 0.0
        && br != 0.0
        && br.is_finite()
        && ar.is_finite()
        && ai.is_finite()
        && abs_br <= 1.0 / f64::MAX
    {
        return Complex::new(ar / br, ai / br);
    }
    if abs_br >= abs_bi {
        if abs_br == 0.0 && abs_bi == 0.0 {
            // division by zero: numpy returns (ar / 0, ai / 0)
            return Complex::new(ar / abs_br, ai / abs_bi);
        }
        let rat = bi / br;
        let scl = 1.0 / (br + bi * rat);
        Complex::new((ar + ai * rat) * scl, (ai - ar * rat) * scl)
    } else {
        let rat = br / bi;
        let scl = 1.0 / (bi + br * rat);
        Complex::new((ar * rat + ai) * scl, (ai * rat - ar) * scl)
    }
}

pub(crate) mod sealed {
    use super::c64;
    use crate::linalg::LinalgError;

    /// The operations that go through colmat, one implementation per scalar type.
    pub trait Sealed: Sized {
        /// Reconstruct the scalar from its independently evaluated components.
        fn from_parts(real: f64, imaginary: f64) -> Self;

        /// Fused multiplication by a real scale and addition.
        fn mul_add_real(self, scale: f64, addend: Self) -> Self;

        /// `lhs (rows x k) * rhs (k x cols)`, all column-major.
        fn matmul(lhs: &[Self], rows: usize, k: usize, rhs: &[Self], cols: usize) -> Vec<Self>;

        /// `lhs (rows x k) * rhs (k x cols)` into caller-supplied column-major `out`.
        fn matmul_into(
            lhs: &[Self],
            rows: usize,
            k: usize,
            rhs: &[Self],
            cols: usize,
            out: &mut [Self],
        );

        /// Singular values (non-increasing, `min(rows, cols)` of them) and the right singular vectors as the columns of a
        /// `cols x cols` column-major matrix (`V` of `A = U S V^H`). `rows` must be at least 1.
        fn svd_right(
            a: &[Self],
            rows: usize,
            cols: usize,
        ) -> Result<(Vec<f64>, Vec<Self>), LinalgError>;

        /// The generalized eigenvalues of the pencil `(E, B)` as numpy/SciPy's `eigvals` forms them from the homogeneous
        /// pairs `(alpha, beta)`: `alpha / beta`, `inf` for `beta = 0`, `nan` for `alpha = beta = 0`.
        fn pencil_eigenvalues(e: &[Self], b: &[Self], n: usize) -> Result<Vec<c64>, LinalgError>;
    }
}

/// A scalar type the AAA algorithm runs on: `f64` or [`Complex<f64>`](num_complex::Complex).
///
/// The trait is sealed: the two implementations are the two dtypes SciPy's `AAA` computes in (`float64` and `complex128`).
/// Unlike the scalar traits of the cores that need only vector operations, this one carries the three colmat operations AAA is
/// built on (the Cauchy-matrix product, the SVD and the generalized eigenvalue problem), and colmat provides them for `f64` and
/// `Complex<f64>` only. A further scalar (`Df64`, a complex `Df64`) becomes an implementation of this trait when colmat or
/// the workspace's complex-type decision (#17) provides those operations for it; until then a caller-defined scalar cannot work,
/// and an open trait would only move that failure to the caller.
///
/// ```
/// use tsci_interpolate::{c64, Scalar};
///
/// // numpy's `isfinite` / `isnan` / `isinf` look at both components of a complex number
/// assert!(c64::new(1.0, f64::NAN).is_nan() && !c64::new(1.0, f64::NAN).is_finite());
/// assert!(c64::new(f64::INFINITY, 0.0).is_inf() && !1.0_f64.is_inf());
/// assert_eq!(2.0_f64.fdiv(4.0), 0.5);
/// ```
pub trait Scalar:
    sealed::Sealed
    + Copy
    + PartialEq
    + Debug
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    /// `true` for `Complex<f64>`.
    const IS_COMPLEX: bool;

    /// The real number `x` as a scalar.
    fn from_real(x: f64) -> Self;

    /// Real part.
    fn re(self) -> f64;

    /// Imaginary part (zero for `f64`).
    fn im(self) -> f64;

    /// The complex conjugate (the identity for `f64`).
    fn conj(self) -> Self;

    /// `|self|` (`hypot` for complex, like numpy).
    fn abs(self) -> f64;

    /// `self` as a `Complex<f64>`.
    fn to_c64(self) -> c64;

    /// `self / rhs` with numpy's semantics.
    fn fdiv(self, rhs: Self) -> Self;

    /// `1 / self` with numpy's semantics.
    fn recip(self) -> Self {
        Self::from_real(1.0).fdiv(self)
    }

    /// The zero of the type.
    fn zero() -> Self {
        Self::from_real(0.0)
    }

    /// `numpy.isfinite`: every component is finite.
    fn is_finite(self) -> bool {
        self.re().is_finite() && self.im().is_finite()
    }

    /// `numpy.isnan`: some component is NaN.
    fn is_nan(self) -> bool {
        self.re().is_nan() || self.im().is_nan()
    }

    /// `numpy.isinf`: some component is infinite.
    fn is_inf(self) -> bool {
        self.re().is_infinite() || self.im().is_infinite()
    }
}

impl Scalar for f64 {
    const IS_COMPLEX: bool = false;

    fn from_real(x: f64) -> Self {
        x
    }
    fn re(self) -> f64 {
        self
    }
    fn im(self) -> f64 {
        0.0
    }
    fn conj(self) -> Self {
        self
    }
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    fn to_c64(self) -> c64 {
        Complex::new(self, 0.0)
    }
    fn fdiv(self, rhs: Self) -> Self {
        self / rhs
    }
}

impl Scalar for c64 {
    const IS_COMPLEX: bool = true;

    fn from_real(x: f64) -> Self {
        Complex::new(x, 0.0)
    }
    fn re(self) -> f64 {
        self.re
    }
    fn im(self) -> f64 {
        self.im
    }
    fn conj(self) -> Self {
        Complex::conj(&self)
    }
    fn abs(self) -> f64 {
        self.norm()
    }
    fn to_c64(self) -> c64 {
        self
    }
    fn fdiv(self, rhs: Self) -> Self {
        cdiv(self, rhs)
    }
}

impl sealed::Sealed for f64 {
    fn from_parts(real: f64, _: f64) -> Self {
        real
    }

    fn mul_add_real(self, scale: f64, addend: Self) -> Self {
        self.mul_add(scale, addend)
    }

    fn matmul(lhs: &[f64], rows: usize, k: usize, rhs: &[f64], cols: usize) -> Vec<f64> {
        linalg::matmul_generic::<f64>(lhs, rows, k, rhs, cols)
    }
    fn matmul_into(lhs: &[f64], rows: usize, k: usize, rhs: &[f64], cols: usize, out: &mut [f64]) {
        linalg::matmul_into_generic::<f64>(lhs, rows, k, rhs, cols, out);
    }
    fn svd_right(
        a: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), linalg::LinalgError> {
        linalg::svd_right_generic::<f64>(a, rows, cols, |s| *s)
    }
    fn pencil_eigenvalues(e: &[f64], b: &[f64], n: usize) -> Result<Vec<c64>, linalg::LinalgError> {
        linalg::pencil_eigenvalues_real(e, b, n)
    }
}

impl sealed::Sealed for c64 {
    fn from_parts(real: f64, imaginary: f64) -> Self {
        Self::new(real, imaginary)
    }

    fn mul_add_real(self, scale: f64, addend: Self) -> Self {
        Self::new(
            self.re.mul_add(scale, addend.re),
            self.im.mul_add(scale, addend.im),
        )
    }

    fn matmul(lhs: &[c64], rows: usize, k: usize, rhs: &[c64], cols: usize) -> Vec<c64> {
        linalg::matmul_generic::<c64>(lhs, rows, k, rhs, cols)
    }
    fn matmul_into(lhs: &[c64], rows: usize, k: usize, rhs: &[c64], cols: usize, out: &mut [c64]) {
        linalg::matmul_into_generic::<c64>(lhs, rows, k, rhs, cols, out);
    }
    fn svd_right(
        a: &[c64],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f64>, Vec<c64>), linalg::LinalgError> {
        linalg::svd_right_generic::<c64>(a, rows, cols, |s| s.re)
    }
    fn pencil_eigenvalues(e: &[c64], b: &[c64], n: usize) -> Result<Vec<c64>, linalg::LinalgError> {
        linalg::pencil_eigenvalues_cplx(e, b, n)
    }
}
