//! The scalar types a [`TensorVec`](crate::TensorVec) supports.

use num_complex::Complex64;
use tenferro_tensor::{ContractionScalar, TensorScalar};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for num_complex::Complex64 {}
}

/// A scalar type that is both a krylov [`Scalar`](krylov::Scalar) and a
/// tenferro [`TensorScalar`]: `f64` and `Complex64`.
///
/// The trait is sealed. `f32` and `Complex32` wait for the decision on
/// tenferro-sci-rs#72.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tenferro_krylov::KrylovScalar;
/// use tenferro_tensor::ContractionScalar;
///
/// assert_eq!(2.0_f64.contraction_scalar(), ContractionScalar::F64(2.0));
/// let z = Complex64::new(1.0, -1.0);
/// assert_eq!(z.contraction_scalar(), ContractionScalar::C64(z));
/// ```
pub trait KrylovScalar: krylov::Scalar<Real = f64> + TensorScalar + sealed::Sealed {
    /// The same value as the scalar argument of a tenferro session operation.
    fn contraction_scalar(self) -> ContractionScalar;

    /// The real number `r` as the scalar argument of a session operation on
    /// tensors of this scalar type (the value `r + 0i` for `Complex64`).
    fn real_contraction_scalar(r: f64) -> ContractionScalar;
}

impl KrylovScalar for f64 {
    fn contraction_scalar(self) -> ContractionScalar {
        ContractionScalar::F64(self)
    }

    fn real_contraction_scalar(r: f64) -> ContractionScalar {
        ContractionScalar::F64(r)
    }
}

impl KrylovScalar for Complex64 {
    fn contraction_scalar(self) -> ContractionScalar {
        ContractionScalar::C64(self)
    }

    fn real_contraction_scalar(r: f64) -> ContractionScalar {
        ContractionScalar::C64(Complex64::new(r, 0.0))
    }
}
