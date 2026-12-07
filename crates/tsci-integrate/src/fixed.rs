//! `fixed_quad` (stub).

use crate::{Integrand, QuadratureError};

/// Largest supported Gauss-Legendre order.
pub const MAX_GAUSS_ORDER: usize = 1000;

/// Fixed-order Gauss-Legendre quadrature (not implemented yet).
///
/// # Errors
///
/// Returns [`QuadratureError`] for invalid arguments.
pub fn fixed_quad<F: Integrand + ?Sized>(
    _f: &mut F,
    _a: f64,
    _b: f64,
    _n: usize,
) -> Result<f64, QuadratureError> {
    Err(QuadratureError::NotImplemented)
}
