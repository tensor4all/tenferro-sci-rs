//! `newton_cotes` (stub).

use crate::QuadratureError;

/// Sample positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NewtonCotesNodes<'a> {
    /// Equally spaced, order `N`.
    Order(usize),
    /// Explicit positions.
    Positions(&'a [f64]),
}

/// Weights and error coefficient.
#[derive(Clone, Debug, PartialEq)]
pub struct NewtonCotes {
    /// Weights.
    pub weights: Vec<f64>,
    /// Error coefficient.
    pub error_coefficient: f64,
}

/// Newton-Cotes weights (not implemented yet).
///
/// # Errors
///
/// Returns [`QuadratureError`] for invalid arguments.
pub fn newton_cotes(
    _nodes: NewtonCotesNodes<'_>,
    _equal: bool,
) -> Result<NewtonCotes, QuadratureError> {
    Err(QuadratureError::NotImplemented)
}
