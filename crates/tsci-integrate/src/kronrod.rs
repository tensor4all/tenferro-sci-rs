//! Public Gauss–Kronrod rule types for the red-first reference tests.

use thiserror::Error;
use tsci_specials::{roots_legendre, GaussRuleError};

/// A Legendre Gauss–Kronrod rule, represented by its non-positive half.
///
/// # Examples
///
/// ```
/// let _ = tsci_integrate::kronrod(1);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GaussKronrodRule {
    kronrod_nodes: Vec<f64>,
    kronrod_weights: Vec<f64>,
    gauss_nodes: Vec<f64>,
    gauss_weights: Vec<f64>,
}

impl GaussKronrodRule {
    /// Return the non-positive Kronrod nodes.
    ///
    /// # Examples
    ///
    /// ```
    /// let _ = tsci_integrate::kronrod(1);
    /// ```
    pub fn kronrod_nodes(&self) -> &[f64] {
        &self.kronrod_nodes
    }

    /// Return the Kronrod weights paired with [`Self::kronrod_nodes`].
    ///
    /// # Examples
    ///
    /// ```
    /// let _ = tsci_integrate::kronrod(1);
    /// ```
    pub fn kronrod_weights(&self) -> &[f64] {
        &self.kronrod_weights
    }

    /// Return the non-positive embedded Gauss nodes.
    ///
    /// # Examples
    ///
    /// ```
    /// let _ = tsci_integrate::kronrod(1);
    /// ```
    pub fn gauss_nodes(&self) -> &[f64] {
        &self.gauss_nodes
    }

    /// Return the embedded Gauss weights paired with [`Self::gauss_nodes`].
    ///
    /// # Examples
    ///
    /// ```
    /// let _ = tsci_integrate::kronrod(1);
    /// ```
    pub fn gauss_weights(&self) -> &[f64] {
        &self.gauss_weights
    }
}

/// Validation or numerical failure while constructing a Gauss–Kronrod rule.
///
/// # Examples
///
/// ```
/// let _ = tsci_integrate::kronrod(0);
/// ```
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KronrodError {
    /// The Gauss order is zero or unsupported by `tsci-specials`.
    #[error("invalid or unsupported Gauss order: {0}")]
    GaussRule(#[from] GaussRuleError),
    /// An arithmetic intermediate in the recurrence or matrix dimensions overflowed.
    #[error("order {n} overflows the Jacobi-Kronrod dimensions")]
    OrderOverflow {
        /// Requested Gauss order.
        n: usize,
    },
    /// The Laurie recurrence implementation is not present in the test-first commit.
    #[error("Gauss-Kronrod rule generation is not implemented yet for order {n}")]
    NotImplemented {
        /// Requested Gauss order.
        n: usize,
    },
}

/// Construct the `(2n + 1)`-point Legendre Gauss–Kronrod rule embedding the
/// `n`-point Gauss–Legendre rule.
///
/// # Errors
///
/// Returns [`KronrodError::GaussRule`] for an unsupported order,
/// [`KronrodError::OrderOverflow`] if dimensions cannot be represented, and
/// [`KronrodError::NotImplemented`] in this reference-test commit.
///
/// # Examples
///
/// ```
/// let _ = tsci_integrate::kronrod(1);
/// ```
pub fn kronrod(n: usize) -> Result<GaussKronrodRule, KronrodError> {
    n.checked_mul(2)
        .and_then(|twice| twice.checked_add(1))
        .ok_or(KronrodError::OrderOverflow { n })?;
    roots_legendre(n)?;
    Err(KronrodError::NotImplemented { n })
}
