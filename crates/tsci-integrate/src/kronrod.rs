//! Legendre Gauss–Kronrod rules generated with Laurie’s recurrence.
//!
//! The Jacobi–Kronrod recurrence follows Dirk P. Laurie, “Calculation of
//! Gauss-Kronrod quadrature rules,” *Mathematics of Computation* 66 (1997),
//! 1133–1145, as implemented by QuadGK.jl in `src/gausskronrod.jl` at commit
//! `2d8e05ebcd4083fc3b4d6293ddc46c56b6dd2f8c` (MIT license; see
//! `LICENSE-MIT-QuadGK`). The resulting symmetric tridiagonal matrix is
//! diagonalized with colmat. Embedded Gauss nodes and weights come from
//! `tsci-specials` so both crates share the same Gauss rule.

use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
    tridiagonal_self_adjoint_evd, tridiagonal_self_adjoint_evd_scratch, ComputeEigenvectors,
    SelfAdjointEvdParams,
};
use colmat::{Par, ParShape, Spec};
use thiserror::Error;

use tsci_specials::{roots_legendre, GaussRuleError};

const MAX_KRONROD_ORDER: usize = 512;

/// A Legendre Gauss–Kronrod rule, represented by its non-positive half.
///
/// The Kronrod arrays contain `n + 1` values for an `(2n + 1)`-point rule,
/// ordered from the most negative node through zero. The Gauss arrays contain
/// the non-positive half of the embedded `n`-point Gauss rule. To reconstruct
/// the full rule, append zero once and then append the negated nonzero half in
/// reverse order.
///
/// # Examples
///
/// ```
/// let rule = tsci_integrate::kronrod(3).expect("three-point Gauss rule");
/// assert_eq!(rule.kronrod_nodes().len(), 4); // seven Kronrod points
/// assert_eq!(rule.gauss_nodes().len(), 2);
/// assert_eq!(rule.kronrod_nodes()[3], 0.0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GaussKronrodRule {
    kronrod_nodes: Vec<f64>,
    kronrod_weights: Vec<f64>,
    gauss_nodes: Vec<f64>,
    gauss_weights: Vec<f64>,
}

impl GaussKronrodRule {
    /// Return the non-positive Kronrod nodes, ordered from most negative to zero.
    ///
    /// # Examples
    ///
    /// ```
    /// let rule = tsci_integrate::kronrod(1).expect("one-point Gauss rule");
    /// assert_eq!(rule.kronrod_nodes().len(), 2);
    /// assert_eq!(rule.kronrod_nodes()[1], 0.0);
    /// ```
    pub fn kronrod_nodes(&self) -> &[f64] {
        &self.kronrod_nodes
    }

    /// Return weights paired with [`Self::kronrod_nodes`].
    ///
    /// # Examples
    ///
    /// ```
    /// let rule = tsci_integrate::kronrod(1).expect("one-point Gauss rule");
    /// assert!((rule.kronrod_weights()[0] - 5.0 / 9.0).abs() < 2e-15);
    /// assert!((rule.kronrod_weights()[1] - 8.0 / 9.0).abs() < 2e-15);
    /// ```
    pub fn kronrod_weights(&self) -> &[f64] {
        &self.kronrod_weights
    }

    /// Return the non-positive nodes of the embedded Gauss rule.
    ///
    /// # Examples
    ///
    /// ```
    /// let rule = tsci_integrate::kronrod(3).expect("three-point Gauss rule");
    /// assert_eq!(rule.gauss_nodes().len(), 2);
    /// assert!((rule.gauss_nodes()[0] + (3.0_f64 / 5.0).sqrt()).abs() < 2e-15);
    /// ```
    pub fn gauss_nodes(&self) -> &[f64] {
        &self.gauss_nodes
    }

    /// Return weights paired with [`Self::gauss_nodes`].
    ///
    /// # Examples
    ///
    /// ```
    /// let rule = tsci_integrate::kronrod(3).expect("three-point Gauss rule");
    /// assert!((rule.gauss_weights()[0] - 5.0 / 9.0).abs() < 2e-15);
    /// assert!((rule.gauss_weights()[1] - 8.0 / 9.0).abs() < 2e-15);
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
/// let error = tsci_integrate::kronrod(0).expect_err("zero order is invalid");
/// assert!(error.to_string().contains("Gauss"));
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
    /// The order exceeds the range validated for this implementation.
    #[error("Gauss-Kronrod order {n} exceeds the validated maximum of {max}")]
    UnsupportedOrder {
        /// Requested Gauss order.
        n: usize,
        /// Largest validated Gauss order.
        max: usize,
    },
    /// Laurie’s recurrence produced an invalid Jacobi–Kronrod coefficient.
    #[error("Laurie recurrence failed for Gauss order {n}")]
    RecurrenceFailure {
        /// Requested Gauss order.
        n: usize,
    },
    /// The colmat tridiagonal eigensolver did not converge.
    #[error("colmat tridiagonal eigensolver failed: {0}")]
    Eigensolver(String),
    /// The recurrence or eigensystem returned an invalid node or weight.
    #[error("the Jacobi-Kronrod recurrence or eigensystem was invalid for Gauss order {n}")]
    InvalidEigensystem {
        /// Requested Gauss order.
        n: usize,
    },
}

/// Construct the `(2n + 1)`-point Legendre Gauss–Kronrod rule embedding the
/// `n`-point Gauss–Legendre rule.
///
/// The rule is generated for the unit weight on `[-1, 1]`. Returned vectors
/// contain only the non-positive half, with the center node included. The
/// algorithm follows Laurie’s Jacobi–Kronrod recurrence and uses colmat’s
/// tridiagonal self-adjoint eigensolver. It computes the eigenvalues in
/// `O(n²)` time, then recovers each quadrature weight from the first
/// eigenvector component with the three-term recurrence, also in `O(n²)`
/// time. It uses `O(n)` auxiliary memory, in addition to the `O(n)` returned
/// rule. The order is limited to the range accepted by
/// [`tsci_specials::roots_legendre`] and high-order reference validation
/// (`1..=512`).
///
/// # Errors
///
/// Returns [`KronrodError::GaussRule`] if `n` is zero or `tsci-specials`
/// cannot construct the embedded Gauss rule,
/// [`KronrodError::OrderOverflow`] if matrix dimensions cannot be represented,
/// [`KronrodError::UnsupportedOrder`] if `n` exceeds 512,
/// [`KronrodError::RecurrenceFailure`] if the recurrence coefficients are
/// invalid, [`KronrodError::Eigensolver`] if colmat does not converge, or
/// [`KronrodError::InvalidEigensystem`] if a node or computed weight is invalid.
///
/// # Examples
///
/// ```
/// let rule = tsci_integrate::kronrod(3).expect("three-point Gauss rule");
/// // The seven-point Kronrod rule integrates every polynomial through degree 10.
/// let weight_sum = 2.0 * rule.kronrod_weights()[..3].iter().sum::<f64>()
///     + rule.kronrod_weights()[3];
/// assert!((weight_sum - 2.0).abs() < 1e-14);
/// assert!((rule.kronrod_nodes()[0] + 0.9604912687080203).abs() < 2e-14);
/// ```
pub fn kronrod(n: usize) -> Result<GaussKronrodRule, KronrodError> {
    let matrix_dim = n
        .checked_mul(2)
        .and_then(|twice| twice.checked_add(1))
        .ok_or(KronrodError::OrderOverflow { n })?;
    let recurrence_len = n.checked_mul(2).ok_or(KronrodError::OrderOverflow { n })?;
    if n > MAX_KRONROD_ORDER {
        return Err(KronrodError::UnsupportedOrder {
            n,
            max: MAX_KRONROD_ORDER,
        });
    }

    // Validate before allocating the recurrence arrays. The same constructor
    // supplies the embedded Gauss points and weights.
    let gauss = roots_legendre(n)?;

    let off_diagonal = jacobi_kronrod_offdiagonal(n, recurrence_len)?;
    let diagonal = Diag::zeros(matrix_dim);
    let mut subdiagonal = Diag::zeros(matrix_dim);
    for (i, &value) in off_diagonal.iter().enumerate() {
        subdiagonal[i] = value;
    }

    let mut eigenvalues = Diag::zeros(matrix_dim);
    let params = Spec::<SelfAdjointEvdParams, f64>::default();
    let req = tridiagonal_self_adjoint_evd_scratch::<f64>(
        matrix_dim,
        ComputeEigenvectors::No,
        ParShape::Seq,
        params,
    );
    let mut buffer = MemBuffer::new(req);
    tridiagonal_self_adjoint_evd(
        diagonal.as_ref(),
        subdiagonal.as_ref(),
        eigenvalues.as_mut(),
        None,
        Par::Seq,
        MemStack::new(&mut buffer),
        params,
    )
    .map_err(|error| KronrodError::Eigensolver(format!("{error:?}")))?;

    let mut kronrod_nodes = Vec::with_capacity(n + 1);
    let mut kronrod_weights = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let node = if i == n {
            0.0
        } else {
            refine_eigenvalue(&off_diagonal, eigenvalues[i])
                .ok_or(KronrodError::InvalidEigensystem { n })?
        };
        if !node.is_finite() {
            return Err(KronrodError::InvalidEigensystem { n });
        }
        let weight = first_eigenvector_weight(&off_diagonal, node)
            .ok_or(KronrodError::InvalidEigensystem { n })?;
        kronrod_nodes.push(node);
        kronrod_weights.push(weight);
    }

    let gauss_half = n.div_ceil(2);
    let gauss_nodes = gauss.nodes()[..gauss_half].to_vec();
    let gauss_weights = gauss.weights()[..gauss_half].to_vec();
    for i in 0..gauss_half {
        // The odd-indexed entries in the half Kronrod rule are exactly the
        // embedded Gauss nodes. Reuse tsci-specials' canonical f64 values.
        kronrod_nodes[2 * i + 1] = gauss_nodes[i];
    }

    Ok(GaussKronrodRule {
        kronrod_nodes,
        kronrod_weights,
        gauss_nodes,
        gauss_weights,
    })
}

fn first_eigenvector_weight(off_diagonal: &[f64], eigenvalue: f64) -> Option<f64> {
    let first_off_diagonal = *off_diagonal.first()?;
    if !eigenvalue.is_finite() || !first_off_diagonal.is_finite() || first_off_diagonal <= 0.0 {
        return None;
    }

    // INVARIANT: eigenvector components are generated from q[0] = 1; the
    // quadrature weight is 2 / sum(q[i]^2), so no full eigenvector storage is needed.
    let mut previous = 1.0;
    let mut current = eigenvalue / first_off_diagonal;
    let mut norm_squared = 1.0;
    let mut correction = 0.0;
    add_square(&mut norm_squared, &mut correction, current)?;

    for i in 1..off_diagonal.len() {
        let next = (eigenvalue * current - off_diagonal[i - 1] * previous) / off_diagonal[i];
        if !next.is_finite() {
            return None;
        }
        add_square(&mut norm_squared, &mut correction, next)?;
        previous = current;
        current = next;
    }

    let weight = 2.0 / norm_squared;
    (weight.is_finite() && weight > 0.0).then_some(weight)
}

fn refine_eigenvalue(off_diagonal: &[f64], mut eigenvalue: f64) -> Option<f64> {
    for _ in 0..3 {
        let mut previous = 1.0;
        let mut current = eigenvalue;
        let mut derivative_previous = 0.0;
        let mut derivative_current = 1.0;

        for &value in off_diagonal {
            let value_squared = value * value;
            let next = eigenvalue.mul_add(current, -value_squared * previous);
            let derivative_next = eigenvalue.mul_add(
                derivative_current,
                current - value_squared * derivative_previous,
            );
            previous = current;
            current = next;
            derivative_previous = derivative_current;
            derivative_current = derivative_next;

            let scale = previous
                .abs()
                .max(current.abs())
                .max(derivative_previous.abs())
                .max(derivative_current.abs());
            if !scale.is_finite() || scale == 0.0 {
                return None;
            }
            // INVARIANT: scaling both characteristic values and both derivatives by the same
            // factor leaves p_N / p'_N unchanged; these thresholds keep the recurrence away
            // from underflow and overflow at the supported maximum order.
            if scale < 1e-100 {
                previous *= 1e100;
                current *= 1e100;
                derivative_previous *= 1e100;
                derivative_current *= 1e100;
            } else if scale > 1e100 {
                previous *= 1e-100;
                current *= 1e-100;
                derivative_previous *= 1e-100;
                derivative_current *= 1e-100;
            }
        }

        let correction = current / derivative_current;
        if !correction.is_finite() {
            return None;
        }
        let refined = eigenvalue - correction;
        if !refined.is_finite() {
            return None;
        }
        eigenvalue = refined;
        if correction.abs() <= f64::EPSILON * eigenvalue.abs() {
            break;
        }
    }
    Some(eigenvalue)
}

fn add_square(sum: &mut f64, correction: &mut f64, value: f64) -> Option<()> {
    let square = value * value;
    if !square.is_finite() {
        return None;
    }
    let adjusted = square - *correction;
    let next = *sum + adjusted;
    *correction = (next - *sum) - adjusted;
    *sum = next;
    sum.is_finite().then_some(())
}

fn jacobi_kronrod_offdiagonal(n: usize, recurrence_len: usize) -> Result<Vec<f64>, KronrodError> {
    let mut b = vec![0.0; recurrence_len];
    for j in 1..=(3 * n).div_ceil(2) {
        let jf = j as f64;
        let j2 = jf * jf;
        b[j - 1] = j2 / (4.0 * j2 - 1.0);
    }

    let mut s = vec![0.0; n / 2 + 2];
    let mut t = vec![0.0; s.len()];
    t[1] = b[n];

    for m in 0..n - 1 {
        let mut max_abs: f64 = 0.0;
        let mut u = 0.0;
        for k in (0..=m.div_ceil(2)).rev() {
            u += b[k + n] * s[k];
            if m > k {
                u -= b[m - k - 1] * s[k + 1];
            }
            s[k + 1] = u;
            max_abs = max_abs.max(u.abs());
        }
        normalize_recurrence(&mut s, &mut t, max_abs, m.div_ceil(2) + 2);
        std::mem::swap(&mut s, &mut t);
    }

    for j in (0..=n / 2).rev() {
        s[j + 1] = s[j];
    }

    for m in n - 1..(2 * n - 2) {
        let mut max_abs: f64 = 0.0;
        let mut u = 0.0;
        let lower = m + 1 - n;
        let upper = (m - 1) / 2;
        for k in lower..=upper {
            let j = n - (m - k) - 1;
            u -= b[k + n] * s[j + 1] - b[m - k - 1] * s[j + 2];
            s[j + 1] = u;
            max_abs = max_abs.max(u.abs());
        }
        let count = s.len();
        normalize_recurrence(&mut s, &mut t, max_abs, count);
        std::mem::swap(&mut s, &mut t);
        let k = m.div_ceil(2);
        let j = n - (m - k + 2);
        if 2 * k != m {
            b[k + n] = t[j + 1] / t[j + 2];
        }
    }

    if b.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(KronrodError::RecurrenceFailure { n });
    }
    let off_diagonal = b.into_iter().map(f64::sqrt).collect::<Vec<_>>();
    if off_diagonal
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(KronrodError::RecurrenceFailure { n });
    }
    Ok(off_diagonal)
}

fn normalize_recurrence(s: &mut [f64], t: &mut [f64], max_abs: f64, count: usize) {
    if max_abs != 0.0 {
        for i in 0..count {
            s[i] /= max_abs;
            t[i] /= max_abs;
        }
    }
}
