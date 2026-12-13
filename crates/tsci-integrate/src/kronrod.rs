//! Legendre Gauss–Kronrod rules generated with Laurie’s recurrence.
//!
//! Translated from QuadGK.jl `src/gausskronrod.jl` at commit
//! `2d8e05ebcd4083fc3b4d6293ddc46c56b6dd2f8c` (MIT license; see
//! `LICENSE-MIT-QuadGK`): `kronrodjacobi` (Laurie’s Jacobi–Kronrod
//! recurrence, Dirk P. Laurie, “Calculation of Gauss-Kronrod quadrature
//! rules,” *Mathematics of Computation* 66 (1997), 1133–1145, Appendix A),
//! `eignewt` (Newton refinement of the eigenvalues on the characteristic
//! polynomial) and `eigvec1!` (the first eigenvector component by the
//! three-term recurrence). The departures from QuadGK.jl: colmat’s tridiagonal
//! eigensolver supplies the starting eigenvalues, the Newton refinement stops
//! with an error instead of returning an unconverged value, the weight sum is
//! compensated, and the embedded Gauss rule comes from this crate’s
//! [`fixed_quad`](crate::fixed_quad) rule instead of a second eigensystem.

use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
    tridiagonal_self_adjoint_evd, tridiagonal_self_adjoint_evd_scratch, ComputeEigenvectors,
    SelfAdjointEvdParams,
};
use colmat::{Par, ParShape, Spec};
use thiserror::Error;

use crate::fixed::gauss_legendre;

/// Largest supported Gauss order `n` of [`kronrod`] (a rule of `2n + 1` points).
///
/// ```
/// assert_eq!(tsci_integrate::MAX_KRONROD_ORDER, 512);
/// ```
pub const MAX_KRONROD_ORDER: usize = 512;

/// Newton steps allowed per eigenvalue before [`kronrod`] reports
/// [`KronrodError::InvalidEigensystem`]. Measured: at most 2 for every order
/// in `1..=512` (QuadGK.jl allows 1000 and keeps an unconverged value).
const MAX_NEWTON_STEPS: usize = 8;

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
    /// The Gauss order is outside `1..=MAX_KRONROD_ORDER`.
    #[error("Gauss-Kronrod order {n} is outside 1..={max}")]
    InvalidOrder {
        /// Requested Gauss order.
        n: usize,
        /// Largest supported Gauss order, [`MAX_KRONROD_ORDER`].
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
    /// The recurrence or eigensystem returned an invalid node or weight, or
    /// the Newton refinement of a node did not converge.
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
/// rule. The order is limited to `1..=`[`MAX_KRONROD_ORDER`], the range
/// validated against high-precision references. The embedded Gauss rule is
/// the one [`fixed_quad`](crate::fixed_quad) uses.
///
/// # Errors
///
/// Returns [`KronrodError::InvalidOrder`] if `n` is zero or exceeds
/// [`MAX_KRONROD_ORDER`], [`KronrodError::RecurrenceFailure`] if the
/// recurrence coefficients are invalid, [`KronrodError::Eigensolver`] if
/// colmat does not converge, or [`KronrodError::InvalidEigensystem`] if a node
/// or computed weight is invalid or a node's Newton refinement does not
/// converge.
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
    if n == 0 || n > MAX_KRONROD_ORDER {
        return Err(KronrodError::InvalidOrder {
            n,
            max: MAX_KRONROD_ORDER,
        });
    }
    let matrix_dim = 2 * n + 1;
    let recurrence_len = 2 * n;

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
    let (mut gauss_nodes, mut gauss_weights) = gauss_legendre(n);
    gauss_nodes.truncate(gauss_half);
    gauss_weights.truncate(gauss_half);
    for i in 0..gauss_half {
        // The odd-indexed entries in the half Kronrod rule are exactly the
        // embedded Gauss nodes. Reuse the Gauss rule's values, so the two
        // rules share their nodes bit for bit.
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

    // contraction-kernel-ok: QuadGK.jl's `eigvec1!`. The first component of one
    // eigenvector of the Jacobi-Kronrod matrix, by its three-term recurrence in
    // O(n) time and O(1) memory. colmat's eigenvector EVD would need O(n^2)
    // memory and O(n^3) time for all of them, and its vectors depend on the
    // BLAS build (#58).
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
    for _ in 0..MAX_NEWTON_STEPS {
        let mut previous = 1.0;
        let mut current = eigenvalue;
        let mut derivative_previous = 0.0;
        let mut derivative_current = 1.0;

        // contraction-kernel-ok: QuadGK.jl's `eignewt`. The characteristic
        // polynomial of the Jacobi-Kronrod matrix and its derivative at one point,
        // by their three-term recurrence; no colmat routine evaluates them.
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
        // QuadGK.jl's stopping rule: a correction of at most ten ulps of the node.
        let ulp = eigenvalue.abs().next_up() - eigenvalue.abs();
        if correction.abs() <= 10.0 * ulp {
            return Some(eigenvalue);
        }
    }
    None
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
        // contraction-kernel-ok: Laurie's recurrence for the modified moments
        // (QuadGK.jl's `kronrodjacobi`), not a product or a decomposition.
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
        // contraction-kernel-ok: second half of Laurie's recurrence, as above.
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
