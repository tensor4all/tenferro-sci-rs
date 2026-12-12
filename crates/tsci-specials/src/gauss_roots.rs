//! Gauss quadrature rules for classical orthogonal polynomials.
//!
//! Ported from SciPy v1.16.3, `scipy/special/_orthogonal.py`, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`. The shared Golub–Welsch and
//! Hermite asymptotic routines follow `_gen_roots_and_weights` and
//! `_roots_hermite_asy`; the symmetric tridiagonal eigensolve is provided by
//! `colmat`. The six Chebyshev constructors use direct formulas from DLMF
//! 3.5.23–24 and interval transformations. The SciPy BSD-3-Clause license
//! covers the ported portions of this module.
//!
//! # Order limits
//!
//! The limit on the order `n` is per family. The nine eigensolve-backed
//! constructors (`roots_legendre`, `roots_jacobi`, `roots_laguerre`,
//! `roots_genlaguerre`, `roots_hermite`, `roots_hermitenorm`,
//! `roots_gegenbauer`, `roots_sh_legendre`, `roots_sh_jacobi`) accept
//! `1..=4096`: the Golub–Welsch path costs superlinear time and memory in `n`,
//! and the validated accuracy range ends there. The six Chebyshev constructors
//! (`roots_chebyt`, `roots_chebyu`, `roots_chebyc`, `roots_chebys`,
//! `roots_sh_chebyt`, `roots_sh_chebyu`) use the closed form of DLMF
//! 3.5.23–24, whose cost is linear in `n`, and accept every `n >= 1` whose
//! two output vectors can be allocated. Zero, and an order whose vectors
//! cannot be allocated, return [`GaussRuleErrorKind::InvalidOrder`].
//!
//! Passing the order check does not guarantee a rule. `roots_laguerre` and
//! `roots_genlaguerre` already return [`GaussRuleErrorKind::NumericalFailure`]
//! at `n = 512` (checked for `alpha = 0` and `0.5`): the Newton polishing
//! step overflows. Orders up to 256 succeed.

use colmat::diag::Diag;
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::evd::{
    tridiagonal_self_adjoint_evd, tridiagonal_self_adjoint_evd_scratch, ComputeEigenvectors,
    SelfAdjointEvdParams,
};
use colmat::{Par, ParShape, Spec};
use thiserror::Error;

const MAX_SUPPORTED_ORDER: usize = 4096;
const HERMITE_ASYMPTOTIC_SWITCH: usize = 150;

/// A Gauss quadrature rule, with nodes in increasing order and its weight integral.
///
/// `mu` is the integral of the rule's weight function. It is returned on every
/// call, so callers do not need a separate SciPy-style `mu=true` option.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_legendre(2) {
///     Ok(rule) => rule,
///     Err(error) => panic!("two-point Legendre rule failed: {error}"),
/// };
/// assert!((rule.nodes()[0] + 1.0 / 3.0_f64.sqrt()).abs() < 2e-14);
/// assert!((rule.weights()[0] - 1.0).abs() < 2e-14);
/// assert!((rule.mu() - 2.0).abs() < 2e-14);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GaussRule {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    mu: f64,
}

impl GaussRule {
    /// Return the nodes in increasing order.
    ///
    /// # Examples
    ///
    /// ```
    /// let rule = match tsci_specials::roots_legendre(1) {
    ///     Ok(rule) => rule,
    ///     Err(error) => panic!("one-point Legendre rule failed: {error}"),
    /// };
    /// assert!(rule.nodes()[0].abs() < 2e-15);
    /// ```
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Return the quadrature weights, paired with [`Self::nodes`].
    ///
    /// # Examples
    ///
    /// ```
    /// let rule = match tsci_specials::roots_legendre(1) {
    ///     Ok(rule) => rule,
    ///     Err(error) => panic!("one-point Legendre rule failed: {error}"),
    /// };
    /// assert!((rule.weights()[0] - 2.0).abs() < 2e-15);
    /// ```
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Return the integral of the rule's weight function.
    ///
    /// # Examples
    ///
    /// ```
    /// let rule = match tsci_specials::roots_legendre(1) {
    ///     Ok(rule) => rule,
    ///     Err(error) => panic!("one-point Legendre rule failed: {error}"),
    /// };
    /// assert!((rule.mu() - 2.0).abs() < 2e-15);
    /// ```
    pub fn mu(&self) -> f64 {
        self.mu
    }
}

/// Error category returned by a Gauss-rule constructor.
///
/// The variants are non-exhaustive so additional numerical failure categories
/// can be added without changing the constructors' return type.
///
/// # Examples
///
/// ```
/// use tsci_specials::{GaussRuleErrorKind, roots_legendre};
/// let kind = match roots_legendre(0) {
///     Ok(_) => panic!("order zero is invalid"),
///     Err(error) => error.kind(),
/// };
/// assert_eq!(kind, GaussRuleErrorKind::InvalidOrder);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum GaussRuleErrorKind {
    /// The order is zero or unsupported for the family: above 4096 for the
    /// eigensolve-backed constructors, or too large to allocate for the
    /// closed-form Chebyshev constructors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{GaussRuleErrorKind, roots_legendre};
    /// let kind = match roots_legendre(0) {
    ///     Ok(_) => panic!("order zero is invalid"),
    ///     Err(error) => error.kind(),
    /// };
    /// assert_eq!(kind, GaussRuleErrorKind::InvalidOrder);
    /// ```
    InvalidOrder,
    /// A family parameter is non-finite or outside the integrable domain.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{GaussRuleErrorKind, roots_jacobi};
    /// let kind = match roots_jacobi(2, -1.0, 0.0) {
    ///     Ok(_) => panic!("alpha=-1 is outside the integrable domain"),
    ///     Err(error) => error.kind(),
    /// };
    /// assert_eq!(kind, GaussRuleErrorKind::InvalidParameter);
    /// ```
    InvalidParameter,
    /// The eigensolver failed or an output is not representable as a finite `f64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::GaussRuleErrorKind;
    /// assert_eq!(format!("{:?}", GaussRuleErrorKind::NumericalFailure), "NumericalFailure");
    /// ```
    NumericalFailure,
}

/// Typed validation or numerical error from a Gauss-rule constructor.
///
/// Use [`Self::kind`] to branch on the failure category and `Display` for its
/// contextual message.
///
/// # Examples
///
/// ```
/// use tsci_specials::{GaussRuleErrorKind, roots_jacobi};
/// let error = match roots_jacobi(2, -1.0, 0.0) {
///     Ok(_) => panic!("alpha=-1 is outside the integrable domain"),
///     Err(error) => error,
/// };
/// assert_eq!(error.kind(), GaussRuleErrorKind::InvalidParameter);
/// assert!(error.to_string().contains("alpha"));
/// ```
#[derive(Debug, Error)]
#[error("{message}")]
pub struct GaussRuleError {
    kind: GaussRuleErrorKind,
    message: String,
}

impl GaussRuleError {
    /// Return the category of this failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{GaussRuleErrorKind, roots_legendre};
    /// let error = match roots_legendre(0) {
    ///     Ok(_) => panic!("order zero is invalid"),
    ///     Err(error) => error,
    /// };
    /// assert_eq!(error.kind(), GaussRuleErrorKind::InvalidOrder);
    /// ```
    pub fn kind(&self) -> GaussRuleErrorKind {
        self.kind
    }

    fn new(kind: GaussRuleErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Family {
    Legendre,
    Jacobi {
        alpha: f64,
        beta: f64,
    },
    ShiftedJacobi {
        p: f64,
        q: f64,
        alpha: f64,
        beta: f64,
    },
    Laguerre,
    GeneralizedLaguerre {
        alpha: f64,
    },
    Hermite,
    HermiteNorm,
    Gegenbauer {
        alpha: f64,
    },
    ShiftedLegendre,
}

impl Family {
    fn diagonal(self, k: usize) -> f64 {
        match self {
            Self::Legendre => 0.0,
            Self::Jacobi { alpha, beta } => jacobi_diagonal(k, alpha, beta),
            Self::ShiftedJacobi { alpha, beta, .. } => {
                0.5 * (jacobi_diagonal(k, alpha, beta) + 1.0)
            }
            Self::Laguerre => 2.0 * k as f64 + 1.0,
            Self::GeneralizedLaguerre { alpha } => 2.0 * k as f64 + alpha + 1.0,
            Self::Hermite | Self::HermiteNorm | Self::Gegenbauer { .. } => 0.0,
            Self::ShiftedLegendre => 0.5,
        }
    }

    fn off_diagonal(self, k: usize) -> f64 {
        debug_assert!(k > 0);
        let kf = k as f64;
        match self {
            Self::Legendre | Self::ShiftedLegendre => {
                let value = kf / (4.0 * kf * kf - 1.0).sqrt();
                if matches!(self, Self::ShiftedLegendre) {
                    0.5 * value
                } else {
                    value
                }
            }
            Self::Jacobi { alpha, beta } => jacobi_off_diagonal(k, alpha, beta),
            Self::ShiftedJacobi { alpha, beta, .. } => 0.5 * jacobi_off_diagonal(k, alpha, beta),
            Self::Laguerre => kf,
            Self::GeneralizedLaguerre { alpha } => (kf * (kf + alpha)).sqrt(),
            Self::Hermite => (kf / 2.0).sqrt(),
            Self::HermiteNorm => kf.sqrt(),
            Self::Gegenbauer { alpha } => {
                if k == 1 {
                    // 2 alpha / (4 alpha (1 + alpha)): cancel alpha analytically
                    // so that a small parameter is not lost in `1 + 2 alpha - 1`.
                    (0.5 / (1.0 + alpha)).sqrt()
                } else {
                    (kf * (kf + 2.0 * alpha - 1.0) / (4.0 * (kf + alpha) * (kf + alpha - 1.0)))
                        .sqrt()
                }
            }
        }
    }

    fn value(self, n: i64, x: f64) -> f64 {
        match self {
            Self::Legendre => crate::eval_legendre_int(n, x),
            Self::Jacobi { alpha, beta } => crate::eval_jacobi_int(n, alpha, beta, x),
            Self::ShiftedJacobi { p, q, .. } => crate::eval_sh_jacobi_int(n, p, q, x),
            Self::Laguerre => crate::eval_laguerre_int(n, x),
            Self::GeneralizedLaguerre { alpha } => crate::eval_genlaguerre_int(n, alpha, x),
            Self::Hermite => crate::eval_hermite(n, x),
            Self::HermiteNorm => crate::eval_hermitenorm(n, x),
            Self::Gegenbauer { alpha } => crate::eval_gegenbauer_int(n, alpha, x),
            Self::ShiftedLegendre => crate::eval_sh_legendre_int(n, x),
        }
    }

    fn derivative(self, n: i64, x: f64) -> f64 {
        debug_assert!(n > 0);
        match self {
            Self::Legendre => 0.5 * (n as f64 + 1.0) * crate::eval_jacobi_int(n - 1, 1.0, 1.0, x),
            Self::Jacobi { alpha, beta } => {
                0.5 * (n as f64 + alpha + beta + 1.0)
                    * crate::eval_jacobi_int(n - 1, alpha + 1.0, beta + 1.0, x)
            }
            Self::ShiftedJacobi { p, q, .. } => {
                n as f64 * crate::eval_sh_jacobi_int(n - 1, p + 2.0, q + 1.0, x)
            }
            Self::Laguerre => -crate::eval_genlaguerre_int(n - 1, 1.0, x),
            Self::GeneralizedLaguerre { alpha } => {
                -crate::eval_genlaguerre_int(n - 1, alpha + 1.0, x)
            }
            Self::Hermite => 2.0 * n as f64 * crate::eval_hermite(n - 1, x),
            Self::HermiteNorm => n as f64 * crate::eval_hermitenorm(n - 1, x),
            Self::Gegenbauer { alpha } => {
                2.0 * alpha * crate::eval_gegenbauer_int(n - 1, alpha + 1.0, x)
            }
            Self::ShiftedLegendre => {
                (n as f64 + 1.0) * crate::eval_jacobi_int(n - 1, 1.0, 1.0, 2.0 * x - 1.0)
            }
        }
    }

    fn mu(self) -> f64 {
        match self {
            Self::Legendre => 2.0,
            Self::Jacobi { alpha, beta } => (((alpha + beta + 1.0) * std::f64::consts::LN_2)
                + crate::lbeta(alpha + 1.0, beta + 1.0))
            .exp(),
            Self::ShiftedJacobi { p, q, .. } => crate::lbeta(q, p - q + 1.0).exp(),
            Self::Laguerre => 1.0,
            Self::GeneralizedLaguerre { alpha } => crate::lgamma(alpha + 1.0).exp(),
            Self::Hermite => std::f64::consts::PI.sqrt(),
            Self::HermiteNorm => (2.0 * std::f64::consts::PI).sqrt(),
            Self::Gegenbauer { alpha } => crate::lbeta(alpha + 0.5, 0.5).exp(),
            Self::ShiftedLegendre => 1.0,
        }
    }

    fn symmetry_center(self) -> Option<f64> {
        match self {
            Self::Legendre | Self::Hermite | Self::HermiteNorm | Self::Gegenbauer { .. } => {
                Some(0.0)
            }
            Self::ShiftedLegendre => Some(0.5),
            Self::Jacobi { alpha, beta } if alpha == beta => Some(0.0),
            Self::ShiftedJacobi { alpha, beta, .. } if alpha == beta => Some(0.5),
            _ => None,
        }
    }
}

fn jacobi_diagonal(k: usize, alpha: f64, beta: f64) -> f64 {
    let sum = alpha + beta;
    if k == 0 {
        (beta - alpha) / (sum + 2.0)
    } else if sum == 0.0 {
        0.0
    } else {
        let k = k as f64;
        (beta * beta - alpha * alpha) / ((2.0 * k + sum) * (2.0 * k + sum + 2.0))
    }
}

fn jacobi_off_diagonal(k: usize, alpha: f64, beta: f64) -> f64 {
    let kf = k as f64;
    let sum = alpha + beta;
    let leading =
        2.0 / (2.0 * kf + sum) * (((kf + alpha) * (kf + beta)) / (2.0 * kf + sum + 1.0)).sqrt();
    if k == 1 {
        leading
    } else {
        leading * ((kf * (kf + sum)) / (2.0 * kf + sum - 1.0)).sqrt()
    }
}

fn invalid_order(n: usize) -> GaussRuleError {
    GaussRuleError::new(
        GaussRuleErrorKind::InvalidOrder,
        format!("quadrature order must be between 1 and {MAX_SUPPORTED_ORDER}; received {n}"),
    )
}

fn invalid_parameter(name: &str, value: f64, requirement: &str) -> GaussRuleError {
    GaussRuleError::new(
        GaussRuleErrorKind::InvalidParameter,
        format!("{name}={value} is invalid; {requirement}"),
    )
}

fn numerical_failure(message: &str) -> GaussRuleError {
    GaussRuleError::new(GaussRuleErrorKind::NumericalFailure, message)
}

fn validate_chebyshev_order(n: usize) -> Result<(), GaussRuleError> {
    if n == 0 {
        return Err(GaussRuleError::new(
            GaussRuleErrorKind::InvalidOrder,
            "quadrature order must be at least 1; received 0",
        ));
    }
    Ok(())
}

fn validate_order(n: usize) -> Result<i64, GaussRuleError> {
    if n == 0 || n > MAX_SUPPORTED_ORDER {
        return Err(invalid_order(n));
    }
    i64::try_from(n).map_err(|_| invalid_order(n))
}

fn validate_parameter(name: &str, value: f64, lower: f64) -> Result<(), GaussRuleError> {
    if !value.is_finite() || value <= lower {
        return Err(invalid_parameter(
            name,
            value,
            &format!("the parameter must be finite and greater than {lower}"),
        ));
    }
    Ok(())
}

/// Common Golub–Welsch construction and derivative-based Christoffel weights.
///
/// Ported from SciPy `_gen_roots_and_weights`. The Jacobi matrix is diagonalized
/// by colmat; one Newton step polishes each eigenvalue. The weights are
/// normalized from `1 / (P_(n-1)(x) P'_n(x))` to the analytic zeroth moment.
fn _gen_roots_and_weights(n: usize, family: Family) -> Result<GaussRule, GaussRuleError> {
    let n_i64 = validate_order(n)?;
    let mu = family.mu();
    if !mu.is_finite() || mu <= 0.0 {
        return Err(numerical_failure(
            "the weight integral is not representable as a positive finite f64",
        ));
    }

    let mut diagonal = Diag::zeros(n);
    let mut subdiagonal = Diag::zeros(n);
    for k in 0..n {
        diagonal[k] = family.diagonal(k);
        if !diagonal[k].is_finite() {
            return Err(numerical_failure(
                "a Jacobi-matrix diagonal entry is not finite",
            ));
        }
        if k + 1 < n {
            subdiagonal[k] = family.off_diagonal(k + 1);
            if !subdiagonal[k].is_finite() || subdiagonal[k] <= 0.0 {
                return Err(numerical_failure(
                    "a Jacobi-matrix off-diagonal entry is not positive and finite",
                ));
            }
        }
    }
    let mut eigenvalues = Diag::zeros(n);
    let params = Spec::<SelfAdjointEvdParams, f64>::default();
    let req = tridiagonal_self_adjoint_evd_scratch::<f64>(
        n,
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
    .map_err(|_| numerical_failure("colmat tridiagonal self-adjoint EVD did not converge"))?;

    let mut nodes = (0..n).map(|i| eigenvalues[i]).collect::<Vec<_>>();
    let mut log_weights = Vec::with_capacity(n);
    for x in &mut nodes {
        let value = family.value(n_i64, *x);
        let derivative = family.derivative(n_i64, *x);
        if !value.is_finite() || !derivative.is_finite() || derivative == 0.0 {
            return Err(numerical_failure(
                "polynomial evaluation failed while polishing a quadrature node",
            ));
        }
        let correction = value / derivative;
        if !correction.is_finite() {
            return Err(numerical_failure("Newton correction is not finite"));
        }
        *x -= correction;
        let previous = family.value(n_i64 - 1, *x);
        let derivative = family.derivative(n_i64, *x);
        if !previous.is_finite() || previous == 0.0 || !derivative.is_finite() || derivative == 0.0
        {
            return Err(numerical_failure(
                "polynomial values do not define finite Christoffel weights",
            ));
        }
        log_weights.push(-previous.abs().ln() - derivative.abs().ln());
    }

    if let Some(center) = family.symmetry_center() {
        for i in 0..n / 2 {
            let j = n - i - 1;
            let offset = 0.5 * (nodes[j] - nodes[i]);
            nodes[i] = center - offset;
            nodes[j] = center + offset;
            let maximum = log_weights[i].max(log_weights[j]);
            let log_weight = maximum
                + (0.5 * ((log_weights[i] - maximum).exp() + (log_weights[j] - maximum).exp()))
                    .ln();
            log_weights[i] = log_weight;
            log_weights[j] = log_weight;
        }
        if n % 2 == 1 {
            nodes[n / 2] = center;
        }
    }

    let max_log_weight = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_log_weight.is_finite() {
        return Err(numerical_failure(
            "quadrature weights could not be normalized",
        ));
    }
    let mut weights = log_weights
        .iter()
        .map(|log_weight| (log_weight - max_log_weight).exp())
        .collect::<Vec<_>>();
    let sum = weights.iter().sum::<f64>();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(numerical_failure(
            "quadrature weights have a non-finite sum",
        ));
    }
    let scale = mu / sum;
    for weight in &mut weights {
        *weight *= scale;
    }
    if nodes.iter().any(|node| !node.is_finite())
        || weights.iter().any(|weight| !weight.is_finite())
    {
        return Err(numerical_failure(
            "a quadrature node or weight is not finite",
        ));
    }
    if nodes.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(numerical_failure(
            "quadrature nodes are not strictly increasing",
        ));
    }
    Ok(GaussRule { nodes, weights, mu })
}

fn airy_zero_abs(k: usize) -> f64 {
    let t = (1.5 * std::f64::consts::PI * (k as f64 - 0.25)).powf(2.0 / 3.0);
    t + 5.0 / (48.0 * t.powi(2)) - 5.0 / (36.0 * t.powi(5)) + 77_125.0 / (82_944.0 * t.powi(8))
        - 108_056_875.0 / (6_967_296.0 * t.powi(11))
}

/// Tricomi initial square for the k-th positive Hermite root.
fn _initial_nodes_a(n: usize, k: usize) -> f64 {
    let half = (n / 2) as f64;
    let parity = (n % 2) as f64 - 0.5;
    let numerator = 4.0 * half - 4.0 * k as f64 + 3.0;
    let nu = 2.0 * n as f64 + 1.0;
    let c = numerator * std::f64::consts::PI / nu;
    let mut tau = 0.5 * std::f64::consts::PI;
    for _ in 0..5 {
        tau -= (tau - tau.sin() - c) / (1.0 - tau.cos());
    }
    let sig = (0.5 * tau).cos().powi(2);
    let _ = parity;
    nu * sig - (5.0 / (4.0 * (1.0 - sig).powi(2)) - 1.0 / (1.0 - sig) - 0.25) / (3.0 * nu)
}

/// Gatteschi edge initial square, with Airy zeros expanded asymptotically.
fn _initial_nodes_b(n: usize, airy_index: usize) -> f64 {
    let a = -airy_zero_abs(airy_index);
    let nu = 2.0 * n as f64 + 1.0;
    let nu13 = nu.powf(1.0 / 3.0);
    let nu_13 = nu.powf(-1.0 / 3.0);
    let nu_1 = nu.recip();
    let nu_53 = nu.powf(-5.0 / 3.0);
    let nu_73 = nu.powf(-7.0 / 3.0);
    nu + 2.0_f64.powf(2.0 / 3.0) * a * nu13
        + 0.2 * 2.0_f64.powf(4.0 / 3.0) * a * a * nu_13
        + (9.0 / 140.0 - 12.0 / 175.0 * a.powi(3)) * nu_1
        + (16.0 / 1575.0 * a + 92.0 / 7875.0 * a.powi(4)) * 2.0_f64.powf(2.0 / 3.0) * nu_53
        - (15_152.0 / 3_031_875.0 * a.powi(5) + 1_088.0 / 121_275.0 * a * a)
            * 2.0_f64.powf(1.0 / 3.0)
            * nu_73
}

/// Return scaled normalized-Hermite values `(h_n, h_(n-1), exponent)`.
///
/// The values represent `H_k(x) / sqrt(2^k k!)` times `2^exponent`. The
/// recurrence is renormalized by powers of two to keep the large-order path
/// finite without lowering its precision.
fn normalized_hermite_pair(n: usize, x: f64) -> (f64, f64, i32) {
    debug_assert!(n > 0);
    let mut previous = 1.0;
    let mut current = std::f64::consts::SQRT_2 * x;
    let mut exponent = 0_i32;
    for k in 1..n {
        let next = (2.0 / (k as f64 + 1.0)).sqrt() * x * current
            - (k as f64 / (k as f64 + 1.0)).sqrt() * previous;
        previous = current;
        current = next;
        let largest = previous.abs().max(current.abs());
        if !largest.is_finite() {
            return (f64::NAN, f64::NAN, 0);
        }
        if largest > 2.0_f64.powi(100) || (largest != 0.0 && largest < 2.0_f64.powi(-100)) {
            let shift = largest.log2().floor() as i32;
            let scale = 2.0_f64.powi(-shift);
            previous *= scale;
            current *= scale;
            exponent += shift;
        }
    }
    (current, previous, exponent)
}

fn _roots_hermite_asy(n: usize) -> Result<GaussRule, GaussRuleError> {
    let n_i64 = validate_order(n)?;
    if n <= HERMITE_ASYMPTOTIC_SWITCH {
        return _gen_roots_and_weights(n, Family::Hermite);
    }
    let half = n / 2;
    let turnover = (0.490_820_03 * n as f64 - 4.378_596_53).round().max(0.0) as usize;
    let tricomi_count = half.min(turnover.saturating_add(1));
    let airy_count = half - tricomi_count;
    let mut positive = Vec::with_capacity(half);
    for k in 1..=tricomi_count {
        let square = _initial_nodes_a(n, k);
        if !square.is_finite() || square <= 0.0 {
            return Err(numerical_failure(
                "Tricomi initial Hermite node is not positive and finite",
            ));
        }
        positive.push(square.sqrt());
    }
    for k in (1..=airy_count).rev() {
        let square = _initial_nodes_b(n, k);
        if !square.is_finite() || square <= 0.0 {
            return Err(numerical_failure(
                "Gatteschi initial Hermite node is not positive and finite",
            ));
        }
        positive.push(square.sqrt());
    }

    let mut positive_weights = Vec::with_capacity(half);
    for node in &mut positive {
        for _ in 0..6 {
            let (h_n, h_previous, _) = normalized_hermite_pair(n, *node);
            if !h_n.is_finite() || !h_previous.is_finite() || h_previous == 0.0 {
                return Err(numerical_failure(
                    "scaled Hermite recurrence failed during Newton polishing",
                ));
            }
            let correction = (h_n / h_previous) / (2.0 * n as f64).sqrt();
            if !correction.is_finite() {
                return Err(numerical_failure(
                    "scaled Hermite Newton correction is not finite",
                ));
            }
            *node -= correction;
            if correction.abs() <= 1e-14 {
                break;
            }
        }
        if !node.is_finite() || *node <= 0.0 {
            return Err(numerical_failure(
                "a polished Hermite node is not positive and finite",
            ));
        }
        let (_, h_previous, exponent) = normalized_hermite_pair(n, *node);
        if h_previous == 0.0 || !h_previous.is_finite() {
            return Err(numerical_failure(
                "scaled Hermite derivative is zero or non-finite",
            ));
        }
        let log_h_previous = h_previous.abs().ln() + exponent as f64 * std::f64::consts::LN_2;
        let log_weight = 0.5 * std::f64::consts::PI.ln() - (n as f64).ln() - 2.0 * log_h_previous;
        positive_weights.push(log_weight.exp());
    }

    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for i in (0..half).rev() {
        nodes.push(-positive[i]);
        weights.push(positive_weights[i]);
    }
    if n % 2 == 1 {
        nodes.push(0.0);
        let (_, h_previous, exponent) = normalized_hermite_pair(n, 0.0);
        let log_h_previous = h_previous.abs().ln() + exponent as f64 * std::f64::consts::LN_2;
        let log_weight = 0.5 * std::f64::consts::PI.ln() - (n as f64).ln() - 2.0 * log_h_previous;
        weights.push(log_weight.exp());
    }
    for i in 0..half {
        nodes.push(positive[i]);
        weights.push(positive_weights[i]);
    }
    let sum = weights.iter().sum::<f64>();
    let mu = std::f64::consts::PI.sqrt();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(numerical_failure(
            "asymptotic Hermite weights do not have a finite positive sum",
        ));
    }
    let scale = mu / sum;
    for weight in &mut weights {
        *weight *= scale;
    }
    if nodes.len() != n || weights.len() != n || n_i64 as usize != n {
        return Err(numerical_failure(
            "asymptotic Hermite output has an inconsistent order",
        ));
    }
    if nodes.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(numerical_failure(
            "asymptotic Hermite nodes are not strictly increasing",
        ));
    }
    Ok(GaussRule { nodes, weights, mu })
}

/// Gauss–Legendre nodes and weights for the weight function `1` on `[-1, 1]`.
///
/// Every returned rule includes `mu = 2`. The nodes are sorted in increasing
/// order. Results are `f64`; this eigensolver-backed family does not expose a
/// `Df64` path, including when `xprec` is enabled.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] when `n` is outside `1..=4096`
/// (the eigensolve limit),
/// or [`GaussRuleErrorKind::NumericalFailure`]
/// if the eigensolver or weight calculation fails.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_legendre(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Legendre rule failed: {error}"),
/// };
/// assert!(rule.nodes()[0].abs() < 2e-15);
/// assert!((rule.weights()[0] - 2.0).abs() < 2e-15);
/// ```
pub fn roots_legendre(n: usize) -> Result<GaussRule, GaussRuleError> {
    _gen_roots_and_weights(n, Family::Legendre)
}

/// Gauss–Jacobi rule for `(1-x)^alpha (1+x)^beta` on `[-1, 1]`.
///
/// The parameters must be finite and greater than `-1`. For equal parameters
/// the constructor uses the corresponding Gegenbauer rule; `(0, 0)` uses the
/// Legendre rule. The returned `mu` is the beta integral of the weight.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] for `n` outside `1..=4096` (the eigensolve limit),
/// [`GaussRuleErrorKind::InvalidParameter`] unless both parameters are finite
/// and greater than `-1`, or [`GaussRuleErrorKind::NumericalFailure`] if the
/// eigensolver or weight calculation fails.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_jacobi(1, 1.0, 0.0) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Jacobi rule failed: {error}"),
/// };
/// assert!((rule.nodes()[0] + 1.0 / 3.0).abs() < 2e-14);
/// assert!((rule.mu() - 2.0).abs() < 2e-14);
/// ```
pub fn roots_jacobi(n: usize, alpha: f64, beta: f64) -> Result<GaussRule, GaussRuleError> {
    validate_order(n)?;
    validate_parameter("alpha", alpha, -1.0)?;
    validate_parameter("beta", beta, -1.0)?;
    if !(alpha + beta).is_finite() {
        return Err(invalid_parameter(
            "alpha + beta",
            alpha + beta,
            "the parameter sum must be finite",
        ));
    }
    if alpha == 0.0 && beta == 0.0 {
        return roots_legendre(n);
    }
    if alpha == beta {
        return roots_gegenbauer(n, alpha + 0.5);
    }
    _gen_roots_and_weights(n, Family::Jacobi { alpha, beta })
}

/// Gauss–Laguerre rule for `exp(-x)` on `[0, infinity)`.
///
/// The returned `mu` is `Gamma(1) = 1`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] for `n` outside `1..=4096` (the eigensolve limit) or
/// [`GaussRuleErrorKind::NumericalFailure`] if the eigensolver or weights fail.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_laguerre(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Laguerre rule failed: {error}"),
/// };
/// assert!((rule.nodes()[0] - 1.0).abs() < 2e-14);
/// assert!((rule.mu() - 1.0).abs() < 2e-14);
/// ```
pub fn roots_laguerre(n: usize) -> Result<GaussRule, GaussRuleError> {
    _gen_roots_and_weights(n, Family::Laguerre)
}

/// Gauss–generalized-Laguerre rule for `x^alpha exp(-x)` on `[0, infinity)`.
///
/// `alpha` must be finite and greater than `-1`; `mu` is `Gamma(alpha + 1)`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] for `n` outside `1..=4096` (the eigensolve limit),
/// [`GaussRuleErrorKind::InvalidParameter`] unless `alpha` is finite and greater
/// than `-1`, or [`GaussRuleErrorKind::NumericalFailure`] if the mass, EVD or
/// weights are not representable.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_genlaguerre(1, 1.0) {
///     Ok(rule) => rule,
///     Err(error) => panic!("generalized Laguerre rule failed: {error}"),
/// };
/// assert!((rule.nodes()[0] - 2.0).abs() < 2e-14);
/// assert!((rule.mu() - 1.0).abs() < 2e-14);
/// ```
pub fn roots_genlaguerre(n: usize, alpha: f64) -> Result<GaussRule, GaussRuleError> {
    validate_order(n)?;
    validate_parameter("alpha", alpha, -1.0)?;
    _gen_roots_and_weights(n, Family::GeneralizedLaguerre { alpha })
}

/// Gauss–Hermite rule for `exp(-x^2)` on the real line.
///
/// Orders through `150` use the Golub–Welsch eigensolve and one Newton
/// correction. Larger orders use asymptotic Hermite initial nodes and scaled
/// normalized-polynomial Newton polishing. `mu` is `sqrt(pi)`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] for `n` outside `1..=4096` (the eigensolve limit) or
/// [`GaussRuleErrorKind::NumericalFailure`] if node polishing or weight
/// normalization fails.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_hermite(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Hermite rule failed: {error}"),
/// };
/// assert!(rule.nodes()[0].abs() < 2e-15);
/// assert!((rule.mu() - std::f64::consts::PI.sqrt()).abs() < 2e-14);
/// ```
pub fn roots_hermite(n: usize) -> Result<GaussRule, GaussRuleError> {
    validate_order(n)?;
    if n <= HERMITE_ASYMPTOTIC_SWITCH {
        _gen_roots_and_weights(n, Family::Hermite)
    } else {
        _roots_hermite_asy(n)
    }
}

/// Gauss–Hermite rule for `exp(-x^2/2)` on the real line.
///
/// This is the probabilists' Hermite rule, formed by scaling the physicists'
/// rule by `sqrt(2)`. Orders through `150` use the Golub–Welsch eigensolve;
/// larger orders use the asymptotic Hermite path. `mu` is `sqrt(2 pi)`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] for `n` outside `1..=4096` (the eigensolve limit) or
/// [`GaussRuleErrorKind::NumericalFailure`] if node polishing or weights fail.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_hermitenorm(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("normalized Hermite rule failed: {error}"),
/// };
/// assert!(rule.nodes()[0].abs() < 2e-15);
/// assert!((rule.mu() - (2.0 * std::f64::consts::PI).sqrt()).abs() < 2e-14);
/// ```
pub fn roots_hermitenorm(n: usize) -> Result<GaussRule, GaussRuleError> {
    validate_order(n)?;
    if n <= HERMITE_ASYMPTOTIC_SWITCH {
        _gen_roots_and_weights(n, Family::HermiteNorm)
    } else {
        let mut rule = _roots_hermite_asy(n)?;
        let scale = std::f64::consts::SQRT_2;
        for node in &mut rule.nodes {
            *node *= scale;
        }
        for weight in &mut rule.weights {
            *weight *= scale;
        }
        rule.mu = (2.0 * std::f64::consts::PI).sqrt();
        Ok(rule)
    }
}

/// Gauss–Gegenbauer rule for `(1-x^2)^(alpha-1/2)` on `[-1, 1]`.
///
/// `alpha` must be finite and greater than `-1/2`. SciPy's limiting `alpha=0`
/// convention is retained and returns the Chebyshev-first-kind rule. `mu` is
/// `B(alpha + 1/2, 1/2)`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] for `n` outside `1..=4096` (the eigensolve limit),
/// [`GaussRuleErrorKind::InvalidParameter`] unless `alpha` is finite and above
/// `-1/2`, or [`GaussRuleErrorKind::NumericalFailure`] if the EVD or weights
/// fail.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_gegenbauer(1, 1.0) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Gegenbauer rule failed: {error}"),
/// };
/// assert!(rule.nodes()[0].abs() < 2e-15);
/// assert!((rule.mu() - std::f64::consts::PI / 2.0).abs() < 2e-14);
/// ```
pub fn roots_gegenbauer(n: usize, alpha: f64) -> Result<GaussRule, GaussRuleError> {
    validate_order(n)?;
    validate_parameter("alpha", alpha, -0.5)?;
    if alpha == 0.0 {
        return roots_chebyt(n);
    }
    if alpha == 0.5 {
        return roots_legendre(n);
    }
    _gen_roots_and_weights(n, Family::Gegenbauer { alpha })
}

#[derive(Clone, Copy)]
enum ChebyshevKind {
    First,
    Second,
}

#[derive(Clone, Copy)]
enum ChebyshevInterval {
    Unit,
    Doubled,
    Shifted,
}

// DLMF 3.5.23–24. Construct one half and reflect it so symmetric
// nodes and weights agree even at odd orders. The shifted left edge
// uses sin²(theta/2) to avoid cancellation in (1-cos(theta))/2.
fn chebyshev_rule(
    n: usize,
    kind: ChebyshevKind,
    interval: ChebyshevInterval,
) -> Result<GaussRule, GaussRuleError> {
    validate_chebyshev_order(n)?;
    use std::f64::consts::PI;
    let (shift, divisor, base_mass) = match kind {
        ChebyshevKind::First => (0.5, n as f64, PI),
        ChebyshevKind::Second => (1.0, n as f64 + 1.0, PI / 2.0),
    };
    let mu = match (interval, kind) {
        (ChebyshevInterval::Unit, _) | (ChebyshevInterval::Shifted, ChebyshevKind::First) => {
            base_mass
        }
        (ChebyshevInterval::Doubled, _) => 2.0 * base_mass,
        (ChebyshevInterval::Shifted, ChebyshevKind::Second) => base_mass / 4.0,
    };
    let mut nodes = Vec::new();
    let mut weights = Vec::new();
    for buffer in [&mut nodes, &mut weights] {
        buffer.try_reserve_exact(n).map_err(|_| {
            GaussRuleError::new(
                GaussRuleErrorKind::InvalidOrder,
                format!("quadrature order {n} is too large to allocate the rule"),
            )
        })?;
        buffer.resize(n, 0.0);
    }
    for i in 0..n.div_ceil(2) {
        let j = n - 1 - i;
        let theta = PI * ((i as f64 + shift) / divisor);
        let (left, right) = if i == j {
            let center = match interval {
                ChebyshevInterval::Unit | ChebyshevInterval::Doubled => 0.0,
                ChebyshevInterval::Shifted => 0.5,
            };
            (center, center)
        } else {
            match interval {
                ChebyshevInterval::Unit => {
                    let x = theta.cos();
                    (-x, x)
                }
                ChebyshevInterval::Doubled => {
                    let x = 2.0 * theta.cos();
                    (-x, x)
                }
                ChebyshevInterval::Shifted => {
                    let x = (0.5 * theta).sin().powi(2);
                    (x, 1.0 - x)
                }
            }
        };
        let weight = match kind {
            ChebyshevKind::First => mu / divisor,
            ChebyshevKind::Second => (2.0 * mu / divisor) * theta.sin().powi(2),
        };
        nodes[i] = left;
        nodes[j] = right;
        weights[i] = weight;
        weights[j] = weight;
    }
    Ok(GaussRule { nodes, weights, mu })
}

/// Gauss–Chebyshev first-kind rule for `(1-x^2)^(-1/2)` on `[-1, 1]`.
///
/// `mu` is `pi`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] when `n` is zero or too large
/// to allocate; there is no fixed upper bound (closed form, cost linear in `n`).
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_chebyt(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Chebyshev T rule failed: {error}"),
/// };
/// assert!(rule.nodes()[0].abs() < 2e-15);
/// assert!((rule.weights()[0] - std::f64::consts::PI).abs() < 2e-14);
/// ```
pub fn roots_chebyt(n: usize) -> Result<GaussRule, GaussRuleError> {
    chebyshev_rule(n, ChebyshevKind::First, ChebyshevInterval::Unit)
}

/// Gauss–Chebyshev second-kind rule for `(1-x^2)^(1/2)` on `[-1, 1]`.
///
/// `mu` is `pi/2`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] when `n` is zero or too large
/// to allocate; there is no fixed upper bound (closed form, cost linear in `n`).
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_chebyu(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Chebyshev U rule failed: {error}"),
/// };
/// assert!(rule.nodes()[0].abs() < 2e-15);
/// assert!((rule.mu() - std::f64::consts::PI / 2.0).abs() < 2e-14);
/// ```
pub fn roots_chebyu(n: usize) -> Result<GaussRule, GaussRuleError> {
    chebyshev_rule(n, ChebyshevKind::Second, ChebyshevInterval::Unit)
}

/// Gauss–Chebyshev C rule for `1/sqrt(1-(x/2)^2)` on `[-2, 2]`.
///
/// `mu` is `2 pi`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] when `n` is zero or too large
/// to allocate; there is no fixed upper bound (closed form, cost linear in `n`).
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_chebyc(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Chebyshev C rule failed: {error}"),
/// };
/// assert!(rule.nodes()[0].abs() < 2e-15);
/// assert!((rule.mu() - 2.0 * std::f64::consts::PI).abs() < 4e-14);
/// ```
pub fn roots_chebyc(n: usize) -> Result<GaussRule, GaussRuleError> {
    chebyshev_rule(n, ChebyshevKind::First, ChebyshevInterval::Doubled)
}

/// Gauss–Chebyshev S rule for `sqrt(1-(x/2)^2)` on `[-2, 2]`.
///
/// `mu` is `pi`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] when `n` is zero or too large
/// to allocate; there is no fixed upper bound (closed form, cost linear in `n`).
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_chebys(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("Chebyshev S rule failed: {error}"),
/// };
/// assert!(rule.nodes()[0].abs() < 2e-15);
/// assert!((rule.mu() - std::f64::consts::PI).abs() < 2e-14);
/// ```
pub fn roots_chebys(n: usize) -> Result<GaussRule, GaussRuleError> {
    chebyshev_rule(n, ChebyshevKind::Second, ChebyshevInterval::Doubled)
}

/// Shifted Gauss–Legendre rule for the constant weight on `[0, 1]`.
///
/// `mu` is `1`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] for `n` outside `1..=4096` (the eigensolve limit) or
/// [`GaussRuleErrorKind::NumericalFailure`] if the eigensolver or weights fail.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_sh_legendre(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("shifted Legendre rule failed: {error}"),
/// };
/// assert!((rule.nodes()[0] - 0.5).abs() < 2e-15);
/// assert!((rule.mu() - 1.0).abs() < 2e-15);
/// ```
pub fn roots_sh_legendre(n: usize) -> Result<GaussRule, GaussRuleError> {
    _gen_roots_and_weights(n, Family::ShiftedLegendre)
}

/// Shifted Gauss–Jacobi rule for `(1-x)^(p-q) x^(q-1)` on `[0, 1]`.
///
/// `p-q` must be greater than `-1`, and `q` must be positive. The returned
/// `mu` is `B(q, p-q+1)`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] for `n` outside `1..=4096` (the eigensolve limit),
/// [`GaussRuleErrorKind::InvalidParameter`] unless both parameters are finite,
/// `p-q > -1` and `q > 0`, or [`GaussRuleErrorKind::NumericalFailure`] if the
/// mass, EVD or weights fail.
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_sh_jacobi(1, 2.0, 1.0) {
///     Ok(rule) => rule,
///     Err(error) => panic!("shifted Jacobi rule failed: {error}"),
/// };
/// assert!((rule.nodes()[0] - 1.0 / 3.0).abs() < 2e-14);
/// assert!((rule.mu() - 0.5).abs() < 2e-14);
/// ```
pub fn roots_sh_jacobi(n: usize, p: f64, q: f64) -> Result<GaussRule, GaussRuleError> {
    validate_order(n)?;
    if !p.is_finite() {
        return Err(invalid_parameter("p", p, "the parameter must be finite"));
    }
    validate_parameter("q", q, 0.0)?;
    let alpha = p - q;
    let beta = q - 1.0;
    if !alpha.is_finite() || alpha <= -1.0 {
        return Err(invalid_parameter(
            "p - q",
            alpha,
            "the difference must be finite and greater than -1",
        ));
    }
    _gen_roots_and_weights(n, Family::ShiftedJacobi { p, q, alpha, beta })
}

/// Shifted Gauss–Chebyshev first-kind rule for `(x(1-x))^(-1/2)` on `[0, 1]`.
///
/// `mu` is `pi`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] when `n` is zero or too large
/// to allocate; there is no fixed upper bound (closed form, cost linear in `n`).
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_sh_chebyt(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("shifted Chebyshev T rule failed: {error}"),
/// };
/// assert!((rule.nodes()[0] - 0.5).abs() < 2e-15);
/// assert!((rule.mu() - std::f64::consts::PI).abs() < 2e-14);
/// ```
pub fn roots_sh_chebyt(n: usize) -> Result<GaussRule, GaussRuleError> {
    chebyshev_rule(n, ChebyshevKind::First, ChebyshevInterval::Shifted)
}

/// Shifted Gauss–Chebyshev second-kind rule for `(x(1-x))^(1/2)` on `[0, 1]`.
///
/// `mu` is `pi/8`.
///
/// # Errors
///
/// Returns [`GaussRuleErrorKind::InvalidOrder`] when `n` is zero or too large
/// to allocate; there is no fixed upper bound (closed form, cost linear in `n`).
///
/// # Examples
///
/// ```
/// let rule = match tsci_specials::roots_sh_chebyu(1) {
///     Ok(rule) => rule,
///     Err(error) => panic!("shifted Chebyshev U rule failed: {error}"),
/// };
/// assert!((rule.nodes()[0] - 0.5).abs() < 2e-15);
/// assert!((rule.mu() - std::f64::consts::PI / 8.0).abs() < 2e-14);
/// ```
pub fn roots_sh_chebyu(n: usize) -> Result<GaussRule, GaussRuleError> {
    chebyshev_rule(n, ChebyshevKind::Second, ChebyshevInterval::Shifted)
}
