//! Unconstrained curve fitting through [`crate::least_squares`].
//!
//! Independently implemented from the linearized weighted least-squares identity
//! `Cov(p) = (Jᵀ C⁻¹ J)⁻¹`; no implementation is copied from SciPy.
//! The underlying MINPACK solver and finite differences retain their provenance
//! in `minpack.rs`. The SciPy counterpart is `scipy.optimize.curve_fit`.
//!
//! Unlike SciPy LM's infinity sentinel, unavailable covariance is an `n × n`
//! matrix of NaNs: numerical rank deficiency, unsuccessful termination, exhausted
//! covariance-probe budget, or zero residual degrees of freedom with relative sigma.
//! Rank refers to the computed finite-difference Jacobian, not exact symbolic rank.
//! Only unbounded LM is supported; finite bounds are explicitly rejected.
//!
//! ```
//! use tsci_optimize::{curve_fit::curve_fit, least_squares::Options};
//! let fit = curve_fit(|x, p| p[0] * x, &[1., 2.], &[3., 6.], &[1.],
//!     None, None, true, &Options::default())?;
//! assert!((fit.popt[0] - 3.).abs() < 1e-6);
//! assert!((fit.pcov[(0, 0)] - 0.2).abs() < 1e-6);
//! # Ok::<(), tsci_optimize::curve_fit::Error>(())
//! ```
use colmat::linalg::matmul::matmul;
use colmat::{Accum, Mat, MatMut, MatRef, Par, Side};

use crate::least_squares::{self, LeastSquaresStatus, Options};
use crate::minpack::{finite_difference_jacobian, Api};

/// Observation uncertainty; `None` in [`curve_fit`] means unit standard deviations.
///
/// ```
/// use tsci_optimize::curve_fit::Sigma;
/// let sigma = Sigma::StdDev(&[1., 2.]);
/// assert!(matches!(sigma, Sigma::StdDev(_)));
/// ```
#[derive(Clone, Copy, Debug)]
pub enum Sigma<'a> {
    /// One strictly positive, finite standard deviation per observation.
    StdDev(&'a [f64]),
    /// Symmetric positive-definite observation covariance, not precision.
    Covariance(MatRef<'a, f64>),
}

/// Fitted parameters and their linearized covariance.
///
/// ```
/// use tsci_optimize::{curve_fit::curve_fit, least_squares::Options};
/// let fit = curve_fit(|_, p| p[0], &[0., 1.], &[2., 2.], &[2.],
///     None, None, true, &Options::default())?;
/// assert_eq!(fit.popt, vec![2.]);
/// assert_eq!((fit.pcov.nrows(), fit.pcov.ncols()), (1, 1));
/// # Ok::<(), tsci_optimize::curve_fit::Error>(())
/// ```
#[derive(Debug)]
pub struct Report {
    /// Parameters at the returned iterate, including on unsuccessful termination.
    pub popt: Vec<f64>,
    /// Parameter covariance of shape `(popt.len(), popt.len())`.
    pub pcov: Mat<f64>,
    /// The underlying LM termination status.
    pub status: LeastSquaresStatus,
    /// Actual model-vector evaluations, including finite-difference covariance probes.
    /// Each vector evaluation calls the scalar model once per observation.
    pub function_evaluations: usize,
}

/// Invalid fit inputs or an underlying solver/decomposition failure.
///
/// ```
/// use tsci_optimize::curve_fit::Error;
/// assert!(Error::UnsupportedBounds.to_string().contains("unbounded"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An input dimension, value, or covariance symmetry is invalid.
    #[error("invalid curve-fit input: {0}")]
    InvalidInput(&'static str),
    /// The existing LM solver cannot enforce finite bounds.
    #[error("curve_fit supports only unbounded LM; use lower -infinity and upper +infinity")]
    UnsupportedBounds,
    /// Input/callback/solver failure, preserving the underlying error.
    #[error(transparent)]
    LeastSquares(#[from] least_squares::Error),
    /// Observation covariance was not positive definite.
    #[error("sigma covariance is not positive definite: {0}")]
    Cholesky(#[source] colmat::linalg::cholesky::llt::factor::LltError),
    /// The covariance SVD failed.
    #[error("covariance SVD failed: {0}")]
    Svd(#[source] colmat::linalg::svd::SvdError),
}

/// Fits `model(x, p)` to observations with finite-difference Levenberg–Marquardt.
///
/// `bounds` is `None` or `(lower, upper)` with one bound per parameter. Only
/// `(-∞, +∞)` bounds are supported. `sigma` weights both residuals and the final
/// Jacobian; covariance matrices are whitened with a Cholesky triangular solve.
/// With `absolute_sigma=false`, covariance is multiplied by `2 * cost / (m - n)`.
/// Singular values at or below `EPSILON * max(m, n) * largest` denote rank loss.
/// Covariance probes share `options.max_nfev` with the solver; if the remaining
/// budget cannot construct the Jacobian, `pcov` is NaN without changing status.
/// Non-finite covariance arithmetic also yields an all-NaN covariance.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for mismatched, empty or non-finite data,
/// malformed bounds, or invalid sigma; [`Error::UnsupportedBounds`] for finite
/// bounds; [`Error::Cholesky`] for non-positive-definite covariance;
/// [`Error::LeastSquares`] for solver validation/callback failures; and
/// [`Error::Svd`] if the covariance decomposition fails.
///
/// # Examples
///
/// ```
/// use tsci_optimize::{curve_fit::{curve_fit, Sigma}, least_squares::Options};
/// let fit = curve_fit(|_, p| p[0], &[0., 1.], &[2., 4.], &[0.],
///     None, Some(Sigma::StdDev(&[1., 1.])), true, &Options::default())?;
/// assert!((fit.popt[0] - 3.).abs() < 1e-6);
/// assert!((fit.pcov[(0, 0)] - 0.5).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::curve_fit::Error>(())
/// ```
// INVARIANT: explicit data, fit parameters, and existing solver options follow the requested API.
#[allow(clippy::too_many_arguments)]
pub fn curve_fit<F>(
    mut model: F,
    xdata: &[f64],
    ydata: &[f64],
    p0: &[f64],
    bounds: Option<(&[f64], &[f64])>,
    sigma: Option<Sigma<'_>>,
    absolute_sigma: bool,
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(f64, &[f64]) -> f64,
{
    let (m, n) = (ydata.len(), p0.len());
    if m == 0 || xdata.len() != m || xdata.iter().chain(ydata).any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(
            "xdata and ydata must be finite, nonempty, and equally sized",
        ));
    }
    if let Some((lower, upper)) = bounds {
        if lower.len() != n
            || upper.len() != n
            || lower
                .iter()
                .zip(upper)
                .any(|(&l, &u)| l.is_nan() || u.is_nan() || l >= u)
        {
            return Err(Error::InvalidInput(
                "bounds must match p0 and satisfy lower < upper",
            ));
        }
        if lower.iter().any(|&x| x != f64::NEG_INFINITY)
            || upper.iter().any(|&x| x != f64::INFINITY)
        {
            return Err(Error::UnsupportedBounds);
        }
    }
    let factor = match sigma {
        Some(Sigma::StdDev(s)) => {
            if s.len() != m || s.iter().any(|&v| !v.is_finite() || v <= 0.) {
                return Err(Error::InvalidInput(
                    "sigma standard deviations must be positive, finite, and match ydata",
                ));
            }
            None
        }
        Some(Sigma::Covariance(c)) => {
            if c.nrows() != m || c.ncols() != m {
                return Err(Error::InvalidInput(
                    "sigma covariance must have shape (m, m)",
                ));
            }
            for j in 0..m {
                for i in 0..m {
                    if !c[(i, j)].is_finite() || c[(i, j)] != c[(j, i)] {
                        return Err(Error::InvalidInput(
                            "sigma covariance must be finite and symmetric",
                        ));
                    }
                }
            }
            Some(c.llt(Side::Lower, Par::Seq).map_err(Error::Cholesky)?)
        }
        None => None,
    };
    let mut residuals = |p: &[f64]| {
        let mut r: Vec<f64> = xdata
            .iter()
            .zip(ydata)
            .map(|(&x, &y)| model(x, p) - y)
            .collect();
        if let Some(Sigma::StdDev(s)) = sigma {
            for (r, s) in r.iter_mut().zip(s) {
                *r /= s;
            }
        }
        if let Some(factor) = &factor {
            factor.L().solve_lower_triangular_in_place(
                MatMut::from_column_major_slice_mut(&mut r, m, 1),
                Par::Seq,
            );
        }
        r
    };
    let mut fit = least_squares::least_squares(&mut residuals, p0, options)?;
    let mut pcov = Mat::from_fn(n, n, |_, _| f64::NAN);
    if fit.status.is_success()
        && (absolute_sigma || m > n)
        && let Some(jac) = finite_difference_jacobian(
            &mut residuals,
            &fit.x,
            &fit.fun,
            options.epsfcn.max(f64::EPSILON).sqrt(),
            Api::LeastSquares,
            &mut fit.function_evaluations,
            options.max_nfev,
        )?
    {
        let svd = MatRef::from_column_major_slice(&jac, m, n)
            .thin_svd(Par::Seq)
            .map_err(Error::Svd)?;
        let s = svd.S().column_vector();
        let threshold = f64::EPSILON * m.max(n) as f64 * s[0];
        if (0..n).all(|i| s[i] > threshold) {
            let scaled = Mat::from_fn(n, n, |i, j| svd.V()[(i, j)] / s[j]);
            let scale = if absolute_sigma {
                1.
            } else {
                2. * fit.cost / (m - n) as f64
            };
            matmul(
                pcov.as_mut(),
                Accum::Replace,
                scaled.as_ref(),
                scaled.as_ref().transpose(),
                scale,
                Par::Seq,
            );
            if (0..n).any(|j| (0..n).any(|i| !pcov[(i, j)].is_finite())) {
                pcov.fill(f64::NAN);
            }
        }
    }
    Ok(Report {
        popt: fit.x,
        pcov,
        status: fit.status,
        function_evaluations: fit.function_evaluations,
    })
}
