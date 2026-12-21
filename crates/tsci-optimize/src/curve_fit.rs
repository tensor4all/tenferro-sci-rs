//! Nonlinear least-squares curve fitting with SVD parameter covariance estimation.
//!
//! Provenance: follows SciPy v1.16.3, `scipy/optimize/_minpack_py.py`
//! (`curve_fit`, `_wrap_func`, `_wrap_jac`) at commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`. SciPy's BSD-3-Clause license
//! notice is shipped in `LICENSE-BSD-3-Clause-scipy` alongside MINPACK's
//! `LICENSE-NOTICE-minpack`.
//!
//! [`curve_fit`] and [`curve_fit_with_jacobian`] fit a parametric model
//! `y ≈ f(xdata, params)` on top of [`crate::least_squares`]. Observation uncertainties may
//! be omitted, given as a scalar or 1-D standard-deviation vector
//! (`Sigma::Scalar`, `Sigma::StdDev`), or given as a symmetric positive-definite
//! 2-D covariance matrix (`Sigma::Covariance`) factored by Cholesky
//! (`L Lᵀ = C`) through `colmat`.
//!
//! Parameter covariance `pcov` is estimated from the weighted Jacobian `J` at
//! the converged solution by a thin SVD through `colmat`:
//! `pcov = V Σ⁻² Vᵀ`, using SciPy's singular-value cut-off
//! `threshold = f64::EPSILON * max(m, n) * s[0]`. When the Jacobian is
//! rank-deficient (`s[0] <= 0` or any singular value `<= threshold`), when
//! `absolute_sigma` is `false` and `m <= n`, or when intermediate values
//! overflow, every entry of `pcov` is set to `f64::INFINITY` and
//! [`Report::covariance_indeterminate`] is `true` (matching SciPy's
//! `OptimizeWarning` behavior). Otherwise, when `absolute_sigma` is `false`,
//! `pcov` is scaled by the reduced residual variance `chisq / (m - n)`.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::curve_fit` | Agreement |
//! |---|---|---|
//! | `curve_fit(method="lm", jac=None)` | [`curve_fit`] | Checked on 33 cases from SciPy `TestCurveFit` plus exponential-decay and Lorentzian physics fits (`tests/data/curve_fit/README.md`): `popt` within `1e-5` relative of SciPy `curve_fit(method="lm")` (`1e-6` vs `least_squares(method="lm")`); `pcov` within `2e-4` relative of SciPy `curve_fit(method="lm")` (`1e-6` vs `least_squares`+SVD); rank-deficient and zero-dof (`absolute_sigma=false`) cases return exact `+inf` `pcov` |
//! | `curve_fit(method="lm", jac=callable)` | [`curve_fit_with_jacobian`] | Same tolerances as above; analytic Jacobian is column-major `m × n` matching `least_squares` and `colmat` |
//! | `curve_fit(bounds=...)`, default method (`None`) | [`curve_fit`], [`curve_fit_with_jacobian`] with [`crate::least_squares::Options::bounds`] | Resolves to `lm` without finite bounds and `trf` with finite bounds, matching SciPy; the bounded cases in `tests/data/curve_fit/bounded_runs.csv` compare `popt`, `pcov` and `chisq` within `1e-7` relative (generator) and the Rust tests state their tolerances |
//! | `curve_fit(method="trf"\|"dogbox", bounds=..., jac=callable)` | [`curve_fit`], [`curve_fit_with_jacobian`] with `solver.method` | Supports `trf` and `dogbox` bounds, robust losses and underdetermined fits; `pcov` uses SciPy's Moore–Penrose pseudoinverse branch (singular values at or below `eps * max(m, n) * s[0]` dropped), not the `lm` inf-on-rank-deficient branch |
//! | `full_output=True` | [`Report`] | Always populated with `popt`, `pcov`, `covariance_indeterminate`, `fvec`, `chisq`, `optimality`, `status`, `nfev`, `njev`, `function_evaluations`, `jacobian_evaluations`, and `n_observations` |
//! | `nan_policy` (`"raise"`, `"omit"`) | [`NanPolicy`] | `"raise"` rejects any non-finite data; `"omit"` filters `NaN` observations from `xdata`, `ydata`, and `sigma` before fitting; `"propagate"` is rejected in SciPy and omitted from [`NanPolicy`] |
//!
//! Deliberate API differences from SciPy:
//!
//! - `p0` is required because Rust closures do not expose parameter count via
//!   runtime introspection; pass `&vec![1.0; n]` to match SciPy's `p0=None`.
//! - `method` and `bounds` live in [`Options::solver`]
//!   ([`crate::least_squares::Options::method`] and
//!   [`crate::least_squares::Options::bounds`]); there is no second copy on
//!   [`Options`]. `method: None` resolves to `lm` without finite bounds and
//!   `trf` with them; an explicit `lm` with finite bounds is rejected.
//! - `Sigma::Scalar` and `Sigma::StdDev` require finite strictly positive standard
//!   deviations rather than dividing by zero.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::curve_fit::{curve_fit, Options};
//!
//! let x = [0.0, 1.0, 2.0, 3.0, 4.0];
//! let y = [1.0, 3.0, 5.0, 7.0, 9.0];
//! let model = |xs: &[f64], p: &[f64]| xs.iter().map(|&xi| p[0] * xi + p[1]).collect();
//! let report = curve_fit(model, &x, &y, &[1.0, 0.0], &Options::default())?;
//! assert!((report.popt[0] - 2.0).abs() < 1e-6);
//! assert!((report.popt[1] - 1.0).abs() < 1e-6);
//! # Ok::<(), tsci_optimize::curve_fit::Error>(())
//! ```

use colmat::linalg::matmul::matmul;
use colmat::linalg::solvers::Llt;
use colmat::mat::{Mat, MatMut, MatRef};
use colmat::{Accum, Par, Side};

use crate::least_squares::{self, LeastSquaresStatus};
use crate::minpack;

/// Observation uncertainty specification for `ydata`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::curve_fit::{curve_fit, Options, Sigma};
///
/// let x = [1.0, 2.0, 3.0, 4.0];
/// let y = [2.0, 4.0, 6.0, 8.0];
/// let options = Options {
///     sigma: Some(Sigma::Scalar(0.5)),
///     absolute_sigma: true,
///     ..Options::default()
/// };
/// let rep = curve_fit(|xs, p| xs.iter().map(|&xi| p[0] * xi).collect(), &x, &y, &[1.0], &options)?;
/// assert!((rep.popt[0] - 2.0).abs() < 1e-6);
/// assert!((rep.pcov[0] - 0.25 / 30.0).abs() < 1e-10);
/// # Ok::<(), tsci_optimize::curve_fit::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum Sigma {
    /// Constant strictly positive standard deviation shared by every observation.
    Scalar(f64),
    /// Per-observation strictly positive standard deviations of length `ydata.len()`.
    StdDev(Vec<f64>),
    /// Symmetric positive-definite `m × m` observation covariance matrix in column-major order.
    ///
    /// Factored via Cholesky (`L Lᵀ = C`) through `colmat`, reading the lower triangle as
    /// `scipy.linalg.cholesky(sigma, lower=True)` does.
    Covariance(Vec<f64>),
}

/// Handling of `NaN` values in `xdata` and `ydata`.
///
/// SciPy's `nan_policy="propagate"` raises `ValueError` in `curve_fit` and is therefore
/// not a variant of this enum.
///
/// # Examples
///
/// ```
/// use tsci_optimize::curve_fit::{curve_fit, NanPolicy, Options};
///
/// let x = [1.0, f64::NAN, 2.0, 3.0];
/// let y = [3.0, 99.0, 5.0, 7.0];
/// let options = Options {
///     nan_policy: NanPolicy::Omit,
///     ..Options::default()
/// };
/// let rep = curve_fit(|xs, p| xs.iter().map(|&xi| p[0] * xi + p[1]).collect(), &x, &y, &[1.0, 0.0], &options)?;
/// assert_eq!(rep.n_observations, 3);
/// assert!((rep.popt[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::curve_fit::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NanPolicy {
    /// Reject any non-finite (`NaN` or infinite) entry in `xdata` or `ydata` (default).
    #[default]
    Raise,
    /// Omit observations where either `xdata[i]` or `ydata[i]` is `NaN`, dropping the
    /// matching entries from `sigma` as well. Remaining entries must be finite.
    Omit,
}

pub use crate::least_squares::{Bounds, Method};

/// Configuration for [`curve_fit`] and [`curve_fit_with_jacobian`].
///
/// [`Default`] selects unweighted observations (`sigma: None`), relative covariance scaling
/// (`absolute_sigma: false`), [`NanPolicy::Raise`], and
/// [`least_squares::Options::default`] (whose `method: None` resolves to `lm`
/// without finite bounds and `trf` with them). Method and bounds are configured
/// on [`Options::solver`] only.
///
/// # Examples
///
/// ```
/// use tsci_optimize::curve_fit::{Method, NanPolicy, Options};
/// use tsci_optimize::least_squares;
///
/// let options = Options {
///     absolute_sigma: true,
///     nan_policy: NanPolicy::Omit,
///     solver: least_squares::Options {
///         method: Some(Method::TrustRegionReflective),
///         ..least_squares::Options::default()
///     },
///     ..Options::default()
/// };
/// assert_eq!(options.solver.method, Some(Method::TrustRegionReflective));
/// assert!(options.absolute_sigma);
/// ```
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Observation uncertainty (`None` uses uniform unit weights).
    pub sigma: Option<Sigma>,
    /// If `true`, `sigma` is treated in an absolute sense (`pcov = V Σ⁻² Vᵀ`).
    /// If `false` (default), `pcov` is scaled by the reduced residual variance `chisq / (m - n)`.
    pub absolute_sigma: bool,
    /// Handling of `NaN` values in `xdata` and `ydata`.
    pub nan_policy: NanPolicy,
    /// Options forwarded to [`crate::least_squares`], including `method` and
    /// `bounds`.
    pub solver: least_squares::Options,
}

/// Result of a [`curve_fit`] or [`curve_fit_with_jacobian`] run.
///
/// Contains both `(popt, pcov)` and the diagnostic fields corresponding to SciPy's
/// `full_output=True`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::curve_fit::{curve_fit, Options};
///
/// let x = [0.0, 1.0, 2.0, 3.0];
/// let y = [1.0, 2.9, 5.1, 7.0];
/// let rep = curve_fit(|xs, p| xs.iter().map(|&xi| p[0] * xi + p[1]).collect(), &x, &y, &[1.0, 0.0], &Options::default())?;
/// assert!(!rep.covariance_indeterminate);
/// assert!(rep.pcov_at(0, 0).unwrap() > 0.0);
/// assert_eq!(rep.perr().len(), 2);
/// # Ok::<(), tsci_optimize::curve_fit::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Report {
    /// Optimal fit parameters (`n` entries).
    pub popt: Vec<f64>,
    /// Estimated `n × n` parameter covariance matrix in column-major order
    /// (`pcov[i + j * n] = Cov(popt[i], popt[j])`).
    ///
    /// Filled with `f64::INFINITY` whenever [`Self::covariance_indeterminate`] is `true`.
    pub pcov: Vec<f64>,
    /// `true` when `pcov` could not be estimated (rank-deficient Jacobian under SciPy's SVD
    /// cut-off, `m <= n` with `absolute_sigma = false`, or non-finite intermediate values).
    pub covariance_indeterminate: bool,
    /// Weighted residual vector at `popt` (`fvec` in SciPy's `infodict`).
    pub fvec: Vec<f64>,
    /// Sum of squared weighted residuals `sum(fvec[i]^2)` (equal to `2 * least_squares.cost`
    /// for linear loss).
    pub chisq: f64,
    /// First-order optimality measure reported by the underlying solver.
    pub optimality: f64,
    /// Termination condition of the underlying solver.
    pub status: LeastSquaresStatus,
    /// Residual evaluation count using `least_squares`'s SciPy convention (excluding FD probes).
    pub nfev: usize,
    /// Analytic Jacobian evaluation count (`None` for finite differences).
    pub njev: Option<usize>,
    /// Actual number of model callback calls, including finite-difference probes.
    pub function_evaluations: usize,
    /// Number of Jacobian construction passes performed by the solver.
    pub jacobian_evaluations: usize,
    /// Number of active observations after applying [`NanPolicy`].
    pub n_observations: usize,
}

impl Report {
    /// Returns `pcov[(row, col)]`, or `None` if either index is out of bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::curve_fit::{curve_fit, Options};
    ///
    /// let rep = curve_fit(
    ///     |xs, p| xs.iter().map(|&xi| p[0] * xi).collect(),
    ///     &[1.0, 2.0, 3.0],
    ///     &[2.0, 4.1, 5.9],
    ///     &[1.0],
    ///     &Options::default(),
    /// )?;
    /// assert!(rep.pcov_at(0, 0).is_some());
    /// assert!(rep.pcov_at(1, 0).is_none());
    /// # Ok::<(), tsci_optimize::curve_fit::Error>(())
    /// ```
    pub fn pcov_at(&self, row: usize, col: usize) -> Option<f64> {
        let n = self.popt.len();
        if row < n && col < n {
            Some(self.pcov[row + col * n])
        } else {
            None
        }
    }

    /// Returns the one-standard-deviation parameter uncertainties `sqrt(diag(pcov))`.
    ///
    /// When [`Self::covariance_indeterminate`] is `true`, every entry is `f64::INFINITY`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::curve_fit::{curve_fit, Options};
    ///
    /// let rep = curve_fit(
    ///     |xs, p| xs.iter().map(|&xi| p[0] * xi).collect(),
    ///     &[1.0, 2.0, 3.0],
    ///     &[2.0, 4.1, 5.9],
    ///     &[1.0],
    ///     &Options::default(),
    /// )?;
    /// let err = rep.perr();
    /// assert_eq!(err.len(), 1);
    /// assert!(err[0].is_finite() && err[0] > 0.0);
    /// # Ok::<(), tsci_optimize::curve_fit::Error>(())
    /// ```
    pub fn perr(&self) -> Vec<f64> {
        let n = self.popt.len();
        (0..n).map(|i| self.pcov[i + i * n].sqrt()).collect()
    }
}

/// Errors returned by [`curve_fit`] and [`curve_fit_with_jacobian`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::curve_fit::{curve_fit, Error, Options};
///
/// let err = curve_fit(|xs, _| xs.to_vec(), &[1.0], &[1.0], &[], &Options::default()).unwrap_err();
/// assert_eq!(err, Error::EmptyP0);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// `p0` is empty.
    #[error("p0 must contain at least one parameter")]
    EmptyP0,
    /// `xdata` and `ydata` have different lengths.
    #[error("xdata length ({x_len}) does not match ydata length ({y_len})")]
    DataLengthMismatch { x_len: usize, y_len: usize },
    /// `ydata` is empty (or became empty after omitting `NaN`s).
    #[error("ydata must not be empty")]
    EmptyData,
    /// Fewer active observations than parameters (`m < n`).
    #[error(
        "number of parameters ({parameters}) must not exceed number of observations ({observations})"
    )]
    TooFewDataPoints {
        observations: usize,
        parameters: usize,
    },
    /// An initial parameter in `p0` is not finite.
    #[error("p0[{index}] is not finite")]
    NonFiniteP0 { index: usize },
    /// An entry in `xdata` is not finite (`NaN` under [`NanPolicy::Raise`], or infinite).
    #[error("xdata[{index}] is not finite")]
    NonFiniteXData { index: usize },
    /// An entry in `ydata` is not finite (`NaN` under [`NanPolicy::Raise`], or infinite).
    #[error("ydata[{index}] is not finite")]
    NonFiniteYData { index: usize },
    /// `sigma` has the wrong length for `ydata`.
    #[error("sigma has length {actual}, expected {expected}")]
    InvalidSigmaShape { expected: usize, actual: usize },
    /// `sigma` contains a non-finite, zero, or negative standard deviation, or a non-finite covariance entry.
    #[error("sigma[{index}] is invalid")]
    InvalidSigmaValue { index: usize },
    /// A 2-D covariance `sigma` is not positive definite (Cholesky factorization failed).
    #[error("2-D covariance sigma must be positive definite")]
    NonPositiveDefiniteSigma,
    /// Model callback returned a vector whose length does not match the active observations.
    #[error("model callback returned {actual} values, expected {expected}")]
    ModelDimension { expected: usize, actual: usize },
    /// Analytic Jacobian callback returned the wrong number of entries.
    #[error("column-major Jacobian has {actual} entries, expected {expected}")]
    JacobianDimension { expected: usize, actual: usize },
    /// Underlying [`crate::least_squares`] validation, callback, or option error.
    #[error(transparent)]
    Solver(#[from] least_squares::Error),
    /// The solver terminated without converging (for example, `max_nfev` reached).
    #[error("optimal parameters not found (solver status: {status:?})")]
    DidNotConverge { status: LeastSquaresStatus },
    /// Colmat's SVD did not converge when estimating `pcov`.
    #[error("SVD did not converge while estimating parameter covariance")]
    SvdDidNotConverge,
}

/// Fits a model `f(xdata, params)` to `(xdata, ydata)` using finite-difference least squares.
///
/// # Errors
///
/// Returns [`Error::EmptyP0`], [`Error::DataLengthMismatch`], [`Error::EmptyData`],
/// [`Error::TooFewDataPoints`], [`Error::NonFiniteP0`], [`Error::NonFiniteXData`],
/// [`Error::NonFiniteYData`], [`Error::InvalidSigmaShape`], [`Error::InvalidSigmaValue`],
/// [`Error::NonPositiveDefiniteSigma`], [`Error::ModelDimension`], [`Error::Solver`],
/// [`Error::DidNotConverge`], or [`Error::SvdDidNotConverge`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::curve_fit::{curve_fit, Options};
///
/// let x = [1.0, 2.0, 3.0, 4.0];
/// let y = [1.0, 3.2, 9.5, 13.7];
/// let rep = curve_fit(|xs, p| xs.iter().map(|&xi| xi.powf(p[0])).collect(), &x, &y, &[1.0], &Options::default())?;
/// assert!((rep.popt[0] - 1.9149).abs() < 1e-3);
/// assert!((rep.pcov[0] - 0.0016).abs() < 1e-3);
/// # Ok::<(), tsci_optimize::curve_fit::Error>(())
/// ```
pub fn curve_fit<F>(
    f: F,
    xdata: &[f64],
    ydata: &[f64],
    p0: &[f64],
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(&[f64], &[f64]) -> Vec<f64>,
{
    run::<F, fn(&[f64], &[f64]) -> Vec<f64>>(f, None, xdata, ydata, p0, options)
}

/// Fits a model `f(xdata, params)` with an analytic Jacobian `jac(xdata, params)`.
///
/// `jac` must return an `m × n` matrix in **column-major** order, where `m` is the length of
/// the slice passed to `jac` (the active observation count after [`NanPolicy`]) and `n = p0.len()`.
///
/// # Errors
///
/// Returns the same error variants as [`curve_fit`], plus [`Error::JacobianDimension`] when
/// `jac` returns the wrong number of entries.
///
/// # Examples
///
/// ```
/// use tsci_optimize::curve_fit::{curve_fit_with_jacobian, Options};
///
/// let x = [0.0, 1.0, 2.0, 3.0];
/// let y = [1.0, 3.0, 5.0, 7.0];
/// let model = |xs: &[f64], p: &[f64]| xs.iter().map(|&xi| p[0] * xi + p[1]).collect();
/// let jac = |xs: &[f64], _p: &[f64]| {
///     let mut j = Vec::with_capacity(2 * xs.len());
///     j.extend_from_slice(xs);
///     j.extend(std::iter::repeat_n(1.0, xs.len()));
///     j
/// };
/// let rep = curve_fit_with_jacobian(model, jac, &x, &y, &[1.0, 0.0], &Options::default())?;
/// assert!((rep.popt[0] - 2.0).abs() < 1e-6);
/// assert!((rep.popt[1] - 1.0).abs() < 1e-6);
/// assert!(rep.njev.unwrap_or(0) > 0);
/// # Ok::<(), tsci_optimize::curve_fit::Error>(())
/// ```
pub fn curve_fit_with_jacobian<F, J>(
    f: F,
    jac: J,
    xdata: &[f64],
    ydata: &[f64],
    p0: &[f64],
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(&[f64], &[f64]) -> Vec<f64>,
    J: FnMut(&[f64], &[f64]) -> Vec<f64>,
{
    run(f, Some(jac), xdata, ydata, p0, options)
}

enum SigmaTransform {
    None,
    Scalar(f64),
    Diag(Vec<f64>),
    Cholesky(Llt<f64>),
}

impl SigmaTransform {
    fn apply_residual(&self, residual: &mut [f64]) {
        match self {
            Self::None => {}
            Self::Scalar(inv_s) => {
                for r in residual {
                    *r *= *inv_s;
                }
            }
            Self::Diag(inv_s) => {
                for (r, w) in residual.iter_mut().zip(inv_s) {
                    *r *= *w;
                }
            }
            Self::Cholesky(llt) => {
                if residual.iter().all(|v| v.is_finite()) {
                    let m = residual.len();
                    llt.L().solve_lower_triangular_in_place(
                        MatMut::from_column_major_slice_mut(residual, m, 1),
                        Par::Seq,
                    );
                }
            }
        }
    }

    fn apply_jacobian(&self, jac: &mut [f64], m: usize, n: usize) {
        match self {
            Self::None => {}
            Self::Scalar(inv_s) => {
                for val in jac {
                    *val *= *inv_s;
                }
            }
            Self::Diag(inv_s) => {
                for j in 0..n {
                    let col = &mut jac[j * m..(j + 1) * m];
                    for (val, w) in col.iter_mut().zip(inv_s) {
                        *val *= *w;
                    }
                }
            }
            Self::Cholesky(llt) => {
                if jac.iter().all(|v| v.is_finite()) {
                    llt.L().solve_lower_triangular_in_place(
                        MatMut::from_column_major_slice_mut(jac, m, n),
                        Par::Seq,
                    );
                }
            }
        }
    }
}

struct PreparedData {
    x: Vec<f64>,
    y: Vec<f64>,
    transform: SigmaTransform,
}

fn prepare_data(
    xdata: &[f64],
    ydata: &[f64],
    p0: &[f64],
    options: &Options,
) -> Result<PreparedData, Error> {
    let n = p0.len();
    if n == 0 {
        return Err(Error::EmptyP0);
    }
    if let Some(index) = p0.iter().position(|v| !v.is_finite()) {
        return Err(Error::NonFiniteP0 { index });
    }
    if xdata.len() != ydata.len() {
        return Err(Error::DataLengthMismatch {
            x_len: xdata.len(),
            y_len: ydata.len(),
        });
    }
    let m_orig = ydata.len();
    if m_orig == 0 {
        return Err(Error::EmptyData);
    }

    // Validate sigma shape against original observation count before NaN omission, matching SciPy.
    if let Some(sigma) = &options.sigma {
        match sigma {
            Sigma::Scalar(_) => {}
            Sigma::StdDev(v) if v.len() != m_orig => {
                return Err(Error::InvalidSigmaShape {
                    expected: m_orig,
                    actual: v.len(),
                });
            }
            Sigma::StdDev(_) => {}
            Sigma::Covariance(c) => {
                let expected = m_orig.checked_mul(m_orig).ok_or(Error::InvalidSigmaShape {
                    expected: usize::MAX,
                    actual: c.len(),
                })?;
                if c.len() != expected {
                    return Err(Error::InvalidSigmaShape {
                        expected,
                        actual: c.len(),
                    });
                }
            }
        }
    }

    let (x_clean, y_clean, sigma_clean) = match options.nan_policy {
        NanPolicy::Raise => {
            if let Some(index) = xdata.iter().position(|v| !v.is_finite()) {
                return Err(Error::NonFiniteXData { index });
            }
            if let Some(index) = ydata.iter().position(|v| !v.is_finite()) {
                return Err(Error::NonFiniteYData { index });
            }
            (xdata.to_vec(), ydata.to_vec(), options.sigma.clone())
        }
        NanPolicy::Omit => {
            let mut keep = Vec::with_capacity(m_orig);
            for i in 0..m_orig {
                let xi = xdata[i];
                let yi = ydata[i];
                if xi.is_nan() || yi.is_nan() {
                    continue;
                }
                if !xi.is_finite() {
                    return Err(Error::NonFiniteXData { index: i });
                }
                if !yi.is_finite() {
                    return Err(Error::NonFiniteYData { index: i });
                }
                keep.push(i);
            }
            if keep.is_empty() {
                return Err(Error::EmptyData);
            }
            let x_filtered: Vec<f64> = keep.iter().map(|&i| xdata[i]).collect();
            let y_filtered: Vec<f64> = keep.iter().map(|&i| ydata[i]).collect();
            let m_clean = keep.len();
            let sigma_filtered = options.sigma.as_ref().map(|sigma| match sigma {
                Sigma::Scalar(s) => Sigma::Scalar(*s),
                Sigma::StdDev(v) => Sigma::StdDev(keep.iter().map(|&i| v[i]).collect()),
                Sigma::Covariance(c) => {
                    let mut sub = Vec::with_capacity(m_clean * m_clean);
                    for &col in &keep {
                        for &row in &keep {
                            sub.push(c[row + col * m_orig]);
                        }
                    }
                    Sigma::Covariance(sub)
                }
            });
            (x_filtered, y_filtered, sigma_filtered)
        }
    };

    let m = y_clean.len();
    let transform = build_sigma_transform(sigma_clean, m)?;
    Ok(PreparedData {
        x: x_clean,
        y: y_clean,
        transform,
    })
}

fn build_sigma_transform(sigma: Option<Sigma>, m: usize) -> Result<SigmaTransform, Error> {
    match sigma {
        None => Ok(SigmaTransform::None),
        Some(Sigma::Scalar(s)) => {
            if !s.is_finite() || s <= 0.0 || !(1.0 / s).is_finite() {
                return Err(Error::InvalidSigmaValue { index: 0 });
            }
            Ok(SigmaTransform::Scalar(1.0 / s))
        }
        Some(Sigma::StdDev(v)) => {
            let mut inv = Vec::with_capacity(m);
            for (index, s) in v.into_iter().enumerate() {
                if !s.is_finite() || s <= 0.0 || !(1.0 / s).is_finite() {
                    return Err(Error::InvalidSigmaValue { index });
                }
                inv.push(1.0 / s);
            }
            Ok(SigmaTransform::Diag(inv))
        }
        Some(Sigma::Covariance(c)) => {
            if let Some(index) = c.iter().position(|v| !v.is_finite()) {
                return Err(Error::InvalidSigmaValue { index });
            }
            let mat = MatRef::from_column_major_slice(&c, m, m);
            let llt = mat
                .llt(Side::Lower, Par::Seq)
                .map_err(|_| Error::NonPositiveDefiniteSigma)?;
            Ok(SigmaTransform::Cholesky(llt))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RankPolicy {
    LmCutoff,
    MoorePenrose,
}

fn compute_pcov(
    jac: &[f64],
    m: usize,
    n: usize,
    cost_for_scaling: f64,
    absolute_sigma: bool,
    policy: RankPolicy,
) -> Result<(Vec<f64>, bool), Error> {
    let indeterminate = || Ok((vec![f64::INFINITY; n * n], true));

    if jac.iter().any(|value| !value.is_finite()) {
        return indeterminate();
    }

    let j_mat = MatRef::from_column_major_slice(jac, m, n);
    let svd = j_mat
        .thin_svd(Par::Seq)
        .map_err(|_| Error::SvdDidNotConverge)?;
    let s = svd.S().column_vector();
    let v = svd.V();

    match policy {
        RankPolicy::LmCutoff => {
            let s0 = s[0];
            if !s0.is_finite() || s0 <= 0.0 {
                return indeterminate();
            }
            // SciPy's LM covariance cut-off: eps * max(m, n) * s[0].
            let threshold = f64::EPSILON * (m.max(n) as f64) * s0;
            if (0..n).any(|k| !s[k].is_finite() || s[k] <= threshold) {
                return indeterminate();
            }
            if !absolute_sigma && m <= n {
                return indeterminate();
            }
            let mut w = Mat::<f64>::zeros(n, n);
            for k in 0..n {
                for i in 0..n {
                    w[(i, k)] = v[(i, k)] / s[k];
                    if !w[(i, k)].is_finite() {
                        return indeterminate();
                    }
                }
            }
            let mut pcov_mat = Mat::<f64>::zeros(n, n);
            matmul(
                pcov_mat.as_mut(),
                Accum::Replace,
                w.as_ref(),
                w.as_ref().transpose(),
                1.0,
                Par::Seq,
            );
            let mut pcov = Vec::with_capacity(n * n);
            for j in 0..n {
                for i in 0..n {
                    let val = pcov_mat[(i, j)];
                    if !val.is_finite() {
                        return indeterminate();
                    }
                    pcov.push(val);
                }
            }
            if !absolute_sigma {
                let s_sq = cost_for_scaling / ((m - n) as f64);
                if !s_sq.is_finite() {
                    return indeterminate();
                }
                if s_sq == 0.0 {
                    pcov.fill(0.0);
                } else {
                    for val in &mut pcov {
                        *val *= s_sq;
                        if !val.is_finite() {
                            return indeterminate();
                        }
                    }
                }
            }
            Ok((pcov, false))
        }
        RankPolicy::MoorePenrose => {
            let k = m.min(n);
            let s0 = if k > 0 { s[0] } else { 0.0 };
            let threshold = if s0.is_finite() {
                f64::EPSILON * (m.max(n) as f64) * s0
            } else {
                0.0
            };
            let kept: Vec<usize> = (0..k).filter(|&index| s[index] > threshold).collect();
            let mut pcov_mat = Mat::<f64>::zeros(n, n);
            if !kept.is_empty() {
                let mut w = Mat::<f64>::zeros(n, kept.len());
                for (column, &index) in kept.iter().enumerate() {
                    for row in 0..n {
                        w[(row, column)] = v[(row, index)] / s[index];
                    }
                }
                matmul(
                    pcov_mat.as_mut(),
                    Accum::Replace,
                    w.as_ref(),
                    w.as_ref().transpose(),
                    1.0,
                    Par::Seq,
                );
            }
            let mut pcov = Vec::with_capacity(n * n);
            let mut has_nan = false;
            for column in 0..n {
                for row in 0..n {
                    let val = pcov_mat[(row, column)];
                    if val.is_nan() {
                        has_nan = true;
                    }
                    pcov.push(val);
                }
            }
            if has_nan {
                return indeterminate();
            }
            if !absolute_sigma {
                if m > n {
                    let s_sq = cost_for_scaling / ((m - n) as f64);
                    if !s_sq.is_finite() {
                        return indeterminate();
                    }
                    for val in &mut pcov {
                        *val *= s_sq;
                        if !val.is_finite() {
                            return indeterminate();
                        }
                    }
                } else {
                    return indeterminate();
                }
            }
            Ok((pcov, false))
        }
    }
}

fn bounds_are_bounded(bounds: Option<&Bounds>) -> bool {
    bounds.is_some_and(|bounds| {
        bounds
            .lower()
            .iter()
            .zip(bounds.upper())
            .any(|(&lo, &hi)| lo != f64::NEG_INFINITY || hi != f64::INFINITY)
    })
}

fn run<F, J>(
    mut f: F,
    mut jac: Option<J>,
    xdata: &[f64],
    ydata: &[f64],
    p0: &[f64],
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(&[f64], &[f64]) -> Vec<f64>,
    J: FnMut(&[f64], &[f64]) -> Vec<f64>,
{
    let resolved_method = match options.solver.method {
        Some(method) => method,
        None => {
            if bounds_are_bounded(options.solver.bounds.as_ref()) {
                Method::TrustRegionReflective
            } else {
                Method::LevenbergMarquardt
            }
        }
    };
    let prepared = prepare_data(xdata, ydata, p0, options)?;
    let m = prepared.y.len();
    let n = p0.len();
    if resolved_method == Method::LevenbergMarquardt && m < n {
        return Err(Error::TooFewDataPoints {
            observations: m,
            parameters: n,
        });
    }

    let mut model_error: Option<Error> = None;
    let mut jac_error: Option<Error> = None;
    let mut solver_options = options.solver.clone();
    solver_options.method = Some(resolved_method);

    let eval_result = {
        let x_ref = &prepared.x;
        let y_ref = &prepared.y;
        let transform_ref = &prepared.transform;

        let mut wrapped_fun = |params: &[f64]| -> Vec<f64> {
            let mut r = f(x_ref, params);
            if r.len() != m {
                if model_error.is_none() {
                    model_error = Some(Error::ModelDimension {
                        expected: m,
                        actual: r.len(),
                    });
                }
                return Vec::new();
            }
            for (ri, &yi) in r.iter_mut().zip(y_ref) {
                *ri -= yi;
            }
            transform_ref.apply_residual(&mut r);
            r
        };

        let jac_error_ref = &mut jac_error;
        let wrapped_jac = jac.as_mut().map(|jac_fn| {
            move |params: &[f64]| -> Vec<f64> {
                let mut j = jac_fn(x_ref, params);
                let expected = m * n;
                if j.len() != expected {
                    if jac_error_ref.is_none() {
                        *jac_error_ref = Some(Error::JacobianDimension {
                            expected,
                            actual: j.len(),
                        });
                    }
                    return Vec::new();
                }
                transform_ref.apply_jacobian(&mut j, m, n);
                j
            }
        });

        least_squares::least_squares_with_final_jacobian(
            &mut wrapped_fun,
            wrapped_jac,
            p0,
            &solver_options,
        )
    };

    if let Some(err) = model_error.or(jac_error) {
        return Err(err);
    }
    let (ls_report, maybe_jac) = eval_result?;
    if !ls_report.status.is_success() {
        return Err(Error::DidNotConverge {
            status: ls_report.status,
        });
    }

    let final_jac = match maybe_jac {
        Some(j) => j,
        None => {
            if resolved_method != Method::LevenbergMarquardt {
                return Err(Error::Solver(least_squares::Error::NumericalFailure));
            }
            if let Some(mut jac_fn) = jac {
                let mut j = jac_fn(&prepared.x, &ls_report.x);
                let expected = m * n;
                if j.len() != expected {
                    return Err(Error::JacobianDimension {
                        expected,
                        actual: j.len(),
                    });
                }
                if let Some(index) = j.iter().position(|v| !v.is_finite()) {
                    return Err(least_squares::Error::NonFiniteJacobian { index }.into());
                }
                prepared.transform.apply_jacobian(&mut j, m, n);
                j
            } else {
                let x_ref = &prepared.x;
                let y_ref = &prepared.y;
                let transform_ref = &prepared.transform;
                let mut fallback_err: Option<Error> = None;
                let mut wrapped_fun = |params: &[f64]| -> Vec<f64> {
                    let mut r = f(x_ref, params);
                    if r.len() != m {
                        if fallback_err.is_none() {
                            fallback_err = Some(Error::ModelDimension {
                                expected: m,
                                actual: r.len(),
                            });
                        }
                        return Vec::new();
                    }
                    for (ri, &yi) in r.iter_mut().zip(y_ref) {
                        *ri -= yi;
                    }
                    transform_ref.apply_residual(&mut r);
                    r
                };
                let res = minpack::finite_difference_jacobian_at(
                    &mut wrapped_fun,
                    &ls_report.x,
                    &ls_report.fun,
                    solver_options.epsfcn,
                );
                if let Some(err) = fallback_err {
                    return Err(err);
                }
                res?
            }
        }
    };

    let chisq = ls_report.fun.iter().map(|value| value * value).sum::<f64>();
    let covariance_cost = 2.0 * ls_report.cost;
    let policy = if resolved_method == Method::LevenbergMarquardt {
        RankPolicy::LmCutoff
    } else {
        RankPolicy::MoorePenrose
    };
    let (pcov, covariance_indeterminate) = compute_pcov(
        &final_jac,
        m,
        n,
        covariance_cost,
        options.absolute_sigma,
        policy,
    )?;

    Ok(Report {
        popt: ls_report.x,
        pcov,
        covariance_indeterminate,
        fvec: ls_report.fun,
        chisq,
        optimality: ls_report.optimality,
        status: ls_report.status,
        nfev: ls_report.nfev,
        njev: ls_report.njev,
        function_evaluations: ls_report.function_evaluations,
        jacobian_evaluations: ls_report.jacobian_evaluations,
        n_observations: m,
    })
}
