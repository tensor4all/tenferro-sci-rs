//! AAA rational approximation: a port of `scipy.interpolate.AAA`.
//!
//! Source: SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34), `scipy/interpolate/_bary_rational.py`, class `AAA`
//! (`__init__`, `_input_validation`, `_compute_weights`, `clean_up`). The algorithm is Nakatsukasa, Sète and Trefethen,
//! "The AAA algorithm for rational approximation", SIAM J. Sci. Comput. 40 (2018); SciPy's version follows the Chebfun
//! implementation (BSD-3-Clause, `LICENSE-BSD-3-Clause-chebfun`). Every step below carries the line of `_compute_weights` it
//! translates, so a later upstream change can be diffed against it.

use crate::barycentric::{BarycentricError, BarycentricRational};
use crate::linalg::LinalgError;
use crate::scalar::{c64, Scalar};
use core::cmp::Ordering;

/// `np.finfo(float64).eps ** 0.75`, SciPy's default `rtol` (exactly 2^-39).
const DEFAULT_RTOL: f64 = 1.818_989_403_545_856_5e-12;

/// The options of `AAA(x, y, *, rtol=None, max_terms=100, clean_up=True, clean_up_tol=1e-13)`.
///
/// `Default` is SciPy's defaults.
///
/// ```
/// use tsci_interpolate::AaaConfig;
///
/// let c = AaaConfig::default();
/// assert_eq!((c.rtol, c.max_terms, c.clean_up, c.clean_up_tol), (None, 100, true, 1e-13));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AaaConfig {
    /// Relative tolerance of the stopping test `max|f - r| <= rtol * max|f|`; `None` is `eps^(3/4)` (about `1.8e-12`).
    /// It must not be negative or NaN.
    pub rtol: Option<f64>,
    /// The maximum number of AAA iterations, at least 1.
    pub max_terms: usize,
    /// Whether to remove Froissart doublets after the fit (see [`Aaa::clean_up`]).
    pub clean_up: bool,
    /// The tolerance of that removal.
    pub clean_up_tol: f64,
}

impl Default for AaaConfig {
    fn default() -> Self {
        Self {
            rtol: None,
            max_terms: 100,
            clean_up: true,
            clean_up_tol: 1e-13,
        }
    }
}

/// Errors of [`Aaa::fit`] and its relatives.
///
/// ```
/// use tsci_interpolate::{Aaa, AaaConfig, AaaError};
///
/// // `x` and `y` must have the same length, and the error says so
/// let e = Aaa::fit(&[1.0, 2.0], &[1.0], &AaaConfig::default()).unwrap_err();
/// assert_eq!(e, AaaError::LengthMismatch { x: 2, y: 1 });
/// assert!(e.to_string().contains("2 entries"));
/// ```
///
/// Which variants SciPy raises as a `ValueError` and which it only warns about is in the variants' documentation; the rest of
/// this paragraph is that documentation. SciPy raises `ValueError` for the first five and for the exhausted points, and
/// only *warns* for [`AaaError::NotConverged`].
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum AaaError {
    /// `x` and `y` have different lengths (SciPy: "`x` be the same size as the first dimension of `y`").
    #[error("`x` has {x} entries but `y` has {y}")]
    LengthMismatch {
        /// Length of `x`.
        x: usize,
        /// Length of `y`.
        y: usize,
    },
    /// An entry of `x` is NaN or infinite (SciPy: "`x` must be finite").
    #[error("`x` must be finite, entry {index} is not")]
    NonFiniteX {
        /// Index of the first offending entry.
        index: usize,
    },
    /// `max_terms` is 0 (SciPy: "`max_terms` must be an integer value greater than or equal to one").
    #[error("`max_terms` must be at least 1")]
    ZeroMaxTerms,
    /// `rtol` is negative or NaN. SciPy accepts it and then fails with "attempt to get argmax of an empty sequence" once it
    /// has used every sample, because the stopping test can never succeed.
    #[error("`rtol` must be non-negative and not NaN, got {0}")]
    InvalidRtol(f64),
    /// No sample is left after the entries with a non-finite `y` are dropped, or there was none to begin with (SciPy: a
    /// `ValueError` from numpy with a message about an empty array or sequence).
    #[error("no finite sample: `x` and `y` are empty, or every `y` is NaN or infinite")]
    NoFiniteSamples,
    /// Every sample became a support point and the tolerance was still not met (SciPy: "attempt to get argmax of an empty
    /// sequence"). This needs a tolerance that cannot be met, or a NaN in the tolerance test.
    #[error(
        "every one of the {samples} samples is a support point and the tolerance is still not met"
    )]
    PointsExhausted {
        /// The number of samples (after filtering).
        samples: usize,
    },
    /// The iteration reached `max_terms` without meeting the tolerance. SciPy only warns ("AAA failed to converge within
    /// {max_terms} iterations") and returns the fit; [`Aaa::fit`] refuses, [`Aaa::fit_best_effort`] returns it with
    /// `report().converged == false`.
    #[error("AAA did not converge within {max_terms} iterations: max |f - r| = {max_error:e}, tolerance {atol:e}")]
    NotConverged {
        /// The iteration limit that was reached.
        max_terms: usize,
        /// `max |f - r|` of the last iteration.
        max_error: f64,
        /// The absolute tolerance `rtol * max |f|` that it exceeded.
        atol: f64,
    },
    /// [`Aaa::clean_up`] flagged every support point as the nearest one of a spurious pole, so none is left.
    #[error("clean_up removed every support point")]
    AllSupportPointsRemoved,
    /// The weight vector the SVD returned is zero, so no support point is left (never observed: a singular vector has unit
    /// norm; reported instead of panicking should an SVD return NaNs that compare equal to nothing).
    #[error("AAA produced an all-zero weight vector")]
    DegenerateWeights,
    /// A colmat decomposition (SVD, generalized eigenvalue problem) did not converge.
    #[error(transparent)]
    Linalg(#[from] LinalgError),
}

impl From<BarycentricError> for AaaError {
    fn from(e: BarycentricError) -> Self {
        match e {
            BarycentricError::Linalg(l) => AaaError::Linalg(l),
            // `Aaa` builds its function itself, with consistent lengths and no batch shape: only the solver can fail.
            _ => AaaError::DegenerateWeights,
        }
    }
}

/// How a fit ended: the fields SciPy only reports through a warning or the `errors` attribute.
///
/// ```
/// use tsci_interpolate::{Aaa, AaaConfig};
///
/// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
/// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
/// let report = fit.report();
/// assert!(report.converged && report.max_error <= report.atol);
/// assert_eq!(report.iterations, fit.errors().len());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AaaReport {
    /// `true` iff the stopping test `max_error <= atol` was met. (SciPy's warning also fires when the test is met exactly at
    /// iteration `max_terms`; here `converged` is `true` then.)
    pub converged: bool,
    /// The number of AAA iterations run (`errors().len()`); at most `max_terms`.
    pub iterations: usize,
    /// `max |f - r|` over the samples after the last iteration.
    pub max_error: f64,
    /// The absolute tolerance `rtol * max |f|` of the stopping test.
    pub atol: f64,
    /// The iteration limit of the fit.
    pub max_terms: usize,
    /// The number of Froissart doublets the `clean_up` of the fit removed (0 with `clean_up: false`). SciPy warns
    /// "N Froissart doublets detected".
    pub froissart_doublets: usize,
}

/// An AAA rational approximation `r` of `y = f(x)`, with the barycentric form of `r`.
///
/// Build it with [`Aaa::fit`]. It mirrors the attributes of SciPy's `AAA`: [`support_points`](Self::support_points),
/// [`support_values`](Self::support_values), [`errors`](Self::errors), the evaluation [`eval`](Self::eval) and
/// [`poles`](Self::poles), [`residues`](Self::residues), [`roots`](Self::roots), [`clean_up`](Self::clean_up).
///
/// ```
/// use tsci_interpolate::{Aaa, AaaConfig};
///
/// // 1 / (1 + 25 x^2) is rational of degree 2: three support points reproduce it, and its poles are +-0.2 i
/// let x: Vec<f64> = (0..60).map(|i| -1.1 + 2.0 * i as f64 / 59.0).collect();
/// let y: Vec<f64> = x.iter().map(|v| 1.0 / (1.0 + 25.0 * v * v)).collect();
/// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
/// assert_eq!(fit.support_points().len(), 3);
/// let mut poles = fit.poles().unwrap();
/// poles.sort_by(|a, b| a.im.total_cmp(&b.im));
/// assert!((poles[0].im + 0.2).abs() < 1e-10 && (poles[1].im - 0.2).abs() < 1e-10);
/// ```
#[derive(Clone, Debug)]
pub struct Aaa<T: Scalar> {
    rational: BarycentricRational<T>,
    /// The samples after the dropping of non-finite values and duplicates, sorted (SciPy's `_points`, `_values`).
    points: Vec<T>,
    values: Vec<T>,
    errors: Vec<f64>,
    report: AaaReport,
}

/// The ordering numpy sorts a complex array in: real part, then imaginary part.
fn lexicographic<T: Scalar>(a: &T, b: &T) -> Ordering {
    a.re()
        .partial_cmp(&b.re())
        .unwrap_or(Ordering::Equal)
        .then(a.im().partial_cmp(&b.im()).unwrap_or(Ordering::Equal))
}

/// `np.argmax` of `|v|`: the first maximum, and the first NaN if there is one.
fn argmax_first(vals: impl Iterator<Item = f64>) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in vals.enumerate() {
        best = match best {
            None => Some((i, v)),
            Some((_, b)) if (v > b && !b.is_nan()) || (v.is_nan() && !b.is_nan()) => Some((i, v)),
            keep => keep,
        };
    }
    best.map(|(i, _)| i)
}

/// `np.linalg.norm(v, ord=np.inf)` of `|v|` values: the maximum, NaN if any is NaN.
fn max_abs(vals: impl Iterator<Item = f64>) -> f64 {
    vals.fold(0.0, |m: f64, v| {
        if v.is_nan() || m.is_nan() {
            f64::NAN
        } else {
            m.max(v)
        }
    })
}

impl<T: Scalar> Aaa<T> {
    /// Fits `r` to the samples `y_i = f(x_i)` with the AAA algorithm, and refuses a fit that did not converge.
    ///
    /// This is `AAA(x, y, rtol=..., max_terms=..., clean_up=..., clean_up_tol=...)` of SciPy with one difference in the
    /// reporting: where SciPy emits a `RuntimeWarning` ("AAA failed to converge within {max_terms} iterations") and returns
    /// the fit, this returns [`AaaError::NotConverged`]; [`Aaa::fit_best_effort`] returns the fit instead.
    ///
    /// As in SciPy, samples whose `y` is NaN or infinite are dropped, repeated `x` keep the first of their samples, and the
    /// rest are sorted by `x` (by real part, then imaginary part, for complex `x`). Real `x` and `y` are one type: for real
    /// `x` and complex `y`, convert `x` to `Complex<f64>`.
    ///
    /// # Errors
    ///
    /// [`AaaError::ZeroMaxTerms`], [`AaaError::LengthMismatch`], [`AaaError::NonFiniteX`], [`AaaError::InvalidRtol`],
    /// [`AaaError::NoFiniteSamples`], [`AaaError::PointsExhausted`], [`AaaError::NotConverged`], [`AaaError::Linalg`], and
    /// the two that the clean-up of the fit (on by default) can return, [`AaaError::AllSupportPointsRemoved`] and
    /// [`AaaError::DegenerateWeights`].
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig, AaaError};
    ///
    /// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
    ///
    /// // converges at SciPy's default tolerance
    /// assert!(Aaa::fit(&x, &y, &AaaConfig::default()).is_ok());
    ///
    /// // three terms cannot reach 1e-14: SciPy warns, this is an error
    /// let tight = AaaConfig { rtol: Some(1e-14), max_terms: 3, ..AaaConfig::default() };
    /// assert!(matches!(Aaa::fit(&x, &y, &tight), Err(AaaError::NotConverged { max_terms: 3, .. })));
    /// ```
    pub fn fit(x: &[T], y: &[T], config: &AaaConfig) -> Result<Self, AaaError> {
        let fit = Self::fit_best_effort(x, y, config)?;
        if fit.report.converged {
            Ok(fit)
        } else {
            Err(AaaError::NotConverged {
                max_terms: config.max_terms,
                max_error: fit.report.max_error,
                atol: fit.report.atol,
            })
        }
    }

    /// As [`Aaa::fit`], but a fit that hit `max_terms` without meeting the tolerance is returned, like SciPy returns it; the
    /// caller must look at `report().converged`.
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
    /// let tight = AaaConfig { rtol: Some(1e-14), max_terms: 3, ..AaaConfig::default() };
    /// let fit = Aaa::fit_best_effort(&x, &y, &tight).unwrap();
    /// assert!(!fit.report().converged);
    /// assert_eq!(fit.report().iterations, 3);
    /// ```
    ///
    /// # Errors
    ///
    /// The errors of [`Aaa::fit`] except [`AaaError::NotConverged`], including [`AaaError::AllSupportPointsRemoved`] and
    /// [`AaaError::DegenerateWeights`] from the clean-up.
    pub fn fit_best_effort(x: &[T], y: &[T], config: &AaaConfig) -> Result<Self, AaaError> {
        // AAA._input_validation, then _BarycentricRational._input_validation
        if config.max_terms < 1 {
            return Err(AaaError::ZeroMaxTerms);
        }
        if x.len() != y.len() {
            return Err(AaaError::LengthMismatch {
                x: x.len(),
                y: y.len(),
            });
        }
        if let Some(index) = x.iter().position(|v| !v.is_finite()) {
            return Err(AaaError::NonFiniteX { index });
        }
        if let Some(r) = config.rtol.filter(|r| r.is_nan() || *r < 0.0) {
            return Err(AaaError::InvalidRtol(r));
        }
        // _BarycentricRational.__init__: drop non-finite values, sort by x, keep the first of repeated x
        let mut kept: Vec<usize> = (0..x.len()).filter(|&i| y[i].is_finite()).collect();
        kept.sort_by(|&a, &b| lexicographic(&x[a], &x[b])); // stable: the first occurrence stays first
        kept.dedup_by(|b, a| x[*a] == x[*b]);
        if kept.is_empty() {
            return Err(AaaError::NoFiniteSamples);
        }
        let z: Vec<T> = kept.iter().map(|&i| x[i]).collect();
        let f: Vec<T> = kept.iter().map(|&i| y[i]).collect();

        let core = compute_weights(&z, &f, config.rtol, config.max_terms)?;
        let rational =
            BarycentricRational::new(core.support_points, core.support_values, core.weights, &[])?;
        let report = AaaReport {
            converged: core.converged,
            iterations: core.errors.len(),
            max_error: core.errors.last().copied().unwrap_or(f64::NAN),
            atol: core.atol,
            max_terms: config.max_terms,
            froissart_doublets: 0,
        };
        let mut fit = Self {
            rational,
            points: z,
            values: f,
            errors: core.errors,
            report,
        };
        if config.clean_up {
            fit.report.froissart_doublets = fit.clean_up(config.clean_up_tol)?;
        }
        Ok(fit)
    }

    /// The support points `z_j` (SciPy's `support_points`), in the order AAA chose them.
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
    /// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    /// // support points are samples, and the values are the samples' values
    /// for (z, f) in fit.support_points().iter().zip(fit.support_values()) {
    ///     assert_eq!(*f, z.exp());
    /// }
    /// assert_eq!(fit.weights().len(), fit.support_points().len());
    /// ```
    pub fn support_points(&self) -> &[T] {
        self.rational.support_points()
    }

    /// The function values at the support points (SciPy's `support_values`).
    pub fn support_values(&self) -> &[T] {
        self.rational.support_values()
    }

    /// The samples the fit used, `(x, y)`: the entries with a non-finite `y` dropped, sorted by `x` (real part, then imaginary
    /// part), the first of repeated `x` kept (SciPy's private `_points` and `_values`).
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// let x = [3.0, 1.0, 1.0, 2.0, 4.0];
    /// let y = [9.0, 1.0, f64::NAN, 4.0, 16.0]; // the second `1.0` has a NaN value and is dropped
    /// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    /// assert_eq!(fit.samples(), (&[1.0, 2.0, 3.0, 4.0][..], &[1.0, 4.0, 9.0, 16.0][..]));
    /// ```
    pub fn samples(&self) -> (&[T], &[T]) {
        (&self.points, &self.values)
    }

    /// The barycentric weights. They are the singular vector of a smallest singular value, so they are defined only up to a
    /// scalar factor (a sign for real data, a phase for complex data); `r`, the poles, residues and roots do not depend on it.
    pub fn weights(&self) -> &[T] {
        self.rational.weights()
    }

    /// `max |f - r|` over the samples after each iteration (SciPy's `errors`).
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
    /// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    /// assert!(fit.errors().windows(2).all(|e| e[1] < e[0])); // a smooth function: the error falls with every term
    /// ```
    pub fn errors(&self) -> &[f64] {
        &self.errors
    }

    /// How the fit ended; see [`AaaReport`]. (An example is on [`AaaReport`].)
    pub fn report(&self) -> &AaaReport {
        &self.report
    }

    /// The underlying barycentric rational function.
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
    /// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    /// assert!(fit.rational().batch_shape().is_empty()); // AAA is scalar-valued
    /// ```
    pub fn rational(&self) -> &BarycentricRational<T> {
        &self.rational
    }

    /// Evaluates `r` at every point of `z` (SciPy's `r(z)`).
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
    /// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    /// let r = fit.eval(&[0.5]);
    /// assert!((r[0] - 0.5_f64.exp()).abs() < 1e-10);
    /// ```
    pub fn eval(&self, z: &[T]) -> Vec<T> {
        self.rational.eval(z)
    }

    /// Evaluates `r` at one point.
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
    /// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    /// assert!((fit.eval_one(0.5) - 0.5_f64.exp()).abs() < 1e-10);
    /// ```
    pub fn eval_one(&self, z: T) -> T {
        self.rational
            .eval(&[z])
            .first()
            .copied()
            .unwrap_or_else(T::zero)
    }

    /// The poles of `r`, repeated according to multiplicity, in no particular order (SciPy's `poles()`).
    ///
    /// The finite eigenvalues of the pole pencil: an eigenvalue at infinity that the solver returns as a huge finite number
    /// (`beta` tiny, not exactly zero) is kept, as in SciPy; a caller who wants only the poles near the data filters by
    /// magnitude.
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// // f(x) = 1 / (x - 0.3) + exp(x) has the pole 0.3 with residue 1
    /// let x: Vec<f64> = (0..100).map(|i| i as f64 / 99.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| 1.0 / (v - 0.3) + v.exp()).collect();
    /// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    /// let (poles, residues) = (fit.poles().unwrap(), fit.residues().unwrap());
    /// let i = (0..poles.len()).min_by(|&a, &b| (poles[a].re - 0.3).abs().total_cmp(&(poles[b].re - 0.3).abs())).unwrap();
    /// assert!((poles[i].re - 0.3).abs() < 1e-9 && poles[i].im.abs() < 1e-9);
    /// assert!((residues[i].re - 1.0).abs() < 1e-6);
    /// ```
    ///
    /// # Errors
    ///
    /// [`AaaError::Linalg`] if the generalized eigenvalue problem does not converge.
    pub fn poles(&self) -> Result<Vec<c64>, AaaError> {
        Ok(self.rational.poles()?)
    }

    /// The residues of `r` at [`poles`](Self::poles), in the same order (SciPy's `residues()`); see `poles` for an example.
    ///
    /// # Errors
    ///
    /// [`AaaError::Linalg`] if the generalized eigenvalue problem does not converge.
    pub fn residues(&self) -> Result<Vec<c64>, AaaError> {
        Ok(self.rational.residues()?)
    }

    /// The zeros of `r`, repeated according to multiplicity, in no particular order (SciPy's `roots()`). Like the poles, an
    /// eigenvalue at infinity may come back as a huge finite number.
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// // (x - 1/4) / (1 + x^2) has the root 1/4; the pole pencil's eigenvalues at infinity (a huge finite number when the
    /// // solver does not return an exact infinity) are not roots, so cut them
    /// let x: Vec<f64> = (0..50).map(|i| -1.1 + 2.0 * i as f64 / 49.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| (v - 0.25) / (1.0 + v * v)).collect();
    /// let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    /// let roots: Vec<_> = fit.roots().unwrap().into_iter().filter(|r| r.norm() < 1e8).collect();
    /// assert_eq!(roots.len(), 1);
    /// assert!((roots[0].re - 0.25).abs() < 1e-10 && roots[0].im.abs() < 1e-10);
    /// ```
    ///
    /// # Errors
    ///
    /// [`AaaError::Linalg`] if the generalized eigenvalue problem does not converge.
    pub fn roots(&self) -> Result<Vec<c64>, AaaError> {
        Ok(self.rational.roots()?)
    }

    /// Removes Froissart doublets (SciPy's `clean_up(cleanup_tol)`), once, and returns how many were found.
    ///
    /// A pole is spurious if `|residue| / (distance to the nearest sample) < cleanup_tol * gmean(|f|)`. For each spurious
    /// pole the nearest support point is dropped, and the weights are recomputed by a least-squares problem over the
    /// remaining samples (the right singular vector of the smallest singular value).
    ///
    /// # Errors
    ///
    /// [`AaaError::Linalg`] if a decomposition does not converge, [`AaaError::AllSupportPointsRemoved`] if every support
    /// point was dropped (SciPy raises an `IndexError` there).
    ///
    /// ```
    /// use tsci_interpolate::{Aaa, AaaConfig};
    ///
    /// let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| v.exp()).collect();
    /// let mut fit = Aaa::fit(&x, &y, &AaaConfig { clean_up: false, ..AaaConfig::default() }).unwrap();
    /// assert_eq!(fit.clean_up(1e-13).unwrap(), 0); // nothing spurious in a clean fit
    /// ```
    pub fn clean_up(&mut self, cleanup_tol: f64) -> Result<usize, AaaError> {
        // geometric mean of |values|: exp(mean(log(|f|))), 0 if some value is 0 (log(0) = -inf)
        let n = self.values.len() as f64;
        let gmean = (self.values.iter().map(|v| v.abs().ln()).sum::<f64>() / n).exp();

        let poles = self.rational.poles()?;
        let residues = self.rational.residues_at(&poles);
        let min_dist = |p: &c64| {
            self.points
                .iter()
                .map(|z| (*p - z.to_c64()).norm())
                .fold(f64::INFINITY, |m, d| if d < m { d } else { m })
        };
        // negligible residues; a NaN ratio (0 / 0) compares false and is not flagged
        let spurious: Vec<usize> = (0..poles.len())
            .filter(|&i| residues[i].norm() / min_dist(&poles[i]) < cleanup_tol * gmean)
            .collect();
        if spurious.is_empty() {
            return Ok(0);
        }

        // for each spurious pole find and remove the closest support point
        let sp = self.rational.support_points();
        let mut drop = vec![false; sp.len()];
        for &i in &spurious {
            let k = argmax_first(sp.iter().map(|s| -(s.to_c64() - poles[i]).norm())).unwrap_or(0);
            drop[k] = true;
        }
        let new_sp: Vec<T> = (0..sp.len()).filter(|&k| !drop[k]).map(|k| sp[k]).collect();
        let sv = self.rational.support_values();
        let new_sv: Vec<T> = (0..sv.len()).filter(|&k| !drop[k]).map(|k| sv[k]).collect();
        let m = new_sp.len();
        if m == 0 {
            return Err(AaaError::AllSupportPointsRemoved);
        }

        // remove the support points from the sample set
        let (mut z, mut f) = (Vec::new(), Vec::new());
        for (zi, fi) in self.points.iter().zip(&self.values) {
            if !new_sp.contains(zi) {
                z.push(*zi);
                f.push(*fi);
            }
        }

        // recompute the weights: least squares over the remaining samples
        let rows = z.len();
        let weights = if rows == 0 {
            // the SVD of an empty matrix has V = I, and the last row of V^H is the last unit vector
            let mut w = vec![T::zero(); m];
            w[m - 1] = T::from_real(1.0);
            w
        } else {
            let mut a = Vec::with_capacity(rows * m);
            for k in 0..m {
                for i in 0..rows {
                    let c = (z[i] - new_sp[k]).recip(); // Cauchy matrix
                    a.push(f[i] * c - c * new_sv[k]); // Loewner matrix
                }
            }
            let (_, v) = <T as crate::scalar::sealed::Sealed>::svd_right(&a, rows, m)?;
            v[(m - 1) * m..m * m].to_vec() // conj(V^H[m-1, :]) is the last column of V
        };
        self.rational.set_support(new_sp, new_sv, weights);
        Ok(spurious.len())
    }
}

#[cfg(test)]
impl<T: Scalar> Aaa<T> {
    /// A fit in a given state (for parity tests of `clean_up` and of the pole/residue/root maps on SciPy's own state).
    pub(crate) fn from_state(
        points: Vec<T>,
        values: Vec<T>,
        sp: Vec<T>,
        sv: Vec<T>,
        w: Vec<T>,
    ) -> Self {
        let rational = BarycentricRational::new(sp, sv, w, &[]).expect("consistent state");
        let report = AaaReport {
            converged: true,
            iterations: 0,
            max_error: 0.0,
            atol: 0.0,
            max_terms: 0,
            froissart_doublets: 0,
        };
        Self {
            rational,
            points,
            values,
            errors: Vec::new(),
            report,
        }
    }
}

#[cfg(test)]
mod reference_tests;

struct Core<T> {
    support_points: Vec<T>,
    support_values: Vec<T>,
    weights: Vec<T>,
    errors: Vec<f64>,
    atol: f64,
    converged: bool,
}

/// `AAA._compute_weights`. Comments give the corresponding SciPy statements.
fn compute_weights<T: Scalar>(
    z: &[T],
    f: &[T],
    rtol: Option<f64>,
    max_terms: usize,
) -> Result<Core<T>, AaaError> {
    // M = np.size(z); mask = np.ones(M); rtol = eps**0.75 if rtol is None; atol = rtol * norm(f, inf)
    let big_m = z.len();
    let mut mask = vec![true; big_m];
    let rtol = rtol.unwrap_or(DEFAULT_RTOL);
    let atol = rtol * max_abs(f.iter().map(|v| v.abs()));
    let mut zj: Vec<T> = Vec::new();
    let mut fj: Vec<T> = Vec::new();
    // Cauchy matrix C and Loewner matrix A, column-major, one column of `big_m` entries per iteration
    let mut c: Vec<T> = Vec::new();
    let mut a: Vec<T> = Vec::new();
    let mut errors: Vec<f64> = Vec::new();
    // R = np.repeat(np.mean(f), M)
    let mean = f
        .iter()
        .fold(T::zero(), |s, &v| s + v)
        .fdiv(T::from_real(big_m as f64));
    let mut r = vec![mean; big_m];
    let mut wj: Vec<T> = Vec::new();
    let mut converged = false;

    for m in 0..max_terms {
        // jj = np.argmax(np.abs(f[mask] - R[mask])): select the next support point
        let candidates: Vec<usize> = (0..big_m).filter(|&i| mask[i]).collect();
        let jj = argmax_first(candidates.iter().map(|&i| (f[i] - r[i]).abs()))
            .ok_or(AaaError::PointsExhausted { samples: big_m })?;
        let idx = candidates[jj];
        zj.push(z[idx]);
        fj.push(f[idx]);
        // C[:, m] = 1 / (z - z[mask][jj]); the entry at the support point is inf and is patched up below
        c.extend(z.iter().map(|&zi| (zi - z[idx]).recip()));
        mask[idx] = false;
        // A[:, m] = (f - fj[m]) * C[:, m]
        let fm = fj[m];
        a.extend((0..big_m).map(|i| (f[i] - fm) * c[m * big_m + i]));

        // Compute weights
        let rows: Vec<usize> = (0..big_m).filter(|&i| mask[i]).collect();
        let cols = m + 1;
        let sub: Vec<T> = (0..cols)
            .flat_map(|j| rows.iter().map(move |&i| (i, j)))
            .map(|(i, j)| a[j * big_m + i])
            .collect();
        if rows.len() >= cols {
            // The usual tall-skinny case: _, s, V = svd(A[mask, :m+1], full_matrices=False)
            let (s, v) = <T as crate::scalar::sealed::Sealed>::svd_right(&sub, rows.len(), cols)?;
            // mm = s == np.min(s): treat the case of multiple minimal singular values
            let smin = s.iter().copied().fold(f64::INFINITY, f64::min);
            let mm: Vec<usize> = (0..s.len()).filter(|&k| s[k] == smin).collect();
            // wj = V.conj()[mm, :].sum(axis=0) / np.sqrt(mm.sum()): the columns of V, i.e. rows of V^H conjugated
            let norm = T::from_real((mm.len() as f64).sqrt());
            wj = (0..cols)
                .map(|i| {
                    mm.iter()
                        .fold(T::zero(), |acc, &k| acc + v[k * cols + i])
                        .fdiv(norm)
                })
                .collect();
        } else {
            // Fewer rows than columns: V = null_space(A[mask, :m+1])
            let (num, v) = if rows.is_empty() {
                // the SVD of an empty matrix has V = I and no singular value
                let mut id = vec![T::zero(); cols * cols];
                for i in 0..cols {
                    id[i * cols + i] = T::from_real(1.0);
                }
                (0, id)
            } else {
                let (s, v) =
                    <T as crate::scalar::sealed::Sealed>::svd_right(&sub, rows.len(), cols)?;
                // scipy.linalg.null_space: tol = max(s) * eps * max(M, N); num = sum(s > tol)
                let tol = s.iter().copied().fold(0.0, f64::max)
                    * f64::EPSILON
                    * rows.len().max(cols) as f64;
                (s.iter().filter(|&&sv| sv > tol).count(), v)
            };
            let nm = cols - num;
            // wj = V.sum(axis=-1) / np.sqrt(nm): the null space vectors are the columns num.. of V
            let norm = T::from_real((nm as f64).sqrt());
            wj = (0..cols)
                .map(|i| {
                    (num..cols)
                        .fold(T::zero(), |acc, k| acc + v[k * cols + i])
                        .fdiv(norm)
                })
                .collect();
        }

        // Compute rational approximant. Omit columns with wj == 0
        let i0: Vec<usize> = (0..cols).filter(|&k| wj[k] != T::zero()).collect();
        let c_sub: Vec<T> = i0
            .iter()
            .flat_map(|&k| c[k * big_m..(k + 1) * big_m].iter().copied())
            .collect();
        // rhs = [wj * fj | wj]: numerator and denominator in one product, N = C[:, i0] @ (wj[i0] * fj[i0]), D = C[:, i0] @ wj[i0]
        let mut rhs: Vec<T> = i0.iter().map(|&k| wj[k] * fj[k]).collect();
        rhs.extend(i0.iter().map(|&k| wj[k]));
        let nd = <T as crate::scalar::sealed::Sealed>::matmul(&c_sub, big_m, i0.len(), &rhs, 2);
        // Interpolate at support points with wj != 0: where D is inf or NaN, D = 1 and N = f
        for i in 0..big_m {
            let (n_i, d_i) = (nd[i], nd[big_m + i]);
            r[i] = if d_i.is_inf() || d_i.is_nan() {
                f[i]
            } else {
                n_i.fdiv(d_i)
            };
        }

        // Check if converged: max_error = norm(f - R, inf)
        let max_error = max_abs((0..big_m).map(|i| (f[i] - r[i]).abs()));
        errors.push(max_error);
        if max_error <= atol {
            converged = true;
            break;
        }
    }

    // Remove support points with zero weight (and trim the unused allocation, which `Vec` already did)
    let keep: Vec<usize> = (0..wj.len()).filter(|&k| wj[k] != T::zero()).collect();
    Ok(Core {
        support_points: keep.iter().map(|&k| zj[k]).collect(),
        support_values: keep.iter().map(|&k| fj[k]).collect(),
        weights: keep.iter().map(|&k| wj[k]).collect(),
        errors,
        atol,
        converged,
    })
}
