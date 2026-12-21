//! Powell's derivative-free direction-set minimization in ask/tell form.
//!
//! Translated from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_optimize.py`: `_minimize_powell`, `fmin_powell`, `_linesearch_powell`,
//! `_line_for_search`, `_recover_from_bracket_error`. The line minimizations reuse this
//! crate's [`crate::minimize_scalar`] ask/tell states (`Brent` with a downhill bracket and
//! `bounded` Brent), matching SciPy's `_minimize_scalar_brent` and `_minimize_scalar_bounded`.
//! SciPy is BSD-3-Clause; its license text is shipped as `LICENSE-BSD-3-Clause-scipy`.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::powell` | Agreement |
//! |---|---|---|
//! | `minimize(method="Powell", bounds=...)`, `fmin_powell` (`_minimize_powell`) | [`PowellState`], [`minimize`], [`fmin_powell`] | Requested points, accepted iterates, `direc`, status, `nit` and `nfev` match SciPy 1.16.3 within the tolerances stated in `tests/data/powell/README.md` |
//!
//! Bounds are per-coordinate `(Option<f64>, Option<f64>)`; an initial point outside the bounds is
//! accepted (as SciPy warns and proceeds). [`PowellOptions::direc`] supplies the initial direction
//! rows. `callback` and `disp` are not provided, matching the other closure drivers in this crate.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::powell::{minimize, PowellConfig, PowellOptions, Termination};
//!
//! let config = PowellConfig::new(PowellOptions::default())?;
//! let report = minimize(|_, x: &Vec<f64>| (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2), vec![0.0, 0.0], &config, &mut ())?;
//! assert_eq!(report.termination, Termination::Converged);
//! assert!((report.x[0] - 1.0).abs() < 1e-4 && (report.x[1] + 2.0).abs() < 1e-4);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::minimize_scalar::{
    MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod, ScalarReport, ScalarStep,
};
use crate::Vector;

/// Why a [`PowellConfig`] was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{ConfigError, PowellConfig, PowellOptions};
///
/// let mut options = PowellOptions::default();
/// options.xtol = f64::NAN;
/// assert_eq!(PowellConfig::new(options), Err(ConfigError::NonFiniteTolerance));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// `xtol` or `ftol` is NaN or infinite.
    #[error("xtol and ftol must be finite")]
    NonFiniteTolerance,
    /// `xtol` or `ftol` is negative.
    #[error("xtol and ftol must be nonnegative")]
    NegativeTolerance,
}

/// Options for [`PowellConfig`].
///
/// The defaults match SciPy 1.16.3: `xtol = ftol = 1e-4`, no explicit iteration or
/// evaluation cap (SciPy's `1000 * n` default is applied by [`PowellConfig::limits`]),
/// no bounds or custom directions, and no history.
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{PowellConfig, PowellOptions};
///
/// let mut options = PowellOptions::default();
/// options.return_all = true;
/// let config = PowellConfig::new(options)?;
/// assert!(config.options().return_all);
/// # Ok::<(), tsci_optimize::powell::ConfigError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PowellOptions {
    /// Line-search relative tolerance; the scalar minimizer receives `100 * xtol`.
    pub xtol: f64,
    /// Relative tolerance on the function reduction.
    pub ftol: f64,
    /// Maximum accepted iterations; defaults to `1000 * n` when both limits are absent.
    pub maxiter: Option<usize>,
    /// Maximum objective evaluations; defaults to `1000 * n` when both limits are absent.
    pub maxfev: Option<usize>,
    /// Per-coordinate lower and upper bounds. `None` means unbounded.
    pub bounds: Option<Vec<(Option<f64>, Option<f64>)>>,
    /// Initial direction rows, one per coordinate, as in SciPy's `direc`.
    pub direc: Option<Vec<Vec<f64>>>,
    /// Keep the initial point and the accepted point of every completed iteration.
    pub return_all: bool,
}

impl Default for PowellOptions {
    fn default() -> Self {
        Self {
            xtol: 1e-4,
            ftol: 1e-4,
            maxiter: None,
            maxfev: None,
            bounds: None,
            direc: None,
            return_all: false,
        }
    }
}

/// Immutable, validated options for [`PowellState`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{PowellConfig, PowellOptions};
///
/// let config = PowellConfig::new(PowellOptions::default())?;
/// assert_eq!(config.options().xtol, 1e-4);
/// # Ok::<(), tsci_optimize::powell::ConfigError>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PowellConfig {
    options: PowellOptions,
}

impl PowellConfig {
    /// Validates and stores Powell options.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::NonFiniteTolerance`] for a non-finite tolerance and
    /// [`ConfigError::NegativeTolerance`] for a negative tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::powell::{PowellConfig, PowellOptions};
    ///
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// assert_eq!(config.options().maxiter, None);
    /// # Ok::<(), tsci_optimize::powell::ConfigError>(())
    /// ```
    pub fn new(options: PowellOptions) -> Result<Self, ConfigError> {
        if !options.xtol.is_finite() || !options.ftol.is_finite() {
            return Err(ConfigError::NonFiniteTolerance);
        }
        if options.xtol < 0.0 || options.ftol < 0.0 {
            return Err(ConfigError::NegativeTolerance);
        }
        Ok(Self { options })
    }

    /// The validated options.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::{PowellConfig, PowellOptions};
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// assert_eq!(config.options().ftol, 1e-4);
    /// # Ok::<(), tsci_optimize::powell::ConfigError>(())
    /// ```
    pub fn options(&self) -> &PowellOptions {
        &self.options
    }

    pub(super) fn limits(&self, dimension: usize) -> (usize, usize) {
        let default = dimension.saturating_mul(1000);
        match (self.options.maxiter, self.options.maxfev) {
            (None, None) => (default, default),
            (Some(maxiter), Some(maxfev)) => (maxiter, maxfev),
            (Some(maxiter), None) => (maxiter, usize::MAX),
            (None, Some(maxfev)) => (usize::MAX, maxfev),
        }
    }
}

/// Why a Powell run ended.
///
/// The numeric status values match SciPy's `OptimizeResult.status`: success `0`,
/// maximum function evaluations `1`, maximum iterations `2`, a NaN result `3`, and a
/// final point outside the bounds `4`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::Termination;
///
/// assert_eq!(Termination::OutOfBounds.status(), 4);
/// assert_eq!(Termination::Converged.message(), "Optimization terminated successfully.");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// The relative function reduction test passed.
    Converged,
    /// The objective evaluation limit was reached.
    MaxEvaluations,
    /// The accepted iteration limit was reached.
    MaxIterations,
    /// The final objective value or point is NaN.
    NonFinite,
    /// The final point lies outside the supplied bounds.
    OutOfBounds,
}

impl Termination {
    /// SciPy-compatible `OptimizeResult.status` value.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::Termination;
    /// assert_eq!(Termination::MaxEvaluations.status(), 1);
    /// ```
    pub const fn status(self) -> u8 {
        match self {
            Self::Converged => 0,
            Self::MaxEvaluations => 1,
            Self::MaxIterations => 2,
            Self::NonFinite => 3,
            Self::OutOfBounds => 4,
        }
    }

    /// Whether the run converged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::Termination;
    /// assert!(Termination::Converged.success());
    /// ```
    pub const fn success(self) -> bool {
        matches!(self, Self::Converged)
    }

    /// SciPy's status message text.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::Termination;
    /// assert_eq!(Termination::NonFinite.message(), "NaN result encountered.");
    /// ```
    pub const fn message(self) -> &'static str {
        match self {
            Self::Converged => "Optimization terminated successfully.",
            Self::MaxEvaluations => "Maximum number of function evaluations has been exceeded.",
            Self::MaxIterations => "Maximum number of iterations has been exceeded.",
            Self::NonFinite => "NaN result encountered.",
            Self::OutOfBounds => "The result is out of the provided bounds.",
        }
    }
}

/// The caller's next action in an ask/tell run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState, Step};
///
/// let config = PowellConfig::new(PowellOptions::default())?;
/// let state = PowellState::new(&config, &mut (), vec![2.0])?;
/// assert!(matches!(state.ask(), Step::Evaluate { x } if x == &vec![2.0]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<'a, V> {
    /// Evaluate this point and pass the scalar result to [`PowellState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// The algorithm has ended.
    Converged(Termination),
}

/// Why an initial point, bounds vector, or direction matrix was rejected.
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState, StartError};
///
/// let config = PowellConfig::new(PowellOptions::default())?;
/// let err = PowellState::new(&config, &mut (), Vec::<f64>::new()).unwrap_err();
/// assert_eq!(err, StartError::EmptyInitialPoint);
/// # Ok::<(), tsci_optimize::powell::ConfigError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StartError {
    /// Powell requires at least one coordinate.
    #[error("x0 must contain at least one coordinate")]
    EmptyInitialPoint,
    /// The number of bound pairs differs from the number of coordinates.
    #[error("bounds has {actual} entries, but x0 has {expected} coordinates")]
    BoundsDimension {
        /// Number of coordinates.
        expected: usize,
        /// Number of bound pairs.
        actual: usize,
    },
    /// A bound endpoint is NaN, or a lower endpoint exceeds its upper endpoint.
    #[error("bounds at coordinate {index} must be ordered and cannot contain NaN")]
    InvalidBounds {
        /// Coordinate with invalid bounds.
        index: usize,
    },
    /// The direction matrix does not have `n` rows.
    #[error("direc has {actual} rows, but x0 has {expected} coordinates")]
    DirecRows {
        /// Number of coordinates.
        expected: usize,
        /// Number of rows.
        actual: usize,
    },
    /// A direction row has the wrong number of coordinates.
    #[error("direc row {row} has {actual} coordinates; expected {expected}")]
    DirecColumns {
        /// Row index.
        row: usize,
        /// Expected coordinates.
        expected: usize,
        /// Actual coordinates.
        actual: usize,
    },
}

enum LineMode {
    Unbounded,
    Bounded,
    Arctan,
}

enum LinePurpose {
    Inner {
        previous_fval: f64,
    },
    Extrapolation {
        bigind: usize,
    },
}

struct ScalarRun<V> {
    state: MinimizeScalarState,
    p: V,
    xi: V,
    mode: LineMode,
    purpose: LinePurpose,
}

enum Pending<V> {
    Initial,
    Line,
    Extrapolation {
        fx: f64,
        delta: f64,
        bigind: usize,
        direc1: V,
    },
}

/// The state of one Powell run.
///
/// The state is generic over [`Vector`] and keeps host slices for bounds and the
/// direction matrix. Line minimizations are suspended as nested
/// [`MinimizeScalarState`] runs, so `ask` always returns the objective point of the
/// innermost scalar search.
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState, Step};
///
/// let config = PowellConfig::new(PowellOptions::default())?;
/// let state = PowellState::new(&config, &mut (), vec![2.0])?;
/// assert!(matches!(state.ask(), Step::Evaluate { .. }));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct PowellState<V> {
    x: V,
    x1: V,
    direc: Vec<V>,
    bounds: Option<Vec<(f64, f64)>>,
    candidate: V,
    scalar: Option<ScalarRun<V>>,
    pending: Option<Pending<V>>,
    terminated: Option<Termination>,
    fval: f64,
    fx: f64,
    bigind: usize,
    delta: f64,
    i: usize,
    iterations: usize,
    evaluations: usize,
    maxiter: usize,
    maxfev: usize,
    xtol: f64,
    ftol: f64,
    allvecs: Option<Vec<V>>,
    dimension: usize,
}

impl<V> PowellState<V>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
{
    /// Starts a run. No objective values are computed until the caller answers [`ask`](Self::ask).
    ///
    /// # Errors
    ///
    /// Returns [`StartError::EmptyInitialPoint`] for an empty `x0`,
    /// [`StartError::BoundsDimension`] or [`StartError::InvalidBounds`] for invalid bounds,
    /// and [`StartError::DirecRows`] or [`StartError::DirecColumns`] when a supplied
    /// direction matrix does not have shape `(n, n)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState};
    ///
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let state = PowellState::new(&config, &mut (), vec![1.0, 2.0])?;
    /// assert_eq!(state.evaluations(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        config: &PowellConfig,
        _ctx: &mut V::Ctx,
        x0: V,
    ) -> Result<Self, StartError> {
        let dimension = x0.as_ref().len();
        if dimension == 0 {
            return Err(StartError::EmptyInitialPoint);
        }
        let bounds = config
            .options()
            .bounds
            .as_ref()
            .map(|bounds| validate_bounds(bounds, dimension))
            .transpose()?;
        let direc = match &config.options().direc {
            Some(rows) => {
                if rows.len() != dimension {
                    return Err(StartError::DirecRows {
                        expected: dimension,
                        actual: rows.len(),
                    });
                }
                let mut directions = Vec::with_capacity(dimension);
                for (row, values) in rows.iter().enumerate() {
                    if values.len() != dimension {
                        return Err(StartError::DirecColumns {
                            row,
                            expected: dimension,
                            actual: values.len(),
                        });
                    }
                    let mut direction = x0.clone();
                    direction.as_mut().copy_from_slice(values);
                    directions.push(direction);
                }
                directions
            }
            None => {
                let mut directions = Vec::with_capacity(dimension);
                for coordinate in 0..dimension {
                    let mut direction = x0.clone();
                    for (index, value) in direction.as_mut().iter_mut().enumerate() {
                        *value = if index == coordinate { 1.0 } else { 0.0 };
                    }
                    directions.push(direction);
                }
                directions
            }
        };
        let allvecs = config
            .options()
            .return_all
            .then(|| vec![x0.clone()]);
        let (maxiter, maxfev) = config.limits(dimension);
        let candidate = x0.clone();
        Ok(Self {
            x1: x0.clone(),
            x: x0,
            direc,
            bounds,
            candidate,
            scalar: None,
            pending: Some(Pending::Initial),
            terminated: None,
            fval: f64::NAN,
            fx: f64::NAN,
            bigind: 0,
            delta: 0.0,
            i: 0,
            iterations: 0,
            evaluations: 0,
            maxiter,
            maxfev,
            xtol: config.options().xtol,
            ftol: config.options().ftol,
            allvecs,
            dimension,
        })
    }

    /// Returns the next requested objective point or the termination reason.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState, Step};
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let state = PowellState::new(&config, &mut (), vec![1.0])?;
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ask(&self) -> Step<'_, V> {
        if let Some(termination) = self.terminated {
            return Step::Converged(termination);
        }
        Step::Evaluate { x: &self.candidate }
    }

    /// Supplies the objective value at the point most recently returned by [`ask`](Self::ask).
    /// Calls after termination are ignored.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState, Step};
    ///
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let mut state = PowellState::new(&config, &mut (), vec![1.0])?;
    /// let Step::Evaluate { x } = state.ask() else { panic!("expected a point") };
    /// let f = x[0] * x[0];
    /// state.tell(&mut (), f);
    /// assert_eq!(state.evaluations(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tell(&mut self, ctx: &mut V::Ctx, f: f64) {
        if self.terminated.is_some() {
            return;
        }
        let Some(pending) = self.pending.take() else {
            return;
        };
        self.evaluations = self.evaluations.saturating_add(1);
        match pending {
            Pending::Initial => {
                self.fval = f;
                self.begin_next_iteration(ctx);
            }
            Pending::Line => {
                let Some(mut run) = self.scalar.take() else {
                    self.finish();
                    return;
                };
                match run.state.tell(f) {
                    Ok(ScalarStep::Evaluate(request)) => {
                        let point = scalar_point(&run, request.x, ctx);
                        self.scalar = Some(run);
                        self.request(ctx, point, Pending::Line);
                    }
                    Ok(ScalarStep::Done(report)) => self.handle_line_done(ctx, report, run),
                    Err(_) => self.finish(),
                }
            }
            Pending::Extrapolation {
                fx,
                delta,
                bigind,
                direc1,
            } => {
                let fx2 = f;
                if fx > fx2 {
                    let mut t = 2.0 * (fx + fx2 - 2.0 * self.fval);
                    let temp = fx - self.fval - delta;
                    t *= temp * temp;
                    let temp = fx - fx2;
                    t -= delta * temp * temp;
                    if t < 0.0 {
                        self.begin_line(ctx, direc1, LinePurpose::Extrapolation { bigind });
                        return;
                    }
                }
                self.begin_next_iteration(ctx);
            }
        }
    }

    /// The current accepted point (the initial point before any iteration).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState};
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let state = PowellState::new(&config, &mut (), vec![2.0])?;
    /// assert_eq!(state.x(), &vec![2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn x(&self) -> &V {
        &self.x
    }

    /// Objective value at [`x`](Self::x), or NaN before the first evaluation.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState};
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let state = PowellState::new(&config, &mut (), vec![2.0])?;
    /// assert!(state.fun().is_nan());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn fun(&self) -> f64 {
        self.fval
    }

    /// The current direction matrix rows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState};
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let state = PowellState::new(&config, &mut (), vec![1.0, 2.0])?;
    /// assert_eq!(state.direc().len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn direc(&self) -> &[V] {
        &self.direc
    }

    /// Completed iterations, using SciPy's `nit` counting.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState};
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let state = PowellState::new(&config, &mut (), vec![1.0])?;
    /// assert_eq!(state.iterations(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Objective evaluations supplied through [`tell`](Self::tell), using SciPy's `nfev`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState};
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let state = PowellState::new(&config, &mut (), vec![1.0])?;
    /// assert_eq!(state.evaluations(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// The termination reason, or `None` while objective values are still requested.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::powell::{PowellConfig, PowellOptions, PowellState};
    /// let config = PowellConfig::new(PowellOptions::default())?;
    /// let state = PowellState::new(&config, &mut (), vec![1.0])?;
    /// assert_eq!(state.termination(), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.terminated
    }

    fn request(&mut self, ctx: &mut V::Ctx, point: V, pending: Pending<V>) {
        if self.evaluations >= self.maxfev {
            self.scalar = None;
            self.pending = None;
            self.finish();
            return;
        }
        let _ = ctx;
        self.candidate = point;
        self.pending = Some(pending);
    }

    fn begin_next_iteration(&mut self, ctx: &mut V::Ctx) {
        self.fx = self.fval;
        self.bigind = 0;
        self.delta = 0.0;
        self.i = 0;
        let xi = self.direc[0].clone();
        self.begin_line(
            ctx,
            xi,
            LinePurpose::Inner {
                previous_fval: self.fval,
            },
        );
    }

    fn begin_line(&mut self, ctx: &mut V::Ctx, xi: V, purpose: LinePurpose) {
        if xi.as_ref().iter().all(|value| *value == 0.0) {
            let x_new = self.x.clone();
            let zero = xi;
            let fret = self.fval;
            self.handle_line_result(ctx, fret, x_new, zero, purpose);
            return;
        }
        let tol = self.xtol * 100.0;
        let (mode, config) = match &self.bounds {
            None => (
                LineMode::Unbounded,
                MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(0.0, 1.0))
                    .with_xtol(tol),
            ),
            Some(bounds) => {
                let (lmin, lmax) =
                    line_for_search(self.x.as_ref(), xi.as_ref(), bounds.as_slice());
                if lmin == f64::NEG_INFINITY && lmax == f64::INFINITY {
                    (
                        LineMode::Unbounded,
                        MinimizeScalarConfig::new(
                            ScalarMethod::Brent,
                            ScalarInput::Bracket(0.0, 1.0),
                        )
                        .with_xtol(tol),
                    )
                } else if lmin != f64::NEG_INFINITY && lmax != f64::INFINITY {
                    (
                        LineMode::Bounded,
                        MinimizeScalarConfig::new(
                            ScalarMethod::Bounded,
                            ScalarInput::Bounds(lmin, lmax),
                        )
                        .with_xtol(tol / 100.0),
                    )
                } else {
                    let lower = lmin.atan();
                    let upper = lmax.atan();
                    (
                        LineMode::Arctan,
                        MinimizeScalarConfig::new(
                            ScalarMethod::Bounded,
                            ScalarInput::Bounds(lower, upper),
                        )
                        .with_xtol(tol / 100.0),
                    )
                }
            }
        };
        let state = match MinimizeScalarState::new(&config) {
            Ok(state) => state,
            Err(_) => {
                self.finish();
                return;
            }
        };
        let ScalarStep::Evaluate(request) = state.ask() else {
            self.finish();
            return;
        };
        let run = ScalarRun {
            state,
            p: self.x.clone(),
            xi,
            mode,
            purpose,
        };
        let point = scalar_point(&run, request.x, ctx);
        self.scalar = Some(run);
        self.request(ctx, point, Pending::Line);
    }

    fn handle_line_done(&mut self, ctx: &mut V::Ctx, report: ScalarReport, run: ScalarRun<V>) {
        let alpha = match run.mode {
            LineMode::Arctan => report.x.tan(),
            LineMode::Unbounded | LineMode::Bounded => report.x,
        };
        let mut xi_out = run.xi;
        xi_out.scale(ctx, alpha);
        let mut x_new = run.p;
        x_new.axpy(ctx, 1.0, &xi_out);
        self.handle_line_result(ctx, report.fun, x_new, xi_out, run.purpose);
    }

    fn handle_line_result(
        &mut self,
        ctx: &mut V::Ctx,
        fret: f64,
        x_new: V,
        xi_out: V,
        purpose: LinePurpose,
    ) {
        match purpose {
            LinePurpose::Inner { previous_fval } => {
                self.fval = fret;
                self.x.clone_from(&x_new);
                if previous_fval - fret > self.delta {
                    self.delta = previous_fval - fret;
                    self.bigind = self.i;
                }
                self.i += 1;
                if self.i < self.dimension {
                    let xi = self.direc[self.i].clone();
                    self.begin_line(
                        ctx,
                        xi,
                        LinePurpose::Inner {
                            previous_fval: self.fval,
                        },
                    );
                } else {
                    self.complete_inner(ctx);
                }
            }
            LinePurpose::Extrapolation { bigind } => {
                self.fval = fret;
                self.x.clone_from(&x_new);
                if xi_out.as_ref().iter().any(|value| *value != 0.0) {
                    let last = self.dimension - 1;
                    let last_row = self.direc[last].clone();
                    self.direc[bigind] = last_row;
                    self.direc[last] = xi_out;
                }
                self.begin_next_iteration(ctx);
            }
        }
    }

    fn complete_inner(&mut self, ctx: &mut V::Ctx) {
        self.iterations = self.iterations.saturating_add(1);
        if let Some(history) = &mut self.allvecs {
            history.push(self.x.clone());
        }
        let bnd = self.ftol * (self.fx.abs() + self.fval.abs()) + 1e-20;
        if 2.0 * (self.fx - self.fval) <= bnd
            || self.evaluations >= self.maxfev
            || self.iterations >= self.maxiter
            || (self.fx.is_nan() && self.fval.is_nan())
        {
            self.finish();
            return;
        }
        let mut direc1 = self.x.clone();
        direc1.axpy(ctx, -1.0, &self.x1);
        self.x1.clone_from(&self.x);
        let lmax = match &self.bounds {
            None => 1.0,
            Some(bounds) => {
                line_for_search(self.x.as_ref(), direc1.as_ref(), bounds.as_slice()).1
            }
        };
        let scale = if 1.0 < lmax { 1.0 } else { lmax };
        let mut x2 = self.x.clone();
        x2.axpy(ctx, scale, &direc1);
        self.request(
            ctx,
            x2,
            Pending::Extrapolation {
                fx: self.fx,
                delta: self.delta,
                bigind: self.bigind,
                direc1,
            },
        );
    }

    fn finish(&mut self) {
        self.scalar = None;
        self.pending = None;
        let out_of_bounds = match &self.bounds {
            Some(bounds) => self
                .x
                .as_ref()
                .iter()
                .zip(bounds)
                .any(|(&value, &(lower, upper))| value < lower || value > upper),
            None => false,
        };
        let termination = if out_of_bounds {
            Termination::OutOfBounds
        } else if self.evaluations >= self.maxfev {
            Termination::MaxEvaluations
        } else if self.iterations >= self.maxiter {
            Termination::MaxIterations
        } else if self.fval.is_nan() || self.x.as_ref().iter().any(|value| value.is_nan()) {
            Termination::NonFinite
        } else {
            Termination::Converged
        };
        self.terminated = Some(termination);
    }

    pub(super) fn into_report(self, termination: Termination) -> Report<V> {
        Report {
            x: self.x,
            fun: self.fval,
            direc: self.direc,
            status: termination.status(),
            success: termination.success(),
            termination,
            iterations: self.iterations,
            evaluations: self.evaluations,
            allvecs: self.allvecs,
        }
    }
}

/// Result of a completed [`minimize`] or [`fmin_powell`] call.
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{minimize, PowellConfig, PowellOptions, Termination};
///
/// let config = PowellConfig::new(PowellOptions::default())?;
/// let report = minimize(|_, x: &Vec<f64>| x[0] * x[0], vec![1.0], &config, &mut ())?;
/// assert_eq!(report.termination, Termination::Converged);
/// assert!(report.fun < 1e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Report<V> {
    /// Final point.
    pub x: V,
    /// Objective at [`x`](Self::x).
    pub fun: f64,
    /// Final direction matrix rows.
    pub direc: Vec<V>,
    /// SciPy-compatible status code.
    pub status: u8,
    /// Whether the run converged.
    pub success: bool,
    /// Typed termination reason.
    pub termination: Termination,
    /// Completed iterations, corresponding to SciPy's `nit`.
    pub iterations: usize,
    /// Objective calls, corresponding to SciPy's `nfev`.
    pub evaluations: usize,
    /// Initial point and accepted point of each completed iteration, when requested.
    pub allvecs: Option<Vec<V>>,
}

/// Minimizes a scalar objective with Powell's direction-set method.
///
/// # Errors
///
/// Returns [`StartError`] when `x0`, the bounds, or a configured direction matrix is invalid.
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{minimize, PowellConfig, PowellOptions, Termination};
///
/// let config = PowellConfig::new(PowellOptions::default())?;
/// let report = minimize(
///     |_, x: &Vec<f64>| (x[0] - 3.0) * (x[0] - 3.0),
///     vec![0.0],
///     &config,
///     &mut (),
/// )?;
/// assert_eq!(report.termination, Termination::Converged);
/// assert!((report.x[0] - 3.0).abs() < 1e-4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn minimize<V, F>(
    mut objective: F,
    x0: V,
    config: &PowellConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V) -> f64,
{
    let mut state = PowellState::new(config, ctx, x0)?;
    let termination = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let value = objective(ctx, x);
                state.tell(ctx, value);
            }
            Step::Converged(termination) => break termination,
        }
    };
    Ok(state.into_report(termination))
}

/// SciPy-compatible `fmin_powell` spelling of [`minimize`].
///
/// Bounds are accepted as a Rust extension; SciPy's `fmin_powell` has no bounds argument.
///
/// # Errors
///
/// Returns the same [`StartError`] as [`minimize`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::powell::{fmin_powell, PowellConfig, PowellOptions};
///
/// let config = PowellConfig::new(PowellOptions::default())?;
/// let report = fmin_powell(|_, x: &Vec<f64>| x[0] * x[0], vec![1.0], &config, &mut ())?;
/// assert!(report.fun < 1e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fmin_powell<V, F>(
    objective: F,
    x0: V,
    config: &PowellConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V) -> f64,
{
    minimize(objective, x0, config, ctx)
}

fn scalar_point<V>(run: &ScalarRun<V>, variable: f64, ctx: &mut V::Ctx) -> V
where
    V: Vector,
{
    let alpha = match run.mode {
        LineMode::Arctan => variable.tan(),
        LineMode::Unbounded | LineMode::Bounded => variable,
    };
    let mut point = run.p.clone();
    point.axpy(ctx, alpha, &run.xi);
    point
}

fn validate_bounds(
    bounds: &[(Option<f64>, Option<f64>)],
    dimension: usize,
) -> Result<Vec<(f64, f64)>, StartError> {
    if bounds.len() != dimension {
        return Err(StartError::BoundsDimension {
            expected: dimension,
            actual: bounds.len(),
        });
    }
    let mut validated = Vec::with_capacity(dimension);
    for (index, &(lower, upper)) in bounds.iter().enumerate() {
        let lower = lower.unwrap_or(f64::NEG_INFINITY);
        let upper = upper.unwrap_or(f64::INFINITY);
        if lower.is_nan() || upper.is_nan() || lower > upper {
            return Err(StartError::InvalidBounds { index });
        }
        validated.push((lower, upper));
    }
    Ok(validated)
}

fn line_for_search(x0: &[f64], alpha: &[f64], bounds: &[(f64, f64)]) -> (f64, f64) {
    let mut lmin = f64::NEG_INFINITY;
    let mut lmax = f64::INFINITY;
    let mut any = false;
    for index in 0..x0.len() {
        let direction = alpha[index];
        if direction == 0.0 {
            continue;
        }
        any = true;
        let (lower, upper) = bounds[index];
        let low = (lower - x0[index]) / direction;
        let high = (upper - x0[index]) / direction;
        let (min_term, max_term) = if direction > 0.0 {
            (low, high)
        } else {
            (high, low)
        };
        if min_term.is_nan() || min_term > lmin {
            lmin = min_term;
        }
        if max_term.is_nan() || max_term < lmax {
            lmax = max_term;
        }
    }
    if !any {
        return (0.0, 0.0);
    }
    if lmax >= lmin {
        (lmin, lmax)
    } else {
        (0.0, 0.0)
    }
}
