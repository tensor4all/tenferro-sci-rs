//! Ask/tell state for the Nelder–Mead simplex method.
//!
//! The control flow, initial simplex rules, bounds handling, and limit
//! accounting follow SciPy v1.16.3,
//! `scipy/optimize/_optimize.py::_minimize_neldermead`, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`. The vector arithmetic is
//! expressed through this crate's `Vector` trait. SciPy is BSD-3-Clause; its
//! license text is shipped as `LICENSE-BSD-3-Clause-scipy`.
//!
//! Each stored simplex vertex keeps the objective value evaluated at that same
//! coordinate. Shrink candidates remain in the work vector until `tell`
//! accepts their objective values, so a call limit cannot expose stale pairs.

use super::config::NelderMeadConfig;
use crate::Vector;

/// Why a Nelder–Mead run ended.
///
/// The numeric status values match SciPy's `OptimizeResult.status` for these
/// outcomes: success `0`, maximum function calls `1`, and maximum iterations
/// `2`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::Termination;
///
/// assert_eq!(Termination::MaxEvaluations.status(), 1);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// Both simplex coordinate spread and objective spread meet their tolerances.
    Converged,
    /// The objective evaluation limit was reached; SciPy gives this priority over `MaxIterations`.
    MaxEvaluations,
    /// The accepted iteration limit was reached.
    MaxIterations,
}

impl Termination {
    /// SciPy-compatible `OptimizeResult.status` value.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::nelder_mead::Termination;
    /// assert_eq!(Termination::Converged.status(), 0);
    /// ```
    pub const fn status(self) -> u8 {
        match self {
            Self::Converged => 0,
            Self::MaxEvaluations => 1,
            Self::MaxIterations => 2,
        }
    }
}

/// The caller's next action in an ask/tell run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState, Step};
///
/// let mut state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![2.0]).unwrap();
/// assert!(matches!(state.ask(), Step::Evaluate { x } if x == &vec![2.0]));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<'a, V> {
    /// Evaluate this point and pass the scalar result to [`NelderMeadState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// The algorithm has ended.
    Converged(Termination),
}

/// Why an initial point, bounds vector, or initial simplex was rejected.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadOptions, NelderMeadState, StartError};
///
/// let err = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), Vec::<f64>::new())
///     .unwrap_err();
/// assert_eq!(err, StartError::EmptyInitialPoint);
/// let _ = NelderMeadOptions::default();
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StartError {
    /// Nelder–Mead requires at least one coordinate.
    #[error("x0 must contain at least one coordinate")]
    EmptyInitialPoint,
    /// The number of bound pairs differs from the number of coordinates.
    #[error("bounds has {actual} entries, but x0 has {expected} coordinates")]
    BoundsDimension { expected: usize, actual: usize },
    /// A bound endpoint is NaN, or a lower endpoint exceeds its upper endpoint.
    #[error("bounds at coordinate {index} must be ordered and cannot contain NaN")]
    InvalidBounds { index: usize },
    /// The initial simplex does not have `n + 1` vertices.
    #[error(
        "initial_simplex has {actual} vertices; x0 of dimension {dimension} requires {expected}"
    )]
    InitialSimplexRows {
        dimension: usize,
        expected: usize,
        actual: usize,
    },
    /// An initial simplex vertex has the wrong number of coordinates.
    #[error("initial_simplex vertex {row} has {actual} coordinates; expected {expected}")]
    InitialSimplexColumns {
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// `fmin` was configured with an option that its SciPy counterpart does not accept.
    #[error("fmin does not support adaptive coefficients or bounds; use nelder_mead::minimize for those options")]
    UnsupportedFminOptions,
}

#[derive(Clone, Debug)]
struct Vertex<V> {
    x: V,
    f: f64,
}

#[derive(Clone, Copy, Debug)]
enum TrialKind {
    Reflection,
    Expansion { reflected_value: f64 },
    OutsideContraction { reflected_value: f64 },
    InsideContraction,
}

#[derive(Clone, Copy, Debug)]
enum Pending {
    Initial { index: usize },
    Trial(TrialKind),
    Shrink { index: usize },
}

/// The state of one Nelder–Mead run.
///
/// Simplex vertices and work vectors are host vectors (`AsRef`/`AsMut` slices)
/// because the method needs the dimension for its default simplex and bounds
/// clipping. The arithmetic between vertices uses [`Vector`]. This is a CPU
/// core method, consistent with the accepted scope for adaptive optimization.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState, Step};
///
/// let mut state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![2.0]).unwrap();
/// let Step::Evaluate { x } = state.ask() else { panic!("initial point is requested first") };
/// assert_eq!(x, &vec![2.0]);
/// ```
#[derive(Clone, Debug)]
pub struct NelderMeadState<V> {
    simplex: Vec<Vertex<V>>,
    centroid: V,
    candidate: V,
    reflected: V,
    bounds: Option<Vec<(f64, f64)>>,
    pending: Option<Pending>,
    termination: Option<Termination>,
    allvecs: Option<Vec<V>>,
    dimension: usize,
    iterations: usize,
    evaluations: usize,
    maxiter: usize,
    maxfev: usize,
}

impl<V> NelderMeadState<V>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
{
    /// Starts a run and builds its initial simplex. No objective values are
    /// computed until the caller answers [`ask`](Self::ask).
    ///
    /// # Errors
    ///
    /// Returns [`StartError::EmptyInitialPoint`] for an empty `x0`,
    /// [`StartError::BoundsDimension`] or [`StartError::InvalidBounds`] for
    /// invalid bounds, and an `InitialSimplex*` error when the supplied simplex
    /// does not have shape `(n + 1, n)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState};
    ///
    /// let state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![1.0, 2.0]).unwrap();
    /// assert_eq!(state.evaluations(), 0);
    /// ```
    pub fn new(
        config: &NelderMeadConfig,
        _ctx: &mut V::Ctx,
        mut x0: V,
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

        let mut simplex = Vec::with_capacity(dimension + 1);
        if let Some(initial) = &config.options().initial_simplex {
            if initial.len() != dimension + 1 {
                return Err(StartError::InitialSimplexRows {
                    dimension,
                    expected: dimension + 1,
                    actual: initial.len(),
                });
            }
            for (row, values) in initial.iter().enumerate() {
                if values.len() != dimension {
                    return Err(StartError::InitialSimplexColumns {
                        row,
                        expected: dimension,
                        actual: values.len(),
                    });
                }
                let mut vertex = x0.clone();
                vertex.as_mut().copy_from_slice(values);
                simplex.push(Vertex {
                    x: vertex,
                    f: f64::INFINITY,
                });
            }
        } else {
            clip_point(x0.as_mut(), bounds.as_deref());
            simplex.push(Vertex {
                x: x0.clone(),
                f: f64::INFINITY,
            });
            for coordinate in 0..dimension {
                let mut vertex = x0.clone();
                let values = vertex.as_mut();
                if values[coordinate] != 0.0 {
                    values[coordinate] *= 1.05;
                } else {
                    values[coordinate] = 0.00025;
                }
                simplex.push(Vertex {
                    x: vertex,
                    f: f64::INFINITY,
                });
            }
        }

        // SciPy records allvecs[0] before reflecting/clipping a supplied simplex.
        let allvecs = config
            .options()
            .return_all
            .then(|| vec![simplex[0].x.clone()]);

        if let Some(bounds) = &bounds {
            for vertex in &mut simplex {
                reflect_and_clip_initial(vertex.x.as_mut(), bounds);
            }
        }

        let (maxiter, maxfev) = config.limits(dimension);
        let mut state = Self {
            simplex,
            centroid: x0.clone(),
            candidate: x0.clone(),
            reflected: x0,
            bounds,
            pending: Some(Pending::Initial { index: 0 }),
            termination: None,
            allvecs,
            dimension,
            iterations: 0,
            evaluations: 0,
            maxiter,
            maxfev,
        };

        if maxfev == 0 {
            state.finish_initialization(Some(Termination::MaxEvaluations));
        }
        Ok(state)
    }

    /// Returns the next requested objective point or the termination reason.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState, Step};
    /// let state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![1.0]).unwrap();
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> Step<'_, V> {
        if let Some(termination) = self.termination {
            return Step::Converged(termination);
        }
        match self.pending {
            Some(Pending::Initial { index }) => Step::Evaluate {
                x: &self.simplex[index].x,
            },
            Some(Pending::Trial(_)) => Step::Evaluate { x: &self.candidate },
            Some(Pending::Shrink { .. }) => Step::Evaluate { x: &self.candidate },
            None => Step::Converged(Termination::Converged),
        }
    }

    /// Supplies the objective value at the point most recently returned by
    /// [`ask`](Self::ask). Calls after termination are ignored.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState, Step};
    ///
    /// let mut state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![1.0]).unwrap();
    /// let Step::Evaluate { x } = state.ask() else { panic!("expected a point") };
    /// let f = x[0] * x[0];
    /// state.tell(&NelderMeadConfig::default(), &mut (), f);
    /// assert_eq!(state.evaluations(), 1);
    /// ```
    pub fn tell(&mut self, config: &NelderMeadConfig, ctx: &mut V::Ctx, f: f64) {
        if self.termination.is_some() {
            return;
        }
        let Some(pending) = self.pending.take() else {
            return;
        };
        self.evaluations = self.evaluations.saturating_add(1);
        match pending {
            Pending::Initial { index } => {
                self.simplex[index].f = f;
                let next = index + 1;
                if next < self.simplex.len() {
                    if self.evaluations >= self.maxfev {
                        self.finish_initialization(Some(Termination::MaxEvaluations));
                    } else {
                        self.pending = Some(Pending::Initial { index: next });
                    }
                } else {
                    self.finish_initialization(None);
                    self.decide_next_iteration(config, ctx);
                }
            }
            Pending::Trial(TrialKind::Reflection) => self.tell_reflection(config, ctx, f),
            Pending::Trial(TrialKind::Expansion { reflected_value }) => {
                let worst = self.dimension;
                if f < reflected_value {
                    self.simplex[worst].x.clone_from(&self.candidate);
                    self.simplex[worst].f = f;
                } else {
                    self.simplex[worst].x.clone_from(&self.reflected);
                    self.simplex[worst].f = reflected_value;
                }
                self.complete_iteration(config, ctx);
            }
            Pending::Trial(TrialKind::OutsideContraction { reflected_value }) => {
                let worst = self.dimension;
                if f <= reflected_value {
                    self.simplex[worst].x.clone_from(&self.candidate);
                    self.simplex[worst].f = f;
                    self.complete_iteration(config, ctx);
                } else {
                    self.begin_shrink(config, ctx);
                }
            }
            Pending::Trial(TrialKind::InsideContraction) => {
                let worst = self.dimension;
                if f < self.simplex[worst].f {
                    self.simplex[worst].x.clone_from(&self.candidate);
                    self.simplex[worst].f = f;
                    self.complete_iteration(config, ctx);
                } else {
                    self.begin_shrink(config, ctx);
                }
            }
            Pending::Shrink { index } => {
                self.simplex[index].x.clone_from(&self.candidate);
                self.simplex[index].f = f;
                if index == self.dimension {
                    self.complete_iteration(config, ctx);
                } else if self.evaluations >= self.maxfev {
                    self.finish_partial_iteration(Termination::MaxEvaluations);
                } else {
                    let next = index + 1;
                    self.prepare_shrink_vertex(ctx, config, next);
                    self.pending = Some(Pending::Shrink { index: next });
                }
            }
        }
    }

    /// The current best simplex vertex. Before initialization has been sorted,
    /// this is the first configured vertex.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState};
    /// let state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![2.0]).unwrap();
    /// assert_eq!(state.x(), &vec![2.0]);
    /// ```
    pub fn x(&self) -> &V {
        &self.simplex[0].x
    }

    /// Objective value at [`x`](Self::x), or positive infinity before its first evaluation.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState};
    /// let state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![2.0]).unwrap();
    /// assert_eq!(state.fun(), f64::INFINITY);
    /// ```
    pub fn fun(&self) -> f64 {
        self.simplex[0].f
    }

    /// Completed iterations, using SciPy's `nit` counting (initial simplex is iteration 1).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState};
    /// let state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![2.0]).unwrap();
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Objective values supplied through [`tell`](Self::tell), using SciPy's `nfev` count.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState};
    /// let state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![2.0]).unwrap();
    /// assert_eq!(state.evaluations(), 0);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// The termination reason, or `None` while objective values are still requested.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadState};
    /// let state = NelderMeadState::new(&NelderMeadConfig::default(), &mut (), vec![2.0]).unwrap();
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.termination
    }

    fn tell_reflection(&mut self, config: &NelderMeadConfig, ctx: &mut V::Ctx, f: f64) {
        self.reflected.clone_from(&self.candidate);
        let best = self.simplex[0].f;
        let second_worst = self.simplex[self.dimension - 1].f;
        let worst = self.simplex[self.dimension].f;
        if f < best {
            if self.evaluations >= self.maxfev {
                self.finish_partial_iteration(Termination::MaxEvaluations);
                return;
            }
            self.prepare_expansion(ctx, config);
            self.pending = Some(Pending::Trial(TrialKind::Expansion { reflected_value: f }));
        } else if f < second_worst {
            self.simplex[self.dimension].x.clone_from(&self.reflected);
            self.simplex[self.dimension].f = f;
            self.complete_iteration(config, ctx);
        } else if f < worst {
            if self.evaluations >= self.maxfev {
                self.finish_partial_iteration(Termination::MaxEvaluations);
                return;
            }
            self.prepare_outside_contraction(ctx, config);
            self.pending = Some(Pending::Trial(TrialKind::OutsideContraction {
                reflected_value: f,
            }));
        } else {
            if self.evaluations >= self.maxfev {
                self.finish_partial_iteration(Termination::MaxEvaluations);
                return;
            }
            self.prepare_inside_contraction(ctx, config);
            self.pending = Some(Pending::Trial(TrialKind::InsideContraction));
        }
    }

    fn finish_initialization(&mut self, forced: Option<Termination>) {
        self.sort_simplex();
        self.iterations = 1;
        self.pending = None;
        if forced == Some(Termination::MaxEvaluations) || self.evaluations >= self.maxfev {
            self.termination = Some(Termination::MaxEvaluations);
        } else if self.iterations >= self.maxiter {
            self.termination = Some(Termination::MaxIterations);
        } else {
            self.termination = None;
        }
    }

    fn decide_next_iteration(&mut self, config: &NelderMeadConfig, ctx: &mut V::Ctx) {
        if self.evaluations >= self.maxfev {
            self.termination = Some(Termination::MaxEvaluations);
            return;
        }
        if self.iterations >= self.maxiter {
            self.termination = Some(Termination::MaxIterations);
            return;
        }
        if self.converged(config.options().xatol, config.options().fatol) {
            self.termination = Some(Termination::Converged);
            return;
        }

        self.compute_centroid(ctx);
        // SciPy: xr = (1 + rho) * xbar - rho * worst, with rho = 1.
        self.candidate.clone_from(&self.centroid);
        self.candidate.scale(ctx, 2.0);
        self.candidate
            .axpy(ctx, -1.0, &self.simplex[self.dimension].x);
        self.clip_candidate();
        self.pending = Some(Pending::Trial(TrialKind::Reflection));
    }

    fn complete_iteration(&mut self, config: &NelderMeadConfig, ctx: &mut V::Ctx) {
        self.iterations = self.iterations.saturating_add(1);
        self.sort_simplex();
        if let Some(history) = &mut self.allvecs {
            history.push(self.simplex[0].x.clone());
        }
        self.pending = None;
        self.decide_next_iteration(config, ctx);
    }

    fn finish_partial_iteration(&mut self, termination: Termination) {
        self.sort_simplex();
        if let Some(history) = &mut self.allvecs {
            history.push(self.simplex[0].x.clone());
        }
        self.pending = None;
        self.termination = Some(termination);
    }

    fn begin_shrink(&mut self, config: &NelderMeadConfig, ctx: &mut V::Ctx) {
        if self.evaluations >= self.maxfev {
            self.finish_partial_iteration(Termination::MaxEvaluations);
        } else {
            self.prepare_shrink_vertex(ctx, config, 1);
            self.pending = Some(Pending::Shrink { index: 1 });
        }
    }

    fn compute_centroid(&mut self, ctx: &mut V::Ctx) {
        self.centroid.clone_from(&self.simplex[0].x);
        for index in 1..self.dimension {
            self.centroid.axpy(ctx, 1.0, &self.simplex[index].x);
        }
        self.centroid.scale(ctx, 1.0 / self.dimension as f64);
    }

    fn prepare_expansion(&mut self, ctx: &mut V::Ctx, config: &NelderMeadConfig) {
        let (_, chi, _, _) = coefficients(config.options().adaptive, self.dimension);
        // SciPy: xe = (1 + rho*chi) * xbar - rho*chi * worst.
        self.candidate.clone_from(&self.centroid);
        self.candidate.scale(ctx, 1.0 + chi);
        self.candidate
            .axpy(ctx, -chi, &self.simplex[self.dimension].x);
        self.clip_candidate();
    }

    fn prepare_outside_contraction(&mut self, ctx: &mut V::Ctx, config: &NelderMeadConfig) {
        let (_, _, psi, _) = coefficients(config.options().adaptive, self.dimension);
        // SciPy: xc = (1 + psi*rho) * xbar - psi*rho * worst.
        self.candidate.clone_from(&self.centroid);
        self.candidate.scale(ctx, 1.0 + psi);
        self.candidate
            .axpy(ctx, -psi, &self.simplex[self.dimension].x);
        self.clip_candidate();
    }

    fn prepare_inside_contraction(&mut self, ctx: &mut V::Ctx, config: &NelderMeadConfig) {
        let (_, _, psi, _) = coefficients(config.options().adaptive, self.dimension);
        // SciPy: xcc = (1 - psi) * xbar + psi * worst.
        self.candidate.clone_from(&self.centroid);
        self.candidate.scale(ctx, 1.0 - psi);
        self.candidate
            .axpy(ctx, psi, &self.simplex[self.dimension].x);
        self.clip_candidate();
    }

    fn prepare_shrink_vertex(&mut self, ctx: &mut V::Ctx, config: &NelderMeadConfig, index: usize) {
        let (_, _, _, sigma) = coefficients(config.options().adaptive, self.dimension);
        self.candidate.clone_from(&self.simplex[index].x);
        self.candidate.axpy(ctx, -1.0, &self.simplex[0].x);
        self.candidate.scale(ctx, sigma);
        self.candidate.axpy(ctx, 1.0, &self.simplex[0].x);
        self.clip_candidate();
    }

    fn clip_candidate(&mut self) {
        clip_point(self.candidate.as_mut(), self.bounds.as_deref());
    }

    fn converged(&self, xatol: f64, fatol: f64) -> bool {
        let mut x_spread = 0.0_f64;
        let mut f_spread = 0.0_f64;
        for index in 1..=self.dimension {
            for (&a, &b) in self.simplex[index]
                .x
                .as_ref()
                .iter()
                .zip(self.simplex[0].x.as_ref())
            {
                let difference = (a - b).abs();
                if difference.is_nan() {
                    x_spread = f64::NAN;
                    break;
                }
                if difference > x_spread {
                    x_spread = difference;
                }
            }
            let difference = (self.simplex[0].f - self.simplex[index].f).abs();
            if difference.is_nan() {
                f_spread = f64::NAN;
            } else if difference > f_spread {
                f_spread = difference;
            }
        }
        x_spread <= xatol && f_spread <= fatol
    }

    fn sort_simplex(&mut self) {
        self.simplex.sort_unstable_by(|a, b| value_order(a.f, b.f));
    }

    pub(super) fn into_report(self, termination: Termination) -> Report<V> {
        let mut final_simplex = Vec::with_capacity(self.simplex.len());
        for vertex in self.simplex {
            final_simplex.push((vertex.x, vertex.f));
        }
        let (x, fun) = match final_simplex.first() {
            Some((x, f)) => (x.clone(), *f),
            None => (self.candidate, f64::INFINITY),
        };
        Report {
            x,
            fun,
            status: termination.status(),
            success: termination == Termination::Converged,
            termination,
            iterations: self.iterations,
            evaluations: self.evaluations,
            allvecs: self.allvecs,
            final_simplex,
        }
    }
}

/// Result of a completed [`super::minimize`] or [`super::fmin`] call.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{minimize, NelderMeadConfig, Termination};
///
/// let report = minimize(|_, x: &Vec<f64>| x[0] * x[0], vec![1.0], &NelderMeadConfig::default(), &mut ())
///     .unwrap();
/// assert_eq!(report.termination, Termination::Converged);
/// assert!(report.fun < 1e-8);
/// ```
#[derive(Clone, Debug)]
pub struct Report<V> {
    /// Best point in the final simplex.
    pub x: V,
    /// Objective at [`x`](Self::x).
    pub fun: f64,
    /// SciPy-compatible status: 0 success, 1 maximum evaluations, 2 maximum iterations.
    pub status: u8,
    /// Whether both simplex tolerances were met.
    pub success: bool,
    /// Typed termination reason.
    pub termination: Termination,
    /// Completed iterations, corresponding to SciPy's `nit`.
    pub iterations: usize,
    /// Objective calls, corresponding to SciPy's `nfev`.
    pub evaluations: usize,
    /// Best point after initialization and each completed or maxfev-interrupted iteration, when requested.
    pub allvecs: Option<Vec<V>>,
    /// Final ordered simplex and its objective values.
    pub final_simplex: Vec<(V, f64)>,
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

fn reflect_and_clip_initial(values: &mut [f64], bounds: &[(f64, f64)]) {
    for (value, &(lower, upper)) in values.iter_mut().zip(bounds) {
        if *value > upper {
            *value = 2.0 * upper - *value;
        }
        *value = clip_value(*value, lower, upper);
    }
}

fn clip_point(values: &mut [f64], bounds: Option<&[(f64, f64)]>) {
    if let Some(bounds) = bounds {
        for (value, &(lower, upper)) in values.iter_mut().zip(bounds) {
            *value = clip_value(*value, lower, upper);
        }
    }
}

fn clip_value(value: f64, lower: f64, upper: f64) -> f64 {
    if value < lower {
        lower
    } else if value > upper {
        upper
    } else {
        value
    }
}

fn coefficients(adaptive: bool, dimension: usize) -> (f64, f64, f64, f64) {
    if adaptive {
        let n = dimension as f64;
        (1.0, 1.0 + 2.0 / n, 0.75 - 0.5 / n, 1.0 - 1.0 / n)
    } else {
        (1.0, 2.0, 0.5, 0.5)
    }
}

fn value_order(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) if a < b => std::cmp::Ordering::Less,
        (false, false) if a > b => std::cmp::Ordering::Greater,
        _ => std::cmp::Ordering::Equal,
    }
}
