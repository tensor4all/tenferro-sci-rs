//! Bounded L-BFGS-B as an ask/tell iteration.

use super::compact::{Compact, PairProducts};
use super::config::LbfgsbConfig;
use crate::lbfgs::memory::{Memory, Push};
use crate::linesearch::{MoreThuente, MoreThuenteConfig, Reason, Step as LsStep};
use crate::vector::Vector;

/// Why a bounded L-BFGS-B iteration stopped.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::Termination;
///
/// assert_ne!(Termination::GradTol, Termination::MaxIter);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// The infinity norm of the projected gradient is at most `gtol`.
    GradTol,
    /// The one-sided relative function reduction is at most `ftol`.
    FTol,
    /// The maximum number of accepted iterations was reached.
    MaxIter,
    /// Evaluations exceeded `maxfun`, checked after an accepted iteration.
    MaxEval,
    /// Moré–Thuente could not find a step satisfying its conditions.
    LineSearchFailed,
    /// The requested point, objective, gradient, or a numerical compact-system result was non-finite.
    NonFiniteValue,
}

/// What a bounded L-BFGS-B state requests next.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState, Step};
///
/// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
/// let state = LbfgsbState::new(&cfg, &mut (), vec![1.0])?;
/// assert!(matches!(state.ask(), Step::Evaluate { x } if x == &vec![1.0]));
/// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
/// ```
#[derive(Debug)]
pub enum Step<'a, V> {
    /// Evaluate the objective and gradient at this feasible point, then pass them to [`LbfgsbState::tell`].
    Evaluate {
        /// The point to evaluate.
        x: &'a V,
    },
    /// The iteration has ended.
    Converged(Termination),
}

/// Bounded L-BFGS-B state. It uses host slices for the compact Hessian and line search.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState, Step};
///
/// let cfg = LbfgsbConfig::scipy_default(Bounds::new(vec![(Some(0.0), Some(1.0))])?);
/// let state = LbfgsbState::new(&cfg, &mut (), vec![2.0])?;
/// assert!(matches!(state.ask(), Step::Evaluate { x } if x == &vec![1.0]));
/// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
/// ```
#[derive(Clone, Debug)]
pub struct LbfgsbState<V: Vector + AsRef<[f64]> + AsMut<[f64]>> {
    x: V,
    x_trial: V,
    z: V,
    g: V,
    d: V,
    s: V,
    y: V,
    f: f64,
    memory: Memory<V>,
    pair_products: PairProducts,
    ls: Option<MoreThuente>,
    ls_config: Option<MoreThuenteConfig>,
    gd0: f64,
    trials: usize,
    iterations: usize,
    evaluations: usize,
    skipped_pairs: usize,
    restarts: usize,
    terminated: Option<Termination>,
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> LbfgsbState<V> {
    /// Creates a state and projects an out-of-bounds starting point into the feasible box.
    ///
    /// # Errors
    ///
    /// Returns [`BoundsError`](super::BoundsError) if the bounds and point have different dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(
    ///     Bounds::new(vec![(Some(0.0), Some(1.0))])?,
    /// );
    /// let state = LbfgsbState::new(&cfg, &mut (), vec![2.0])?;
    /// assert_eq!(state.x(), &vec![1.0]);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn new(
        cfg: &LbfgsbConfig,
        _ctx: &mut V::Ctx,
        mut x0: V,
    ) -> Result<Self, super::BoundsError> {
        let bounds = cfg.bounds();
        if bounds.len() != x0.as_ref().len() {
            return Err(super::BoundsError::DimensionMismatch {
                bounds: bounds.len(),
                point: x0.as_ref().len(),
            });
        }
        project_in_place(x0.as_mut(), bounds);
        Ok(Self {
            x: x0.clone(),
            x_trial: x0.clone(),
            z: x0.clone(),
            g: x0.clone(),
            d: x0.clone(),
            s: x0.clone(),
            y: x0.clone(),
            f: f64::NAN,
            memory: Memory::new(cfg.optimizer().m(), &x0),
            pair_products: PairProducts::new(cfg.optimizer().m()),
            ls: None,
            ls_config: None,
            gd0: 0.0,
            trials: 0,
            iterations: 0,
            evaluations: 0,
            skipped_pairs: 0,
            restarts: 0,
            terminated: None,
        })
    }

    /// The next point to evaluate, or the final termination reason.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState, Step};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let state = LbfgsbState::new(&cfg, &mut (), vec![1.0])?;
    /// assert!(matches!(state.ask(), Step::Evaluate { x } if x == &vec![1.0]));
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn ask(&self) -> Step<'_, V> {
        match self.terminated {
            Some(reason) => Step::Converged(reason),
            None => Step::Evaluate { x: &self.x_trial },
        }
    }

    /// Passes the objective value and gradient for the last requested point.
    ///
    /// The gradient must have the same dimension as the point. Non-finite values stop at the last
    /// feasible accepted iterate.
    ///
    /// # Errors
    ///
    /// Returns [`BoundsError::GradientDimensionMismatch`](super::BoundsError::GradientDimensionMismatch)
    /// if the gradient length differs from the point dimension while the state is active.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{
    ///     Bounds, BoundsError, LbfgsbConfig, LbfgsbState, Step, Termination,
    /// };
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let mut ctx = ();
    /// let mut state = LbfgsbState::new(&cfg, &mut ctx, vec![0.0])?;
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// assert_eq!(
    ///     state.tell(&cfg, &mut ctx, 0.0, &vec![]),
    ///     Err(BoundsError::GradientDimensionMismatch { point: 1, gradient: 0 }),
    /// );
    /// state.tell(&cfg, &mut ctx, 0.0, &vec![0.0])?;
    /// assert!(matches!(state.ask(), Step::Converged(Termination::GradTol)));
    /// # Ok::<(), BoundsError>(())
    /// ```
    pub fn tell(
        &mut self,
        cfg: &LbfgsbConfig,
        ctx: &mut V::Ctx,
        f: f64,
        gradient: &V,
    ) -> Result<(), super::BoundsError> {
        if self.terminated.is_some() {
            return Ok(());
        }
        if gradient.as_ref().len() != self.x.as_ref().len() {
            return Err(super::BoundsError::GradientDimensionMismatch {
                point: self.x.as_ref().len(),
                gradient: gradient.as_ref().len(),
            });
        }
        self.evaluations += 1;
        if !self.x_trial.as_ref().iter().all(|value| value.is_finite())
            || !f.is_finite()
            || !gradient.as_ref().iter().all(|value| value.is_finite())
        {
            self.terminated = Some(Termination::NonFiniteValue);
            return Ok(());
        }
        if self.evaluations == 1 {
            self.f = f;
            self.g.clone_from(gradient);
            if projected_gradient_norm(&self.g, &self.x, cfg.bounds(), ctx)
                <= cfg.optimizer().gtol()
            {
                self.terminated = Some(Termination::GradTol);
            } else {
                self.start_search(cfg, ctx);
            }
            return Ok(());
        }

        let Some(ls_config) = self.ls_config else {
            self.search_failed(cfg, ctx);
            return Ok(());
        };
        let dphi = gradient.dot(ctx, &self.d);
        self.trials += 1;
        let ls_step = match self.ls.as_mut() {
            Some(ls) => ls.tell(&ls_config, f, dphi),
            None => {
                self.search_failed(cfg, ctx);
                return Ok(());
            }
        };
        match ls_step {
            LsStep::Evaluate { alpha } => {
                if self.trials >= cfg.optimizer().maxls() {
                    self.search_failed(cfg, ctx);
                } else {
                    self.set_trial(cfg, ctx, alpha);
                }
            }
            LsStep::Done(termination) => match termination.reason {
                Reason::NonFiniteValue => self.terminated = Some(Termination::NonFiniteValue),
                Reason::NonFiniteStep => self.search_failed(cfg, ctx),
                _ => self.accept(cfg, ctx, f, gradient, termination.alpha, termination.dphi),
            },
        }
        Ok(())
    }

    /// The current accepted feasible point.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(
    ///     Bounds::new(vec![(Some(0.0), Some(1.0))])?,
    /// );
    /// let state = LbfgsbState::new(&cfg, &mut (), vec![2.0])?;
    /// assert_eq!(state.x(), &vec![1.0]);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn x(&self) -> &V {
        &self.x
    }

    /// Objective value at [`x`](Self::x), NaN before the first evaluation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let mut ctx = ();
    /// let mut state = LbfgsbState::new(&cfg, &mut ctx, vec![0.0])?;
    /// state.tell(&cfg, &mut ctx, 0.0, &vec![0.0])?;
    /// assert_eq!(state.f(), 0.0);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn f(&self) -> f64 {
        self.f
    }

    /// Gradient at [`x`](Self::x), or the initial workspace before the first evaluation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let mut ctx = ();
    /// let mut state = LbfgsbState::new(&cfg, &mut ctx, vec![0.0])?;
    /// state.tell(&cfg, &mut ctx, 1.0, &vec![2.0])?;
    /// assert_eq!(state.grad(), &vec![2.0]);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn grad(&self) -> &V {
        &self.g
    }

    /// Accepted iterations.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let state = LbfgsbState::new(&cfg, &mut (), vec![1.0])?;
    /// assert_eq!(state.iterations(), 0);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Objective and gradient evaluations requested.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let mut ctx = ();
    /// let mut state = LbfgsbState::new(&cfg, &mut ctx, vec![0.0])?;
    /// state.tell(&cfg, &mut ctx, 0.0, &vec![0.0])?;
    /// assert_eq!(state.evaluations(), 1);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Stored curvature pairs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let state = LbfgsbState::new(&cfg, &mut (), vec![1.0])?;
    /// assert_eq!(state.stored_pairs(), 0);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn stored_pairs(&self) -> usize {
        self.memory.len()
    }

    /// Pairs skipped by the positive-curvature guard.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let state = LbfgsbState::new(&cfg, &mut (), vec![1.0])?;
    /// assert_eq!(state.skipped_pairs(), 0);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn skipped_pairs(&self) -> usize {
        self.skipped_pairs
    }

    /// Searches restarted after a compact-model or line-search failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let state = LbfgsbState::new(&cfg, &mut (), vec![1.0])?;
    /// assert_eq!(state.restarts(), 0);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn restarts(&self) -> usize {
        self.restarts
    }

    /// The termination reason, if finished.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, LbfgsbState, Termination};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// let mut ctx = ();
    /// let mut state = LbfgsbState::new(&cfg, &mut ctx, vec![0.0])?;
    /// assert_eq!(state.termination(), None);
    /// state.tell(&cfg, &mut ctx, 0.0, &vec![0.0])?;
    /// assert_eq!(state.termination(), Some(Termination::GradTol));
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.terminated
    }

    fn start_search(&mut self, cfg: &LbfgsbConfig, ctx: &mut V::Ctx) {
        let Some(compact) = Compact::new(
            &self.memory,
            &self.pair_products,
            self.x.as_ref().len(),
            cfg.optimizer().h0(),
        ) else {
            self.search_failed(cfg, ctx);
            return;
        };
        let Some((cauchy, free)) = compact.generalized_cauchy(&self.x, &self.g, cfg.bounds(), ctx)
        else {
            self.search_failed(cfg, ctx);
            return;
        };
        let Some(point) = compact.subspace(&self.x, &self.g, &cauchy, &free, cfg.bounds(), ctx)
        else {
            self.search_failed(cfg, ctx);
            return;
        };
        let x_values = self.x.as_ref();
        self.z.as_mut().copy_from_slice(&point);
        let mut d_values: Vec<f64> = point.iter().zip(x_values).map(|(z, x)| z - x).collect();
        if !d_values.iter().all(|value| value.is_finite()) {
            self.search_failed(cfg, ctx);
            return;
        }
        self.d.as_mut().copy_from_slice(&d_values);
        self.gd0 = self.g.dot(ctx, &self.d);
        if !self.gd0.is_finite() {
            self.search_failed(cfg, ctx);
            return;
        }
        if self.gd0 >= 0.0 {
            // The Cauchy displacement is the safe projected steepest-descent fallback.
            d_values = cauchy.iter().zip(x_values).map(|(z, x)| z - x).collect();
            self.z.as_mut().copy_from_slice(&cauchy);
            self.d.as_mut().copy_from_slice(&d_values);
            self.gd0 = self.g.dot(ctx, &self.d);
        }
        if !self.gd0.is_finite() {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        if self.gd0 >= 0.0 {
            self.search_failed(cfg, ctx);
            return;
        }

        let has_bounds = cfg
            .bounds()
            .coordinates()
            .iter()
            .any(|(lower, upper)| lower.is_some() || upper.is_some());
        let stpmax = if self.iterations == 0 && has_bounds {
            1.0
        } else {
            feasible_step_max(self.x.as_ref(), &d_values, cfg.bounds())
        };
        let ls_config = match MoreThuenteConfig::new(1e-3, 0.9, 0.1, 0.0, stpmax) {
            Ok(config) => config,
            Err(_) => {
                self.search_failed(cfg, ctx);
                return;
            }
        };
        let alpha0 = if self.iterations == 0 && cfg.bounds().all_coordinates_boxed() {
            1.0
        } else if self.iterations == 0 {
            (1.0 / self.d.norm(ctx)).min(stpmax)
        } else {
            1.0_f64.min(stpmax)
        };
        match MoreThuente::start(&ls_config, self.f, self.gd0, alpha0) {
            Ok((ls, LsStep::Evaluate { alpha })) => {
                self.ls = Some(ls);
                self.ls_config = Some(ls_config);
                self.trials = 0;
                self.set_trial(cfg, ctx, alpha);
            }
            _ => self.search_failed(cfg, ctx),
        }
    }

    fn set_trial(&mut self, cfg: &LbfgsbConfig, ctx: &mut V::Ctx, alpha: f64) {
        if alpha == 1.0 {
            self.x_trial.clone_from(&self.z);
            return;
        }
        self.x_trial.clone_from(&self.x);
        self.x_trial.axpy(ctx, alpha, &self.d);
        project_in_place(self.x_trial.as_mut(), cfg.bounds());
    }

    fn accept(
        &mut self,
        cfg: &LbfgsbConfig,
        ctx: &mut V::Ctx,
        f: f64,
        gradient: &V,
        alpha: f64,
        dphi: f64,
    ) {
        let old_f = self.f;
        self.y.clone_from(gradient);
        self.y.axpy(ctx, -1.0, &self.g);
        self.s.clone_from(&self.d);
        self.s.scale(ctx, alpha);
        self.x.clone_from(&self.x_trial);
        self.g.clone_from(gradient);
        self.f = f;
        self.ls = None;
        self.ls_config = None;
        self.iterations += 1;

        let options = cfg.optimizer();
        if self.iterations >= options.maxiter() {
            self.terminated = Some(Termination::MaxIter);
            return;
        }
        if self.evaluations > options.maxfun() {
            self.terminated = Some(Termination::MaxEval);
            return;
        }
        if projected_gradient_norm(&self.g, &self.x, cfg.bounds(), ctx) <= options.gtol() {
            self.terminated = Some(Termination::GradTol);
            return;
        }
        if old_f - f <= options.ftol() * old_f.abs().max(f.abs()).max(1.0) {
            self.terminated = Some(Termination::FTol);
            return;
        }

        let dr = (dphi - self.gd0) * alpha;
        let ddum = -self.gd0 * alpha;
        let rr = self.y.dot(ctx, &self.y);
        match self.memory.push(&self.s, &self.y, dr, ddum, rr) {
            Push::Stored => {
                if !self.pair_products.push(&self.memory, ctx) {
                    self.search_failed(cfg, ctx);
                    return;
                }
            }
            Push::Skipped => self.skipped_pairs += 1,
        }
        self.start_search(cfg, ctx);
    }

    fn search_failed(&mut self, cfg: &LbfgsbConfig, ctx: &mut V::Ctx) {
        self.ls = None;
        self.ls_config = None;
        if self.memory.len() == 0 {
            self.terminated = Some(Termination::LineSearchFailed);
        } else {
            self.memory.clear();
            self.pair_products.clear();
            self.restarts += 1;
            self.start_search(cfg, ctx);
        }
    }
}

fn projected_gradient_norm<V: Vector + AsRef<[f64]> + AsMut<[f64]>>(
    gradient: &V,
    x: &V,
    bounds: &super::Bounds,
    ctx: &mut V::Ctx,
) -> f64 {
    let mut projected = gradient.clone();
    for (i, value) in projected.as_mut().iter_mut().enumerate() {
        let (lower, upper) = bounds.coordinates()[i];
        let xi = x.as_ref()[i];
        let fixed = lower.zip(upper).is_some_and(|(lo, hi)| lo == hi);
        if fixed {
            *value = 0.0;
        } else if *value > 0.0 {
            if let Some(lower) = lower {
                *value = value.min(xi - lower);
            }
        } else if let Some(upper) = upper.filter(|_| *value < 0.0) {
            *value = value.max(xi - upper);
        }
    }
    projected.norm_inf(ctx)
}

fn project_in_place(values: &mut [f64], bounds: &super::Bounds) {
    for (value, (lower, upper)) in values.iter_mut().zip(bounds.coordinates()) {
        if value.is_nan() {
            continue;
        }
        if let Some(lower) = lower {
            *value = value.max(*lower);
        }
        if let Some(upper) = upper {
            *value = value.min(*upper);
        }
    }
}

fn feasible_step_max(x: &[f64], direction: &[f64], bounds: &super::Bounds) -> f64 {
    let mut maximum: f64 = 1e10;
    for i in 0..x.len() {
        let (lower, upper) = bounds.coordinates()[i];
        if direction[i] < 0.0 {
            if let Some(lower) = lower {
                maximum = maximum.min((lower - x[i]) / direction[i]);
            }
        } else if let Some(upper) = upper.filter(|_| direction[i] > 0.0) {
            maximum = maximum.min((upper - x[i]) / direction[i]);
        }
    }
    maximum.max(0.0)
}
