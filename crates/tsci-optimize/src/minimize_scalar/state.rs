//! Ask/tell states for scalar minimization.
//!
//! The iteration transitions are derived from SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), chiefly
//! `scipy/optimize/_optimize.py` (`Brent`, `_minimize_scalar_golden`, and
//! `_minimize_scalar_bounded`).

use super::bracket::{BracketConfig, BracketReport, BracketState, BracketStep, BracketTermination};
use super::config::{ConfigError, MinimizeScalarConfig, ScalarInput, ScalarMethod};

const BRENT_GOLDEN: f64 = 0.381_966_0;
const GOLDEN_RATIO: f64 = 0.618_033_99;
const GOLDEN_COMPLEMENT: f64 = 1.0 - GOLDEN_RATIO;
const BOUNDED_GOLDEN: f64 = 0.381_966_011_250_105_1;
const BOUNDED_SQRT_EPS: f64 = 1.483_239_697_419_132_6e-8;
const BRENT_MIN_TOL: f64 = 1e-11;

fn midpoint(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * a + 0.5 * b
    }
}

fn half_width(a: f64, b: f64) -> f64 {
    let width = b - a;
    if width.is_finite() {
        0.5 * width
    } else {
        0.5 * b - 0.5 * a
    }
}

fn within_golden_tolerance(x0: f64, x3: f64, x1: f64, x2: f64, xtol: f64) -> bool {
    let width = x3 - x0;
    let position_sum = x1.abs() + x2.abs();
    if width.is_finite() && position_sum.is_finite() {
        return width.abs() <= xtol * position_sum;
    }

    let scale = x0.abs().max(x3.abs()).max(x1.abs()).max(x2.abs());
    if scale == 0.0 {
        return true;
    }
    let scaled_width = (x3 / scale - x0 / scale).abs();
    let scaled_position_sum = x1.abs() / scale + x2.abs() / scale;
    scaled_width <= xtol * scaled_position_sum
}

fn interpolate(a: f64, b: f64, fraction: f64) -> f64 {
    let width = b - a;
    if width.is_finite() {
        let candidate = a + fraction * width;
        if candidate.is_finite() {
            return candidate;
        }
    }

    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        0.0
    } else {
        scale * ((1.0 - fraction) * (a / scale) + fraction * (b / scale))
    }
}

fn convex_combination(a: f64, b: f64, weight_a: f64, weight_b: f64) -> f64 {
    let candidate = weight_a * a + weight_b * b;
    if candidate.is_finite() {
        return candidate;
    }

    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        0.0
    } else {
        scale * (weight_a * (a / scale) + weight_b * (b / scale))
    }
}

/// Why a scalar minimization stopped.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::ScalarTermination;
///
/// assert!(ScalarTermination::Converged.is_success());
/// assert!(!ScalarTermination::MaxIter.is_success());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarTermination {
    /// The method's interval stopping test passed.
    Converged,
    /// The configured iteration or evaluation limit was reached.
    MaxIter,
    /// The supplied or discovered points did not form a valid bracket.
    InvalidBracket,
    /// An objective value or next point was non-finite.
    NonFiniteValue,
}

impl ScalarTermination {
    /// Returns whether the minimizer converged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::ScalarTermination;
    ///
    /// assert!(ScalarTermination::Converged.is_success());
    /// ```
    pub const fn is_success(self) -> bool {
        matches!(self, Self::Converged)
    }
}

/// Scalar minimum and SciPy-style evaluation statistics.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{minimize_scalar, MinimizeScalarConfig, ScalarInput, ScalarMethod};
///
/// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(-1.0, 1.0));
/// let result = minimize_scalar(|x| (x - 0.25).powi(2), &cfg)?;
/// assert!((result.x - 0.25).abs() < 1e-7);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarReport {
    /// Estimated minimizing point.
    pub x: f64,
    /// Objective value at `x` when evaluated.
    pub fun: f64,
    /// Number of minimizer iterations. Bounded follows SciPy's `nit = nfev`.
    pub iterations: usize,
    /// Number of objective evaluations requested.
    pub function_calls: usize,
    /// Method used by the state machine.
    pub method: ScalarMethod,
    /// Termination status.
    pub termination: ScalarTermination,
}

impl ScalarReport {
    /// Returns whether the solve converged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::ScalarTermination;
    ///
    /// assert!(ScalarTermination::Converged.is_success());
    /// ```
    pub const fn success(self) -> bool {
        self.termination.is_success()
    }
}

/// Objective point requested by a scalar minimizer.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::ScalarRequest;
///
/// let request = ScalarRequest { x: 1.0 };
/// assert_eq!(request.x, 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarRequest {
    /// Point where the objective is needed.
    pub x: f64,
}

/// Next request from a scalar minimization state.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod, ScalarStep};
///
/// let cfg = MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(0.0, 1.0));
/// let state = MinimizeScalarState::new(&cfg)?;
/// assert!(matches!(state.ask(), ScalarStep::Evaluate(_)));
/// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarStep {
    /// Evaluate the objective at this point and pass the result to `tell`.
    Evaluate(ScalarRequest),
    /// Minimization has stopped.
    Done(ScalarReport),
}

impl ScalarStep {
    /// Returns the next point to evaluate, or `None` after completion.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(0.0, 1.0));
    /// let state = MinimizeScalarState::new(&cfg)?;
    /// assert!(state.ask().evaluation().is_some());
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub const fn evaluation(self) -> Option<ScalarRequest> {
        match self {
            Self::Evaluate(request) => Some(request),
            Self::Done(_) => None,
        }
    }
}

/// Error from answering a minimization request when none is outstanding.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::ScalarTellError;
///
/// assert_eq!(ScalarTellError::NoEvaluationPending, ScalarTellError::NoEvaluationPending);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ScalarTellError {
    /// `tell` was called before `ask`, or after completion.
    #[error("there is no pending scalar-minimization objective evaluation")]
    NoEvaluationPending,
}

/// Resumable scalar minimizer. It owns iterates but never stores the objective
/// closure.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod, ScalarStep};
///
/// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(-1.0, 1.0));
/// let mut state = MinimizeScalarState::new(&cfg)?;
/// loop {
///     match state.ask() {
///         ScalarStep::Evaluate(request) => {
///             state.tell((request.x - 0.25).powi(2))?;
///         }
///         ScalarStep::Done(report) => {
///             assert!((report.x - 0.25).abs() < 1e-7);
///             break;
///         }
///     }
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct MinimizeScalarState {
    config: MinimizeScalarConfig,
    engine: Engine,
    pending: Option<f64>,
    report: Option<ScalarReport>,
    function_calls: usize,
}

#[derive(Clone, Debug)]
enum Engine {
    Bracket(BracketState),
    Triple(TripleState),
    Brent(BrentState),
    Golden(GoldenState),
    Bounded(BoundedState),
    Inactive,
}

#[derive(Clone, Debug)]
struct TripleState {
    points: [f64; 3],
    values: [f64; 3],
    index: usize,
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Evaluate(f64),
    Done {
        x: f64,
        fun: f64,
        iterations: usize,
        termination: ScalarTermination,
    },
}

impl MinimizeScalarState {
    /// Creates a state after validating the method, points, and tolerances.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if input does not match the selected method or
    /// if a point, bound, or tolerance is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(0.0, 1.0));
    /// let state = MinimizeScalarState::new(&cfg)?;
    /// assert!(state.ask().evaluation().is_some());
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub fn new(config: &MinimizeScalarConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let (engine, pending) = match (config.method(), config.input()) {
            (ScalarMethod::Brent | ScalarMethod::Golden, ScalarInput::Bracket(xa, xb)) => {
                let bracket_config = BracketConfig::new(xa, xb)?
                    .with_grow_limit(config.bracket_grow_limit())
                    .with_maxiter(config.bracket_maxiter());
                let state = BracketState::new(&bracket_config)?;
                let Some(pending) = state.ask().evaluation() else {
                    return Err(ConfigError::WrongInput);
                };
                (Engine::Bracket(state), Some(pending))
            }
            (ScalarMethod::Brent | ScalarMethod::Golden, ScalarInput::Bracket3(a, b, c)) => {
                let points = if a < c { [a, b, c] } else { [c, b, a] };
                (
                    Engine::Triple(TripleState {
                        points,
                        values: [f64::NAN; 3],
                        index: 0,
                    }),
                    Some(points[0]),
                )
            }
            (ScalarMethod::Bounded, ScalarInput::Bounds(a, b)) => {
                let (state, x) = BoundedState::new(a, b);
                (Engine::Bounded(state), Some(x))
            }
            _ => return Err(ConfigError::WrongInput),
        };
        Ok(Self {
            config: *config,
            engine,
            pending,
            report: None,
            function_calls: 0,
        })
    }

    /// Returns the current request or completed result.
    ///
    /// Calling `ask` before answering returns the same request.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(-1.0, 1.0));
    /// let mut state = MinimizeScalarState::new(&cfg)?;
    /// assert_eq!(state.ask(), state.ask());
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub fn ask(&self) -> ScalarStep {
        if let Some(report) = self.report {
            ScalarStep::Done(report)
        } else {
            ScalarStep::Evaluate(ScalarRequest {
                x: self.pending.unwrap_or(f64::NAN),
            })
        }
    }

    /// Supplies the requested objective value and advances the state.
    ///
    /// Non-finite values finish with [`ScalarTermination::NonFiniteValue`].
    ///
    /// # Errors
    ///
    /// Returns [`ScalarTellError::NoEvaluationPending`] if no request is
    /// outstanding.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, MinimizeScalarState, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(0.0, 1.0));
    /// let mut state = MinimizeScalarState::new(&cfg)?;
    /// state.tell(0.5)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tell(&mut self, value: f64) -> Result<ScalarStep, ScalarTellError> {
        let Some(x) = self.pending.take() else {
            return Err(ScalarTellError::NoEvaluationPending);
        };
        self.function_calls += 1;
        if !value.is_finite() {
            self.finish(Action::Done {
                x,
                fun: value,
                iterations: self.current_iterations(),
                termination: ScalarTermination::NonFiniteValue,
            });
            return Ok(self.ask());
        }

        let engine = std::mem::replace(&mut self.engine, Engine::Inactive);
        match engine {
            Engine::Bracket(mut state) => match state.tell(value) {
                Ok(BracketStep::Evaluate { x }) => {
                    self.engine = Engine::Bracket(state);
                    self.request(x);
                }
                Ok(BracketStep::Done(report)) => self.consume_bracket_report(report),
                Err(_) => {
                    self.engine = Engine::Bracket(state);
                    return Err(ScalarTellError::NoEvaluationPending);
                }
            },
            Engine::Triple(mut state) => {
                state.values[state.index] = value;
                state.index += 1;
                if state.index < 3 {
                    let x = state.points[state.index];
                    self.engine = Engine::Triple(state);
                    self.request(x);
                } else {
                    self.consume_triple_state(state);
                }
            }
            Engine::Brent(mut state) => {
                let action = state.tell(value, &self.config);
                self.engine = Engine::Brent(state);
                self.apply_action(action);
            }
            Engine::Golden(mut state) => {
                let action = state.tell(value, &self.config);
                self.engine = Engine::Golden(state);
                self.apply_action(action);
            }
            Engine::Bounded(mut state) => {
                let action = state.tell(value, &self.config);
                self.engine = Engine::Bounded(state);
                self.apply_action(action);
            }
            Engine::Inactive => {
                self.finish(Action::Done {
                    x,
                    fun: value,
                    iterations: 0,
                    termination: ScalarTermination::InvalidBracket,
                });
            }
        }
        Ok(self.ask())
    }

    fn consume_bracket_report(&mut self, report: BracketReport) {
        let termination = match report.termination {
            BracketTermination::Bracketed => {
                self.start_method(
                    report.xa, report.xb, report.xc, report.fa, report.fb, report.fc,
                );
                return;
            }
            BracketTermination::NonFiniteValue => ScalarTermination::NonFiniteValue,
            BracketTermination::MaxIter => ScalarTermination::MaxIter,
            BracketTermination::InvalidBracket => ScalarTermination::InvalidBracket,
        };
        self.finish(Action::Done {
            x: report.xb,
            fun: report.fb,
            iterations: 0,
            termination,
        });
    }

    fn consume_triple_state(&mut self, state: TripleState) {
        let [xa, xb, xc] = state.points;
        let [fa, fb, fc] = state.values;
        if !(fb < fa && fb < fc) {
            self.finish(Action::Done {
                x: xb,
                fun: fb,
                iterations: 0,
                termination: ScalarTermination::InvalidBracket,
            });
            return;
        }
        self.start_method(xa, xb, xc, fa, fb, fc);
    }

    fn start_method(&mut self, xa: f64, xb: f64, xc: f64, fa: f64, fb: f64, fc: f64) {
        match self.config.method() {
            ScalarMethod::Brent => {
                let mut state = BrentState::new(xa, xb, xc, fa, fb, fc);
                let action = state.next(&self.config);
                self.engine = Engine::Brent(state);
                self.apply_action(action);
            }
            ScalarMethod::Golden => {
                let mut state = GoldenState::new(xa, xb, xc);
                let action = state.start();
                self.engine = Engine::Golden(state);
                self.apply_action(action);
                // Brent and golden's three-point API evaluates all supplied
                // bracket values before any interior point. Pair brackets
                // already accounted for their calls in the bracket state.
                let _ = (fa, fb, fc);
            }
            ScalarMethod::Bounded => self.finish(Action::Done {
                x: xb,
                fun: fb,
                iterations: 0,
                termination: ScalarTermination::InvalidBracket,
            }),
        }
    }

    fn apply_action(&mut self, action: Action) {
        match action {
            Action::Evaluate(x) => self.request(x),
            Action::Done {
                x,
                fun,
                iterations,
                termination,
            } => {
                self.finish(Action::Done {
                    x,
                    fun,
                    iterations,
                    termination,
                });
            }
        }
    }

    fn request(&mut self, x: f64) {
        if x.is_finite() {
            self.pending = Some(x);
        } else {
            self.finish(Action::Done {
                x,
                fun: f64::NAN,
                iterations: self.current_iterations(),
                termination: ScalarTermination::NonFiniteValue,
            });
        }
    }

    fn finish(&mut self, action: Action) {
        if let Action::Done {
            x,
            fun,
            iterations,
            termination,
        } = action
        {
            self.pending = None;
            self.report = Some(ScalarReport {
                x,
                fun,
                iterations,
                function_calls: self.function_calls,
                method: self.config.method(),
                termination,
            });
        }
    }

    fn current_iterations(&self) -> usize {
        match &self.engine {
            Engine::Brent(state) => state.iterations,
            Engine::Golden(state) => state.iterations,
            Engine::Bounded(state) => state.num,
            _ => 0,
        }
    }
}

#[derive(Clone, Debug)]
struct BrentState {
    a: f64,
    b: f64,
    x: f64,
    w: f64,
    v: f64,
    fx: f64,
    fw: f64,
    fv: f64,
    deltax: f64,
    rat: f64,
    last_u: f64,
    iterations: usize,
}

impl BrentState {
    fn new(xa: f64, xb: f64, xc: f64, fa: f64, fb: f64, fc: f64) -> Self {
        let (a, b) = if xa < xc { (xa, xc) } else { (xc, xa) };
        let _ = (fa, fc);
        Self {
            a,
            b,
            x: xb,
            w: xb,
            v: xb,
            fx: fb,
            fw: fb,
            fv: fb,
            deltax: 0.0,
            rat: 0.0,
            last_u: xb,
            iterations: 0,
        }
    }

    fn next(&mut self, config: &MinimizeScalarConfig) -> Action {
        if self.iterations >= config.maxiter() {
            return self.done(ScalarTermination::MaxIter);
        }
        let tol1 = config.xtol() * self.x.abs() + BRENT_MIN_TOL;
        let tol2 = 2.0 * tol1;
        let xmid = midpoint(self.a, self.b);
        if (self.x - xmid).abs() < tol2 - half_width(self.a, self.b) {
            return self.done(ScalarTermination::Converged);
        }

        if self.deltax.abs() <= tol1 {
            self.deltax = if self.x >= xmid {
                self.a - self.x
            } else {
                self.b - self.x
            };
            self.rat = BRENT_GOLDEN * self.deltax;
        } else {
            let tmp1 = (self.x - self.w) * (self.fx - self.fv);
            let tmp2 = (self.x - self.v) * (self.fx - self.fw);
            let p = (self.x - self.v) * tmp2 - (self.x - self.w) * tmp1;
            let mut q = 2.0 * (tmp2 - tmp1);
            let p = if q > 0.0 { -p } else { p };
            q = q.abs();
            let dx_temp = self.deltax;
            self.deltax = self.rat;
            if p > q * (self.a - self.x)
                && p < q * (self.b - self.x)
                && p.abs() < (0.5 * q * dx_temp).abs()
            {
                self.rat = p / q;
                let u = self.x + self.rat;
                if (u - self.a) < tol2 || (self.b - u) < tol2 {
                    self.rat = if xmid - self.x >= 0.0 { tol1 } else { -tol1 };
                }
            } else {
                self.deltax = if self.x >= xmid {
                    self.a - self.x
                } else {
                    self.b - self.x
                };
                self.rat = BRENT_GOLDEN * self.deltax;
            }
        }
        let direction = if self.rat < 0.0 { -1.0 } else { 1.0 };
        let u = self.x + direction * self.rat.abs().max(tol1);
        self.set_u(u)
    }

    fn tell(&mut self, fu: f64, config: &MinimizeScalarConfig) -> Action {
        let u = self.last_u;
        if fu > self.fx {
            if u < self.x {
                self.a = u;
            } else {
                self.b = u;
            }
            if fu <= self.fw || self.w == self.x {
                self.v = self.w;
                self.w = u;
                self.fv = self.fw;
                self.fw = fu;
            } else if fu <= self.fv || self.v == self.x || self.v == self.w {
                self.v = u;
                self.fv = fu;
            }
        } else {
            if u >= self.x {
                self.a = self.x;
            } else {
                self.b = self.x;
            }
            self.v = self.w;
            self.w = self.x;
            self.x = u;
            self.fv = self.fw;
            self.fw = self.fx;
            self.fx = fu;
        }
        self.iterations += 1;
        self.next(config)
    }

    fn done(&self, termination: ScalarTermination) -> Action {
        Action::Done {
            x: self.x,
            fun: self.fx,
            iterations: self.iterations,
            termination,
        }
    }

    fn set_u(&mut self, x: f64) -> Action {
        self.last_u = x;
        Action::Evaluate(x)
    }
}

#[derive(Clone, Debug)]
struct GoldenState {
    x0: f64,
    x1: f64,
    x2: f64,
    x3: f64,
    f1: f64,
    f2: f64,
    phase: GoldenPhase,
    iterations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GoldenPhase {
    First,
    Second,
    Eval1,
    Eval2,
}

impl GoldenState {
    fn new(xa: f64, xb: f64, xc: f64) -> Self {
        let mut state = Self {
            x0: xa,
            x1: 0.0,
            x2: 0.0,
            x3: xc,
            f1: f64::NAN,
            f2: f64::NAN,
            phase: GoldenPhase::First,
            iterations: 0,
        };
        if (xc - xb).abs() > (xb - xa).abs() {
            state.x1 = xb;
            state.x2 = interpolate(xb, xc, GOLDEN_COMPLEMENT);
        } else {
            state.x2 = xb;
            state.x1 = interpolate(xb, xa, GOLDEN_COMPLEMENT);
        }
        state
    }

    fn start(&mut self) -> Action {
        self.phase = GoldenPhase::First;
        Action::Evaluate(self.x1)
    }

    fn tell(&mut self, value: f64, config: &MinimizeScalarConfig) -> Action {
        match self.phase {
            GoldenPhase::First => {
                self.f1 = value;
                self.phase = GoldenPhase::Second;
                Action::Evaluate(self.x2)
            }
            GoldenPhase::Second => {
                self.f2 = value;
                self.next(config)
            }
            GoldenPhase::Eval1 => {
                self.f1 = value;
                self.iterations += 1;
                self.next(config)
            }
            GoldenPhase::Eval2 => {
                self.f2 = value;
                self.iterations += 1;
                self.next(config)
            }
        }
    }

    fn next(&mut self, config: &MinimizeScalarConfig) -> Action {
        if self.iterations >= config.maxiter() {
            return self.done(ScalarTermination::MaxIter);
        }
        if within_golden_tolerance(self.x0, self.x3, self.x1, self.x2, config.xtol()) {
            return self.done(ScalarTermination::Converged);
        }
        if self.f2 < self.f1 {
            self.x0 = self.x1;
            self.x1 = self.x2;
            self.x2 = convex_combination(self.x1, self.x3, GOLDEN_RATIO, GOLDEN_COMPLEMENT);
            self.f1 = self.f2;
            self.phase = GoldenPhase::Eval2;
            Action::Evaluate(self.x2)
        } else {
            self.x3 = self.x2;
            self.x2 = self.x1;
            self.x1 = convex_combination(self.x2, self.x0, GOLDEN_RATIO, GOLDEN_COMPLEMENT);
            self.f2 = self.f1;
            self.phase = GoldenPhase::Eval1;
            Action::Evaluate(self.x1)
        }
    }

    fn done(&self, termination: ScalarTermination) -> Action {
        if self.f1 < self.f2 {
            Action::Done {
                x: self.x1,
                fun: self.f1,
                iterations: self.iterations,
                termination,
            }
        } else {
            Action::Done {
                x: self.x2,
                fun: self.f2,
                iterations: self.iterations,
                termination,
            }
        }
    }
}

#[derive(Clone, Debug)]
struct BoundedState {
    a: f64,
    b: f64,
    xf: f64,
    nfc: f64,
    fulc: f64,
    fx: f64,
    fnfc: f64,
    ffulc: f64,
    rat: f64,
    e: f64,
    num: usize,
    pending_x: f64,
}

impl BoundedState {
    fn new(a: f64, b: f64) -> (Self, f64) {
        let x = interpolate(a, b, BOUNDED_GOLDEN);
        (
            Self {
                a,
                b,
                xf: x,
                nfc: x,
                fulc: x,
                fx: f64::NAN,
                fnfc: f64::NAN,
                ffulc: f64::NAN,
                rat: 0.0,
                e: 0.0,
                num: 0,
                pending_x: x,
            },
            x,
        )
    }

    fn tell(&mut self, value: f64, config: &MinimizeScalarConfig) -> Action {
        if self.num == 0 {
            self.fx = value;
            self.ffulc = value;
            self.fnfc = value;
            self.num = 1;
            return self.next(config);
        }
        let x = self.pending_x;
        let fu = value;
        self.num += 1;
        if fu <= self.fx {
            if x >= self.xf {
                self.a = self.xf;
            } else {
                self.b = self.xf;
            }
            self.fulc = self.nfc;
            self.ffulc = self.fnfc;
            self.nfc = self.xf;
            self.fnfc = self.fx;
            self.xf = x;
            self.fx = fu;
        } else {
            if x < self.xf {
                self.a = x;
            } else {
                self.b = x;
            }
            if fu <= self.fnfc || self.nfc == self.xf {
                self.fulc = self.nfc;
                self.ffulc = self.fnfc;
                self.nfc = x;
                self.fnfc = fu;
            } else if fu <= self.ffulc || self.fulc == self.xf || self.fulc == self.nfc {
                self.fulc = x;
                self.ffulc = fu;
            }
        }
        if self.num >= config.maxiter() {
            self.done(ScalarTermination::MaxIter)
        } else {
            self.next(config)
        }
    }

    fn next(&mut self, config: &MinimizeScalarConfig) -> Action {
        let xm = midpoint(self.a, self.b);
        let tol1 = BOUNDED_SQRT_EPS * self.xf.abs() + config.xtol() / 3.0;
        let tol2 = 2.0 * tol1;
        if (self.xf - xm).abs() <= tol2 - half_width(self.a, self.b) {
            return self.done(ScalarTermination::Converged);
        }

        let mut golden = true;
        if self.e.abs() > tol1 {
            golden = false;
            let r = (self.xf - self.nfc) * (self.fx - self.ffulc);
            let q0 = (self.xf - self.fulc) * (self.fx - self.fnfc);
            let mut p = (self.xf - self.fulc) * q0 - (self.xf - self.nfc) * r;
            let mut q = 2.0 * (q0 - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let r = self.e;
            self.e = self.rat;
            if p.abs() < (0.5 * q * r).abs()
                && p > q * (self.a - self.xf)
                && p < q * (self.b - self.xf)
            {
                self.rat = p / q;
                let x = self.xf + self.rat;
                if (x - self.a) < tol2 || (self.b - x) < tol2 {
                    let direction = if xm - self.xf >= 0.0 { 1.0 } else { -1.0 };
                    self.rat = tol1 * direction;
                }
            } else {
                golden = true;
            }
        }
        if golden {
            self.e = if self.xf >= xm {
                self.a - self.xf
            } else {
                self.b - self.xf
            };
            self.rat = BOUNDED_GOLDEN * self.e;
        }
        let direction = if self.rat < 0.0 { -1.0 } else { 1.0 };
        let x = self.xf + direction * self.rat.abs().max(tol1);
        self.pending_x = x;
        Action::Evaluate(x)
    }

    fn done(&self, termination: ScalarTermination) -> Action {
        Action::Done {
            x: self.xf,
            fun: self.fx,
            iterations: self.num,
            termination,
        }
    }
}
