//! Ask/tell scalar root solvers.
//!
//! The scalar iteration and dispatch semantics are derived from SciPy v1.16.3
//! (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`), chiefly
//! `scipy/optimize/_zeros_py.py` (`newton`, `TOMS748Solver`) and
//! `scipy/optimize/_root_scalar.py` (`root_scalar`). The bracketing kernels
//! are implemented in `bracketing.rs` from SciPy's BSD-3-Clause C sources.
//! This file follows SciPy's state transitions; it is not a line-by-line
//! translation. The license text is `LICENSE-BSD-3-Clause-scipy`.

use super::bracketing::BracketEngine;
use super::config::{ConfigError, RootInput, RootMethod, RootScalarConfig};

/// Kind of scalar value requested by a solver.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::EvaluationKind;
///
/// assert_eq!(EvaluationKind::SecondDerivative, EvaluationKind::SecondDerivative);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationKind {
    /// Evaluate `f(x)`.
    Function,
    /// Evaluate `f'(x)`.
    Derivative,
    /// Evaluate `f''(x)`.
    SecondDerivative,
}

/// Point and value kind requested by an ask/tell root solver.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{EvaluationKind, RootRequest};
///
/// let request = RootRequest { x: 1.0, kind: EvaluationKind::Function };
/// assert_eq!(request.x, 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootRequest {
    /// Point where the scalar value is needed.
    pub x: f64,
    /// Which function or derivative to evaluate.
    pub kind: EvaluationKind,
}

/// A scalar answer to a [`RootRequest`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::EvaluationValue;
///
/// let value = EvaluationValue::Scalar(2.0);
/// assert_eq!(value, EvaluationValue::Scalar(2.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EvaluationValue {
    /// The requested function or derivative value.
    Scalar(f64),
}

/// Why a root-finding run stopped.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::RootTermination;
///
/// assert!(RootTermination::Converged.is_converged());
/// assert!(!RootTermination::MaxIter.is_converged());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootTermination {
    /// The method's stopping test passed.
    Converged,
    /// The initial function values did not bracket a sign change.
    SignError,
    /// The configured iteration limit was reached.
    MaxIter,
    /// A function or derivative evaluation, or an intermediate iterate, was non-finite.
    NonFiniteValue,
    /// Newton's derivative or the secant denominator was zero.
    ZeroDerivative,
}

impl RootTermination {
    /// Returns whether the method's convergence test passed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::RootTermination;
    ///
    /// assert!(RootTermination::Converged.is_converged());
    /// ```
    pub const fn is_converged(self) -> bool {
        matches!(self, Self::Converged)
    }
}

/// Scalar root result, including SciPy's function-call and iteration counts.
///
/// `function_value` is absent when a method stops based on a step-size test
/// without evaluating `f` at the reported root.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig, RootScalarState, RootStep};
///
/// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0));
/// let mut state = RootScalarState::new(&cfg)?;
/// let RootStep::Evaluate(first) = state.ask() else { unreachable!() };
/// assert_eq!(first.x, 0.0);
/// # Ok::<(), tsci_optimize::root_scalar::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootReport {
    /// Approximate root, or the last point used when the solver did not converge.
    pub root: f64,
    /// Function value at `root` when that value was evaluated.
    pub function_value: Option<f64>,
    /// Number of algorithm iterations, following SciPy's method-specific convention.
    pub iterations: usize,
    /// Number of function and derivative callbacks requested.
    pub function_calls: usize,
    /// Method used by the state machine.
    pub method: RootMethod,
    /// Termination status.
    pub termination: RootTermination,
}

/// What the scalar root state needs next.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig, RootScalarState, RootStep};
///
/// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0));
/// let mut state = RootScalarState::new(&cfg)?;
/// assert!(matches!(state.ask(), RootStep::Evaluate(_)));
/// # Ok::<(), tsci_optimize::root_scalar::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RootStep {
    /// Evaluate a function or derivative at the requested point, then call [`RootScalarState::tell`].
    Evaluate(RootRequest),
    /// The run stopped and includes its report.
    Done(RootReport),
}

impl RootStep {
    /// Returns the request when this step asks for an evaluation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig, RootScalarState};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0));
    /// let mut state = RootScalarState::new(&cfg)?;
    /// assert_eq!(state.ask().evaluation().map(|request| request.x), Some(0.0));
    /// # Ok::<(), tsci_optimize::root_scalar::ConfigError>(())
    /// ```
    pub const fn evaluation(self) -> Option<RootRequest> {
        match self {
            Self::Evaluate(request) => Some(request),
            Self::Done(_) => None,
        }
    }
}

/// Why an ask/tell transition could not accept an answer.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::TellError;
///
/// assert_eq!(TellError::NoEvaluationPending, TellError::NoEvaluationPending);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TellError {
    /// `tell` was called after completion or before the first request.
    #[error("there is no pending root-solver evaluation")]
    NoEvaluationPending,
}

/// Resumable scalar root-finding state.
///
/// Construct the state from a [`RootScalarConfig`], then alternate [`ask`](Self::ask)
/// and [`tell`](Self::tell). The state owns all iterates and contains no
/// closure, so a caller can checkpoint it between function evaluations.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{EvaluationValue, RootInput, RootMethod, RootScalarConfig, RootScalarState, RootStep};
///
/// let cfg = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 2.0));
/// let mut state = RootScalarState::new(&cfg)?;
/// loop {
///     match state.ask() {
///         RootStep::Evaluate(request) => {
///             let value = request.x * request.x - 1.0;
///             state.tell(&cfg, EvaluationValue::Scalar(value))?;
///         }
///         RootStep::Done(report) => {
///             assert!((report.root - 1.0).abs() < 1e-10);
///             break;
///         }
///     }
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct RootScalarState {
    method: RootMethod,
    engine: Engine,
    pending: Option<RootRequest>,
    report: Option<RootReport>,
    iterations: usize,
    function_calls: usize,
}

#[derive(Clone, Debug)]
enum Engine {
    Bracket(BracketEngine),
    Newton(NewtonEngine),
    Secant(SecantEngine),
}

impl RootScalarState {
    /// Creates a state after validating the method, input and options.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] when the points, tolerances, or iteration
    /// options are invalid for the selected method.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig, RootScalarState};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0));
    /// let state = RootScalarState::new(&cfg)?;
    /// assert_eq!(state.ask().evaluation().map(|request| request.x), Some(0.0));
    /// # Ok::<(), tsci_optimize::root_scalar::ConfigError>(())
    /// ```
    pub fn new(config: &RootScalarConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let (engine, first) = match (config.method(), config.input()) {
            (method, RootInput::Bracket(a, b)) => {
                let bracket = BracketEngine::new(method, a, b);
                let first = bracket.first_request();
                (Engine::Bracket(bracket), first)
            }
            (RootMethod::Newton | RootMethod::Halley, RootInput::Initial { x0, .. }) => {
                let newton = NewtonEngine::new(config.method(), x0);
                (
                    Engine::Newton(newton),
                    RootRequest {
                        x: x0,
                        kind: EvaluationKind::Function,
                    },
                )
            }
            (RootMethod::Secant, RootInput::Initial { x0, x1 }) => {
                let secant = SecantEngine::new(x0, x1);
                (
                    Engine::Secant(secant),
                    RootRequest {
                        x: x0,
                        kind: EvaluationKind::Function,
                    },
                )
            }
            _ => return Err(ConfigError::WrongInput),
        };
        Ok(Self {
            method: config.method(),
            engine,
            pending: Some(first),
            report: None,
            iterations: 0,
            function_calls: 0,
        })
    }

    /// Returns the current request or completed report.
    ///
    /// Calling `ask` more than once before `tell` returns the same request.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig, RootScalarState, RootStep};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0));
    /// let mut state = RootScalarState::new(&cfg)?;
    /// let RootStep::Evaluate(request) = state.ask() else { unreachable!() };
    /// assert_eq!(state.ask(), RootStep::Evaluate(request));
    /// # Ok::<(), tsci_optimize::root_scalar::ConfigError>(())
    /// ```
    pub fn ask(&self) -> RootStep {
        if let Some(report) = self.report {
            RootStep::Done(report)
        } else if let Some(request) = self.pending {
            RootStep::Evaluate(request)
        } else {
            RootStep::Done(self.incomplete_report())
        }
    }

    /// Supplies a scalar function or derivative value and advances the state.
    ///
    /// A non-finite value ends the run with [`RootTermination::NonFiniteValue`].
    ///
    /// # Errors
    ///
    /// Returns [`TellError::NoEvaluationPending`] if the run has already
    /// finished or no evaluation is outstanding.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{EvaluationValue, RootInput, RootMethod, RootScalarConfig, RootScalarState};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0));
    /// let mut state = RootScalarState::new(&cfg)?;
    /// state.tell(&cfg, EvaluationValue::Scalar(-1.0))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tell(
        &mut self,
        config: &RootScalarConfig,
        value: EvaluationValue,
    ) -> Result<RootStep, TellError> {
        let Some(request) = self.pending.take() else {
            return Err(TellError::NoEvaluationPending);
        };
        let EvaluationValue::Scalar(value) = value;
        self.function_calls += 1;

        let action = match &mut self.engine {
            Engine::Bracket(engine) => engine.tell(config, request, value, &mut self.iterations),
            Engine::Newton(engine) => engine.tell(config, request, value, &mut self.iterations),
            Engine::Secant(engine) => engine.tell(config, request, value, &mut self.iterations),
        };
        match action {
            Action::Evaluate(request) if !request.x.is_finite() => {
                self.report = Some(RootReport {
                    root: request.x,
                    function_value: None,
                    iterations: self.iterations,
                    function_calls: self.function_calls,
                    method: self.method,
                    termination: RootTermination::NonFiniteValue,
                });
            }
            Action::Evaluate(request) => self.pending = Some(request),
            Action::Done {
                root,
                function_value,
                termination,
            } => {
                self.report = Some(RootReport {
                    root,
                    function_value,
                    iterations: self.iterations,
                    function_calls: self.function_calls,
                    method: self.method,
                    termination,
                });
            }
        }
        Ok(self.ask())
    }

    fn incomplete_report(&self) -> RootReport {
        RootReport {
            root: f64::NAN,
            function_value: None,
            iterations: self.iterations,
            function_calls: self.function_calls,
            method: self.method,
            termination: RootTermination::MaxIter,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Action {
    Evaluate(RootRequest),
    Done {
        root: f64,
        function_value: Option<f64>,
        termination: RootTermination,
    },
}

pub(crate) fn request(x: f64, kind: EvaluationKind) -> Action {
    Action::Evaluate(RootRequest { x, kind })
}

pub(crate) fn done(root: f64, function_value: Option<f64>, termination: RootTermination) -> Action {
    Action::Done {
        root,
        function_value,
        termination,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NewtonPhase {
    Function,
    Derivative,
    SecondDerivative,
}

#[derive(Clone, Debug)]
struct NewtonEngine {
    method: RootMethod,
    x: f64,
    f: f64,
    derivative: f64,
    phase: NewtonPhase,
}

impl NewtonEngine {
    fn new(method: RootMethod, x: f64) -> Self {
        Self {
            method,
            x,
            f: f64::NAN,
            derivative: f64::NAN,
            phase: NewtonPhase::Function,
        }
    }

    fn tell(
        &mut self,
        config: &RootScalarConfig,
        asked: RootRequest,
        value: f64,
        iterations: &mut usize,
    ) -> Action {
        if !value.is_finite() {
            return done(
                asked.x,
                if asked.kind == EvaluationKind::Function {
                    Some(value)
                } else {
                    Some(self.f)
                },
                RootTermination::NonFiniteValue,
            );
        }
        match self.phase {
            NewtonPhase::Function => {
                self.f = value;
                if value == 0.0 {
                    return done(self.x, Some(0.0), RootTermination::Converged);
                }
                self.phase = NewtonPhase::Derivative;
                request(self.x, EvaluationKind::Derivative)
            }
            NewtonPhase::Derivative => {
                self.derivative = value;
                if value == 0.0 {
                    return done(self.x, Some(self.f), RootTermination::ZeroDerivative);
                }
                if self.method == RootMethod::Halley {
                    self.phase = NewtonPhase::SecondDerivative;
                    request(self.x, EvaluationKind::SecondDerivative)
                } else {
                    self.advance(config, self.derivative, None, iterations)
                }
            }
            NewtonPhase::SecondDerivative => {
                self.advance(config, self.derivative, Some(value), iterations)
            }
        }
    }

    fn advance(
        &mut self,
        config: &RootScalarConfig,
        derivative: f64,
        second_derivative: Option<f64>,
        iterations: &mut usize,
    ) -> Action {
        let mut step = self.f / derivative;
        if let Some(second) = second_derivative {
            let adjustment = step * second / derivative / 2.0;
            if adjustment.abs() < 1.0 {
                step /= 1.0 - adjustment;
            }
        }
        let next = self.x - step;
        *iterations += 1;
        if !next.is_finite() {
            return done(next, None, RootTermination::NonFiniteValue);
        }
        if close(next, self.x, config.xtol(), config.rtol()) {
            return done(next, None, RootTermination::Converged);
        }
        if *iterations >= config.maxiter() {
            return done(next, None, RootTermination::MaxIter);
        }
        self.x = next;
        self.phase = NewtonPhase::Function;
        request(self.x, EvaluationKind::Function)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SecantPhase {
    First,
    Second,
    Iterate,
}

#[derive(Clone, Debug)]
struct SecantEngine {
    p0: f64,
    p1: f64,
    q0: f64,
    q1: f64,
    phase: SecantPhase,
}

impl SecantEngine {
    fn new(x0: f64, x1: Option<f64>) -> Self {
        let p1 = x1.unwrap_or_else(|| {
            let eps = 1e-4;
            let mut next = x0 * (1.0 + eps);
            next += if next >= 0.0 { eps } else { -eps };
            next
        });
        Self {
            p0: x0,
            p1,
            q0: f64::NAN,
            q1: f64::NAN,
            phase: SecantPhase::First,
        }
    }

    fn tell(
        &mut self,
        config: &RootScalarConfig,
        asked: RootRequest,
        value: f64,
        iterations: &mut usize,
    ) -> Action {
        if !value.is_finite() {
            return done(asked.x, Some(value), RootTermination::NonFiniteValue);
        }
        match self.phase {
            SecantPhase::First => {
                self.q0 = value;
                self.phase = SecantPhase::Second;
                request(self.p1, EvaluationKind::Function)
            }
            SecantPhase::Second => {
                self.q1 = value;
                if self.q1.abs() < self.q0.abs() {
                    std::mem::swap(&mut self.p0, &mut self.p1);
                    std::mem::swap(&mut self.q0, &mut self.q1);
                }
                self.secant_step(config, iterations)
            }
            SecantPhase::Iterate => {
                self.q1 = value;
                if *iterations >= config.maxiter() {
                    done(self.p1, Some(self.q1), RootTermination::MaxIter)
                } else {
                    self.secant_step(config, iterations)
                }
            }
        }
    }

    fn secant_step(&mut self, config: &RootScalarConfig, iterations: &mut usize) -> Action {
        if self.q1 == self.q0 {
            let midpoint = (self.p1 + self.p0) / 2.0;
            *iterations += 1;
            return done(midpoint, None, RootTermination::ZeroDerivative);
        }
        let point = if self.q1.abs() > self.q0.abs() {
            (-self.q0 / self.q1 * self.p1 + self.p0) / (1.0 - self.q0 / self.q1)
        } else {
            (-self.q1 / self.q0 * self.p0 + self.p1) / (1.0 - self.q1 / self.q0)
        };
        *iterations += 1;
        if !point.is_finite() {
            return done(point, None, RootTermination::NonFiniteValue);
        }
        if close(point, self.p1, config.xtol(), config.rtol()) {
            return done(point, None, RootTermination::Converged);
        }
        self.p0 = self.p1;
        self.q0 = self.q1;
        self.p1 = point;
        self.phase = SecantPhase::Iterate;
        request(self.p1, EvaluationKind::Function)
    }
}

pub(crate) fn close(a: f64, b: f64, atol: f64, rtol: f64) -> bool {
    (a - b).abs() <= atol + rtol * b.abs()
}
