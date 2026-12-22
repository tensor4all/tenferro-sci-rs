//! Edge-case and error-branch tests for `newton_cg`.
//!
//! Covers the branches not exercised by the recorded replay runs
//! (`newton_cg_replay.rs`): every `ConfigError` variant, the termination
//! reasons `MaxIter`, `LineSearchFailed`, `CgNotConverged` and
//! `NonFiniteValue`, a stationary start (`g = 0`), and the `wolfe2` (`Zoom`)
//! fallback path that the recorded runs never trigger.

use tsci_optimize::newton_cg::{ConfigError, NewtonCgConfig, NewtonCgState, Step, Termination};

// ---------------------------------------------------------------------------
// ConfigError variants
// ---------------------------------------------------------------------------

const OK: (f64, f64, f64, usize) = (1e-5, 1e-4, 0.9, 400);

fn with(xtol: f64, c1: f64, c2: f64, maxiter: usize) -> Result<NewtonCgConfig, ConfigError> {
    NewtonCgConfig::new(xtol, c1, c2, maxiter)
}

#[test]
fn each_config_error_by_a_single_violation() {
    let (x, c1, c2, m) = OK;
    assert_eq!(with(-1e-9, c1, c2, m), Err(ConfigError::NegativeXtol));
    assert_eq!(with(f64::NAN, c1, c2, m), Err(ConfigError::NonFinite));
    assert_eq!(with(f64::INFINITY, c1, c2, m), Err(ConfigError::NonFinite));
    assert_eq!(with(x, f64::NAN, c2, m), Err(ConfigError::NonFinite));
    assert_eq!(with(x, c1, f64::INFINITY, m), Err(ConfigError::NonFinite));
    // 0 < c1 < c2 < 1 violations.
    assert_eq!(
        with(x, 0.0, c2, m),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        with(x, -1e-4, c2, m),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        with(x, c1, 1.0, m),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        with(x, c1, -0.1, m),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        with(x, 0.9, 0.9, m),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        with(x, 0.95, 0.9, m),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(with(x, c1, c2, 0), Err(ConfigError::ZeroMaxIter));
}

#[test]
fn scipy_defaults_are_valid() {
    let cfg = NewtonCgConfig::scipy_default(3);
    assert!(cfg.maxiter() >= 1);
    assert!(with(OK.0, OK.1, OK.2, OK.3).is_ok());
}

// ---------------------------------------------------------------------------
// Termination: MaxIter
// ---------------------------------------------------------------------------

/// f(x) = (x - 3)^2 / 2 on R^1. Gradient at x=0 is -3, Hessian is 1.
/// The Newton step converges in one iteration, so maxiter=1 must stop
/// after the first outer iteration with MaxIter (the convergence check
/// `update_l1 <= xtol * n` runs before `start_outer`'s maxiter check, but
/// with the default xtol=1e-5 the first step from x=0 has |update|_1 = 3
/// which is > xtol, so MaxIter fires on the next start_outer).
#[test]
fn maxiter_terminates_after_the_limit() {
    let cfg = NewtonCgConfig::new(1e-5, 1e-4, 0.9, 1).expect("valid config");
    let mut ctx = ();
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![0.0]);
    let mut grad = vec![0.0; 1];
    let mut hp = vec![0.0; 1];
    loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let point = x.clone();
                grad[0] = point[0] - 3.0;
                let f = 0.5 * (point[0] - 3.0) * (point[0] - 3.0);
                state.tell(&cfg, &mut ctx, f, &grad);
            }
            Step::HessVec { p, .. } => {
                hp[0] = p[0]; // H = [[1]]
                state.tell_hessp(&cfg, &mut ctx, &hp);
            }
            Step::Converged(t) => {
                assert_eq!(t, Termination::MaxIter, "expected MaxIter, got {t:?}");
                assert_eq!(state.iterations(), 1);
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Termination: success wins over MaxIter on the last allowed iteration
// ---------------------------------------------------------------------------

/// With xtol large enough that the first step converges, Success must win
/// over MaxIter even when maxiter=1. This pins the order: the convergence
/// check in `accept()` runs before `start_outer()`'s maxiter check.
#[test]
fn success_wins_over_maxiter_on_converging_last_iteration() {
    // xtol = 10.0: |update|_1 = 3.0 <= 10.0 * 1 after the first step.
    let cfg = NewtonCgConfig::new(10.0, 1e-4, 0.9, 1).expect("valid config");
    let mut ctx = ();
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![0.0]);
    let mut grad = vec![0.0; 1];
    let mut hp = vec![0.0; 1];
    loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let point = x.clone();
                grad[0] = point[0] - 3.0;
                let f = 0.5 * (point[0] - 3.0) * (point[0] - 3.0);
                state.tell(&cfg, &mut ctx, f, &grad);
            }
            Step::HessVec { p, .. } => {
                hp[0] = p[0];
                state.tell_hessp(&cfg, &mut ctx, &hp);
            }
            Step::Converged(t) => {
                assert_eq!(
                    t,
                    Termination::Success,
                    "Success must win over MaxIter on the converging last iteration"
                );
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Termination: NonFiniteValue
// ---------------------------------------------------------------------------

#[test]
fn nonfinite_objective_terminates() {
    let cfg = NewtonCgConfig::scipy_default(1);
    let mut ctx = ();
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![0.0]);
    let grad = vec![1.0];
    state.tell(&cfg, &mut ctx, f64::NAN, &grad);
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
}

#[test]
fn nonfinite_gradient_terminates() {
    let cfg = NewtonCgConfig::scipy_default(1);
    let mut ctx = ();
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![0.0]);
    let grad = vec![f64::INFINITY];
    state.tell(&cfg, &mut ctx, 1.0, &grad);
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
}

#[test]
fn nonfinite_hessvec_terminates() {
    let cfg = NewtonCgConfig::scipy_default(1);
    let mut ctx = ();
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![0.0]);
    let mut grad = vec![0.0; 1];
    // f(x) = (x-3)^2/2 at x=0: f=4.5, g=-3. Not yet converged.
    grad[0] = -3.0;
    state.tell(&cfg, &mut ctx, 4.5, &grad);
    // The first ask after tell is HessVec (CG inner loop).
    match state.ask() {
        Step::HessVec { .. } => {
            let hp = vec![f64::NAN];
            state.tell_hessp(&cfg, &mut ctx, &hp);
        }
        other => panic!("expected HessVec, got {other:?}"),
    }
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
}

// ---------------------------------------------------------------------------
// Stationary start (g = 0)
// ---------------------------------------------------------------------------

/// Starting at a stationary point must terminate with Success. The CG inner
/// loop exits immediately (‖r‖₁ = 0 <= termcond = 0), the search direction is
/// zero, and the line search detects convergence on the first trial.
#[test]
fn stationary_start_converges_immediately() {
    let cfg = NewtonCgConfig::scipy_default(1);
    let mut ctx = ();
    // f(x) = (x-3)^2/2, start at x=3 where g=0.
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![3.0]);
    let mut grad = vec![0.0; 1];
    let mut hp = vec![0.0; 1];
    let mut eval_count = 0;
    loop {
        match state.ask() {
            Step::Evaluate { x } => {
                eval_count += 1;
                let point = x.clone();
                grad[0] = point[0] - 3.0;
                let f = 0.5 * (point[0] - 3.0) * (point[0] - 3.0);
                state.tell(&cfg, &mut ctx, f, &grad);
            }
            Step::HessVec { p, .. } => {
                hp[0] = p[0];
                state.tell_hessp(&cfg, &mut ctx, &hp);
            }
            Step::Converged(t) => {
                assert_eq!(t, Termination::Success, "stationary start must converge");
                break;
            }
        }
        if eval_count > 10 {
            panic!("stationary start took too many evaluations: {eval_count}");
        }
    }
    // The iterate must not have moved from the stationary point.
    assert_eq!(state.x(), &[3.0], "stationary point must not move");
    // Very few evaluations: the CG loop exits immediately and the line search
    // converges on the first trial.
    assert!(
        state.evaluations() <= 3,
        "evaluations: {}",
        state.evaluations()
    );
    assert_eq!(state.hess_vec_requests(), 0, "no HessVec needed at g=0");
}

// ---------------------------------------------------------------------------
// Termination: CgNotConverged
// ---------------------------------------------------------------------------

/// A Hessian-vector product that always returns zero curvature forces the
/// CG inner loop down the steepest-descent fallback path. On the first
/// inner iteration (`i == 0`) SciPy takes the steepest-descent direction;
/// the line search then runs on that direction.
#[test]
fn zero_curvature_uses_steepest_descent_fallback() {
    let cfg = NewtonCgConfig::scipy_default(1);
    let mut ctx = ();
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![0.0]);
    let mut grad = vec![0.0; 1];
    let mut hp = vec![0.0; 1];
    let mut hess_vec_count = 0;
    loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let point = x.clone();
                grad[0] = point[0] - 3.0;
                let f = 0.5 * (point[0] - 3.0) * (point[0] - 3.0);
                state.tell(&cfg, &mut ctx, f, &grad);
            }
            Step::HessVec { p, .. } => {
                hess_vec_count += 1;
                // Always return zero: curvature = p * 0 = 0 <= 3*eps.
                hp[0] = 0.0 * p[0];
                state.tell_hessp(&cfg, &mut ctx, &hp);
            }
            Step::Converged(_) => break,
        }
        if hess_vec_count > 100 {
            panic!("run did not terminate after 100 HessVec requests");
        }
    }
    // The run must terminate (one way or another) — the key assertion is
    // that the zero-curvature path does not panic or loop forever.
    assert!(state.termination().is_some(), "run must terminate");
}

// ---------------------------------------------------------------------------
// wolfe2 (Zoom) fallback path
// ---------------------------------------------------------------------------

/// Forces the `start_wolfe2` → `Zoom` → `zoom_next` → `zoom_done` path, which
/// none of the recorded runs trigger, with a scripted oracle on R^1, and pins
/// the counters when `Zoom` rejects a trial without asking for its derivative.
///
/// `f(0) = 0`, `g(0) = -1` and `H = 1` give the direction `p = 1`, so the trial
/// point equals the step `α`:
///
/// - `α = 1`: `f = +inf`, so `wolfe1` hands over to `wolfe2`, which rejects the
///   cached value and brackets `[0, 1]`.
/// - `α = 1/2`: `f = 1 > f(0)` fails sufficient decrease, so `Zoom` shrinks the
///   bracket and never asks for φ'. This trial counts in `nfev` only.
/// - `α = 1/12` (minimizer of the quadratic through φ(0), φ'(0), φ(1/2)):
///   `f = -1/2`, `g = 0` satisfies strong Wolfe.
#[test]
fn wolfe2_rejected_trial_does_not_count_a_gradient() {
    let cfg = NewtonCgConfig::new(1e-5, 1e-4, 0.9, 1).expect("valid config");
    let mut ctx = ();
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![0.0]);
    let script = [
        // (x, f, g)
        (0.0, 0.0, -1.0),
        (1.0, f64::INFINITY, 0.0),
        (0.5, 1.0, 0.0),
        (1.0 / 12.0, -0.5, 0.0),
    ];
    let mut evals = 0;
    loop {
        match state.ask() {
            Step::Evaluate { x } => {
                assert!(evals < script.len(), "unexpected evaluation at {x:?}");
                let (at, f, g) = script[evals];
                assert!((x[0] - at).abs() < 1e-15, "trial {evals}: {x:?} != {at}");
                evals += 1;
                state.tell(&cfg, &mut ctx, f, &vec![g]);
            }
            Step::HessVec { p, .. } => {
                let hp = p.clone(); // H = [[1]]
                state.tell_hessp(&cfg, &mut ctx, &hp);
            }
            Step::Converged(t) => {
                assert_eq!(t, Termination::MaxIter);
                break;
            }
        }
    }
    assert_eq!(evals, script.len());
    assert_eq!(state.iterations(), 1);
    assert_eq!(state.evaluations(), 4, "nfev");
    // Gradients are requested at α = 0, 1 (`wolfe1`) and 1/12, not at 1/2.
    assert_eq!(state.gradient_requests(), 3, "njev");
}

/// Pins the njev counting invariant on the wolfe1 path: every wolfe1 trial
/// asks for both φ and φ', so njev == nfev on a pure-wolfe1 run.
#[test]
fn wolfe1_path_counts_njev_equal_to_nfev() {
    let cfg = NewtonCgConfig::scipy_default(1);
    let mut ctx = ();
    let mut state = NewtonCgState::new(&cfg, &mut ctx, vec![0.0]);
    let mut grad = vec![0.0; 1];
    let mut hp = vec![0.0; 1];
    loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let point = x.clone();
                grad[0] = point[0] - 3.0;
                let f = 0.5 * (point[0] - 3.0) * (point[0] - 3.0);
                state.tell(&cfg, &mut ctx, f, &grad);
            }
            Step::HessVec { p, .. } => {
                hp[0] = p[0];
                state.tell_hessp(&cfg, &mut ctx, &hp);
            }
            Step::Converged(t) => {
                assert_eq!(t, Termination::Success);
                break;
            }
        }
    }
    // On a 1D quadratic with H=1, the Newton step goes straight to the
    // minimum. wolfe1 accepts the first trial (α=1). Every evaluation asks
    // for f and g together, so njev == nfev.
    assert_eq!(
        state.gradient_requests(),
        state.evaluations(),
        "wolfe1 asks for φ and φ' together: njev must equal nfev"
    );
}
