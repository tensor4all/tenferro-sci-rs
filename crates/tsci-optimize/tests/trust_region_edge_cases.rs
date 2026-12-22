//! Edge and error branches of the trust-ncg port that the SciPy replay does not reach:
//! every `ConfigError`, `Termination::{GradTol at x0, MaxIter, BadApproximation,
//! NonFiniteValue}`, and the `trust_region::minimize` driver.

use tsci_optimize::trust_region::{
    minimize, ConfigError, Step, Termination, TrustRegionConfig, TrustRegionState,
};

/// Drives the state machine with plain closures; returns the finished state.
fn run(
    cfg: &TrustRegionConfig,
    x0: Vec<f64>,
    mut fg: impl FnMut(&[f64]) -> (f64, Vec<f64>),
    mut hessp: impl FnMut(&[f64], &[f64]) -> Vec<f64>,
) -> TrustRegionState<Vec<f64>> {
    let mut state = TrustRegionState::new(cfg, &mut (), x0);
    loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let (f, g) = fg(x);
                state.tell(cfg, &mut (), f, &g);
            }
            Step::HessVec { x, p } => {
                let hp = hessp(x, p);
                state.tell_hessp(cfg, &mut (), &hp);
            }
            Step::Converged(_) => return state,
        }
    }
}

fn rosenbrock(x: &[f64]) -> (f64, Vec<f64>) {
    let f = (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
    let g = vec![
        -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]),
        200.0 * (x[1] - x[0] * x[0]),
    ];
    (f, g)
}

fn rosenbrock_hessp(x: &[f64], p: &[f64]) -> Vec<f64> {
    let h00 = 2.0 - 400.0 * x[1] + 1200.0 * x[0] * x[0];
    let h01 = -400.0 * x[0];
    vec![h00 * p[0] + h01 * p[1], h01 * p[0] + 200.0 * p[1]]
}

/// f(x) = x² / 2 in one dimension.
fn half_square(x: &[f64]) -> (f64, Vec<f64>) {
    (0.5 * x[0] * x[0], vec![x[0]])
}

#[test]
fn every_config_error_is_reported() {
    let cases = [
        ((f64::NAN, 1.0, 1000.0, 0.15, 10), ConfigError::NonFinite),
        (
            (1e-4, f64::INFINITY, 1000.0, 0.15, 10),
            ConfigError::NonFinite,
        ),
        ((-1e-4, 1.0, 1000.0, 0.15, 10), ConfigError::NegativeGtol),
        (
            (1e-4, 0.0, 1000.0, 0.15, 10),
            ConfigError::NonPositiveInitialRadius,
        ),
        (
            (1e-4, -1.0, 0.0, 0.15, 10),
            ConfigError::NonPositiveInitialRadius,
        ),
        (
            (1e-4, 1.0, 0.0, 0.15, 10),
            ConfigError::NonPositiveMaxRadius,
        ),
        ((1e-4, 1.0, 1.0, 0.15, 10), ConfigError::InitialExceedsMax),
        ((1e-4, 1.0, 1000.0, 0.25, 10), ConfigError::InvalidEta),
        ((1e-4, 1.0, 1000.0, -0.01, 10), ConfigError::InvalidEta),
        ((1e-4, 1.0, 1000.0, 0.15, 0), ConfigError::ZeroMaxIter),
    ];
    for ((gtol, r0, rmax, eta, maxiter), want) in cases {
        assert_eq!(
            TrustRegionConfig::new(gtol, r0, rmax, eta, maxiter),
            Err(want),
            "gtol={gtol} r0={r0} rmax={rmax} eta={eta} maxiter={maxiter}"
        );
    }
    // Boundary values that SciPy accepts.
    assert!(TrustRegionConfig::new(0.0, 1.0, 1000.0, 0.0, 1).is_ok());
}

#[test]
fn stationary_start_stops_before_the_first_iteration() {
    // SciPy checks g_norm < gtol before entering the loop: nit = 0, one evaluation, no H·p.
    let cfg = TrustRegionConfig::scipy_default(1);
    let state = run(&cfg, vec![0.0], half_square, |_, p| p.to_vec());
    assert_eq!(state.termination(), Some(Termination::GradTol));
    assert_eq!(state.iterations(), 0);
    assert_eq!(state.evaluations(), 1);
    assert_eq!(state.hess_vec_requests(), 0);
}

#[test]
fn maxiter_stops_rosenbrock_after_one_iteration() {
    let cfg = TrustRegionConfig::new(1e-4, 1.0, 1000.0, 0.15, 1).unwrap();
    let state = run(&cfg, vec![-1.2, 1.0], rosenbrock, rosenbrock_hessp);
    assert_eq!(state.termination(), Some(Termination::MaxIter));
    assert_eq!(state.iterations(), 1);
}

#[test]
fn non_positive_predicted_reduction_is_bad_approximation() {
    // From x = 2 on x²/2 the CG step leaves the unit trust region, so the subproblem asks
    // H·p twice: once in CG, once for the model prediction. Answering the second with
    // 100·p makes m(p) = 2 - 2 + 50 > f, a non-positive predicted reduction.
    let cfg = TrustRegionConfig::scipy_default(1);
    let mut calls = 0;
    let state = run(&cfg, vec![2.0], half_square, |_, p| {
        calls += 1;
        let scale = if calls == 1 { 1.0 } else { 100.0 };
        vec![scale * p[0]]
    });
    assert_eq!(state.termination(), Some(Termination::BadApproximation));
    assert_eq!(calls, 2);
}

#[test]
fn non_finite_objective_gradient_or_product_stops() {
    let cfg = TrustRegionConfig::scipy_default(1);

    let state = run(
        &cfg,
        vec![2.0],
        |_| (f64::NAN, vec![1.0]),
        |_, p| p.to_vec(),
    );
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));

    let state = run(
        &cfg,
        vec![2.0],
        |_| (1.0, vec![f64::INFINITY]),
        |_, p| p.to_vec(),
    );
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));

    let state = run(&cfg, vec![2.0], half_square, |_, _| vec![f64::NAN]);
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
}

#[test]
fn driver_matches_the_state_machine_on_rosenbrock() {
    let cfg = TrustRegionConfig::scipy_default(2);
    let report = minimize(
        |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
            let (f, grad) = rosenbrock(x);
            g.copy_from_slice(&grad);
            f
        },
        |_: &mut (), x: &Vec<f64>, p: &Vec<f64>, hp: &mut Vec<f64>| {
            hp.copy_from_slice(&rosenbrock_hessp(x, p));
        },
        vec![-1.2, 1.0],
        &cfg,
        &mut (),
    );
    let state = run(&cfg, vec![-1.2, 1.0], rosenbrock, rosenbrock_hessp);

    assert_eq!(report.termination, Termination::GradTol);
    assert_eq!(Some(report.termination), state.termination());
    assert_eq!(&report.x, state.x());
    assert_eq!(report.f.to_bits(), state.f().to_bits());
    assert_eq!(report.iterations, state.iterations());
    assert_eq!(report.evaluations, state.evaluations());
    assert_eq!(report.gradient_requests, state.gradient_requests());
    assert_eq!(report.hess_vec_requests, state.hess_vec_requests());
    assert!((report.x[0] - 1.0).abs() < 1e-4 && (report.x[1] - 1.0).abs() < 1e-4);
}

/// Drives `x² / 2` from 2 up to the first H·p request.
fn at_first_product(cfg: &TrustRegionConfig) -> TrustRegionState<Vec<f64>> {
    let mut state = TrustRegionState::new(cfg, &mut (), vec![2.0]);
    state.tell(cfg, &mut (), 2.0, &vec![2.0]);
    assert!(matches!(state.ask(), Step::HessVec { .. }));
    state
}

// A length mismatch is a caller bug: `debug_assert` reports it in debug builds, and release builds
// stop the run instead of computing with a truncated vector.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "tell: grad must have the length of x0")]
fn wrong_gradient_length_panics_in_debug_builds() {
    let cfg = TrustRegionConfig::scipy_default(1);
    TrustRegionState::new(&cfg, &mut (), vec![2.0]).tell(&cfg, &mut (), 2.0, &vec![2.0, 0.0]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "tell_hessp: hp must have the length of x0")]
fn wrong_product_length_panics_in_debug_builds() {
    let cfg = TrustRegionConfig::scipy_default(1);
    at_first_product(&cfg).tell_hessp(&cfg, &mut (), &vec![1.0, 0.0]);
}

#[cfg(not(debug_assertions))]
#[test]
fn wrong_lengths_stop_the_run_in_release_builds() {
    let cfg = TrustRegionConfig::scipy_default(1);
    let mut state = TrustRegionState::new(&cfg, &mut (), vec![2.0]);
    state.tell(&cfg, &mut (), 2.0, &vec![2.0, 0.0]);
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
    let mut state = at_first_product(&cfg);
    state.tell_hessp(&cfg, &mut (), &vec![1.0, 0.0]);
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
}
