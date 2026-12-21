//! Edge and error branches of the dogleg port that the SciPy replay does not reach:
//! `GradTol` at x0, `MaxIter`, `LinalgError`, `NonFiniteValue` (including wrong-length
//! slices), and the `minimize_dogleg` driver.

use tsci_optimize::trust_region::{
    minimize_dogleg, DoglegState, DoglegStep, Termination, TrustRegionConfig,
};

fn run(
    cfg: &TrustRegionConfig,
    x0: Vec<f64>,
    mut fg: impl FnMut(&[f64]) -> (f64, Vec<f64>),
    mut hess: impl FnMut(&[f64]) -> Vec<f64>,
) -> DoglegState {
    let mut state = DoglegState::new(cfg, x0);
    loop {
        match state.ask() {
            DoglegStep::Evaluate { x } => {
                let (f, g) = fg(x);
                state.tell(cfg, f, &g);
            }
            DoglegStep::Hessian { x } => {
                let h = hess(x);
                state.tell_hessian(cfg, &h);
            }
            DoglegStep::Converged(_) => return state,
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

/// Column-major (symmetric, so also row-major) Rosenbrock Hessian.
fn rosenbrock_hess(x: &[f64]) -> Vec<f64> {
    let h01 = -400.0 * x[0];
    vec![2.0 - 400.0 * x[1] + 1200.0 * x[0] * x[0], h01, h01, 200.0]
}

fn half_square(x: &[f64]) -> (f64, Vec<f64>) {
    (0.5 * x[0] * x[0], vec![x[0]])
}

#[test]
fn stationary_start_stops_before_the_first_iteration() {
    let cfg = TrustRegionConfig::scipy_default(1);
    let state = run(&cfg, vec![0.0], half_square, |_| vec![1.0]);
    assert_eq!(state.termination(), Some(Termination::GradTol));
    assert_eq!(state.iterations(), 0);
    assert_eq!(state.evaluations(), 1);
    assert_eq!(state.hessian_requests(), 0);
}

#[test]
fn maxiter_stops_rosenbrock_after_one_iteration() {
    let cfg = TrustRegionConfig::new(1e-4, 1.0, 1000.0, 0.15, 1).unwrap();
    let state = run(&cfg, vec![-1.2, 1.0], rosenbrock, rosenbrock_hess);
    assert_eq!(state.termination(), Some(Termination::MaxIter));
    assert_eq!(state.iterations(), 1);
}

#[test]
fn indefinite_hessian_is_a_linalg_error() {
    // SciPy's dogleg needs a positive-definite Hessian; cho_factor raises LinAlgError.
    let cfg = TrustRegionConfig::scipy_default(1);
    let state = run(&cfg, vec![2.0], half_square, |_| vec![-1.0]);
    assert_eq!(state.termination(), Some(Termination::LinalgError));
}

#[test]
fn non_finite_values_stop() {
    let cfg = TrustRegionConfig::scipy_default(1);

    let state = run(&cfg, vec![2.0], |_| (f64::NAN, vec![1.0]), |_| vec![1.0]);
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));

    let state = run(
        &cfg,
        vec![2.0],
        |_| (1.0, vec![f64::INFINITY]),
        |_| vec![1.0],
    );
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));

    let state = run(&cfg, vec![2.0], half_square, |_| vec![f64::NAN]);
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
}

#[test]
fn wrong_length_slices_stop_instead_of_panicking() {
    let cfg = TrustRegionConfig::scipy_default(2);

    let state = run(
        &cfg,
        vec![-1.2, 1.0],
        |x| (rosenbrock(x).0, vec![1.0]),
        rosenbrock_hess,
    );
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));

    let state = run(&cfg, vec![-1.2, 1.0], rosenbrock, |_| vec![1.0, 0.0, 0.0]);
    assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
}

#[test]
fn driver_matches_the_state_machine_on_rosenbrock() {
    let cfg = TrustRegionConfig::scipy_default(2);
    let report = minimize_dogleg(
        |x: &[f64], g: &mut [f64]| {
            let (f, grad) = rosenbrock(x);
            g.copy_from_slice(&grad);
            f
        },
        |x: &[f64], h: &mut [f64]| h.copy_from_slice(&rosenbrock_hess(x)),
        vec![-1.2, 1.0],
        &cfg,
    );
    let state = run(&cfg, vec![-1.2, 1.0], rosenbrock, rosenbrock_hess);

    assert_eq!(Some(report.termination), state.termination());
    assert_eq!(report.x.as_slice(), state.x());
    assert_eq!(report.f.to_bits(), state.f().to_bits());
    assert_eq!(report.iterations, state.iterations());
    assert_eq!(report.evaluations, state.evaluations());
    assert_eq!(report.gradient_requests, state.gradient_requests());
    assert_eq!(report.hessian_requests, state.hessian_requests());
}
