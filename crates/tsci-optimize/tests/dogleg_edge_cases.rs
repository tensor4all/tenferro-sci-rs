//! Edge and error branches of the dogleg port that the SciPy replay does not reach:
//! `GradTol` at x0, `MaxIter`, `LinalgError`, `NonFiniteValue` (including wrong-length
//! slices), and the `minimize_dogleg` driver.

use tsci_optimize::trust_region::{
    minimize_dogleg, DoglegState, DoglegStep, Termination, TrustRegionConfig,
};
use tsci_optimize::Vector;

fn run(
    cfg: &TrustRegionConfig,
    x0: Vec<f64>,
    mut fg: impl FnMut(&[f64]) -> (f64, Vec<f64>),
    mut hess: impl FnMut(&[f64]) -> Vec<f64>,
) -> DoglegState<Vec<f64>> {
    let mut state = DoglegState::new(cfg, &mut (), x0);
    loop {
        match state.ask() {
            DoglegStep::Evaluate { x } => {
                let (f, g) = fg(x);
                state.tell(cfg, &mut (), f, &g);
            }
            DoglegStep::Hessian { x } => {
                let h = hess(x);
                state.tell_hessian(cfg, &mut (), &h);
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

/// A host vector that is not `Vec<f64>`; its context counts the operations.
#[derive(Clone, Debug, PartialEq)]
struct Counted(Vec<f64>);

impl AsRef<[f64]> for Counted {
    fn as_ref(&self) -> &[f64] {
        &self.0
    }
}

impl AsMut<[f64]> for Counted {
    fn as_mut(&mut self) -> &mut [f64] {
        &mut self.0
    }
}

impl Vector for Counted {
    type Ctx = usize;
    fn axpy(&mut self, ctx: &mut usize, a: f64, x: &Self) {
        *ctx += 1;
        self.0.axpy(&mut (), a, &x.0);
    }
    fn scale(&mut self, ctx: &mut usize, a: f64) {
        *ctx += 1;
        self.0.scale(&mut (), a);
    }
    fn dot(&self, ctx: &mut usize, x: &Self) -> f64 {
        *ctx += 1;
        self.0.dot(&mut (), &x.0)
    }
    fn norm(&self, ctx: &mut usize) -> f64 {
        *ctx += 1;
        self.0.norm(&mut ())
    }
    fn norm_inf(&self, ctx: &mut usize) -> f64 {
        *ctx += 1;
        self.0.norm_inf(&mut ())
    }
    fn norm_l1(&self, ctx: &mut usize) -> f64 {
        *ctx += 1;
        self.0.norm_l1(&mut ())
    }
    fn dim(&self) -> usize {
        self.0.len()
    }
}

#[test]
fn any_host_vector_type_runs_on_the_callers_context() {
    let cfg = TrustRegionConfig::scipy_default(2);
    let mut ops = 0;
    let mut state = DoglegState::new(&cfg, &mut ops, Counted(vec![-1.2, 1.0]));
    loop {
        match state.ask() {
            DoglegStep::Evaluate { x } => {
                let (f, g) = rosenbrock(x.as_ref());
                state.tell(&cfg, &mut ops, f, &Counted(g));
            }
            DoglegStep::Hessian { x } => {
                let h = rosenbrock_hess(x.as_ref());
                state.tell_hessian(&cfg, &mut ops, &h);
            }
            DoglegStep::Converged(_) => break,
        }
    }
    let expected = run(&cfg, vec![-1.2, 1.0], rosenbrock, rosenbrock_hess);
    assert_eq!(state.termination(), Some(Termination::GradTol));
    assert_eq!(&state.x().0, expected.x());
    assert_eq!(state.iterations(), expected.iterations());
    assert!(ops > 0);
}
