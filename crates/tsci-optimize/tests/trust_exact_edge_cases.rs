//! Edge and error branches of the trust-exact port that the SciPy replay does not reach:
//! `GradTol` at x0, `MaxIter`, `NonFiniteValue` (including a NaN Hessian and wrong-length
//! slices), and the `minimize_trust_exact` driver.

use tsci_optimize::trust_region::{
    minimize_trust_exact, Termination, TrustExactState, TrustExactStep, TrustRegionConfig,
};
use tsci_optimize::Vector;

fn run(
    cfg: &TrustRegionConfig,
    x0: Vec<f64>,
    mut fg: impl FnMut(&[f64]) -> (f64, Vec<f64>),
    mut hess: impl FnMut(&[f64]) -> Vec<f64>,
) -> TrustExactState<Vec<f64>> {
    let mut state = TrustExactState::new(cfg, &mut (), x0);
    loop {
        match state.ask() {
            TrustExactStep::Evaluate { x } => {
                let (f, g) = fg(x);
                state.tell(cfg, &mut (), f, &g);
            }
            TrustExactStep::Hessian { x } => {
                let h = hess(x);
                state.tell_hessian(cfg, &mut (), &h);
            }
            TrustExactStep::Converged(_) => return state,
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
fn indefinite_hessian_still_makes_progress() {
    // Unlike dogleg, trust-exact shifts an indefinite Hessian by lambda * I: from x = 0.1
    // on cos(x) (H = -cos(0.1) < 0) it reaches the minimum at pi.
    let cfg = TrustRegionConfig::scipy_default(1);
    let state = run(
        &cfg,
        vec![0.1],
        |x| (x[0].cos(), vec![-x[0].sin()]),
        |x| vec![-x[0].cos()],
    );
    assert_eq!(state.termination(), Some(Termination::GradTol));
    assert!(
        (state.x()[0] - std::f64::consts::PI).abs() < 1e-4,
        "{:?}",
        state.x()
    );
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
    let report = minimize_trust_exact(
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

#[test]
fn collapsed_damping_interval_does_not_hang() {
    // H = [-1], g = [1e-20], radius 1: both damping bounds round to 1, where H + λI = 0 has no
    // Cholesky factor and the correction to λ is zero. The step must still be the global minimizer
    // of the model, a unit step to the boundary.
    let cfg = TrustRegionConfig::new(1e-21, 1.0, 1000.0, 0.15, 1).unwrap();
    let mut state = TrustExactState::new(&cfg, &mut (), vec![0.0]);
    state.tell(&cfg, &mut (), 0.0, &vec![1e-20]);
    state.tell_hessian(&cfg, &mut (), &[-1.0]);
    match state.ask() {
        TrustExactStep::Evaluate { x } => assert_eq!(x[0].abs(), 1.0),
        step => panic!("expected a trial point, got {step:?}"),
    }
}

#[test]
fn tiny_trust_radius_ends_with_a_linalg_error() {
    // ‖g‖/Δ overflows, so no damping factor can be represented.
    let cfg = TrustRegionConfig::new(1e-4, 1e-320, 1000.0, 0.15, 10).unwrap();
    let state = run(&cfg, vec![1.0], half_square, |_| vec![1.0]);
    assert_eq!(state.termination(), Some(Termination::LinalgError));
    assert_eq!(state.iterations(), 0);
}

#[test]
fn damping_bounds_whose_product_overflows_still_give_a_step() {
    // f = x + x²/2 at 0: g = H = 1, so the step is -Δ with λ = 1/Δ - 1 = 1e200,
    // and the product of the bounds on λ overflows.
    let cfg = TrustRegionConfig::new(1e-4, 1e-200, 1000.0, 0.15, 1).unwrap();
    let fg = |x: &[f64]| (x[0] + 0.5 * x[0] * x[0], vec![1.0 + x[0]]);
    let state = run(&cfg, vec![0.0], fg, |_| vec![1.0]);
    assert_eq!(state.termination(), Some(Termination::MaxIter));
    let step = -state.x()[0];
    // K_EASY = 0.1, the relative tolerance on the length of a boundary step.
    assert!((step - 1e-200).abs() <= 0.1 * 1e-200, "{step:e}");
}

#[test]
fn shrinking_trust_radius_ends_with_a_linalg_error() {
    // Every trial point is worse, so each iteration quarters the radius until the
    // damping factor overflows.
    let cfg = TrustRegionConfig::new(1e-4, 1.0, 1000.0, 0.15, 10_000).unwrap();
    let fg = |x: &[f64]| (if x[0] == 0.0 { 0.0 } else { 1.0 }, vec![1.0]);
    let state = run(&cfg, vec![0.0], fg, |_| vec![1.0]);
    assert_eq!(state.termination(), Some(Termination::LinalgError));
    assert!(state.iterations() < 1_000, "{}", state.iterations());
    assert_eq!(state.x(), &[0.0]);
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
    let mut state = TrustExactState::new(&cfg, &mut ops, Counted(vec![-1.2, 1.0]));
    loop {
        match state.ask() {
            TrustExactStep::Evaluate { x } => {
                let (f, g) = rosenbrock(x.as_ref());
                state.tell(&cfg, &mut ops, f, &Counted(g));
            }
            TrustExactStep::Hessian { x } => {
                let h = rosenbrock_hess(x.as_ref());
                state.tell_hessian(&cfg, &mut ops, &h);
            }
            TrustExactStep::Converged(_) => break,
        }
    }
    let expected = run(&cfg, vec![-1.2, 1.0], rosenbrock, rosenbrock_hess);
    assert_eq!(state.termination(), Some(Termination::GradTol));
    assert_eq!(&state.x().0, expected.x());
    assert_eq!(state.iterations(), expected.iterations());
    assert!(ops > 0);
}

#[test]
fn non_finite_hessian_entries_stop_at_the_start() {
    let cfg = TrustRegionConfig::scipy_default(2);
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let state = run(&cfg, vec![-1.2, 1.0], rosenbrock, |_| {
            vec![1e308, bad, bad, 1e308]
        });
        assert_eq!(state.termination(), Some(Termination::NonFiniteValue));
        assert_eq!((state.iterations(), state.hessian_requests()), (0, 0));
        assert_eq!(state.x(), &[-1.2, 1.0]);
    }
}

#[test]
fn row_sum_overflow_of_a_finite_hessian_still_takes_the_newton_step() {
    // f(x) = xᵀHx/2 - bᵀx with H = s [[1e308, 9e307], [9e307, 1e308]], b = s (1e300, 0). At
    // s = 1 the absolute row sums of H overflow, at s = 1/4 they are finite but above 2⁹⁶⁰, at
    // s = 2⁻¹⁰⁰ they are below it. The minimizer is the same, and s is a power of two, so it is
    // the same for the rounded entries too.
    //
    // Reference: (1e300 d, -1e300 o) / (d² - o²), in exact rational arithmetic on the doubles.
    let want = [5.263157894736844e-08, -4.73684210526316e-08];
    // Backward error of a Cholesky solve with n = 2: ‖δx‖/‖x‖ ≤ κ₂(H) n γ₇, with κ₂(H) = 19
    // and γ₇ ≈ 7 eps/2.
    let tolerance = 19.0 * 2.0 * 7.0 * f64::EPSILON / 2.0;
    for s in [1.0, 0.25, 2f64.powi(-100)] {
        let (d, o, b) = (1e308 * s, 9e307 * s, 1e300 * s);
        let rep = minimize_trust_exact(
            |x: &[f64], g: &mut [f64]| {
                let hx = [d * x[0] + o * x[1], o * x[0] + d * x[1]];
                g[0] = hx[0] - b;
                g[1] = hx[1];
                0.5 * (x[0] * hx[0] + x[1] * hx[1]) - b * x[0]
            },
            |_: &[f64], h: &mut [f64]| h.copy_from_slice(&[d, o, o, d]),
            vec![0.0, 0.0],
            &TrustRegionConfig::scipy_default(2),
        );
        let error = (rep.x[0] - want[0]).hypot(rep.x[1] - want[1]) / want[0].hypot(want[1]);
        assert!(
            error <= tolerance,
            "s = {s}: x = {:?}, error {error:e}",
            rep.x
        );
        // The gradient left by rounding is far above gtol, and negligible for this H: the next
        // step is zero and predicts no reduction, as in SciPy at s = 1/4.
        assert_eq!(rep.termination, Termination::BadApproximation, "s = {s}");
        assert_eq!(rep.iterations, 1, "s = {s}");
    }
}
