mod common;

use tsci_optimize::linesearch::{scalar_search_hager_zhang, HagerZhangConfig, HagerZhangReason};

fn run_quadratic(initial: f64) -> (f64, Vec<f64>, usize) {
    let mut trials = Vec::new();
    let report = scalar_search_hager_zhang(
        |a| {
            trials.push(a);
            (a - 1.0).powi(2)
        },
        |a| 2.0 * (a - 1.0),
        1.0,
        -2.0,
        initial,
        0.0,
        &HagerZhangConfig::default(),
    );
    assert_eq!(report.reason, HagerZhangReason::T1);
    let point = report.point.expect("an accepted point");
    (point.alpha, trials, report.evaluations)
}

#[test]
fn paper_parameters_and_quadratic_bracketing_traces() {
    let cfg = HagerZhangConfig::default();
    assert_eq!((cfg.delta(), cfg.sigma()), (0.1, 0.9));
    assert_eq!((cfg.theta(), cfg.gamma(), cfg.rho()), (0.5, 0.66, 5.0));
    assert_eq!(cfg.max_evaluations(), 100);

    let (alpha, trace, evaluations) = run_quadratic(2.0);
    assert!((alpha - 1.0).abs() <= 4.0 * f64::EPSILON);
    assert_eq!(trace, vec![2.0, 1.0]);
    assert_eq!(evaluations, 2);

    let (alpha, trace, evaluations) = run_quadratic(0.01);
    assert!((alpha - 0.25).abs() <= 4.0 * f64::EPSILON);
    assert_eq!(trace, vec![0.01, 0.05, 0.25]);
    assert_eq!(evaluations, 3);
}

#[test]
fn t2_uses_the_positive_history_allowance() {
    // The accepted objective history is |f0|=1, f1=0. With Delta=0.7,
    // Q0=C0=1, Q1=1.7 and C1=7/17. The trial is T2-only.
    let epsilon_k = 1e-6 * (7.0 / 17.0);
    let cfg = HagerZhangConfig::default().with_max_evaluations(1).unwrap();
    let accepted = scalar_search_hager_zhang(|_| 2e-7, |_| 0.0, 0.0, -1.0, 1.0, epsilon_k, &cfg);
    assert_eq!(accepted.reason, HagerZhangReason::T2);
    assert_eq!(accepted.evaluations, 1);

    // Replacing epsilon*C1 by epsilon*|f1| would give zero and reject this
    // only allowed trial before the evaluation budget is exhausted.
    let rejected = scalar_search_hager_zhang(|_| 2e-7, |_| 0.0, 0.0, -1.0, 1.0, 0.0, &cfg);
    assert_eq!(rejected.reason, HagerZhangReason::EvaluationBudget);
    assert_eq!(rejected.evaluations, 1);
}

#[test]
fn approximate_wolfe_accepts_when_rounding_erases_decrease() {
    let scale = 2.0_f64.powi(-30);
    let phi = |a: f64| 1.0 + (scale * (1.0 - 2.0 * a)).powi(2);
    let dphi = |a: f64| -4.0 * scale * scale * (1.0 - 2.0 * a);
    let phi0 = phi(0.0);
    let report = scalar_search_hager_zhang(
        phi,
        dphi,
        phi0,
        dphi(0.0),
        0.5,
        1e-6,
        &HagerZhangConfig::default(),
    );
    assert_eq!(phi0, 1.0);
    assert_eq!(report.reason, HagerZhangReason::T2);
    assert_eq!(report.point.unwrap().alpha, 0.5);
}

#[test]
fn invalid_starts_and_nonfinite_trials_have_typed_terminations() {
    let cfg = HagerZhangConfig::default();
    let non_descent = scalar_search_hager_zhang(|_| 0.0, |_| 1.0, 0.0, 1.0, 1.0, 0.0, &cfg);
    assert_eq!(non_descent.reason, HagerZhangReason::NonDescent);
    assert_eq!(non_descent.evaluations, 0);

    let nonfinite = scalar_search_hager_zhang(|_| f64::NAN, |_| -1.0, 0.0, -1.0, 1.0, 0.0, &cfg);
    assert_eq!(nonfinite.reason, HagerZhangReason::NonFiniteValue);
    assert_eq!(nonfinite.evaluations, 1);
}

#[test]
fn more_thuente_test_functions_have_accepted_hager_zhang_steps() {
    let cfg = HagerZhangConfig::default();
    for name in ["mt1", "mt2", "mt3", "mt4", "mt5", "mt6"] {
        let (phi0, dphi0) = common::eval(name, &[], 0.0);
        assert!(dphi0 < 0.0, "{name} must start in a descent direction");
        let epsilon_k = 1e-6 * phi0.abs();
        let mut phi_steps = Vec::new();
        let mut dphi_steps = Vec::new();
        let report = scalar_search_hager_zhang(
            |alpha| {
                phi_steps.push(alpha);
                common::phi_of(name, &[], alpha)
            },
            |alpha| {
                dphi_steps.push(alpha);
                common::dphi_of(name, &[], alpha)
            },
            phi0,
            dphi0,
            1.0,
            epsilon_k,
            &cfg,
        );
        assert!(
            matches!(report.reason, HagerZhangReason::T1 | HagerZhangReason::T2),
            "{name}: expected an accepted Wolfe point, got {:?} after {} evaluations",
            report.reason,
            report.evaluations,
        );
        let point = report.point.expect("an accepted Hager–Zhang point");
        let decrease = point.phi - phi0;
        let t1 = decrease <= cfg.delta() * point.alpha * dphi0 && point.dphi >= cfg.sigma() * dphi0;
        let t2 = cfg.sigma() * dphi0 <= point.dphi
            && point.dphi <= (2.0 * cfg.delta() - 1.0) * dphi0
            && point.phi <= phi0 + epsilon_k;
        let accepted = match report.reason {
            HagerZhangReason::T1 => t1,
            HagerZhangReason::T2 => t2,
            _ => false,
        };
        assert!(
            accepted,
            "{name}: returned point does not satisfy its acceptance test"
        );
        assert_eq!(
            phi_steps, dphi_steps,
            "{name}: φ and φ' trial traces differ"
        );
        assert_eq!(
            report.evaluations,
            phi_steps.len(),
            "{name}: trial count differs"
        );
    }
}
