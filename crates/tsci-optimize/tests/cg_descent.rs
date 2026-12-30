use tsci_optimize::cg_descent::{
    CgDescentConfig, CgDescentLineSearchFailure, CgDescentMode, CgDescentTermination,
};
use tsci_optimize::linesearch::{HagerZhangConfig, HagerZhangReason};

fn quadratic<V>(_: &mut (), x: &V, g: &mut V) -> f64
where
    V: AsRef<[f64]> + AsMut<[f64]>,
{
    let displacement = x.as_ref()[0] - 3.0;
    g.as_mut()[0] = displacement;
    0.5 * displacement.powi(2)
}

#[test]
fn the_new_optimizer_is_separate_and_dispatches_from_its_own_config() {
    let cfg = CgDescentConfig::default();
    assert_eq!(cfg.mode(), CgDescentMode::V2);

    let report = tsci_optimize::minimize(quadratic, vec![0.0], &cfg, &mut ());
    assert_eq!(report.termination, CgDescentTermination::GradientTolerance);
    assert!((report.x[0] - 3.0).abs() <= 1e-8);
    assert!(report.iterations > 0);
    assert!(report.line_search_evaluations >= report.iterations);
}

#[test]
fn explicit_v3_switches_permanently_to_v2() {
    let cfg = CgDescentConfig::default()
        .with_mode(CgDescentMode::V3)
        .with_switch_tolerance(1.0)
        .unwrap()
        .with_gradient_tolerances(1e-12, 0.0)
        .unwrap();
    let quadratic_2d = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
        g[0] = x[0] - 1.0;
        g[1] = 4.0 * (x[1] + 2.0);
        0.5 * (x[0] - 1.0).powi(2) + 2.0 * (x[1] + 2.0).powi(2)
    };
    let report = tsci_optimize::cg_descent::minimize(quadratic_2d, vec![0.0, 0.0], &cfg, &mut ());
    assert_eq!(report.termination, CgDescentTermination::GradientTolerance);
    assert!(report.iterations > 1);
    assert!((report.x[0] - 1.0).abs() <= 1e-8);
    assert!((report.x[1] + 2.0).abs() <= 1e-8);
    assert!(report.used_v2_after_switch);
}

#[test]
fn rosenbrock_reaches_the_stationary_point_with_analytic_gradients() {
    let rosenbrock = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
        let (a, b) = (x[0], x[1]);
        g[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
        g[1] = 200.0 * (b - a * a);
        (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
    };
    let cfg = CgDescentConfig::default()
        .with_max_iterations(2_000)
        .unwrap();
    let report = tsci_optimize::cg_descent::minimize(rosenbrock, vec![-1.2, 1.0], &cfg, &mut ());
    assert_eq!(report.termination, CgDescentTermination::GradientTolerance);
    assert!((report.x[0] - 1.0).abs() < 1e-5);
    assert!((report.x[1] - 1.0).abs() < 1e-5);
}

#[test]
fn failed_search_keeps_the_last_accepted_iterate_and_counts_the_probe() {
    let line = HagerZhangConfig::default().with_max_evaluations(1).unwrap();
    let cfg = CgDescentConfig::default()
        .with_line_search(line)
        .with_initial_step(Some(1.0))
        .unwrap();
    let inconsistent_linear = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
        g[0] = 1.0;
        if x[0] == 0.0 {
            0.0
        } else {
            1.0
        }
    };
    let report = tsci_optimize::cg_descent::minimize(inconsistent_linear, vec![0.0], &cfg, &mut ());
    assert_eq!(
        report.termination,
        CgDescentTermination::LineSearchFailed {
            failure: CgDescentLineSearchFailure::HagerZhang(HagerZhangReason::EvaluationBudget),
            evaluations: 1,
        }
    );
    assert_eq!(report.x, vec![0.0]);
    assert_eq!(report.f, 0.0);
    assert_eq!(report.iterations, 0);
    assert_eq!(report.evaluations, 2);
    assert_eq!(report.line_search_evaluations, 1);
}
