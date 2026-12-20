use tsci_optimize::root_scalar::{
    fixed_point, FixedPointConfig, FixedPointMethod, FixedPointReport, FixedPointState,
    FixedPointStep, RootTermination,
};

fn run_both(
    x0: f64,
    maxiter: usize,
    callback: impl Fn(f64) -> f64,
) -> (FixedPointReport, Vec<f64>) {
    let config = FixedPointConfig::new(FixedPointMethod::Del2, 1e-10, maxiter)
        .unwrap()
        .with_del2_fallback();
    let mut closure_history = Vec::new();
    let report = fixed_point(
        |x| {
            assert!(x.is_finite());
            closure_history.push(x);
            callback(x)
        },
        x0,
        &config,
    )
    .unwrap();
    let mut state = FixedPointState::new(x0, &config).unwrap();
    let mut history = Vec::new();
    let mut step = state.ask();
    while let FixedPointStep::Evaluate { x } = step {
        assert!(x.is_finite());
        history.push(x);
        step = state.tell(&config, callback(x)).unwrap();
    }
    assert_eq!(step, FixedPointStep::Done(report));
    assert_eq!(history, closure_history);
    assert_eq!(report.function_calls, history.len());
    assert!(report.iterations <= maxiter);
    (report, history)
}

#[test]
fn del2_recovers_from_negative_sqrt_trials() {
    for x0 in [0.001_f64, 1e-200] {
        let (report, history) = run_both(x0, 500, f64::sqrt);
        assert_eq!(report.termination, RootTermination::Converged);
        assert!((report.root - 1.0).abs() <= 1e-8);
        assert_eq!(history[..2], [x0, x0.sqrt()]);
        assert!(history[2] < 0.0);
        assert_eq!(history[3], x0.sqrt().sqrt());
    }
}

#[test]
fn rejection_commits_one_iteration_even_at_the_limit() {
    let (report, history) = run_both(0.001, 1, f64::sqrt);
    assert_eq!(report.termination, RootTermination::MaxIter);
    assert_eq!(report.root, 0.001_f64.sqrt().sqrt());
    assert_eq!(report.iterations, 1);
    assert_eq!(history.len(), 3);
    assert!(history[2] < 0.0);
}

#[test]
fn rejected_trial_does_not_mistake_a_plain_two_cycle_for_convergence() {
    let (report, history) = run_both(0.0, 2, |x| if x == 0.5 { f64::NAN } else { 1.0 - x });
    assert_eq!(report.termination, RootTermination::MaxIter);
    assert_eq!(report.iterations, 2);
    assert_eq!(history, [0.0, 1.0, 0.5, 0.0, 1.0, 0.5]);
}

#[test]
fn successful_trial_value_is_reused() {
    let (report, history) = run_both(0.0, 10, |x| 1.0 + x / 2.0);
    assert_eq!(report.termination, RootTermination::Converged);
    assert_eq!(report.root, 2.0);
    assert_eq!(report.iterations, 2);
    assert_eq!(history, [0.0, 1.0, 2.0, 2.0]);
}

#[test]
fn nonfinite_plain_evaluation_still_terminates() {
    let (report, history) = run_both(1.0, 10, |x| if x == 1.0 { 2.0 } else { f64::NAN });
    assert_eq!(report.termination, RootTermination::NonFiniteValue);
    assert_eq!(report.root, 1.0);
    assert_eq!(report.iterations, 0);
    assert_eq!(history, [1.0, 2.0]);
}

#[test]
fn nonfinite_extrapolation_is_never_requested() {
    let (report, history) = run_both(-1e308, 10, |x| if x == -1e308 { 1e308 } else { 0.0 });
    assert_eq!(report.termination, RootTermination::NonFiniteValue);
    assert_eq!(report.root, -1e308);
    assert_eq!(report.iterations, 0);
    assert_eq!(history, [-1e308, 1e308]);
}
