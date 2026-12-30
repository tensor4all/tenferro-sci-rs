use super::*;

fn drive<F, G>(
    phi0: f64,
    dphi0: f64,
    initial: f64,
    allowance: f64,
    mut phi: F,
    mut dphi: G,
) -> (HagerZhang, HagerZhangTermination)
where
    F: FnMut(f64) -> f64,
    G: FnMut(f64) -> f64,
{
    let cfg = HagerZhangConfig::default();
    let (mut search, mut step) = HagerZhang::start(&cfg, phi0, dphi0, initial, allowance);
    loop {
        match step {
            HagerZhangStep::Evaluate { alpha } => {
                step = search.tell(&cfg, phi(alpha), dphi(alpha));
            }
            HagerZhangStep::Done(done) => return (search, done),
        }
    }
}

fn run_trace<F, G>(
    cfg: &HagerZhangConfig,
    phi0: f64,
    dphi0: f64,
    initial: f64,
    allowance: f64,
    mut phi: F,
    mut dphi: G,
) -> (HagerZhang, HagerZhangTermination, Vec<f64>)
where
    F: FnMut(f64) -> f64,
    G: FnMut(f64) -> f64,
{
    let (mut search, mut step) = HagerZhang::start(cfg, phi0, dphi0, initial, allowance);
    let mut trials = Vec::new();
    loop {
        match step {
            HagerZhangStep::Evaluate { alpha } => {
                trials.push(alpha);
                step = search.tell(cfg, phi(alpha), dphi(alpha));
            }
            HagerZhangStep::Done(done) => return (search, done, trials),
        }
    }
}

#[test]
fn stored_brackets_obey_the_exact_invariant() {
    let cases = [0.01, 0.3, 1.5, 2.0, 3.0];
    for initial in cases {
        let (search, done) = drive(
            1.0,
            -2.0,
            initial,
            0.0,
            |alpha| (alpha - 1.0).powi(2),
            |alpha| 2.0 * (alpha - 1.0),
        );
        assert!(done.reason.is_converged());
        for (a, b) in search.bracket_snapshots.iter().copied() {
            assert!(0.0 <= a.alpha && a.alpha < b.alpha);
            assert!(a.phi <= search.threshold);
            assert!(a.dphi < 0.0);
            assert!(b.dphi >= 0.0);
        }
    }
}

#[test]
fn u3_budget_exhaustion_reports_the_last_trial() {
    let cfg = HagerZhangConfig::default().with_max_evaluations(3).unwrap();
    let (mut search, mut step) = HagerZhang::start(&cfg, 0.0, -1.0, 1.0, 0.0);
    let values = [(1.0, 1.0), (0.5, 0.5), (0.25, 0.25)];
    let mut trials = Vec::new();
    for (expected_alpha, value) in values {
        let HagerZhangStep::Evaluate { alpha } = step else {
            panic!("expected a trial")
        };
        assert_eq!(alpha, expected_alpha);
        trials.push(alpha);
        step = search.tell(&cfg, value, -1.0);
    }
    let HagerZhangStep::Done(done) = step else {
        panic!("expected the budget result")
    };
    assert_eq!(done.reason, HagerZhangReason::EvaluationBudget);
    assert_eq!(done.evaluations, 3);
    assert_eq!(done.point.unwrap().phi, 0.25);
    assert_eq!(trials, vec![1.0, 0.5, 0.25]);
    assert!(!search.u3_snapshots.is_empty());
    for (a, b) in search.u3_snapshots {
        assert!(a.alpha < b.alpha);
        assert!(a.phi <= search.threshold);
        assert!(a.dphi < 0.0);
        assert!(b.phi > search.threshold);
        assert!(b.dphi < 0.0);
    }
}

#[test]
fn u0_keeps_the_bracket_when_the_second_secant_hits_an_endpoint() {
    let cfg = HagerZhangConfig::default().with_max_evaluations(2).unwrap();
    let (search, done, trials) = run_trace(
        &cfg,
        0.0,
        -1.0,
        1.0,
        0.0,
        |_| 1.0,
        |alpha| if alpha == 1.0 { 1.0 } else { 0.5 },
    );
    assert_eq!(done.reason, HagerZhangReason::EvaluationBudget);
    assert_eq!(done.evaluations, 2);
    assert_eq!(trials, vec![1.0, 0.5]);
    assert_eq!(search.bracket_snapshots.last().unwrap().0.alpha, 0.0);
    assert_eq!(search.bracket_snapshots.last().unwrap().1.alpha, 0.5);
}

#[test]
fn u2_updates_the_left_endpoint_and_s3_s4_use_the_second_secant() {
    let cfg = HagerZhangConfig::new(0.1, 0.2, 0.5, 0.66, 5.0, 3).unwrap();
    let (search, done, trials) = run_trace(
        &cfg,
        0.0,
        -1.0,
        1.0,
        0.0,
        |alpha| if alpha == 0.5 { -0.01 } else { 1.0 },
        |alpha| {
            if alpha == 1.0 {
                1.0
            } else if alpha == 0.5 {
                -0.25
            } else {
                0.5
            }
        },
    );
    assert_eq!(done.reason, HagerZhangReason::EvaluationBudget);
    assert_eq!(done.evaluations, 3);
    assert_eq!(trials.len(), 3);
    assert_eq!(trials[0], 1.0);
    assert_eq!(trials[1], 0.5);
    assert!((trials[2] - 2.0 / 3.0).abs() <= 2.0 * f64::EPSILON);
    let bracket = search.bracket_snapshots.last().unwrap();
    assert_eq!(bracket.0.alpha, 0.5);
    assert!((bracket.1.alpha - 2.0 / 3.0).abs() <= 2.0 * f64::EPSILON);
}

#[test]
fn seeded_probe_is_counted_once_and_reused() {
    let cfg = HagerZhangConfig::default();
    let seed = Point {
        alpha: 0.25,
        phi: 0.99,
        dphi: -2.0,
    };
    let (mut search, mut step) = HagerZhang::start_seeded(&cfg, 1.0, -2.0, 0.25, 0.0, seed);
    assert_eq!(step, HagerZhangStep::Evaluate { alpha: 1.25 });
    step = search.tell(&cfg, 0.0625, 0.5);
    let HagerZhangStep::Done(done) = step else {
        panic!("expected a Wolfe step")
    };
    assert_eq!(done.reason, HagerZhangReason::T1);
    assert_eq!(done.evaluations, 2);
}

#[test]
fn unrepresentable_u3_midpoint_reports_stagnation() {
    let done = scalar_search_hager_zhang(
        |_| 1.0,
        |_| -1.0,
        0.0,
        -1.0,
        f64::from_bits(1),
        0.0,
        &HagerZhangConfig::default(),
    );
    assert_eq!(done.reason, HagerZhangReason::Stagnation);
    assert_eq!(done.evaluations, 1);
}

#[test]
fn double_secant_uses_l2_when_the_bracket_shrinks_too_little() {
    let cfg = HagerZhangConfig::default().with_max_evaluations(4).unwrap();
    let mut trials = Vec::new();
    let done = scalar_search_hager_zhang(
        |alpha| {
            trials.push(alpha);
            1.0
        },
        |alpha| {
            if alpha == 10.0 {
                0.1
            } else if alpha > 9.0 {
                0.05
            } else if alpha > 8.0 {
                0.025
            } else {
                -0.5
            }
        },
        0.0,
        -1.0,
        10.0,
        0.0,
        &cfg,
    );
    assert_eq!(done.reason, HagerZhangReason::EvaluationBudget);
    assert_eq!(done.evaluations, 4);
    assert_eq!(trials.len(), 4);
    assert_eq!(trials[0], 10.0);
    assert!((trials[1] - 100.0 / 11.0).abs() <= 2.0 * f64::EPSILON * 10.0);
    assert!((trials[2] - 90.0 / 11.0).abs() <= 2.0 * f64::EPSILON * 10.0);
    assert!((trials[3] - 45.0 / 11.0).abs() <= 2.0 * f64::EPSILON * 10.0);
}

#[test]
fn second_secant_outside_the_bracket_leaves_it_unchanged() {
    let cfg = HagerZhangConfig::default().with_max_evaluations(3).unwrap();
    let mut trials = Vec::new();
    let done = scalar_search_hager_zhang(
        |alpha| {
            trials.push(alpha);
            if alpha > 9.0 && alpha < 9.5 {
                -0.5
            } else {
                1.0
            }
        },
        |alpha| {
            if alpha == 10.0 {
                0.1
            } else if alpha > 9.9 {
                0.05
            } else {
                -1.1
            }
        },
        0.0,
        -1.0,
        10.0,
        0.0,
        &cfg,
    );
    assert_eq!(done.reason, HagerZhangReason::EvaluationBudget);
    assert_eq!(done.evaluations, 3);
    assert_eq!(trials.len(), 3);
    assert_eq!(trials[0], 10.0);
    assert!((trials[1] - 100.0 / 11.0).abs() <= 2.0 * f64::EPSILON * 10.0);
    assert!((trials[2] - 655.0 / 66.0).abs() <= 4.0 * f64::EPSILON * 10.0);
}
