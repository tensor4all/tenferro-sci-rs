use super::*;

#[test]
fn objective_history_matches_the_c_and_q_recursions() {
    let cfg = CgDescentConfig::default();
    let mut state = CgDescentState::new(&cfg, &mut (), vec![0.0]);

    assert!(state.update_history(&cfg, 1.0));
    assert_eq!(state.history_q, 1.0);
    assert_eq!(state.history_c, 1.0);

    assert!(state.update_history(&cfg, 0.0));
    assert!((state.history_q - 17.0 / 10.0).abs() < 2.0 * f64::EPSILON);
    assert!((state.history_c - 7.0 / 17.0).abs() < 2.0 * f64::EPSILON);

    // The objective history uses |f|, so the negative second nonzero value is significant.
    assert!(state.update_history(&cfg, -0.25));
    assert!((state.history_q - 219.0 / 100.0).abs() < 2.0 * f64::EPSILON);
    assert!((state.history_c - 74.0 / 219.0).abs() < 2.0 * f64::EPSILON);
}

#[test]
fn nonfinite_initial_data_has_a_typed_termination() {
    let cfg = CgDescentConfig::default();
    let mut state = CgDescentState::new(&cfg, &mut (), vec![0.0]);
    let CgDescentStep::Evaluate { x } = state.ask() else {
        panic!("the finite starting point must be evaluated");
    };
    state.tell(&cfg, &mut (), f64::NAN, &vec![x[0]]);
    assert_eq!(
        state.report().termination,
        CgDescentTermination::NonFiniteInitialValue
    );

    let mut state = CgDescentState::new(&cfg, &mut (), vec![0.0]);
    state.tell(&cfg, &mut (), 0.0, &vec![f64::NAN]);
    assert_eq!(
        state.report().termination,
        CgDescentTermination::NonFiniteInitialValue
    );

    let state = CgDescentState::new(&cfg, &mut (), vec![f64::INFINITY]);
    assert_eq!(
        state.report().termination,
        CgDescentTermination::NonFiniteInitialValue
    );
}

#[test]
fn i0_and_quadstep_use_the_paper_initial_guesses() {
    let cfg = CgDescentConfig::default();
    let mut state = CgDescentState::new(&cfg, &mut (), vec![3.0, 4.0]);
    state.f = 9.0;
    state.grad = vec![6.0, 8.0];
    assert!((state.i0_initial_step(&cfg, &mut ()).unwrap() - 0.005).abs() <= f64::EPSILON);

    state.x = vec![0.0, 0.0];
    state.grad = vec![3.0, 4.0];
    assert!((state.i0_initial_step(&cfg, &mut ()).unwrap() - 0.0036).abs() <= f64::EPSILON);
    state.f = 0.0;
    assert_eq!(state.i0_initial_step(&cfg, &mut ()).unwrap(), 1.0);

    state.f = 1.0;
    state.grad = vec![-2.0];
    state.direction = vec![1.0];
    let alpha = state
        .quad_initial(&cfg, &mut (), 0.1, 0.81)
        .unwrap()
        .unwrap();
    assert!((alpha - 1.0).abs() <= 1e-14);
    assert_eq!(state.quad_initial(&cfg, &mut (), 0.1, 1.1).unwrap(), None);
    assert_eq!(state.quad_initial(&cfg, &mut (), 0.1, 0.79).unwrap(), None);
}

#[test]
fn rejected_trials_leave_the_objective_history_unchanged() {
    let cfg = CgDescentConfig::default()
        .with_initial_step(Some(0.1))
        .unwrap();
    let mut state = CgDescentState::new(&cfg, &mut (), vec![0.0]);
    state.tell(&cfg, &mut (), 1.0, &vec![-1.0]);
    let history = (state.history_q, state.history_c);

    state.tell(&cfg, &mut (), 1.5, &vec![-1.0]);
    assert_eq!((state.history_q, state.history_c), history);
    assert!(matches!(state.ask(), CgDescentStep::Evaluate { .. }));
}

#[test]
fn i0_override_and_rejected_i1_probe_select_the_expected_trials() {
    let cfg = CgDescentConfig::default()
        .with_initial_step(Some(0.25))
        .unwrap();
    let mut state = CgDescentState::new(&cfg, &mut (), vec![0.0]);
    state.tell(&cfg, &mut (), 1.0, &vec![-1.0]);
    let CgDescentStep::Evaluate { x } = state.ask() else {
        panic!("I0 must request its configured first trial");
    };
    assert_eq!(x, &vec![0.25]);

    let cfg = CgDescentConfig::default()
        .with_initial_step(Some(0.1))
        .unwrap();
    let mut state = CgDescentState::new(&cfg, &mut (), vec![0.0]);
    state.tell(&cfg, &mut (), 1.0, &vec![-1.0]);
    state.tell(&cfg, &mut (), 0.9, &vec![-0.5]);
    let CgDescentStep::Evaluate { x } = state.ask() else {
        panic!("I1 must request its quadratic probe after the first accepted step");
    };
    assert_eq!(x[0], 0.1 + cfg.psi1 * 0.1);
    let direction = state.direction[0];

    state.tell(&cfg, &mut (), 1.1, &vec![-0.4]);
    let CgDescentStep::Evaluate { x } = state.ask() else {
        panic!("I2 must request a line-search trial after I1 is rejected");
    };
    assert_eq!(x, &vec![0.1 + 0.2 * direction]);
    assert!(matches!(state.phase, Phase::Hager { .. }));
}

#[test]
fn accepted_i1_probe_precedes_an_overflowing_quad_step_in_v2_and_v3() {
    for (mode, probe_f) in [(CgDescentMode::V2, 1.0), (CgDescentMode::V3, 1.0 - 2e-11)] {
        let cfg = CgDescentConfig::default()
            .with_mode(mode)
            .with_gradient_tolerances(0.0, 0.0)
            .unwrap();
        let mut ctx = ();
        let mut state = CgDescentState::new(&cfg, &mut ctx, vec![0.0]);
        let r = 1e-160;
        state.f = 1.0;
        state.history_c = 1.0;
        state.grad = vec![-1e75];
        state.direction = vec![1e75];
        state.previous_alpha = Some(1e-159);
        let trial_grad = vec![-8.5e74];
        state.grad_trial.clone_from(&trial_grad);

        assert!(matches!(
            state.quad_initial(&cfg, &mut ctx, r, probe_f),
            Err(HagerZhangReason::NonFiniteArithmetic)
        ));
        state.tell_probe(&cfg, &mut ctx, r, probe_f, &trial_grad, true);

        assert_eq!(state.iterations, 1, "{mode:?} did not accept its I1 probe");
        assert_eq!(state.f, probe_f, "{mode:?} did not keep the accepted value");
        assert!(matches!(state.phase, Phase::Probe { .. }));
        if mode == CgDescentMode::V3 {
            assert!(
                state.approximate_mode,
                "V3 should switch after this tiny decrease"
            );
        }
    }
}

fn accept_test_point(
    state: &mut CgDescentState<Vec<f64>>,
    cfg: &CgDescentConfig,
    ctx: &mut (),
    phi: f64,
    gradient: f64,
) {
    state.grad_trial = vec![gradient];
    let point = Point {
        alpha: 0.1,
        phi,
        dphi: state.grad_trial.dot(ctx, &state.direction),
    };
    state.accept(cfg, ctx, point);
}

fn t2_only_trial_policy(state: &CgDescentState<Vec<f64>>, cfg: &CgDescentConfig, ctx: &mut ()) {
    let dphi0 = state.grad.dot(ctx, &state.direction);
    let seed = Point {
        alpha: 1.0,
        phi: state.f + 2e-7,
        dphi: 0.85 * dphi0,
    };
    assert!(seed.phi > state.f + cfg.line_search.delta() * seed.alpha * dphi0);
    assert!(seed.phi <= state.f + cfg.epsilon * state.history_c);
    assert!(seed.dphi >= cfg.line_search.sigma() * dphi0);
    assert!(seed.dphi <= (2.0 * cfg.line_search.delta() - 1.0) * dphi0);
    assert!(!strong_wolfe(&cfg.line_search, state.f, dphi0, seed).unwrap());

    let (_, step) = HagerZhang::start_seeded(
        &cfg.line_search,
        state.f,
        dphi0,
        2.0,
        cfg.epsilon * state.history_c,
        seed,
    );
    let HagerZhangStep::Done(done) = step else {
        panic!("the seeded T2-only trial must be evaluated before the next point");
    };
    assert_eq!(done.reason, HagerZhangReason::T2);
    assert_eq!(done.evaluations, 1);
}

#[test]
fn v3_uses_pre_step_history_and_keeps_v2_after_the_t2_only_switch() {
    let cfg = CgDescentConfig::default()
        .with_mode(CgDescentMode::V3)
        .with_switch_tolerance(1e-3)
        .unwrap()
        .with_quad_step(false)
        .with_gradient_tolerances(0.0, 0.0)
        .unwrap();
    let mut ctx = ();
    let mut state = CgDescentState::new(&cfg, &mut ctx, vec![0.0]);
    state.tell_initial(&cfg, &mut ctx, 1.0, &vec![-1.0]);
    assert_eq!(state.history_c, 1.0);

    accept_test_point(&mut state, &cfg, &mut ctx, 0.8, -0.8);
    assert!(!state.approximate_mode);
    assert!(matches!(state.phase, Phase::Wolfe { .. }));
    assert!((state.history_c - 0.8823529411764706).abs() < 2.0 * f64::EPSILON);
    t2_only_trial_policy(&state, &cfg, &mut ctx);

    accept_test_point(&mut state, &cfg, &mut ctx, 0.79914, -0.6);
    assert!(state.approximate_mode);
    assert!(state.used_v2_after_switch);
    assert!(matches!(state.phase, Phase::Hager { .. }));
    assert!((state.history_c - 0.84435).abs() < 2e-5);
    assert!((0.79914_f64 - 0.8).abs() > cfg.switch_tolerance() * state.history_c);
    t2_only_trial_policy(&state, &cfg, &mut ctx);

    let post_switch_threshold = cfg.switch_tolerance() * state.history_c;
    assert!((0.79914_f64 - 0.7).abs() > post_switch_threshold);
    accept_test_point(&mut state, &cfg, &mut ctx, 0.7, -0.4);
    assert!(state.approximate_mode);
    assert!(matches!(state.phase, Phase::Hager { .. }));
}
