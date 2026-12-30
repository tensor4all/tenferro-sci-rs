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

    assert!(state.update_history(&cfg, 0.25));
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
}
