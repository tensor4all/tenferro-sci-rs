use tsci_optimize::root_scalar::{
    fixed_point, FixedPointConfig, FixedPointMethod, FixedPointState, FixedPointStep,
    RootTermination,
};

fn del2_config() -> FixedPointConfig {
    FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 10)
        .expect("test fixed-point config is valid")
}

fn assert_nonfinite_acceleration_report(report: tsci_optimize::root_scalar::FixedPointReport) {
    assert_eq!(report.root, -1e308);
    assert_eq!(report.iterations, 0);
    assert_eq!(report.function_calls, 2);
    assert_eq!(report.termination, RootTermination::NonFiniteValue);
}

#[test]
fn del2_ask_tell_stops_on_nonfinite_acceleration_without_requesting_it() {
    let config = del2_config();
    let mut state = FixedPointState::new(-1e308, &config).unwrap();

    assert!(matches!(
        state.ask(),
        FixedPointStep::Evaluate { x } if x == -1e308
    ));
    assert_eq!(
        state.tell(&config, 1e308).unwrap(),
        FixedPointStep::Evaluate { x: 1e308 }
    );

    let FixedPointStep::Done(report) = state.tell(&config, 0.0).unwrap() else {
        panic!("a non-finite accelerated point must terminate the state")
    };
    assert_nonfinite_acceleration_report(report);
    assert_eq!(state.ask(), FixedPointStep::Done(report));
}

#[test]
fn del2_closure_driver_keeps_callback_points_finite_on_acceleration_overflow() {
    let config = del2_config();
    let mut points = Vec::new();
    let report = fixed_point(
        |x| {
            assert!(x.is_finite(), "fixed-point callback received {x}");
            points.push(x);
            if x == -1e308 {
                1e308
            } else {
                0.0
            }
        },
        -1e308,
        &config,
    )
    .unwrap();

    assert_eq!(points, [-1e308, 1e308]);
    assert_nonfinite_acceleration_report(report);
}
