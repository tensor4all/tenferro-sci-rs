use tsci_optimize::least_squares::{self, LeastSquaresStatus, Options as LmOptions};
use tsci_optimize::root::{self, Method, Options as RootOptions, Status};

fn assert_capped(calls: usize, reported: usize, max_nfev: usize) {
    assert!(
        calls <= max_nfev,
        "{calls} residual calls exceeded {max_nfev}"
    );
    assert_eq!(reported, calls, "reports the actual callback count");
}

#[test]
fn least_squares_finite_difference_honors_small_budgets() {
    for max_nfev in [1, 2, 3] {
        let calls = std::cell::Cell::new(0);
        let options = LmOptions {
            max_nfev: Some(max_nfev),
            ..LmOptions::default()
        };
        let report = least_squares::least_squares(
            |x: &[f64]| {
                calls.set(calls.get() + 1);
                vec![x[0] - 2.0]
            },
            &[0.0],
            &options,
        )
        .unwrap();

        assert_capped(calls.get(), report.function_evaluations, max_nfev);
        assert_eq!(report.nfev, if max_nfev == 3 { 2 } else { 1 });
        assert_eq!(report.fun, vec![report.x[0] - 2.0]);
        if max_nfev == 1 {
            assert_eq!(report.status, LeastSquaresStatus::MaxNfev);
            assert!(report.optimality.is_nan());
        } else if max_nfev == 2 {
            assert_eq!(report.status, LeastSquaresStatus::MaxNfev);
            assert!((report.optimality - 2.0).abs() < 1e-7);
        } else {
            assert!(report.status.is_success());
            assert!(report.fun[0].abs() < 1e-12);
        }
    }
}

#[test]
fn least_squares_analytic_and_legacy_paths_honor_budget() {
    for max_nfev in [1, 2, 3] {
        let calls = std::cell::Cell::new(0);
        let options = LmOptions {
            max_nfev: Some(max_nfev),
            ..LmOptions::default()
        };
        let report = least_squares::least_squares_with_jacobian(
            |x: &[f64]| {
                calls.set(calls.get() + 1);
                vec![x[0] - 2.0]
            },
            |_x: &[f64]| vec![1.0],
            &[0.0],
            &options,
        )
        .unwrap();
        assert_capped(calls.get(), report.function_evaluations, max_nfev);
        assert_eq!(report.nfev, calls.get());
        if max_nfev == 1 {
            assert_eq!(report.status, LeastSquaresStatus::MaxNfev);
            assert!((report.optimality - 2.0).abs() < 1e-12);
        } else {
            assert!(report.status.is_success());
            assert!(report.fun[0].abs() < 1e-12);
        }
    }

    for max_nfev in [1, 2, 3] {
        let calls = std::cell::Cell::new(0);
        let options = LmOptions {
            max_nfev: Some(max_nfev),
            ..LmOptions::default()
        };
        let report = least_squares::leastsq(
            |x: &[f64]| {
                calls.set(calls.get() + 1);
                vec![x[0] - 2.0]
            },
            &[0.0],
            &options,
        )
        .unwrap();
        assert_capped(calls.get(), report.function_evaluations, max_nfev);
        assert_eq!(report.nfev, calls.get());
        if max_nfev == 1 {
            assert_eq!(report.status, LeastSquaresStatus::MaxNfev);
            assert!(report.optimality.is_nan());
        } else if max_nfev == 2 {
            assert_eq!(report.status, LeastSquaresStatus::MaxNfev);
            assert!((report.optimality - 2.0).abs() < 1e-7);
        } else {
            assert!(report.status.is_success());
            assert!(report.fun[0].abs() < 1e-12);
        }
    }

    for max_nfev in [1, 2, 3] {
        let calls = std::cell::Cell::new(0);
        let options = LmOptions {
            max_nfev: Some(max_nfev),
            ..LmOptions::default()
        };
        let report = least_squares::leastsq_with_jacobian(
            |x: &[f64]| {
                calls.set(calls.get() + 1);
                vec![x[0] - 2.0]
            },
            |_x: &[f64]| vec![1.0],
            &[0.0],
            &options,
        )
        .unwrap();
        assert_capped(calls.get(), report.function_evaluations, max_nfev);
        assert_eq!(report.nfev, calls.get());
        if max_nfev == 1 {
            assert_eq!(report.status, LeastSquaresStatus::MaxNfev);
        } else {
            assert!(report.status.is_success());
            assert!(report.fun[0].abs() < 1e-12);
        }
    }
}

#[test]
fn hybrid_and_root_lm_budgets_include_wrapper_startup() {
    for max_nfev in [1, 2, 3] {
        let calls = std::cell::Cell::new(0);
        let options = RootOptions {
            max_nfev: Some(max_nfev),
            ..RootOptions::default()
        };
        let report = root::root(
            |x: &[f64]| {
                calls.set(calls.get() + 1);
                vec![x[0] * x[0] - 4.0]
            },
            &[1.0],
            Method::Hybrid,
            &options,
        )
        .unwrap();
        assert_capped(calls.get(), report.nfev, max_nfev);
        assert_eq!(report.function_evaluations, calls.get());
        assert_eq!(report.fun, vec![report.x[0] * report.x[0] - 4.0]);
        if max_nfev == 1 {
            assert_eq!(report.status, Status::MaxEvaluations);
        }
        assert_eq!(report.status, Status::MaxEvaluations);
    }

    for max_nfev in [1, 2, 3] {
        let calls = std::cell::Cell::new(0);
        let options = RootOptions {
            max_nfev: Some(max_nfev),
            ..RootOptions::default()
        };
        let report = root::root(
            |x: &[f64]| {
                calls.set(calls.get() + 1);
                vec![x[0] - 2.0]
            },
            &[0.0],
            Method::LevenbergMarquardt,
            &options,
        )
        .unwrap();
        assert_capped(calls.get(), report.nfev, max_nfev);
        assert_eq!(report.function_evaluations, calls.get());
        assert_eq!(report.fun, vec![report.x[0] - 2.0]);
        if max_nfev < 3 {
            assert_eq!(report.status, Status::LmMaxEvaluations);
        } else {
            assert!(report.success);
            assert!(report.fun[0].abs() < 1e-12);
        }
    }
}

#[test]
fn analytic_hybrid_budget_includes_fsolve_startup() {
    let calls = std::cell::Cell::new(0);
    let jac_calls = std::cell::Cell::new(0);
    let options = RootOptions {
        max_nfev: Some(1),
        ..RootOptions::default()
    };
    let report = root::fsolve_with_jacobian(
        |x: &[f64]| {
            calls.set(calls.get() + 1);
            vec![x[0] - 2.0]
        },
        |_x: &[f64]| {
            jac_calls.set(jac_calls.get() + 1);
            vec![1.0]
        },
        &[0.0],
        &options,
    )
    .unwrap();
    assert_capped(calls.get(), report.nfev, 1);
    assert_eq!(report.status, Status::MaxEvaluations);
    assert_eq!(report.njev, Some(1));
    assert_eq!(jac_calls.get(), 1);

    let calls = std::cell::Cell::new(0);
    let report = root::fsolve(
        |x: &[f64]| {
            calls.set(calls.get() + 1);
            vec![x[0] * x[0] - 4.0]
        },
        &[1.0],
        &options,
    )
    .unwrap();
    assert_capped(calls.get(), report.nfev, 1);
    assert_eq!(report.status, Status::MaxEvaluations);
}

#[test]
fn analytic_root_wrappers_honor_callback_budgets() {
    for (method, success_budget) in [(Method::Hybrid, 2), (Method::LevenbergMarquardt, 2)] {
        for max_nfev in [1, 2, 3] {
            let calls = std::cell::Cell::new(0);
            let jac_calls = std::cell::Cell::new(0);
            let options = RootOptions {
                max_nfev: Some(max_nfev),
                ..RootOptions::default()
            };
            let report = root::root_with_jacobian(
                |x: &[f64]| {
                    calls.set(calls.get() + 1);
                    vec![x[0] - 2.0]
                },
                |_x: &[f64]| {
                    jac_calls.set(jac_calls.get() + 1);
                    vec![1.0]
                },
                &[0.0],
                method,
                &options,
            )
            .unwrap();
            assert_capped(calls.get(), report.nfev, max_nfev);
            assert_eq!(report.function_evaluations, calls.get());
            assert!(jac_calls.get() <= 1);
            if max_nfev < success_budget {
                assert!(!report.success);
            } else {
                assert!(report.success);
                assert!(report.fun[0].abs() < 1e-12);
            }
        }
    }
}

#[test]
fn wrapper_budget_zero_is_rejected_before_callbacks_and_zero_residual_can_converge() {
    let calls = std::cell::Cell::new(0);
    let options = RootOptions {
        max_nfev: Some(0),
        ..RootOptions::default()
    };
    assert!(root::fsolve(
        |x: &[f64]| {
            calls.set(calls.get() + 1);
            vec![x[0]]
        },
        &[0.0],
        &options,
    )
    .is_err());
    assert_eq!(calls.get(), 0);

    let options = RootOptions {
        max_nfev: Some(1),
        ..RootOptions::default()
    };
    let report = root::fsolve(|x: &[f64]| vec![x[0]], &[0.0], &options).unwrap();
    assert_eq!(report.status, Status::Converged);
    assert_eq!(report.nfev, 1);
    assert_eq!(report.fun, vec![0.0]);
}

#[test]
fn linear_hybrid_solution_reached_with_last_budgeted_trial() {
    let calls = std::cell::Cell::new(0);
    let options = RootOptions {
        max_nfev: Some(3),
        ..RootOptions::default()
    };
    let report = root::fsolve(
        |x: &[f64]| {
            calls.set(calls.get() + 1);
            vec![x[0] - 2.0]
        },
        &[0.0],
        &options,
    )
    .unwrap();
    assert_capped(calls.get(), report.nfev, 3);
    assert_eq!(report.status, Status::Converged);
    assert!(report.fun[0].abs() < 1e-12);
}

#[test]
fn sufficient_explicit_budget_still_reaches_the_solution() {
    let calls = std::cell::Cell::new(0);
    let options = LmOptions {
        max_nfev: Some(100),
        ..LmOptions::default()
    };
    let report = least_squares::least_squares(
        |x: &[f64]| {
            calls.set(calls.get() + 1);
            vec![x[0] - 2.0]
        },
        &[0.0],
        &options,
    )
    .unwrap();
    assert_capped(calls.get(), report.function_evaluations, 100);
    assert!(report.status.is_success());
    assert!(report.fun[0].abs() < 1e-12);
}
