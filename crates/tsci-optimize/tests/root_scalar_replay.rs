//! Replay SciPy 1.16.3 scalar-root requests through the public ask/tell API.

use std::collections::BTreeMap;

use tsci_optimize::root_scalar::{
    bisect, brenth, brentq, fixed_point, halley, newton, ridder, root_scalar, secant, toms748,
    EvaluationKind, EvaluationValue, FixedPointConfig, FixedPointMethod, FixedPointStep, RootInput,
    RootMethod, RootScalarConfig, RootScalarState, RootStep, RootTermination,
};

fn csv(input: &str) -> Vec<BTreeMap<String, String>> {
    let mut lines = input
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'));
    let headers: Vec<_> = lines
        .next()
        .expect("fixture has a header")
        .split(',')
        .collect();
    lines
        .map(|line| {
            let values: Vec<_> = line.split(',').collect();
            assert_eq!(values.len(), headers.len(), "bad fixture row: {line}");
            headers
                .iter()
                .copied()
                .zip(values.iter().copied())
                .map(|(key, value)| (key.to_owned(), value.to_owned()))
                .collect()
        })
        .collect()
}

fn number(row: &BTreeMap<String, String>, key: &str) -> f64 {
    row[key]
        .parse()
        .unwrap_or_else(|_| panic!("{} is not a float: {:?}", key, row[key]))
}

fn optional_number(row: &BTreeMap<String, String>, key: &str) -> Option<f64> {
    (!row[key].is_empty()).then(|| number(row, key))
}

fn same_float(actual: f64, expected: f64, rtol: f64, context: &str) {
    let scale = actual.abs().max(expected.abs()).max(1.0);
    assert!(
        (actual - expected).abs() <= rtol * scale,
        "{context}: actual={actual:.17e}, expected={expected:.17e}, error={:.3e}, bound={:.3e}",
        (actual - expected).abs(),
        rtol * scale,
    );
}

fn root_method(name: &str) -> RootMethod {
    match name {
        "bisect" => RootMethod::Bisect,
        "brentq" => RootMethod::Brentq,
        "brenth" => RootMethod::Brenth,
        "ridder" => RootMethod::Ridder,
        "toms748" => RootMethod::Toms748,
        "newton" => RootMethod::Newton,
        "secant" => RootMethod::Secant,
        "halley" => RootMethod::Halley,
        other => panic!("unknown fixture method {other}"),
    }
}

fn request_value(row: &BTreeMap<String, String>) -> (EvaluationKind, EvaluationValue) {
    match row["kind"].as_str() {
        "function" => (
            EvaluationKind::Function,
            EvaluationValue::Scalar(number(row, "f")),
        ),
        "derivative" => (
            EvaluationKind::Derivative,
            EvaluationValue::Scalar(number(row, "fprime")),
        ),
        "second_derivative" => (
            EvaluationKind::SecondDerivative,
            EvaluationValue::Scalar(number(row, "fprime2")),
        ),
        other => panic!("unknown request kind {other}"),
    }
}

#[test]
fn root_state_replays_scipy_aps_and_scalar_newton_requests() {
    let runs = csv(include_str!("data/root_scalar/runs.csv"));
    let all_requests = csv(include_str!("data/root_scalar/requests.csv"));
    // TOMS 748 requests where the state repeats its previous point while SciPy's recorded
    // point moved: the inverse-interpolation endpoint that rounds onto the bracket boundary.
    let mut toms_boundary_repeats = Vec::new();

    for run in &runs {
        let method_name = run["method"]
            .strip_prefix("root_scalar/")
            .unwrap_or(&run["method"]);
        let method = root_method(method_name);
        let input = match method {
            RootMethod::Bisect
            | RootMethod::Brentq
            | RootMethod::Brenth
            | RootMethod::Ridder
            | RootMethod::Toms748 => {
                RootInput::Bracket(number(run, "a_or_x0"), number(run, "b_or_x1"))
            }
            RootMethod::Newton | RootMethod::Secant | RootMethod::Halley => RootInput::Initial {
                x0: number(run, "a_or_x0"),
                x1: optional_number(run, "b_or_x1"),
            },
        };
        let mut config = RootScalarConfig::new(method, input)
            .with_maxiter(optional_number(run, "maxiter").map_or(100, |value| value as usize));
        if let Some(xtol) = optional_number(run, "xtol") {
            config = config.with_xtol(xtol);
        }
        if let Some(rtol) = optional_number(run, "rtol") {
            config = config.with_rtol(rtol);
        }
        let mut state = RootScalarState::new(&config).expect("SciPy fixture config is valid");
        let mut requests: Vec<_> = all_requests
            .iter()
            .filter(|request| request["id"] == run["id"])
            .collect();
        requests.sort_by_key(|request| request["seq"].parse::<usize>().unwrap());

        let mut next = 0;
        let mut previous_request_x = None;
        let mut previous_expected_x = None;
        loop {
            match state.ask() {
                RootStep::Evaluate(request) => {
                    let expected = requests.get(next).unwrap_or_else(|| {
                        panic!("{} requested an extra point at {}", run["id"], request.x)
                    });
                    let (kind, value) = request_value(expected);
                    assert_eq!(request.kind, kind, "{} request {next}", run["id"]);
                    if method == RootMethod::Toms748
                        && previous_request_x == Some(request.x)
                        && previous_expected_x != Some(number(expected, "x"))
                    {
                        toms_boundary_repeats.push(format!("{} request {next}", run["id"]));
                    }
                    same_float(
                        request.x,
                        number(expected, "x"),
                        1e-12,
                        &format!("{} request {next}", run["id"]),
                    );
                    state
                        .tell(&config, value)
                        .expect("a matching ask/tell value is valid");
                    previous_request_x = Some(request.x);
                    previous_expected_x = Some(number(expected, "x"));
                    next += 1;
                }
                RootStep::Done(report) => {
                    assert_eq!(
                        next,
                        requests.len(),
                        "{} left SciPy requests unused",
                        run["id"]
                    );
                    assert_eq!(
                        report.termination,
                        RootTermination::Converged,
                        "{}",
                        run["id"]
                    );
                    assert_eq!(
                        report.iterations,
                        run["iterations"].parse::<usize>().unwrap(),
                        "{}",
                        run["id"]
                    );
                    assert_eq!(
                        report.function_calls,
                        run["function_calls"].parse::<usize>().unwrap(),
                        "{}",
                        run["id"]
                    );
                    same_float(
                        report.root,
                        number(run, "root"),
                        1e-12,
                        &format!("{} root", run["id"]),
                    );
                    break;
                }
            }
        }
    }
    assert!(
        !toms_boundary_repeats.is_empty(),
        "no TOMS 748 replay exercised a repeated boundary evaluation"
    );
}

#[test]
fn aps_root_matches_two_precision_mpmath_reference() {
    let true_root: f64 = csv(include_str!("data/root_scalar/mathematical_roots.csv"))[0]
        ["root_decimal"]
        .parse()
        .expect("mpmath decimal is a float");
    for run in csv(include_str!("data/root_scalar/runs.csv"))
        .into_iter()
        .filter(|run| run["source_case"] == "aps.01.00")
    {
        same_float(
            number(&run, "root"),
            true_root,
            2e-14,
            &format!("{} mathematical root", run["id"]),
        );
    }
}

#[test]
fn fixed_point_state_replays_scipy_calls() {
    let runs = csv(include_str!("data/root_scalar/fixed_point_runs.csv"));
    let all_requests = csv(include_str!("data/root_scalar/fixed_point_requests.csv"));
    for run in &runs {
        let method = match run["method"].as_str() {
            "del2" => FixedPointMethod::Del2,
            "iteration" => FixedPointMethod::Iteration,
            other => panic!("unknown fixed-point method {other}"),
        };
        let config =
            FixedPointConfig::new(method, number(run, "xtol"), run["maxiter"].parse().unwrap())
                .expect("SciPy fixed-point config is valid");
        let mut state =
            tsci_optimize::root_scalar::FixedPointState::new(number(run, "x0"), &config)
                .expect("SciPy fixed-point start is finite");
        let mut requests: Vec<_> = all_requests
            .iter()
            .filter(|request| request["id"] == run["id"])
            .collect();
        requests.sort_by_key(|request| request["seq"].parse::<usize>().unwrap());
        let mut next = 0;
        loop {
            match state.ask() {
                FixedPointStep::Evaluate { x } => {
                    let expected = requests
                        .get(next)
                        .unwrap_or_else(|| panic!("{} requested extra x={x}", run["id"]));
                    same_float(
                        x,
                        number(expected, "x"),
                        1e-12,
                        &format!("{} request {next}", run["id"]),
                    );
                    state
                        .tell(&config, number(expected, "g_x"))
                        .expect("fixed-point tell is valid");
                    next += 1;
                }
                FixedPointStep::Done(report) => {
                    assert_eq!(
                        next,
                        requests.len(),
                        "{} left SciPy requests unused",
                        run["id"]
                    );
                    assert_eq!(
                        report.function_calls,
                        run["function_calls"].parse::<usize>().unwrap()
                    );
                    let expected_iterations = match method {
                        FixedPointMethod::Del2 => requests.len() / 2,
                        FixedPointMethod::Iteration => requests.len(),
                    };
                    assert_eq!(report.iterations, expected_iterations);
                    assert_eq!(report.termination, RootTermination::Converged);
                    same_float(
                        report.root,
                        number(run, "root"),
                        1e-12,
                        &format!("{} root", run["id"]),
                    );
                    break;
                }
            }
        }
    }
}

#[test]
fn closure_drivers_cover_each_scipy_entry_point() {
    let truth: f64 = csv(include_str!("data/root_scalar/mathematical_roots.csv"))[0]
        ["root_decimal"]
        .parse()
        .unwrap();
    let f = |x: f64| x.sin() - x / 2.0;
    let mut df = |x: f64| x.cos() - 0.5;
    let mut ddf = |x: f64| -x.sin();
    let brack = (1.5, 2.0);
    let xtol = 4.0 * f64::EPSILON;

    let bisect_cfg =
        RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(brack.0, brack.1))
            .with_xtol(xtol);
    let report = bisect(f, &bisect_cfg).unwrap();
    same_float(report.root, truth, 2e-14, "bisect");

    let brentq_cfg =
        RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(brack.0, brack.1))
            .with_xtol(xtol);
    same_float(brentq(f, &brentq_cfg).unwrap().root, truth, 2e-14, "brentq");
    let brenth_cfg =
        RootScalarConfig::new(RootMethod::Brenth, RootInput::Bracket(brack.0, brack.1))
            .with_xtol(xtol);
    same_float(brenth(f, &brenth_cfg).unwrap().root, truth, 2e-14, "brenth");
    let ridder_cfg =
        RootScalarConfig::new(RootMethod::Ridder, RootInput::Bracket(brack.0, brack.1))
            .with_xtol(xtol);
    same_float(ridder(f, &ridder_cfg).unwrap().root, truth, 2e-14, "ridder");
    let toms_cfg = RootScalarConfig::new(RootMethod::Toms748, RootInput::Bracket(brack.0, brack.1))
        .with_xtol(xtol);
    same_float(toms748(f, &toms_cfg).unwrap().root, truth, 2e-14, "toms748");

    let newton_cfg =
        RootScalarConfig::new(RootMethod::Newton, RootInput::Initial { x0: 2.0, x1: None })
            .with_xtol(xtol);
    same_float(
        newton(f, &newton_cfg, Some(&mut df), None).unwrap().root,
        truth,
        2e-14,
        "newton",
    );
    let secant_cfg = RootScalarConfig::new(
        RootMethod::Secant,
        RootInput::Initial {
            x0: 2.0,
            x1: Some(1.5),
        },
    )
    .with_xtol(xtol);
    same_float(secant(f, &secant_cfg).unwrap().root, truth, 2e-14, "secant");
    let halley_cfg =
        RootScalarConfig::new(RootMethod::Halley, RootInput::Initial { x0: 2.0, x1: None })
            .with_xtol(xtol);
    same_float(
        halley(f, &halley_cfg, &mut df, &mut ddf).unwrap().root,
        truth,
        2e-14,
        "halley",
    );

    let dispatch_cfg =
        RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(brack.0, brack.1))
            .with_xtol(xtol);
    same_float(
        root_scalar(f, &dispatch_cfg, None, None).unwrap().root,
        truth,
        2e-14,
        "root_scalar",
    );
}

#[test]
fn fixed_point_closure_driver_matches_both_methods() {
    for method in [FixedPointMethod::Del2, FixedPointMethod::Iteration] {
        let config = FixedPointConfig::new(method, 1e-8, 500).unwrap();
        let report = fixed_point(f64::sqrt, 1.05, &config).unwrap();
        same_float(report.root, 1.0, 1e-8, "fixed_point sqrt");
        assert_eq!(report.termination, RootTermination::Converged);
    }
}

#[test]
fn root_scalar_newton_uses_scipy_signed_forward_difference() {
    let config = RootScalarConfig::new(
        RootMethod::Newton,
        RootInput::Initial {
            x0: -1.0,
            x1: Some(-3.0),
        },
    );
    let mut points = Vec::new();
    let report = root_scalar(
        |x| {
            points.push(x);
            x + 2.0
        },
        &config,
        None,
        None,
    )
    .unwrap();

    assert_eq!(report.iterations, 1);
    assert_eq!(report.function_calls, 3);
    assert_eq!(points.len(), 4);
    assert_eq!(points[0], -1.0);
    assert_eq!(points[1], -1.0);
    let step = -f64::EPSILON.sqrt();
    assert_eq!(points[2], -1.0 + step);
    assert_eq!(points[3], -2.0);
    same_float(report.root, -2.0, f64::EPSILON, "finite-difference Newton");
}

#[test]
fn bracketed_solvers_preserve_endpoint_callback_counts() {
    let methods = [
        RootMethod::Bisect,
        RootMethod::Brentq,
        RootMethod::Brenth,
        RootMethod::Ridder,
        RootMethod::Toms748,
    ];

    for method in methods {
        for root in [0.0, 1.0] {
            let config = RootScalarConfig::new(method, RootInput::Bracket(0.0, 1.0));
            let mut requests = Vec::new();
            let mut objective = |x: f64| {
                requests.push(x);
                x - root
            };
            let report = match method {
                RootMethod::Bisect => bisect(&mut objective, &config).unwrap(),
                RootMethod::Brentq => brentq(&mut objective, &config).unwrap(),
                RootMethod::Brenth => brenth(&mut objective, &config).unwrap(),
                RootMethod::Ridder => ridder(&mut objective, &config).unwrap(),
                RootMethod::Toms748 => toms748(&mut objective, &config).unwrap(),
                _ => unreachable!("only bracketed solvers are listed"),
            };
            let expected = if method == RootMethod::Toms748 && root == 0.0 {
                vec![0.0]
            } else {
                vec![0.0, 1.0]
            };
            assert_eq!(requests, expected, "{method:?} endpoint {root}");
            assert_eq!(
                report.function_calls,
                expected.len(),
                "{method:?} endpoint {root}"
            );
            assert_eq!(report.iterations, 0, "{method:?} endpoint {root}");
            assert_eq!(report.root, root, "{method:?} endpoint {root}");
            assert_eq!(report.termination, RootTermination::Converged);
        }
    }
}

#[test]
fn finite_extreme_brackets_can_reach_a_representable_root() {
    let methods = [
        RootMethod::Bisect,
        RootMethod::Brentq,
        RootMethod::Brenth,
        RootMethod::Ridder,
        RootMethod::Toms748,
    ];
    let limit = f64::MAX;

    for method in methods {
        let config = RootScalarConfig::new(method, RootInput::Bracket(-limit, limit));
        let mut requests = Vec::new();
        let mut objective = |x: f64| {
            requests.push(x);
            x
        };
        let report = match method {
            RootMethod::Bisect => bisect(&mut objective, &config).unwrap(),
            RootMethod::Brentq => brentq(&mut objective, &config).unwrap(),
            RootMethod::Brenth => brenth(&mut objective, &config).unwrap(),
            RootMethod::Ridder => ridder(&mut objective, &config).unwrap(),
            RootMethod::Toms748 => toms748(&mut objective, &config).unwrap(),
            _ => unreachable!("only bracketed solvers are listed"),
        };

        assert!(
            requests.iter().all(|x| x.is_finite()),
            "{method:?}: {requests:?}"
        );
        assert_eq!(report.root, 0.0, "{method:?}");
        assert_eq!(report.function_value, Some(0.0), "{method:?}");
        assert_eq!(report.termination, RootTermination::Converged, "{method:?}");
    }
}

#[test]
fn ridder_is_stable_for_extreme_brackets_and_residual_scales() {
    let extreme = RootScalarConfig::new(RootMethod::Ridder, RootInput::Bracket(-1.7e308, 1.7e308));
    let mut requests = Vec::new();
    let report = ridder(
        |x| {
            requests.push(x);
            x - 0.25
        },
        &extreme,
    )
    .unwrap();
    assert!(requests.iter().all(|x| x.is_finite()), "{requests:?}");
    assert_eq!(report.termination, RootTermination::Converged);
    assert!((report.root - 0.25).abs() <= 2e-12, "{report:?}");

    for scale in [1e-250, 1e250] {
        let config = RootScalarConfig::new(RootMethod::Ridder, RootInput::Bracket(-1.0, 1.0));
        let mut requests = Vec::new();
        let report = ridder(
            |x| {
                requests.push(x);
                scale * (x - 0.123)
            },
            &config,
        )
        .unwrap();
        assert!(
            requests.iter().all(|x| x.is_finite()),
            "{scale:e}: {requests:?}"
        );
        assert_eq!(report.termination, RootTermination::Converged, "{scale:e}");
        assert!(
            (report.root - 0.123).abs() <= 2e-12,
            "{scale:e}: {report:?}"
        );
        assert!(report.function_calls <= 14, "{scale:e}: {report:?}");
    }
}

#[test]
fn ridder_uses_a_positive_relative_tolerance_for_negative_roots() {
    let scale = 1e100;
    for (a, b, sign) in [(-2.0 * scale, -scale, -1.0), (scale, 2.0 * scale, 1.0)] {
        let config = RootScalarConfig::new(RootMethod::Ridder, RootInput::Bracket(a, b));
        let function = |x: f64| (x / scale).powi(2) - 2.0;
        let report = ridder(function, &config).unwrap();
        assert_eq!(
            report.termination,
            RootTermination::Converged,
            "{sign}: {report:?}"
        );
        assert!(
            (report.root / scale - sign * 2.0_f64.sqrt()).abs() <= 2e-12,
            "{sign}: {report:?}"
        );
    }
}

#[test]
fn root_error_conditions_are_reported_without_panicking() {
    let no_root_cfg = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(-1.0, 1.0));
    let no_root = brentq(|x| x * x + 1.0, &no_root_cfg).unwrap();
    assert_eq!(no_root.termination, RootTermination::SignError);
    assert_eq!(no_root.function_calls, 2);

    let bad_tol =
        RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0)).with_xtol(0.0);
    assert!(RootScalarState::new(&bad_tol).is_err());

    let nonfinite_cfg = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 1.0));
    let nonfinite = brentq(
        |x| if x == 0.0 { f64::NAN } else { x - 0.5 },
        &nonfinite_cfg,
    )
    .unwrap();
    assert_eq!(nonfinite.termination, RootTermination::NonFiniteValue);

    let zero_derivative_cfg =
        RootScalarConfig::new(RootMethod::Newton, RootInput::Initial { x0: 1.0, x1: None });
    let mut derivative = |_| 0.0;
    let zero_derivative =
        newton(|_| 1.0, &zero_derivative_cfg, Some(&mut derivative), None).unwrap();
    assert_eq!(zero_derivative.termination, RootTermination::ZeroDerivative);

    let no_iterations =
        RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0)).with_maxiter(0);
    let limited = bisect(|x| x * x - 1.0, &no_iterations).unwrap();
    assert_eq!(limited.termination, RootTermination::MaxIter);

    let toms_cfg = RootScalarConfig::new(RootMethod::Toms748, RootInput::Bracket(0.0, 2.0));
    assert_eq!(toms_cfg.with_k(0).k(), 1);
    assert_eq!(toms_cfg.with_k(101).k(), 100);

    let fixed_cfg = FixedPointConfig::new(FixedPointMethod::Iteration, 1e-8, 20).unwrap();
    let mut fixed_state =
        tsci_optimize::root_scalar::FixedPointState::new(1.0, &fixed_cfg).unwrap();
    let fixed_done = fixed_state.tell(&fixed_cfg, f64::INFINITY).unwrap();
    let FixedPointStep::Done(fixed_report) = fixed_done else {
        panic!("a non-finite fixed-point value must finish the state")
    };
    assert_eq!(fixed_report.termination, RootTermination::NonFiniteValue);
    assert_eq!(fixed_report.function_calls, 1);
}
