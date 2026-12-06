//! Replay SciPy 1.16.3 scalar minimization and downhill-bracket requests.

use std::collections::BTreeMap;

use tsci_optimize::minimize_scalar::{
    bounded, bracket, brent, fminbound, golden, minimize_scalar, BracketConfig, BracketState,
    BracketStep, BracketTermination, MinimizeScalarConfig, MinimizeScalarState, ScalarInput,
    ScalarMethod, ScalarStep, ScalarTermination,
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

fn same_float(actual: f64, expected: f64, rtol: f64, context: &str) {
    let scale = actual.abs().max(expected.abs()).max(1.0);
    assert!(
        (actual - expected).abs() <= rtol * scale,
        "{context}: actual={actual:.17e}, expected={expected:.17e}, error={:.3e}, bound={:.3e}",
        (actual - expected).abs(),
        rtol * scale,
    );
}

fn scalar_method(name: &str) -> ScalarMethod {
    match name {
        "brent" => ScalarMethod::Brent,
        "golden" => ScalarMethod::Golden,
        "bounded" => ScalarMethod::Bounded,
        other => panic!("unknown scalar minimization method {other}"),
    }
}

fn scalar_input(row: &BTreeMap<String, String>) -> ScalarInput {
    match row["input_kind"].as_str() {
        "pair" => ScalarInput::Bracket(number(row, "x0"), number(row, "x1")),
        "triple" => ScalarInput::Bracket3(number(row, "x0"), number(row, "x1"), number(row, "x2")),
        "bounds" => ScalarInput::Bounds(number(row, "x0"), number(row, "x1")),
        other => panic!("unknown scalar input shape {other}"),
    }
}

#[test]
fn minimize_scalar_state_replays_scipy_requests_and_results() {
    let runs = csv(include_str!("data/minimize_scalar/runs.csv"));
    let all_requests = csv(include_str!("data/minimize_scalar/requests.csv"));

    for run in &runs {
        let method = scalar_method(&run["method"]);
        let config = MinimizeScalarConfig::new(method, scalar_input(run))
            .with_xtol(number(run, "xtol"))
            .with_maxiter(run["maxiter"].parse().unwrap());
        let mut state = MinimizeScalarState::new(&config).expect("SciPy fixture config is valid");
        let mut requests: Vec<_> = all_requests
            .iter()
            .filter(|request| request["id"] == run["id"])
            .collect();
        requests.sort_by_key(|request| request["seq"].parse::<usize>().unwrap());
        let mut next = 0;
        loop {
            match state.ask() {
                ScalarStep::Evaluate(request) => {
                    let expected = requests
                        .get(next)
                        .unwrap_or_else(|| panic!("{} requested extra x={}", run["id"], request.x));
                    same_float(
                        request.x,
                        number(expected, "x"),
                        1e-12,
                        &format!("{} request {next}", run["id"]),
                    );
                    state
                        .tell(number(expected, "fun"))
                        .expect("matching ask/tell value is valid");
                    next += 1;
                }
                ScalarStep::Done(report) => {
                    assert_eq!(
                        next,
                        requests.len(),
                        "{} left SciPy requests unused",
                        run["id"]
                    );
                    assert_eq!(
                        report.function_calls,
                        run["nfev"].parse::<usize>().unwrap(),
                        "{}",
                        run["id"]
                    );
                    assert_eq!(
                        report.iterations,
                        run["nit"].parse::<usize>().unwrap(),
                        "{}",
                        run["id"]
                    );
                    let success = run["success"] == "True";
                    assert_eq!(
                        report.termination,
                        if success {
                            ScalarTermination::Converged
                        } else {
                            ScalarTermination::MaxIter
                        }
                    );
                    same_float(
                        report.x,
                        number(run, "x"),
                        1e-12,
                        &format!("{} minimum", run["id"]),
                    );
                    same_float(
                        report.fun,
                        number(run, "fun"),
                        1e-12,
                        &format!("{} value", run["id"]),
                    );
                    break;
                }
            }
        }
    }
}

#[test]
fn bracket_state_replays_scipy_expansion_and_invalid_case() {
    let runs = csv(include_str!("data/minimize_scalar/bracket_runs.csv"));
    let all_requests = csv(include_str!("data/minimize_scalar/bracket_requests.csv"));
    for run in &runs {
        let config = BracketConfig::new(number(run, "xa"), number(run, "xb"))
            .unwrap()
            .with_grow_limit(number(run, "grow_limit"))
            .with_maxiter(run["maxiter"].parse().unwrap());
        let mut state = BracketState::new(&config).unwrap();
        let mut requests: Vec<_> = all_requests
            .iter()
            .filter(|request| request["id"] == run["id"])
            .collect();
        requests.sort_by_key(|request| request["seq"].parse::<usize>().unwrap());
        let mut next = 0;
        loop {
            match state.ask() {
                BracketStep::Evaluate { x } => {
                    let expected = requests
                        .get(next)
                        .unwrap_or_else(|| panic!("{} requested extra x={x}", run["id"]));
                    same_float(
                        x,
                        number(expected, "x"),
                        1e-12,
                        &format!("{} request {next}", run["id"]),
                    );
                    state.tell(number(expected, "fun")).unwrap();
                    next += 1;
                }
                BracketStep::Done(report) => {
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
                    let term = if run["status"] == "bracketed" {
                        BracketTermination::Bracketed
                    } else {
                        BracketTermination::InvalidBracket
                    };
                    assert_eq!(report.termination, term);
                    same_float(report.xa, number(run, "xa_out"), 1e-12, "bracket xa");
                    same_float(report.xb, number(run, "xb_out"), 1e-12, "bracket xb");
                    same_float(report.xc, number(run, "xc_out"), 1e-12, "bracket xc");
                    same_float(report.fa, number(run, "fa"), 1e-12, "bracket fa");
                    same_float(report.fb, number(run, "fb"), 1e-12, "bracket fb");
                    same_float(report.fc, number(run, "fc"), 1e-12, "bracket fc");
                    break;
                }
            }
        }
    }
}

#[test]
fn closure_drivers_cover_minimize_scalar_brent_golden_bounded_and_fminbound() {
    let function = |x: f64| (x - 1.5).powi(2) - 0.8;
    let brent_config = MinimizeScalarConfig::new(
        ScalarMethod::Brent,
        ScalarInput::Bracket3(-15.0, -1.0, 15.0),
    );
    let brent_report = brent(function, &brent_config).unwrap();
    assert!((brent_report.x - 1.5).abs() < 1e-8);

    let golden_config = MinimizeScalarConfig::new(
        ScalarMethod::Golden,
        ScalarInput::Bracket3(-15.0, -1.0, 15.0),
    );
    let golden_report = golden(function, &golden_config).unwrap();
    assert!((golden_report.x - 1.5).abs() < 1e-7);

    let bounded_config =
        MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(1.0, 5.0));
    let bounded_report = bounded(function, &bounded_config).unwrap();
    assert!((bounded_report.x - 1.5).abs() < 1e-7);
    let fminbound_report = fminbound(function, &bounded_config).unwrap();
    assert!((fminbound_report.x - 1.5).abs() < 1e-7);

    let dispatch = minimize_scalar(function, &brent_config).unwrap();
    assert!((dispatch.x - 1.5).abs() < 1e-8);
    let bracket_config = BracketConfig::new(0.0, 1.0).unwrap();
    let bracket_report = bracket(function, &bracket_config).unwrap();
    assert_eq!(bracket_report.termination, BracketTermination::Bracketed);
}

#[test]
fn translated_scalar_minimizers_keep_finite_candidates_and_converge() {
    let shift = 1e308;
    for (case, scale) in [("narrow", 1e294), ("wide", 1e307)] {
        let a = shift - 2.0 * scale;
        let middle = shift + 0.3 * scale;
        let b = shift + 3.0 * scale;

        for method in [
            ScalarMethod::Brent,
            ScalarMethod::Golden,
            ScalarMethod::Bounded,
        ] {
            let input = if method == ScalarMethod::Bounded {
                ScalarInput::Bounds(a, b)
            } else {
                ScalarInput::Bracket3(a, middle, b)
            };
            let config = MinimizeScalarConfig::new(method, input).with_xtol(1e-9);
            let mut requests = Vec::new();
            let report = minimize_scalar(
                |x| {
                    requests.push(x);
                    ((x - shift) / scale).powi(2)
                },
                &config,
            )
            .unwrap();
            assert!(
                requests.iter().all(|x| x.is_finite()),
                "{case} {method:?}: {requests:?}"
            );
            assert_eq!(
                report.termination,
                ScalarTermination::Converged,
                "{case} {method:?}: {report:?}"
            );
            assert!(
                report.x.is_finite() && report.fun.is_finite(),
                "{case} {method:?}: {report:?}"
            );

            if case == "narrow" {
                // xtol is relative to the 1e308 coordinate, so this interval is
                // already narrower than the method's absolute stopping tolerance.
                let width_scaled = (b / shift - a / shift).abs();
                let coordinate_scale = a.abs() / shift + b.abs() / shift;
                assert!(width_scaled <= 1e-9 * coordinate_scale);
            } else {
                let normalized_error = (report.x - shift).abs() / scale;
                assert!(
                    normalized_error <= 2e-5,
                    "{method:?}: x={:.17e}, normalized error={normalized_error:.3e}, report={report:?}",
                    report.x
                );
            }
        }
    }
}

#[test]
fn minimize_scalar_errors_and_statuses_are_reported() {
    let mismatch = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bounds(0.0, 1.0));
    assert!(MinimizeScalarState::new(&mismatch).is_err());

    let limited = MinimizeScalarConfig::new(
        ScalarMethod::Brent,
        ScalarInput::Bracket3(-15.0, -1.0, 15.0),
    )
    .with_maxiter(0);
    let limited = minimize_scalar(|x| (x - 1.5).powi(2), &limited).unwrap();
    assert_eq!(limited.termination, ScalarTermination::MaxIter);

    let nonfinite = MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(0.0, 1.0));
    let nonfinite = bounded(|_| f64::NAN, &nonfinite).unwrap();
    assert_eq!(nonfinite.termination, ScalarTermination::NonFiniteValue);
}

#[test]
fn bracket_expansion_limit_is_reported_as_maxiter() {
    let config = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(0.0, 1.0))
        .with_bracket_options(110.0, 0);
    let report = brent(|x| -x, &config).unwrap();
    assert_eq!(report.termination, ScalarTermination::MaxIter);
    assert_eq!(report.iterations, 0);
    assert_eq!(report.function_calls, 4);
}
