//! SciPy 1.16.3 reference checks for `least_squares(method="trf"|"dogbox")`.
//!
//! Source: SciPy `scipy/optimize/_lsq/{least_squares.py,trf.py,dogbox.py,common.py}`
//! and `scipy/optimize/tests/test_least_squares.py` at commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`. Reference values are generated
//! by `scripts/gen_least_squares_trf_reference.py`.
//!
//! Status, `nfev` and `njev` are compared exactly. `x`, `fun` and `cost` use
//! relative tolerance `1e-6` with absolute tolerance `1e-9` at zero;
//! `optimality` uses relative tolerance `1e-6` with absolute tolerance `1e-6`
//! (measured worst absolute difference 2.9e-7 on the finite-difference
//! soft-L1 rows, from SVD rounding). The closed-form tests
//! below check the robust-loss objective/optimality and bounded solutions
//! independently of SciPy.

use std::cell::Cell;
use std::collections::HashMap;

use tsci_optimize::least_squares::{
    self, Bounds, Error, LeastSquaresStatus, Loss, Method, Options, Report, XScale,
};

const RUNS_DATA: &str = include_str!("data/least_squares_trf/runs.csv");
const INPUTS_DATA: &str = include_str!("data/least_squares_trf/inputs.csv");
const FLOAT_RTOL: f64 = 1e-6;
const ZERO_ATOL: f64 = 1e-9;

#[derive(Debug)]
struct Input {
    x: Vec<f64>,
    y: Vec<f64>,
    j: Vec<f64>,
}

#[derive(Debug)]
struct Case {
    id: String,
    problem: String,
    method: String,
    jac: String,
    loss: String,
    f_scale: f64,
    x_scale: String,
    lb: Option<Vec<f64>>,
    ub: Option<Vec<f64>>,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    x0: Vec<f64>,
    data: String,
    status: i32,
    nfev: usize,
    njev: usize,
    x: Vec<f64>,
    fun: Vec<f64>,
    cost: f64,
    optimality: f64,
}

fn parse_f64(value: &str) -> f64 {
    match value {
        "nan" => f64::NAN,
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        _ => value.parse().expect("valid float cell"),
    }
}

fn parse_vector(value: &str) -> Vec<f64> {
    value.split(';').map(parse_f64).collect()
}

fn parse_optional_tolerance(value: &str) -> f64 {
    if value == "none" {
        0.0
    } else {
        parse_f64(value)
    }
}

fn parse_inputs() -> HashMap<String, Input> {
    let mut lines = INPUTS_DATA.lines().filter(|line| !line.starts_with('#'));
    let header: Vec<_> = lines
        .next()
        .expect("inputs CSV header")
        .split(',')
        .collect();
    let idx = |name: &str| header.iter().position(|key| *key == name).unwrap();
    lines
        .map(|line| {
            let cells: Vec<_> = line.split(',').collect();
            let cell = |name: &str| cells[idx(name)];
            let opt_vec = |name: &str| {
                let value = cell(name);
                if value == "none" {
                    Vec::new()
                } else {
                    parse_vector(value)
                }
            };
            (
                cell("id").to_owned(),
                Input {
                    x: opt_vec("x"),
                    y: opt_vec("y"),
                    j: opt_vec("j"),
                },
            )
        })
        .collect()
}

fn parse_cases() -> Vec<Case> {
    let mut lines = RUNS_DATA.lines().filter(|line| !line.starts_with('#'));
    let header: Vec<_> = lines.next().expect("runs CSV header").split(',').collect();
    let idx = |name: &str| header.iter().position(|key| *key == name).unwrap();
    lines
        .map(|line| {
            let cells: Vec<_> = line.split(',').collect();
            let cell = |name: &str| cells[idx(name)];
            let opt_vec = |name: &str| {
                let value = cell(name);
                (value != "none").then(|| parse_vector(value))
            };
            Case {
                id: cell("id").to_owned(),
                problem: cell("problem").to_owned(),
                method: cell("method").to_owned(),
                jac: cell("jac").to_owned(),
                loss: cell("loss").to_owned(),
                f_scale: parse_f64(cell("f_scale")),
                x_scale: cell("x_scale").to_owned(),
                lb: opt_vec("lb"),
                ub: opt_vec("ub"),
                ftol: parse_optional_tolerance(cell("ftol")),
                xtol: parse_optional_tolerance(cell("xtol")),
                gtol: parse_optional_tolerance(cell("gtol")),
                max_nfev: (cell("max_nfev") != "none").then(|| cell("max_nfev").parse().unwrap()),
                x0: parse_vector(cell("x0")),
                data: cell("data").to_owned(),
                status: cell("status").parse().unwrap(),
                nfev: cell("nfev").parse().unwrap(),
                njev: cell("njev").parse().unwrap(),
                x: parse_vector(cell("x")),
                fun: parse_vector(cell("fun")),
                cost: parse_f64(cell("cost")),
                optimality: parse_f64(cell("optimality")),
            }
        })
        .collect()
}

impl Case {
    fn options(&self) -> Options {
        let method = match self.method.as_str() {
            "trf" => Method::TrustRegionReflective,
            "dogbox" => Method::Dogbox,
            other => panic!("unexpected method {other}"),
        };
        let loss = match self.loss.as_str() {
            "linear" => Loss::Linear,
            "soft_l1" => Loss::SoftL1,
            "huber" => Loss::Huber,
            "cauchy" => Loss::Cauchy,
            "arctan" => Loss::Arctan,
            other => panic!("unexpected loss {other}"),
        };
        let x_scale = match self.x_scale.as_str() {
            "default" => XScale::Default,
            "jac" => XScale::Jacobian,
            values => XScale::Fixed(parse_vector(values)),
        };
        let bounds = match (&self.lb, &self.ub) {
            (Some(lb), Some(ub)) => Some(Bounds::new(lb.clone(), ub.clone()).unwrap()),
            _ => None,
        };
        Options {
            method: Some(method),
            bounds,
            loss,
            f_scale: self.f_scale,
            x_scale,
            ftol: self.ftol,
            xtol: self.xtol,
            gtol: self.gtol,
            max_nfev: self.max_nfev,
            ..Options::default()
        }
    }
}

fn fun_trivial(x: &[f64]) -> Vec<f64> {
    vec![x[0] * x[0] + 5.0]
}

fn jac_trivial(x: &[f64]) -> Vec<f64> {
    vec![2.0 * x[0]]
}

fn fun_trivial_a3(x: &[f64]) -> Vec<f64> {
    vec![(x[0] - 3.0) * (x[0] - 3.0) + 5.0]
}

fn jac_trivial_a3(x: &[f64]) -> Vec<f64> {
    vec![2.0 * (x[0] - 3.0)]
}

fn fun_two_d(x: &[f64]) -> Vec<f64> {
    vec![x[0], x[1]]
}

fn jac_two_d(_x: &[f64]) -> Vec<f64> {
    vec![1.0, 0.0, 0.0, 1.0]
}

fn fun_rosen(x: &[f64]) -> Vec<f64> {
    vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]
}

fn jac_rosen(x: &[f64]) -> Vec<f64> {
    vec![-20.0 * x[0], -1.0, 10.0, 0.0]
}

fn fun_rosen_cropped(x: &[f64]) -> Vec<f64> {
    vec![10.0 * (x[1] - x[0] * x[0])]
}

fn jac_rosen_cropped(x: &[f64]) -> Vec<f64> {
    vec![-20.0 * x[0], 10.0]
}

fn exp_fun(xdata: &[f64], ydata: &[f64], p: &[f64]) -> Vec<f64> {
    xdata
        .iter()
        .zip(ydata)
        .map(|(&x, &y)| p[0] + (p[1] * x).exp() - y)
        .collect()
}

fn exp_jac(xdata: &[f64], p: &[f64]) -> Vec<f64> {
    let m = xdata.len();
    let mut out = vec![0.0; 2 * m];
    for (i, &x) in xdata.iter().enumerate() {
        out[i] = 1.0;
        out[m + i] = x * (p[1] * x).exp();
    }
    out
}

fn near_rank_fun(j: &[f64], b: &[f64], x: &[f64]) -> Vec<f64> {
    let m = b.len();
    let mut out = vec![0.0; m];
    for row in 0..m {
        out[row] = j[row] * x[0] + j[row + m] * x[1] - b[row];
    }
    out
}

fn run_case(case: &Case, inputs: &HashMap<String, Input>) -> Report {
    let options = case.options();
    let x0 = &case.x0;
    let analytic = case.jac == "analytic";
    match case.problem.as_str() {
        "trivial" if analytic => {
            least_squares::least_squares_with_jacobian(fun_trivial, jac_trivial, x0, &options)
                .unwrap()
        }
        "trivial" => least_squares::least_squares(fun_trivial, x0, &options).unwrap(),
        "trivial_a3" if analytic => {
            least_squares::least_squares_with_jacobian(fun_trivial_a3, jac_trivial_a3, x0, &options)
                .unwrap()
        }
        "trivial_a3" => least_squares::least_squares(fun_trivial_a3, x0, &options).unwrap(),
        "two_d" if analytic => {
            least_squares::least_squares_with_jacobian(fun_two_d, jac_two_d, x0, &options).unwrap()
        }
        "two_d" => least_squares::least_squares(fun_two_d, x0, &options).unwrap(),
        "rosen" if analytic => {
            least_squares::least_squares_with_jacobian(fun_rosen, jac_rosen, x0, &options).unwrap()
        }
        "rosen" => least_squares::least_squares(fun_rosen, x0, &options).unwrap(),
        "rosen_cropped" if analytic => least_squares::least_squares_with_jacobian(
            fun_rosen_cropped,
            jac_rosen_cropped,
            x0,
            &options,
        )
        .unwrap(),
        "rosen_cropped" => least_squares::least_squares(fun_rosen_cropped, x0, &options).unwrap(),
        problem if problem.starts_with("exp_noise_") => {
            let data = &inputs[&case.data];
            if analytic {
                let fun = |p: &[f64]| exp_fun(&data.x, &data.y, p);
                let jac = |p: &[f64]| exp_jac(&data.x, p);
                least_squares::least_squares_with_jacobian(fun, jac, x0, &options).unwrap()
            } else {
                let fun = |p: &[f64]| exp_fun(&data.x, &data.y, p);
                least_squares::least_squares(fun, x0, &options).unwrap()
            }
        }
        "near_rank" => {
            let data = &inputs["near_rank"];
            let m = data.y.len();
            if analytic {
                let fun = |x: &[f64]| near_rank_fun(&data.j, &data.y, x);
                let jac = |_x: &[f64]| data.j.clone();
                least_squares::least_squares_with_jacobian(fun, jac, x0, &options).unwrap()
            } else {
                let fun = |x: &[f64]| near_rank_fun(&data.j, &data.y, x);
                let _ = m;
                least_squares::least_squares(fun, x0, &options).unwrap()
            }
        }
        other => panic!("unknown problem {other}"),
    }
}

fn check_close(actual: f64, expected: f64, label: &str, id: &str, failures: &mut Vec<String>) {
    if actual == expected || (actual.is_nan() && expected.is_nan()) {
        return;
    }
    if !actual.is_finite() || !expected.is_finite() {
        failures.push(format!(
            "{id}: {label} non-finite mismatch {actual:.17e} vs SciPy {expected:.17e}"
        ));
        return;
    }
    let error = (actual - expected).abs();
    let bound = ZERO_ATOL.max(FLOAT_RTOL * actual.abs().max(expected.abs()));
    if error > bound {
        failures.push(format!(
            "{id}: {label} {actual:.17e} vs SciPy {expected:.17e}, error {error:.3e} > {bound:.3e} (abs diff {error:.3e})"
        ));
    }
}

#[test]
fn trf_and_dogbox_match_scipy_1163_reference() {
    let inputs = parse_inputs();
    let cases = parse_cases();
    assert!(
        cases.len() >= 80,
        "expected the full generated reference table"
    );
    let mut failures = Vec::new();
    for case in cases {
        let report = run_case(&case, &inputs);
        if report.status.code() != case.status {
            failures.push(format!(
                "{}: status {} vs {}",
                case.id,
                report.status.code(),
                case.status
            ));
        }
        if report.nfev != case.nfev {
            failures.push(format!(
                "{}: nfev {} vs {}",
                case.id, report.nfev, case.nfev
            ));
        }
        if report.njev != Some(case.njev) {
            failures.push(format!(
                "{}: njev {:?} vs {}",
                case.id, report.njev, case.njev
            ));
        }
        if report.x.len() != case.x.len() {
            failures.push(format!("{}: x length", case.id));
        }
        for (i, (&actual, &expected)) in report.x.iter().zip(&case.x).enumerate() {
            check_close(
                actual,
                expected,
                &format!("x[{i}]"),
                &case.id,
                &mut failures,
            );
        }
        if report.fun.len() != case.fun.len() {
            failures.push(format!("{}: fun length", case.id));
        }
        for (i, (&actual, &expected)) in report.fun.iter().zip(&case.fun).enumerate() {
            check_close(
                actual,
                expected,
                &format!("fun[{i}]"),
                &case.id,
                &mut failures,
            );
        }
        check_close(report.cost, case.cost, "cost", &case.id, &mut failures);
        if report.optimality != case.optimality {
            if !report.optimality.is_finite() || !case.optimality.is_finite() {
                failures.push(format!(
                    "{}: optimality non-finite mismatch {:.17e} vs SciPy {:.17e}",
                    case.id, report.optimality, case.optimality
                ));
            } else {
                let error = (report.optimality - case.optimality).abs();
                let bound =
                    1e-6_f64.max(FLOAT_RTOL * report.optimality.abs().max(case.optimality.abs()));
                if error > bound {
                    failures.push(format!(
                        "{}: optimality {:.17e} vs SciPy {:.17e}, error {error:.3e} > {bound:.3e}",
                        case.id, report.optimality, case.optimality
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

fn trivial_cost_gradient(loss: Loss, f: f64, df: f64, f_scale: f64) -> (f64, f64) {
    let u = (f / f_scale).abs();
    let z = u * u;
    let c2 = f_scale * f_scale;
    let (rho0, rho1) = match loss {
        Loss::Linear => (z, 1.0),
        Loss::Huber => {
            if z <= 1.0 {
                (z, 1.0)
            } else {
                (2.0 * u - 1.0, 1.0 / u)
            }
        }
        Loss::SoftL1 => {
            let root = 1.0_f64.hypot(u);
            (2.0 * u * (u / (root + 1.0)), 1.0 / root)
        }
        Loss::Cauchy => {
            let root = 1.0_f64.hypot(u);
            (2.0 * root.ln(), (1.0 / root) / root)
        }
        Loss::Arctan => {
            let z = u * u;
            (z.atan(), 1.0 / (1.0 + z * z))
        }
    };
    (0.5 * c2 * rho0, df * rho1 * f)
}

#[test]
fn robust_loss_cost_and_optimality_match_closed_forms() {
    let x = 2.0;
    let f = x * x + 5.0;
    let df = 2.0 * x;
    for method in [Method::TrustRegionReflective, Method::Dogbox] {
        for loss in [
            Loss::Linear,
            Loss::SoftL1,
            Loss::Huber,
            Loss::Cauchy,
            Loss::Arctan,
        ] {
            for f_scale in [1.0, 10.0] {
                let options = Options {
                    method: Some(method),
                    loss,
                    f_scale,
                    max_nfev: Some(1),
                    ..Options::default()
                };
                let report = least_squares::least_squares(
                    |x: &[f64]| vec![x[0] * x[0] + 5.0],
                    &[x],
                    &options,
                )
                .unwrap();
                let (expected_cost, expected_gradient) =
                    trivial_cost_gradient(loss, f, df, f_scale);
                assert!(
                    (report.cost - expected_cost).abs() <= 1e-12 * expected_cost.abs().max(1.0),
                    "{method:?} {loss:?} f_scale={f_scale}: cost {} vs {expected_cost}",
                    report.cost
                );
                assert!(
                    (report.optimality - expected_gradient.abs()).abs()
                        <= 1e-10 * expected_gradient.abs().max(1.0),
                    "{method:?} {loss:?} f_scale={f_scale}: optimality {} vs {}",
                    report.optimality,
                    expected_gradient.abs()
                );
                assert_eq!(report.fun, vec![f], "{method:?} {loss:?}: raw residual");
                assert_eq!(report.nfev, 1);
                assert_eq!(report.njev, Some(1));
                assert_eq!(report.status.code(), 0);
            }
        }
    }
}

#[test]
fn bounded_linear_solution_on_bound_matches_closed_form() {
    let bounds = Bounds::new(vec![0.0, -10.0], vec![0.5, 10.0]).unwrap();
    for method in [Method::TrustRegionReflective, Method::Dogbox] {
        let options = Options {
            method: Some(method),
            bounds: Some(bounds.clone()),
            ..Options::default()
        };
        let report = least_squares::least_squares_with_jacobian(
            |x: &[f64]| vec![2.0 * (x[0] - 1.0), 3.0 * (x[1] - 2.0)],
            |_x: &[f64]| vec![2.0, 0.0, 0.0, 3.0],
            &[0.25, 0.0],
            &options,
        )
        .unwrap();
        assert_eq!(
            report.status,
            LeastSquaresStatus::Gtol,
            "{method:?}: status"
        );
        assert!(
            (report.x[0] - 0.5).abs() <= 1e-8,
            "{method:?}: x0 {}",
            report.x[0]
        );
        assert!(
            (report.x[1] - 2.0).abs() <= 1e-8,
            "{method:?}: x1 {}",
            report.x[1]
        );
        assert!(
            (report.cost - 0.5).abs() <= 1e-8,
            "{method:?}: cost {}",
            report.cost
        );
        assert!(
            report.optimality.abs() <= 1e-8,
            "{method:?}: optimality {}",
            report.optimality
        );
    }
}

#[test]
fn invalid_method_options_and_bounds_are_rejected() {
    let bounds = Bounds::new(vec![0.5], vec![0.5]).unwrap();
    let options = Options {
        method: Some(Method::TrustRegionReflective),
        bounds: Some(bounds),
        ..Options::default()
    };
    assert_eq!(
        least_squares::least_squares(|x: &[f64]| vec![x[0]], &[1.0], &options).unwrap_err(),
        Error::BoundsNotStrict { index: 0 }
    );

    let bounds = Bounds::new(vec![0.0], vec![1.0]).unwrap();
    let options = Options {
        method: Some(Method::Dogbox),
        bounds: Some(bounds.clone()),
        ..Options::default()
    };
    assert_eq!(
        least_squares::least_squares(|x: &[f64]| vec![x[0]], &[2.0], &options).unwrap_err(),
        Error::InitialOutOfBounds { index: 0 }
    );

    let lm_bounds = Options {
        method: Some(Method::LevenbergMarquardt),
        bounds: Some(bounds),
        ..Options::default()
    };
    assert_eq!(
        least_squares::least_squares(|x: &[f64]| vec![x[0]], &[0.5], &lm_bounds).unwrap_err(),
        Error::InvalidOption("method 'lm' does not support bounds")
    );

    let lm_loss = Options {
        method: Some(Method::LevenbergMarquardt),
        loss: Loss::Huber,
        ..Options::default()
    };
    assert_eq!(
        least_squares::least_squares(|x: &[f64]| vec![x[0]], &[0.5], &lm_loss).unwrap_err(),
        Error::InvalidOption("method 'lm' supports only linear loss")
    );

    let legacy = Options {
        method: Some(Method::Dogbox),
        ..Options::leastsq_default()
    };
    assert_eq!(
        least_squares::leastsq(|x: &[f64]| vec![x[0]], &[0.5], &legacy).unwrap_err(),
        Error::InvalidOption("leastsq supports only method 'lm'")
    );

    let bad_scale = Options {
        method: Some(Method::TrustRegionReflective),
        loss: Loss::Cauchy,
        f_scale: 0.0,
        ..Options::default()
    };
    assert_eq!(
        least_squares::least_squares(|x: &[f64]| vec![x[0]], &[0.5], &bad_scale).unwrap_err(),
        Error::InvalidOption("f_scale must be positive and finite")
    );

    let all_disabled = Options {
        method: Some(Method::TrustRegionReflective),
        ftol: 0.0,
        xtol: 0.0,
        gtol: 0.0,
        ..Options::default()
    };
    assert_eq!(
        least_squares::least_squares(|x: &[f64]| vec![x[0]], &[0.5], &all_disabled).unwrap_err(),
        Error::InvalidOption("at least one tolerance must exceed machine epsilon")
    );

    let zero_budget = Options {
        method: Some(Method::Dogbox),
        max_nfev: Some(0),
        ..Options::default()
    };
    assert_eq!(
        least_squares::least_squares(|x: &[f64]| vec![x[0]], &[0.5], &zero_budget).unwrap_err(),
        Error::InvalidOption("max_nfev")
    );
}

#[test]
fn finite_difference_function_evaluations_count_actual_callbacks() {
    for method in [Method::TrustRegionReflective, Method::Dogbox] {
        let calls = Cell::new(0usize);
        let options = Options {
            method: Some(method),
            bounds: Some(Bounds::new(vec![0.5], vec![3.0]).unwrap()),
            ..Options::default()
        };
        let report = least_squares::least_squares(
            |x: &[f64]| {
                calls.set(calls.get() + 1);
                vec![(x[0] - 3.0) * (x[0] - 3.0) + 5.0]
            },
            &[0.5],
            &options,
        )
        .unwrap();
        assert_eq!(
            report.function_evaluations,
            calls.get(),
            "{method:?}: function_evaluations must count every callback"
        );
        assert!(report.nfev <= report.function_evaluations);
        assert_eq!(report.njev, Some(report.jacobian_evaluations));
    }
}

#[test]
fn large_robust_residuals_keep_finite_cost_and_optimality() {
    let f = 1e155_f64;
    for method in [Method::TrustRegionReflective, Method::Dogbox] {
        for loss in [Loss::Huber, Loss::SoftL1, Loss::Cauchy, Loss::Arctan] {
            for df in [1.0, 1e155] {
                let options = Options {
                    method: Some(method),
                    loss,
                    max_nfev: Some(1),
                    ..Options::default()
                };
                let report = least_squares::least_squares_with_jacobian(
                    |x: &[f64]| vec![x[0]],
                    |_x: &[f64]| vec![df],
                    &[f],
                    &options,
                )
                .unwrap();
                let (expected_cost, expected_gradient) = trivial_cost_gradient(loss, f, df, 1.0);
                assert!(
                    report.cost.is_finite(),
                    "{method:?} {loss:?} df={df}: cost {}",
                    report.cost
                );
                assert!(
                    report.optimality.is_finite(),
                    "{method:?} {loss:?} df={df}: optimality {}",
                    report.optimality
                );
                assert!(
                    (report.cost - expected_cost).abs() <= 1e-12 * expected_cost.abs().max(1.0),
                    "{method:?} {loss:?} df={df}: cost {} vs {expected_cost}",
                    report.cost
                );
                assert!(
                    (report.optimality - expected_gradient.abs()).abs()
                        <= 1e-12 * expected_gradient.abs().max(1.0),
                    "{method:?} {loss:?} df={df}: optimality {} vs {}",
                    report.optimality,
                    expected_gradient.abs()
                );
            }
        }
    }
}

#[test]
fn zero_jacobian_with_disabled_gtol_never_calls_with_nonfinite_point() {
    for method in [Method::TrustRegionReflective, Method::Dogbox] {
        for bounds in [None, Some(Bounds::new(vec![0.0], vec![2.0]).unwrap())] {
            let calls = Cell::new(0usize);
            let saw_nonfinite = Cell::new(false);
            let options = Options {
                method: Some(method),
                bounds: bounds.clone(),
                gtol: 0.0,
                max_nfev: Some(5),
                ..Options::default()
            };
            let report = least_squares::least_squares_with_jacobian(
                |x: &[f64]| {
                    calls.set(calls.get() + 1);
                    if x.iter().any(|value| !value.is_finite()) {
                        saw_nonfinite.set(true);
                    }
                    vec![5.0]
                },
                |_x: &[f64]| vec![0.0],
                &[1.0],
                &options,
            )
            .unwrap();
            assert!(
                !saw_nonfinite.get(),
                "{method:?}: callback received a non-finite point"
            );
            assert_eq!(
                report.function_evaluations,
                calls.get(),
                "{method:?}: function_evaluations"
            );
            if method == Method::TrustRegionReflective {
                assert_eq!(
                    report.status.code(),
                    0,
                    "{method:?}: status must be max_nfev"
                );
                assert_eq!(report.nfev, 5, "{method:?}: nfev");
            } else {
                assert_eq!(report.status.code(), 4, "{method:?}: status");
                assert_eq!(report.nfev, 2, "{method:?}: nfev");
            }
        }
    }
}

#[test]
fn dogbox_reports_residual_and_cost_at_the_snapped_bound_point() {
    let options = Options {
        method: Some(Method::Dogbox),
        bounds: Some(Bounds::new(vec![0.3], vec![10.0]).unwrap()),
        ..Options::default()
    };
    let report = least_squares::least_squares(|x: &[f64]| vec![x[0]], &[1.0], &options).unwrap();
    assert_eq!(report.status, LeastSquaresStatus::Gtol);
    assert_eq!(report.x, vec![0.3]);
    assert_eq!(report.fun, vec![0.3]);
    assert_eq!(report.cost, 0.5 * 0.3 * 0.3);
}

#[test]
fn huber_extreme_scales_keep_finite_cost_and_optimality() {
    for (f_scale, expected_cost, expected_gradient) in [(1e200, 0.5, 1.0), (1e-200, 1e-200, 1e-200)]
    {
        for method in [Method::TrustRegionReflective, Method::Dogbox] {
            let options = Options {
                method: Some(method),
                loss: Loss::Huber,
                f_scale,
                max_nfev: Some(1),
                ..Options::default()
            };
            let report = least_squares::least_squares_with_jacobian(
                |x: &[f64]| vec![x[0]],
                |_x: &[f64]| vec![1.0],
                &[1.0],
                &options,
            )
            .unwrap();
            assert!(
                (report.cost - expected_cost).abs() <= 1e-12 * expected_cost.max(1e-300),
                "{method:?} f_scale={f_scale}: cost {} vs {expected_cost}",
                report.cost
            );
            assert!(
                (report.optimality - expected_gradient).abs()
                    <= 1e-12 * expected_gradient.max(1e-300),
                "{method:?} f_scale={f_scale}: optimality {} vs {expected_gradient}",
                report.optimality
            );
        }
    }
}

#[test]
fn narrow_huge_bounds_keep_the_feasible_start_finite() {
    let lower = 1e308_f64;
    let upper = 1.00000000001e308_f64;
    let options = Options {
        method: Some(Method::TrustRegionReflective),
        bounds: Some(Bounds::new(vec![lower], vec![upper]).unwrap()),
        max_nfev: Some(2),
        ..Options::default()
    };
    let report = least_squares::least_squares_with_jacobian(
        |x: &[f64]| vec![x[0] * 1e-308 - 1.0],
        |_x: &[f64]| vec![1e-308],
        &[lower],
        &options,
    )
    .unwrap();
    assert!(report.x[0].is_finite(), "x {} is not finite", report.x[0]);
    assert!(
        report.x[0] >= lower && report.x[0] <= upper,
        "x {} is outside [{lower}, {upper}]",
        report.x[0]
    );
    assert!(
        report.cost.is_finite(),
        "cost {} is not finite",
        report.cost
    );
}
