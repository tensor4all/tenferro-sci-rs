//! SciPy 1.16.3 reference checks for `curve_fit` with bounds and the
//! `trf`/`dogbox` covariance branch.
//!
//! Source: SciPy `scipy/optimize/_minpack_py.py` (`curve_fit`) and
//! `scipy/optimize/_lsq/{least_squares.py,trf.py,dogbox.py}` at commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`. Reference values are generated
//! by `scripts/gen_curve_fit_reference.py` into `bounded_runs.csv`.

use std::cell::Cell;
use std::collections::HashMap;

use tsci_optimize::curve_fit::{
    self, curve_fit, curve_fit_with_jacobian, Bounds, Error, Method, Options, Sigma,
};
use tsci_optimize::least_squares;
use tsci_optimize::least_squares::Loss;

const RUNS_DATA: &str = include_str!("data/curve_fit/bounded_runs.csv");
const INPUTS_DATA: &str = include_str!("data/curve_fit/inputs.csv");

const POPT_TRF_RTOL: f64 = 1e-6;
const POPT_TRF_ATOL: f64 = 1e-10;
const PCOV_TRF_RTOL: f64 = 1e-6;
const PCOV_TRF_ATOL: f64 = 1e-10;
const POPT_LM_RTOL: f64 = 1e-5;
const PCOV_LM_RTOL: f64 = 2e-4;
const CHISQ_RTOL: f64 = 1e-6;
const ZERO_ATOL: f64 = 1e-10;

#[derive(Debug)]
struct Dataset {
    x: Vec<f64>,
    y: Vec<f64>,
}

#[derive(Debug)]
struct Case {
    id: String,
    model: String,
    jac: String,
    method: String,
    lb: Vec<f64>,
    ub: Vec<f64>,
    loss: String,
    f_scale: f64,
    sigma: Option<Sigma>,
    absolute_sigma: bool,
    p0: Vec<f64>,
    popt: Vec<f64>,
    pcov: Vec<f64>,
    chisq: f64,
    indeterminate: bool,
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

fn parse_inputs() -> HashMap<String, Dataset> {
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
            (
                cell("id").to_owned(),
                Dataset {
                    x: parse_vector(cell("x")),
                    y: parse_vector(cell("y")),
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
            Case {
                id: cell("id").to_owned(),
                model: cell("model").to_owned(),
                jac: cell("jac").to_owned(),
                method: cell("method").to_owned(),
                lb: parse_vector(cell("bounds_lb")),
                ub: parse_vector(cell("bounds_ub")),
                loss: cell("loss").to_owned(),
                f_scale: parse_f64(cell("f_scale")),
                sigma: {
                    let value = cell("sigma");
                    if value == "none" {
                        None
                    } else if value.contains(';') {
                        Some(Sigma::StdDev(parse_vector(value)))
                    } else {
                        Some(Sigma::Scalar(parse_f64(value)))
                    }
                },
                absolute_sigma: cell("absolute_sigma") == "true",
                p0: parse_vector(cell("p0")),
                popt: parse_vector(cell("popt")),
                pcov: parse_vector(cell("pcov")),
                chisq: parse_f64(cell("chisq")),
                indeterminate: cell("indeterminate") == "true",
            }
        })
        .collect()
}

fn model_linear(x: &[f64], p: &[f64]) -> Vec<f64> {
    x.iter().map(|&xi| p[0] * xi + p[1]).collect()
}

fn jac_linear(x: &[f64], _p: &[f64]) -> Vec<f64> {
    let m = x.len();
    let mut out = vec![0.0; 2 * m];
    out[..m].copy_from_slice(x);
    for value in &mut out[m..] {
        *value = 1.0;
    }
    out
}

fn model_exp_decay(x: &[f64], p: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| p[0] * (-p[1] * xi).exp() + p[2])
        .collect()
}

fn jac_exp_decay(x: &[f64], p: &[f64]) -> Vec<f64> {
    let m = x.len();
    let mut out = vec![0.0; 3 * m];
    for (i, &xi) in x.iter().enumerate() {
        let e = (-p[1] * xi).exp();
        out[i] = e;
        out[m + i] = -p[0] * xi * e;
        out[2 * m + i] = 1.0;
    }
    out
}

fn model_quad3(x: &[f64], p: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| p[0] * xi * xi + p[1] * xi + p[2])
        .collect()
}

fn jac_quad3(x: &[f64], _p: &[f64]) -> Vec<f64> {
    let m = x.len();
    let mut out = vec![0.0; 3 * m];
    for (i, &xi) in x.iter().enumerate() {
        out[i] = xi * xi;
        out[m + i] = xi;
        out[2 * m + i] = 1.0;
    }
    out
}

fn model_flat(x: &[f64], p: &[f64]) -> Vec<f64> {
    x.iter().map(|&xi| p[0] * xi).collect()
}

fn jac_flat(x: &[f64], _p: &[f64]) -> Vec<f64> {
    let m = x.len();
    let mut out = vec![0.0; 2 * m];
    out[..m].copy_from_slice(x);
    out
}

fn options(case: &Case) -> Options {
    let method = match case.method.as_str() {
        "default" => None,
        "lm" => Some(Method::LevenbergMarquardt),
        "trf" => Some(Method::TrustRegionReflective),
        "dogbox" => Some(Method::Dogbox),
        other => panic!("unexpected method {other}"),
    };
    let loss = match case.loss.as_str() {
        "linear" => Loss::Linear,
        "soft_l1" => Loss::SoftL1,
        other => panic!("unexpected loss {other}"),
    };
    Options {
        sigma: case.sigma.clone(),
        absolute_sigma: case.absolute_sigma,
        solver: least_squares::Options {
            method,
            bounds: Some(Bounds::new(case.lb.clone(), case.ub.clone()).unwrap()),
            loss,
            f_scale: case.f_scale,
            ..least_squares::Options::default()
        },
        ..Options::default()
    }
}

fn run_case(case: &Case, inputs: &HashMap<String, Dataset>) -> curve_fit::Report {
    let options = options(case);
    let analytic = case.jac == "analytic";
    match case.model.as_str() {
        "linear" if analytic => curve_fit_with_jacobian(
            model_linear,
            jac_linear,
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            &[1.0, 1.0, 5.0, 7.0, 8.0, 12.0],
            &case.p0,
            &options,
        )
        .unwrap(),
        "linear" => curve_fit(
            model_linear,
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            &[1.0, 1.0, 5.0, 7.0, 8.0, 12.0],
            &case.p0,
            &options,
        )
        .unwrap(),
        "exp_decay" => {
            let data = &inputs["physics_exp_decay"];
            if analytic {
                curve_fit_with_jacobian(
                    model_exp_decay,
                    jac_exp_decay,
                    &data.x,
                    &data.y,
                    &case.p0,
                    &options,
                )
                .unwrap()
            } else {
                curve_fit(model_exp_decay, &data.x, &data.y, &case.p0, &options).unwrap()
            }
        }
        "quad3" if analytic => curve_fit_with_jacobian(
            model_quad3,
            jac_quad3,
            &[0.0, 1.0],
            &[1.0, 3.0],
            &case.p0,
            &options,
        )
        .unwrap(),
        "quad3" => curve_fit(model_quad3, &[0.0, 1.0], &[1.0, 3.0], &case.p0, &options).unwrap(),
        "flat" => curve_fit_with_jacobian(
            model_flat,
            jac_flat,
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            &[1.0, 1.0, 5.0, 7.0, 8.0, 12.0],
            &case.p0,
            &options,
        )
        .unwrap(),
        other => panic!("unexpected model {other}"),
    }
}

fn assert_vec_close(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, label: &str, id: &str) {
    assert_eq!(actual.len(), expected.len(), "{id}: {label} length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if a == e || (a.is_nan() && e.is_nan()) {
            continue;
        }
        assert!(
            a.is_finite() && e.is_finite(),
            "{id}: {label}[{i}] non-finite mismatch {a} vs {e}"
        );
        let error = (a - e).abs();
        let bound = atol.max(rtol * a.abs().max(e.abs()));
        assert!(
            error <= bound,
            "{id}: {label}[{i}] {a:.17e} vs SciPy {e:.17e}, error {error:.3e} > {bound:.3e}"
        );
    }
}

#[test]
fn bounded_curve_fit_cases_match_scipy_1163() {
    let inputs = parse_inputs();
    let cases = parse_cases();
    assert!(cases.len() >= 11, "expected the bounded reference rows");
    for case in cases {
        let report = run_case(&case, &inputs);
        let bounded = case
            .lb
            .iter()
            .zip(&case.ub)
            .any(|(&lo, &hi)| lo != f64::NEG_INFINITY || hi != f64::INFINITY);
        let resolved_lm = match case.method.as_str() {
            "lm" => true,
            "trf" | "dogbox" => false,
            "default" => !bounded,
            other => panic!("unexpected method {other}"),
        };
        let (popt_rtol, pcov_rtol) = if resolved_lm {
            (POPT_LM_RTOL, PCOV_LM_RTOL)
        } else {
            (POPT_TRF_RTOL, PCOV_TRF_RTOL)
        };
        let popt_atol = if resolved_lm {
            ZERO_ATOL
        } else {
            POPT_TRF_ATOL
        };
        assert_vec_close(
            &report.popt,
            &case.popt,
            popt_rtol,
            popt_atol,
            "popt",
            &case.id,
        );
        let pcov_atol = if resolved_lm {
            ZERO_ATOL
        } else {
            PCOV_TRF_ATOL
        };
        assert_vec_close(
            &report.pcov,
            &case.pcov,
            pcov_rtol,
            pcov_atol,
            "pcov",
            &case.id,
        );
        if report.chisq != case.chisq {
            assert!(
                report.chisq.is_finite() && case.chisq.is_finite(),
                "{}: chisq non-finite mismatch {} vs SciPy {}",
                case.id,
                report.chisq,
                case.chisq
            );
            let chisq_bound = ZERO_ATOL.max(CHISQ_RTOL * report.chisq.abs().max(case.chisq.abs()));
            assert!(
                (report.chisq - case.chisq).abs() <= chisq_bound,
                "{}: chisq {} vs SciPy {}",
                case.id,
                report.chisq,
                case.chisq
            );
        }
        assert_eq!(
            report.covariance_indeterminate, case.indeterminate,
            "{}: indeterminate",
            case.id
        );
        for (i, (&value, (&lo, &hi))) in report
            .popt
            .iter()
            .zip(case.lb.iter().zip(&case.ub))
            .enumerate()
        {
            assert!(
                value >= lo - 1e-12 && value <= hi + 1e-12,
                "{}: popt[{i}] = {value} outside [{lo}, {hi}]",
                case.id
            );
        }
    }
}

#[test]
fn method_default_resolves_from_actual_bounds() {
    let data = parse_inputs();
    let physics = &data["physics_exp_decay"];
    let bounds = Bounds::new(vec![f64::NEG_INFINITY; 3], vec![f64::INFINITY; 3]).unwrap();
    let all_infinite = Options {
        solver: least_squares::Options {
            bounds: Some(bounds),
            ..least_squares::Options::default()
        },
        ..Options::default()
    };
    let report = curve_fit(
        model_exp_decay,
        &physics.x,
        &physics.y,
        &[1.0, 1.0, 1.0],
        &all_infinite,
    )
    .unwrap();
    assert_eq!(
        report.njev, None,
        "all-infinite bounds default to lm (finite differences give njev=None)"
    );

    let explicit_trf = Options {
        solver: least_squares::Options {
            method: Some(Method::TrustRegionReflective),
            bounds: Some(Bounds::new(vec![f64::NEG_INFINITY; 3], vec![f64::INFINITY; 3]).unwrap()),
            ..least_squares::Options::default()
        },
        ..Options::default()
    };
    let report = curve_fit(
        model_exp_decay,
        &physics.x,
        &physics.y,
        &[1.0, 1.0, 1.0],
        &explicit_trf,
    )
    .unwrap();
    assert!(
        report.njev.is_some(),
        "explicit trf reports njev even with finite differences"
    );
}

#[test]
fn explicit_lm_with_finite_bounds_is_rejected() {
    let options = Options {
        solver: least_squares::Options {
            method: Some(Method::LevenbergMarquardt),
            bounds: Some(Bounds::new(vec![0.0, 0.0], vec![1.0, 1.0]).unwrap()),
            ..least_squares::Options::default()
        },
        ..Options::default()
    };
    let error = curve_fit(
        model_linear,
        &[0.0, 1.0, 2.0],
        &[1.0, 2.0, 3.0],
        &[0.5, 0.0],
        &options,
    )
    .unwrap_err();
    assert_eq!(
        error,
        Error::Solver(least_squares::Error::InvalidOption(
            "method 'lm' does not support bounds"
        ))
    );
}

#[test]
fn model_dimension_error_aborts_before_spending_the_budget() {
    for method in [Method::TrustRegionReflective, Method::Dogbox] {
        let calls = Cell::new(0usize);
        let options = Options {
            solver: least_squares::Options {
                method: Some(method),
                bounds: Some(Bounds::new(vec![0.0, 0.0], vec![5.0, 5.0]).unwrap()),
                ..least_squares::Options::default()
            },
            ..Options::default()
        };
        let error = curve_fit(
            |xs: &[f64], _p: &[f64]| {
                calls.set(calls.get() + 1);
                vec![0.0; xs.len() + 1]
            },
            &[0.0, 1.0, 2.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 1.0],
            &options,
        )
        .unwrap_err();
        assert_eq!(
            error,
            Error::ModelDimension {
                expected: 3,
                actual: 4
            },
            "{method:?}: model dimension error"
        );
        assert_eq!(calls.get(), 1, "{method:?}: model must not be called again");
    }
}
