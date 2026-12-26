//! SciPy 1.16.3 references for `fsolve`, `root(method="hybr")`, and `root(method="lm")`.
//!
//! The pinned generator is `scripts/gen_minpack_root_reference.py`. MINPACK
//! statuses and analytic Jacobian counts are compared exactly except for the
//! noisy fits that stop on a tolerance boundary (`root_lm_quadratic_fd`,
//! `root_lm_quadratic_jac`): their runs are checked against MINPACK's stop
//! rules (`minpack_common`), with no expected status and, for the
//! finite-difference row, no expected count. Wrapper callback counts use the
//! measured deltas
//! in the reference-data README; the pressure-network finite-difference rows
//! accept the two measured values (colmat 0.34.0 and 0.36.0). Floating-point
//! outputs use relative tolerance `1e-6` and absolute tolerance `1e-9` at zero.

mod minpack_common;

use std::cell::RefCell;

use minpack_common::{replay, Calls, Fit, Outcome};
use tsci_optimize::root::{self, Method, Options};

const DATA: &str = include_str!("data/minpack/root.csv");
const FLOAT_RTOL: f64 = 1e-6;
const ZERO_ATOL: f64 = 1e-9;

#[derive(Debug)]
struct Case {
    id: String,
    api: String,
    jac: String,
    options: String,
    x0: Vec<f64>,
    status: i32,
    success: bool,
    nfev: usize,
    njev: Option<usize>,
    x: Vec<f64>,
    fun: Vec<f64>,
}

fn parse_vector(value: &str) -> Vec<f64> {
    value
        .split(';')
        .map(|x| x.parse().expect("valid vector cell"))
        .collect()
}

fn parse_cases() -> Vec<Case> {
    let mut lines = DATA.lines().filter(|line| !line.starts_with('#'));
    let header: Vec<_> = lines
        .next()
        .expect("root reference CSV header")
        .split(',')
        .collect();
    lines
        .map(|line| {
            let cells: Vec<_> = line.split(',').collect();
            assert_eq!(cells.len(), header.len());
            let row = |name: &str| cells[header.iter().position(|key| *key == name).unwrap()];
            Case {
                id: row("id").to_owned(),
                api: row("api").to_owned(),
                jac: row("jac").to_owned(),
                options: row("options").to_owned(),
                x0: parse_vector(row("x0")),
                status: row("status").parse().unwrap(),
                success: row("success").parse::<u8>().unwrap() == 1,
                nfev: row("nfev").parse().unwrap(),
                njev: (row("njev") != "none").then(|| row("njev").parse().unwrap()),
                x: parse_vector(row("x")),
                fun: parse_vector(row("fun")),
            }
        })
        .collect()
}

fn rosenbrock(x: &[f64]) -> Vec<f64> {
    vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]
}

fn rosenbrock_jac(x: &[f64]) -> Vec<f64> {
    vec![-20.0 * x[0], -1.0, 10.0, 0.0]
}

fn pressure_network(x: &[f64]) -> Vec<f64> {
    let pressure: Vec<_> = x.iter().map(|q| 0.5 * q * q).collect();
    vec![
        pressure[1] - pressure[0],
        pressure[2] - pressure[0],
        pressure[3] - pressure[0],
        x.iter().sum::<f64>() - 4.0,
    ]
}

fn pressure_network_jac(_x: &[f64]) -> Vec<f64> {
    // SciPy test_minpack.py TestFSolve returns this zero pressure block.
    // Flatten the same matrix in the public column-major Jacobian layout.
    vec![
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn quadratic_data() -> (Vec<f64>, Vec<f64>) {
    let mut lines = include_str!("data/minpack/quadratic_fit.csv")
        .lines()
        .filter(|line| !line.starts_with('#'));
    let _header = lines.next().expect("quadratic CSV header");
    let row = lines.next().expect("quadratic data row");
    let (x, y) = row.split_once(',').expect("two quadratic data columns");
    (parse_vector(x), parse_vector(y))
}

fn quadratic(x: &[f64]) -> Vec<f64> {
    let (x_data, y_data) = quadratic_data();
    x_data
        .iter()
        .zip(y_data)
        .map(|(&x_data, y)| y - (x[0] * (x_data * x_data) + x[1] * x_data + x[2]))
        .collect()
}

fn quadratic_jac(_x: &[f64]) -> Vec<f64> {
    let (x_data, _) = quadratic_data();
    let m = x_data.len();
    let mut jac = Vec::with_capacity(m * 3);
    jac.extend(x_data.iter().map(|x| -x * x));
    jac.extend(x_data.iter().map(|x| -x));
    jac.extend(std::iter::repeat_n(-1.0, m));
    jac
}

fn options(case: &Case) -> Options {
    if case.options == "maxfev=1" {
        Options {
            max_nfev: Some(1),
            ..Options::default()
        }
    } else {
        Options::default()
    }
}

/// Checks a noisy-fit run against MINPACK's stop rules (`minpack_common`).
fn assert_replays(case: &Case, calls: &Calls, report: &root::Report) {
    // `root(method="lm")` runs with `leastsq`'s tolerances.
    let tolerances = tsci_optimize::least_squares::Options::leastsq_default();
    let fit = Fit {
        least_squares: false,
        ftol: tolerances.ftol,
        xtol: tolerances.xtol,
        gtol: tolerances.gtol,
        jacobian: (case.jac == "jac").then_some(&quadratic_jac),
        startup: 3,
    };
    let outcome = Outcome {
        status: report.status.code(),
        x: &report.x,
        nfev: report.nfev,
        function_evaluations: report.function_evaluations,
    };
    replay(&fit, calls, &outcome).unwrap_or_else(|error| panic!("{}: {error}", case.id));
}

/// The report, and the residual calls of the noisy-fit rows.
fn run(case: &Case) -> (root::Report, Calls) {
    let options = options(case);
    let calls = RefCell::new(Calls::new());
    let recorded = |x: &[f64]| {
        let residual = quadratic(x);
        calls.borrow_mut().push((x.to_vec(), residual.clone()));
        residual
    };
    let report = match (case.api.as_str(), case.id.as_str(), case.jac.as_str()) {
        ("fsolve", "fsolve_pressure_fd", "fd") => {
            root::fsolve(pressure_network, &case.x0, &options).unwrap()
        }
        ("fsolve", "fsolve_pressure_jac", "jac") => {
            root::fsolve_with_jacobian(pressure_network, pressure_network_jac, &case.x0, &options)
                .unwrap()
        }
        ("root_hybr", "root_hybr_pressure_fd", "fd") => {
            root::root(pressure_network, &case.x0, Method::Hybrid, &options).unwrap()
        }
        ("root_hybr", "root_hybr_pressure_jac", "jac") => root::root_with_jacobian(
            pressure_network,
            pressure_network_jac,
            &case.x0,
            Method::Hybrid,
            &options,
        )
        .unwrap(),
        ("root_hybr", "root_hybr_rosen_fd", "fd") => {
            root::root(rosenbrock, &case.x0, Method::Hybrid, &options).unwrap()
        }
        ("root_hybr", "root_hybr_rosen_jac" | "root_hybr_maxfev", "jac") => {
            root::root_with_jacobian(
                rosenbrock,
                rosenbrock_jac,
                &case.x0,
                Method::Hybrid,
                &options,
            )
            .unwrap()
        }
        ("root_lm", "root_lm_rosen_fd", "fd") => {
            root::root(rosenbrock, &case.x0, Method::LevenbergMarquardt, &options).unwrap()
        }
        ("root_lm", "root_lm_rosen_jac", "jac") => root::root_with_jacobian(
            rosenbrock,
            rosenbrock_jac,
            &case.x0,
            Method::LevenbergMarquardt,
            &options,
        )
        .unwrap(),
        ("root_lm", "root_lm_quadratic_fd", "fd") => {
            root::root(recorded, &case.x0, Method::LevenbergMarquardt, &options).unwrap()
        }
        ("root_lm", "root_lm_quadratic_jac", "jac") => root::root_with_jacobian(
            recorded,
            quadratic_jac,
            &case.x0,
            Method::LevenbergMarquardt,
            &options,
        )
        .unwrap(),
        _ => panic!("unknown generated root case: {case:?}"),
    };
    (report, calls.into_inner())
}

fn assert_close(actual: f64, expected: f64, label: &str, id: &str) {
    let error = (actual - expected).abs();
    let bound = ZERO_ATOL.max(FLOAT_RTOL * actual.abs().max(expected.abs()));
    assert!(
        error <= bound,
        "{id}: {label} {actual:.17e} vs SciPy {expected:.17e}, error {error:.3e} > {bound:.3e}"
    );
}

/// Accepted differences of the callback `nfev` from SciPy's.
///
/// The pressure-network finite-difference rows start from a Jacobian with a
/// null direction, so the last bits of the colmat QR decide the first
/// trust-region trial. `-5` is the count with colmat 0.34.0 (9 trial points);
/// `+4` is the count with colmat 0.36.0 (14 trial points and one extra
/// finite-difference Jacobian). Both are accepted because the QR rounding can
/// differ between CPUs; the fixture README has the trace.
fn hybrid_nfev_deltas(id: &str) -> &'static [isize] {
    match id {
        "fsolve_pressure_fd" | "root_hybr_pressure_fd" => &[-5, 4],
        _ => &[0],
    }
}

#[test]
fn scipy_root_methods_match_solution_status_and_wrapper_counts() {
    for case in parse_cases() {
        let (report, calls) = run(&case);
        let noisy = matches!(
            case.id.as_str(),
            "root_lm_quadratic_fd" | "root_lm_quadratic_jac"
        );
        if noisy {
            assert_replays(&case, &calls, &report);
        } else {
            assert_eq!(report.status.code(), case.status, "{}: status", case.id);
        }
        assert_eq!(report.success, case.success, "{}: success", case.id);
        if case.id == "root_hybr_maxfev" {
            // Keep the generated CSV as SciPy's raw wrapper reference. Rust's
            // explicit cap counts callbacks from the public entry point.
            assert_eq!(report.nfev, 1, "{}: capped callback nfev", case.id);
        } else if case.id != "root_lm_quadratic_fd" {
            let accepted: Vec<usize> = hybrid_nfev_deltas(&case.id)
                .iter()
                .map(|delta| (case.nfev as isize + delta) as usize)
                .collect();
            assert!(
                accepted.contains(&report.nfev),
                "{}: callback nfev {} is not one of {accepted:?}",
                case.id,
                report.nfev
            );
        }
        assert_eq!(
            report.function_evaluations, report.nfev,
            "{}: actual callback calls",
            case.id
        );
        assert_eq!(report.njev, case.njev, "{}: njev", case.id);

        for (i, (&actual, &expected)) in report.x.iter().zip(&case.x).enumerate() {
            assert_close(actual, expected, &format!("x[{i}]"), &case.id);
        }
        for (i, (&actual, &expected)) in report.fun.iter().zip(&case.fun).enumerate() {
            assert_close(actual, expected, &format!("fun[{i}]"), &case.id);
        }
    }
}

#[test]
fn hybrid_counts_both_wrapper_startup_callbacks() {
    let mut calls = Vec::new();
    let report = root::fsolve_with_jacobian(
        |x| {
            calls.push(x.to_vec());
            vec![x[0] - 1.0]
        },
        |_| vec![1.0],
        &[0.0],
        &Options::default(),
    )
    .unwrap();

    assert_eq!(&calls[..3], &[vec![0.0], vec![0.0], vec![0.0]]);
    assert_eq!(calls.last(), Some(&vec![1.0]));
    assert_eq!(report.nfev, calls.len());
    assert_eq!(report.function_evaluations, calls.len());
}

#[test]
fn root_lm_accepts_positive_subnormal_minpack_diagonal_scales() {
    let diag = 1e-320;
    assert!(diag > 0.0 && diag < f64::MIN_POSITIVE);
    assert!(diag.recip().is_infinite());
    let options = Options {
        diag: Some(vec![diag]),
        ..Options::default()
    };

    let finite_difference = root::root(
        |x: &[f64]| vec![x[0] - 2.0],
        &[1.0],
        Method::LevenbergMarquardt,
        &options,
    )
    .unwrap();
    assert_eq!(finite_difference.status.code(), 4);
    assert!((finite_difference.x[0] - 2.0).abs() <= 1e-12);
    assert!(finite_difference.fun[0].abs() <= 1e-12);

    let analytic = root::root_with_jacobian(
        |x: &[f64]| vec![x[0] - 2.0],
        |_x: &[f64]| vec![1.0],
        &[1.0],
        Method::LevenbergMarquardt,
        &options,
    )
    .unwrap();
    assert_eq!(analytic.status.code(), 4);
    assert!((analytic.x[0] - 2.0).abs() <= 1e-12);
    assert!(analytic.fun[0].abs() <= 1e-12);
}
