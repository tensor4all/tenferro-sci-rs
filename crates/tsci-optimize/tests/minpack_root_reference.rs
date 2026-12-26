//! SciPy 1.16.3 references for `fsolve`, `root(method="hybr")`, and `root(method="lm")`.
//!
//! The pinned generator is `scripts/gen_minpack_root_reference.py`. MINPACK
//! statuses, call counts and analytic Jacobian counts are compared exactly
//! except on rows whose values depend on the last bits of the input:
//! - `root_lm_quadratic_fd` and `root_lm_quadratic_jac` stop on a tolerance
//!   boundary; their runs are checked against MINPACK's Levenberg-Marquardt
//!   stop rules (`minpack_common`), with no expected status and, for the
//!   finite-difference row, no expected count;
//! - the four `pressure` rows start from a singular Jacobian; their runs are
//!   checked against the `hybrd`/`hybrj` stop rules (`minpack_common/hybrid.rs`),
//!   with no expected status or count. Which root they reach depends on the
//!   same bits, so `x` must agree with any one of the equations' exact roots
//!   (`PRESSURE_ROOTS`) and the residual with zero.
//!
//! Wrapper callback counts follow the reference-data README. Floating-point
//! outputs use relative tolerance `1e-6` and absolute tolerance `1e-9` at zero.

#[path = "minpack_common/hybrid.rs"]
mod hybrid;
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

/// A residual or a column-major Jacobian.
type System = fn(&[f64]) -> Vec<f64>;

/// Runs the hybrid method, with `jacobian` if given, and records its calls.
fn record_hybrid(
    residual: System,
    jacobian: Option<System>,
    x0: &[f64],
    options: &Options,
    fsolve: bool,
) -> (root::Report, hybrid::Trace) {
    let trace = RefCell::new(hybrid::Trace::default());
    let fun = |x: &[f64]| {
        let values = residual(x);
        trace.borrow_mut().calls.push((x.to_vec(), values.clone()));
        values
    };
    let report = if let Some(jacobian) = jacobian {
        let jac = |x: &[f64]| {
            let matrix = jacobian(x);
            let mut trace = trace.borrow_mut();
            let before = trace.calls.len();
            trace.jacobians.push((before, x.to_vec(), matrix.clone()));
            matrix
        };
        if fsolve {
            root::fsolve_with_jacobian(fun, jac, x0, options)
        } else {
            root::root_with_jacobian(fun, jac, x0, Method::Hybrid, options)
        }
    } else if fsolve {
        root::fsolve(fun, x0, options)
    } else {
        root::root(fun, x0, Method::Hybrid, options)
    }
    .unwrap();
    (report, trace.into_inner())
}

/// Runs a pressure-network case and records its calls.
fn run_pressure(case: &Case) -> (root::Report, hybrid::Trace) {
    let jacobian = match case.jac.as_str() {
        "fd" => None,
        "jac" => Some(pressure_network_jac as System),
        _ => panic!("unknown pressure case: {case:?}"),
    };
    let fsolve = case.api == "fsolve";
    record_hybrid(pressure_network, jacobian, &case.x0, &options(case), fsolve)
}

/// Checks a hybrid run with `xtol` and otherwise default options against
/// MINPACK's stop rules (`minpack_common/hybrid.rs`).
fn replay_hybrid(
    analytic: bool,
    xtol: f64,
    trace: &hybrid::Trace,
    report: &root::Report,
) -> Result<usize, String> {
    let n = report.x.len();
    let fit = hybrid::Fit {
        xtol,
        analytic,
        startup: 3,
        maxfev: if analytic { 100 } else { 200 } * (n + 1),
    };
    let outcome = hybrid::Outcome {
        status: report.status.code(),
        x: &report.x,
        fun: &report.fun,
        nfev: report.nfev,
        njev: report.njev,
        function_evaluations: report.function_evaluations,
    };
    hybrid::replay(&fit, trace, &outcome)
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

/// The error of `actual` and the largest one accepted.
fn error_and_bound(actual: f64, expected: f64) -> (f64, f64) {
    let error = (actual - expected).abs();
    let bound = ZERO_ATOL.max(FLOAT_RTOL * actual.abs().max(expected.abs()));
    (error, bound)
}

fn assert_close(actual: f64, expected: f64, label: &str, id: &str) {
    let (error, bound) = error_and_bound(actual, expected);
    assert!(
        error <= bound,
        "{id}: {label} {actual:.17e} vs SciPy {expected:.17e}, error {error:.3e} > {bound:.3e}"
    );
}

/// Every real root of `pressure_network`. The first three equations give
/// `|x_i| = c` for all `i`. With `k` of the four signs negative the last gives
/// `(4 - 2k) c = 4`, and `c >= 0` leaves `k = 0` with `c = 1` and `k = 1` with
/// `c = 2`.
const PRESSURE_ROOTS: [[f64; 4]; 5] = [
    [1.0, 1.0, 1.0, 1.0],
    [-2.0, 2.0, 2.0, 2.0],
    [2.0, -2.0, 2.0, 2.0],
    [2.0, 2.0, -2.0, 2.0],
    [2.0, 2.0, 2.0, -2.0],
];

/// Whether all components of `x` agree with the same pressure-network root.
fn agrees_with_a_pressure_root(x: &[f64]) -> bool {
    PRESSURE_ROOTS.iter().any(|root| {
        x.len() == root.len()
            && x.iter().zip(root).all(|(&actual, &expected)| {
                let (error, bound) = error_and_bound(actual, expected);
                error <= bound
            })
    })
}

/// Runs a pressure-network case and checks the run against MINPACK's stop rules
/// and its result against the exact roots.
fn check_pressure(case: &Case) {
    let (report, trace) = run_pressure(case);
    let id = format!("{} from {:?}", case.id, case.x0);
    replay_hybrid(case.jac == "jac", Options::default().xtol, &trace, &report)
        .unwrap_or_else(|error| panic!("{id}: {error}"));
    assert_eq!(report.success, report.status.code() == 1, "{id}: success");
    assert!(
        agrees_with_a_pressure_root(&report.x),
        "{id}: x {:?} is not a root",
        report.x
    );
    for (i, &actual) in report.fun.iter().enumerate() {
        assert_close(actual, 0.0, &format!("fun[{i}]"), &id);
    }
}

/// The status and count checks of the rows other than the pressure network.
fn assert_row(case: &Case, calls: &Calls, report: &root::Report) {
    if matches!(
        case.id.as_str(),
        "root_lm_quadratic_fd" | "root_lm_quadratic_jac"
    ) {
        assert_replays(case, calls, report);
    } else {
        assert_eq!(report.status.code(), case.status, "{}: status", case.id);
    }
    assert_eq!(report.success, case.success, "{}: success", case.id);
    if case.id == "root_hybr_maxfev" {
        // Keep the generated CSV as SciPy's raw wrapper reference. Rust's
        // explicit cap counts callbacks from the public entry point.
        assert_eq!(report.nfev, 1, "{}: capped callback nfev", case.id);
    } else if case.id != "root_lm_quadratic_fd" {
        assert_eq!(report.nfev, case.nfev, "{}: callback nfev", case.id);
    }
    assert_eq!(
        report.function_evaluations, report.nfev,
        "{}: actual callback calls",
        case.id
    );
    assert_eq!(report.njev, case.njev, "{}: njev", case.id);
}

#[test]
fn scipy_root_methods_match_solution_status_and_wrapper_counts() {
    for case in parse_cases() {
        if case.id.contains("_pressure_") {
            check_pressure(&case);
            continue;
        }
        let (report, calls) = run(&case);
        assert_row(&case, &calls, &report);

        for (i, (&actual, &expected)) in report.x.iter().zip(&case.x).enumerate() {
            assert_close(actual, expected, &format!("x[{i}]"), &case.id);
        }
        for (i, (&actual, &expected)) in report.fun.iter().zip(&case.fun).enumerate() {
            assert_close(actual, expected, &format!("fun[{i}]"), &case.id);
        }
    }
}

/// The pressure rows from starts moved by a few ulps, which change the path and
/// with it the root and the call count. With colmat 0.37.0 on the development
/// host both kinds of root occur here with both Jacobians; neither the root nor
/// the count of a start is expected.
#[test]
fn hybrid_pressure_rows_hold_from_neighbouring_starts() {
    let moved = |ulps: i64| f64::from_bits(2.0f64.to_bits().wrapping_add_signed(ulps));
    for mut case in parse_cases() {
        if !case.id.contains("_pressure_") {
            continue;
        }
        for (i, j) in [(1, 0), (1, -1), (-4, 0), (-4, 1), (-2, -2), (1, 4)] {
            case.x0 = vec![moved(i), 0.0, moved(j), 0.0];
            check_pressure(&case);
        }
    }
}

/// The root check accepts SciPy's rows and every exact root, and nothing else.
#[test]
fn pressure_root_check_accepts_only_exact_roots() {
    for case in parse_cases() {
        if case.id.contains("_pressure_") {
            assert!(agrees_with_a_pressure_root(&case.x), "{}", case.id);
        }
    }
    for root in PRESSURE_ROOTS {
        assert_eq!(pressure_network(&root), [0.0; 4], "{root:?}");
        assert!(agrees_with_a_pressure_root(&root), "{root:?}");
    }
    for x in [
        [2.0, 2.0, -2.0, -2.0],
        [1.0, 1.0, 1.0, 1.00001],
        // Components of two different roots.
        [1.0, 1.0, 1.0, -2.0],
        [2.0, 2.0, 2.0, 1.0],
    ] {
        assert!(!agrees_with_a_pressure_root(&x), "{x:?}");
    }
}

/// The stop codes 2 to 5, which the pressure rows do not reach.
#[test]
fn hybrid_replay_follows_the_other_stop_codes() {
    let cube: (System, System) = (|x| vec![x[0] * x[0] * x[0]], |x| vec![3.0 * x[0] * x[0]]);
    let square_plus_one: (System, System) = (|x| vec![x[0] * x[0] + 1.0], |x| vec![2.0 * x[0]]);
    // No binary64 number squares to exactly 2, so `xtol = 0` is never met.
    let square_minus_two: (System, System) = (|x| vec![x[0] * x[0] - 2.0], |x| vec![2.0 * x[0]]);
    let default = Options::default().xtol;
    for ((residual, jacobian), x0, xtol, status) in [
        (cube, 1.0, 0.0, 2),
        (square_minus_two, 1.5, 0.0, 3),
        (square_plus_one, 0.5, default, 4),
        (square_plus_one, 1.0, default, 5),
        // A small start, where the first radius `100 ||D x0||` cuts the step.
        (square_plus_one, 0.001, default, 5),
    ] {
        for jacobian in [None, Some(jacobian)] {
            let options = Options {
                xtol,
                ..Options::default()
            };
            let (report, trace) = record_hybrid(residual, jacobian, &[x0], &options, false);
            let label = format!("x0 {x0}, xtol {xtol}, jac {}", jacobian.is_some());
            assert_eq!(report.status.code(), status, "{label}");
            replay_hybrid(jacobian.is_some(), xtol, &trace, &report)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
        }
    }
}

/// The replay rejects a pressure run that stops early or late, or miscounts.
#[test]
fn hybrid_replay_rejects_truncated_extended_and_miscounted_runs() {
    let xtol = Options::default().xtol;
    let rows = parse_cases();
    let rows = rows.iter().filter(|case| case.id.contains("_pressure_"));
    for case in rows {
        let analytic = case.jac == "jac";
        let (report, trace) = run_pressure(case);
        let rejected = |trace: &hybrid::Trace, report: &root::Report, reason: &str| {
            let error = replay_hybrid(analytic, xtol, trace, report).unwrap_err();
            assert!(error.contains(reason), "{}: {error}", case.id);
        };

        let (mut short, mut counts) = (trace.clone(), report.clone());
        short.calls.pop();
        counts.nfev -= 1;
        counts.function_evaluations -= 1;
        rejected(&short, &counts, "stopped although no test holds");

        let (mut long, mut counts) = (trace.clone(), report.clone());
        long.calls.extend(trace.calls.last().cloned());
        counts.nfev += 1;
        counts.function_evaluations += 1;
        rejected(&long, &counts, "went on after code");

        let mut counts = report.clone();
        counts.nfev += 1;
        rejected(&trace, &counts, "nfev");

        let mut counts = report.clone();
        counts.njev = Some(counts.njev.map_or(1, |njev| njev + 1));
        rejected(&trace, &counts, "njev");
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
