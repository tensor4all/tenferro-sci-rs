//! Hybrid variable scaling and stop-code priority against SciPy 1.16.3 (#279).
//!
//! The rows of `data/minpack/hybrid_stop_scaling.csv` are written by
//! `scripts/gen_minpack_hybrid_stop_scaling_reference.py`; the fixture README
//! describes the cases and derives the tolerance.

use tsci_optimize::root::{self, Method, Options};

const DATA: &str = include_str!("data/minpack/hybrid_stop_scaling.csv");
/// Evaluation points, per component, relative with a floor of one.
const POINT_TOL: f64 = 1e-6;
const SMALL: f64 = 1e-3;

fn hinge_square(x1: f64) -> f64 {
    if x1 > 0.0 {
        x1 * x1
    } else {
        0.0
    }
}

fn residual(system: &str, x: &[f64]) -> Vec<f64> {
    let cubic = |x: &[f64]| x[0] * x[0] * x[0] + x[0] - 1.0 + SMALL * hinge_square(x[1]);
    match system {
        "rooted" => vec![cubic(x), SMALL * (hinge_square(x[1]) - 0.75 + x[0])],
        "rootless" => vec![cubic(x), SMALL * (hinge_square(x[1]) - 0.25) + SMALL * x[0]],
        "square_plus_one" => vec![x[0] * x[0] + 1.0],
        "fourth_plus_one" => vec![x[0] * x[0] * x[0] * x[0] + 1.0],
        "square_plus_hundredth" => vec![x[0] * x[0] + 0.01],
        _ => panic!("unknown system {system}"),
    }
}

/// Column-major Jacobian.
fn jacobian(system: &str, x: &[f64]) -> Vec<f64> {
    match system {
        "rooted" | "rootless" => {
            let d = if x[1] > 0.0 { 2.0 * x[1] } else { 0.0 };
            vec![3.0 * x[0] * x[0] + 1.0, SMALL, SMALL * d, SMALL * d]
        }
        "square_plus_one" | "square_plus_hundredth" => vec![2.0 * x[0]],
        "fourth_plus_one" => vec![4.0 * x[0] * x[0] * x[0]],
        _ => panic!("unknown system {system}"),
    }
}

fn vector(cell: &str) -> Vec<f64> {
    cell.split(';').map(|v| v.parse().unwrap()).collect()
}

/// Runs the rows of one group and returns one message per mismatch.
fn check_group(group: &str) -> Vec<String> {
    let mut failures = Vec::new();
    let mut rows = 0;
    for line in DATA.lines().filter(|line| !line.starts_with('#')).skip(1) {
        let cells: Vec<_> = line.split(',').collect();
        if cells[1] != group {
            continue;
        }
        rows += 1;
        let (id, system, mode) = (cells[0], cells[2], cells[3]);
        let max_nfev: Option<usize> = (cells[4] != "none").then(|| cells[4].parse().unwrap());
        let x0 = vector(cells[5]);
        let status: i32 = cells[6].parse().unwrap();
        let success = cells[7] == "1";
        let options = Options {
            max_nfev,
            ..Options::default()
        };
        let mut points = Vec::new();
        let fun = |x: &[f64]| {
            points.extend_from_slice(x);
            residual(system, x)
        };
        let report = match mode {
            "fd" => root::root(fun, &x0, Method::Hybrid, &options),
            "jac" => root::root_with_jacobian(
                fun,
                |x: &[f64]| jacobian(system, x),
                &x0,
                Method::Hybrid,
                &options,
            ),
            _ => panic!("unknown mode {mode}"),
        }
        .unwrap();

        if (report.status.code(), report.success) != (status, success) {
            failures.push(format!(
                "{id}: status {} success {} vs SciPy {status} {success}",
                report.status.code(),
                report.success
            ));
        }
        if cells[8] == "none" {
            continue;
        }
        // Without an explicit cap both sides make two wrapper calls at x0; an
        // explicit cap skips them here and SciPy does not count them.
        let calls: usize = cells[8].parse().unwrap();
        let (expected_nfev, skip) = match max_nfev {
            None => (calls, 2 * x0.len()),
            Some(_) => (calls - 2, 0),
        };
        if report.nfev != expected_nfev {
            failures.push(format!(
                "{id}: nfev {} vs SciPy {expected_nfev}",
                report.nfev
            ));
        }
        let expected = vector(cells[9]);
        let actual = &points[skip..];
        let first = actual.iter().zip(&expected).position(|(a, b)| {
            // Written this way so that a NaN counts as a mismatch.
            let close = (a - b).abs() <= POINT_TOL * b.abs().max(1.0);
            !close
        });
        if let Some(index) = first {
            failures.push(format!(
                "{id}: evaluation {} component {} is {:e} vs SciPy {:e}",
                index / x0.len(),
                index % x0.len(),
                actual[index],
                expected[index]
            ));
        }
        if actual.len() != expected.len() {
            failures.push(format!(
                "{id}: {} evaluation points vs SciPy {}",
                actual.len() / x0.len(),
                expected.len() / x0.len()
            ));
        }
    }
    assert!(rows > 0, "no rows in group {group}");
    failures
}

#[test]
fn hybrid_scaling_with_a_later_zero_column_follows_scipy() {
    let failures = check_group("path");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn hybrid_reports_no_convergence_on_the_rootless_system() {
    let failures = check_group("no_root");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn hybrid_stop_code_priority_follows_scipy() {
    let failures = check_group("stop");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
