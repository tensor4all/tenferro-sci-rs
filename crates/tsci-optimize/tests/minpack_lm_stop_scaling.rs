//! Levenberg-Marquardt variable scaling, first-iteration radius and stop-code
//! priority against SciPy 1.16.3 (#289).
//!
//! The rows of `data/minpack/lm_stop_scaling.csv` are written by
//! `scripts/gen_minpack_lm_stop_scaling_reference.py`; the fixture README
//! describes the cases and the tolerance.

use tsci_optimize::least_squares;
use tsci_optimize::root::{self, Method};

const DATA: &str = include_str!("data/minpack/lm_stop_scaling.csv");
/// Points, per component, relative with a floor of one.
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
    match system {
        "rooted" => vec![
            x[0] * x[0] * x[0] + x[0] - 1.0 + SMALL * hinge_square(x[1]),
            SMALL * (hinge_square(x[1]) - 0.75 + x[0]),
        ],
        // The third variable is unused, so its column is zero from the start.
        "unused" => vec![
            (4.69 * x[0]).atan() + 1.4 * x[1],
            (4.69 * x[1]).atan() - 1.4 * x[0] * x[0] + 0.3,
            0.5,
        ],
        // A rejected first trial with zero actual reduction; the cosine between
        // the residual and the column is one over the constant.
        "offset_1e9" => vec![x[0] - 1.0, 1e9],
        "offset_1e18" => vec![x[0] - 1.0, 1e18],
        // With factor 1e-17 the first radius is below the spacing of doubles at x0.
        "short_step" => vec![x[0] - 1.000001],
        _ => panic!("unknown system {system}"),
    }
}

/// Column-major Jacobian.
fn jacobian(system: &str, x: &[f64]) -> Vec<f64> {
    match system {
        "rooted" => {
            let d = if x[1] > 0.0 { 2.0 * x[1] } else { 0.0 };
            vec![3.0 * x[0] * x[0] + 1.0, SMALL, SMALL * d, SMALL * d]
        }
        "unused" => vec![
            4.69 / (1.0 + 4.69 * 4.69 * x[0] * x[0]),
            -2.0 * 1.4 * x[0],
            0.0,
            1.4,
            4.69 / (1.0 + 4.69 * 4.69 * x[1] * x[1]),
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        "offset_1e9" | "offset_1e18" => vec![1.0, 0.0],
        "short_step" => vec![1.0],
        _ => panic!("unknown system {system}"),
    }
}

fn vector(cell: &str) -> Vec<f64> {
    cell.split(';').map(|v| v.parse().unwrap()).collect()
}

fn close(actual: &[f64], expected: &[f64]) -> Option<usize> {
    actual.iter().zip(expected).position(|(a, b)| {
        // Written this way so that a NaN counts as a mismatch.
        let near = (a - b).abs() <= POINT_TOL * b.abs().max(1.0);
        !near
    })
}

/// Runs the rows of one group and returns one message per mismatch.
fn check_group(data: &str, group: &str) -> Vec<String> {
    let mut failures = Vec::new();
    let mut rows = 0;
    for line in data.lines().filter(|line| !line.starts_with('#')).skip(1) {
        let cells: Vec<_> = line.split(',').collect();
        if cells[1] != group {
            continue;
        }
        rows += 1;
        let (id, system, api, mode) = (cells[0], cells[2], cells[3], cells[4]);
        let factor: f64 = cells[5].parse().unwrap();
        let zero = cells[6] == "zero";
        let max_nfev: Option<usize> = (cells[7] != "none").then(|| cells[7].parse().unwrap());
        let x0 = vector(cells[8]);
        let status: i32 = cells[9].parse().unwrap();
        let nfev: usize = cells[10].parse().unwrap();
        let x = vector(cells[11]);
        let expected = vector(cells[12]);

        let mut points = Vec::new();
        let fun = |x: &[f64]| {
            points.extend_from_slice(x);
            residual(system, x)
        };
        let jac = |x: &[f64]| jacobian(system, x);
        // `skip` counts the wrapper calls at x0 that precede the solver's own.
        let (actual_status, actual_nfev, actual_x, skip) = if api == "root" {
            let mut options = root::Options {
                max_nfev,
                factor,
                ..root::Options::default()
            };
            if zero {
                (options.ftol, options.xtol, options.gtol) = (0.0, 0.0, 0.0);
            }
            let report = match mode {
                "jac" => {
                    root::root_with_jacobian(fun, jac, &x0, Method::LevenbergMarquardt, &options)
                }
                "fd" => root::root(fun, &x0, Method::LevenbergMarquardt, &options),
                _ => panic!("unknown mode {mode}"),
            }
            .unwrap();
            // Without an explicit cap there are two wrapper calls at x0.
            let wrappers = if max_nfev.is_none() { 2 } else { 0 };
            (
                report.status.code(),
                report.nfev - wrappers,
                report.x,
                wrappers,
            )
        } else {
            let legacy = api == "leastsq";
            let mut options = if legacy {
                least_squares::Options::leastsq_default()
            } else {
                least_squares::Options::default()
            };
            options.max_nfev = max_nfev;
            options.factor = factor;
            if zero {
                (options.ftol, options.xtol, options.gtol) = (0.0, 0.0, 0.0);
            }
            assert_eq!(mode, "jac", "{id}");
            let report = if legacy {
                least_squares::leastsq_with_jacobian(fun, jac, &x0, &options)
            } else {
                least_squares::least_squares_with_jacobian(fun, jac, &x0, &options)
            }
            .unwrap();
            let status = if legacy {
                report.status.minpack_info()
            } else {
                report.status.code()
            };
            (status, report.nfev, report.x, 0)
        };

        if (actual_status, actual_nfev) != (status, nfev) {
            failures.push(format!(
                "{id}: status {actual_status} nfev {actual_nfev} vs SciPy {status} {nfev}"
            ));
        }
        if close(&actual_x, &x).is_some() {
            failures.push(format!("{id}: x {actual_x:?} vs SciPy {x:?}"));
        }
        // A fixed cap skips the wrapper calls, so both point lists start at the
        // solver's first call.
        let actual = &points[skip * x0.len()..];
        if let Some(index) = close(actual, &expected) {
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
fn lm_scaling_with_a_later_zero_column_follows_scipy() {
    let failures = check_group(DATA, "scale");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn lm_first_iteration_radius_follows_scipy() {
    let failures = check_group(DATA, "radius");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn lm_stop_code_priority_follows_scipy() {
    let failures = check_group(DATA, "stop");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Negative control: a changed reference value is reported.
#[test]
fn a_changed_reference_value_is_reported() {
    // The status of the first `scale` row, 3 in SciPy.
    let changed = DATA.replacen(",0.14;0.58,3,", ",0.14;0.58,2,", 1);
    assert_ne!(changed, DATA);
    assert!(!check_group(&changed, "scale").is_empty());
}
