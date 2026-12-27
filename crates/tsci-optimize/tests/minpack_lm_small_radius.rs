//! `leastsq` with a damping far larger than `R`, against SciPy 1.16.3 (#307).
//!
//! References: `scripts/gen_minpack_lm_small_radius_reference.py`. Each run
//! starts at zero and stops after one trial, so `x` is the damped step itself.
//!
//! Tolerance, relative to the largest component: the damping dominates the
//! damped matrix, so the step is well conditioned. MINPACK's Givens elimination
//! and the pivoted Householder QR each keep the row-wise bound
//! `8 n^2 eps = 32 eps`, and the same again is allowed for the value of `par`:
//! `128 eps` in total.

use tsci_optimize::least_squares::{self, Options};

const DATA: &str = include_str!("data/minpack/lm_small_radius.csv");

fn fun(system: &str, x: &[f64]) -> Vec<f64> {
    let (a, b) = (x[0], x[1]);
    match system {
        "linear" => vec![
            a + 2.0 * b - 1.0,
            3.0 * a + 4.0 * b - 2.0,
            5.0 * a + 7.0 * b - 3.0,
        ],
        "coupled" => vec![10.0 * (b - a * a) + 1.0, 1.0 - a - 3.0 * b],
        _ => panic!("unknown system {system}"),
    }
}

/// Column-major Jacobian.
fn jac(system: &str, x: &[f64]) -> Vec<f64> {
    match system {
        "linear" => vec![1.0, 3.0, 5.0, 2.0, 4.0, 7.0],
        "coupled" => vec![-20.0 * x[0], -1.0, 10.0, -3.0],
        _ => panic!("unknown system {system}"),
    }
}

#[test]
fn first_step_of_a_small_trust_radius_matches_scipy() {
    let mut failures = Vec::new();
    let mut rows = 0;
    for line in DATA.lines().filter(|line| !line.starts_with('#')).skip(1) {
        let [id, system, factor, status, nfev, x] = line.split(',').collect::<Vec<_>>()[..] else {
            panic!("bad row {line}");
        };
        let expected: Vec<f64> = x.split(';').map(|v| v.parse().unwrap()).collect();
        let options = Options {
            factor: factor.parse().unwrap(),
            max_nfev: Some(2),
            ..Options::leastsq_default()
        };
        let report = least_squares::leastsq_with_jacobian(
            |x: &[f64]| fun(system, x),
            |x: &[f64]| jac(system, x),
            &[0.0, 0.0],
            &options,
        )
        .unwrap();
        assert_eq!(
            report.status.minpack_info(),
            status.parse::<i32>().unwrap(),
            "{id}"
        );
        assert_eq!(report.nfev, nfev.parse::<usize>().unwrap(), "{id}");

        let scale = expected.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
        let error = report
            .x
            .iter()
            .zip(&expected)
            .fold(0.0_f64, |max, (a, e)| max.max((a - e).abs()));
        let fraction = error / (128.0 * f64::EPSILON * scale);
        println!("{id}: error / tolerance {fraction:.3e}");
        if fraction.is_nan() || fraction > 1.0 {
            failures.push(format!("{id}: {fraction:.3e}"));
        }
        rows += 1;
    }
    assert_eq!(rows, 6);
    assert!(failures.is_empty(), "{failures:?}");
}
