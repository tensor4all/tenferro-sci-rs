//! `make_smoothing_spline` against high-precision references, where SciPy's `f64` system has lost some or all digits: large
//! penalties, nearly coincident abscissae, strongly graded grids and extreme scales.
//!
//! The rows of `tests/data/bspline/smoothing_exact.csv` are written by
//! `scripts/gen_interpolate_smoothing_exact_reference.py` from Reinsch's equations with 120 and 160 digits.
//!
//! The error of the B-spline coefficients, relative to the largest one, is bounded by `K (n eps + s)`, with `s` the recorded
//! change of the exact result when the inputs move by one unit in the last place. The bound does not depend on the size of
//! the penalty otherwise. `K = 64` was set from the measured worst ratio, which the test prints, with at least a factor 4
//! of headroom.

use std::collections::HashMap;

use tsci_interpolate::{make_smoothing_spline, smoothing_spline_gcv_lambda};

const K: f64 = 64.0;

struct Row(HashMap<String, String>);

impl Row {
    fn get(&self, key: &str) -> &str {
        &self.0[key]
    }

    fn values(&self, key: &str) -> Vec<f64> {
        self.get(key)
            .split(';')
            .map(|v| v.parse().unwrap())
            .collect()
    }
}

fn rows() -> Vec<Row> {
    let text = include_str!("data/bspline/smoothing_exact.csv");
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    lines
        .map(|line| {
            let cells: Vec<&str> = line.split(',').collect();
            assert_eq!(cells.len(), header.len());
            Row(header
                .iter()
                .zip(cells)
                .map(|(h, c)| (h.to_string(), c.to_string()))
                .collect())
        })
        .collect()
}

/// `max |got - want| / max |want|`; infinite if a value is not finite.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    if got.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0.0f64, |m, (g, w)| m.max((g - w).abs()))
        / scale
}

#[test]
fn coefficients_match_the_high_precision_solution_for_every_penalty() {
    let (mut largest, mut worst, mut failures) = (0.0f64, (0.0, String::new()), Vec::new());
    let rows = rows();
    for r in &rows {
        let (x, w, y) = (r.values("x"), r.values("w"), r.values("y"));
        let lam = r.values("lam")[0];
        let error = match make_smoothing_spline(&x, &y, &[], Some(&w), Some(lam)) {
            Ok(s) => relative_error(s.coefficients(), &r.values("out_c")),
            Err(_) => f64::INFINITY,
        };
        largest = largest.max(error);
        let bound = K * (x.len() as f64 * f64::EPSILON + r.values("sens_c")[0]);
        if error / bound > worst.0 {
            worst = (error / bound, r.get("id").to_string());
        }
        if error > bound {
            failures.push(format!("{}: {error:.1e} > {bound:.1e}", r.get("id")));
        }
    }
    eprintln!(
        "{} rows, largest relative error {largest:.2e}, worst error / bound {:.3} ({})",
        rows.len(),
        worst.0,
        worst.1
    );
    assert!(
        failures.is_empty(),
        "{} rows: {failures:#?}",
        failures.len()
    );
}

#[test]
fn gcv_lambda_is_the_minimizer_of_the_exact_criterion() {
    let (mut checked, mut worst, mut failures) = (0, 0.0f64, Vec::new());
    for r in rows().iter().filter(|r| !r.get("lam_tol").is_empty()) {
        let (x, w, y) = (r.values("x"), r.values("w"), r.values("y"));
        let (want, tolerance) = (r.values("lam")[0], r.values("lam_tol")[0]);
        checked += 1;
        match smoothing_spline_gcv_lambda(&x, &y, &[], Some(&w)) {
            Ok(got) if (got[0] - want).abs() <= tolerance => {
                worst = worst.max((got[0] - want).abs() / tolerance);
            }
            got => failures.push(format!(
                "{}: {got:?}, want {want:e} +- {tolerance:e}",
                r.get("id")
            )),
        }
    }
    eprintln!("{checked} GCV rows, worst ratio to the tolerance {worst:.2e}");
    assert!(checked >= 13, "{checked}");
    assert!(
        failures.is_empty(),
        "{} rows: {failures:#?}",
        failures.len()
    );
}
