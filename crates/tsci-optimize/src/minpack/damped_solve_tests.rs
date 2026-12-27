//! The damped solve of the LM loop against exact references (#307).
//!
//! Independent of any port. `scripts/gen_minpack_lm_damped_solve_reference.py`
//! writes the rows and derives each tolerance from the row-wise backward error
//! of Householder QR and the conditioning of the damped problem.

use super::DampedSolve;
use colmat::mat::MatRef;

const ROWS: &str = include_str!("../../tests/data/minpack/lm_damped_solve.txt");

fn floats(cell: &str) -> Vec<f64> {
    cell.split(';').map(|v| v.parse().unwrap()).collect()
}

/// Error as a fraction of the tolerance; above one is a failure.
fn fraction(actual: f64, expected: f64, tolerance: f64) -> f64 {
    let error = (actual - expected).abs();
    if error == 0.0 {
        0.0
    } else if error.is_nan() || tolerance == 0.0 {
        f64::INFINITY
    } else {
        error / tolerance
    }
}

#[test]
fn damped_solve_matches_exact_references() {
    let mut failures = Vec::new();
    let mut worst = [(0.0_f64, ""), (0.0_f64, "")];
    let mut rows = 0;
    for line in ROWS.lines().filter(|line| !line.starts_with('#')) {
        let cells: Vec<&str> = line.split('|').collect();
        let [name, r, d, b, c, y, y_tol, t, t_tol] = cells[..] else {
            panic!("bad row {line}");
        };
        let [r, d, b, c, y, y_tol] = [r, d, b, c, y, y_tol].map(floats);
        let n = d.len();
        let solve = DampedSolve::new(MatRef::from_column_major_slice(&r, n, n), &d, &b);
        let y_fraction = (0..n)
            .map(|i| fraction(solve.y[i], y[i], y_tol[i]))
            .fold(0.0, f64::max);
        let t_fraction = fraction(solve.inverse_norm(&c), floats(t)[0], floats(t_tol)[0]);
        for (slot, value) in worst.iter_mut().zip([y_fraction, t_fraction]) {
            if value > slot.0 {
                *slot = (value, name);
            }
        }
        if y_fraction > 1.0 || t_fraction > 1.0 {
            failures.push(format!("{name}: y {y_fraction:.3e}, t {t_fraction:.3e}"));
        }
        rows += 1;
    }
    println!(
        "worst error / tolerance: y {:?}, t {:?}",
        worst[0], worst[1]
    );
    assert_eq!(rows, 190);
    assert!(
        failures.is_empty(),
        "{} of {rows} rows fail:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn comparison_rejects_wrong_values() {
    // Negative control: errors above the tolerance, a lost component and NaN.
    assert!(fraction(1.0 + 3e-15, 1.0, 1e-15) > 1.0);
    assert!(fraction(0.0, 1e-30, 1e-45) > 1.0);
    assert!(fraction(f64::NAN, 1.0, 1e-15) > 1.0);
    assert!(fraction(1.0, 1.0, 0.0) <= 1.0);
}
