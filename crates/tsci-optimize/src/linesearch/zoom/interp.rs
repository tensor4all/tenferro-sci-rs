//! The interpolation helpers of the zoom phase.
//!
//! Ported from SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! scipy/optimize/_linesearch.py, `_cubicmin` and `_quadmin`. Deviation: SciPy returns `None` when
//! numpy's `errstate(divide='raise', over='raise', invalid='raise')` raises, or when the result is
//! not finite. Here each arithmetic operation is checked the way numpy checks it: a finite nonzero
//! number over 0 (divide), finite operands rounding to ±inf (overflow) and NaN from operands none of
//! which is NaN (invalid, which includes the square root of a negative radical) give `None`, and so
//! does a non-finite final result. An infinity that only propagates from an infinite input is not
//! an error (`quadmin` with `fb = +inf` returns `a`). The 2×2 `np.dot` of `_cubicmin` is written
//! out in numpy's order. `tests/data/zoom/README.md` lists the rows on which the rule and SciPy's
//! own result differ, if any.
//!
//! These are `pub(crate)`: the zoom state machine is their only user, and their tests read
//! `tests/data/zoom/interp.csv`.

/// `result`, or `None` where numpy's `errstate(divide='raise', over='raise', invalid='raise')`
/// would have raised for this one operation on `operands`: a finite nonzero over 0 (divide), finite
/// operands rounding to ±inf (overflow), or NaN from operands none of which is NaN (invalid). An
/// infinity that only propagates from an infinite operand is not an error.
fn checked(result: f64, operands: [f64; 2]) -> Option<f64> {
    let [x, y] = operands;
    let all_finite = x.is_finite() && y.is_finite();
    if (result.is_infinite() && all_finite) || (result.is_nan() && !x.is_nan() && !y.is_nan()) {
        None
    } else {
        Some(result)
    }
}

fn checked_add(x: f64, y: f64) -> Option<f64> {
    checked(x + y, [x, y])
}

fn checked_sub(x: f64, y: f64) -> Option<f64> {
    checked(x - y, [x, y])
}

fn checked_mul(x: f64, y: f64) -> Option<f64> {
    checked(x * y, [x, y])
}

fn checked_div(x: f64, y: f64) -> Option<f64> {
    checked(x / y, [x, y])
}

/// `x` cubed (numpy's `x ** 3`), with the overflow check.
fn checked_cube(x: f64) -> Option<f64> {
    checked(x.powi(3), [x, 0.0])
}

/// `sqrt(x)`; a negative `x` is numpy's "invalid".
fn checked_sqrt(x: f64) -> Option<f64> {
    checked(x.sqrt(), [x, 0.0])
}

/// `Some(x)` if `x` is finite (`np.isfinite` at the end of SciPy's helpers).
fn finite(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

/// Minimizer of the cubic through `(a, fa)`, `(b, fb)`, `(c, fc)` with slope `fpa` at `a`
/// (SciPy's `_cubicmin`), or `None` if there is none or it is not finite.
pub(crate) fn cubicmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    cubicmin_checked(a, fa, fpa, b, fb, c, fc).and_then(finite)
}

fn cubicmin_checked(a: f64, fa: f64, fpa: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    // f(x) = A (x - a)^3 + B (x - a)^2 + C (x - a) + D
    let cc = fpa;
    let db = checked_sub(b, a)?;
    let dc = checked_sub(c, a)?;
    // denom = (db * dc) ** 2 * (db - dc)
    let p = checked_mul(db, dc)?;
    let denom = checked_mul(checked_mul(p, p)?, checked_sub(db, dc)?)?;
    // d1 = [[dc ** 2, -db ** 2], [-dc ** 3, db ** 3]]
    let d00 = checked_mul(dc, dc)?;
    let d01 = -checked_mul(db, db)?;
    let d10 = -checked_cube(dc)?;
    let d11 = checked_cube(db)?;
    // the vector [fb - fa - C * db, fc - fa - C * dc]
    let v0 = checked_sub(checked_sub(fb, fa)?, checked_mul(cc, db)?)?;
    let v1 = checked_sub(checked_sub(fc, fa)?, checked_mul(cc, dc)?)?;
    // [A, B] = np.dot(d1, v), each row written out
    let a_raw = checked_add(checked_mul(d00, v0)?, checked_mul(d01, v1)?)?;
    let b_raw = checked_add(checked_mul(d10, v0)?, checked_mul(d11, v1)?)?;
    let a3 = checked_div(a_raw, denom)?;
    let b3 = checked_div(b_raw, denom)?;
    // radical = B * B - 3 * A * C
    let radical = checked_sub(
        checked_mul(b3, b3)?,
        checked_mul(checked_mul(3.0, a3)?, cc)?,
    )?;
    // xmin = a + (-B + sqrt(radical)) / (3 * A)
    let numerator = checked_add(-b3, checked_sqrt(radical)?)?;
    checked_add(a, checked_div(numerator, checked_mul(3.0, a3)?)?)
}

/// Minimizer of the quadratic through `(a, fa)`, `(b, fb)` with slope `fpa` at `a` (SciPy's
/// `_quadmin`), or `None` if there is none or it is not finite.
pub(crate) fn quadmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64) -> Option<f64> {
    quadmin_checked(a, fa, fpa, b, fb).and_then(finite)
}

fn quadmin_checked(a: f64, fa: f64, fpa: f64, b: f64, fb: f64) -> Option<f64> {
    // f(x) = B (x - a)^2 + C (x - a) + D
    let db = checked_sub(b, a * 1.0)?;
    let numerator = checked_sub(checked_sub(fb, fa)?, checked_mul(fpa, db)?)?;
    let bb = checked_div(numerator, checked_mul(db, db)?)?;
    checked_sub(a, checked_div(fpa, checked_mul(2.0, bb)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One row of `tests/data/zoom/interp.csv`.
    struct Row {
        id: String,
        cubic: bool,
        args: [f64; 7],
        /// `rule_result`: the rule of the port (SciPy's function under numpy's floating-point error semantics, the
        /// generator's `port_cubicmin`/`port_quadmin`); equal to SciPy's result on every row (`rule_differs` = 0)
        expected: Option<f64>,
        /// a cubic whose coefficient is at rounding level: SciPy's value depends on the platform's `np.dot`, no claim
        noise: bool,
    }

    fn parse(cell: &str) -> Option<f64> {
        if cell == "none" {
            None
        } else {
            Some(
                cell.parse::<f64>()
                    .unwrap_or_else(|e| panic!("bad number {cell:?}: {e}")),
            )
        }
    }

    fn rows() -> Vec<Row> {
        let text = include_str!("../../../tests/data/zoom/interp.csv");
        let mut lines = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
        let header: Vec<&str> = lines.next().expect("header").split(',').collect();
        let col = |name: &str| {
            header
                .iter()
                .position(|h| *h == name)
                .unwrap_or_else(|| panic!("interp.csv has no column {name}"))
        };
        let (c_id, c_fn, c_res, c_noise) = (col("id"), col("fn"), col("rule_result"), col("noise"));
        let names = ["a", "fa", "fpa", "b", "fb", "c", "fc"].map(col);
        lines
            .map(|l| {
                let cells: Vec<&str> = l.split(',').collect();
                let mut args = [f64::NAN; 7];
                for (slot, &c) in args.iter_mut().zip(names.iter()) {
                    if let Some(v) = parse(cells[c]) {
                        *slot = v;
                    }
                }
                Row {
                    id: cells[c_id].to_string(),
                    cubic: cells[c_fn] == "cubic",
                    args,
                    expected: parse(cells[c_res]),
                    noise: cells[c_noise] == "1",
                }
            })
            .collect()
    }

    /// Checks every row of one function that claims a value (all but the `noise` rows); returns (rows checked, rows with
    /// a value). The `fb = +inf` and `fc = +inf` rows are in it: `quadmin` returns the finite `a` there, as SciPy.
    fn check_all(cubic: bool, f: impl Fn(&[f64; 7]) -> Option<f64>) -> (usize, usize) {
        let (mut n, mut with_value) = (0usize, 0usize);
        for row in rows().iter().filter(|r| r.cubic == cubic && !r.noise) {
            n += 1;
            let got = f(&row.args);
            match (got, row.expected) {
                (None, None) => {}
                (Some(g), Some(e)) => {
                    with_value += 1;
                    let rel = (g - e).abs() / g.abs().max(e.abs()).max(f64::MIN_POSITIVE);
                    assert!(
                        g == e || rel <= 1e-12,
                        "{} ({}): got {g:e}, expected {e:e} (relative error {rel:e})",
                        row.id,
                        if cubic { "cubic" } else { "quad" }
                    );
                }
                (g, e) => panic!(
                    "{} ({}): None-ness differs: got {g:?}, expected {e:?}",
                    row.id,
                    if cubic { "cubic" } else { "quad" }
                ),
            }
        }
        assert!(n >= 100, "only {n} rows were checked");
        assert!(
            with_value >= 10,
            "only {with_value} rows have a value: the check would be vacuous"
        );
        (n, with_value)
    }

    #[test]
    fn cubicmin_matches_every_row() {
        check_all(true, |a| cubicmin(a[0], a[1], a[2], a[3], a[4], a[5], a[6]));
    }

    #[test]
    fn quadmin_matches_every_row() {
        check_all(false, |a| quadmin(a[0], a[1], a[2], a[3], a[4]));
    }
}
