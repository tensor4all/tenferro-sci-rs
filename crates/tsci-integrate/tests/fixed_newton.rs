//! `fixed_quad` and `newton_cotes` against SciPy 1.16.3 and mpmath
//! (`tests/data/quad/fixed_quad.csv`, `newton_cotes.csv`).

use tsci_integrate::{fixed_quad, newton_cotes, pointwise, NewtonCotesNodes, QuadratureError};

fn parse(s: &str) -> f64 {
    s.parse().unwrap()
}

fn table(text: &'static str) -> Vec<Vec<&'static str>> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .skip(1)
        .map(|l| l.split(',').collect())
        .collect()
}

fn fixed_integrand(id: &str) -> fn(f64) -> f64 {
    match id {
        "x8_n4" | "x8_n5" => |x| x.powi(8),
        "cos_n4" | "cos_n5" => |x| x.cos(),
        "x2_n1_midpoint" => |x| x * x,
        "exp_n3_symmetric" | "exp_n20_reversed" => |x| x.exp(),
        "runge_n10" => |x| 1.0 / (1.0 + 25.0 * x * x),
        "const_n2_wide" => |_| 1.0,
        other => panic!("unknown {other}"),
    }
}

/// Fixed-order rules are exact for polynomials up to degree `2n - 1`; those cases are also checked
/// against the mpmath integral at `1e-14` relative, the rest against SciPy only.
const EXACT_CASES: [&str; 3] = ["x8_n5", "const_n2_wide", "exp_n20_reversed"];

#[test]
fn fixed_quad_matches_scipy_and_mpmath() {
    for r in table(include_str!("data/quad/fixed_quad.csv")) {
        let (id, a, b, n) = (
            r[0],
            parse(r[1]),
            parse(r[2]),
            r[3].parse::<usize>().unwrap(),
        );
        let (scipy, exact) = (parse(r[4]), parse(r[5]));
        let got = fixed_quad(&mut pointwise(fixed_integrand(id)), a, b, n).unwrap();
        assert!(
            (got - scipy).abs() <= 1e-13 * scipy.abs().max(1.0),
            "{id}: {got} vs SciPy {scipy} (tol 1e-13 * max(1,|v|): the nodes and the sum order differ at the ulp level)"
        );
        if EXACT_CASES.contains(&id) {
            assert!(
                (got - exact).abs() <= 1e-14 * exact.abs().max(1.0),
                "{id}: {got} vs mpmath {exact} (tol 1e-14)"
            );
        }
    }
}

#[test]
fn fixed_quad_errors() {
    let mut f = pointwise(|x| x);
    assert_eq!(
        fixed_quad(&mut f, 0.0, f64::INFINITY, 5).unwrap_err(),
        QuadratureError::InfiniteLimits
    );
    assert!(matches!(
        fixed_quad(&mut f, 0.0, 1.0, 0),
        Err(QuadratureError::InvalidOrder { n: 0, .. })
    ));
}

/// Per-case tolerance on the weights, relative to `max |w|`, against SciPy (`scipy_tol`) and mpmath
/// (`exact_tol`). Tabulated orders 1..=14 are rational numbers evaluated in the same way as SciPy;
/// the general path solves the moment system (colmat LU with refinement) and loses digits to the
/// Vandermonde conditioning at high order.
fn newton_tolerances(id: &str) -> (f64, f64) {
    match id {
        "order_15_general" => (1e-9, 1e-9),
        "order_20_general" => (1e-5, 1e-5),
        "positions_equal_flag" => (1e-9, 1e-9),
        id if id.starts_with("positions_nonuniform") => (1e-11, 1e-11),
        _ => (1e-14, 1e-14),
    }
}

#[test]
fn newton_cotes_matches_scipy_and_mpmath() {
    for r in table(include_str!("data/quad/newton_cotes.csv")) {
        let (id, order, rn, equal) = (r[0], r[1].parse::<usize>().unwrap(), r[2], r[3] == "1");
        let positions: Vec<f64> = if rn.is_empty() {
            vec![]
        } else {
            rn.split(';').map(parse).collect()
        };
        let nodes = if positions.is_empty() {
            NewtonCotesNodes::Order(order)
        } else {
            NewtonCotesNodes::Positions(&positions)
        };
        let got = newton_cotes(nodes, equal).unwrap();
        let col = |s: &str| -> Vec<f64> { s.split(';').map(parse).collect() };
        let (scipy_w, scipy_b, exact_w, exact_b) = (col(r[4]), parse(r[5]), col(r[6]), parse(r[7]));
        let (scipy_tol, exact_tol) = newton_tolerances(id);
        assert_eq!(got.weights.len(), order + 1, "{id}: length (exact)");
        let scale = exact_w.iter().fold(0.0f64, |m, w| m.max(w.abs()));
        for i in 0..=order {
            assert!(
                (got.weights[i] - scipy_w[i]).abs() <= scipy_tol * scale,
                "{id}: w[{i}] {} vs SciPy {} (tol {scipy_tol} * {scale})",
                got.weights[i],
                scipy_w[i]
            );
            assert!(
                (got.weights[i] - exact_w[i]).abs() <= exact_tol * scale,
                "{id}: w[{i}] {} vs mpmath {} (tol {exact_tol} * {scale})",
                got.weights[i],
                exact_w[i]
            );
        }
        assert!(
            (got.error_coefficient - scipy_b).abs() <= scipy_tol * scipy_b.abs().max(1e-300),
            "{id}: B {} vs SciPy {scipy_b} (tol {scipy_tol} relative)",
            got.error_coefficient
        );
        assert!(
            (got.error_coefficient - exact_b).abs() <= exact_tol * exact_b.abs().max(1e-300),
            "{id}: B {} vs mpmath {exact_b} (tol {exact_tol} relative)",
            got.error_coefficient
        );
    }
}

#[test]
fn newton_cotes_errors() {
    assert_eq!(
        newton_cotes(NewtonCotesNodes::Positions(&[1.0, 2.0, 3.0]), false).unwrap_err(),
        QuadratureError::InvalidPositions
    );
    assert_eq!(
        newton_cotes(NewtonCotesNodes::Positions(&[0.0, 1.0, 3.0]), false).unwrap_err(),
        QuadratureError::InvalidPositions
    );
    assert_eq!(
        newton_cotes(NewtonCotesNodes::Order(0), false).unwrap_err(),
        QuadratureError::InvalidNewtonCotesOrder
    );
}
