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

#[test]
fn fixed_quad_concurrent_reuse_and_eviction_are_bitwise_deterministic() {
    use std::sync::{Arc, Barrier};
    use std::thread;

    let orders: Vec<usize> = vec![1, 2, 5, 16, 17, 64, 65, 129, 256, 512];
    let expected: Vec<u64> = orders
        .iter()
        .map(|&n| {
            fixed_quad(&mut pointwise(|x: f64| (-x * x).exp()), -1.5, 2.5, n)
                .unwrap()
                .to_bits()
        })
        .collect();
    let expected = Arc::new(expected);
    let orders = Arc::new(orders);
    let threads = 16;
    let barrier = Arc::new(Barrier::new(threads));

    let handles: Vec<_> = (0..threads)
        .map(|tid| {
            let barrier = Arc::clone(&barrier);
            let orders = Arc::clone(&orders);
            let expected = Arc::clone(&expected);
            thread::spawn(move || {
                barrier.wait();
                for round in 0..5 {
                    for (idx, &n) in orders.iter().enumerate() {
                        // Vary order traversal across threads and exercise cold/evicted large cache entries.
                        let ord = if round == 2 && tid % 2 == 0 {
                            65 + ((tid * 7 + idx) % 80)
                        } else {
                            n
                        };
                        let got =
                            fixed_quad(&mut pointwise(|x: f64| (-x * x).exp()), -1.5, 2.5, ord)
                                .unwrap();
                        if ord == n && round != 2 {
                            assert_eq!(
                                got.to_bits(),
                                expected[idx],
                                "thread {tid} round {round} n={n}"
                            );
                        }
                        assert!(got.is_finite());
                    }
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}

/// Tolerances of one Newton-Cotes case. Weights are compared against SciPy (`ws`) and mpmath (`we`)
/// relative to `max |w|`; the error coefficient `B` relative to `|B|` plus an absolute floor of
/// `1e-15` (B vanishes for symmetric positions). `bs = None` skips the SciPy comparison of `B`.
struct Tol {
    ws: f64,
    we: f64,
    bs: Option<f64>,
    be: f64,
}

/// Tabulated orders 1..=14 are the same rational numbers as SciPy's (exact agreement, `1e-15`).
/// The general path solves the moment system (colmat LU plus two refinement steps) where SciPy
/// inverts it; both lose digits to the Vandermonde conditioning, so the weights agree with SciPy and
/// with mpmath to `1e-10 .. 1e-11` of `max |w|` at orders 15 and 20 (measured `6e-13` and `1e-11`).
/// `B = (B_N - y^p . a) N^p / p!` is a difference of nearly equal terms: SciPy's own `B` is off from
/// mpmath by `7e-6` (N = 15) and `8e-2` (N = 20), so it is compared to SciPy only where SciPy is
/// accurate (see docs/upstream-issues.md), and to mpmath everywhere.
fn newton_tolerances(id: &str) -> Tol {
    match id {
        "order_15_general" => Tol {
            ws: 1e-11,
            we: 1e-11,
            bs: Some(1e-4),
            be: 1e-6,
        },
        "order_20_general" => Tol {
            ws: 1e-10,
            we: 1e-10,
            bs: None,
            be: 1e-4,
        },
        "positions_equal_flag" => Tol {
            ws: 1e-11,
            we: 1e-11,
            bs: Some(1e-3),
            be: 1e-6,
        },
        "positions_nonuniform_4" | "positions_nonuniform_5" | "positions_nonuniform_6" => Tol {
            ws: 1e-14,
            we: 1e-14,
            bs: Some(1e-11),
            be: 1e-11,
        },
        _ => Tol {
            ws: 1e-15,
            we: 1e-15,
            bs: Some(1e-15),
            be: 1e-15,
        },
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
        let tol = newton_tolerances(id);
        assert_eq!(got.weights.len(), order + 1, "{id}: length (exact)");
        let scale = exact_w.iter().fold(0.0f64, |m, w| m.max(w.abs()));
        for i in 0..=order {
            assert!(
                (got.weights[i] - scipy_w[i]).abs() <= tol.ws * scale,
                "{id}: w[{i}] {} vs SciPy {} (tol {} * max|w| = {scale})",
                got.weights[i],
                scipy_w[i],
                tol.ws
            );
            assert!(
                (got.weights[i] - exact_w[i]).abs() <= tol.we * scale,
                "{id}: w[{i}] {} vs mpmath {} (tol {} * max|w| = {scale})",
                got.weights[i],
                exact_w[i],
                tol.we
            );
        }
        let b = got.error_coefficient;
        if let Some(bs) = tol.bs {
            assert!(
                (b - scipy_b).abs() <= bs * scipy_b.abs() + 1e-15,
                "{id}: B {b} vs SciPy {scipy_b} (tol {bs} relative + 1e-15)"
            );
        }
        assert!(
            (b - exact_b).abs() <= tol.be * exact_b.abs() + 1e-15,
            "{id}: B {b} vs mpmath {exact_b} (tol {} relative + 1e-15)",
            tol.be
        );
    }
}

#[test]
fn newton_cotes_errors() {
    assert_eq!(
        newton_cotes(NewtonCotesNodes::Positions(&[1.0, 2.5, 3.0]), false).unwrap_err(),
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
