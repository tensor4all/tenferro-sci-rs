//! Fixed-input closed-form checks for `quad` (QAGS, QAGI, QAGP), `fixed_quad`, and `newton_cotes`,
//! checked without parsing the reference CSVs (values cross-checked against `tests/data/quad/*.csv`,
//! generated from SciPy 1.16.3 and mpmath 1.3.0).
//!
//! Tolerances (each assertion message repeats them):
//! * `quad`: `|value - exact| <= abserr` (QUADPACK's error-estimate guarantee),
//!   `abserr <= max(epsabs, epsrel * |value|)` because `ier = 0` (requested accuracy reached), and
//!   `neval`, `last` exact, equal to SciPy 1.16.3 (`quad(..., full_output=1)`);
//! * `fixed_quad`: `|value - exact| <= 1e-15` for degree `2n - 1` polynomial exactness;
//! * `newton_cotes`: exact rational table match (`1e-15`) for Simpson (`N = 2`) and Boole (`N = 4`).

use std::f64::consts::FRAC_PI_2;
use tsci_integrate::{
    fixed_quad, newton_cotes, pointwise, quad, NewtonCotesNodes, QuadIer, QuadOptions,
};

fn check(name: &str, value: f64, abserr: f64, exact: f64, o: &QuadOptions) {
    assert!(
        (value - exact).abs() <= abserr,
        "{name}: |value - exact| = {:e} must be <= abserr = {abserr:e}",
        (value - exact).abs()
    );
    let requested = f64::max(o.epsabs, o.epsrel * value.abs());
    assert!(
        abserr <= requested,
        "{name}: abserr = {abserr:e} must be <= max(epsabs, epsrel |value|) = {requested:e}"
    );
}

#[test]
fn qags_endpoint_singularity_inv_sqrt() {
    // int_0^1 x^(-1/2) dx = 2; SciPy 1.16.3: neval 231, last 6, ier 0.
    let o = QuadOptions::default();
    let r = quad(&mut pointwise(|x: f64| 1.0 / x.sqrt()), 0.0, 1.0, &o).unwrap();
    assert_eq!(r.ier, QuadIer::Success, "ier must be 0 (exact)");
    check("x^(-1/2) on (0, 1)", r.value, r.abserr, 2.0, &o);
    assert_eq!(
        (r.neval, r.last),
        (231, 6),
        "neval, last equal to SciPy (exact)"
    );
    assert_eq!(
        r.neval,
        42 * r.last - 21,
        "QAGS: neval = 42 last - 21 (exact)"
    );
}

#[test]
fn qagi_semi_infinite_rational() {
    // int_0^inf 1 / (1 + x^2) dx = pi / 2; SciPy 1.16.3: neval 45, last 2, ier 0.
    let o = QuadOptions::default();
    let r = quad(
        &mut pointwise(|x: f64| 1.0 / (1.0 + x * x)),
        0.0,
        f64::INFINITY,
        &o,
    )
    .unwrap();
    assert_eq!(r.ier, QuadIer::Success, "ier must be 0 (exact)");
    check("1/(1+x^2) on (0, inf)", r.value, r.abserr, FRAC_PI_2, &o);
    assert_eq!(
        (r.neval, r.last),
        (45, 2),
        "neval, last equal to SciPy (exact)"
    );
    assert_eq!(
        r.neval,
        30 * r.last - 15,
        "QAGI: neval = 30 last - 15 (exact)"
    );
}

#[test]
fn qagp_step_discontinuity_with_point() {
    // int_0^1 [x < 0.25] dx = 0.25 with points = [0.25]; SciPy 1.16.3: neval 42, last 2, ier 0.
    let o = QuadOptions {
        points: vec![0.25],
        ..QuadOptions::default()
    };
    let r = quad(
        &mut pointwise(|x: f64| if x < 0.25 { 1.0 } else { 0.0 }),
        0.0,
        1.0,
        &o,
    )
    .unwrap();
    assert_eq!(r.ier, QuadIer::Success, "ier must be 0 (exact)");
    check("step at 0.25 on (0, 1)", r.value, r.abserr, 0.25, &o);
    assert_eq!(
        (r.neval, r.last),
        (42, 2),
        "neval, last equal to SciPy (exact)"
    );
}

#[test]
fn fixed_quad_degree_8_exact() {
    // int_0^1 x^8 dx = 1/9; 5-point Gauss-Legendre is exact up to degree 9 (fixed_quad.csv x8_n5).
    let got = fixed_quad(&mut pointwise(|x: f64| x.powi(8)), 0.0, 1.0, 5).unwrap();
    let exact = 1.0 / 9.0;
    assert!(
        (got - exact).abs() <= 1e-15,
        "fixed_quad(x^8, 0, 1, n=5) = {got} vs exact {exact} (tol 1e-15)"
    );
}

#[test]
fn newton_cotes_known_weight_tables() {
    // Simpson's rule (N = 2): weights [1/3, 4/3, 1/3], B = -1/90 (newton_cotes.csv order_2).
    let simpson = newton_cotes(NewtonCotesNodes::Order(2), false).unwrap();
    let expected_s = [1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0];
    assert_eq!(simpson.weights.len(), 3, "N=2 has 3 weights (exact)");
    for (i, (&got, &exp)) in simpson.weights.iter().zip(&expected_s).enumerate() {
        assert!(
            (got - exp).abs() <= 1e-15,
            "N=2 w[{i}] = {got} vs {exp} (tol 1e-15)"
        );
    }
    assert!(
        (simpson.error_coefficient - (-1.0 / 90.0)).abs() <= 1e-15,
        "N=2 B = {} vs {} (tol 1e-15)",
        simpson.error_coefficient,
        -1.0 / 90.0
    );

    // Boole's rule (N = 4): weights [14/45, 64/45, 24/45, 64/45, 14/45], B = -8/945 (order_4).
    let boole = newton_cotes(NewtonCotesNodes::Order(4), false).unwrap();
    let expected_b = [
        14.0 / 45.0,
        64.0 / 45.0,
        24.0 / 45.0,
        64.0 / 45.0,
        14.0 / 45.0,
    ];
    assert_eq!(boole.weights.len(), 5, "N=4 has 5 weights (exact)");
    for (i, (&got, &exp)) in boole.weights.iter().zip(&expected_b).enumerate() {
        assert!(
            (got - exp).abs() <= 1e-15,
            "N=4 w[{i}] = {got} vs {exp} (tol 1e-15)"
        );
    }
    assert!(
        (boole.error_coefficient - (-8.0 / 945.0)).abs() <= 1e-15,
        "N=4 B = {} vs {} (tol 1e-15)",
        boole.error_coefficient,
        -8.0 / 945.0
    );
}
