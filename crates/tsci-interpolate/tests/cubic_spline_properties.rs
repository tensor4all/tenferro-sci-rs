//! Properties of `CubicSpline` that hold by mathematics, independent of SciPy: interpolation, continuity,
//! the boundary equations, exact reproduction of low-degree polynomials, batch independence and the API
//! contract (defaults, errors). SciPy is not the ground truth here; the identities are.
//!
//! Tolerances. With `h_min` the smallest knot spacing, `sigma = max|y| / h_min + 2` bounds the slopes at the
//! knots (the `+ 2` covers the boundary values used below, `|bc1| <= 1.1` and `|bc2| h_max <= 1.8`), and the
//! `m`-th derivative of a piece of width `h` is computed from coefficients with errors of `sigma * h^(1 - m)`, so every
//! check of an `m`-th derivative uses `K * eps * sigma * max_i h_i^(1 - m)` with `K = 16`, the constant of
//! `cubic_spline_reference.rs` (which sets it from the measured worst ratio; see there).

use num_complex::Complex;
use tsci_interpolate::{
    BcType, BoundaryCondition, CubicSpline, Extrapolate, PiecewiseError, Scalar,
};

type C64 = Complex<f64>;
use BoundaryCondition::{Clamped, FirstDerivative, Natural, NotAKnot, SecondDerivative};

const EPS: f64 = f64::EPSILON;
const K: f64 = 16.0;

const X: [f64; 6] = [0.0, 0.5, 1.2, 1.3, 2.9, 4.0];
const Y: [f64; 6] = [0.3, -1.0, 2.0, 0.5, 1.5, -0.7];

fn ends(start: BoundaryCondition<f64>, end: BoundaryCondition<f64>) -> BcType<f64> {
    BcType::Ends { start, end }
}

fn plain_conditions() -> Vec<(&'static str, BcType<f64>)> {
    vec![
        ("not-a-knot", BcType::default()),
        ("clamped", ends(Clamped, Clamped)),
        ("natural", ends(Natural, Natural)),
        (
            "d1/d2",
            ends(FirstDerivative(vec![0.7]), SecondDerivative(vec![-1.1])),
        ),
        ("d2/nak", ends(SecondDerivative(vec![0.3]), NotAKnot)),
    ]
}

fn h_min(x: &[f64]) -> f64 {
    x.windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min)
}

/// `K eps sigma max_i h_i^(1 - m)`: the largest error of an `m`-th derivative over the pieces.
fn tol(x: &[f64], y: &[f64], m: i32) -> f64 {
    let sigma = y.iter().fold(0.0f64, |a, v| a.max(v.abs())) / h_min(x) + 2.0;
    let worst_piece = x
        .windows(2)
        .map(|w| (w[1] - w[0]).powi(1 - m))
        .fold(0.0f64, f64::max);
    K * EPS * sigma * worst_piece
}

/// The `order`-th derivative of piece `i` at offset `t`, from the public coefficients.
fn piece(s: &CubicSpline<f64>, i: usize, t: f64, order: usize) -> f64 {
    let n = s.knots().len() - 1;
    let c = s.coefficients();
    (0..4)
        .map(|k| {
            let p = 3 - k;
            if p < order {
                return 0.0;
            }
            let falling: f64 = (0..order).map(|j| (p - j) as f64).product();
            falling * c[k * n + i] * t.powi((p - order) as i32)
        })
        .sum()
}

fn build(bc: &BcType<f64>) -> CubicSpline<f64> {
    CubicSpline::with_options(&X, &Y, &[], bc, None).unwrap()
}

#[test]
fn interpolates_and_is_c2_at_every_interior_knot() {
    for (name, bc) in plain_conditions() {
        let s = build(&bc);
        for (i, &xi) in X.iter().enumerate() {
            let value = s.eval(&[xi])[0];
            assert!(
                (value - Y[i]).abs() <= tol(&X, &Y, 0),
                "{name}: S(x[{i}]) = {value}"
            );
        }
        for i in 1..X.len() - 1 {
            for order in 0..=2 {
                let left = piece(&s, i - 1, X[i] - X[i - 1], order);
                let right = piece(&s, i, 0.0, order);
                assert!(
                    (left - right).abs() <= tol(&X, &Y, order as i32),
                    "{name}: derivative {order} jumps at x[{i}]: {left} vs {right}"
                );
            }
        }
    }
}

#[test]
fn boundary_equations_hold() {
    let n = X.len() - 1;
    let last = X[n] - X[n - 1];
    for (name, bc) in plain_conditions() {
        let s = build(&bc);
        let (d1_0, d2_0) = (piece(&s, 0, 0.0, 1), piece(&s, 0, 0.0, 2));
        let (d1_n, d2_n) = (piece(&s, n - 1, last, 1), piece(&s, n - 1, last, 2));
        let (t1, t2) = (tol(&X, &Y, 1), tol(&X, &Y, 2));
        let check = |label: &str, got: f64, want: f64, t: f64| {
            assert!(
                (got - want).abs() <= t,
                "{name}: {label} = {got}, want {want} (tol {t:e})"
            );
        };
        match name {
            "clamped" => {
                check("S'(x0)", d1_0, 0.0, t1);
                check("S'(xn)", d1_n, 0.0, t1);
            }
            "natural" => {
                check("S''(x0)", d2_0, 0.0, t2);
                check("S''(xn)", d2_n, 0.0, t2);
            }
            "d1/d2" => {
                check("S'(x0)", d1_0, 0.7, t1);
                check("S''(xn)", d2_n, -1.1, t2);
            }
            _ => {}
        }
        if name == "d2/nak" {
            check("S''(x0)", d2_0, 0.3, t2);
        }
        // Not-a-knot at an end: the third derivative does not jump at the neighbouring knot.
        let third = |i: usize, t: f64| piece(&s, i, t, 3);
        let t3 = tol(&X, &Y, 3);
        if matches!(name, "not-a-knot" | "d2/nak") {
            check(
                "S''' jump at x[n-1]",
                third(n - 2, X[n - 1] - X[n - 2]),
                third(n - 1, 0.0),
                t3,
            );
        }
        if name == "not-a-knot" {
            check(
                "S''' jump at x[1]",
                third(0, X[1] - X[0]),
                third(1, 0.0),
                t3,
            );
        }
    }
}

#[test]
fn low_degree_polynomials_are_reproduced() {
    let x = [0.0, 0.4, 1.1, 1.5, 2.6, 3.0];
    let cubic = |t: f64| t * t * t - 2.0 * t + 0.5;
    let slope = |t: f64| 3.0 * t * t - 2.0;
    let curvature = |t: f64| 6.0 * t;
    let y: Vec<f64> = x.iter().map(|&t| cubic(t)).collect();
    let query = [-0.5, 0.1, 0.4, 0.9, 1.45, 2.2, 3.0, 3.5];
    let cases: Vec<(&str, BcType<f64>)> = vec![
        ("not-a-knot", BcType::default()),
        (
            "clamped to the exact slopes",
            ends(
                FirstDerivative(vec![slope(0.0)]),
                FirstDerivative(vec![slope(3.0)]),
            ),
        ),
        (
            "exact curvature",
            ends(
                SecondDerivative(vec![curvature(0.0)]),
                SecondDerivative(vec![curvature(3.0)]),
            ),
        ),
        ("mixed", ends(NotAKnot, FirstDerivative(vec![slope(3.0)]))),
    ];
    // Values reach 27; the largest term of the cubic at the query points sets the scale.
    let scale = 40.0 / h_min(&x);
    for (name, bc) in cases {
        let s = CubicSpline::with_options(&x, &y, &[], &bc, None).unwrap();
        let values = s.eval(&query);
        for (q, v) in query.iter().zip(values) {
            assert!(
                (v - cubic(*q)).abs() <= K * EPS * scale * h_min(&x),
                "{name}: S({q}) = {v}"
            );
        }
    }
    // Natural reproduces straight lines, and n = 2 and n = 3 (parabola) their small cases.
    let line = |t: f64| 3.0 * t - 1.0;
    let xl = [0.0, 0.3, 1.0, 2.5, 3.0];
    let yl: Vec<f64> = xl.iter().map(|&t| line(t)).collect();
    let s = CubicSpline::with_options(&xl, &yl, &[], &ends(Natural, Natural), None).unwrap();
    for q in [-1.0, 0.2, 1.7, 4.0] {
        assert!(
            (s.eval(&[q])[0] - line(q)).abs() <= K * EPS * (20.0 / 0.3) * 0.3,
            "natural line at {q}"
        );
    }
    let parabola = |t: f64| 2.0 * t * t - t + 1.0;
    let xp = [0.0, 0.7, 2.0];
    let yp: Vec<f64> = xp.iter().map(|&t| parabola(t)).collect();
    let s = CubicSpline::new(&xp, &yp).unwrap();
    for q in [-1.0, 0.3, 1.4, 3.0] {
        assert!(
            (s.eval(&[q])[0] - parabola(q)).abs() <= K * EPS * 40.0,
            "n = 3 parabola at {q}"
        );
    }
    let s = CubicSpline::new(&[1.0, 4.0], &[2.0, 11.0]).unwrap();
    for q in [-2.0, 1.0, 2.5, 6.0] {
        assert!(
            (s.eval(&[q])[0] - (3.0 * q - 1.0)).abs() <= K * EPS * 40.0,
            "n = 2 line at {q}"
        );
    }
}

#[test]
fn periodic_splines_match_value_slope_and_curvature_across_the_seam() {
    let x = [0.0, 0.5, 1.2, 1.3, 2.9, 4.0];
    let y = [0.3, -1.0, 2.0, 0.5, 1.5, 0.3];
    let s = CubicSpline::with_options(&x, &y, &[], &BcType::Periodic, None).unwrap();
    assert_eq!(s.extrapolate(), Extrapolate::Periodic);
    let n = x.len() - 1;
    let last = x[n] - x[n - 1];
    for order in 0..=2 {
        let (start, end) = (piece(&s, 0, 0.0, order), piece(&s, n - 1, last, order));
        assert!(
            (start - end).abs() <= tol(&x, &y, order as i32),
            "derivative {order}: {start} vs {end}"
        );
    }
    let period = x[n] - x[0];
    for q in [0.2, 1.25, 3.3] {
        for wraps in [-2.0, 1.0, 3.0] {
            let (a, b) = (s.eval(&[q])[0], s.eval(&[q + wraps * period])[0]);
            assert!(
                (a - b).abs() <= tol(&x, &y, 0) * 4.0,
                "wrap {wraps} at {q}: {a} vs {b}"
            );
        }
    }
    // n = 3 periodic is closed form in SciPy; the seam conditions must hold there too.
    let (x3, y3) = ([0.0, 0.7, 2.0], [1.0, -0.5, 1.0]);
    let s = CubicSpline::with_options(&x3, &y3, &[], &BcType::Periodic, None).unwrap();
    for order in 0..=2 {
        let (start, end) = (piece(&s, 0, 0.0, order), piece(&s, 1, 1.3, order));
        assert!(
            (start - end).abs() <= tol(&x3, &y3, order as i32),
            "n = 3 derivative {order}"
        );
    }
}

#[test]
fn batch_entries_are_independent_splines() {
    let x = [0.0, 0.5, 1.2, 1.3, 2.9];
    let a = [0.3, -1.0, 2.0, 0.5, 1.5];
    let b = [2.0, 0.0, -1.5, 1.0, 0.0];
    let interleaved: Vec<f64> = a.iter().zip(&b).flat_map(|(p, q)| [*p, *q]).collect();
    let bc = ends(FirstDerivative(vec![0.4, -0.6]), Natural);
    let both = CubicSpline::with_options(&x, &interleaved, &[2], &bc, None).unwrap();
    let separate = [
        CubicSpline::with_options(
            &x,
            &a,
            &[],
            &ends(FirstDerivative(vec![0.4]), Natural),
            None,
        )
        .unwrap(),
        CubicSpline::with_options(
            &x,
            &b,
            &[],
            &ends(FirstDerivative(vec![-0.6]), Natural),
            None,
        )
        .unwrap(),
    ];
    // The batch columns go through one factorization as independent right-hand sides: identical bits.
    for (entry, spline) in separate.iter().enumerate() {
        let n = x.len() - 1;
        for k in 0..4 {
            for i in 0..n {
                assert_eq!(
                    both.coefficients()[(k * n + i) * 2 + entry],
                    spline.coefficients()[k * n + i],
                    "k={k} i={i} entry={entry}"
                );
            }
        }
    }
}

#[test]
fn complex_ordinates_are_two_real_splines() {
    let x = [0.0, 0.5, 1.2, 1.3, 2.9, 4.0];
    let re = [0.3, -1.0, 2.0, 0.5, 1.5, -0.7];
    let im = [1.0, 0.25, -0.5, 2.0, 0.0, 1.5];
    let z: Vec<C64> = re.iter().zip(&im).map(|(&r, &i)| C64::new(r, i)).collect();
    let bc = BcType::Ends {
        start: BoundaryCondition::FirstDerivative(vec![C64::new(0.5, -1.0)]),
        end: BoundaryCondition::SecondDerivative(vec![C64::new(-1.0, 2.0)]),
    };
    let complex = CubicSpline::with_options(&x, &z, &[], &bc, None).unwrap();
    let real = CubicSpline::with_options(
        &x,
        &re,
        &[],
        &ends(FirstDerivative(vec![0.5]), SecondDerivative(vec![-1.0])),
        None,
    )
    .unwrap();
    let imaginary = CubicSpline::with_options(
        &x,
        &im,
        &[],
        &ends(FirstDerivative(vec![-1.0]), SecondDerivative(vec![2.0])),
        None,
    )
    .unwrap();
    let n = x.len() - 1;
    let sigma = 1.5 / h_min(&x) + 2.0;
    for k in 0..4 {
        for i in 0..n {
            let c = complex.coefficients()[k * n + i];
            let bound = K * EPS * sigma / h_min(&x).powi(2 - (k as i32).min(2));
            assert!(
                (c.re - real.coefficients()[k * n + i]).abs() <= bound,
                "re k={k} i={i}"
            );
            assert!(
                (c.im - imaginary.coefficients()[k * n + i]).abs() <= bound,
                "im k={k} i={i}"
            );
        }
    }
}

#[test]
fn extrapolation_defaults_follow_the_boundary_condition() {
    let y = [0.3, -1.0, 2.0, 0.5, 1.5, 0.3];
    let periodic = CubicSpline::with_options(&X, &y, &[], &BcType::Periodic, None).unwrap();
    assert_eq!(periodic.extrapolate(), Extrapolate::Periodic);
    for (name, bc) in plain_conditions() {
        assert_eq!(build(&bc).extrapolate(), Extrapolate::Enabled, "{name}");
    }
    let off =
        CubicSpline::with_options(&X, &Y, &[], &BcType::default(), Some(Extrapolate::Disabled))
            .unwrap();
    assert!(off.eval(&[-0.1, 4.1]).iter().all(|v| v.is_nan()));
    // An explicit choice also overrides the periodic default; bc_type and extrapolate are independent.
    let enabled =
        CubicSpline::with_options(&X, &y, &[], &BcType::Periodic, Some(Extrapolate::Enabled))
            .unwrap();
    assert_eq!(enabled.extrapolate(), Extrapolate::Enabled);
}

#[test]
fn input_errors_are_values_not_panics() {
    let bad_length = CubicSpline::with_options(
        &X,
        &Y,
        &[],
        &ends(FirstDerivative(vec![1.0, 2.0]), Natural),
        None,
    )
    .unwrap_err();
    assert!(
        matches!(
            bad_length,
            PiecewiseError::BoundaryValueLength {
                actual: 2,
                expected: 1,
                ..
            }
        ),
        "{bad_length:?}"
    );
    let bad_batch = CubicSpline::with_options(
        &X,
        &Y.repeat(2),
        &[2],
        &ends(Natural, SecondDerivative(vec![])),
        None,
    )
    .unwrap_err();
    assert!(
        matches!(
            bad_batch,
            PiecewiseError::BoundaryValueLength {
                actual: 0,
                expected: 2,
                ..
            }
        ),
        "{bad_batch:?}"
    );
    // Knot spacings that overflow cannot form the system (SciPy returns NaN silently).
    let overflow = CubicSpline::new(&[-1.7e308, 1.7e308], &[0.0, 1.0]).unwrap_err();
    assert!(
        matches!(
            overflow,
            PiecewiseError::KnotSpacingOverflow { interval: 0 }
        ),
        "{overflow:?}"
    );
    // A non-finite imaginary part is a non-finite ordinate.
    let z = [
        C64::new(0.0, 0.0),
        C64::new(1.0, f64::NAN),
        C64::new(0.0, 1.0),
    ];
    let error = CubicSpline::new(&[0.0, 1.0, 2.0], &z).unwrap_err();
    assert!(
        matches!(error, PiecewiseError::NonFiniteValue { index: 1, .. }),
        "{error:?}"
    );
    // Periodic data must close within SciPy's allclose(rtol = atol = 1e-15) of the last value.
    let error = CubicSpline::with_options(
        &[0.0, 1.0, 2.0],
        &[1.0, 5.0, 1.0 + 1e-14],
        &[],
        &BcType::Periodic,
        None,
    )
    .unwrap_err();
    assert!(
        matches!(error, PiecewiseError::PeriodicEndpointMismatch { .. }),
        "{error:?}"
    );
    assert!(CubicSpline::with_options(
        &[0.0, 1.0, 2.0],
        &[1.0, 5.0, 1.0 + 2e-16],
        &[],
        &BcType::Periodic,
        None
    )
    .is_ok());
}

#[test]
fn an_empty_batch_gives_an_empty_spline() {
    // SciPy bails out early for zero-sized `y`; the knots are still validated.
    let s = CubicSpline::<f64>::with_options(&X, &[], &[0], &BcType::default(), None).unwrap();
    assert!(s.coefficients().is_empty());
    assert!(s.eval(&[0.5]).is_empty());
    assert!(
        CubicSpline::<f64>::with_options(&[1.0, 0.0], &[], &[0], &BcType::default(), None).is_err()
    );
}

#[test]
fn scalar_trait_is_used_for_complex_endpoints() {
    // `Scalar::abs` is the modulus used by the periodic check for complex data.
    let z = [C64::new(1.0, 2.0), C64::new(0.0, 0.0), C64::new(1.0, 2.0)];
    assert!(z[0].abs() > 0.0);
    assert!(CubicSpline::with_options(&[0.0, 1.0, 2.0], &z, &[], &BcType::Periodic, None).is_ok());
}
