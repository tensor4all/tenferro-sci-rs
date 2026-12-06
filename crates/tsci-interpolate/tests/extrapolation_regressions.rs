use tsci_interpolate::{
    c64, BarycentricInterpolator, CubicHermiteSpline, FloaterHormannInterpolator, PiecewiseError,
};

#[test]
fn polynomial_keeps_quadratic_values_on_widely_unequal_weights() {
    let nodes: Vec<f64> = (-32..32).map(f64::from).collect();
    let values = nodes.iter().map(|&x| x * x).collect();
    let p = BarycentricInterpolator::new(nodes, Some(values), &[]).unwrap();
    let queries = [-32.0, -31.5, 0.25, 30.5, 31.0];
    for (got, x) in p.eval(&queries).unwrap().into_iter().zip(queries) {
        assert!(
            (got - x * x).abs() <= 2e-11 * (1.0 + x * x),
            "x={x}, got {got}"
        );
    }
}

#[test]
fn polynomial_keeps_quadratic_derivatives_at_ill_conditioned_nodes() {
    let nodes: Vec<f64> = (-32..32).map(f64::from).collect();
    let values = nodes.iter().map(|&x| x * x).collect();
    let p = BarycentricInterpolator::new(nodes, Some(values), &[]).unwrap();
    let queries = [-32.0, -31.5, 0.25, 30.5, 31.0];
    for (got, x) in p.derivative(&queries, 1).unwrap().into_iter().zip(queries) {
        assert!(
            (got - 2.0 * x).abs() <= 3e-9 * (1.0 + (2.0 * x).abs()),
            "x={x}, got {got}"
        );
    }
}

#[test]
fn compensated_polynomial_preserves_exact_line_at_distant_queries() {
    let nodes: Vec<_> = (0..64).map(|i| -1.0 + 2.0 * f64::from(i) / 63.0).collect();
    let p = BarycentricInterpolator::new(nodes.clone(), Some(nodes), &[]).unwrap();
    let queries = [-1e16, -1e5, -100.0, 100.0, 1e5, 1e16];
    assert_eq!(p.eval(&queries).unwrap(), queries);
    assert_eq!(p.derivative(&queries, 1).unwrap(), [1.0; 6]);
}

#[test]
fn polynomial_extrapolates_a_line_on_chebyshev_nodes() {
    // Chebyshev weights span a factor of two, so these queries take the
    // regular path inside the hull. Outside it the second barycentric form
    // cancels: a 64-node line gave 1.1376 at x = 1.2 and a derivative of
    // -3.7e130 at x = 100. Doubling keeps every sample of p(x) = 2x exact.
    let nodes: Vec<_> = (0..64)
        .map(|i| -(std::f64::consts::PI * f64::from(i) / 63.0).cos())
        .collect();
    let values = nodes.iter().map(|&x| 2.0 * x).collect();
    let p = BarycentricInterpolator::new(nodes, Some(values), &[]).unwrap();
    let queries = [
        -1e16,
        -100.0,
        -3.0,
        -1.2,
        -1.0 - 1e-9,
        1.0 + 1e-9,
        1.05,
        1.2,
        2.5,
        100.0,
        1e16,
    ];
    let expected: Vec<_> = queries.iter().map(|&x| 2.0 * x).collect();
    for (got, want) in p.eval(&queries).unwrap().into_iter().zip(&expected) {
        assert!(
            (got - want).abs() <= 4e-16 * want.abs(),
            "got {got}, want {want}"
        );
    }
    let derivatives = p.derivatives(&queries, 3).unwrap();
    assert_eq!(&derivatives[queries.len()..2 * queries.len()], &[2.0; 11]);
    assert_eq!(&derivatives[2 * queries.len()..], &[0.0; 11]);
}

#[test]
fn polynomial_extrapolates_right_of_many_chebyshev_nodes() {
    // In increasing node order, the Newton form right of 200 Chebyshev
    // nodes lost more than double-double precision. Doubling keeps p(x) = 2x
    // exact at every sample.
    let nodes: Vec<_> = (0..200)
        .map(|i| -(std::f64::consts::PI * f64::from(i) / 199.0).cos())
        .collect();
    let values = nodes.iter().map(|&x| 2.0 * x).collect();
    let p = BarycentricInterpolator::new(nodes, Some(values), &[]).unwrap();
    let queries = [1.0 + 2e-12, 1.002, 1.2, -1.2, -1.002];
    for (got, x) in p.eval(&queries).unwrap().into_iter().zip(queries) {
        let want = 2.0 * x;
        assert!((got - want).abs() <= 4e-16 * want.abs(), "x={x}, got {got}");
    }
    assert_eq!(p.derivative(&queries, 1).unwrap(), [2.0; 5]);
}

#[test]
fn floater_hormann_of_full_degree_extrapolates_like_the_polynomial() {
    // Degree n - 1 is the polynomial; its barycentric form cancelled
    // outside the hull just as the polynomial's did. The interior query
    // keeps the regular barycentric rounding.
    let nodes: Vec<_> = (0..64)
        .map(|i| -(std::f64::consts::PI * f64::from(i) / 63.0).cos())
        .collect();
    let values: Vec<_> = nodes.iter().map(|&x| 2.0 * x).collect();
    let r =
        FloaterHormannInterpolator::with_degree(nodes.clone(), values.clone(), 63, &[]).unwrap();
    let p = BarycentricInterpolator::new(nodes, Some(values), &[]).unwrap();
    let queries = [-3.0, -1.2, 0.3, 1.04, 1.6, 100.0];
    let got = r.eval(&queries).unwrap();
    for (got, x) in got.iter().zip(queries) {
        assert!(
            (got - 2.0 * x).abs() <= 2e-15 * (2.0 * x).abs(),
            "x={x}, got {got}"
        );
    }
    assert_eq!(&got[..2], &p.eval(&queries[..2]).unwrap()[..]);
}

#[test]
fn polynomial_updates_compensated_coefficients_without_changing_clones() {
    let nodes: Vec<f64> = (-32..32).map(f64::from).collect();
    let values = nodes.iter().map(|&x| x * x).collect();
    let mut p = BarycentricInterpolator::new(nodes, Some(values), &[]).unwrap();
    let uncached = p.clone();
    assert_eq!(p.eval(&[-31.5]).unwrap(), [992.25]);
    assert_eq!(p, uncached);
    let cached = p.clone();

    let updated: Vec<_> = p.points().iter().map(|&x| 2.0 * x).collect();
    p.set_yi(Some(&updated)).unwrap();
    let queries = [-32.0, -31.5, f64::NAN];
    let derivatives = p.derivatives(&queries, 3).unwrap();
    assert_eq!(&derivatives[..2], &[-64.0, -63.0]);
    assert_eq!(&derivatives[3..5], &[2.0, 2.0]);
    assert_eq!(&derivatives[6..8], &[0.0, 0.0]);
    assert!(derivatives[2].is_nan());
    assert_eq!(cached.eval(&[-31.5]).unwrap(), [992.25]);

    p.add_xi(&[32.0], Some(&[64.0])).unwrap();
    assert_eq!(p.derivative(&[32.0, 31.5], 1).unwrap(), [2.0, 2.0]);
}

#[test]
fn polynomial_keeps_compensated_complex_batches_on_real_nodes() {
    let nodes: Vec<_> = (-32..32).map(|k| c64::new(f64::from(k), 0.0)).collect();
    let eval = |x: f64| [c64::new(x * x, x), c64::new(-x, x * x)];
    let values = nodes.iter().flat_map(|x| eval(x.re)).collect();
    let p = BarycentricInterpolator::new(nodes, Some(values), &[2]).unwrap();
    let x = -31.5;
    let result = p.derivatives(&[c64::new(x, 0.0)], 3).unwrap();
    assert_eq!(&result[..2], &eval(x));
    assert_eq!(
        &result[2..4],
        &[c64::new(2.0 * x, 1.0), c64::new(-1.0, 2.0 * x)]
    );
    assert_eq!(&result[4..], &[c64::new(2.0, 0.0), c64::new(0.0, 2.0)]);
}

#[test]
fn distant_polynomial_extrapolation_preserves_a_line() {
    // All values and the slope of p(x) = x are exact in this test.
    let p = BarycentricInterpolator::new(vec![0.0, 1.0], Some(vec![0.0, 1.0]), &[]).unwrap();
    let x = [-1e100, 1e16, 0.25, 1e8, 1e100];
    assert_eq!(p.eval(&x).unwrap(), x);
    assert_eq!(p.derivative(&x, 1).unwrap(), [1.0; 5]);
}

#[test]
fn distant_polynomial_extrapolation_preserves_complex_batches() {
    let a = c64::new(1.0, -2.0);
    let b = c64::new(-3.0, 1.0);
    let one = c64::new(1.0, 0.0);
    let p = BarycentricInterpolator::new(
        vec![one, c64::new(0.0, 0.0)],
        Some(vec![a, b, c64::new(0.0, 0.0), c64::new(0.0, 0.0)]),
        &[2],
    )
    .unwrap();
    let query = c64::new(1e80, 1e80);
    for (got, expected) in p
        .eval(&[query])
        .unwrap()
        .into_iter()
        .zip([a * query, b * query])
    {
        assert!((got - expected).norm() <= 2e-15 * expected.norm());
    }
}

#[test]
fn distant_floater_hormann_extrapolation_preserves_the_single_window() {
    let p =
        FloaterHormannInterpolator::with_degree(vec![0.0, 1.0], vec![0.0, 1.0], 1, &[]).unwrap();
    let x = [-1e100, 1e8, 1e16, 1e100];
    assert_eq!(p.eval(&x).unwrap(), x);
}

#[test]
fn distant_floater_hormann_blends_adjacent_windows() {
    // For these equally spaced samples and d=1, three nodes give x². Four
    // nodes give x*(3 - 5/x + 6/x²)/(1 - 3/x + 6/x²).
    let three = FloaterHormannInterpolator::with_degree(vec![0., 1., 2.], vec![0., 1., 4.], 1, &[])
        .unwrap();
    let four =
        FloaterHormannInterpolator::with_degree(vec![0., 1., 2., 3.], vec![0., 1., 4., 9.], 1, &[])
            .unwrap();
    for x in [-1e100, 1e100] {
        assert!((three.eval(&[x]).unwrap()[0] / (x * x) - 1.0).abs() <= 3e-15);
    }
    for x in [-1e200, -32.0, 32.0, 1e200] {
        let r: f64 = 1.0 / x;
        let expected = x * (3.0 - 5.0 * r + 6.0 * r * r) / (1.0 - 3.0 * r + 6.0 * r * r);
        assert!((four.eval(&[x]).unwrap()[0] / expected - 1.0).abs() <= 3e-15);
    }
}

#[test]
fn hermite_rejects_unrepresentable_power_coefficients() {
    let h = 2.0_f64.powi(-700);
    // p(x) = 3(x/h)² - 2(x/h)³ has p(h/2) = 1/2, but the
    // public f64 power coefficients 3/h² and -2/h³ overflow.
    let result = CubicHermiteSpline::new(&[0.0, h], &[0.0, 1.0], &[0.0, 0.0]);
    assert!(matches!(
        result,
        Err(PiecewiseError::UnrepresentableCoefficients {
            interval: 0,
            component: 0
        })
    ));
}

#[test]
fn hermite_recovers_a_finite_line_after_sample_difference_overflow() {
    let m = 2.0_f64.powi(1023);
    let slope = m / 2.0;
    let h = CubicHermiteSpline::new(&[0.0, 4.0], &[-m, m], &[slope, slope]).unwrap();
    assert_eq!(h.coefficients(), [0.0, 0.0, slope, -m]);
    assert_eq!(
        h.eval(&[0.0, 1.0, 2.0, 3.0, 4.0]),
        [-m, -slope, 0.0, slope, m]
    );

    let slope = c64::new(slope, 1.0);
    let y = [c64::new(-m, 1.0), c64::new(m, 5.0)];
    let h = CubicHermiteSpline::new(&[0.0, 4.0], &y, &[slope, slope]).unwrap();
    assert_eq!(h.eval(&[0.0, 2.0, 4.0]), [y[0], c64::new(0.0, 3.0), y[1]]);
}

#[test]
fn hermite_recovers_finite_coefficients_after_slope_sum_overflow() {
    let slope = 2.0_f64.powi(1023);
    let h = CubicHermiteSpline::new(&[0.0, 8.0], &[0.0, 0.0], &[slope, slope]).unwrap();
    assert_eq!(
        h.coefficients(),
        [slope / 32.0, -3.0 * (slope / 8.0), slope, 0.0]
    );
    assert_eq!(h.eval(&[0.0, 4.0, 8.0]), [0.0; 3]);
}

#[test]
fn hermite_preserves_quadratics_with_an_overflowing_knot_difference() {
    let m = 2.0_f64.powi(1023);
    // In local coordinates z = x + m, p(z) = -2^-1025 z^2 + z - m/2.
    let h = CubicHermiteSpline::new(&[-m, m], &[-m / 2.0, m / 2.0], &[1.0, 0.0]).unwrap();
    assert_eq!(h.coefficients(), [0.0, -0.25 / m, 1.0, -m / 2.0]);
    assert_eq!(h.eval(&[-m, 0.0, m]), [-m / 2.0, m / 4.0, m / 2.0]);
}

#[test]
fn hermite_preserves_far_extrapolation_from_a_nearly_linear_segment() {
    let spline = CubicHermiteSpline::new(
        &[-1.0, -0.9999993678504467],
        &[-0.40625, -0.40624956539730706],
        &[0.6875, 0.6874996049066041],
    )
    .unwrap();
    // Hermite basis evaluated from the exact binary64 inputs with mpmath
    // 1.3.0 at 180 decimal digits.
    let query = [-1.06];
    let expected_value = -0.5201944352535215_f64;
    let expected_derivative = 4.303452915450672_f64;
    assert!(
        (spline.eval(&query)[0] - expected_value).abs() <= 2e-12 + 2e-11 * expected_value.abs()
    );
    assert!(
        (spline.derivative(1).eval(&query)[0] - expected_derivative).abs()
            <= 2e-10 + 3e-9 * expected_derivative.abs()
    );
}

#[test]
fn distant_floater_hormann_preserves_quadratics_on_nonuniform_nodes() {
    let nodes = vec![-3.0, -0.5, 0.0, 0.25, 2.0, 4.0];
    let f = |x: f64| (x + 1.0) * x + 2.0;
    let values = nodes.iter().copied().map(f).collect();
    let r = FloaterHormannInterpolator::with_degree(nodes, values, 2, &[]).unwrap();
    let queries = [-1e100, -64.0, 64.0, 1e100];
    let result = r.eval(&queries).unwrap();
    for (&x, y) in queries.iter().zip(result) {
        assert!((y / f(x) - 1.0).abs() <= 4e-15, "q={x}, got {y}");
    }
}

#[test]
fn distant_extrapolation_preserves_quadratics_across_node_scales() {
    for scale in [2.0_f64.powi(-700), 2.0_f64.powi(700)] {
        // The polynomial is (x/scale)^2, so the answers are exact even
        // when the power coefficient in the original coordinates is out of range.
        let nodes = vec![0.0, scale, 2.0 * scale];
        let values = vec![0.0, 1.0, 4.0];
        let polynomial =
            BarycentricInterpolator::new(nodes.clone(), Some(values.clone()), &[]).unwrap();
        let rational = FloaterHormannInterpolator::with_degree(nodes, values, 1, &[]).unwrap();
        let queries = [-8.0 * scale, 16.0 * scale];
        for result in [polynomial.eval(&queries), rational.eval(&queries)] {
            for (got, expected) in result.unwrap().into_iter().zip([64.0, 256.0]) {
                assert!(
                    (got / expected - 1.0).abs() <= 2e-15,
                    "scale={scale}, got {got}"
                );
            }
        }
    }

    // The normalized coordinate is outside the f64 range, while the
    // interpolated value is 2^500.
    let node = 2.0_f64.powi(-700);
    let polynomial =
        BarycentricInterpolator::new(vec![0.0, node], Some(vec![0.0, 2.0_f64.powi(-900)]), &[])
            .unwrap();
    assert_eq!(
        polynomial.eval(&[2.0_f64.powi(700)]).unwrap(),
        [2.0_f64.powi(500)]
    );
}
