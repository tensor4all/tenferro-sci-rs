use tsci_interpolate::{
    Akima1DInterpolator, BarycentricInterpolator, CubicHermiteSpline, Extrapolate,
    FloaterHormannInterpolator, GridInterpolationMethod, GridInterpolationOptions, PPoly,
    PchipInterpolator, RegularGridInterpolator,
};

#[test]
fn hermite_reproduces_a_line_on_a_tiny_interval() {
    let width = 2.0_f64.powi(-700);
    let ordinate = 1.0_f64.next_up();
    let slope = ordinate / width;
    let spline =
        CubicHermiteSpline::new(&[0.0, width], &[0.0, ordinate], &[slope, slope]).unwrap();

    // All four coefficients and the midpoint of this binary64 line are exact.
    assert_eq!(spline.coefficients(), &[0.0, 0.0, slope, 0.0]);
    assert_eq!(spline.eval(&[width / 2.0]), [ordinate / 2.0]);
}

#[test]
fn infinite_grid_knots_are_independent_of_storage_direction() {
    for method in [
        GridInterpolationMethod::Linear,
        GridInterpolationMethod::Nearest,
    ] {
        let options = GridInterpolationOptions {
            method,
            bounds_error: false,
            fill_value: None,
        };
        let ascending =
            RegularGridInterpolator::new(&[&[0.0, f64::INFINITY]], &[1.0, 3.0], &[2], options)
                .unwrap();
        let descending =
            RegularGridInterpolator::new(&[&[f64::INFINITY, 0.0]], &[3.0, 1.0], &[2], options)
                .unwrap();

        // SciPy 1.16.3 returns the finite endpoint for either layout.
        assert_eq!(ascending.evaluate(&[&[1.0]]).unwrap(), [1.0]);
        assert_eq!(descending.evaluate(&[&[1.0]]).unwrap(), [1.0]);
    }
}

#[test]
fn nearest_resolves_a_query_just_above_the_midpoint() {
    let options = GridInterpolationOptions {
        method: GridInterpolationMethod::Nearest,
        ..Default::default()
    };
    let ascending =
        RegularGridInterpolator::new(&[&[-1.0, 1.0]], &[0.0, 1.0], &[2], options).unwrap();
    let descending =
        RegularGridInterpolator::new(&[&[1.0, -1.0]], &[1.0, 0.0], &[2], options).unwrap();
    let queries: &[&[f64]] = &[&[-1e-17], &[0.0], &[1e-17]];
    assert_eq!(ascending.evaluate(queries).unwrap(), [0.0, 0.0, 1.0]);
    assert_eq!(descending.evaluate(queries).unwrap(), [0.0, 0.0, 1.0]);
}

#[test]
fn barycentric_values_survive_an_unrepresentable_reciprocal() {
    let x = vec![0.0, 0.5, 1.0, 1.5];
    let y = vec![1.0, 1.25, 2.0, 3.25];
    let q = [f64::from_bits(1)];
    let poly = BarycentricInterpolator::new(x.clone(), Some(y.clone()), &[]).unwrap();
    let fh = FloaterHormannInterpolator::new(x, y, &[]).unwrap();

    // The sample polynomial is 1+x². Its value rounds to 1.
    assert_eq!(poly.eval(&q).unwrap(), [1.0]);
    assert_eq!(fh.eval(&q).unwrap(), [1.0]);
    assert_eq!(poly.derivative(&q, 1).unwrap(), [2.0 * q[0]]);
}

#[test]
fn barycentric_constants_extrapolate_without_cancellation() {
    let x = vec![0.0, 1.0, 2.0, 3.0];
    let y = vec![1.0; 4];
    let q = [1e8, -1e20];
    let poly = BarycentricInterpolator::new(x.clone(), Some(y.clone()), &[]).unwrap();
    let fh = FloaterHormannInterpolator::new(x, y, &[]).unwrap();
    assert_eq!(poly.eval(&q).unwrap(), [1.0, 1.0]);
    assert_eq!(fh.eval(&q).unwrap(), [1.0, 1.0]);
}

#[test]
fn pchip_preserves_a_line_with_subnormal_slope() {
    let m = 1e-310;
    let spline = PchipInterpolator::new(&[0.0, 1.0, 2.0], &[0.0, m, 2.0 * m]).unwrap();
    assert_eq!(spline.derivative(1).eval(&[1.0]), [m]);
    assert!((spline.eval(&[0.5])[0] - m / 2.0).abs() <= f64::from_bits(2));
}

#[test]
fn akima_matches_the_scipy_small_weight_fallback() {
    let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let slopes = [0.0, 1e-6, 1.0, 1.00001, 1.00003, 1e6, 1e6];
    let mut y = [0.0; 8];
    for (i, slope) in slopes.into_iter().enumerate() {
        y[i + 1] = y[i] + slope;
    }
    let spline = Akima1DInterpolator::new(&x, &y).unwrap();
    // SciPy 1.16.3 uses the mean of the outer slopes below its weight threshold.
    assert!((spline.derivative(1).eval(&[2.0])[0] - 0.500005).abs() < 1e-14);
}

#[test]
fn empty_integral_outside_a_disabled_domain_is_nan() {
    let p = PPoly::new(vec![1.0], 0, vec![0.0, 2.0], &[], Extrapolate::Disabled).unwrap();
    assert!(p.integrate(3.0, 3.0)[0].is_nan());
    assert_eq!(p.integrate(2.0, 2.0), [0.0]);
}
