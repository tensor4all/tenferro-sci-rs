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
    let spline = CubicHermiteSpline::new(&[0.0, width], &[0.0, ordinate], &[slope, slope]).unwrap();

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
    let y = vec![1.0, 1.75, 3.0, 4.75];
    let q = [f64::from_bits(1)];
    let poly = BarycentricInterpolator::new(x.clone(), Some(y.clone()), &[]).unwrap();
    let fh = FloaterHormannInterpolator::new(x, y, &[]).unwrap();

    // The sample polynomial is 1+x+x². Its value and derivative round to 1.
    assert_eq!(poly.eval(&q).unwrap(), [1.0]);
    assert_eq!(fh.eval(&q).unwrap(), [1.0]);
    assert!((poly.derivative(&q, 1).unwrap()[0] - 1.0).abs() <= 2e-15);
}

#[test]
fn barycentric_constants_extrapolate_without_cancellation() {
    let x = vec![0.0, 1.0, 2.0, 3.0];
    let y = vec![1.0; 4];
    let queries = [1e8, 1e100, -1e20];
    let poly = BarycentricInterpolator::new(x.clone(), Some(y.clone()), &[]).unwrap();
    let fh = FloaterHormannInterpolator::new(x, y, &[]).unwrap();
    for q in queries {
        assert_eq!(poly.eval(&[q]).unwrap(), [1.0]);
        assert_eq!(fh.eval(&[q]).unwrap(), [1.0]);
    }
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

#[test]
fn clustered_polynomial_weights_keep_the_audit_point_accurate() {
    // Exact binary64 samples from the audit. The expected value comes from
    // mpmath at 160 and 320 decimal digits. The tolerance accounts for binary64
    // evaluation where the Lebesgue function is about 8e13.
    let x = vec![
        0.0,
        8.218952905399851e-05,
        0.0006575162324319881,
        0.00221911728445796,
        0.0052601298594559046,
        0.010273691131749814,
        0.01775293827566368,
        0.028191008465521496,
        0.042081038875647236,
        0.0599161666803649,
        0.08218952905399851,
        0.10939426317087204,
        0.14202350620530943,
        0.18057039533163471,
        0.22552806772417197,
        0.277389660557245,
        0.3366483110051779,
        0.4037971562422947,
        0.4793293334429192,
        0.5637379797813759,
        0.6575162324319881,
        0.7611572285690802,
        0.8751541053669764,
        1.0,
    ];
    let y = vec![
        0.125,
        0.12508218615163347,
        0.12565730013969964,
        0.12721665777569738,
        0.13024633176197548,
        0.135221187860776,
        0.14259675365121796,
        0.15279924306725878,
        0.16621426138065584,
        0.1831749671316811,
        0.20395076971681847,
        0.22873799391689617,
        0.2576543455910765,
        0.2907394660718393,
        0.32796436647355764,
        0.36925308717247085,
        0.41452053212881546,
        0.4637310825025716,
        0.5169832991627308,
        0.5746267792061812,
        0.6374180374862464,
        0.7067231404025959,
        0.7847757258236779,
        0.875,
    ];
    let interpolator = BarycentricInterpolator::new(x, Some(y), &[]).unwrap();
    let result = interpolator.eval(&[0.4603369082212623]).unwrap()[0];
    assert!((result - 0.5041804008695011).abs() <= 0.012, "{result}");
}

#[test]
fn one_dimensional_grid_keeps_batch_and_fill_layout() {
    let options = GridInterpolationOptions {
        method: GridInterpolationMethod::Slinear,
        bounds_error: false,
        fill_value: Some(-7.0),
    };
    let grid =
        RegularGridInterpolator::new(&[&[2.0, 0.0]], &[8.0, 16.0, 0.0, 0.0], &[2, 2], options)
            .unwrap();
    let result = grid
        .evaluate(&[&[0.5], &[2.0], &[3.0], &[f64::NAN]])
        .unwrap();
    assert_eq!(&result[..6], &[2.0, 4.0, 8.0, 16.0, -7.0, -7.0]);
    assert!(result[6..].iter().all(|value| value.is_nan()));
}
