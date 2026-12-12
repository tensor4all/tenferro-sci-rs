use tsci_interpolate::{
    c64, Akima1DInterpolator, AkimaMethod, BarycentricInterpolator, Extrapolate,
    FloaterHormannInterpolator, GridInterpolationMethod, GridInterpolationOptions, PPoly,
    RegularGridInterpolator,
};

#[test]
fn decimal_period_does_not_count_an_extra_cycle() {
    let p = PPoly::new(vec![1.0], 0, vec![0.0, 0.2], &[], Extrapolate::Periodic).unwrap();
    assert!((p.integrate(0.0, 1.0)[0] - 1.0_f64).abs() <= 2e-15);
    assert!((p.integrate(1.0, 0.0)[0] + 1.0_f64).abs() <= 2e-15);

    let tiny = PPoly::new(
        vec![1.0],
        0,
        vec![0.0, f64::from_bits(1)],
        &[],
        Extrapolate::Periodic,
    )
    .unwrap();
    assert_eq!(tiny.integrate(0.0, 1.0), [1.0]);
}

#[test]
fn descending_roots_follow_traversal_and_deduplicate_the_boundary() {
    // (x-1.5)(x-1) around 2 and (x-1)(x-0.5) around 1.
    let p = PPoly::new(
        vec![1.0, 1.0, 1.5, 0.5, 0.5, 0.0],
        2,
        vec![2.0, 1.0, 0.0],
        &[],
        Extrapolate::Disabled,
    )
    .unwrap();
    let roots = p.roots().unwrap();
    assert_eq!(roots.len(), 3, "{roots:?}");
    for (got, want) in roots.into_iter().zip([1.5, 1.0, 0.5]) {
        assert!((got - want).abs() <= 2e-15, "{got} vs {want}");
    }
}

#[test]
fn quadratic_roots_survive_large_unscaled_residuals() {
    let p = PPoly::new(
        vec![17.0, -1e200, 1.0],
        2,
        vec![0.0, 1e200],
        &[],
        Extrapolate::Disabled,
    )
    .unwrap();
    let roots = p.roots().unwrap();
    assert_eq!(roots.len(), 2, "{roots:?}");
    // The correction from the constant term is below one ulp in each root.
    for (got, want) in roots.into_iter().zip([1e-200, 1e200 / 17.0]) {
        assert!((got / want - 1.0).abs() <= 2e-15, "{got} vs {want}");
    }
}

#[test]
fn zero_interval_marks_a_shared_root_once() {
    let p = PPoly::new(
        vec![1.0, 0.0, -1.0, 0.0],
        1,
        vec![0.0, 1.0, 2.0],
        &[],
        Extrapolate::Disabled,
    )
    .unwrap();
    let roots = p.roots().unwrap();
    assert_eq!(roots.len(), 2, "{roots:?}");
    assert_eq!(roots[0], 1.0);
    assert!(roots[1].is_nan());
}

#[test]
fn floater_hormann_reproduces_a_line_on_nonreal_nodes() {
    let nodes = vec![c64::new(0.0, 0.0), c64::new(1.0, 0.0), c64::new(0.0, 1.0)];
    let query = c64::new(0.5, 0.5);
    for degree in [1, 2] {
        let p = FloaterHormannInterpolator::with_degree(nodes.clone(), nodes.clone(), degree, &[])
            .unwrap();
        assert!((p.eval(&[query]).unwrap()[0] - query).norm() <= 2e-14);
    }
}

#[test]
fn polynomial_derivative_handles_an_overflowing_node_difference() {
    let p =
        BarycentricInterpolator::new(vec![-1e308, 1e308], Some(vec![-1e308, 1e308]), &[]).unwrap();
    for got in p.derivative(&[-1.5e308, 0.0, 1.5e308], 1).unwrap() {
        assert!((got - 1.0_f64).abs() <= 2e-15);
    }
    let infinity = [f64::NEG_INFINITY, f64::INFINITY];
    assert_eq!(p.eval(&infinity).unwrap(), infinity);
    for got in p.derivative(&infinity, 1).unwrap() {
        assert!((got - 1.0_f64).abs() <= 2e-15);
    }
}

#[test]
fn polynomial_infinity_uses_the_degree_and_sign_of_each_component() {
    // Choose dyadic nodes when testing the parity of the exact polynomial.
    let p = BarycentricInterpolator::new(
        vec![0.0, 0.25, 0.5, 1.0],
        Some(vec![
            5.0, 0.0, 0.0, 0.0, 5.0, 0.25, 0.0625, 0.015625, 5.0, 0.5, 0.25, 0.125, 5.0, 1.0, 1.0,
            1.0,
        ]),
        &[4],
    )
    .unwrap();
    let (neg, pos) = (f64::NEG_INFINITY, f64::INFINITY);
    assert_eq!(
        p.eval(&[neg, pos]).unwrap(),
        [5.0, neg, pos, neg, 5.0, pos, pos, pos]
    );
    assert_eq!(
        p.derivative(&[neg, pos], 1).unwrap(),
        [0.0, 1.0, neg, pos, 0.0, 1.0, pos, pos]
    );
    let quadratic =
        BarycentricInterpolator::new(vec![0.0, 0.3, 1.0], Some(vec![0.0, 0.09, 1.0]), &[]).unwrap();
    assert_eq!(quadratic.eval(&[neg, pos]).unwrap(), [pos, pos]);
}

#[test]
fn nearest_midpoint_at_the_finite_limits_chooses_the_lower_coordinate() {
    let lo = -f64::MAX;
    let hi = f64::from_bits(f64::MAX.to_bits() - 3);
    let options = GridInterpolationOptions {
        method: GridInterpolationMethod::Nearest,
        ..Default::default()
    };
    for (axis, samples) in [([lo, hi], [1.0, 2.0]), ([hi, lo], [2.0, 1.0])] {
        let grid = RegularGridInterpolator::new(&[&axis], &samples, &[2], options).unwrap();
        assert_eq!(grid.evaluate(&[&[lo.midpoint(hi)]]).unwrap(), [1.0]);
    }
}

#[test]
fn akima_weighted_slopes_keep_their_scale() {
    let nodes = [0.0, 1.0, 2.0, 3.0, 4.0];
    for scale in [1e-170, 1e160] {
        // Slopes 1, 3, 6, 9. At x=2 the Akima weights are 3 and 2, making
        // the derivative 4.2. Makima uses 10.5 and 4, making it 55.5/14.5.
        let values = [0.0, 1.0, 4.0, 10.0, 19.0].map(|v| v * scale);
        for (method, want) in [
            (AkimaMethod::Akima, 4.2),
            (AkimaMethod::Makima, 55.5 / 14.5),
        ] {
            let p = Akima1DInterpolator::with_options(&nodes, &values, &[], method, true).unwrap();
            let got = p.derivative(1).eval(&[2.0])[0] / scale;
            assert!(
                (got - want).abs() <= 3e-14,
                "{scale} {method:?}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn barycentric_numerator_overflow_is_rescaled() {
    let p = BarycentricInterpolator::new(vec![0.0, 1.0], Some(vec![1e308, 0.0]), &[]).unwrap();
    let q = 1e-10_f64;
    let got = p.eval(&[q]).unwrap()[0];
    assert!((got / ((1.0 - q) * 1e308) - 1.0_f64).abs() <= 2e-15);
}

#[test]
fn finite_floater_hormann_nodes_can_have_an_overflowing_difference() {
    let p = FloaterHormannInterpolator::with_degree(vec![-1e308, 1e308], vec![0.0, 1.0], 1, &[])
        .unwrap();
    assert!((p.eval(&[0.0]).unwrap()[0] - 0.5_f64).abs() <= 2e-15);
}

#[test]
fn complex_weights_keep_their_phase_when_the_unscaled_norm_overflows() {
    let w = c64::new(f64::MAX, f64::MAX);
    let x = vec![c64::new(0.0, 0.0), c64::new(1.0, 0.0)];
    let p = BarycentricInterpolator::with_weights(x.clone(), Some(x), vec![-w, w], &[]).unwrap();
    let q = c64::new(0.25, 0.125);
    assert!((p.eval(&[q]).unwrap()[0] - q).norm() <= 2e-15);

    let p = BarycentricInterpolator::new(vec![-w, w], None, &[]).unwrap();
    let expected = c64::new(0.5_f64.sqrt(), -0.5_f64.sqrt());
    assert!((p.weights()[0] + expected).norm() <= 2e-15);
    assert!((p.weights()[1] - expected).norm() <= 2e-15);
}

#[test]
fn unordered_duplicate_reports_the_first_repeated_input_index() {
    use tsci_interpolate::InterpolationError;
    let error =
        BarycentricInterpolator::new(vec![3.0, -0.0, 4.0, 0.0, 3.0], None, &[]).unwrap_err();
    assert_eq!(
        error,
        InterpolationError::DuplicateNode {
            index: 3,
            first_index: 1
        }
    );
}
