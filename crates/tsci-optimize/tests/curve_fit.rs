//! Fixed, analytic least-squares fixtures; no generated or network data.
use colmat::Mat;
use tsci_optimize::curve_fit::{curve_fit, Sigma};
use tsci_optimize::least_squares::Options;

fn close(actual: f64, expected: f64) {
    // Forward-difference Jacobian rounding dominates these small exact fixtures.
    assert!(
        (actual - expected).abs() <= 2e-6,
        "{actual} != {expected} (atol 2e-6)"
    );
}

#[test]
fn linear_covariance_and_residual_scaling() {
    // X = [[1,-1],[1,0],[1,1]]; (X^T X)^-1 = diag(1/3,1/2).
    // Noise [1,-2,1] is orthogonal to both columns; residual variance = 6.
    for absolute in [true, false] {
        let fit = curve_fit(
            |x, p| p[0] + p[1] * x,
            &[-1., 0., 1.],
            &[2., 1., 6.],
            &[0., 0.],
            None,
            None,
            absolute,
            &Options::default(),
        )
        .unwrap();
        assert_eq!(fit.popt.len(), 2);
        assert_eq!((fit.pcov.nrows(), fit.pcov.ncols()), (2, 2));
        close(fit.popt[0], 3.);
        close(fit.popt[1], 2.);
        let scale = if absolute { 1. } else { 6. };
        close(fit.pcov[(0, 0)], scale / 3.);
        close(fit.pcov[(1, 1)], scale / 2.);
        close(fit.pcov[(0, 1)], 0.);
        close(fit.pcov[(1, 0)], 0.);
    }
}

#[test]
fn weights_and_correlations() {
    // Unequal weights must move the optimum, not merely rescale its covariance.
    let fit = curve_fit(
        |_, p| p[0],
        &[0., 1.],
        &[2., 4.],
        &[0.],
        None,
        Some(Sigma::StdDev(&[1., 2.])),
        true,
        &Options::default(),
    )
    .unwrap();
    close(fit.popt[0], 2.4);
    close(fit.pcov[(0, 0)], 0.8);
    let diagonal = Mat::from_fn(3, 3, |i, j| if i == j { 4. } else { 0. });
    for sigma in [
        Sigma::StdDev(&[2., 2., 2.]),
        Sigma::Covariance(diagonal.as_ref()),
    ] {
        let fit = curve_fit(
            |x, p| p[0] + p[1] * x,
            &[-1., 0., 1.],
            &[1., 3., 5.],
            &[0., 0.],
            None,
            Some(sigma),
            true,
            &Options::default(),
        )
        .unwrap();
        close(fit.popt[0], 3.);
        close(fit.popt[1], 2.);
        close(fit.pcov[(0, 0)], 4. / 3.);
        close(fit.pcov[(1, 1)], 2.);
    }
    // For a constant model and C=[[2,-1],[-1,2]], covariance = 1/(1^T C^-1 1)=1/2.
    let covariance = Mat::from_fn(2, 2, |i, j| if i == j { 2. } else { -1. });
    let fit = curve_fit(
        |_, p| p[0],
        &[0., 1.],
        &[2., 4.],
        &[0.],
        None,
        Some(Sigma::Covariance(covariance.as_ref())),
        true,
        &Options::default(),
    )
    .unwrap();
    close(fit.popt[0], 3.);
    close(fit.pcov[(0, 0)], 0.5);
}

#[test]
fn rank_deficient_and_nonconverged_covariance_is_nan() {
    // Nonzero identical derivative columns at nonzero parameters.
    let fit = curve_fit(
        |_, p| p[0] + p[1],
        &[0., 1., 2.],
        &[2., 2., 2.],
        &[1., 1.],
        None,
        None,
        true,
        &Options::default(),
    )
    .unwrap();
    assert!(fit.status.is_success());
    assert_eq!(fit.popt, vec![1., 1.]);
    assert_eq!((fit.pcov.nrows(), fit.pcov.ncols()), (2, 2));
    for j in 0..2 {
        for i in 0..2 {
            assert!(fit.pcov[(i, j)].is_nan());
        }
    }
    let fit = curve_fit(
        |_, p| p[0],
        &[0., 1.],
        &[2., 2.],
        &[0.],
        None,
        None,
        true,
        &Options {
            max_nfev: Some(1),
            ..Options::default()
        },
    )
    .unwrap();
    assert!(!fit.status.is_success());
    assert_eq!(fit.popt, vec![0.]);
    assert_eq!((fit.pcov.nrows(), fit.pcov.ncols()), (1, 1));
    assert!(fit.pcov[(0, 0)].is_nan());
}

#[test]
fn validation_and_budget() {
    use tsci_optimize::curve_fit::Error;
    let options = Options::default();
    let never = |_: f64, _: &[f64]| -> f64 { panic!("invalid input reached model") };
    assert!(matches!(
        curve_fit(never, &[0.], &[], &[0.], None, None, true, &options),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        curve_fit(
            never,
            &[0.],
            &[1.],
            &[0.],
            Some((&[0.], &[1.])),
            None,
            true,
            &options
        ),
        Err(Error::UnsupportedBounds)
    ));
    assert!(matches!(
        curve_fit(
            never,
            &[0.],
            &[1.],
            &[0.],
            Some((&[], &[])),
            None,
            true,
            &options
        ),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        curve_fit(
            never,
            &[0.],
            &[1.],
            &[0.],
            None,
            Some(Sigma::StdDev(&[0.])),
            true,
            &options
        ),
        Err(Error::InvalidInput(_))
    ));
    let indefinite = Mat::from_fn(2, 2, |i, j| if i == j { 1. } else { 2. });
    assert!(matches!(
        curve_fit(
            never,
            &[0., 1.],
            &[1., 1.],
            &[0.],
            None,
            Some(Sigma::Covariance(indefinite.as_ref())),
            true,
            &options
        ),
        Err(Error::Cholesky(_))
    ));
    let mut calls = 0;
    let fit = curve_fit(
        |_, p| {
            calls += 1;
            p[0]
        },
        &[0.],
        &[2.],
        &[2.],
        Some((&[f64::NEG_INFINITY], &[f64::INFINITY])),
        None,
        true,
        &Options {
            max_nfev: Some(1),
            ..options
        },
    )
    .unwrap();
    assert!(fit.status.is_success());
    assert_eq!(calls, 1);
    assert_eq!(fit.function_evaluations, 1);
    assert!(fit.pcov[(0, 0)].is_nan());
}

#[test]
fn zero_degrees_of_freedom() {
    for absolute in [true, false] {
        let fit = curve_fit(
            |_, p| p[0],
            &[0.],
            &[2.],
            &[2.],
            None,
            None,
            absolute,
            &Options::default(),
        )
        .unwrap();
        if absolute {
            close(fit.pcov[(0, 0)], 1.);
        } else {
            assert!(fit.pcov[(0, 0)].is_nan());
        }
    }
}
