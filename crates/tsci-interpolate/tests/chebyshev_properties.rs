//! Properties of `ChebyshevSeries`: exactness, convergence, limits and errors, and the applicable tests of chebfun.
//!
//! The tests named `chebfun_*` are ported from chebfun (BSD-3-Clause, `LICENSE-BSD-3-Clause-chebfun`), commit
//! `7574c77680d7e82b79626300bf255498271a72df`, `tests/chebtech2/test_{chebpts,vals2coeffs,coeffs2vals}.m` and
//! `tests/chebtech/test_{diff,cumsum,sum,roots}.m`, with their tolerances.

use std::cell::RefCell;
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use tsci_interpolate::{
    c64, chebyshev_lobatto_points, chebyshev_lobatto_weights, BarycentricInterpolator,
    ChebyshevConfig, ChebyshevError, ChebyshevSeries, Scalar,
};

const EPS: f64 = f64::EPSILON;

fn fit(f: impl FnMut(f64) -> f64) -> ChebyshevSeries<f64> {
    ChebyshevSeries::fit(f, -1.0, 1.0, &ChebyshevConfig::default()).unwrap()
}

fn grid(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..=n)
        .map(|i| {
            let s = i as f64 / n as f64;
            (a * (1.0 - s) + b * s).clamp(a, b)
        })
        .collect()
}

/// The largest difference between the series and `f` on 201 equidistant points, the ends included.
fn error<T: Scalar>(s: &ChebyshevSeries<T>, f: impl Fn(f64) -> T) -> f64 {
    let (a, b) = s.interval();
    error_at(s, f, &grid(a, b, 200))
}

/// The same on 100 points spread over the interior of `[-1, 1]`, in place of chebfun's 100 random ones.
fn error_inside(s: &ChebyshevSeries<f64>, f: impl Fn(f64) -> f64) -> f64 {
    let golden = (5f64.sqrt() - 1.0) / 2.0;
    let x: Vec<f64> = (1..=100)
        .map(|i| 2.0 * (i as f64 * golden).fract() - 1.0)
        .collect();
    error_at(s, f, &x)
}

fn error_at<T: Scalar>(s: &ChebyshevSeries<T>, f: impl Fn(f64) -> T, x: &[f64]) -> f64 {
    let y = s.eval(x).unwrap();
    x.iter()
        .zip(y)
        .map(|(&x, y)| (y - f(x)).abs())
        .fold(0.0, f64::max)
}

/// The largest magnitude at the points of the series (chebfun's `vscale`).
fn scale(s: &ChebyshevSeries<f64>) -> f64 {
    s.lobatto_values()
        .unwrap()
        .iter()
        .fold(0.0, |m, v| m.max(v.abs()))
}

fn close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tol, "{got:?} vs {want:?}");
    }
}

#[test]
fn chebfun_chebpts() {
    assert_eq!(chebyshev_lobatto_points(-1.0, 1.0, 0).unwrap(), [0.0]);
    assert_eq!(chebyshev_lobatto_points(-1.0, 1.0, 1).unwrap(), [-1.0, 1.0]);
    assert_eq!(
        chebyshev_lobatto_points(-1.0, 1.0, 2).unwrap(),
        [-1.0, 0.0, 1.0]
    );
    assert_eq!(chebyshev_lobatto_weights(0), [1.0]);
    assert_eq!(chebyshev_lobatto_weights(1), [-0.5, 0.5]);
    assert_eq!(chebyshev_lobatto_weights(2), [0.5, -1.0, 0.5]);
    let x = chebyshev_lobatto_points(-1.0, 1.0, 128).unwrap();
    assert_eq!((x.len(), x[64]), (129, 0.0));
    assert!((0..64).all(|j| x[j] == -x[128 - j]));
}

#[test]
fn chebfun_vals2coeffs() {
    let tol = 100.0 * EPS;
    let convert = |v: &[f64]| ChebyshevSeries::from_values(-1.0, 1.0, v, &[]).unwrap();
    assert_eq!(convert(&[SQRT_2]).coefficients(), [SQRT_2]);
    let (v, want) = (
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [3.0, 1.0 + FRAC_1_SQRT_2, 0.0, 1.0 - FRAC_1_SQRT_2, 0.0],
    );
    close(convert(&v).coefficients(), &want, tol);
    let z: Vec<c64> = v.iter().map(|&v| c64::new(v, v)).collect();
    let c = ChebyshevSeries::from_values(-1.0, 1.0, &z, &[]).unwrap();
    for (c, w) in c.coefficients().iter().zip(want) {
        assert!((c - c64::new(w, w)).norm() <= tol);
    }
    // two columns, the second reversed: the odd coefficients change sign
    let both: Vec<f64> = (0..5).flat_map(|i| [v[i], v[4 - i]]).collect();
    let c = ChebyshevSeries::from_values(-1.0, 1.0, &both, &[2]).unwrap();
    close(c.component(0).unwrap().coefficients(), &want, tol);
    let flipped = [want[0], -want[1], want[2], -want[3], want[4]];
    close(c.component(1).unwrap().coefficients(), &flipped, tol);
}

#[test]
fn chebfun_coeffs2vals() {
    let tol = 100.0 * EPS;
    let c = [1.0, 2.0, 3.0, 4.0, 5.0];
    let want = [3.0, -4.0 + SQRT_2, 3.0, -4.0 - SQRT_2, 15.0];
    let s = ChebyshevSeries::from_coefficients(-1.0, 1.0, &c, &[]).unwrap();
    close(&s.lobatto_values().unwrap(), &want, tol);
    let z: Vec<c64> = c.iter().map(|&v| c64::new(v, v)).collect();
    let s = ChebyshevSeries::from_coefficients(-1.0, 1.0, &z, &[]).unwrap();
    for (v, w) in s.lobatto_values().unwrap().iter().zip(want) {
        assert!((v - c64::new(w, w)).norm() <= tol);
    }
}

#[test]
fn chebfun_diff() {
    let d = |f: &ChebyshevSeries<f64>, n| f.derivative(n).unwrap();
    let df = d(&fit(|x| x.exp() - x), 1);
    assert!(error_inside(&df, |x| x.exp() - 1.0) < 100.0 * scale(&df) * EPS);
    let df = d(&fit(f64::atan), 1);
    assert!(error_inside(&df, |x| 1.0 / (1.0 + x * x)) < 5000.0 * scale(&df) * EPS);
    let df = d(&fit(f64::sin), 1);
    assert!(error_inside(&df, f64::cos) < 100.0 * scale(&df) * EPS);
    let df = d(&fit(|_| 1.0), 1);
    assert_eq!((df.degree(), df.coefficients()), (0, &[0.0][..]));
    let df = d(&fit(|x| x * x.atan() - x - 0.5 * (x * x).ln_1p()), 2);
    assert!(error_inside(&df, |x| 1.0 / (1.0 + x * x)) < 1e6 * scale(&df) * EPS);
    let df = d(&fit(f64::sin), 4);
    assert!(error_inside(&df, f64::sin) < 1e7 * scale(&df) * EPS);
    let df = d(&fit(|x| x.powi(5) + 3.0 * x.powi(3) - 2.0 * x * x + 4.0), 6);
    assert_eq!(error_inside(&df, |_| 0.0), 0.0);
}

#[test]
fn chebfun_cumsum() {
    let check = |f: fn(f64) -> f64, integral: fn(f64) -> f64, factor: f64| {
        let s = fit(f).antiderivative().unwrap();
        let tol = factor * scale(&s) * EPS;
        assert!(error_inside(&s, |x| integral(x) - integral(-1.0)) < tol);
        assert!(s.eval(&[-1.0]).unwrap()[0].abs() < tol);
    };
    check(|x| x.exp() - 1.0, |x| x.exp() - x, 20.0);
    check(|x| 1.0 / (1.0 + x * x), f64::atan, 10.0);
    check(
        |x| (4.0 * x).sin().powi(2),
        |x| 0.5 * x - 0.0625 * (8.0 * x).sin(),
        10.0,
    );
    // diff(cumsum(f)) = f
    let f = |x: f64| x * (x - 1.0) * x.sin() + 1.0;
    let g = fit(f).antiderivative().unwrap().derivative(1).unwrap();
    assert!(error_inside(&g, f) < 1000.0 * scale(&g) * EPS);
}

#[test]
fn chebfun_sum() {
    let sum = |f: &ChebyshevSeries<f64>| f.integral().unwrap()[0];
    let f = fit(|x| x.exp() - 1.0);
    let exact = 1f64.exp() - (-1f64).exp() - 2.0;
    assert!((sum(&f) - exact).abs() < 10.0 * scale(&f) * EPS);
    let f = fit(|x| 1.0 / (1.0 + x * x));
    assert!((sum(&f) - PI / 2.0).abs() < 10.0 * scale(&f) * EPS);
    // the integral of a derivative
    let f = fit(|x| x * (x * x).sin() - 1.0);
    let ends = f.eval(&[-1.0, 1.0]).unwrap();
    let df = f.derivative(1).unwrap();
    assert!((sum(&df) - (ends[1] - ends[0])).abs() < 10.0 * scale(&df) * EPS);
}

#[test]
fn chebfun_roots() {
    let k = 50; // chebfun uses 500 with its subdivision
    let f = fit(|x| (PI * k as f64 * x).sin());
    let want: Vec<f64> = (-k..=k).map(|j| j as f64 / k as f64).collect();
    close(
        &f.real_roots().unwrap(),
        &want,
        (f.degree() + 1) as f64 * EPS,
    );

    let f = fit(|x| (x - 0.1) * (x + 0.9) * x * (x - 0.9) + 1e-14 * x.powi(5));
    let roots = f.real_roots().unwrap();
    assert_eq!(roots.len(), 4);
    let tol = 1e2 * (f.degree() + 1) as f64 * EPS;
    assert!(f.eval(&roots).unwrap().iter().all(|v| v.abs() < tol));

    let line = ChebyshevSeries::from_values(-1.0, 1.0, &[-1.0, 1.0], &[]).unwrap();
    assert_eq!(line.real_roots().unwrap(), [0.0]);

    let f = fit(|x| (1.0 + 25.0 * x * x) * x.exp());
    assert!(f.real_roots().unwrap().is_empty());
    let tol = 10.0 * (f.degree() + 1) as f64 * EPS;
    let near = |z: c64| {
        let roots = f.complex_roots().unwrap();
        roots.iter().filter(|r| (*r - z).norm() < tol).count()
    };
    assert_eq!(
        (near(c64::new(0.0, 0.2)), near(c64::new(0.0, -0.2))),
        (1, 1)
    );

    let f = fit(|x| (x - 0.5) * (x - 1.0 / 3.0));
    let roots = f.real_roots().unwrap();
    assert_eq!(roots.len(), 2);
    assert!(f.eval(&roots).unwrap().iter().all(|v| v.abs() < EPS));
}

/// A polynomial of degree at most `n` is reproduced at degree `n`, with its derivative and integral.
#[test]
fn polynomials_are_exact() {
    // p = 2 - x + x^3 / 2 - x^6 / 4 and its Chebyshev coefficients on [-1, 1]
    let p = |x: f64| 2.0 - x + 0.5 * x.powi(3) - 0.25 * x.powi(6);
    let dp = |x: f64| -1.0 + 1.5 * x * x - 1.5 * x.powi(5);
    let int = |x: f64| 2.0 * x - x * x / 2.0 + x.powi(4) / 8.0 - x.powi(7) / 28.0;
    let want = [
        2.0 - 10.0 / 128.0,
        -1.0 + 3.0 / 8.0,
        -15.0 / 128.0,
        1.0 / 8.0,
        -6.0 / 128.0,
        0.0,
        -1.0 / 128.0,
    ];
    for n in [6, 7, 12, 33, 100] {
        let s = ChebyshevSeries::interpolate(p, -1.0, 1.0, n).unwrap();
        let mut c = want.to_vec();
        c.resize(n + 1, 0.0);
        let root = ((n + 1) as f64).sqrt();
        close(s.coefficients(), &c, 8.0 * root * EPS);
        for (a, b) in [(-1.0, 1.0), (0.25, 1.5), (-2.0, -1.0)] {
            let s = ChebyshevSeries::interpolate(p, a, b, n).unwrap();
            let size = scale(&s) * (4.0 / (b - a));
            assert!(error(&s, p) <= 32.0 * root * size * EPS);
            let d = s.derivative(1).unwrap();
            let bound = 32.0 * root * (n * n) as f64 * size * EPS;
            assert!(error(&d, dp) <= bound, "{n} [{a}, {b}]");
            let sum = s.integral().unwrap()[0];
            assert!((sum - (int(b) - int(a))).abs() <= 32.0 * root * size * EPS);
        }
    }
    // one degree less is not enough
    let s = ChebyshevSeries::interpolate(p, -1.0, 1.0, 5).unwrap();
    assert!(error(&s, p) > 1e-3);
}

/// `1/(c - x)` is analytic inside the ellipse through `c`. For every smaller `rho` the error of the interpolant is at most
/// `4 M rho^-n / (rho - 1)` (Trefethen, Theorem 8.2), until rounding takes over.
#[test]
fn convergence_follows_the_bernstein_ellipse() {
    let c = 1.25; // the ellipse through c has rho = 2
    let f = |x: f64| 1.0 / (c - x);
    let mut last = f64::INFINITY;
    for n in (2..=60).step_by(2) {
        let measured = error(&ChebyshevSeries::interpolate(f, -1.0, 1.0, n).unwrap(), f);
        let bound = |rho: f64| {
            let largest = 1.0 / (c - (rho + 1.0 / rho) / 2.0);
            4.0 * largest * rho.powi(-(n as i32)) / (rho - 1.0)
        };
        let best = (1..100)
            .map(|i| bound(1.0 + i as f64 / 100.0))
            .fold(f64::INFINITY, f64::min);
        let rounding = 32.0 * 4.0 * ((n + 1) as f64).sqrt() * EPS;
        assert!(measured <= best + rounding, "{n}: {measured:e} > {best:e}");
        if n <= 40 {
            // geometric convergence at the rate 2^-n: two degrees gain a factor 4
            assert!(measured < last / 3.0, "{n}: {measured:e} after {last:e}");
            assert!(measured > best * 1e-3, "{n}: the bound says nothing");
        }
        last = measured;
    }
    assert!(last < 1e-13);
}

#[test]
fn no_point_is_evaluated_twice() {
    let seen = RefCell::new(Vec::new());
    let f = |x: f64| {
        seen.borrow_mut().push(x);
        (40.0 * x).cos()
    };
    let s = ChebyshevSeries::fit(f, -2.0, 3.0, &ChebyshevConfig::default()).unwrap();
    let report = *s.report().unwrap();
    let mut seen = seen.into_inner();
    // every point of the last grid once, and the two off-grid points
    assert_eq!(report.evaluations, seen.len());
    assert_eq!(report.evaluations, report.grid_degree + 1 + 2);
    assert!(report.grid_degree >= 128);
    seen.sort_by(f64::total_cmp);
    seen.dedup();
    assert_eq!(seen.len(), report.evaluations);
    let nodes = chebyshev_lobatto_points(-2.0, 3.0, report.grid_degree).unwrap();
    assert!(nodes.iter().all(|x| seen.contains(x)));
}

#[test]
fn low_degrees() {
    let constant = ChebyshevSeries::interpolate(|x: f64| x * x, 1.0, 3.0, 0).unwrap();
    assert_eq!(constant.degree(), 0);
    assert_eq!(constant.eval(&[1.0, 2.5]).unwrap(), [4.0, 4.0]);
    assert_eq!(constant.integral().unwrap(), [8.0]);
    assert_eq!(constant.lobatto_values().unwrap(), [4.0]);
    assert_eq!(
        constant
            .antiderivative()
            .unwrap()
            .eval(&[1.0, 3.0])
            .unwrap(),
        [0.0, 8.0]
    );
    assert!(constant.real_roots().unwrap().is_empty());
    let line = ChebyshevSeries::interpolate(|x: f64| x - 1.5, 1.0, 3.0, 1).unwrap();
    assert_eq!(line.eval(&[1.0, 2.0, 3.0]).unwrap(), [-0.5, 0.5, 1.5]);
    assert_eq!(line.real_roots().unwrap(), [1.5]);
    assert_eq!(line.derivative(1).unwrap().eval(&[2.0]).unwrap(), [1.0]);
    assert_eq!(line.integral().unwrap(), [1.0]);
}

#[test]
fn invalid_arguments_are_errors() {
    let config = ChebyshevConfig::default();
    let fit =
        |a, b, config: &ChebyshevConfig| ChebyshevSeries::fit(f64::exp, a, b, config).unwrap_err();
    for (a, b) in [
        (1.0, 1.0),
        (2.0, 1.0),
        (f64::NAN, 1.0),
        (0.0, f64::INFINITY),
        (f64::NEG_INFINITY, 0.0),
    ] {
        assert!(matches!(
            fit(a, b, &config),
            ChebyshevError::InvalidInterval { .. }
        ));
        assert!(matches!(
            chebyshev_lobatto_points(a, b, 4),
            Err(ChebyshevError::InvalidInterval { .. })
        ));
    }
    for tolerance in [0.0, -1.0, 1.0, f64::NAN, f64::INFINITY] {
        let error = fit(
            0.0,
            1.0,
            &ChebyshevConfig {
                tolerance,
                ..config
            },
        );
        assert!(matches!(error, ChebyshevError::InvalidTolerance(_)));
    }
    let degrees = |min_degree, max_degree| {
        let config = ChebyshevConfig {
            min_degree,
            max_degree,
            ..config
        };
        fit(0.0, 1.0, &config)
    };
    let range = |first, max_degree| ChebyshevError::InvalidDegreeRange { first, max_degree };
    assert_eq!(degrees(0, 15), range(16, 15));
    assert_eq!(degrees(600, 1000), range(1024, 1000));
    assert_eq!(degrees(usize::MAX, 1024), range(usize::MAX, 1024));
    let too_large = |degree| ChebyshevError::DegreeTooLarge {
        degree,
        limit: 4096,
    };
    assert_eq!(degrees(16, 4097), too_large(4097));
    assert_eq!(
        ChebyshevSeries::interpolate(f64::exp, 0.0, 1.0, usize::MAX).unwrap_err(),
        too_large(usize::MAX)
    );

    let batch = |shape: &[usize]| {
        ChebyshevSeries::from_values(0.0, 1.0, &[1.0, 2.0, 3.0], shape).map(|s| s.degree())
    };
    assert_eq!(batch(&[]), Ok(2));
    assert_eq!(batch(&[3]), Ok(0));
    assert_eq!(
        batch(&[2]),
        Err(ChebyshevError::Length {
            actual: 3,
            batch_len: 2
        })
    );
    for shape in [&[0][..], &[usize::MAX, 2]] {
        assert_eq!(
            batch(shape),
            Err(ChebyshevError::InvalidBatchShape(shape.to_vec()))
        );
    }
    assert!(matches!(
        ChebyshevSeries::<f64>::from_coefficients(0.0, 1.0, &[], &[]),
        Err(ChebyshevError::Length { actual: 0, .. })
    ));
    assert_eq!(
        ChebyshevSeries::from_coefficients(0.0, 1.0, &[1.0, f64::NAN], &[]).unwrap_err(),
        ChebyshevError::NonFiniteInput { index: 1 }
    );
}

#[test]
fn non_finite_samples_are_errors() {
    let config = ChebyshevConfig::default();
    // the midpoint of a symmetric grid is exactly zero
    let error = ChebyshevSeries::fit(|x: f64| 1.0 / x, -1.0, 1.0, &config).unwrap_err();
    assert_eq!(
        error,
        ChebyshevError::NonFiniteSample {
            x: 0.0,
            component: 0
        }
    );
    let both = |x: f64, out: &mut [c64]| {
        out[0] = c64::new(x, 0.0);
        out[1] = c64::new(0.0, x.sqrt());
    };
    let error = ChebyshevSeries::interpolate_batch(both, -1.0, 1.0, &[2], 4).unwrap_err();
    assert_eq!(
        error,
        ChebyshevError::NonFiniteSample {
            x: -1.0,
            component: 1
        }
    );
}

#[test]
fn points_outside_the_interval_are_errors() {
    let s = ChebyshevSeries::interpolate(f64::exp, 0.0, 1.0, 8).unwrap();
    for x in [-1e-300, 1.0 + EPS, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            s.eval(&[0.5, x]),
            Err(ChebyshevError::OutsideInterval { a: 0.0, b: 1.0, .. })
        ));
    }
    assert!(s.eval(&[0.0, 1.0]).is_ok());
    assert!(s.eval(&[]).unwrap().is_empty());
}

#[test]
fn a_function_above_the_degree_limit_does_not_converge() {
    let f = |x: f64| (3000.0 * x).sin();
    let config = ChebyshevConfig::default();
    let error = ChebyshevSeries::fit(f, -1.0, 1.0, &config).unwrap_err();
    let expected = ChebyshevError::NotConverged {
        grid_degree: 1024,
        max_degree: 1024,
        tolerance: EPS,
    };
    assert_eq!(error, expected);
    let s = ChebyshevSeries::fit_best_effort(f, -1.0, 1.0, &config).unwrap();
    let report = s.report().unwrap();
    assert!(!report.converged);
    assert_eq!((s.degree(), report.grid_degree), (1024, 1024));
    // it interpolates on the last grid
    let nodes = chebyshev_lobatto_points(-1.0, 1.0, 1024).unwrap();
    for (y, x) in s.lobatto_values().unwrap().iter().zip(nodes) {
        assert!((y - f(x)).abs() < 1e-12);
    }
    // a limit that is not a power of two stops at the grid below it
    let config = ChebyshevConfig {
        max_degree: 1000,
        ..config
    };
    let s = ChebyshevSeries::fit_best_effort(f, -1.0, 1.0, &config).unwrap();
    assert_eq!(s.report().unwrap().grid_degree, 512);
}

#[test]
fn an_unreachable_tolerance_does_not_converge() {
    for tolerance in [1e-30, 1e-300, f64::from_bits(1)] {
        let config = ChebyshevConfig {
            tolerance,
            ..Default::default()
        };
        let error = ChebyshevSeries::fit(|x: f64| (3.0 * x).exp(), -1.0, 1.0, &config).unwrap_err();
        assert!(
            matches!(error, ChebyshevError::NotConverged { .. }),
            "{tolerance:e}: {error}"
        );
    }
}

/// The documented limits of sampling: the tolerance is not an error bound, and a narrow peak needs `min_degree`.
#[test]
fn documented_limits_of_the_adaptive_fit() {
    let config = ChebyshevConfig {
        tolerance: 1e-6,
        ..Default::default()
    };
    let cube = |x: f64| x.abs().powi(3);
    let s = ChebyshevSeries::fit(cube, -1.0, 1.0, &config).unwrap();
    let measured = error(&s, cube);
    assert!(
        measured > config.tolerance && measured < 1e-4,
        "{measured:e}"
    );

    let peak = |x: f64| 1.0 + (-((x - 0.289) / 1.5e-2).powi(2)).exp();
    let missed = fit(peak);
    assert_eq!(missed.degree(), 0);
    let config = ChebyshevConfig {
        min_degree: 200,
        ..Default::default()
    };
    let s = ChebyshevSeries::fit(peak, -1.0, 1.0, &config).unwrap();
    assert!(error(&s, peak) < 1e-9, "{:e}", error(&s, peak));
}

#[test]
fn a_small_component_is_resolved_relative_to_the_largest() {
    let f = |x: f64, out: &mut [f64]| {
        out[0] = x.exp();
        out[1] = 1e-20 * (300.0 * x).sin();
        out[2] = 0.0;
    };
    let s = ChebyshevSeries::fit_batch(f, -1.0, 1.0, &[3], &ChebyshevConfig::default()).unwrap();
    assert!(s.degree() < 20 && s.report().unwrap().converged);
    assert_eq!(s.component(2).unwrap().eval(&[0.3]).unwrap(), [0.0]);
    assert!(matches!(
        s.component(3),
        Err(ChebyshevError::ComponentOutOfRange {
            component: 3,
            batch_len: 3
        })
    ));
}

#[test]
fn zero_function() {
    let s = fit(|_| 0.0);
    assert_eq!((s.degree(), s.coefficients()), (0, &[0.0][..]));
    assert_eq!(s.real_roots().unwrap_err(), ChebyshevError::ZeroFunction);
    assert_eq!(s.complex_roots().unwrap_err(), ChebyshevError::ZeroFunction);
}

/// Rounding splits a double root by about `sqrt(eps)`, into a complex pair or into two real roots depending on the machine.
#[test]
fn a_double_root_becomes_two_close_roots() {
    let near = |s: &ChebyshevSeries<f64>| -> Vec<c64> {
        let mut roots = s.complex_roots().unwrap();
        roots.retain(|z| (z - 0.3).norm() < 2e-6);
        roots
    };
    let s = fit(|x| (x - 0.3).powi(2) * x.exp());
    let pair = near(&s);
    assert_eq!(pair.len(), 2);
    assert!(pair.iter().all(|z| (z - 0.3).norm() < 1e-6));
    let real = s.real_roots().unwrap();
    assert!(real.iter().all(|r| (r - 0.3).abs() < 1e-6), "{real:?}");

    // a pair whose distance from the axis, 1e-6, is far above that splitting is complex on every machine
    let s = fit(|x| ((x - 0.3).powi(2) + 1e-12) * x.exp());
    assert!(s.real_roots().unwrap().is_empty());
    let pair = near(&s);
    assert_eq!(pair.len(), 2);
    assert_eq!(pair[0], pair[1].conj());
    assert!((pair[1].im - 1e-6).abs() < 1e-8, "{pair:?}");
}

#[test]
fn roots_at_the_ends_and_on_other_intervals() {
    let s = fit(|x| (1.0 - x * x) * x.exp());
    let roots = s.real_roots().unwrap();
    close(&roots, &[-1.0, 1.0], 1e-14);
    assert!(roots.iter().all(|r| (-1.0..=1.0).contains(r)));

    let config = ChebyshevConfig::default();
    let s = ChebyshevSeries::fit(f64::sin, 100.0, 110.0, &config).unwrap();
    let want: Vec<f64> = (32..=35).map(|k| k as f64 * PI).collect();
    close(&s.real_roots().unwrap(), &want, 1e-12);
    // the scaled function x^2 + 1/4 on [0, 2e300]
    let f = |x: f64| (x / 1e300).powi(2) + 0.25;
    let s = ChebyshevSeries::interpolate(f, 0.0, 2e300, 2).unwrap();
    let z = s.complex_roots().unwrap();
    assert_eq!(z.len(), 2);
    assert!((z[1] / 1e300 - c64::new(0.0, 0.5)).norm() < 1e-14);
    assert!(s.real_roots().unwrap().is_empty());

    let both = ChebyshevSeries::from_coefficients(-1.0, 1.0, &[0.0, 1.0], &[1]).unwrap();
    assert_eq!(
        both.real_roots().unwrap_err(),
        ChebyshevError::BatchedRoots(vec![1])
    );
}

#[test]
fn extreme_intervals() {
    let end = 1.7e308;
    let nodes = chebyshev_lobatto_points(-end, end, 16).unwrap();
    assert!(nodes.iter().all(|x| x.is_finite()));
    assert_eq!((nodes[0], nodes[8], nodes[16]), (-end, 0.0, end));
    let f = |x: f64| (x / 1e308).cos();
    let s = ChebyshevSeries::fit(f, -end, end, &ChebyshevConfig::default()).unwrap();
    assert!(error(&s, f) < 1e-14);
    let d = s.derivative(1).unwrap();
    assert!((d.eval(&[1e308]).unwrap()[0] * 1e308 + 1f64.sin()).abs() < 1e-12);
    // 2 sin(1.7) 1e308 is above the largest f64, but the integral of a tenth of it is not
    assert!(matches!(
        s.integral(),
        Err(ChebyshevError::NonFiniteResult { .. })
    ));
    let tenth = |x: f64| 0.1 * f(x);
    let s = ChebyshevSeries::fit(tenth, -end, end, &ChebyshevConfig::default()).unwrap();
    assert!((s.integral().unwrap()[0] / 1e308 - 0.2 * 1.7f64.sin()).abs() < 1e-14);

    let config = ChebyshevConfig::default();
    let error = ChebyshevSeries::fit(f64::exp, 1e10, 1e10 + 1e-5, &config).unwrap_err();
    let (a, b) = (1e10, 1e10 + 1e-5);
    assert_eq!(error, ChebyshevError::NodesNotDistinct { a, b, degree: 16 });

    // the derivative on an interval of length 1e-300 of a function of size 1e20
    let s = ChebyshevSeries::interpolate(|x: f64| 1e20 * (x * 1e300), 0.0, 1e-300, 1).unwrap();
    assert!(matches!(
        s.derivative(1),
        Err(ChebyshevError::NonFiniteResult { .. })
    ));
    // a step between the largest f64 of both signs has a coefficient c_1 of about 4 / pi times that
    let values: Vec<f64> = (0..9)
        .map(|j| if j < 4 { -f64::MAX } else { f64::MAX })
        .collect();
    assert!(matches!(
        ChebyshevSeries::from_values(0.0, 1.0, &values, &[]),
        Err(ChebyshevError::NonFiniteResult { .. })
    ));
}

/// The public points and weights are what `BarycentricInterpolator` needs.
#[test]
fn points_and_weights_fit_the_barycentric_interpolator() {
    let (a, b, n) = (0.5, 2.0, 20);
    let x = chebyshev_lobatto_points(a, b, n).unwrap();
    let y: Vec<f64> = x.iter().map(|x| x.ln()).collect();
    let w = chebyshev_lobatto_weights(n);
    let p = BarycentricInterpolator::with_weights(x, Some(y.clone()), w, &[]).unwrap();
    let s = ChebyshevSeries::from_values(a, b, &y, &[]).unwrap();
    let q = grid(a, b, 50);
    close(&p.eval(&q).unwrap(), &s.eval(&q).unwrap(), 1e-14);
}

/// Regression test for shinaoka's comment on #309: `[0, 1e308]` on `[-1, 1]` has constant
/// derivative `1e308`, which used to overflow `(1e308 / 2) * 4` before halving `c'_0`.
#[test]
fn derivative_avoids_intermediate_overflow_before_halving() {
    let s = ChebyshevSeries::from_coefficients(-1.0, 1.0, &[0.0, 1e308], &[]).unwrap();
    let d = s.derivative(1).unwrap();
    assert_eq!(d.degree(), 0);
    assert_eq!(d.coefficients(), [1e308]);
    assert_eq!(d.eval(&[-1.0, 0.0, 1.0]).unwrap(), [1e308, 1e308, 1e308]);

    // Shifted interval [-2, 2] has analytic derivative 1e308 / 2 = 5e307
    let s2 = ChebyshevSeries::from_coefficients(-2.0, 2.0, &[1e308, 1e308], &[]).unwrap();
    let d2 = s2.derivative(1).unwrap();
    assert_eq!(d2.coefficients(), [5e307]);

    // Complex coefficients
    let sc = ChebyshevSeries::from_coefficients(
        -1.0,
        1.0,
        &[c64::new(0.0, 0.0), c64::new(1e308, -1e308)],
        &[],
    )
    .unwrap();
    let dc = sc.derivative(1).unwrap();
    assert_eq!(dc.coefficients(), [c64::new(1e308, -1e308)]);

    // Oversized batch buffer in 1D is rejected before sampling
    let huge_batch = (isize::MAX as usize) / std::mem::size_of::<f64>() + 1;
    let err = ChebyshevSeries::<f64>::interpolate_batch(|_, _| {}, -1.0, 1.0, &[huge_batch], 1)
        .unwrap_err();
    assert!(
        matches!(err, ChebyshevError::SizeOverflow { .. }),
        "{err:?}"
    );
}

/// Range-preserving Clenshaw evaluation, derivative, antiderivative, and integral in 1D
/// (real, complex, and batched).
#[test]
fn one_dimensional_preserves_dynamic_range() {
    let c = 2.0_f64.powi(1023);
    let sub = f64::from_bits(1);

    // 1. Clenshaw eval avoids 2*t*b1 overflow at t = 0.9 when final value is finite
    let s_big = ChebyshevSeries::from_coefficients(-c, c, &[0.0, 0.0, c], &[]).unwrap();
    let vals = s_big.eval(&[c / 4.0, c / 2.0, 0.9 * c]).unwrap();
    assert_eq!(vals[0], -(7.0 / 8.0) * c);
    assert_eq!(vals[1], -0.5 * c);
    assert!(((vals[2] / c) - 0.62).abs() < 16.0 * f64::EPSILON);

    // 2. derivative avoids subnormal underflow before multiplying by 2*k (c_2 = sub on [-2, 2] -> d_1 = 2*sub)
    let s_sub = ChebyshevSeries::from_coefficients(-2.0, 2.0, &[0.0, 0.0, sub], &[]).unwrap();
    let d_sub = s_sub.derivative(1).unwrap();
    assert_eq!(d_sub.coefficients(), [0.0, 2.0 * sub]);

    // 3. Second derivative stays finite even if first derivative's constant term overflows
    let s_d2 = ChebyshevSeries::from_coefficients(-0.25, 0.25, &[0.0, c, 1.0], &[]).unwrap();
    assert_eq!(s_d2.derivative(2).unwrap().coefficients(), [64.0]);

    // 4. antiderivative avoids 2*c_0 overflow before subtracting c_2
    //    c + c T_2(x) = 2 c x^2 => antiderivative from -1 is (2/3) c (x^3 + 1) = (2/3) c + (1/2) c T_1 + (1/6) c T_3
    let s_anti = ChebyshevSeries::from_coefficients(-1.0, 1.0, &[c, 0.0, c], &[]).unwrap();
    let anti = s_anti.antiderivative().unwrap();
    let want_anti = [(2.0 / 3.0) * c, 0.5 * c, 0.0, (1.0 / 6.0) * c];
    for (got, want) in anti.coefficients().iter().zip(want_anti) {
        assert!(
            (got - want).abs() <= 4.0 * f64::EPSILON * c,
            "{got} vs {want}"
        );
    }

    // 5. integral avoids subnormal underflow of (c_0 - c_2/3) before multiplying by huge width
    let s_int = ChebyshevSeries::from_coefficients(-1e300, 1e300, &[sub, 0.0, -sub], &[]).unwrap();
    let got_int = s_int.integral().unwrap()[0];
    let want_int = (4.0 / 3.0) * (sub * 2e300);
    assert!(((got_int - want_int) / want_int).abs() < 4.0 * f64::EPSILON);

    // 6. Batched complex combining huge and subnormal parts in eval and derivative
    let sc = ChebyshevSeries::from_coefficients(
        -4.0,
        4.0,
        &[
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(c, sub),
            c64::new(sub, c),
        ],
        &[2],
    )
    .unwrap();
    let vc = sc.eval(&[3.6]).unwrap(); // t = 0.9, T_2(0.9) = 0.62
    assert!(((vc[0].re / c) - 0.62).abs() < 16.0 * f64::EPSILON);
    assert!(((vc[1].im / c) - 0.62).abs() < 16.0 * f64::EPSILON);
    let dc = sc.derivative(1).unwrap();
    assert_eq!(
        dc.coefficients(),
        [
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(c, sub),
            c64::new(sub, c),
        ]
    );

    // 7. Coordinate normalization preserves tiny midpoint residuals on wide intervals and 1-ulp/subnormal intervals
    let s_lin = ChebyshevSeries::from_coefficients(-c, c, &[0.0, c], &[]).unwrap();
    assert_eq!(
        s_lin.eval(&[2.0_f64.powi(-100), sub]).unwrap(),
        [2.0_f64.powi(-100), sub]
    );

    let s_asym = ChebyshevSeries::from_coefficients(1.0, 1e300, &[0.0, 1e300], &[]).unwrap();
    let got_asym = s_asym.eval(&[0.5e300]).unwrap()[0];
    assert!((got_asym - (-1.0)).abs() <= 4.0 * f64::EPSILON);

    let s_ulp =
        ChebyshevSeries::from_coefficients(1.0, 1.0 + f64::EPSILON, &[2.0, 3.0], &[]).unwrap();
    assert_eq!(s_ulp.eval(&[1.0, 1.0 + f64::EPSILON]).unwrap(), [-1.0, 5.0]);

    let s_sub_int =
        ChebyshevSeries::from_coefficients(sub, f64::from_bits(3), &[0.0, sub], &[]).unwrap();
    assert_eq!(
        s_sub_int
            .eval(&[sub, f64::from_bits(2), f64::from_bits(3)])
            .unwrap(),
        [-sub, 0.0, sub]
    );
    let s_sub_ulp =
        ChebyshevSeries::from_coefficients(sub, f64::from_bits(2), &[0.0, sub], &[]).unwrap();
    assert_eq!(
        s_sub_ulp.eval(&[sub, f64::from_bits(2)]).unwrap(),
        [-sub, sub]
    );
}
