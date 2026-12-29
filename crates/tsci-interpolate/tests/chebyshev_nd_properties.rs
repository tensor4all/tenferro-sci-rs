//! Properties of `ChebyshevSeriesNd`: polynomial exactness in 1D–4D, 1D agreement, edge cases,
//! finite gradients with large intermediate values, and byte-size allocation guards.

use std::cell::Cell;

use tsci_interpolate::{
    c64, chebyshev_lobatto_points, ChebyshevError, ChebyshevSeries, ChebyshevSeriesNd,
};

const EPS: f64 = f64::EPSILON;

fn eval_t(k: usize, t: f64) -> f64 {
    match k {
        0 => 1.0,
        1 => t,
        _ => {
            let (mut t0, mut t1) = (1.0, t);
            for _ in 2..=k {
                let next = 2.0 * t * t1 - t0;
                t0 = t1;
                t1 = next;
            }
            t1
        }
    }
}

/// Polynomial exactness for d = 1..=4: coefficients, values, and gradient.
#[test]
fn polynomials_are_exact_1d_to_4d() {
    // 1D: p(x) = 1 - 2 x + 3 x^2 - 0.5 x^3 on [0.5, 2.5]
    let p1 = |x: &[f64]| 1.0 - 2.0 * x[0] + 3.0 * x[0] * x[0] - 0.5 * x[0].powi(3);
    let dp1 = |x: &[f64]| [-2.0 + 6.0 * x[0] - 1.5 * x[0] * x[0]];
    let s1 = ChebyshevSeriesNd::interpolate(p1, &[(0.5, 2.5)], &[3]).unwrap();
    let q1 = [&[0.5][..], &[1.2][..], &[2.5][..]];
    let (v1, g1) = s1.eval_with_gradient(&q1).unwrap();
    for (i, pt) in q1.iter().enumerate() {
        assert!((v1[i] - p1(pt)).abs() < 64.0 * EPS);
        assert!((g1[i] - dp1(pt)[0]).abs() < 256.0 * EPS);
    }

    // 2D: non-separable polynomial of degree (3, 2) on [-1, 2] x [0, 3]
    let p2 = |x: &[f64]| {
        2.0 + x[0] - 0.5 * x[1] + 1.25 * x[0] * x[1] + 0.3 * x[0].powi(3) * x[1].powi(2)
    };
    let dp2 = |x: &[f64]| {
        [
            1.0 + 1.25 * x[1] + 0.9 * x[0].powi(2) * x[1].powi(2),
            -0.5 + 1.25 * x[0] + 0.6 * x[0].powi(3) * x[1],
        ]
    };
    let s2 = ChebyshevSeriesNd::interpolate(p2, &[(-1.0, 2.0), (0.0, 3.0)], &[3, 2]).unwrap();
    let q2 = [&[-1.0, 0.0][..], &[0.3, 1.7][..], &[2.0, 3.0][..]];
    let (v2, g2) = s2.eval_with_gradient(&q2).unwrap();
    assert_eq!(s2.eval(&q2).unwrap(), v2);
    for (i, pt) in q2.iter().enumerate() {
        assert!((v2[i] - p2(pt)).abs() < 512.0 * EPS);
        let grad = dp2(pt);
        for ax in 0..2 {
            assert!((g2[2 * i + ax] - grad[ax]).abs() < 2048.0 * EPS);
        }
    }

    // 3D: degree (2, 3, 1) on [-1, 1] x [1, 3] x [-2, 0]
    let p3 = |x: &[f64]| {
        1.5 - x[0] + 2.0 * x[1] * x[2] + 0.4 * x[0] * x[0] * x[1].powi(3) - 0.7 * x[1] * x[1] * x[2]
    };
    let dp3 = |x: &[f64]| {
        [
            -1.0 + 0.8 * x[0] * x[1].powi(3),
            2.0 * x[2] + 1.2 * x[0] * x[0] * x[1] * x[1] - 1.4 * x[1] * x[2],
            2.0 * x[1] - 0.7 * x[1] * x[1],
        ]
    };
    let s3 =
        ChebyshevSeriesNd::interpolate(p3, &[(-1.0, 1.0), (1.0, 3.0), (-2.0, 0.0)], &[2, 3, 1])
            .unwrap();
    let q3 = [&[-0.5, 1.5, -1.2][..], &[0.8, 2.7, -0.1][..]];
    let (v3, g3) = s3.eval_with_gradient(&q3).unwrap();
    for (i, pt) in q3.iter().enumerate() {
        assert!((v3[i] - p3(pt)).abs() < 4096.0 * EPS);
        let grad = dp3(pt);
        for ax in 0..3 {
            assert!((g3[3 * i + ax] - grad[ax]).abs() < 16384.0 * EPS);
        }
    }

    // 4D: degree (2, 1, 2, 1) on [-1, 1] x [0, 2] x [-2, 2] x [1, 4]
    let p4 =
        |x: &[f64]| 0.5 + x[0] * x[0] * x[1] + 0.25 * x[2] * x[2] * x[3] - 0.3 * x[0] * x[2] * x[3];
    let dp4 = |x: &[f64]| {
        [
            2.0 * x[0] * x[1] - 0.3 * x[2] * x[3],
            x[0] * x[0],
            0.5 * x[2] * x[3] - 0.3 * x[0] * x[3],
            0.25 * x[2] * x[2] - 0.3 * x[0] * x[2],
        ]
    };
    let s4 = ChebyshevSeriesNd::interpolate(
        p4,
        &[(-1.0, 1.0), (0.0, 2.0), (-2.0, 2.0), (1.0, 4.0)],
        &[2, 1, 2, 1],
    )
    .unwrap();
    // Exact coefficient reproduction check on 4D tensor Chebyshev basis:
    // T_2(t_0) * T_1(t_1) + 0.5 T_0(t_0)... check round-trip via lobatto_values & reconstructed sum
    let pts0 = chebyshev_lobatto_points(-1.0, 1.0, 2).unwrap();
    let pts1 = chebyshev_lobatto_points(0.0, 2.0, 1).unwrap();
    let pts2 = chebyshev_lobatto_points(-2.0, 2.0, 2).unwrap();
    let pts3 = chebyshev_lobatto_points(1.0, 4.0, 1).unwrap();
    let mut expected_vals = Vec::new();
    for &x0 in &pts0 {
        for &x1 in &pts1 {
            for &x2 in &pts2 {
                for &x3 in &pts3 {
                    expected_vals.push(p4(&[x0, x1, x2, x3]));
                }
            }
        }
    }
    let got_vals = s4.lobatto_values().unwrap();
    for (g, w) in got_vals.iter().zip(&expected_vals) {
        assert!((g - w).abs() < 256.0 * EPS);
    }
    let q4 = [&[0.2, 1.3, -0.7, 2.8][..], &[-0.9, 0.1, 1.9, 1.2][..]];
    let (v4, g4) = s4.eval_with_gradient(&q4).unwrap();
    for (i, pt) in q4.iter().enumerate() {
        assert!((v4[i] - p4(pt)).abs() < 1024.0 * EPS);
        let grad = dp4(pt);
        for ax in 0..4 {
            assert!((g4[4 * i + ax] - grad[ax]).abs() < 4096.0 * EPS);
        }
    }

    // Direct Chebyshev coefficient exactness for 4D: c_{1,0,2,1} = 2.5 on [-1,1]^4
    let mut c4 = vec![0.0; 2 * 2 * 3 * 2];
    // shape [2, 2, 3, 2], index (1, 0, 2, 1) -> (((1 * 2 + 0) * 3 + 2) * 2 + 1) = 17
    c4[17] = 2.5;
    let t4 =
        ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0); 4], &c4, &[1, 1, 2, 1], &[]).unwrap();
    let roundtrip = ChebyshevSeriesNd::from_values(
        &[(-1.0, 1.0); 4],
        &t4.lobatto_values().unwrap(),
        &[1, 1, 2, 1],
        &[],
    )
    .unwrap();
    for (g, w) in roundtrip.coefficients().iter().zip(&c4) {
        assert!((g - w).abs() < 64.0 * EPS);
    }
    let x = [0.3, -0.4, 0.6, -0.2];
    let (vt, gt) = t4.eval_with_gradient(&[&x]).unwrap();
    let want_v = 2.5 * eval_t(1, x[0]) * eval_t(0, x[1]) * eval_t(2, x[2]) * eval_t(1, x[3]);
    assert!((vt[0] - want_v).abs() < 32.0 * EPS);
    let want_g = [
        2.5 * 1.0 * eval_t(0, x[1]) * eval_t(2, x[2]) * eval_t(1, x[3]),
        0.0,
        2.5 * eval_t(1, x[0]) * eval_t(0, x[1]) * (4.0 * x[2]) * eval_t(1, x[3]),
        2.5 * eval_t(1, x[0]) * eval_t(0, x[1]) * eval_t(2, x[2]) * 1.0,
    ];
    for ax in 0..4 {
        assert!((gt[ax] - want_g[ax]).abs() < 64.0 * EPS);
    }
}

/// For d = 1, values and gradient agree with `ChebyshevSeries::eval` and `derivative(1)`.
#[test]
fn one_dimension_agrees_with_1d_series() {
    let f = |x: f64, out: &mut [c64]| {
        out[0] = c64::new((3.0 * x).sin(), (2.0 * x).cos());
        out[1] = c64::new(x.exp(), (-x).exp());
    };
    let (a, b, deg) = (-0.5, 2.0, 24);
    let s1 = ChebyshevSeries::interpolate_batch(f, a, b, &[2], deg).unwrap();
    let s_nd =
        ChebyshevSeriesNd::interpolate_batch(|pt, out| f(pt[0], out), &[(a, b)], &[deg], &[2])
            .unwrap();
    for (c_nd, c_1) in s_nd.coefficients().iter().zip(s1.coefficients()) {
        assert!((*c_nd - *c_1).norm() < 64.0 * EPS);
    }
    let xs = [-0.5, -0.1, 0.7, 1.4, 2.0];
    let q_refs: Vec<&[f64]> = xs.iter().map(std::slice::from_ref).collect();
    let (vals, grads) = s_nd.eval_with_gradient(&q_refs).unwrap();
    let vals_1d = s1.eval(&xs).unwrap();
    let deriv_1d = s1.derivative(1).unwrap().eval(&xs).unwrap();
    for (g, w) in vals.iter().zip(&vals_1d) {
        assert!((*g - *w).norm() < 64.0 * EPS);
    }
    for (g, w) in grads.iter().zip(&deriv_1d) {
        assert!((*g - *w).norm() < 1e-11, "{g} vs {w}");
    }
}

/// Shinaoka's criterion 1: finite gradient despite large intermediate values, checked analytically.
#[test]
fn finite_gradient_with_large_coefficients() {
    // [-1, 1]^2 with p(x, y) = 1e308 * x: c_{1,0} = 1e308 -> grad = [1e308, 0]
    let s = ChebyshevSeriesNd::from_coefficients(
        &[(-1.0, 1.0), (-1.0, 1.0)],
        &[0.0, 0.0, 1e308, 0.0],
        &[1, 1],
        &[],
    )
    .unwrap();
    let (val, grad) = s
        .eval_with_gradient(&[&[0.25, -0.5], &[-1.0, 1.0]])
        .unwrap();
    assert_eq!(val, [0.25e308, -1.0e308]);
    assert_eq!(grad, [1e308, 0.0, 1e308, 0.0]);

    // 1D via ChebyshevSeriesNd: coefficients [0, 1e308] on [-1, 1], analytic derivative is constant 1e308
    let s1 =
        ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0)], &[0.0, 1e308], &[1], &[]).unwrap();
    let (v1, g1) = s1.eval_with_gradient(&[&[-1.0], &[0.0], &[1.0]]).unwrap();
    assert_eq!(v1, [-1e308, 0.0, 1e308]);
    assert_eq!(g1, [1e308, 1e308, 1e308]);

    // Non-unit interval [-2, 2]: p(x, y) = 1e308 * (x / 2) + 1e308 * (y / 2) -> grad = [5e307, 5e307]
    let s2 = ChebyshevSeriesNd::from_coefficients(
        &[(-2.0, 2.0), (-2.0, 2.0)],
        &[0.0, 1e308, 1e308, 0.0],
        &[1, 1],
        &[],
    )
    .unwrap();
    let (v2, g2) = s2.eval_with_gradient(&[&[1.0, -1.0]]).unwrap();
    assert_eq!(v2, [0.0]);
    assert_eq!(g2, [5e307, 5e307]);
}

/// Regression tests for gradient dynamic range through interval scaling (both overflow and subnormal underflow),
/// including values, batches, complex entries, and transposed axis orders.
#[test]
fn gradient_preserves_dynamic_range_across_scales() {
    // 1. Overflow in normalized derivative recurrence: c = 2^1023, [0, 0, c] on [-c, c].
    //    p(x) = c * T_2(x / c) = 2 x^2 / c - c => p'(x) = 4 x / c.
    let c = 2.0_f64.powi(1023);
    let s_big =
        ChebyshevSeriesNd::from_coefficients(&[(-c, c)], &[0.0, 0.0, c], &[2], &[]).unwrap();
    let (v_big, g_big) = s_big
        .eval_with_gradient(&[&[c / 4.0], &[c / 2.0], &[0.9 * c]])
        .unwrap();
    assert_eq!(v_big[0], -(7.0 / 8.0) * c);
    assert_eq!(g_big[0], 1.0);
    assert_eq!(v_big[1], -0.5 * c);
    assert_eq!(g_big[1], 2.0);
    assert!(((v_big[2] / c) - 0.62).abs() < 16.0 * EPS);
    assert!((g_big[2] - 3.6).abs() < 32.0 * EPS);
    // eval alone must also succeed without Clenshaw 2*t*b1 overflow at t = 0.9
    assert_eq!(
        s_big.eval(&[&[c / 4.0], &[c / 2.0], &[0.9 * c]]).unwrap(),
        v_big
    );

    // 2. Subnormal underflow before interval division: s = f64::from_bits(1), [0, 0, 0, s] on [-s, s] x [-1, 1].
    //    p(x_0, x_1) = s * (x_0 / s) * x_1 = x_0 * x_1 => grad = [x_1, x_0].
    let sub = f64::from_bits(1);
    let s_sub = ChebyshevSeriesNd::from_coefficients(
        &[(-sub, sub), (-1.0, 1.0)],
        &[0.0, 0.0, 0.0, sub],
        &[1, 1],
        &[],
    )
    .unwrap();
    let (v_sub, g_sub) = s_sub.eval_with_gradient(&[&[0.0, 0.25]]).unwrap();
    assert_eq!(v_sub, [0.0]);
    assert_eq!(g_sub, [0.25, 0.0]);

    // Transposed axis order: [-1, 1] x [-s, s] at [0.25, 0]
    let s_sub_t = ChebyshevSeriesNd::from_coefficients(
        &[(-1.0, 1.0), (-sub, sub)],
        &[0.0, 0.0, 0.0, sub],
        &[1, 1],
        &[],
    )
    .unwrap();
    let (v_sub_t, g_sub_t) = s_sub_t.eval_with_gradient(&[&[0.25, 0.0]]).unwrap();
    assert_eq!(v_sub_t, [0.0]);
    assert_eq!(g_sub_t, [0.0, 0.25]);

    // 3. Simultaneous huge and subnormal scales across axes in the same series:
    //    p(x_0, x_1) = c * T_1(x_1 / c) + sub * T_1(x_0 / sub) = x_1 + x_0 on [-sub, sub] x [-c, c].
    let s_both = ChebyshevSeriesNd::from_coefficients(
        &[(-sub, sub), (-c, c)],
        &[0.0, c, sub, 0.0],
        &[1, 1],
        &[],
    )
    .unwrap();
    let (v_both, g_both) = s_both.eval_with_gradient(&[&[0.0, 0.0]]).unwrap();
    assert_eq!(v_both, [0.0]);
    assert_eq!(g_both, [1.0, 1.0]);

    // 4. Batched complex series combining huge and subnormal components on mixed extreme intervals:
    //    entry 0: c64(c, 0) * T_1(x_0 / c) * T_1(x_1) + c64(0, sub) * T_1(x_1 / sub) ... wait:
    //    use [-c, c] x [-sub, sub] with batch 2:
    //    b0: (c64(c, 0) * x_0 / c) * x_1/sub ? No, make exact separable linear:
    //    b0 = c64(c, sub) * (x_0 / c) * 1 + c64(sub, c) * 1 * (x_1 / sub) -> at (0, 0): grad = [(1, sub/c), (1, c/sub overflows!)]
    //    Keep finite outputs: b0 = c64(c, 0) * (x_0 / c) + c64(0, sub) * (x_1 / sub) => grad = [(1, 0), (0, 1)]
    //    b1 = c64(0, c) * (x_0 / c) * (0.25) ? Let axis 2 be [-1, 1] or degree [2, 1]:
    //    On [-c, c] x [-sub, sub] x [-1, 1], degrees [2, 1, 1]:
    //    b0: c64(c, 0) * T_2(x_0/c) + c64(0, sub) * (x_1/sub) * x_2
    //    b1: c64(0, c) * T_2(x_0/c) + c64(sub, 0) * (x_1/sub) * x_2
    //    Query (c/2, 0, 0.25): d/dx_0 = (2, 0) / (0, 2), d/dx_1 = (0, 0.25) / (0.25, 0), d/dx_2 = (0, 0)
    let mut coeffs = vec![c64::new(0.0, 0.0); 3 * 2 * 2 * 2];
    // index (k0, k1, k2, b) = (((k0 * 2 + k1) * 2 + k2) * 2 + b)
    // (2, 0, 0): k0=2, k1=0, k2=0 -> base 16
    coeffs[16] = c64::new(c, 0.0);
    coeffs[17] = c64::new(0.0, c);
    // (0, 1, 1): k0=0, k1=1, k2=1 -> base 6
    coeffs[6] = c64::new(0.0, sub);
    coeffs[7] = c64::new(sub, 0.0);
    let sc = ChebyshevSeriesNd::from_coefficients(
        &[(-c, c), (-sub, sub), (-1.0, 1.0)],
        &coeffs,
        &[2, 1, 1],
        &[2],
    )
    .unwrap();
    let (vc, gc) = sc.eval_with_gradient(&[&[c / 2.0, 0.0, 0.25]]).unwrap();
    assert_eq!(vc, [c64::new(-0.5 * c, 0.0), c64::new(0.0, -0.5 * c)]);
    assert_eq!(
        gc,
        [
            c64::new(2.0, 0.0),
            c64::new(0.0, 0.25),
            c64::new(0.0, 0.0),
            c64::new(0.0, 2.0),
            c64::new(0.25, 0.0),
            c64::new(0.0, 0.0),
        ]
    );

    // 5. Genuinely non-representable results still return NonFiniteResult
    let s_inf_grad =
        ChebyshevSeriesNd::from_coefficients(&[(-0.25, 0.25)], &[0.0, c], &[1], &[]).unwrap();
    assert!(matches!(
        s_inf_grad.eval_with_gradient(&[&[0.0]]),
        Err(ChebyshevError::NonFiniteResult {
            operation: "gradient of the series"
        })
    ));
    let s_inf_val =
        ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0)], &[c, c], &[1], &[]).unwrap();
    assert!(matches!(
        s_inf_val.eval(&[&[1.0]]),
        Err(ChebyshevError::NonFiniteResult {
            operation: "value of the series"
        })
    ));
    assert!(matches!(
        s_inf_val.eval_with_gradient(&[&[1.0]]),
        Err(ChebyshevError::NonFiniteResult {
            operation: "value of the series"
        })
    ));
}

/// Systematic sweep of extreme coordinate normalizations (wide symmetric/asymmetric, narrow,
/// 1-ulp endpoints, and subnormals) for both values and gradients.
#[test]
fn extreme_coordinate_normalization_sweep() {
    let c = 2.0_f64.powi(1023);
    let sub = f64::from_bits(1);

    // 1. Reviewer reproducer: [0, 0, 0, c] on [(-c, c), (-1, 1)] => p(x, y) = x * y.
    //    At (2^-100, 0.5), t_0 = 2^-1123 underflows binary64, yet exact value = 2^-101 and grad = [0.5, 2^-100].
    let s_prod = ChebyshevSeriesNd::from_coefficients(
        &[(-c, c), (-1.0, 1.0)],
        &[0.0, 0.0, 0.0, c],
        &[1, 1],
        &[],
    )
    .unwrap();
    let x0_tiny = 2.0_f64.powi(-100);
    let (v, g) = s_prod.eval_with_gradient(&[&[x0_tiny, 0.5]]).unwrap();
    assert_eq!(v, [0.5 * x0_tiny]);
    assert_eq!(g, [0.5, x0_tiny]);
    assert_eq!(s_prod.eval(&[&[x0_tiny, 0.5]]).unwrap(), [0.5 * x0_tiny]);

    // Even at subnormal x_0 = 2^-1074, t_0 = 2^-2097 still yields exact value and gradient.
    let (v_sub_x, g_sub_x) = s_prod.eval_with_gradient(&[&[sub, 1.0]]).unwrap();
    assert_eq!(v_sub_x, [sub]);
    assert_eq!(g_sub_x, [1.0, sub]);

    // 2. Degree-2 on wide symmetric box [-c, c]: p(x) = c * T_2(x / c) = 2 x^2 / c - c => dp/dx = 4 x / c.
    //    At x = 2^-40, value = -c and dp/dx = 2^-1061 (representable subnormal).
    let s_deg2 =
        ChebyshevSeriesNd::from_coefficients(&[(-c, c)], &[0.0, 0.0, c], &[2], &[]).unwrap();
    let x_q = 2.0_f64.powi(-40);
    let (v2, g2) = s_deg2.eval_with_gradient(&[&[x_q]]).unwrap();
    assert_eq!(v2, [-c]);
    assert_eq!(g2, [f64::from_bits(1 << 13)]);

    // 3. Wide asymmetric box [1.0, 1e300] x [-1.0, 1.0]: p(x, y) = 1e300 * T_1(t_0) * T_1(y).
    //    At x = 0.5e300, 2x - (a + b) = -1.0, so t_0 = -1 / (1e300 - 1) and grad_y = -1e300 / (1e300 - 1) = -1.0.
    let s_asym = ChebyshevSeriesNd::from_coefficients(
        &[(1.0, 1e300), (-1.0, 1.0)],
        &[0.0, 0.0, 0.0, 1e300],
        &[1, 1],
        &[],
    )
    .unwrap();
    let (va, ga) = s_asym.eval_with_gradient(&[&[0.5e300, 0.5]]).unwrap();
    assert!((va[0] - (-0.5)).abs() <= 4.0 * f64::EPSILON);
    assert!((ga[0] - 1.0).abs() <= 4.0 * f64::EPSILON);
    assert!((ga[1] - (-1.0)).abs() <= 4.0 * f64::EPSILON);

    // 4. Narrow box and endpoints 1 ulp apart:
    //    [(1.0, 1.0 + eps), (sub, 2*sub)] -> p(x, y) = 1.0 * T_1(t_0) + 1.0 * T_1(t_1).
    let eps = f64::EPSILON;
    let two_sub = f64::from_bits(2);
    let s_ulp = ChebyshevSeriesNd::from_coefficients(
        &[(1.0, 1.0 + eps), (sub, two_sub)],
        &[0.0, sub, eps * 0.5, 0.0],
        &[1, 1],
        &[],
    )
    .unwrap();
    // Note: t_0 = (x - (1 + eps/2)) / (eps/2), so (eps/2) * T_1(t_0) has derivative 1.0;
    // t_1 = (y - 1.5*sub) / (0.5*sub), so sub * T_1(t_1) has derivative 2.0.
    let (vu, gu) = s_ulp
        .eval_with_gradient(&[&[1.0, sub], &[1.0 + eps, two_sub]])
        .unwrap();
    assert_eq!(vu, [-eps * 0.5 - sub, eps * 0.5 + sub]);
    assert_eq!(gu, [1.0, 2.0, 1.0, 2.0]);

    // 5. Subnormal midpoint and 1-ulp near f64::MAX:
    let max_ulp = f64::MAX - f64::from_bits(f64::MAX.to_bits() - 1);
    let a_max = f64::MAX - 2.0 * max_ulp;
    let b_max = f64::MAX;
    let mid_max = f64::MAX - max_ulp;
    let s_max_finite = ChebyshevSeriesNd::from_coefficients(
        &[(a_max, b_max), (sub, f64::from_bits(3))],
        &[0.0, sub, max_ulp, 0.0],
        &[1, 1],
        &[],
    )
    .unwrap();
    let (vm, gm) = s_max_finite
        .eval_with_gradient(&[&[mid_max, two_sub], &[b_max, f64::from_bits(3)]])
        .unwrap();
    assert_eq!(vm[0], 0.0);
    assert_eq!(gm[0..2], [1.0, 1.0]);
    assert!((vm[1] - (max_ulp + sub)).abs() <= 4.0 * f64::EPSILON * max_ulp);
    assert_eq!(gm[2..4], [1.0, 1.0]);

    // 6. Narrow normal interval [1.0, 1.0 + 2^-40] away from endpoints
    let h_narrow = 2.0_f64.powi(-41);
    let s_narrow = ChebyshevSeriesNd::from_coefficients(
        &[(1.0, 1.0 + 2.0 * h_narrow), (10.0, 10.0 + 2.0 * h_narrow)],
        &[0.0, h_narrow, h_narrow, 0.0],
        &[1, 1],
        &[],
    )
    .unwrap();
    let x_n = 1.0 + h_narrow + 2.0_f64.powi(-45);
    let y_n = 10.0 + h_narrow - 2.0_f64.powi(-45);
    let (vn, gn) = s_narrow.eval_with_gradient(&[&[x_n, y_n]]).unwrap();
    assert_eq!(vn, [0.0]);
    assert_eq!(gn, [1.0, 1.0]);
}

/// High-rank series with many degree-zero axes must not overflow a bounded stack or overflow workspace sizing.
#[test]
fn high_rank_degree_zero_series_runs_on_bounded_stack() {
    let handle = std::thread::Builder::new()
        .stack_size(64 * 1024)
        .spawn(|| {
            let ndim = 100_000;
            let intervals = vec![(-1.0, 1.0); ndim];
            let degrees = vec![0usize; ndim];
            let s =
                ChebyshevSeriesNd::from_coefficients(&intervals, &[42.0], &degrees, &[]).unwrap();
            let point = vec![0.25; ndim];
            assert_eq!(s.eval(&[&point]).unwrap(), [42.0]);
            let (vals, grads) = s.eval_with_gradient(&[&point]).unwrap();
            assert_eq!(vals, [42.0]);
            assert_eq!(grads.len(), ndim);
            assert!(grads.iter().all(|&g| g == 0.0));

            // from_values and lobatto_values on all-zero degrees also avoid per-axis work
            let s_val = ChebyshevSeriesNd::from_values(&intervals, &[7.0], &degrees, &[]).unwrap();
            assert_eq!(s_val.lobatto_values().unwrap(), [7.0]);

            // Mixed high-rank: two active axes amidst 99,998 degree-zero axes
            let mut mixed_degrees = vec![0usize; ndim];
            mixed_degrees[0] = 2;
            mixed_degrees[50_000] = 1;
            // T_2(x_0) + 2 T_1(x_0) T_1(x_50000), shape [3, 2]: (0,0)=0, (0,1)=0, (1,0)=0, (1,1)=2, (2,0)=1, (2,1)=0
            let mixed = ChebyshevSeriesNd::from_coefficients(
                &intervals,
                &[0.0, 0.0, 0.0, 2.0, 1.0, 0.0],
                &mixed_degrees,
                &[],
            )
            .unwrap();
            let mut q = vec![0.3; ndim];
            q[0] = 0.5;
            q[50_000] = -0.25;
            let want_v = (2.0 * 0.5 * 0.5 - 1.0) + 2.0 * 0.5 * (-0.25); // -0.5 - 0.25 = -0.75
            let want_g0 = 4.0 * 0.5 + 2.0 * (-0.25); // 1.5
            let want_g50k = 2.0 * 0.5; // 1.0
            assert_eq!(mixed.eval(&[&q]).unwrap(), [want_v]);
            let (mv, mg) = mixed.eval_with_gradient(&[&q]).unwrap();
            assert_eq!(mv, [want_v]);
            assert_eq!(mg[0], want_g0);
            assert_eq!(mg[50_000], want_g50k);
            assert!(mg
                .iter()
                .enumerate()
                .filter(|&(ax, _)| ax != 0 && ax != 50_000)
                .all(|(_, &g)| g == 0.0));
        })
        .unwrap();
    handle.join().unwrap();
}

/// Shinaoka's criterion 2: allocation size in bytes rejected before sampling or allocating.
#[test]
fn oversized_byte_allocations_are_rejected_before_sampling() {
    let calls = Cell::new(0usize);
    // Five axes of degree 4095 => 4096^5 = 2^60 samples => 2^63 bytes for f64 > isize::MAX
    let err = ChebyshevSeriesNd::interpolate(
        |_| {
            calls.set(calls.get() + 1);
            0.0
        },
        &[(-1.0, 1.0); 5],
        &[4095; 5],
    )
    .unwrap_err();
    assert_eq!(calls.get(), 0);
    assert!(
        matches!(err, ChebyshevError::SizeOverflow { .. }),
        "{err:?}"
    );

    // Same for interpolate_batch, from_values, from_coefficients
    let err = ChebyshevSeriesNd::interpolate_batch(
        |_, out: &mut [f64]| {
            calls.set(calls.get() + 1);
            out[0] = 0.0;
        },
        &[(-1.0, 1.0); 5],
        &[4095; 5],
        &[],
    )
    .unwrap_err();
    assert_eq!(calls.get(), 0);
    assert!(matches!(err, ChebyshevError::SizeOverflow { .. }));

    assert!(matches!(
        ChebyshevSeriesNd::from_values(&[(-1.0, 1.0); 5], &[0.0], &[4095; 5], &[]),
        Err(ChebyshevError::SizeOverflow { .. })
    ));
    assert!(matches!(
        ChebyshevSeriesNd::from_coefficients(&[(-1.0, 1.0); 5], &[0.0], &[4095; 5], &[]),
        Err(ChebyshevError::SizeOverflow { .. })
    ));

    // Batch dimension whose byte size exceeds isize::MAX (fits in usize on 64-bit)
    let huge_batch = (isize::MAX as usize) / std::mem::size_of::<f64>() + 1;
    let err = ChebyshevSeriesNd::interpolate_batch(
        |_, _: &mut [f64]| {
            calls.set(calls.get() + 1);
        },
        &[(-1.0, 1.0)],
        &[1],
        &[huge_batch],
    )
    .unwrap_err();
    assert_eq!(calls.get(), 0);
    assert!(
        matches!(err, ChebyshevError::SizeOverflow { .. }),
        "{err:?}"
    );

    // Complex batch dimension exceeding isize::MAX bytes (even when f64 count would fit)
    let huge_c64_batch = (isize::MAX as usize) / std::mem::size_of::<c64>() + 1;
    let err = ChebyshevSeriesNd::<c64>::interpolate_batch(
        |_, _| {
            calls.set(calls.get() + 1);
        },
        &[(-1.0, 1.0)],
        &[1],
        &[huge_c64_batch],
    )
    .unwrap_err();
    assert_eq!(calls.get(), 0);
    assert!(
        matches!(err, ChebyshevError::SizeOverflow { .. }),
        "{err:?}"
    );

    // Batch dimension product exceeding usize still gives InvalidBatchShape
    assert_eq!(
        ChebyshevSeriesNd::<f64>::from_values(&[(-1.0, 1.0)], &[0.0], &[0], &[usize::MAX, 2])
            .unwrap_err(),
        ChebyshevError::InvalidBatchShape(vec![usize::MAX, 2])
    );
}

#[test]
fn low_degrees_and_edge_cases() {
    // Degree 0 and 1 mixed
    let s =
        ChebyshevSeriesNd::interpolate(|x| 3.0 + 2.0 * x[1], &[(-1.0, 1.0), (0.0, 4.0)], &[0, 1])
            .unwrap();
    let (v, g) = s.eval_with_gradient(&[&[0.4, 2.5]]).unwrap();
    assert!((v[0] - 8.0).abs() < 16.0 * EPS);
    assert!((g[0] - 0.0).abs() < 16.0 * EPS);
    assert!((g[1] - 2.0).abs() < 16.0 * EPS);

    // Empty points
    assert!(s.eval(&[]).unwrap().is_empty());
    let (ev, eg) = s.eval_with_gradient(&[]).unwrap();
    assert!(ev.is_empty() && eg.is_empty());

    // Empty box
    assert_eq!(
        ChebyshevSeriesNd::<f64>::from_coefficients(&[], &[1.0], &[], &[]).unwrap_err(),
        ChebyshevError::EmptyBox
    );

    // Mismatched interval/degree count
    assert_eq!(
        ChebyshevSeriesNd::<f64>::from_coefficients(&[(-1.0, 1.0)], &[1.0], &[0, 0], &[])
            .unwrap_err(),
        ChebyshevError::AxisCountMismatch {
            intervals: 1,
            degrees: 2
        }
    );

    // Invalid interval
    assert_eq!(
        ChebyshevSeriesNd::interpolate(|_| 0.0, &[(1.0, 1.0)], &[1]).unwrap_err(),
        ChebyshevError::InvalidInterval { a: 1.0, b: 1.0 }
    );

    // Degree above 4096
    assert_eq!(
        ChebyshevSeriesNd::interpolate(|_| 0.0, &[(-1.0, 1.0), (-1.0, 1.0)], &[2, 4097])
            .unwrap_err(),
        ChebyshevError::DegreeTooLarge {
            degree: 4097,
            limit: 4096
        }
    );

    // Wrong number of values
    assert_eq!(
        ChebyshevSeriesNd::from_values(&[(-1.0, 1.0), (-1.0, 1.0)], &[1.0, 2.0], &[1, 1], &[])
            .unwrap_err(),
        ChebyshevError::ShapeLengthMismatch {
            actual: 2,
            expected: 4
        }
    );

    // Non-finite input
    assert_eq!(
        ChebyshevSeriesNd::from_values(
            &[(-1.0, 1.0), (-1.0, 1.0)],
            &[1.0, f64::NAN, 2.0, 3.0],
            &[1, 1],
            &[],
        )
        .unwrap_err(),
        ChebyshevError::NonFiniteInput { index: 1 }
    );

    // Non-finite sample
    let err = ChebyshevSeriesNd::interpolate(
        |x| 1.0 / (x[0] + x[1]),
        &[(-1.0, 1.0), (-1.0, 1.0)],
        &[2, 2],
    )
    .unwrap_err();
    assert!(
        matches!(err, ChebyshevError::NonFiniteSampleNd { .. }),
        "{err:?}"
    );

    // Wrong coordinate count in query
    assert_eq!(
        s.eval(&[&[0.0]]).unwrap_err(),
        ChebyshevError::PointDimensionMismatch {
            point: 0,
            expected: 2,
            actual: 1
        }
    );

    // Point outside box or NaN
    assert!(matches!(
        s.eval(&[&[0.0, 4.1]]),
        Err(ChebyshevError::OutsideBox {
            point: 0,
            axis: 1,
            a: 0.0,
            b: 4.0,
            ..
        })
    ));
    assert!(matches!(
        s.eval_with_gradient(&[&[f64::NAN, 1.0]]),
        Err(ChebyshevError::OutsideBox {
            point: 0,
            axis: 0,
            ..
        })
    ));
}
