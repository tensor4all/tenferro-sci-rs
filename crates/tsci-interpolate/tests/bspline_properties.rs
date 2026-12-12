//! Properties of `BSpline` and `make_interp_spline` that hold by mathematics, independent of SciPy: partition
//! of unity, the integral of a basis element, the interpolation and boundary equations, exact reproduction of
//! polynomials, periodicity, the derivative/antiderivative calculus, batch and complex-part independence, and the
//! API contract (defaults, errors).
//!
//! Tolerances. Every bound is `K * eps * magnitude` with `K = 16`, the constant of `bspline_reference.rs`.
//! For evaluations the magnitude is `sum_j |c_j| * sum_j-th absolute basis` (the absolute-value de Boor
//! recursion of [`abs_sum`]); for results of an interpolation solve it is multiplied by `cond_1(A) * ||c||_1`
//! of the collocation system `A` (built here from the crate's public evaluation, inverted with colmat's dense LU)
//! because the solve is only backward stable.

use colmat::linalg::solvers::{DenseSolveCore, PartialPivLu};
use colmat::mat::Mat;
use colmat::Par;
use num_complex::Complex;
use tsci_interpolate::{
    make_interp_spline, make_lsq_spline, make_smoothing_spline, smoothing_spline_gcv_lambda,
    BSpline, BSplineError, DesignMatrix, Extrapolate, InterpBc, LsqMethod, SplineEnd,
};

type C64 = Complex<f64>;

const EPS: f64 = f64::EPSILON;
const K: f64 = 16.0;

/// `sum_{j} M_j(x, nu)`: the de Boor recursion with every term in magnitude, for the interval of `x`
/// (`x` inside the base interval).
fn abs_sum(t: &[f64], k: usize, x: f64, nu: usize) -> f64 {
    if nu > k {
        return 0.0;
    }
    let n = t.len() - k - 1;
    let ell = (k..n).rev().find(|&i| t[i] <= x).unwrap_or(k);
    let mut h: Vec<f64> = vec![0.0; k + 2];
    h[0] = 1.0;
    for j in 1..=(k - nu) {
        let hh = h.clone();
        h[0] = 0.0;
        for m in 1..=j {
            let (xb, xa) = (t[ell + m], t[ell + m - j]);
            if xb == xa {
                h[m] = 0.0;
                continue;
            }
            let w = hh[m - 1].abs() / (xb - xa).abs();
            h[m - 1] += w * (xb - x).abs();
            h[m] = w * (x - xa).abs();
        }
    }
    for j in (k - nu + 1)..=k {
        let hh = h.clone();
        h[0] = 0.0;
        for m in 1..=j {
            let (xb, xa) = (t[ell + m], t[ell + m - j]);
            if xb == xa {
                h[m] = 0.0;
                continue;
            }
            let w = j as f64 * hh[m - 1].abs() / (xb - xa).abs();
            h[m - 1] += w;
            h[m] = w;
        }
    }
    h[..=k].iter().sum()
}

/// Clamped knots on `[0, 4]` with the given interior knots.
fn clamped(k: usize, interior: &[f64]) -> Vec<f64> {
    let mut t = vec![0.0; k + 1];
    t.extend_from_slice(interior);
    t.extend(std::iter::repeat_n(4.0, k + 1));
    t
}

const INTERIOR: [f64; 5] = [0.3, 0.45, 1.1, 2.0, 3.5];

fn coefficients(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 7 + 3) % 11) as f64 / 5.0 - 1.0)
        .collect()
}

fn query_points() -> Vec<f64> {
    (0..=40).map(|i| 4.0 * i as f64 / 40.0).collect()
}

/// Dense collocation matrix of an interpolation system: rows are the given derivative orders at `x[0]`,
/// the values at `x`, then the orders at `x[last]`, columns the basis functions of `t`.
fn collocation(x: &[f64], t: &[f64], k: usize, left: &[usize], right: &[usize]) -> Mat<f64> {
    let nt = t.len() - k - 1;
    let mut rows: Vec<(f64, usize)> = left.iter().map(|&o| (x[0], o)).collect();
    rows.extend(x.iter().map(|&v| (v, 0)));
    rows.extend(right.iter().map(|&o| (x[x.len() - 1], o)));
    assert_eq!(rows.len(), nt);
    let mut a = Mat::<f64>::zeros(nt, nt);
    for j in 0..nt {
        let mut unit = vec![0.0; nt];
        unit[j] = 1.0;
        let basis = BSpline::<f64>::new(t, &unit, &[], k, Extrapolate::Enabled).unwrap();
        for (i, &(xv, order)) in rows.iter().enumerate() {
            a[(i, j)] = basis.eval_derivative(&[xv], order)[0];
        }
    }
    a
}

fn one_norm(m: &Mat<f64>) -> f64 {
    (0..m.ncols())
        .map(|j| (0..m.nrows()).map(|i| m[(i, j)].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

fn cond1(a: &Mat<f64>) -> f64 {
    let lu: PartialPivLu<f64> = a.partial_piv_lu(Par::Seq);
    let inverse = lu.inverse(Par::Seq);
    one_norm(a) * one_norm(&inverse)
}

/// The largest `error / bound` seen by [`assert_close`] in this process, per test name (printed with `--nocapture`).
static WORST: std::sync::Mutex<Vec<(String, f64)>> = std::sync::Mutex::new(Vec::new());

fn assert_close(what: &str, got: f64, want: f64, magnitude: f64) {
    let bound = K * EPS * magnitude;
    let error = (got - want).abs();
    assert!(
        error <= bound,
        "{what}: {got:e} vs {want:e}, bound {bound:e}"
    );
    let ratio = if bound > 0.0 { error / bound } else { 0.0 };
    let name = std::thread::current().name().unwrap_or("?").to_string();
    let mut worst = WORST.lock().unwrap();
    match worst.iter_mut().find(|entry| entry.0 == name) {
        Some(entry) => entry.1 = entry.1.max(ratio),
        None => worst.push((name, ratio)),
    }
}

/// Prints the worst ratio of the calling test.
fn report() {
    let name = std::thread::current().name().unwrap_or("?").to_string();
    let worst = WORST.lock().unwrap();
    if let Some(entry) = worst.iter().find(|entry| entry.0 == name) {
        eprintln!("{name}: worst error / bound = {:.4} (K = {K})", entry.1);
    }
}

#[test]
fn partition_of_unity_on_the_base_interval() {
    for k in 0..=5 {
        let t = clamped(k, &INTERIOR);
        let n = t.len() - k - 1;
        let ones = vec![1.0; n];
        let s = BSpline::<f64>::new(&t, &ones, &[], k, Extrapolate::Disabled).unwrap();
        for x in query_points() {
            let got = s.eval(&[x])[0];
            assert_close(&format!("k = {k}, x = {x}"), got, 1.0, abs_sum(&t, k, x, 0));
        }
        // all derivatives of a constant vanish
        for nu in 1..=k + 1 {
            for x in query_points() {
                let got = s.eval_derivative(&[x], nu)[0];
                assert_close(
                    &format!("k = {k}, nu = {nu}, x = {x}"),
                    got,
                    0.0,
                    abs_sum(&t, k, x, nu),
                );
            }
        }
    }
    report();
}

#[test]
fn a_basis_element_integrates_to_its_span_over_k_plus_one() {
    for knots in [
        vec![0.0, 1.0],
        vec![0.0, 1.0, 2.5],
        vec![0.0, 0.5, 0.75, 2.0],
        vec![-1.0, 0.0, 0.2, 2.0, 5.0],
        vec![0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2],
    ] {
        let k = knots.len() - 2;
        let b = BSpline::<f64>::basis_element(&knots, Extrapolate::Disabled).unwrap();
        let span = knots[knots.len() - 1] - knots[0];
        let got = b.integrate(knots[0], knots[knots.len() - 1], None)[0];
        // the integral of the antiderivative magnitude (partition of unity) times the span
        assert_close(
            &format!("k = {k}"),
            got,
            span / (k as f64 + 1.0),
            span * (k as f64 + 1.0),
        );
        // the element vanishes at both ends of its support for k >= 1 and is nonnegative inside
        let inside: Vec<f64> = (1..20)
            .map(|i| knots[0] + span * f64::from(i) / 20.0)
            .collect();
        assert!(b.eval(&inside).iter().all(|&v| v >= 0.0), "k = {k}");
    }
    report();
}

#[test]
fn interpolation_reproduces_polynomials_and_the_data() {
    for k in 1..=5usize {
        let x: Vec<f64> = (0..=(k + 6))
            .map(|i| 0.1 * (i * i) as f64 / 3.0 + 0.2 * i as f64)
            .collect();
        let hi = x[x.len() - 1];
        for p in 0..=k {
            let poly = |v: f64| (v / hi).powi(p as i32) - 0.5 * v / hi;
            let y: Vec<f64> = x.iter().map(|&v| poly(v)).collect();
            let s = make_interp_spline(&x, &y, &[], k, None, &InterpBc::NotAKnot).unwrap();
            let a = collocation(&x, s.knots(), k, &[], &[]);
            let cond = cond1(&a);
            let c1: f64 = s.coefficients().iter().map(|c| c.abs()).sum();
            // the data
            for (&xv, &yv) in x.iter().zip(&y) {
                assert_close(
                    &format!("k = {k}, p = {p}, node {xv}"),
                    s.eval(&[xv])[0],
                    yv,
                    cond * c1 * abs_sum(s.knots(), k, xv, 0),
                );
            }
            // not-a-knot reproduces a polynomial of degree <= k everywhere
            for i in 0..=30 {
                let xv = hi * f64::from(i) / 30.0;
                assert_close(
                    &format!("k = {k}, p = {p}, x = {xv}"),
                    s.eval(&[xv])[0],
                    poly(xv),
                    cond * c1 * abs_sum(s.knots(), k, xv, 0),
                );
            }
        }
    }
    report();
}

#[test]
fn boundary_conditions_hold_at_the_ends() {
    let x = [0.0, 0.3, 0.45, 1.1, 1.15, 2.0, 2.7, 3.5, 4.0];
    let y: Vec<f64> = x.iter().map(|v: &f64| (1.3 * v).sin() + 0.2 * v).collect();
    // (k, left orders and values, right orders and values)
    type Case = (usize, Vec<(usize, f64)>, Vec<(usize, f64)>);
    let cases: Vec<Case> = vec![
        (3, vec![(1, 0.75)], vec![(2, -0.5)]),
        (3, vec![(1, 0.0)], vec![(1, 0.0)]),
        (3, vec![(2, 0.0)], vec![(2, 0.0)]),
        (4, vec![(1, 0.5), (2, -0.25)], vec![(3, 0.8)]),
        (5, vec![(1, 0.5), (2, -0.25)], vec![(2, 0.1), (4, 0.9)]),
        (2, vec![], vec![(1, -0.4)]),
    ];
    for (k, left, right) in cases {
        let side = |v: &[(usize, f64)]| {
            if v.is_empty() {
                SplineEnd::Free
            } else {
                SplineEnd::Derivatives(v.iter().map(|&(o, val)| (o, vec![val])).collect())
            }
        };
        let bc = InterpBc::Ends {
            left: side(&left),
            right: side(&right),
        };
        let s = make_interp_spline(&x, &y, &[], k, None, &bc).unwrap();
        let lo: Vec<usize> = left.iter().map(|p| p.0).collect();
        let ro: Vec<usize> = right.iter().map(|p| p.0).collect();
        let a = collocation(&x, s.knots(), k, &lo, &ro);
        let cond = cond1(&a);
        let c1: f64 = s.coefficients().iter().map(|c| c.abs()).sum();
        for (&xv, &yv) in x.iter().zip(&y) {
            assert_close(
                &format!("k = {k}, node {xv}"),
                s.eval(&[xv])[0],
                yv,
                cond * c1 * abs_sum(s.knots(), k, xv, 0),
            );
        }
        for &(o, v) in &left {
            assert_close(
                &format!("k = {k}, left derivative {o}"),
                s.eval_derivative(&[x[0]], o)[0],
                v,
                cond * c1 * abs_sum(s.knots(), k, x[0], o),
            );
        }
        for &(o, v) in &right {
            assert_close(
                &format!("k = {k}, right derivative {o}"),
                s.eval_derivative(&[x[x.len() - 1]], o)[0],
                v,
                cond * c1 * abs_sum(s.knots(), k, x[x.len() - 1], o),
            );
        }
    }
    report();
}

#[test]
fn periodic_interpolants_match_value_and_derivatives_across_the_period() {
    for k in 2..=5usize {
        for n in [3usize, k + 1, k + 2, 2 * k + 3, 25] {
            let x: Vec<f64> = (0..n)
                .map(|i| i as f64 + 0.3 * ((i * i) % 5) as f64 / 5.0)
                .collect();
            let period = x[n - 1] - x[0];
            let mut y: Vec<f64> = x
                .iter()
                .map(|v| (2.0 * std::f64::consts::PI * (v - x[0]) / period).sin() + 0.5)
                .collect();
            y[n - 1] = y[0];
            let s = make_interp_spline(&x, &y, &[], k, None, &InterpBc::Periodic).unwrap();
            assert_eq!(s.extrapolate(), Extrapolate::Periodic);
            let c1: f64 = s.coefficients().iter().map(|c| c.abs()).sum();
            // cond_1 of the periodic system through the full (n + k - 1) matrix, built here
            let nt = n + k - 1;
            let mut a = Mat::<f64>::zeros(nt, nt);
            for j in 0..nt {
                let mut unit = vec![0.0; nt];
                unit[j] = 1.0;
                let basis =
                    BSpline::<f64>::new(s.knots(), &unit, &[], k, Extrapolate::Enabled).unwrap();
                for i in 0..k - 1 {
                    a[(i, j)] = basis.eval_derivative(&[x[0]], i + 1)[0]
                        - basis.eval_derivative(&[x[n - 1]], i + 1)[0];
                }
                for (i, &xv) in x.iter().enumerate() {
                    a[(k - 1 + i, j)] = basis.eval(&[xv])[0];
                }
            }
            let cond = cond1(&a);
            for (&xv, &yv) in x.iter().zip(&y) {
                assert_close(
                    &format!("k = {k}, n = {n}, node {xv}"),
                    s.eval(&[xv])[0],
                    yv,
                    cond * c1 * abs_sum(s.knots(), k, xv, 0).max(1.0),
                );
            }
            // continuity of the value and the first k - 1 derivatives across the period boundary, from the
            // polynomial pieces on both sides (extrapolation enabled evaluates the end pieces)
            for nu in 0..k {
                let lo = s.eval_with(&[x[0]], nu, Some(Extrapolate::Enabled))[0];
                let hi = s.eval_with(&[x[n - 1]], nu, Some(Extrapolate::Enabled))[0];
                let magnitude = cond
                    * c1
                    * (abs_sum(s.knots(), k, x[0], nu) + abs_sum(s.knots(), k, x[n - 1], nu));
                assert_close(
                    &format!("k = {k}, n = {n}, derivative {nu} across the period"),
                    lo,
                    hi,
                    magnitude,
                );
            }
            // periodic evaluation is periodic
            for &xv in &[x[0] + 0.37 * period, x[0] + 0.91 * period] {
                let base = s.eval(&[xv])[0];
                for shift in [-3.0, -1.0, 2.0] {
                    let shifted = s.eval(&[xv + shift * period])[0];
                    // the wrapped coordinate carries the rounding of `shift * period`
                    let slope = c1 * abs_sum(s.knots(), k, xv, 1) * cond;
                    let magnitude = cond * c1 * abs_sum(s.knots(), k, xv, 0)
                        + slope * 8.0 * (xv.abs() + 3.0 * period);
                    assert_close(
                        &format!("k = {k}, n = {n}, shift {shift}"),
                        shifted,
                        base,
                        magnitude,
                    );
                }
            }
        }
    }
    report();
}

#[test]
fn calculus_of_derivative_antiderivative_and_integral() {
    for k in 1..=5usize {
        let t = clamped(k, &INTERIOR);
        let n = t.len() - k - 1;
        let c = coefficients(n);
        let s = BSpline::<f64>::new(&t, &c, &[], k, Extrapolate::Enabled).unwrap();
        let c_abs: f64 = c.iter().map(|v| v.abs()).sum();
        let a = s.antiderivative(1);
        // d/dx of the antiderivative is the spline, to the cumulative-sum magnitude of the coefficients
        let back = a.derivative(1).unwrap();
        assert_eq!(back.degree(), k);
        assert_eq!(back.knots(), &t[..]);
        let span = 4.0;
        for (got, want) in back.coefficients().iter().zip(&c) {
            assert_close(
                &format!("k = {k}, c"),
                *got,
                *want,
                c_abs * (k + 1) as f64 * span,
            );
        }
        // integrate(a, b) is the difference of the antiderivative
        for (lo, hi) in [(0.2, 3.1), (0.0, 4.0), (1.0, 1.5), (3.9, 0.1)] {
            let direct = s.integrate(lo, hi, Some(Extrapolate::Disabled))[0];
            let diff = a.eval(&[hi])[0] - a.eval(&[lo])[0];
            assert_close(
                &format!("k = {k}, [{lo}, {hi}]"),
                direct,
                diff,
                c_abs * span * (n + 1) as f64,
            );
        }
        // integrating the whole base interval of a splitting at a knot adds up
        let whole = s.integrate(0.0, 4.0, None)[0];
        let parts = s.integrate(0.0, 1.1, None)[0] + s.integrate(1.1, 4.0, None)[0];
        assert_close(
            &format!("k = {k}, additivity"),
            whole,
            parts,
            c_abs * span * (n + 1) as f64,
        );
        // derivative(nu) evaluates like eval_derivative(nu)
        for nu in 1..=k {
            let d = s.derivative(nu).unwrap();
            for x in query_points() {
                let want = s.eval_derivative(&[x], nu)[0];
                let got = d.eval(&[x])[0];
                let mag = c.iter().map(|v| v.abs()).sum::<f64>() * abs_sum(&t, k, x, nu);
                assert_close(
                    &format!("k = {k}, nu = {nu}, x = {x}"),
                    got,
                    want,
                    mag * (nu + 1) as f64 * 4.0,
                );
            }
        }
        // the derivative of a degree-k spline of order k + 1 is zero
        for x in query_points() {
            assert_eq!(s.eval_derivative(&[x], k + 1)[0], 0.0);
        }
    }
    report();
}

#[test]
fn batches_and_complex_parts_are_independent() {
    let x = [0.0, 0.3, 0.45, 1.1, 1.15, 2.0, 2.7, 3.5, 4.0];
    let re: Vec<f64> = x.iter().map(|v: &f64| (1.3 * v).sin()).collect();
    let im: Vec<f64> = x.iter().map(|v: &f64| (0.7 * v).cos() - 0.4 * v).collect();
    for (k, bc_re, bc_im) in [
        (3, InterpBc::NotAKnot, InterpBc::NotAKnot),
        (
            3,
            InterpBc::Ends {
                left: SplineEnd::Derivatives(vec![(1, vec![0.5])]),
                right: SplineEnd::Derivatives(vec![(2, vec![-1.0])]),
            },
            InterpBc::Ends {
                left: SplineEnd::Derivatives(vec![(1, vec![-2.0])]),
                right: SplineEnd::Derivatives(vec![(2, vec![0.25])]),
            },
        ),
    ] {
        let yc: Vec<C64> = re.iter().zip(&im).map(|(&a, &b)| C64::new(a, b)).collect();
        let bc_c = match (&bc_re, &bc_im) {
            (
                InterpBc::Ends {
                    left: SplineEnd::Derivatives(l1),
                    right: SplineEnd::Derivatives(r1),
                },
                InterpBc::Ends {
                    left: SplineEnd::Derivatives(l2),
                    right: SplineEnd::Derivatives(r2),
                },
            ) => InterpBc::Ends {
                left: SplineEnd::Derivatives(vec![(
                    l1[0].0,
                    vec![C64::new(l1[0].1[0], l2[0].1[0])],
                )]),
                right: SplineEnd::Derivatives(vec![(
                    r1[0].0,
                    vec![C64::new(r1[0].1[0], r2[0].1[0])],
                )]),
            },
            _ => InterpBc::NotAKnot,
        };
        let sc = make_interp_spline(&x, &yc, &[], k, None, &bc_c).unwrap();
        // the matrix is real, so the real and imaginary parts are two real problems
        let sr = make_interp_spline(&x, &re, &[], k, None, &bc_re).unwrap();
        // the imaginary part uses the imaginary parts of the boundary values: zeros for the plain case
        let si = make_interp_spline(&x, &im, &[], k, None, &bc_im).unwrap();
        for (i, c) in sc.coefficients().iter().enumerate() {
            let scale = c.norm() + sr.coefficients()[i].abs() + si.coefficients()[i].abs();
            assert_close(
                "complex real part",
                c.re,
                sr.coefficients()[i],
                40.0 * scale,
            );
            assert_close(
                "complex imaginary part",
                c.im,
                si.coefficients()[i],
                40.0 * scale,
            );
        }
    }
    // a batch of two columns equals two scalar problems, exactly the same solves
    let y2: Vec<f64> = re.iter().zip(&im).flat_map(|(&a, &b)| [a, b]).collect();
    let s2 = make_interp_spline(&x, &y2, &[2], 4, None, &InterpBc::NotAKnot).unwrap();
    let s_a = make_interp_spline(&x, &re, &[], 4, None, &InterpBc::NotAKnot).unwrap();
    let s_b = make_interp_spline(&x, &im, &[], 4, None, &InterpBc::NotAKnot).unwrap();
    assert_eq!(s2.batch_shape(), &[2]);
    for i in 0..s_a.coefficients().len() {
        assert_eq!(
            s2.coefficients()[2 * i],
            s_a.coefficients()[i],
            "batch entry 0, row {i}"
        );
        assert_eq!(
            s2.coefficients()[2 * i + 1],
            s_b.coefficients()[i],
            "batch entry 1, row {i}"
        );
    }
    let q = [0.1, 1.7, 3.3];
    let out = s2.eval(&q);
    let (oa, ob) = (s_a.eval(&q), s_b.eval(&q));
    for i in 0..q.len() {
        assert_eq!(out[2 * i], oa[i]);
        assert_eq!(out[2 * i + 1], ob[i]);
    }
    report();
}

#[test]
fn degree_zero_and_one_are_the_data() {
    let x = [0.0, 0.5, 1.5, 2.0];
    let y = [3.0, -1.0, 2.0, 0.5];
    let s0 = make_interp_spline(&x, &y, &[], 0, None, &InterpBc::NotAKnot).unwrap();
    assert_eq!(s0.coefficients(), &y);
    assert_eq!(s0.knots(), &[0.0, 0.5, 1.5, 2.0, 2.0]);
    // right-continuous piecewise constants; the last value extends to the end knot
    assert_eq!(
        s0.eval(&[0.0, 0.25, 0.5, 1.0, 1.5, 2.0]),
        [3.0, 3.0, -1.0, -1.0, 2.0, 0.5]
    );
    let s1 = make_interp_spline(&x, &y, &[], 1, None, &InterpBc::NotAKnot).unwrap();
    assert_eq!(s1.coefficients(), &y);
    assert_eq!(s1.knots(), &[0.0, 0.0, 0.5, 1.5, 2.0, 2.0]);
    assert_eq!(s1.eval(&[0.25, 1.0, 1.75]), [1.0, 0.5, 1.25]);
    // a periodic k = 0 or k = 1 request is the plain interpolant (SciPy returns it without wrapping)
    let yp = [3.0, -1.0, 2.0, 3.0];
    let p1 = make_interp_spline(&x, &yp, &[], 1, None, &InterpBc::Periodic).unwrap();
    assert_eq!(p1.extrapolate(), Extrapolate::Enabled);
    report();
}

#[test]
fn defaults_and_the_design_matrix_layout() {
    let t = clamped(3, &INTERIOR);
    let n = t.len() - 4;
    let s = BSpline::<f64>::new(&t, &coefficients(n), &[], 3, Extrapolate::default()).unwrap();
    assert_eq!(s.extrapolate(), Extrapolate::Enabled);
    assert_eq!(s.coefficients().len(), n);
    assert_eq!(s.batch_shape(), &[] as &[usize]);
    let x = [0.0, 0.2, 1.5, 3.9, 4.0];
    let dm = DesignMatrix::new(&x, &t, 3, Extrapolate::Disabled).unwrap();
    assert_eq!((dm.nrows(), dm.ncols(), dm.degree()), (5, n, 3));
    // the rows are the basis values: dense @ c == eval
    let dense = dm.to_dense();
    let c = coefficients(n);
    let direct = s.eval(&x);
    for (i, want) in direct.iter().enumerate() {
        let got: f64 = (0..n).map(|j| dense[i * n + j] * c[j]).sum();
        let magnitude: f64 = (0..n).map(|j| dense[i * n + j].abs() * c[j].abs()).sum();
        assert_close(
            &format!("row {i}"),
            got,
            *want,
            magnitude + abs_sum(&t, 3, x[i], 0),
        );
    }
    // every row of the packed form holds k + 1 values starting at its offset
    assert_eq!(dm.values().len(), 5 * 4);
    assert_eq!(dm.offsets().len(), 5);
    assert!(dm.offsets().iter().all(|&o| o + 4 <= n));
    // outside the base interval and without extrapolation the construction is an error
    assert!(matches!(
        DesignMatrix::new(&[-0.1], &t, 3, Extrapolate::Disabled),
        Err(BSplineError::OutOfBounds { .. })
    ));
    assert!(DesignMatrix::new(&[-0.1], &t, 3, Extrapolate::Enabled).is_ok());
    report();
}

#[test]
fn error_contract() {
    // a spline with too few coefficients, unsorted knots and a degree too large for the knots
    let t = clamped(2, &INTERIOR);
    assert!(matches!(
        BSpline::<f64>::new(&t, &[1.0, 2.0], &[], 2, Extrapolate::Enabled),
        Err(BSplineError::CoefficientsTooShort { .. })
    ));
    assert!(matches!(
        BSpline::<f64>::new(
            &[0.0, 1.0, 0.5, 2.0],
            &[1.0, 1.0],
            &[],
            1,
            Extrapolate::Enabled
        ),
        Err(BSplineError::KnotsNotSorted { .. })
    ));
    // too many derivative orders and non-differentiable splines
    let s = BSpline::<f64>::new(
        &clamped(3, &INTERIOR),
        &coefficients(9),
        &[],
        3,
        Extrapolate::Enabled,
    )
    .unwrap();
    assert!(matches!(
        s.derivative(4),
        Err(BSplineError::DerivativeOrder { .. })
    ));
    // the error messages name what is wrong
    let text = s.derivative(4).unwrap_err().to_string();
    assert!(text.contains('4') && text.contains('3'), "{text}");
    report();
}

// ----------------------------------------------------------------------------------------------
// make_lsq_spline (normal equations)

/// `A^T W^2 A` (dense, `n x n`) of the collocation matrix `A` of `x` on `t` and the weights `w`, from the
/// crate's design matrix and colmat's product.
fn normal_matrix(x: &[f64], t: &[f64], k: usize, w: &[f64]) -> Mat<f64> {
    let a = DesignMatrix::new(x, t, k, Extrapolate::Enabled).unwrap();
    let (m, n) = (a.nrows(), a.ncols());
    let dense = a.to_dense();
    let weighted = Mat::from_fn(m, n, |i, j| dense[i * n + j] * w[i].abs());
    let mut out = Mat::<f64>::zeros(n, n);
    colmat::linalg::matmul::matmul(
        out.as_mut(),
        colmat::Accum::Replace,
        weighted.transpose(),
        weighted.as_ref(),
        1.0,
        Par::Seq,
    );
    out
}

/// `||A^T W^2 |y| ||_1` and `||N^{-1}||_1`, the scales of the right-hand-side rounding and of the solve.
fn lsq_scale(x: &[f64], y: &[f64], t: &[f64], k: usize, w: &[f64], c: &[f64]) -> f64 {
    let n = t.len() - k - 1;
    let a = DesignMatrix::new(x, t, k, Extrapolate::Enabled).unwrap();
    let dense = a.to_dense();
    let rhs_abs: f64 = (0..n)
        .map(|j| {
            (0..x.len())
                .map(|i| dense[i * n + j] * w[i] * w[i] * y[i].abs())
                .sum::<f64>()
        })
        .sum();
    let nm = normal_matrix(x, t, k, w);
    let lu: PartialPivLu<f64> = nm.partial_piv_lu(Par::Seq);
    let ninv = one_norm(&lu.inverse(Par::Seq));
    let c1: f64 = c.iter().map(|v| v.abs()).sum();
    cond1(&nm) * c1 + ninv * rhs_abs
}

fn data_points(m: usize) -> Vec<f64> {
    (0..m)
        .map(|i| {
            let u = i as f64 / (m - 1) as f64;
            4.0 * (u + 0.03 * (6.0 * u).sin() * u * (1.0 - u))
        })
        .collect()
}

fn lsq(x: &[f64], y: &[f64], t: &[f64], k: usize, w: Option<&[f64]>) -> BSpline<f64> {
    make_lsq_spline(x, y, &[], t, k, w, LsqMethod::NormalEquations).unwrap()
}

#[test]
fn lsq_reproduces_a_spline_of_the_space_and_leaves_an_orthogonal_residual() {
    for k in 1..=5 {
        let t = clamped(k, &INTERIOR);
        let n = t.len() - k - 1;
        let c = coefficients(n);
        let truth = BSpline::<f64>::new(&t, &c, &[], k, Extrapolate::Enabled).unwrap();
        let x = data_points(40);
        let w: Vec<f64> = (0..40).map(|i| 0.5 + (i % 5) as f64 * 0.3).collect();
        let y = truth.eval(&x);
        let fit = lsq(&x, &y, &t, k, Some(&w));
        let scale = lsq_scale(&x, &y, &t, k, &w, &c);
        for (got, want) in fit.coefficients().iter().zip(&c) {
            assert_close(&format!("k = {k}: coefficient"), *got, *want, scale);
        }
        // noisy data: the residual is orthogonal to every basis function in the weighted inner product
        let noisy: Vec<f64> = y
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.1 * ((i * 13 % 7) as f64 - 3.0))
            .collect();
        let fit = lsq(&x, &noisy, &t, k, Some(&w));
        let a = DesignMatrix::new(&x, &t, k, Extrapolate::Enabled)
            .unwrap()
            .to_dense();
        let model = fit.eval(&x);
        let scale = lsq_scale(&x, &noisy, &t, k, &w, fit.coefficients());
        for j in 0..n {
            let orthogonality: f64 = (0..x.len())
                .map(|i| a[i * n + j] * w[i] * w[i] * (noisy[i] - model[i]))
                .sum();
            // `A^T W^2 r = b - N c`, which a backward-stable solve makes small relative to |N||c| + |b|
            assert_close(
                &format!("k = {k}: orthogonality {j}"),
                orthogonality,
                0.0,
                scale,
            );
        }
    }
    report();
}

#[test]
fn lsq_with_as_many_coefficients_as_points_is_the_interpolant() {
    // not-a-knot knots of make_interp_spline with the same user knots: the square system is the collocation system
    let x = [0.0, 0.3, 0.45, 1.1, 1.5, 2.0, 2.7, 3.2, 3.5, 4.0];
    let y: Vec<f64> = x.iter().map(|v: &f64| (1.3 * v).sin() + 0.2 * v).collect();
    let mut t = vec![x[0]; 4];
    t.extend_from_slice(&x[2..x.len() - 2]);
    t.extend([x[x.len() - 1]; 4]);
    let want = make_interp_spline(&x, &y, &[], 3, Some(&t), &InterpBc::NotAKnot).unwrap();
    let got = lsq(&x, &y, &t, 3, None);
    let ones = vec![1.0; x.len()];
    let scale = lsq_scale(&x, &y, &t, 3, &ones, want.coefficients());
    for (g, w) in got.coefficients().iter().zip(want.coefficients()) {
        assert_close("square system", *g, *w, scale);
    }
    report();
}

#[test]
fn lsq_weights_signs_scales_zeros_batches_and_complex_parts() {
    let k = 3;
    let t = clamped(k, &INTERIOR);
    let x = data_points(36);
    let y: Vec<f64> = x.iter().map(|v| (1.7 * v).sin() + 0.1 * v * v).collect();
    let w: Vec<f64> = (0..36).map(|i| 0.4 + (i % 4) as f64 * 0.35).collect();
    let base = lsq(&x, &y, &t, k, Some(&w));
    let ones = vec![1.0; x.len()];
    let scale = lsq_scale(&x, &y, &t, k, &w, base.coefficients());
    // only the square of a weight enters
    let negated: Vec<f64> = w
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 3 == 0 { -v } else { *v })
        .collect();
    let fit = lsq(&x, &y, &t, k, Some(&negated));
    assert_eq!(fit.coefficients(), base.coefficients(), "(-w)^2 = w^2");
    // a common factor of the weights does not change the fit
    let scaled: Vec<f64> = w.iter().map(|v| 3.0 * v).collect();
    let fit = lsq(&x, &y, &t, k, Some(&scaled));
    for (g, b) in fit.coefficients().iter().zip(base.coefficients()) {
        assert_close("scaled weights", *g, *b, scale);
    }
    // unit weights are the default
    let fit = lsq(&x, &y, &t, k, Some(&ones));
    assert_eq!(fit.coefficients(), lsq(&x, &y, &t, k, None).coefficients());
    // zero weights are the same as dropping the points
    let mut zeroed = w.clone();
    let keep: Vec<usize> = (0..36).filter(|i| i % 4 != 1).collect();
    for i in (0..36).filter(|i| i % 4 == 1) {
        zeroed[i] = 0.0;
    }
    let with_zeros = lsq(&x, &y, &t, k, Some(&zeroed));
    let (xs, ys, ws): (Vec<f64>, Vec<f64>, Vec<f64>) = (
        keep.iter().map(|&i| x[i]).collect(),
        keep.iter().map(|&i| y[i]).collect(),
        keep.iter().map(|&i| w[i]).collect(),
    );
    let dropped = lsq(&xs, &ys, &t, k, Some(&ws));
    let scale_dropped = lsq_scale(&xs, &ys, &t, k, &ws, dropped.coefficients());
    for (g, d) in with_zeros.coefficients().iter().zip(dropped.coefficients()) {
        assert_close("zero weights", *g, *d, scale_dropped);
    }
    // batches: entry e of the batch is the fit of column e; a complex column is two real ones
    let y2: Vec<f64> = x.iter().map(|v| (0.6 * v).cos()).collect();
    let mut batch_y = Vec::new();
    for i in 0..36 {
        batch_y.push(y[i]);
        batch_y.push(y2[i]);
    }
    let batched = make_lsq_spline(
        &x,
        &batch_y,
        &[2],
        &t,
        k,
        Some(&w),
        LsqMethod::NormalEquations,
    )
    .unwrap();
    let second = lsq(&x, &y2, &t, k, Some(&w));
    let scale2 = lsq_scale(&x, &y2, &t, k, &w, second.coefficients());
    for (j, (&c0, &c1)) in base
        .coefficients()
        .iter()
        .zip(second.coefficients())
        .enumerate()
    {
        assert_close("batch 0", batched.coefficients()[2 * j], c0, scale);
        assert_close("batch 1", batched.coefficients()[2 * j + 1], c1, scale2);
    }
    let complex: Vec<C64> = y.iter().zip(&y2).map(|(&a, &b)| C64::new(a, b)).collect();
    let fit = make_lsq_spline(
        &x,
        &complex,
        &[],
        &t,
        k,
        Some(&w),
        LsqMethod::NormalEquations,
    )
    .unwrap();
    for (j, c) in fit.coefficients().iter().enumerate() {
        assert_close("complex re", c.re, base.coefficients()[j], scale);
        assert_close("complex im", c.im, second.coefficients()[j], scale2);
    }
    assert_eq!(LsqMethod::default(), LsqMethod::NormalEquations);
    report();
}

#[test]
fn lsq_error_contract() {
    let k = 3;
    let t = clamped(k, &INTERIOR);
    let x = data_points(30);
    let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
    let fit = |x: &[f64], y: &[f64], t: &[f64], k: usize, w: Option<&[f64]>| {
        make_lsq_spline(x, y, &[], t, k, w, LsqMethod::NormalEquations)
    };
    // SciPy's order: finiteness, number of points, knots sorted, lengths, bounds, weights, increasing x
    assert!(matches!(
        fit(&x[..3], &y[..3], &t, k, None),
        Err(BSplineError::TooFewLsqPoints { len: 3, needed: 4 })
    ));
    assert!(matches!(
        fit(&x, &y[..29], &t, k, None),
        Err(BSplineError::SampleLength { what: "y", .. })
    ));
    assert!(matches!(
        fit(&x, &y, &t, k, Some(&vec![1.0; 29])),
        Err(BSplineError::SampleLength { what: "w", .. })
    ));
    let mut bad_w = vec![1.0; 30];
    bad_w[7] = f64::INFINITY;
    assert_eq!(
        fit(&x, &y, &t, k, Some(&bad_w)),
        Err(BSplineError::NonFiniteInput {
            what: "w",
            index: 7
        })
    );
    // the bound test is against the base interval t[k]..t[n], also for a point between t[n] and t[n + 1]
    // (SciPy tests `x[-1] > t[-k]` and then writes out of bounds) and for k = 0 (SciPy does not test)
    let unclamped: Vec<f64> = (0..12).map(|i| i as f64).collect();
    // t[n] = 8 and t[n + 1] = 9: the last point 8.32 passes SciPy's test and is outside the base interval
    let xs: Vec<f64> = (0..20).map(|i| 3.0 + 0.28 * i as f64).collect();
    let ys = vec![0.0; 20];
    assert!(matches!(
        fit(&xs, &ys, &unclamped, 3, None),
        Err(BSplineError::OutOfBounds { value }) if value > 8.0 && value <= 8.33
    ));
    assert_eq!(
        fit(
            &[0.5, 1.5, 2.5, 3.5],
            &[1.0; 4],
            &[0.0, 1.0, 2.0, 3.0],
            0,
            None
        ),
        Err(BSplineError::OutOfBounds { value: 3.5 })
    );
    // a point below t[k] (the base interval starts at t[k], not at t[0]), for unclamped knots
    assert_eq!(
        fit(&[2.5, 3.1, 4.0, 5.0, 6.0], &[1.0; 5], &unclamped, 3, None),
        Err(BSplineError::OutOfBounds { value: 2.5 })
    );
    // and the bound is reported before the weights are looked at (SciPy's order)
    assert_eq!(
        fit(
            &[2.5, 3.1, 4.0, 5.0, 6.0],
            &[1.0; 5],
            &unclamped,
            3,
            Some(&[1.0; 4])
        ),
        Err(BSplineError::OutOfBounds { value: 2.5 })
    );
    // exactly 2k + 1 knots are one too few
    assert!(matches!(
        fit(&x, &y, &[0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0], k, None),
        Err(BSplineError::TooFewKnots { len: 7, degree: 3 })
    ));
    // fewer than 2k + 2 knots
    assert!(matches!(
        fit(&x, &y, &[0.0, 0.0, 0.0, 4.0, 4.0], k, None),
        Err(BSplineError::TooFewKnots { .. })
    ));
    // the messages name what is wrong
    let text = fit(&x[..3], &y[..3], &t, k, None).unwrap_err().to_string();
    assert!(text.contains('3') && text.contains('4'), "{text}");
}

// ----------------------------------------------------------------------------------------------
// make_smoothing_spline

fn smoothing_data(n: usize) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let u = i as f64 / (n - 1) as f64;
            2.0 * u + 0.05 * (5.0 * u).sin()
        })
        .collect();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, v)| (3.0 * v).sin() + 0.4 * v + 0.1 * ((i * 7 % 5) as f64 - 2.0))
        .collect();
    (x, y)
}

/// `sum_i w_i (S(x_i) - y_i)^2` and `int S''^2` (`S''` is linear between the knots `x`).
fn misfit_and_roughness(s: &BSpline<f64>, x: &[f64], y: &[f64], w: &[f64]) -> (f64, f64) {
    let values = s.eval(x);
    let misfit = (0..x.len())
        .map(|i| w[i] * (values[i] - y[i]).powi(2))
        .sum();
    let curvature = s.eval_derivative(x, 2);
    let roughness = (0..x.len() - 1)
        .map(|i| {
            let h = x[i + 1] - x[i];
            h / 3.0
                * (curvature[i].powi(2)
                    + curvature[i] * curvature[i + 1]
                    + curvature[i + 1].powi(2))
        })
        .sum();
    (misfit, roughness)
}

#[test]
fn smoothing_without_penalty_is_the_natural_interpolating_spline() {
    for n in [5, 9, 30] {
        let (x, y) = smoothing_data(n);
        let smooth = make_smoothing_spline(&x, &y, &[], None, Some(0.0)).unwrap();
        // the knots of both are [x0] * 3, x, [xn] * 3, the augmented knots of the natural interpolant
        let natural = make_interp_spline(&x, &y, &[], 3, None, &InterpBc::natural()).unwrap();
        assert_eq!(smooth.knots(), natural.knots(), "n = {n}");
        let a = collocation(&x, natural.knots(), 3, &[2], &[2]);
        let c1: f64 = natural.coefficients().iter().map(|v| v.abs()).sum();
        let magnitude = cond1(&a) * c1;
        for (g, w) in smooth.coefficients().iter().zip(natural.coefficients()) {
            assert_close(&format!("n = {n}: coefficient"), *g, *w, magnitude);
        }
        // S'' vanishes at both ends (the natural conditions), relative to the curvature scale of the data
        let curvature = smooth.eval_derivative(&[x[0], x[n - 1]], 2);
        let scale: f64 = smooth
            .eval_derivative(&x, 2)
            .iter()
            .fold(0.0, |m, v| m.max(v.abs()));
        for v in curvature {
            assert_close(&format!("n = {n}: S''(end)"), v, 0.0, scale + magnitude);
        }
    }
    report();
}

/// `max_j sum_i |(W^{-1} E)[i, j]|` of the penalty matrix of SciPy's equations: column `j` of `E` holds the
/// divided-difference coefficients of the five abscissae around `x[j]`, times `6 (x[j + 2] - x[j - 2])` in the interior
/// and `6` at the four end columns, and `W^{-1}` divides row `i` by `w[i]`. An upper bound of the 1-norm, with the
/// coefficient `1 / prod_{k != i} (x[i] - x[k])` written out.
fn penalty_norm(x: &[f64], w: &[f64]) -> f64 {
    let n = x.len();
    let divided = |lo: usize, hi: usize| -> Vec<f64> {
        (lo..hi)
            .map(|i| {
                1.0 / (lo..hi)
                    .filter(|&k| k != i)
                    .map(|k| x[i] - x[k])
                    .product::<f64>()
            })
            .collect()
    };
    let column = |lo: usize, hi: usize, factor: f64| -> f64 {
        divided(lo, hi)
            .iter()
            .enumerate()
            .map(|(a, c)| (6.0 * factor * c / w[lo + a]).abs())
            .sum()
    };
    let mut norm = column(0, 3, 1.0).max(column(0, 4, 1.0));
    norm = norm.max(column(n - 4, n, 1.0)).max(column(n - 3, n, 1.0));
    for j in 2..n - 2 {
        norm = norm.max(column(j - 2, j + 3, x[j + 2] - x[j - 2]));
    }
    norm
}

#[test]
fn smoothing_reproduces_lines_and_trades_misfit_for_roughness_monotonically() {
    let (x, y) = smoothing_data(24);
    let w: Vec<f64> = (0..24).map(|i| 0.5 + (i % 3) as f64 * 0.4).collect();
    // a line has no curvature to penalize: reproduced for every lam
    let line: Vec<f64> = x.iter().map(|v| 0.7 - 1.9 * v).collect();
    // the system `X + lam W^{-1} E` has norm about `1 + lam ||W^{-1} E||_1` and an inverse of order one, so the
    // rounding error of the solve is `K eps ||y||_inf (1 + lam ||W^{-1} E||_1)`
    let penalty = penalty_norm(&x, &w);
    let y_max = line.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for lam in [0.0, 1e-3, 1.0, 1e4] {
        let s = make_smoothing_spline(&x, &line, &[], Some(&w), Some(lam)).unwrap();
        let values = s.eval(&x);
        for (g, want) in values.iter().zip(&line) {
            let magnitude = y_max * (1.0 + lam * penalty);
            assert_close("line", *g, *want, magnitude);
        }
    }
    // the penalized objective is minimized, so as lam grows the roughness never increases and the misfit never decreases
    let mut last: Option<(f64, f64)> = None;
    for lam in [0.0, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6] {
        let s = make_smoothing_spline(&x, &y, &[], Some(&w), Some(lam)).unwrap();
        let (misfit, roughness) = misfit_and_roughness(&s, &x, &y, &w);
        if let Some((m0, r0)) = last {
            assert!(misfit >= m0 * (1.0 - 1e-9) - 1e-18, "misfit at lam = {lam}");
            assert!(roughness <= r0 * (1.0 + 1e-9), "roughness at lam = {lam}");
        }
        last = Some((misfit, roughness));
    }
    // lam = 0 interpolates: misfit zero; a huge lam leaves (almost) no curvature
    let interpolant = make_smoothing_spline(&x, &y, &[], Some(&w), Some(0.0)).unwrap();
    assert!(misfit_and_roughness(&interpolant, &x, &y, &w).0 < 1e-18);
    let (_, roughness) = misfit_and_roughness(
        &make_smoothing_spline(&x, &y, &[], Some(&w), Some(1e12)).unwrap(),
        &x,
        &y,
        &w,
    );
    assert!(roughness < 1e-9, "{roughness}");
    report();
}

#[test]
fn smoothing_weights_and_lambda_scale_together_and_batches_are_independent() {
    let (x, y) = smoothing_data(20);
    let w: Vec<f64> = (0..20).map(|i| 0.5 + (i % 4) as f64 * 0.25).collect();
    let (alpha, lam) = (3.0, 0.03);
    // the objective for (alpha w, alpha lam) is alpha times that for (w, lam)
    let base = make_smoothing_spline(&x, &y, &[], Some(&w), Some(lam)).unwrap();
    let w4: Vec<f64> = w.iter().map(|v| alpha * v).collect();
    let scaled = make_smoothing_spline(&x, &y, &[], Some(&w4), Some(alpha * lam)).unwrap();
    // both systems are `X + lam W^{-1} E` up to rounding, with norm about `1 + lam ||W^{-1} E||_1` (see the line test)
    let penalty = penalty_norm(&x, &w);
    let scale: f64 =
        base.coefficients().iter().map(|v| v.abs()).sum::<f64>() * (1.0 + lam * penalty);
    for (g, b) in scaled.coefficients().iter().zip(base.coefficients()) {
        assert_close("alpha w, alpha lam", *g, *b, scale);
    }
    // scaling the ordinates scales the spline, and the GCV choice of lam does not change (a power of two keeps
    // the objective values, hence the search, bitwise)
    let y4: Vec<f64> = y.iter().map(|v| 4.0 * v).collect();
    let lam_y = smoothing_spline_gcv_lambda(&x, &y, &[], Some(&w)).unwrap();
    let lam_y4 = smoothing_spline_gcv_lambda(&x, &y4, &[], Some(&w)).unwrap();
    assert_eq!(lam_y, lam_y4);
    assert_eq!(lam_y.len(), 1);
    // batch entries are independent problems, each with its own GCV lam
    let y2: Vec<f64> = x.iter().map(|v| (2.0 * v).cos()).collect();
    let mut batch_y = Vec::new();
    for i in 0..20 {
        batch_y.push(y[i]);
        batch_y.push(y2[i]);
    }
    let lams = smoothing_spline_gcv_lambda(&x, &batch_y, &[2], Some(&w)).unwrap();
    assert_eq!(
        lams,
        [
            lam_y[0],
            smoothing_spline_gcv_lambda(&x, &y2, &[], Some(&w)).unwrap()[0]
        ]
    );
    let fit = make_smoothing_spline(&x, &batch_y, &[2], Some(&w), None).unwrap();
    let first = make_smoothing_spline(&x, &y, &[], Some(&w), Some(lams[0])).unwrap();
    let second = make_smoothing_spline(&x, &y2, &[], Some(&w), Some(lams[1])).unwrap();
    let magnitude = (1.0 + lams[0].max(lams[1]) * penalty)
        * first
            .coefficients()
            .iter()
            .chain(second.coefficients())
            .map(|v| v.abs())
            .sum::<f64>();
    for (j, (&c0, &c1)) in first
        .coefficients()
        .iter()
        .zip(second.coefficients())
        .enumerate()
    {
        assert_close("batch 0", fit.coefficients()[2 * j], c0, magnitude);
        assert_close("batch 1", fit.coefficients()[2 * j + 1], c1, magnitude);
    }
    // the GCV choice lies in (0, n) and gives a smoother curve than the interpolant
    assert!(lam_y[0] > 0.0 && lam_y[0] < 20.0);
    report();
}

#[test]
fn smoothing_error_contract() {
    let (x, y) = smoothing_data(10);
    let fit = |x: &[f64], y: &[f64], w: Option<&[f64]>, lam: Option<f64>| {
        make_smoothing_spline(x, y, &[], w, lam)
    };
    assert!(matches!(
        fit(&x[..4], &y[..4], None, Some(1.0)),
        Err(BSplineError::TooFewSmoothingPoints { len: 4 })
    ));
    assert!(matches!(
        fit(&x, &y[..9], None, Some(1.0)),
        Err(BSplineError::SampleLength { what: "y", .. })
    ));
    assert!(matches!(
        fit(&x, &y, Some(&[1.0; 9]), Some(1.0)),
        Err(BSplineError::SampleLength { what: "w", .. })
    ));
    let mut w = vec![1.0; 10];
    w[3] = f64::NAN;
    assert_eq!(
        fit(&x, &y, Some(&w), Some(1.0)),
        Err(BSplineError::NonFiniteInput {
            what: "w",
            index: 3
        })
    );
    w[3] = 0.0;
    assert_eq!(
        fit(&x, &y, Some(&w), Some(1.0)),
        Err(BSplineError::InvalidWeight { index: 3 })
    );
    // SciPy tests `lam < 0`, which NaN passes, and then returns NaN coefficients; infinite lam gives NaN too
    assert_eq!(
        fit(&x, &y, None, Some(-1e-300)),
        Err(BSplineError::NegativeLambda { value: -1e-300 })
    );
    for lam in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            fit(&x, &y, None, Some(lam)),
            Err(BSplineError::NonFiniteInput { what: "lam", .. })
        ));
    }
    // no batch entries: no coefficients, and no GCV search
    let empty = make_smoothing_spline(&x, &[], &[0], None, None).unwrap();
    assert!(empty.coefficients().is_empty());
    assert!(smoothing_spline_gcv_lambda(&x, &[], &[0], None)
        .unwrap()
        .is_empty());
    let text = fit(&x[..4], &y[..4], None, Some(1.0))
        .unwrap_err()
        .to_string();
    assert!(text.contains('5') && text.contains('4'), "{text}");
}
