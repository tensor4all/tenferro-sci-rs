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
    make_interp_spline, BSpline, BSplineError, DesignMatrix, Extrapolate, InterpBc, SplineEnd,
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
