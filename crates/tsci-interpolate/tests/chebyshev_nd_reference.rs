//! `ChebyshevSeriesNd` against the reference data in `tests/data/chebyshev` (mpmath and NumPy, written by
//! `scripts/gen_interpolate_chebyshev_reference.py`). The tolerances are derived in that directory's README.

use std::collections::HashMap;

use tsci_interpolate::{c64, chebyshev_lobatto_points, ChebyshevSeriesNd, Scalar};

const EPS: f64 = f64::EPSILON;

struct Row(HashMap<String, String>);

impl Row {
    fn s(&self, key: &str) -> &str {
        &self.0[key]
    }
    fn vec(&self, key: &str) -> Vec<f64> {
        self.s(key).split(';').map(|v| v.parse().unwrap()).collect()
    }
    fn usize_vec(&self, key: &str) -> Vec<usize> {
        self.s(key).split(';').map(|v| v.parse().unwrap()).collect()
    }
    fn num(&self, key: &str) -> f64 {
        self.s(key).parse().unwrap()
    }
    fn complex(&self, key: &str) -> Vec<c64> {
        let (re, im) = (
            self.vec(&format!("{key}_re")),
            self.vec(&format!("{key}_im")),
        );
        assert_eq!(re.len(), im.len());
        re.into_iter()
            .zip(im)
            .map(|(r, i)| c64::new(r, i))
            .collect()
    }
}

fn rows(file: &str) -> Vec<Row> {
    let path = format!("{}/tests/data/chebyshev/{file}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    lines
        .map(|l| {
            let cells: Vec<&str> = l.split(',').collect();
            assert_eq!(cells.len(), header.len());
            Row(header
                .iter()
                .zip(cells)
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect())
        })
        .collect()
}

fn largest(v: &[c64]) -> f64 {
    v.iter().map(|v| v.norm()).fold(0.0, f64::max)
}

fn eval_case(id: &str, x: &[f64]) -> c64 {
    match id {
        "2d_separable_real" => c64::new(x[0].exp() * (2.0 * x[1]).cos(), 0.0),
        "2d_nonseparable_real" => c64::new(1.0 / (1.0 + x[0] * x[0] + 2.0 * x[1] * x[1]), 0.0),
        "2d_complex" => {
            let z = c64::new(2.0, 3.0) * x[0] + c64::new(-1.0, 4.0) * x[1];
            z.exp() / (2.5 + x[0] * x[1])
        }
        "3d_nonseparable_real" => c64::new(
            (2.0 * x[0] + x[1] * x[2]).sin() + (0.3 * x[0] - 0.5 * x[1] + 0.2 * x[2]).exp(),
            0.0,
        ),
        "2d_extreme_long_short" => {
            let u = x[0] / 1e300;
            let v = x[1] * 2.0_f64.powi(1000);
            c64::new((2.0 * u).cos() * v.exp() + (u + v).sin(), 0.0)
        }
        "2d_short_shifted" => {
            let u = (x[0] - 1.0) * 2.0_f64.powi(30);
            let v = 0.3 * (x[1] - 100.0);
            c64::new(u.exp() * v.cos(), 0.0)
        }
        "3d_complex_deg01" => c64::new(1.0, 2.0) * (3.0 + x[2]) * c64::new(x[1].cos(), x[1].sin()),
        _ => panic!("unknown ND reference case {id}"),
    }
}

struct NdCase {
    id: String,
    dtype: String,
    intervals: Vec<(f64, f64)>,
    degrees: Vec<usize>,
    grid_coef: Vec<c64>,
    tail_val: f64,
    tail_grad: Vec<f64>,
    points: Vec<Vec<f64>>,
    f: Vec<c64>,
    grad: Vec<c64>,
}

impl NdCase {
    fn new(row: &Row) -> Self {
        let a = row.vec("a");
        let b = row.vec("b");
        let degrees = row.usize_vec("degrees");
        let d = degrees.len();
        let flat_pts = row.vec("points");
        let points = flat_pts.chunks_exact(d).map(|c| c.to_vec()).collect();
        Self {
            id: row.s("id").into(),
            dtype: row.s("dtype").into(),
            intervals: a.into_iter().zip(b).collect(),
            degrees,
            grid_coef: row.complex("grid_coef"),
            tail_val: row.num("tail_val"),
            tail_grad: row.vec("tail_grad"),
            points,
            f: row.complex("f"),
            grad: row.complex("grad"),
        }
    }

    fn half(&self, axis: usize) -> f64 {
        let (a, b) = self.intervals[axis];
        b / 2.0 - a / 2.0
    }

    fn far(&self, axis: usize) -> f64 {
        let (a, b) = self.intervals[axis];
        a.abs().max(b.abs())
    }

    /// Sample and multi-axis DCT-I coefficient error bound (see `tests/data/chebyshev/README.md`).
    fn coefficient_error(&self) -> f64 {
        let d = self.intervals.len();
        let v = largest(&self.f);
        let mut dm_sum = 0.0;
        for ax in 0..d {
            let max_d = self
                .grad
                .iter()
                .skip(ax)
                .step_by(d)
                .map(|g| g.norm())
                .fold(0.0, f64::max);
            dm_sum += max_d * self.far(ax);
        }
        let mut err = EPS * (2.0 * v + 5.0 * dm_sum);
        let mut v_cur = v;
        for &n in &self.degrees {
            err = (2.0 * ((n + 1) as f64).sqrt() + 2.0) * EPS * v_cur + 2.0 * err;
            v_cur *= 2.0;
        }
        err
    }

    fn sum_coef<F: Fn(&[usize]) -> f64>(&self, weight: F) -> f64 {
        let d = self.degrees.len();
        let shape: Vec<usize> = self.degrees.iter().map(|n| n + 1).collect();
        let mut idx = vec![0usize; d];
        let mut total = 0.0;
        for c in &self.grid_coef {
            total += c.norm() * weight(&idx);
            for ax in (0..d).rev() {
                idx[ax] += 1;
                if idx[ax] < shape[ax] {
                    break;
                }
                idx[ax] = 0;
            }
        }
        total
    }

    fn check_coefficients<T: Scalar>(&self, got: &[T]) -> Result<f64, String> {
        assert_eq!(got.len(), self.grid_coef.len());
        let bound = self.coefficient_error();
        let mut worst: f64 = 0.0;
        for (k, (g, w)) in got.iter().zip(&self.grid_coef).enumerate() {
            let err = (g.to_c64() - w).norm();
            worst = worst.max(err / bound);
            if err > bound {
                return Err(format!(
                    "{} c[{k}]: {g:?} vs {w}, {err:e} > {bound:e}",
                    self.id
                ));
            }
        }
        Ok(worst)
    }

    fn check_eval(&self, vals: &[c64], grads: &[c64]) -> Result<f64, String> {
        let d = self.degrees.len();
        assert_eq!(vals.len(), self.f.len());
        assert_eq!(grads.len(), self.grad.len());
        let c_err = self.coefficient_error();
        let root_prod: f64 = self
            .degrees
            .iter()
            .map(|&n| ((n + 1) as f64).sqrt())
            .product();
        let sum_abs = self.sum_coef(|_| 1.0);
        let axis_steps: f64 = self.degrees.iter().map(|&n| (n + 1) as f64).sum();
        let coord_val_err: f64 = (0..d)
            .map(|ax| {
                let move_t = 4.0 * EPS * (self.far(ax) / self.half(ax)).max(1.0);
                move_t * self.sum_coef(|idx| (idx[ax] * idx[ax]) as f64)
            })
            .sum();
        let val_bound = 2.0 * self.tail_val
            + 2.0 * root_prod * c_err
            + 4.0 * EPS * axis_steps * sum_abs
            + coord_val_err;

        let mut grad_bounds = Vec::with_capacity(d);
        for ax in 0..d {
            let h = self.half(ax);
            let n_ax = self.degrees[ax] as f64;
            let sum_k2 = self.sum_coef(|idx| (idx[ax] * idx[ax]) as f64);
            let sum_k4 = self.sum_coef(|idx| (idx[ax] as f64).powi(4) / 3.0);
            let move_t = 4.0 * EPS * (self.far(ax) / h).max(1.0);
            let other_coord_err: f64 = (0..d)
                .filter(|&j| j != ax)
                .map(|j| {
                    let m_j = 4.0 * EPS * (self.far(j) / self.half(j)).max(1.0);
                    m_j * self.sum_coef(|idx| ((idx[ax] * idx[j]) as f64).powi(2))
                })
                .sum();
            let gb = 2.0 * self.tail_grad[ax] / h
                + (2.0 * root_prod * n_ax.powi(2).max(1.0) * c_err
                    + 4.0 * EPS * axis_steps * sum_k2
                    + move_t * sum_k4
                    + other_coord_err)
                    / h;
            grad_bounds.push(gb);
        }

        let mut worst: f64 = 0.0;
        for i in 0..self.points.len() {
            let err = (vals[i] - self.f[i]).norm();
            worst = worst.max(err / val_bound);
            if err > val_bound {
                return Err(format!(
                    "{} val[{i}]: {} vs {}, {err:e} > {val_bound:e}",
                    self.id, vals[i], self.f[i]
                ));
            }
            for ax in 0..d {
                let g_got = grads[i * d + ax];
                let g_want = self.grad[i * d + ax];
                let g_err = (g_got - g_want).norm();
                worst = worst.max(g_err / grad_bounds[ax]);
                if g_err > grad_bounds[ax] {
                    return Err(format!(
                        "{} grad[{i}][{ax}]: {g_got} vs {g_want}, {g_err:e} > {:e}",
                        self.id, grad_bounds[ax]
                    ));
                }
            }
        }
        Ok(worst)
    }
}

fn nd_cases() -> Vec<NdCase> {
    rows("nd_functions.csv").iter().map(NdCase::new).collect()
}

fn check_nd_case<T: Scalar>(c: &NdCase, f: impl Fn(&[f64]) -> T) {
    let series = ChebyshevSeriesNd::interpolate(f, &c.intervals, &c.degrees).unwrap();
    let coef_ratio = c
        .check_coefficients(series.coefficients())
        .unwrap_or_else(|e| panic!("{e}"));
    let pts: Vec<&[f64]> = c.points.iter().map(|p| p.as_slice()).collect();
    let (vals, grads) = series.eval_with_gradient(&pts).unwrap();
    assert_eq!(series.eval(&pts).unwrap(), vals);
    let vals_c: Vec<c64> = vals.into_iter().map(|v| v.to_c64()).collect();
    let grads_c: Vec<c64> = grads.into_iter().map(|v| v.to_c64()).collect();
    let eval_ratio = c
        .check_eval(&vals_c, &grads_c)
        .unwrap_or_else(|e| panic!("{e}"));
    println!(
        "{:24} coef {coef_ratio:.3}, eval+grad {eval_ratio:.3} of bound",
        c.id
    );
}

#[test]
fn nd_functions_agree_with_mpmath() {
    let cases = nd_cases();
    assert_eq!(cases.len(), 7);
    for c in &cases {
        if c.dtype == "real" {
            check_nd_case(c, |x| eval_case(&c.id, x).re);
        }
        check_nd_case(c, |x| eval_case(&c.id, x));
    }
}

#[test]
fn nd_batch_agrees_with_mpmath() {
    // Combine 2d_separable_real and 2d_nonseparable_real on common box [-1, 1] x [0.5, 1.0]
    // using from_values / interpolate_batch with shape [2] and verify component() and eval_with_gradient layout [point, batch..., d]
    let cases = nd_cases();
    let c0 = &cases[0];
    let c1 = &cases[1];
    let intervals = [(-1.0, 1.0), (0.5, 1.0)];
    let degrees = [14, 16];
    let batch = ChebyshevSeriesNd::interpolate_batch(
        |x, out: &mut [c64]| {
            out[0] = eval_case(&c0.id, x);
            out[1] = eval_case(&c1.id, x);
        },
        &intervals,
        &degrees,
        &[2],
    )
    .unwrap();
    assert_eq!(batch.batch_shape(), &[2]);
    let s0 = batch.component(0).unwrap();
    let s1 = batch.component(1).unwrap();
    let pts = [&[-0.4, 0.7][..], &[0.3, 0.9][..], &[1.0, 0.5][..]];
    let (bv, bg) = batch.eval_with_gradient(&pts).unwrap();
    let (v0, g0) = s0.eval_with_gradient(&pts).unwrap();
    let (v1, g1) = s1.eval_with_gradient(&pts).unwrap();
    assert_eq!(bv.len(), pts.len() * 2);
    assert_eq!(bg.len(), pts.len() * 2 * 2);
    for p in 0..pts.len() {
        assert_eq!(bv[p * 2], v0[p]);
        assert_eq!(bv[p * 2 + 1], v1[p]);
        assert_eq!(&bg[(p * 2) * 2..(p * 2 + 1) * 2], &g0[p * 2..(p + 1) * 2]);
        assert_eq!(
            &bg[(p * 2 + 1) * 2..(p * 2 + 2) * 2],
            &g1[p * 2..(p + 1) * 2]
        );
    }
    // Check component 0 against analytic values of 2d_separable_real
    for (p, &pt) in pts.iter().enumerate() {
        let want_v = eval_case(&c0.id, pt);
        assert!((v0[p] - want_v).norm() < 1e-12);
        let want_g0 = c64::new(pt[0].exp() * (2.0 * pt[1]).cos(), 0.0);
        let want_g1 = c64::new(-2.0 * pt[0].exp() * (2.0 * pt[1]).sin(), 0.0);
        assert!((g0[p * 2] - want_g0).norm() < 1e-10);
        assert!((g0[p * 2 + 1] - want_g1).norm() < 1e-10);
    }
}

#[test]
fn nd_numpy_parity() {
    let rows = rows("nd_numpy.csv");
    assert_eq!(rows.len(), 3);
    for row in &rows {
        let id = row.s("id");
        let ndim: usize = row.s("ndim").parse().unwrap();
        let intervals: Vec<(f64, f64)> = row.vec("a").into_iter().zip(row.vec("b")).collect();
        let degrees = row.usize_vec("degrees");
        let coef = row.vec("coef");
        let flat_pts = row.vec("points");
        let pts: Vec<&[f64]> = flat_pts.chunks_exact(ndim).collect();
        let want_val = row.vec("val");
        let want_grad = row.vec("grad");

        let s = ChebyshevSeriesNd::from_coefficients(&intervals, &coef, &degrees, &[]).unwrap();
        let (got_val, got_grad) = s.eval_with_gradient(&pts).unwrap();
        let scale = coef.iter().map(|c| c.abs()).sum::<f64>();
        let val_tol = 64.0 * EPS * scale;
        for (i, (g, w)) in got_val.iter().zip(&want_val).enumerate() {
            assert!(
                (g - w).abs() <= val_tol,
                "{id} val[{i}]: {g} vs {w}, err {:e} > {val_tol:e}",
                (g - w).abs()
            );
        }
        for (ax, &(a, b)) in intervals.iter().enumerate() {
            let half = (b - a) * 0.5;
            let n_ax = degrees[ax].max(1) as f64;
            let grad_tol = 128.0 * EPS * n_ax * n_ax * scale / half;
            for p in 0..pts.len() {
                let g = got_grad[p * ndim + ax];
                let w = want_grad[p * ndim + ax];
                assert!(
                    (g - w).abs() <= grad_tol,
                    "{id} grad[{p}][{ax}]: {g} vs {w}, err {:e} > {grad_tol:e}",
                    (g - w).abs()
                );
            }
        }
    }
}

/// Negative controls from #309: two axes exchanged, wrong end-point weight on one axis,
/// gradient without factor 2 / (b_i - a_i), and gradient components in the wrong order.
#[test]
fn wrong_nd_results_are_rejected() {
    let cases = nd_cases();
    let c = &cases[0]; // 2d_separable_real on [-1, 1] x [0.5, 2.5]
    let pts: Vec<&[f64]> = c.points.iter().map(|p| p.as_slice()).collect();
    let good = ChebyshevSeriesNd::interpolate(|x| eval_case(&c.id, x).re, &c.intervals, &c.degrees)
        .unwrap();
    let (good_v, good_g) = good.eval_with_gradient(&pts).unwrap();
    let good_vc: Vec<c64> = good_v.iter().map(|&v| c64::new(v, 0.0)).collect();
    let good_gc: Vec<c64> = good_g.iter().map(|&v| c64::new(v, 0.0)).collect();
    assert!(c.check_eval(&good_vc, &good_gc).is_ok());

    // 1. Two axes exchanged (evaluate with swapped coordinates / intervals)
    let swapped_pts: Vec<[f64; 2]> = c.points.iter().map(|p| [p[1], p[0]]).collect();
    let swapped_refs: Vec<&[f64]> = swapped_pts.iter().map(|p| p.as_slice()).collect();
    let swapped_s = ChebyshevSeriesNd::interpolate(
        |x| eval_case(&c.id, &[x[1], x[0]]).re,
        &[c.intervals[1], c.intervals[0]],
        &[c.degrees[1], c.degrees[0]],
    )
    .unwrap();
    assert!(c.check_coefficients(swapped_s.coefficients()).is_err());

    // 2. Wrong end-point weight on one axis (double value at j_0 = 0 on axis 0)
    let x0 = chebyshev_lobatto_points(c.intervals[0].0, c.intervals[0].1, c.degrees[0]).unwrap();
    let x1 = chebyshev_lobatto_points(c.intervals[1].0, c.intervals[1].1, c.degrees[1]).unwrap();
    let mut vals = Vec::with_capacity(x0.len() * x1.len());
    for (i, &u) in x0.iter().enumerate() {
        for &v in &x1 {
            let w = if i == 0 { 2.0 } else { 1.0 };
            vals.push(w * eval_case(&c.id, &[u, v]).re);
        }
    }
    let bad_weight = ChebyshevSeriesNd::from_values(&c.intervals, &vals, &c.degrees, &[]).unwrap();
    assert!(c.check_coefficients(bad_weight.coefficients()).is_err());

    // 3. Gradient without the factor 2 / (b_i - a_i) on axis 1 (interval [0.5, 2.5] has 2/(b-a) = 1.0; use 2d_nonseparable_real on [-1, 1.5] x [-0.5, 1.0])
    let c_nonunit = &cases[1];
    let s_nu = ChebyshevSeriesNd::interpolate(
        |x| eval_case(&c_nonunit.id, x).re,
        &c_nonunit.intervals,
        &c_nonunit.degrees,
    )
    .unwrap();
    let pts_nu: Vec<&[f64]> = c_nonunit.points.iter().map(|p| p.as_slice()).collect();
    let (v_nu, g_nu) = s_nu.eval_with_gradient(&pts_nu).unwrap();
    let v_nuc: Vec<c64> = v_nu.iter().map(|&v| c64::new(v, 0.0)).collect();
    let mut unscaled_g = Vec::with_capacity(g_nu.len());
    for chunk in g_nu.as_chunks::<2>().0 {
        let h0 = (c_nonunit.intervals[0].1 - c_nonunit.intervals[0].0) * 0.5;
        let h1 = (c_nonunit.intervals[1].1 - c_nonunit.intervals[1].0) * 0.5;
        unscaled_g.push(c64::new(chunk[0] * h0, 0.0));
        unscaled_g.push(c64::new(chunk[1] * h1, 0.0));
    }
    assert!(c_nonunit.check_eval(&v_nuc, &unscaled_g).is_err());

    // 4. Gradient components in the wrong order
    let mut flipped_g = good_gc.clone();
    for chunk in flipped_g.as_chunks_mut::<2>().0 {
        chunk.swap(0, 1);
    }
    assert!(c.check_eval(&good_vc, &flipped_g).is_err());
    // Also check swapped_refs stays used without warnings
    assert_eq!(swapped_refs.len(), pts.len());
}
