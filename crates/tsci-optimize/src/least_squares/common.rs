//! Shared numerical helpers for the trust-region reflective and dogbox
//! nonlinear least-squares solvers.
//!
//! Provenance: translated from SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_lsq/common.py` and `scipy/optimize/_lsq/least_squares.py`
//! (`IMPLEMENTED_LOSSES`, `construct_loss_function`). Matrix products and
//! decompositions use `colmat`; the small vector expressions follow the
//! upstream formulas directly.

use colmat::linalg::matmul::matmul;
use colmat::mat::{MatMut, MatRef};
use colmat::{Accum, Par};

use super::{LeastSquaresStatus, Loss};

pub(super) const EPS: f64 = f64::EPSILON;

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn norm2(x: &[f64]) -> f64 {
    let mut scale = 0.0;
    let mut sum = 1.0;
    for value in x {
        let a = value.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a == 0.0 {
            continue;
        }
        if a.is_infinite() {
            scale = f64::INFINITY;
            continue;
        }
        if scale < a {
            let r = scale / a;
            sum = 1.0 + sum * r * r;
            scale = a;
        } else if scale.is_finite() {
            let r = a / scale;
            sum += r * r;
        }
    }
    scale * sum.sqrt()
}

pub(super) fn norm_inf(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |max, value| {
        let absolute = value.abs();
        if max.is_nan() || absolute.is_nan() {
            f64::NAN
        } else {
            max.max(absolute)
        }
    })
}

pub(super) fn matref_vecmul(a: MatRef<'_, f64>, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.nrows()];
    matmul(
        MatMut::from_column_major_slice_mut(&mut out, a.nrows(), 1),
        Accum::Replace,
        a,
        MatRef::from_column_major_slice(x, x.len(), 1),
        1.0,
        Par::Seq,
    );
    out
}

pub(super) fn matvec(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    matref_vecmul(MatRef::from_column_major_slice(a, rows, cols), x)
}

pub(super) fn compute_grad(jac: &[f64], f: &[f64], m: usize, n: usize) -> Vec<f64> {
    matref_vecmul(MatRef::from_column_major_slice(jac, m, n).transpose(), f)
}

pub(super) fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter()
        .zip(lb)
        .zip(ub)
        .all(|((&xi, &lo), &hi)| xi >= lo && xi <= hi)
}

pub(super) fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i8>) {
    let n = x.len();
    let mut steps = vec![f64::INFINITY; n];
    for i in 0..n {
        if s[i] != 0.0 {
            let lower = (lb[i] - x[i]) / s[i];
            let upper = (ub[i] - x[i]) / s[i];
            steps[i] = if lower.is_nan() || upper.is_nan() {
                f64::NAN
            } else if lower > upper {
                lower
            } else {
                upper
            };
        }
    }
    let mut min_step = f64::INFINITY;
    for &value in &steps {
        if min_step.is_nan() || value.is_nan() {
            min_step = f64::NAN;
        } else if value < min_step {
            min_step = value;
        }
    }
    let mut hits = vec![0_i8; n];
    for i in 0..n {
        if steps[i] == min_step {
            hits[i] = if s[i] > 0.0 {
                1
            } else if s[i] < 0.0 {
                -1
            } else {
                0
            };
        }
    }
    (min_step, hits)
}

pub(super) fn find_active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64) -> Vec<i8> {
    let n = x.len();
    let mut active = vec![0_i8; n];
    if rtol == 0.0 {
        for i in 0..n {
            if x[i] <= lb[i] {
                active[i] = -1;
            }
            if x[i] >= ub[i] {
                active[i] = 1;
            }
        }
        return active;
    }
    for i in 0..n {
        let lower_dist = x[i] - lb[i];
        let upper_dist = ub[i] - x[i];
        let lower_threshold = rtol * lb[i].abs().max(1.0);
        let upper_threshold = rtol * ub[i].abs().max(1.0);
        let lower_active = lb[i].is_finite() && lower_dist <= upper_dist.min(lower_threshold);
        if lower_active {
            active[i] = -1;
        }
        let upper_active = ub[i].is_finite() && upper_dist <= lower_dist.min(upper_threshold);
        if upper_active {
            active[i] = 1;
        }
    }
    active
}

pub(super) fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let n = x.len();
    let mut x_new = x.to_vec();
    let active = find_active_constraints(x, lb, ub, rstep);
    for i in 0..n {
        if active[i] == -1 {
            x_new[i] = if rstep == 0.0 {
                f64::next_up(lb[i])
            } else {
                lb[i] + rstep * lb[i].abs().max(1.0)
            };
        } else if active[i] == 1 {
            x_new[i] = if rstep == 0.0 {
                f64::next_down(ub[i])
            } else {
                ub[i] - rstep * ub[i].abs().max(1.0)
            };
        }
        if x_new[i] < lb[i] || x_new[i] > ub[i] {
            x_new[i] = lb[i].midpoint(ub[i]);
        }
    }
    x_new
}

pub(super) fn cl_scaling_vector(
    x: &[f64],
    g: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut v = vec![1.0; n];
    let mut dv = vec![0.0; n];
    for i in 0..n {
        if g[i] < 0.0 && ub[i].is_finite() {
            v[i] = ub[i] - x[i];
            dv[i] = -1.0;
        }
        if g[i] > 0.0 && lb[i].is_finite() {
            v[i] = x[i] - lb[i];
            dv[i] = 1.0;
        }
    }
    (v, dv)
}

pub(super) fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> Option<(f64, f64)> {
    let a = dot(s, s);
    if a == 0.0 {
        return None;
    }
    let b = dot(x, s);
    let c = dot(x, x) - delta * delta;
    if c > 0.0 {
        return None;
    }
    let discriminant = b * b - a * c;
    if discriminant < 0.0 || discriminant.is_nan() {
        return None;
    }
    let d = discriminant.sqrt();
    let q = -(b + d.copysign(b));
    let t1 = q / a;
    let t2 = c / q;
    if t1 < t2 {
        Some((t1, t2))
    } else {
        Some((t2, t1))
    }
}

fn phi_and_derivative(alpha: f64, suf: &[f64], s: &[f64], delta: f64) -> (f64, f64) {
    let mut sum_sq = 0.0;
    let mut sum_cube = 0.0;
    for (suf_i, s_i) in suf.iter().zip(s) {
        let denom = s_i * s_i + alpha;
        let term = suf_i / denom;
        sum_sq += term * term;
        sum_cube += suf_i * suf_i / (denom * denom * denom);
    }
    let p_norm = sum_sq.sqrt();
    let phi = p_norm - delta;
    let phi_prime = -sum_cube / p_norm;
    (phi, phi_prime)
}

pub(super) fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    v: MatRef<'_, f64>,
    delta: f64,
    initial_alpha: f64,
) -> (Vec<f64>, f64) {
    let suf: Vec<f64> = s.iter().zip(uf).map(|(s_i, u_i)| s_i * u_i).collect();
    let full_rank = if m >= n {
        let threshold = EPS * (m as f64) * s[0];
        s[n - 1] > threshold
    } else {
        false
    };

    if full_rank {
        let coeff: Vec<f64> = uf.iter().zip(s).map(|(u, s_i)| u / s_i).collect();
        let mut p = matref_vecmul(v, &coeff);
        for value in &mut p {
            *value = -*value;
        }
        if norm2(&p) <= delta {
            return (p, 0.0);
        }
    }

    let mut alpha_upper = norm2(&suf) / delta;
    let mut alpha_lower;
    if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0, &suf, s, delta);
        alpha_lower = -phi / phi_prime;
    } else {
        alpha_lower = 0.0;
    }

    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt())
    } else {
        initial_alpha
    };

    for _ in 0..10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt());
        }
        let (phi, phi_prime) = phi_and_derivative(alpha, &suf, s, delta);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / phi_prime;
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < 0.01 * delta {
            break;
        }
    }

    let coeff: Vec<f64> = suf
        .iter()
        .zip(s)
        .map(|(suf_i, s_i)| suf_i / (s_i * s_i + alpha))
        .collect();
    let mut p = matref_vecmul(v, &coeff);
    let p_norm = norm2(&p);
    let scale = delta / p_norm;
    for value in &mut p {
        *value = -*value * scale;
    }
    (p, alpha)
}

pub(super) fn build_quadratic_1d(
    jac: &[f64],
    m: usize,
    n: usize,
    g: &[f64],
    s: &[f64],
    diag: Option<&[f64]>,
    s0: Option<&[f64]>,
) -> (f64, f64, Option<f64>) {
    let v = matvec(jac, m, n, s);
    let mut a = dot(&v, &v);
    if let Some(diag) = diag {
        let sd: Vec<f64> = s.iter().zip(diag).map(|(si, di)| si * di).collect();
        a += dot(&sd, s);
    }
    a *= 0.5;
    let mut b = dot(g, s);
    if let Some(s0) = s0 {
        let u = matvec(jac, m, n, s0);
        b += dot(&u, &v);
        let mut c = 0.5 * dot(&u, &u) + dot(g, s0);
        if let Some(diag) = diag {
            let s0d: Vec<f64> = s0.iter().zip(diag).map(|(x, d)| x * d).collect();
            b += dot(&s0d, s);
            c += 0.5 * dot(&s0d, s0);
        }
        (a, b, Some(c))
    } else {
        (a, b, None)
    }
}

pub(super) fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut points = vec![lb, ub];
    if a != 0.0 {
        let extremum = -0.5 * b / a;
        if lb < extremum && extremum < ub {
            points.push(extremum);
        }
    }
    let mut best_t = points[0];
    let mut best_y = best_t * (a * best_t + b) + c;
    for &t in &points[1..] {
        let y = t * (a * t + b) + c;
        if y < best_y {
            best_y = y;
            best_t = t;
        }
    }
    (best_t, best_y)
}

pub(super) fn evaluate_quadratic(
    jac: &[f64],
    m: usize,
    n: usize,
    g: &[f64],
    s: &[f64],
    diag: Option<&[f64]>,
) -> f64 {
    let js = matvec(jac, m, n, s);
    let mut q = dot(&js, &js);
    if let Some(diag) = diag {
        let sd: Vec<f64> = s.iter().zip(diag).map(|(si, di)| si * di).collect();
        q += dot(&sd, s);
    }
    0.5 * q + dot(s, g)
}

pub(super) fn compute_jac_scale(
    jac: &[f64],
    m: usize,
    n: usize,
    old_scale_inv: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let mut scale_inv = vec![0.0; n];
    for j in 0..n {
        scale_inv[j] = norm2(&jac[j * m..(j + 1) * m]);
    }
    match old_scale_inv {
        None => {
            for value in &mut scale_inv {
                if *value == 0.0 {
                    *value = 1.0;
                }
            }
        }
        Some(old) => {
            for (value, old_value) in scale_inv.iter_mut().zip(old) {
                *value = value.max(*old_value);
            }
        }
    }
    let scale: Vec<f64> = scale_inv.iter().map(|value| 1.0 / value).collect();
    (scale, scale_inv)
}

pub(super) fn check_termination(
    df: f64,
    f: f64,
    dx_norm: f64,
    x_norm: f64,
    ratio: f64,
    ftol: f64,
    xtol: f64,
) -> Option<LeastSquaresStatus> {
    let ftol_satisfied = df < ftol * f && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    match (ftol_satisfied, xtol_satisfied) {
        (true, true) => Some(LeastSquaresStatus::FtolAndXtol),
        (true, false) => Some(LeastSquaresStatus::Ftol),
        (false, true) => Some(LeastSquaresStatus::Xtol),
        (false, false) => None,
    }
}

pub(super) fn update_tr_radius(
    delta: f64,
    actual_reduction: f64,
    predicted_reduction: f64,
    step_norm: f64,
    bound_hit: bool,
) -> (f64, f64) {
    let ratio = if predicted_reduction > 0.0 {
        actual_reduction / predicted_reduction
    } else if predicted_reduction == 0.0 && actual_reduction == 0.0 {
        1.0
    } else {
        0.0
    };
    let mut new_delta = delta;
    if ratio < 0.25 {
        new_delta = 0.25 * step_norm;
    } else if ratio > 0.75 && bound_hit {
        new_delta *= 2.0;
    }
    (new_delta, ratio)
}

/// Returns `(per-residual cost, rho1, curvature)` for the robust loss.
///
/// `rho1 = rho'(z)` and `curvature = rho1 + 2 * rho''(z) * u^2` are formed
/// directly from `u = |f| / f_scale` so that extreme scales do not overflow
/// `f_scale^2` or cancel `0 * inf`.
fn loss_terms(loss: Loss, f: f64, f_scale: f64) -> (f64, f64, f64) {
    let u = (f / f_scale).abs();
    match loss {
        Loss::Linear => (0.5 * f * f, 1.0, 1.0),
        Loss::Huber => {
            if u <= 1.0 {
                (0.5 * f * f, 1.0, 1.0)
            } else {
                let cost = f_scale * (f.abs() - 0.5 * f_scale);
                let rho1 = 1.0 / u;
                (cost, rho1, 0.0)
            }
        }
        Loss::SoftL1 => {
            let s = 1.0_f64.hypot(u);
            let cost = if u.is_infinite() {
                f_scale * f.abs()
            } else {
                f.abs() * (f.abs() / (s + 1.0))
            };
            let rho1 = if s.is_infinite() { 0.0 } else { 1.0 / s };
            let curvature = if s.is_infinite() {
                0.0
            } else {
                (1.0 / s) / (s * s)
            };
            (cost, rho1, curvature)
        }
        Loss::Cauchy => {
            let s = 1.0_f64.hypot(u);
            let cost = if u <= 1.0 {
                let z = u * u;
                if z == 0.0 {
                    0.5 * f * f
                } else {
                    0.5 * f * f * (z.ln_1p() / z)
                }
            } else {
                let ln_s = s.ln();
                (f_scale * ln_s) * f_scale
            };
            let rho1 = (1.0 / s) / s;
            let curvature = if u <= 1.0 {
                let u2 = u * u;
                rho1 * (1.0 - u2) / (1.0 + u2)
            } else {
                let inv = 1.0 / u;
                let inv2 = inv * inv;
                rho1 * (inv2 - 1.0) / (1.0 + inv2)
            };
            (cost, rho1, curvature)
        }
        Loss::Arctan => {
            let z = u * u;
            let cost = if u <= 1.0 {
                if z == 0.0 {
                    0.5 * f * f
                } else {
                    0.5 * f * f * (z.atan() / z)
                }
            } else {
                let atan_value = if z.is_finite() {
                    z.atan()
                } else {
                    std::f64::consts::FRAC_PI_2
                };
                0.5 * (f_scale * atan_value) * f_scale
            };
            let (rho1, curvature) = if u <= 1.0 {
                let u4 = z * z;
                (
                    1.0 / (1.0 + u4),
                    (1.0 - 3.0 * u4) / ((1.0 + u4) * (1.0 + u4)),
                )
            } else {
                let inv = 1.0 / u;
                let inv2 = inv * inv;
                let inv4 = inv2 * inv2;
                (
                    inv4 / (1.0 + inv4),
                    inv4 * (inv4 - 3.0) / ((1.0 + inv4) * (1.0 + inv4)),
                )
            };
            (cost, rho1, curvature)
        }
    }
}

pub(super) fn loss_cost(loss: Loss, f: &[f64], f_scale: f64) -> f64 {
    if loss == Loss::Linear {
        return 0.5 * dot(f, f);
    }
    f.iter()
        .map(|&value| loss_terms(loss, value, f_scale).0)
        .sum()
}

pub(super) fn scale_for_robust_loss(
    loss: Loss,
    jac: &mut [f64],
    f: &mut [f64],
    m: usize,
    n: usize,
    f_scale: f64,
) {
    if loss == Loss::Linear {
        return;
    }
    let mut j_scale = vec![0.0; m];
    for i in 0..m {
        let raw = f[i];
        let (_, rho1, curvature) = loss_terms(loss, raw, f_scale);
        let curvature = if curvature < EPS { EPS } else { curvature };
        let sqrt_curvature = curvature.sqrt();
        j_scale[i] = sqrt_curvature;
        f[i] = raw * rho1 / sqrt_curvature;
    }
    for j in 0..n {
        let column = &mut jac[j * m..(j + 1) * m];
        for (value, &scale) in column.iter_mut().zip(&j_scale) {
            *value *= scale;
        }
    }
}

pub(super) fn resolve_scale(
    x_scale: &super::XScale,
    jac: &[f64],
    m: usize,
    n: usize,
) -> (Vec<f64>, Vec<f64>, bool) {
    match x_scale {
        super::XScale::Default => (vec![1.0; n], vec![1.0; n], false),
        super::XScale::Jacobian => {
            let (scale, scale_inv) = compute_jac_scale(jac, m, n, None);
            (scale, scale_inv, true)
        }
        super::XScale::Fixed(scale) => {
            let scale_inv = scale.iter().map(|value| 1.0 / value).collect();
            (scale.clone(), scale_inv, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arctan_loss_curvature_matches_analytic_formula_across_u_one() {
        for &u in &[0.5_f64, 1.0, 1.0 + 1e-9, 2.0, 10.0] {
            let f_scale = 1.5;
            let f = u * f_scale;
            let (_, rho1, curvature) = loss_terms(Loss::Arctan, f, f_scale);
            let u4 = u.powi(4);
            let expected_rho1 = 1.0 / (1.0 + u4);
            let expected_curvature = (1.0 - 3.0 * u4) / ((1.0 + u4) * (1.0 + u4));
            assert!(
                (rho1 - expected_rho1).abs() <= 1e-14 * expected_rho1.abs().max(1.0),
                "u={u}: got rho1={rho1}, expected {expected_rho1}"
            );
            assert!(
                (curvature - expected_curvature).abs() <= 1e-14 * expected_curvature.abs().max(1.0),
                "u={u}: got curvature={curvature}, expected {expected_curvature}"
            );
        }
        let (_, rho1_huge, curvature_huge) = loss_terms(Loss::Arctan, 1e100, 1.0);
        assert!(rho1_huge.is_finite() && rho1_huge == 0.0);
        assert!(curvature_huge.is_finite() && curvature_huge == 0.0);
    }

    #[test]
    fn norm2_handles_multiple_infinities_and_propagates_nan() {
        assert_eq!(norm2(&[f64::INFINITY, f64::INFINITY]), f64::INFINITY);
        assert_eq!(norm2(&[f64::NEG_INFINITY, f64::INFINITY]), f64::INFINITY);
        assert!(norm2(&[f64::INFINITY, f64::NAN]).is_nan());
        assert!(norm2(&[f64::NAN, f64::INFINITY]).is_nan());
        assert!(norm2(&[1.0, f64::NAN]).is_nan());
        assert!((norm2(&[3e200, 4e200]) / 5e200 - 1.0).abs() < 4.0 * EPS);
        assert!((norm2(&[3e-200, 4e-200]) / 5e-200 - 1.0).abs() < 4.0 * EPS);
    }
}
