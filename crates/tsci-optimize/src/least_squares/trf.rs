//! Trust Region Reflective nonlinear least squares.
//!
//! Provenance: translated from SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_lsq/trf.py` (`trf`, `trf_bounds`, `trf_no_bounds`,
//! `select_step`) and its helpers in `scipy/optimize/_lsq/common.py`.
//! Dense singular value decompositions, products and solves go through
//! `colmat`.

use colmat::linalg::matmul::matmul;
use colmat::mat::{MatMut, MatRef};
use colmat::{Accum, Par};

use super::common::{
    build_quadratic_1d, check_termination, cl_scaling_vector, compute_grad, compute_jac_scale,
    evaluate_quadratic, in_bounds, intersect_trust_region, loss_cost, make_strictly_feasible,
    minimize_quadratic_1d, norm2, norm_inf, resolve_scale, scale_for_robust_loss,
    solve_lsq_trust_region, step_size_to_bound, update_tr_radius,
};
use super::{Error, Evaluator, LeastSquaresStatus, Report, SolverOptions};

pub(super) fn trf<F, J>(
    evaluator: &mut Evaluator<'_, F, J>,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    options: &SolverOptions<'_>,
) -> Result<(Report, Vec<f64>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    let unbounded = lb
        .iter()
        .zip(ub)
        .all(|(&lo, &hi)| lo == f64::NEG_INFINITY && hi == f64::INFINITY);
    if unbounded {
        trf_no_bounds(evaluator, x0, options)
    } else {
        trf_bounds(evaluator, x0, lb, ub, options)
    }
}

fn build_report<F, J>(
    evaluator: &Evaluator<'_, F, J>,
    x: Vec<f64>,
    fun: Vec<f64>,
    cost: f64,
    optimality: f64,
    status: LeastSquaresStatus,
    nfev: usize,
) -> Result<Report, Error> {
    if !cost.is_finite() || !optimality.is_finite() {
        return Err(Error::NonFiniteResult);
    }
    let njev = evaluator.njev;
    Ok(Report {
        x,
        fun,
        cost,
        optimality,
        status,
        nfev,
        njev: Some(njev),
        function_evaluations: evaluator.function_evaluations,
        jacobian_evaluations: njev,
    })
}

#[allow(clippy::too_many_arguments)] // the state of SciPy's `select_step`, kept as its signature for the port
fn select_step(
    x: &[f64],
    jac_h: &[f64],
    m: usize,
    n: usize,
    diag_h: &[f64],
    g_h: &[f64],
    mut p: Vec<f64>,
    mut p_h: Vec<f64>,
    d: &[f64],
    delta: f64,
    lb: &[f64],
    ub: &[f64],
    theta: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64), Error> {
    let x_plus_p: Vec<f64> = x.iter().zip(&p).map(|(&xi, &pi)| xi + pi).collect();
    if in_bounds(&x_plus_p, lb, ub) {
        let p_value = evaluate_quadratic(jac_h, m, n, g_h, &p_h, Some(diag_h));
        return Ok((p, p_h, -p_value));
    }

    let (p_stride, hits) = step_size_to_bound(x, &p, lb, ub);
    let mut r_h = p_h.clone();
    for (value, &hit) in r_h.iter_mut().zip(&hits) {
        if hit != 0 {
            *value = -*value;
        }
    }
    let mut r: Vec<f64> = d.iter().zip(&r_h).map(|(di, ri)| di * ri).collect();
    for value in &mut p {
        *value *= p_stride;
    }
    for value in &mut p_h {
        *value *= p_stride;
    }
    let x_on_bound: Vec<f64> = x.iter().zip(&p).map(|(&xi, &pi)| xi + pi).collect();
    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta).ok_or(Error::NumericalFailure)?;
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);

    let r_stride = to_bound.min(to_tr);
    let (r_stride_l, r_stride_u) = if r_stride > 0.0 {
        let lower = (1.0 - theta) * p_stride / r_stride;
        let upper = if r_stride == to_bound {
            theta * to_bound
        } else {
            to_tr
        };
        (lower, upper)
    } else {
        (0.0, -1.0)
    };

    let r_value = if r_stride_l <= r_stride_u {
        let (a, b, c) = build_quadratic_1d(jac_h, m, n, g_h, &r_h, Some(diag_h), Some(&p_h));
        let (stride, value) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c.unwrap_or(0.0));
        for (value_h, &p_h_i) in r_h.iter_mut().zip(&p_h) {
            *value_h = *value_h * stride + p_h_i;
        }
        r = d.iter().zip(&r_h).map(|(di, ri)| di * ri).collect();
        value
    } else {
        f64::INFINITY
    };

    for value in &mut p {
        *value *= theta;
    }
    for value in &mut p_h {
        *value *= theta;
    }
    let p_value = evaluate_quadratic(jac_h, m, n, g_h, &p_h, Some(diag_h));

    let mut ag_h: Vec<f64> = g_h.iter().map(|&value| -value).collect();
    let mut ag: Vec<f64> = d.iter().zip(&ag_h).map(|(di, ai)| di * ai).collect();
    let ag_h_norm = norm2(&ag_h);
    let to_tr = delta / ag_h_norm;
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride = if to_bound < to_tr {
        theta * to_bound
    } else {
        to_tr
    };
    let (a, b, _) = build_quadratic_1d(jac_h, m, n, g_h, &ag_h, Some(diag_h), None);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride, 0.0);
    for value in &mut ag_h {
        *value *= ag_stride;
    }
    for value in &mut ag {
        *value *= ag_stride;
    }

    if p_value < r_value && p_value < ag_value {
        Ok((p, p_h, -p_value))
    } else if r_value < p_value && r_value < ag_value {
        Ok((r, r_h, -r_value))
    } else {
        Ok((ag, ag_h, -ag_value))
    }
}

fn trf_bounds<F, J>(
    evaluator: &mut Evaluator<'_, F, J>,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    options: &SolverOptions<'_>,
) -> Result<(Report, Vec<f64>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    let mut x = x0.to_vec();
    let f_true_initial = evaluator.initial_residual(&x)?;
    let m = f_true_initial.len();
    let n = x.len();
    let mut jac = evaluator.jacobian(&x, &f_true_initial)?;
    let mut f_true = f_true_initial;
    let mut f = f_true.clone();
    let mut cost = loss_cost(options.loss, &f_true, options.f_scale);
    scale_for_robust_loss(options.loss, &mut jac, &mut f, m, n, options.f_scale);
    let mut g = compute_grad(&jac, &f, m, n);
    let (mut scale, mut scale_inv, jac_scale) = resolve_scale(options.x_scale, &jac, m, n);
    let (mut v, mut dv) = cl_scaling_vector(&x, &g, lb, ub);
    for i in 0..n {
        if dv[i] != 0.0 {
            v[i] *= scale_inv[i];
        }
    }
    let scaled_x: Vec<f64> = (0..n).map(|i| x0[i] * scale_inv[i] / v[i].sqrt()).collect();
    let mut delta = norm2(&scaled_x);
    if delta == 0.0 {
        delta = 1.0;
    }

    let mut alpha = 0.0;
    let mut nfev = 1usize;
    let mut termination_status: Option<LeastSquaresStatus> = None;
    let mut g_norm: f64;

    loop {
        let (v_loop, dv_loop) = cl_scaling_vector(&x, &g, lb, ub);
        v = v_loop;
        dv = dv_loop;
        let g_scaled: Vec<f64> = g.iter().zip(&v).map(|(gi, vi)| gi * vi).collect();
        g_norm = norm_inf(&g_scaled);
        if !g_norm.is_finite() {
            return Err(Error::NonFiniteResult);
        }
        if g_norm < options.gtol {
            termination_status = Some(LeastSquaresStatus::Gtol);
        }
        if termination_status.is_some() || nfev == options.max_nfev {
            break;
        }

        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= scale_inv[i];
            }
        }
        let d: Vec<f64> = (0..n).map(|i| v[i].sqrt() * scale[i]).collect();
        let diag_h: Vec<f64> = (0..n).map(|i| g[i] * dv[i] * scale[i]).collect();
        let g_h: Vec<f64> = (0..n).map(|i| d[i] * g[i]).collect();

        let mut j_h = vec![0.0; m * n];
        for col in 0..n {
            for row in 0..m {
                j_h[row + col * m] = jac[row + col * m] * d[col];
            }
        }
        let mut j_aug = vec![0.0; (m + n) * n];
        for col in 0..n {
            for row in 0..m {
                j_aug[row + col * (m + n)] = j_h[row + col * m];
            }
            j_aug[(m + col) + col * (m + n)] = diag_h[col].sqrt();
        }
        let mut f_aug = vec![0.0; m + n];
        f_aug[..m].copy_from_slice(&f);
        let svd = MatRef::from_column_major_slice(&j_aug, m + n, n)
            .thin_svd(Par::Seq)
            .map_err(|_| Error::SvdDidNotConverge)?;
        let s_col = svd.S().column_vector();
        let s_vec: Vec<f64> = (0..n).map(|i| s_col[i]).collect();
        let mut uf = vec![0.0; n];
        matmul(
            MatMut::from_column_major_slice_mut(&mut uf, n, 1),
            Accum::Replace,
            svd.U().transpose(),
            MatRef::from_column_major_slice(&f_aug, m + n, 1),
            1.0,
            Par::Seq,
        );

        let theta = 0.995_f64.max(1.0 - g_norm);
        let mut actual_reduction = -1.0;
        let mut last_trial: Option<(Vec<f64>, Vec<f64>, f64)> = None;
        while actual_reduction <= 0.0 && nfev < options.max_nfev {
            let (p_h, new_alpha) = solve_lsq_trust_region(n, m, &uf, &s_vec, svd.V(), delta, alpha);
            alpha = new_alpha;
            if !p_h.iter().all(|value| value.is_finite()) {
                nfev += 1;
                delta = 0.25 * norm2(&p_h);
                continue;
            }
            let p: Vec<f64> = (0..n).map(|i| d[i] * p_h[i]).collect();
            let p_h_norm = norm2(&p_h);
            let selected = select_step(
                &x, &j_h, m, n, &diag_h, &g_h, p, p_h, &d, delta, lb, ub, theta,
            );
            let (step, step_h, predicted_reduction) = match selected {
                Ok(values) => values,
                Err(Error::NumericalFailure) => {
                    nfev += 1;
                    delta = 0.25 * p_h_norm;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let x_plus: Vec<f64> = x.iter().zip(&step).map(|(&xi, &si)| xi + si).collect();
            let x_new = make_strictly_feasible(&x_plus, lb, ub, 0.0);
            let step_h_norm = norm2(&step_h);
            if !x_new.iter().all(|value| value.is_finite()) {
                nfev += 1;
                delta = 0.25 * step_h_norm;
                continue;
            }
            let f_new = evaluator.trial_residual(&x_new)?;
            nfev += 1;
            if !f_new.iter().all(|value| value.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            let cost_new = loss_cost(options.loss, &f_new, options.f_scale);
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );
            let step_norm = norm2(&step);
            termination_status = check_termination(
                actual_reduction,
                cost,
                step_norm,
                norm2(&x),
                ratio,
                options.ftol,
                options.xtol,
            );
            last_trial = Some((x_new, f_new, cost_new));
            if termination_status.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }

        if actual_reduction > 0.0
            && let Some((x_new, f_new, cost_new)) = last_trial
        {
            x = x_new;
            f_true = f_new.clone();
            cost = cost_new;
            jac = evaluator.jacobian(&x, &f_true)?;
            f = f_true.clone();
            scale_for_robust_loss(options.loss, &mut jac, &mut f, m, n, options.f_scale);
            g = compute_grad(&jac, &f, m, n);
            if jac_scale {
                let (new_scale, new_scale_inv) = compute_jac_scale(&jac, m, n, Some(&scale_inv));
                scale = new_scale;
                scale_inv = new_scale_inv;
            }
        }
    }

    let status = termination_status.unwrap_or(LeastSquaresStatus::MaxNfev);
    let report = build_report(evaluator, x, f_true, cost, g_norm, status, nfev)?;
    Ok((report, jac))
}

fn trf_no_bounds<F, J>(
    evaluator: &mut Evaluator<'_, F, J>,
    x0: &[f64],
    options: &SolverOptions<'_>,
) -> Result<(Report, Vec<f64>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    let mut x = x0.to_vec();
    let f_true_initial = evaluator.initial_residual(&x)?;
    let m = f_true_initial.len();
    let n = x.len();
    let mut jac = evaluator.jacobian(&x, &f_true_initial)?;
    let mut f_true = f_true_initial;
    let mut f = f_true.clone();
    let mut cost = loss_cost(options.loss, &f_true, options.f_scale);
    scale_for_robust_loss(options.loss, &mut jac, &mut f, m, n, options.f_scale);
    let mut g = compute_grad(&jac, &f, m, n);
    let (mut scale, mut scale_inv, jac_scale) = resolve_scale(options.x_scale, &jac, m, n);
    let scaled_x: Vec<f64> = x0
        .iter()
        .zip(&scale_inv)
        .map(|(&xi, &si)| xi * si)
        .collect();
    let mut delta = norm2(&scaled_x);
    if delta == 0.0 {
        delta = 1.0;
    }

    let mut alpha = 0.0;
    let mut nfev = 1usize;
    let mut termination_status: Option<LeastSquaresStatus> = None;
    let mut g_norm: f64;

    loop {
        g_norm = norm_inf(&g);
        if !g_norm.is_finite() {
            return Err(Error::NonFiniteResult);
        }
        if g_norm < options.gtol {
            termination_status = Some(LeastSquaresStatus::Gtol);
        }
        if termination_status.is_some() || nfev == options.max_nfev {
            break;
        }

        let d = scale.clone();
        let g_h: Vec<f64> = (0..n).map(|i| d[i] * g[i]).collect();
        let mut j_h = vec![0.0; m * n];
        for col in 0..n {
            for row in 0..m {
                j_h[row + col * m] = jac[row + col * m] * d[col];
            }
        }
        let svd = MatRef::from_column_major_slice(&j_h, m, n)
            .thin_svd(Par::Seq)
            .map_err(|_| Error::SvdDidNotConverge)?;
        let k = m.min(n);
        let s_col = svd.S().column_vector();
        let s_vec: Vec<f64> = (0..k).map(|i| s_col[i]).collect();
        let mut uf = vec![0.0; k];
        matmul(
            MatMut::from_column_major_slice_mut(&mut uf, k, 1),
            Accum::Replace,
            svd.U().transpose(),
            MatRef::from_column_major_slice(&f, m, 1),
            1.0,
            Par::Seq,
        );

        let mut actual_reduction = -1.0;
        let mut last_trial: Option<(Vec<f64>, Vec<f64>, f64)> = None;
        while actual_reduction <= 0.0 && nfev < options.max_nfev {
            let (step_h, new_alpha) =
                solve_lsq_trust_region(n, m, &uf, &s_vec, svd.V(), delta, alpha);
            alpha = new_alpha;
            let predicted_reduction = -evaluate_quadratic(&j_h, m, n, &g_h, &step_h, None);
            let step: Vec<f64> = (0..n).map(|i| d[i] * step_h[i]).collect();
            let x_new: Vec<f64> = x.iter().zip(&step).map(|(&xi, &si)| xi + si).collect();
            let step_h_norm = norm2(&step_h);
            if !x_new.iter().all(|value| value.is_finite()) {
                nfev += 1;
                delta = 0.25 * step_h_norm;
                continue;
            }
            let f_new = evaluator.trial_residual(&x_new)?;
            nfev += 1;
            if !f_new.iter().all(|value| value.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            let cost_new = loss_cost(options.loss, &f_new, options.f_scale);
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );
            let step_norm = norm2(&step);
            termination_status = check_termination(
                actual_reduction,
                cost,
                step_norm,
                norm2(&x),
                ratio,
                options.ftol,
                options.xtol,
            );
            last_trial = Some((x_new, f_new, cost_new));
            if termination_status.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }

        if actual_reduction > 0.0
            && let Some((x_new, f_new, cost_new)) = last_trial
        {
            x = x_new;
            f_true = f_new.clone();
            cost = cost_new;
            jac = evaluator.jacobian(&x, &f_true)?;
            f = f_true.clone();
            scale_for_robust_loss(options.loss, &mut jac, &mut f, m, n, options.f_scale);
            g = compute_grad(&jac, &f, m, n);
            if jac_scale {
                let (new_scale, new_scale_inv) = compute_jac_scale(&jac, m, n, Some(&scale_inv));
                scale = new_scale;
                scale_inv = new_scale_inv;
            }
        }
    }

    let status = termination_status.unwrap_or(LeastSquaresStatus::MaxNfev);
    let report = build_report(evaluator, x, f_true, cost, g_norm, status, nfev)?;
    Ok((report, jac))
}
