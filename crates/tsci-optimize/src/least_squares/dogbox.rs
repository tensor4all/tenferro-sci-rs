//! Dogleg algorithm with rectangular trust regions for bounded nonlinear least
//! squares.
//!
//! Provenance: translated from SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_lsq/dogbox.py` (`dogbox`, `dogleg_step`,
//! `find_intersection`) and its helpers in
//! `scipy/optimize/_lsq/common.py`. The dense Gauss-Newton least-squares solve
//! uses `colmat`'s SVD least-squares solver with NumPy `rcond=-1`'s cut-off,
//! LAPACK `DLAMCH('Epsilon') = f64::EPSILON / 2` relative to the largest
//! singular value.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::svd::{svd_lstsq, svd_lstsq_scratch, SvdLstsqParams};
use colmat::mat::{Mat, MatRef};
use colmat::{auto, diag::Diag, Par, ParShape, Spec};

use super::common::{
    build_quadratic_1d, check_termination, compute_grad, compute_jac_scale, evaluate_quadratic,
    in_bounds, loss_cost, minimize_quadratic_1d, norm2, norm_inf, resolve_scale,
    scale_for_robust_loss, step_size_to_bound, update_tr_radius, EPS,
};
use super::{Error, Evaluator, LeastSquaresStatus, Report, SolverOptions};

struct Trial {
    x: Vec<f64>,
    f: Vec<f64>,
    cost: f64,
    on_bound: Vec<i8>,
}

fn dense_lstsq(jac: &[f64], m: usize, n: usize, rhs: &[f64]) -> Result<Vec<f64>, Error> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let a = MatRef::from_column_major_slice(jac, m, n);
    let b = MatRef::from_column_major_slice(rhs, m, 1);
    let mut x = Mat::<f64>::zeros(n, 1);
    let mut s = Diag::<f64>::zeros(m.min(n));
    let mut mem = MemBuffer::new(svd_lstsq_scratch::<f64>(
        m,
        n,
        1,
        ParShape::Seq,
        Default::default(),
    ));
    // NumPy's `lstsq(..., rcond=-1)` reaches LAPACK `DGELSD`, whose negative
    // `RCOND` means `DLAMCH('Epsilon') = f64::EPSILON / 2` relative to sigma_max.
    let params: Spec<SvdLstsqParams, f64> = Spec::new(SvdLstsqParams {
        rel_tol: Some(EPS / 2.0),
        ..auto!(f64)
    });
    svd_lstsq(
        a,
        x.as_mut(),
        s.as_mut(),
        b,
        Par::Seq,
        MemStack::new(&mut mem),
        params,
        Default::default(),
    )
    .map_err(|_| Error::SvdDidNotConverge)?;
    Ok((0..n).map(|i| x[(i, 0)]).collect())
}

struct Intersection {
    lb_total: Vec<f64>,
    ub_total: Vec<f64>,
    orig_l: Vec<bool>,
    orig_u: Vec<bool>,
    tr_l: Vec<bool>,
    tr_u: Vec<bool>,
}

fn find_intersection(x: &[f64], tr_bounds: &[f64], lb: &[f64], ub: &[f64]) -> Intersection {
    let n = x.len();
    let mut lb_total = vec![0.0; n];
    let mut ub_total = vec![0.0; n];
    let mut orig_l = vec![false; n];
    let mut orig_u = vec![false; n];
    let mut tr_l = vec![false; n];
    let mut tr_u = vec![false; n];
    for i in 0..n {
        let lb_centered = lb[i] - x[i];
        let ub_centered = ub[i] - x[i];
        lb_total[i] = lb_centered.max(-tr_bounds[i]);
        ub_total[i] = ub_centered.min(tr_bounds[i]);
        orig_l[i] = lb_total[i] == lb_centered;
        orig_u[i] = ub_total[i] == ub_centered;
        tr_l[i] = lb_total[i] == -tr_bounds[i];
        tr_u[i] = ub_total[i] == tr_bounds[i];
    }
    Intersection {
        lb_total,
        ub_total,
        orig_l,
        orig_u,
        tr_l,
        tr_u,
    }
}

#[allow(clippy::too_many_arguments)] // the state of SciPy's `dogleg_step`, kept as its signature for the port
fn dogleg_step(
    x: &[f64],
    newton_step: &[f64],
    g: &[f64],
    a: f64,
    b: f64,
    tr_bounds: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> (Vec<f64>, Vec<i8>, bool) {
    let n = x.len();
    let intersection = find_intersection(x, tr_bounds, lb, ub);
    let mut bound_hits = vec![0_i8; n];
    if in_bounds(newton_step, &intersection.lb_total, &intersection.ub_total) {
        return (newton_step.to_vec(), bound_hits, false);
    }

    let zeros = vec![0.0; n];
    let neg_g: Vec<f64> = g.iter().map(|&value| -value).collect();
    let (to_bounds, _) = step_size_to_bound(
        &zeros,
        &neg_g,
        &intersection.lb_total,
        &intersection.ub_total,
    );
    let (t, _) = minimize_quadratic_1d(a, b, 0.0, to_bounds, 0.0);
    let cauchy_step: Vec<f64> = neg_g.iter().map(|&value| t * value).collect();

    let step_diff: Vec<f64> = newton_step
        .iter()
        .zip(&cauchy_step)
        .map(|(&newton, &cauchy)| newton - cauchy)
        .collect();
    let (step_size, hits) = step_size_to_bound(
        &cauchy_step,
        &step_diff,
        &intersection.lb_total,
        &intersection.ub_total,
    );
    let mut tr_hit = false;
    for i in 0..n {
        if hits[i] < 0 && intersection.orig_l[i] {
            bound_hits[i] = -1;
        }
        if hits[i] > 0 && intersection.orig_u[i] {
            bound_hits[i] = 1;
        }
        if (hits[i] < 0 && intersection.tr_l[i]) || (hits[i] > 0 && intersection.tr_u[i]) {
            tr_hit = true;
        }
    }
    let step: Vec<f64> = cauchy_step
        .iter()
        .zip(&step_diff)
        .map(|(&cauchy, &diff)| cauchy + step_size * diff)
        .collect();
    (step, bound_hits, tr_hit)
}

fn clip_to_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(lb)
        .zip(ub)
        .map(|((&value, &lo), &hi)| {
            if value < lo {
                lo
            } else if value > hi {
                hi
            } else {
                value
            }
        })
        .collect()
}

pub(super) fn dogbox<F, J>(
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
    let mut delta = norm_inf(
        &x0.iter()
            .zip(&scale_inv)
            .map(|(&xi, &si)| xi * si)
            .collect::<Vec<_>>(),
    );
    if delta == 0.0 {
        delta = 1.0;
    }

    let mut on_bound = vec![0_i8; n];
    for i in 0..n {
        if x0[i] == lb[i] {
            on_bound[i] = -1;
        }
        if x0[i] == ub[i] {
            on_bound[i] = 1;
        }
    }

    let mut nfev = 1usize;
    let mut termination_status: Option<LeastSquaresStatus> = None;
    let mut g_norm: f64;

    loop {
        let mut active_set = vec![false; n];
        for i in 0..n {
            active_set[i] = f64::from(on_bound[i]) * g[i] < 0.0;
        }
        let free_indices: Vec<usize> = (0..n).filter(|&i| !active_set[i]).collect();
        let g_free: Vec<f64> = free_indices.iter().map(|&i| g[i]).collect();
        for i in 0..n {
            if active_set[i] {
                g[i] = 0.0;
            }
        }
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

        let n_free = free_indices.len();
        let x_free: Vec<f64> = free_indices.iter().map(|&i| x[i]).collect();
        let lb_free: Vec<f64> = free_indices.iter().map(|&i| lb[i]).collect();
        let ub_free: Vec<f64> = free_indices.iter().map(|&i| ub[i]).collect();
        let scale_free: Vec<f64> = free_indices.iter().map(|&i| scale[i]).collect();

        let mut j_free = vec![0.0; m * n_free];
        for (new_col, &original_col) in free_indices.iter().enumerate() {
            for row in 0..m {
                j_free[row + new_col * m] = jac[row + original_col * m];
            }
        }
        let (newton_step, a, b) = if n_free == 0 {
            (Vec::new(), 0.0, 0.0)
        } else {
            let rhs: Vec<f64> = f.iter().map(|&value| -value).collect();
            let newton_step = dense_lstsq(&j_free, m, n_free, &rhs)?;
            let neg_g_free: Vec<f64> = g_free.iter().map(|&value| -value).collect();
            let (a, b, _) =
                build_quadratic_1d(&j_free, m, n_free, &g_free, &neg_g_free, None, None);
            (newton_step, a, b)
        };

        let mut actual_reduction = -1.0;
        let mut last_trial: Option<Trial> = None;
        while actual_reduction <= 0.0 && nfev < options.max_nfev {
            let tr_bounds: Vec<f64> = scale_free.iter().map(|&value| delta * value).collect();
            let (step_free, on_bound_free, tr_hit) = dogleg_step(
                &x_free,
                &newton_step,
                &g_free,
                a,
                b,
                &tr_bounds,
                &lb_free,
                &ub_free,
            );
            let mut step = vec![0.0; n];
            for (k, &original) in free_indices.iter().enumerate() {
                step[original] = step_free[k];
            }
            let predicted_reduction = if n_free == 0 {
                0.0
            } else {
                -evaluate_quadratic(&j_free, m, n_free, &g_free, &step_free, None)
            };
            let x_plus: Vec<f64> = x.iter().zip(&step).map(|(&xi, &si)| xi + si).collect();
            let mut x_new = clip_to_bounds(&x_plus, lb, ub);
            for (k, &original) in free_indices.iter().enumerate() {
                if on_bound_free[k] == -1 {
                    x_new[original] = lb[original];
                } else if on_bound_free[k] == 1 {
                    x_new[original] = ub[original];
                }
            }
            let scaled_step: Vec<f64> = step
                .iter()
                .zip(&scale_inv)
                .map(|(&si, &inv)| si * inv)
                .collect();
            let step_h_norm = norm_inf(&scaled_step);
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
            let (new_delta, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_h_norm,
                tr_hit,
            );
            delta = new_delta;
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
            last_trial = Some(Trial {
                x: x_new,
                f: f_new,
                cost: cost_new,
                on_bound: on_bound_free,
            });
            if termination_status.is_some() {
                break;
            }
        }

        if actual_reduction > 0.0
            && let Some(trial) = last_trial
        {
            for (k, &original) in free_indices.iter().enumerate() {
                on_bound[original] = trial.on_bound[k];
            }
            x = trial.x;
            f_true = trial.f;
            cost = trial.cost;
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
    if !cost.is_finite() || !g_norm.is_finite() {
        return Err(Error::NonFiniteResult);
    }
    let njev = evaluator.njev;
    Ok((
        Report {
            x,
            fun: f_true,
            cost,
            optimality: g_norm,
            status,
            nfev,
            njev: Some(njev),
            function_evaluations: evaluator.function_evaluations,
            jacobian_evaluations: njev,
        },
        jac,
    ))
}
