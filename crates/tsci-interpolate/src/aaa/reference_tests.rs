//! Parity of the maps that do not depend on how the weights were found, on SciPy's own state: `poles`, `residues`, `roots` and
//! the evaluation (including the values at infinity) of the barycentric function with SciPy's support points, values and
//! weights, and `clean_up` applied to SciPy's state before its clean-up. Each is a deterministic function of its input, so
//! the comparison does not carry the sensitivity of the SVD (see `tests/aaa_reference.rs`), only the eigensolver's and
//! the arithmetic's.
//!
//! Reference: SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34), `tests/data/aaa/cases.csv`.

#[path = "../../tests/common/mod.rs"]
mod common;

use super::*;
use crate::BarycentricRational;
use common::*;

/// Poles, residues and roots computed from SciPy's own support points and weights: observed worst 4.6e-9 / 1.0e-7 / 5.7e-7
/// (the spurious poles far from the data are the sensitive ones).
const POLE_TOL: f64 = 1e-6;
const RESIDUE_TOL: f64 = 1e-5;
const ROOT_TOL: f64 = 1e-5;
/// The evaluation at finite points, relative to `max(|r|, 1)`.
const EVAL_TOL: f64 = 1e-11;
/// `r(inf)`, relative to `sum|w f| / |sum w|` times the size of `r(inf)` (the cancellation in the denominator): observed 3e-17.
const INF_TOL: f64 = 1e-12;
/// Values above this are within rounding distance of a pole and are not compared.
const NEAR_POLE: f64 = 1e10;
/// `(||A w|| / ||w|| - sigma_min) / sigma_max` of the weights recomputed by `clean_up`.
const OPTIMAL_TOL: f64 = 1e-10;

fn rel(got: C, want: C, floor: f64) -> f64 {
    (got - want).norm() / want.norm().max(floor)
}

fn same(a: C, b: C) -> bool {
    (a.re == b.re || (a.re.is_nan() && b.re.is_nan()))
        && (a.im == b.im || (a.im.is_nan() && b.im.is_nan()))
}

fn cut(v: Vec<C>, far: f64) -> Vec<C> {
    v.into_iter().filter(|c| c.norm() <= far).collect()
}

#[derive(Default, Clone, Copy, Debug)]
struct Worst {
    poles: f64,
    residues: f64,
    roots: f64,
    values: f64,
    at_infinity: f64,
    weights_after: f64,
}

/// The pencil maps and the evaluation on the state of `r` (SciPy's own support points, values and weights).
fn state_maps<T: Conv>(r: &Row, w: &mut Worst) {
    let id = r.id();
    let sp: Vec<T> = to_scalar(&r.c64s("sp"));
    let sv: Vec<T> = to_scalar(&r.c64s("sv"));
    let wt: Vec<T> = to_scalar(&r.c64s("w"));
    let f = BarycentricRational::new(sp.clone(), sv.clone(), wt.clone(), &[]).unwrap();
    let far = 1e12 * r.c64s("sp").iter().map(|c| c.norm()).fold(1.0, f64::max);

    let all = f.poles().unwrap();
    let all_res = f.residues().unwrap();
    let all_ref = r.c64s("poles");
    let all_res_ref = r.c64s("res");
    let keep: Vec<usize> = (0..all.len()).filter(|&i| all[i].norm() <= far).collect();
    let keep_ref: Vec<usize> = (0..all_ref.len())
        .filter(|&i| all_ref[i].norm() <= far)
        .collect();
    let (poles, res): (Vec<C>, Vec<C>) = (
        keep.iter().map(|&i| all[i]).collect(),
        keep.iter().map(|&i| all_res[i]).collect(),
    );
    let (poles_ref, res_ref): (Vec<C>, Vec<C>) = (
        keep_ref.iter().map(|&i| all_ref[i]).collect(),
        keep_ref.iter().map(|&i| all_res_ref[i]).collect(),
    );
    assert_eq!(poles.len(), poles_ref.len(), "{id}: number of poles");
    let scale = r.c64s("sv").iter().map(|c| c.norm()).fold(0.0, f64::max);
    for (i, &j) in match_nearest(&poles_ref, &poles).iter().enumerate() {
        let dp = rel(poles[j], poles_ref[i], 1.0);
        // a pole on a support point gives 0 / 0 (NaN) or inf in both implementations
        let dr = if res_ref[i].re.is_finite() && res_ref[i].im.is_finite() {
            rel(res[j], res_ref[i], 1e-3 * scale)
        } else {
            assert!(
                !(res[j].re.is_finite() && res[j].im.is_finite()),
                "{id}: residue {} vs {}",
                res[j],
                res_ref[i]
            );
            0.0
        };
        w.poles = w.poles.max(dp);
        w.residues = w.residues.max(dr);
        assert!(
            dp <= POLE_TOL,
            "{id}: pole {} vs {} ({dp:e})",
            poles[j],
            poles_ref[i]
        );
        assert!(
            dr <= RESIDUE_TOL,
            "{id}: residue {} vs {} ({dr:e})",
            res[j],
            res_ref[i]
        );
    }
    let roots = cut(f.roots().unwrap(), far);
    let roots_ref = cut(r.c64s("roots"), far);
    assert_eq!(roots.len(), roots_ref.len(), "{id}: number of roots");
    for (i, &j) in match_nearest(&roots_ref, &roots).iter().enumerate() {
        let d = rel(roots[j], roots_ref[i], 1.0);
        w.roots = w.roots.max(d);
        assert!(
            d <= ROOT_TOL,
            "{id}: root {} vs {} ({d:e})",
            roots[j],
            roots_ref[i]
        );
    }

    // evaluation on the grid (the support points among it must give the support values: the inf/inf patch)
    let grid_c = r.c64s("grid");
    let grid: Vec<T> = to_scalar(&grid_c);
    let vals = f.eval(&grid);
    for ((g, want), z) in vals.iter().zip(r.c64s("val")).zip(&grid_c) {
        let g = g.to_c64();
        if z.re.is_infinite() || z.im.is_infinite() {
            // r(inf) = sum(w f) / sum(w): the cancellation in the denominator is allowed for in the tolerance
            let sum_abs: f64 = wt
                .iter()
                .zip(&sv)
                .map(|(a, b)| (a.to_c64() * b.to_c64()).norm())
                .sum();
            let sum_w: C = wt.iter().map(|a| a.to_c64()).sum();
            let cond = sum_abs / (sum_w.norm() * want.norm().max(1e-300));
            let d = rel(g, want, 1e-300) / cond.max(1.0);
            w.at_infinity = w.at_infinity.max(d);
            assert!(
                d <= INF_TOL,
                "{id}: r({z}) = {g}, SciPy {want} (relative {:e}, cancellation factor {cond:e})",
                rel(g, want, 1e-300)
            );
        } else if !want.re.is_finite() || !want.im.is_finite() {
            assert!(same(g, want), "{id}: r({z}) = {g}, SciPy {want}");
        } else if want.norm() > NEAR_POLE {
            // within rounding distance of a pole (|r| ~ 1e15 at 0.49999999999999994 in `exhaust_points_rtol0`): the value is a
            // rounding effect and has no digits to compare
        } else {
            let d = rel(g, want, 1.0);
            w.values = w.values.max(d);
            assert!(
                d <= EVAL_TOL,
                "{id}: r({z}) = {g}, SciPy {want} (relative {d:e})"
            );
        }
    }
}

/// The samples of a row as `Aaa` keeps them: finite `y`, sorted by `x`, the first of repeated `x`.
fn kept_samples<T: Conv>(r: &Row) -> (Vec<T>, Vec<T>) {
    let (x, y) = (r.c64s("x"), r.c64s("y"));
    let mut idx: Vec<usize> = (0..x.len())
        .filter(|&i| y[i].re.is_finite() && y[i].im.is_finite())
        .collect();
    idx.sort_by(|&a, &b| {
        x[a].re
            .total_cmp(&x[b].re)
            .then(x[a].im.total_cmp(&x[b].im))
    });
    idx.dedup_by(|b, a| x[*a] == x[*b]);
    (
        idx.iter().map(|&i| T::from_c(x[i])).collect(),
        idx.iter().map(|&i| T::from_c(y[i])).collect(),
    )
}

/// `clean_up(tol)` on SciPy's state before its own clean-up, against SciPy's state after it.
fn clean_up_parity<T: Conv>(before: &Row, after: &Row, w: &mut Worst) {
    let id = after.id();
    let (pts, vals) = kept_samples::<T>(before);
    assert_eq!(pts.len(), before.usize("n_kept"), "{id}");
    let mut fit = Aaa::from_state(
        pts,
        vals,
        to_scalar(&before.c64s("sp")),
        to_scalar(&before.c64s("sv")),
        to_scalar(&before.c64s("w")),
    );
    let tol = after.opt_f64("clean_up_arg").unwrap();
    let n = fit.clean_up(tol).unwrap();
    assert_eq!(
        n,
        after.usize("clean_up_count"),
        "{id}: doublets found by clean_up({tol:e})"
    );

    let sp: Vec<C> = fit.support_points().iter().map(|v| v.to_c64()).collect();
    let sv: Vec<C> = fit.support_values().iter().map(|v| v.to_c64()).collect();
    let (sp_ref, sv_ref) = (after.c64s("sp"), after.c64s("sv"));
    assert_eq!(sp.len(), sp_ref.len(), "{id}: support points left");
    for i in 0..sp.len() {
        assert!(
            same(sp[i], sp_ref[i]) && same(sv[i], sv_ref[i]),
            "{id}: support point {i} removed differently"
        );
    }
    // The recomputed weights are the right singular vector of the smallest singular value of the Loewner matrix of the remaining
    // samples. After the removal of doublets that matrix is at rounding level (sigma_min ~ 1e-15, with a nearly degenerate
    // cluster above it), so the vector itself is not determined to any digits and two correct implementations differ in it.
    // What is determined is optimality: both SciPy's and these weights must reach ||A w|| / ||w|| = sigma_min.
    let sp_t = fit.support_points().to_vec();
    let sv_t = fit.support_values().to_vec();
    let (mut z, mut f) = (Vec::new(), Vec::new());
    for (zi, fi) in fit.points.iter().zip(&fit.values) {
        if !sp_t.contains(zi) {
            z.push(*zi);
            f.push(*fi);
        }
    }
    let (rows, m) = (z.len(), sp_t.len());
    let mut a = Vec::new();
    for k in 0..m {
        for i in 0..rows {
            let c = (z[i] - sp_t[k]).recip();
            a.push(f[i] * c - c * sv_t[k]);
        }
    }
    let (s, _) = <T as crate::scalar::sealed::Sealed>::svd_right(&a, rows, m).unwrap();
    let (smin, smax) = (s.iter().copied().fold(f64::INFINITY, f64::min), s[0]);
    let residual = |w: &[T]| -> f64 {
        let aw = <T as crate::scalar::sealed::Sealed>::matmul(&a, rows, m, w, 1);
        let num = aw.iter().map(|v| v.abs().powi(2)).sum::<f64>().sqrt();
        num / w.iter().map(|v| v.abs().powi(2)).sum::<f64>().sqrt()
    };
    let w_ref: Vec<T> = to_scalar(&after.c64s("w"));
    let (r_rust, r_ref) = (residual(fit.weights()), residual(&w_ref));
    let excess = (r_rust - smin).max(0.0) / smax;
    w.weights_after = w.weights_after.max(excess);
    assert!(
        r_ref - smin <= OPTIMAL_TOL * smax,
        "{id}: SciPy's weights are not optimal: {r_ref:e} vs sigma_min {smin:e}"
    );
    assert!(excess <= OPTIMAL_TOL, "{id}: the weights are not optimal: ||Aw|| = {r_rust:e}, sigma_min = {smin:e} (sigma_max {smax:e})");
}

fn run_all() -> Worst {
    let all = rows();
    let mut w = Worst::default();
    let mut n_state = 0;
    let mut n_clean = 0;
    for r in all.iter().filter(|r| r.s("status") == "ok") {
        if r.is_complex() {
            state_maps::<C>(r, &mut w);
        } else {
            state_maps::<f64>(r, &mut w);
        }
        n_state += 1;
        if r.s("snapshot") == "after_clean_up" {
            let before = all.iter().find(|b| b.id() == r.s("input_of")).unwrap();
            if r.is_complex() {
                clean_up_parity::<C>(before, r, &mut w);
            } else {
                clean_up_parity::<f64>(before, r, &mut w);
            }
            n_clean += 1;
        }
    }
    assert!(
        n_state == 29 && n_clean == 4,
        "{n_state} states, {n_clean} clean-ups"
    );
    w
}

#[test]
fn maps_and_clean_up_match_scipy_on_its_own_state() {
    run_all();
}

#[test]
fn state_parity_worst_deviations() {
    let w = run_all();
    println!("worst deviation on SciPy's own state: {w:#?}");
}
