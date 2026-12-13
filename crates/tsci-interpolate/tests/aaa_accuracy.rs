//! `Aaa` against mathematical truth, not against SciPy: functions whose poles, residues and roots are known in closed form
//! (the inputs are the ones of `tests/data/aaa/cases.csv`; the truth is computed here from the formulas). SciPy parity is
//! checked separately in `aaa_reference.rs`; a port can agree with SciPy and both be wrong, or differ in noise and both be right.
//!
//! Each tolerance is the measured error rounded up with a margin; the measured values are in the comments.

mod common;

use common::*;
use std::f64::consts::PI;
use tsci_interpolate::{Aaa, AaaConfig, Scalar};

fn fit_case<T: Conv>(id: &str) -> (Aaa<T>, Vec<T>, Vec<T>) {
    let r = row(id);
    let x: Vec<T> = to_scalar(&r.c64s("x"));
    let y: Vec<T> = to_scalar(&r.c64s("y"));
    let cfg = AaaConfig {
        rtol: r.opt_f64("rtol"),
        max_terms: r.usize("max_terms"),
        clean_up: r.flag("clean_up"),
        clean_up_tol: r.opt_f64("clean_up_tol").unwrap(),
    };
    (
        Aaa::fit(&x, &y, &cfg).unwrap_or_else(|e| panic!("{id}: {e}")),
        x,
        y,
    )
}

/// The pole of `poles` nearest to `p`, and its residue.
fn pole_near(fit: &Aaa<impl Scalar>, p: C) -> (C, C) {
    let (poles, res) = (fit.poles().unwrap(), fit.residues().unwrap());
    let i = (0..poles.len())
        .min_by(|&a, &b| (poles[a] - p).norm().total_cmp(&(poles[b] - p).norm()))
        .unwrap();
    (poles[i], res[i])
}

/// The AAA fit of a smooth function reproduces it between the samples too: max over a dense grid of `|r - exp|`.
#[test]
fn exp_between_the_samples() {
    let (fit, _, _) = fit_case::<f64>("exp_real");
    let grid: Vec<f64> = (0..=2000).map(|i| i as f64 / 2000.0).collect();
    let worst = fit
        .eval(&grid)
        .iter()
        .zip(&grid)
        .map(|(r, z)| (r - z.exp()).abs())
        .fold(0.0, f64::max);
    // measured 1.2e-11; the stopping test guarantees 1.8e-12 * max|f| = 4.9e-12 at the samples
    assert!(worst < 5e-11, "max |r - exp| = {worst:e}");
}

/// `1 / (1 + 25 x^2) = 1 / (25 (x - 0.2 i)(x + 0.2 i))`: poles `+-0.2 i`, residues `-+0.1 i`, no finite root.
#[test]
fn runge_poles_residues_and_roots() {
    let (fit, _, _) = fit_case::<f64>("runge_real");
    assert_eq!(fit.support_points().len(), 3);
    for (pole, residue) in [
        (C::new(0.0, 0.2), C::new(0.0, -0.1)),
        (C::new(0.0, -0.2), C::new(0.0, 0.1)),
    ] {
        let (p, r) = pole_near(&fit, pole);
        // measured 2e-16 and 1e-15
        assert!((p - pole).norm() < 1e-12, "pole {p} vs {pole}");
        assert!((r - residue).norm() < 1e-11, "residue {r} vs {residue}");
    }
    // the numerator is a constant: the pencil has a double eigenvalue at infinity (c2 = c1 = 0). An O(eps) rounding
    // perturbation in the SVD weights (e.g. under pulp/x86-v4) shifts a double infinite eigenvalue by O(eps^(-1/2)) ~ 1e7
    // (a simple infinite eigenvalue shifts to O(eps^(-1)) ~ 1e14), so cut below 1e6 rather than 1e8; the test of a fit
    // that has a finite root is `a_known_root_is_found` in aaa_properties.rs.
    assert!(
        fit.roots().unwrap().iter().all(|r| r.norm() > 1e6),
        "a finite root of a constant numerator"
    );
}

/// `1 / (x - 0.3) + exp(x)` has a pole on the interval at 0.3 with residue 1.
#[test]
fn pole_on_the_interval() {
    let (fit, _, _) = fit_case::<f64>("pole_on_interval");
    let (p, r) = pole_near(&fit, C::new(0.3, 0.0));
    // measured 3e-16 and 5e-14
    assert!((p - C::new(0.3, 0.0)).norm() < 1e-11, "pole {p}");
    assert!((r - C::new(1.0, 0.0)).norm() < 1e-9, "residue {r}");
    // the fit is accurate off the grid on both sides of the pole
    let probe = [0.1, 0.25, 0.299, 0.301, 0.35, 0.9];
    for (v, z) in fit.eval(&probe).iter().zip(probe) {
        let want = 1.0 / (z - 0.3) + z.exp();
        assert!(
            (v - want).abs() < 1e-8 * want.abs().max(1.0),
            "r({z}) = {v}, f = {want}"
        );
    }
}

/// `G(i w) = sum_j a_j / (i w - e_j)` on Matsubara frequencies: the poles are the `e_j`, the residues the `a_j` (the
/// pole expansion the downstream codes use), and the roots are those of the numerator `sum_j a_j prod_{k != j} (z - e_k)`.
#[test]
fn green_function_pole_expansion() {
    let (fit, _, _) = fit_case::<C>("green_matsubara");
    let (eps, a) = ([-1.0, 0.2, 0.9], [0.3, 0.5, 0.2]);
    assert_eq!(fit.poles().unwrap().len(), 3);
    for (e, w) in eps.iter().zip(a) {
        let (p, r) = pole_near(&fit, C::new(*e, 0.0));
        // measured 1e-14 and 2.4e-14
        assert!((p - C::new(*e, 0.0)).norm() < 1e-10, "pole {p} vs {e}");
        assert!((r - C::new(w, 0.0)).norm() < 1e-10, "residue {r} vs {w}");
    }
    // numerator: (sum a) z^2 - (sum_j a_j sum_{k != j} e_k) z + sum_j a_j prod_{k != j} e_k
    let c2: f64 = a.iter().sum();
    let c1: f64 = -(0..3)
        .map(|j| a[j] * (0..3).filter(|&k| k != j).map(|k| eps[k]).sum::<f64>())
        .sum::<f64>();
    let c0: f64 = (0..3)
        .map(|j| a[j] * (0..3).filter(|&k| k != j).map(|k| eps[k]).product::<f64>())
        .sum();
    let disc = (c1 * c1 - 4.0 * c2 * c0).sqrt();
    let truth = [(-c1 + disc) / (2.0 * c2), (-c1 - disc) / (2.0 * c2)];
    // the pencil's eigenvalues at infinity come back as huge finite numbers when beta is not exactly 0 (6e15 here); SciPy's
    // `isfinite` filter keeps those too, so the finite roots are the ones below 1e12
    let roots: Vec<C> = fit
        .roots()
        .unwrap()
        .into_iter()
        .filter(|r| r.norm() < 1e12)
        .collect();
    assert_eq!(roots.len(), 2);
    for t in truth {
        let nearest = roots
            .iter()
            .map(|r| (r - C::new(t, 0.0)).norm())
            .fold(f64::INFINITY, f64::min);
        // measured 9e-15
        assert!(nearest < 1e-10, "root {t}: nearest {nearest:e}");
    }
}

/// `tan(pi z / 2) = -cot(pi (z - 1) / 2)` has simple poles at the odd integers with residue `-2 / pi`, and the root 0 in the
/// sampled annulus.
#[test]
fn tan_poles_and_root() {
    let (fit, _, _) = fit_case::<C>("tan_spiral");
    // the poles inside the sampled region are determined to rounding, those beyond it lose digits with the distance
    // (measured against the exact poles: +-1 4e-16, +-3 6e-8, +-5 3e-3; +-5 and beyond are not asserted)
    for (p0, tol_pole, tol_res) in [
        (1.0, 1e-10, 1e-10),
        (-1.0, 1e-10, 1e-10),
        (3.0, 1e-6, 1e-5),
        (-3.0, 1e-6, 1e-5),
    ] {
        let (p, r) = pole_near(&fit, C::new(p0, 0.0));
        assert!((p - C::new(p0, 0.0)).norm() < tol_pole, "pole {p} vs {p0}");
        assert!(
            (r - C::new(-2.0 / PI, 0.0)).norm() < tol_res,
            "residue {r} at {p0}"
        );
    }
    let root = fit
        .roots()
        .unwrap()
        .into_iter()
        .map(|r| r.norm())
        .fold(f64::INFINITY, f64::min);
    assert!(root < 1e-9, "root nearest 0: {root:e}");
}

/// The interpolation conditions: at a support point the value is the support value, exactly, and at every sample the
/// error is below the recorded `max|f - r|` of the last iteration.
#[test]
fn interpolation_conditions() {
    for id in [
        "exp_real",
        "runge_real",
        "pole_on_interval",
        "explicit_rtol_1e-6",
        "abs_x_rtol1e-8",
    ] {
        let (fit, x, y) = fit_case::<f64>(id);
        let at_sp = fit.eval(fit.support_points());
        assert_eq!(at_sp, fit.support_values(), "{id}: r(z_j) = f_j");
        let last = *fit.errors().last().unwrap();
        for (v, (xi, yi)) in fit.eval(&x).iter().zip(x.iter().zip(&y)) {
            assert!(
                (v - yi).abs() <= last * (1.0 + 1e-6) + 1e-14,
                "{id}: |r({xi}) - f| = {:e} > max error {last:e}",
                (v - yi).abs()
            );
        }
    }
}

/// Real data have a real function: the poles, residues and roots come in conjugate pairs (or are real).
#[test]
fn real_data_give_conjugate_symmetric_poles() {
    for id in ["exp_real", "pole_on_interval", "abs_x_rtol1e-8"] {
        let (fit, _, _) = fit_case::<f64>(id);
        let poles = fit.poles().unwrap();
        for p in &poles {
            if p.im.abs() > 1e-12 * p.norm().max(1.0) {
                let mirror = poles
                    .iter()
                    .map(|q| (q - p.conj()).norm())
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    mirror < 1e-6 * p.norm().max(1.0),
                    "{id}: pole {p} has no conjugate (nearest {mirror:e})"
                );
            }
        }
    }
}
