//! `Aaa` end to end against the SciPy 1.16.3 reference data (`tests/data/aaa/cases.csv`): the same input, the same options,
//! then every recorded quantity, with the tolerance of the quantity stated below and explained in `tests/data/aaa/README.md`.
//!
//! The data were generated first (`scripts/gen_interpolate_aaa_reference.py`), the implementation was written until they
//! matched. `reference_worst_deviations` prints the measured worst deviation of every quantity (the table of the PR; run it
//! with `-- --nocapture`). The parity of `poles`/`residues`/`roots`/evaluation as maps, and of `clean_up`, on SciPy's own state
//! is tested in `src/aaa/reference_tests.rs`, where the state can be built directly.
//!
//! What can and cannot be compared. The weights are a singular vector of a smallest singular value, so they are defined up to
//! a scalar factor and, when that singular value is close to the next one, only to `eps * sigma_1 / gap`: two backward-stable
//! SVDs (LAPACK's and colmat's) differ by that much, and a pole far from the data moves with it. So: the *selection* (support
//! points and values, the sample count, the convergence outcome, the number of iterations) must agree exactly; the evaluation
//! at finite points to `VALUE_TOL`; the poles, residues and roots near the data (within the diameter of the sample set, where
//! the data determine them) to `NEAR_TOL`; the far ones are measured and reported, not asserted. A fit that has run into
//! rounding level (`rtol = 0` and more terms than the function needs) has weights that are noise even in SciPy (an exact zero
//! weight that SciPy drops), and is compared only for a prefix of its support points.

mod common;

use common::*;
use interpolate::{Aaa, AaaConfig, AaaError};

/// Evaluation at finite points, relative to `max(|r|, 1)`: observed worst 2.8e-10 (`abs_x_rtol1e-8`, which stops at a residual
/// of 1e-8), 7e-12 for every other case.
const VALUE_TOL: f64 = 1e-8;
/// Poles, residues and roots within the diameter of the sample set: observed worst 7e-7 (`abs_x_rtol1e-8`, a non-smooth `y`);
/// 1e-5 for every fit that stops at its tolerance.
const NEAR_TOL: f64 = 1e-5;
/// The same for a fit that runs at `rtol = 0` past the resolution of the function (`froissart_30_none_found`: every
/// residual is rounding): observed worst 1.3e-4.
const NEAR_TOL_SATURATED: f64 = 1e-3;
/// Weights after fitting the scalar factor: limited by `eps * sigma_1 / gap` of the Loewner matrix, observed worst 1.1e-3
/// (`tan_spiral`, whose smallest singular values are 1e-13).
const WEIGHT_TOL: f64 = 1e-2;
/// The convergence history `max|f - r|`, relative to `max(error, 1e-13 * max|f|)`: observed worst 2.4e-3, all of it in the
/// iterations whose error is already rounding.
const ERROR_TOL: f64 = 3e-2;
/// Values above this are within rounding distance of a pole and are not compared.
const NEAR_POLE: f64 = 1e10;

/// Cases whose weights are rounding noise: the first `prefix` support points must agree, nothing after.
fn noise_prefix(id: &str) -> Option<usize> {
    match id {
        "froissart_45_three_doublets"
        | "froissart_45_distance_matters"
        | "froissart_50_eight_doublets" => Some(20),
        // which support points the clean_up of the fit removes is decided by rounding noise
        "froissart_50_cleanup_in_fit" => Some(5),
        "exhaust_points_rtol0" => Some(4),
        _ => None,
    }
}

#[derive(Default, Clone, Copy)]
struct Worst {
    weights: f64,
    errors: f64,
    near_poles: f64,
    near_residues: f64,
    near_roots: f64,
    /// the same three for the fit that runs at rtol = 0 past the resolution of the function
    saturated_poles: f64,
    saturated_residues: f64,
    saturated_roots: f64,
    far_poles: f64,
    values: f64,
}

impl Worst {
    fn merge(&mut self, o: Worst) {
        self.weights = self.weights.max(o.weights);
        self.errors = self.errors.max(o.errors);
        self.near_poles = self.near_poles.max(o.near_poles);
        self.near_residues = self.near_residues.max(o.near_residues);
        self.near_roots = self.near_roots.max(o.near_roots);
        self.saturated_poles = self.saturated_poles.max(o.saturated_poles);
        self.saturated_residues = self.saturated_residues.max(o.saturated_residues);
        self.saturated_roots = self.saturated_roots.max(o.saturated_roots);
        self.far_poles = self.far_poles.max(o.far_poles);
        self.values = self.values.max(o.values);
    }
}

fn rel(got: C, want: C, floor: f64) -> f64 {
    (got - want).norm() / want.norm().max(floor)
}

fn same_value(got: C, want: C) -> bool {
    (got.re == want.re || (got.re.is_nan() && want.re.is_nan()))
        && (got.im == want.im || (got.im.is_nan() && want.im.is_nan()))
}

/// The eigenvalues that are not numerically infinite: the pencil has `B = diag(0, 1, ..., 1)`, so some eigenvalues are at
/// infinity. colmat returns them as exact infinities and SciPy's `isfinite` removes them, but LAPACK sometimes returns one as
/// a huge finite number (`-1.6e14` for `runge_real`), which SciPy then reports as a root or pole. Both sides are cut at `1e12`
/// times the scale of the support points before they are compared.
fn finite_part(v: Vec<C>, far: f64) -> Vec<C> {
    v.into_iter().filter(|c| c.norm() <= far).collect()
}

/// `sup |p - x_i|` over the samples is the "diameter" scale; a pole is near if its distance to the nearest sample is within it.
fn diameter(x: &[C]) -> f64 {
    let n = x.len() as f64;
    let c: C = x.iter().sum::<C>() / n;
    2.0 * x.iter().map(|v| (v - c).norm()).fold(0.0, f64::max)
}

fn nearest_sample(p: C, x: &[C]) -> f64 {
    x.iter()
        .map(|v| (p - v).norm())
        .fold(f64::INFINITY, f64::min)
}

fn config(r: &Row) -> AaaConfig {
    AaaConfig {
        rtol: r.opt_f64("rtol"),
        max_terms: r.usize("max_terms"),
        clean_up: r.flag("clean_up"),
        clean_up_tol: r.opt_f64("clean_up_tol").unwrap(),
    }
}

fn max_abs_y(r: &Row) -> f64 {
    r.c64s("y")
        .iter()
        .filter(|v| v.re.is_finite() && v.im.is_finite())
        .map(|v| v.norm())
        .fold(0.0, f64::max)
}

fn run_ok_case<T: Conv>(r: &Row) -> Worst {
    let id = r.id();
    let x: Vec<T> = to_scalar(&r.c64s("x"));
    let y: Vec<T> = to_scalar(&r.c64s("y"));
    let cfg = config(r);
    let fit = Aaa::fit_best_effort(&x, &y, &cfg).unwrap_or_else(|e| panic!("{id}: {e}"));
    let scale = max_abs_y(r);
    let noise = noise_prefix(id);
    let mut w = Worst::default();

    // how the fit ended
    let report = fit.report();
    let scipy_warned = r.flag("warn_not_converged");
    if id == "converged_on_last_term" {
        // SciPy warns although the tolerance was met at the last allowed iteration; `converged` says what happened
        assert!(
            scipy_warned && report.converged,
            "{id}: the one deliberate difference in the warning"
        );
    } else if noise.is_none() {
        assert_eq!(report.converged, !scipy_warned, "{id}: converged");
    }
    assert_eq!(report.iterations, fit.errors().len());
    // the strict entry point refuses exactly the unconverged fits
    match Aaa::fit(&x, &y, &cfg) {
        Ok(_) => assert!(report.converged, "{id}: fit() accepted an unconverged fit"),
        Err(AaaError::NotConverged { max_terms, .. }) => {
            assert!(!report.converged && max_terms == cfg.max_terms, "{id}")
        }
        Err(e) => panic!("{id}: {e}"),
    }

    // the selection
    let sp: Vec<C> = fit.support_points().iter().map(|v| v.to_c64()).collect();
    let sv: Vec<C> = fit.support_values().iter().map(|v| v.to_c64()).collect();
    let (sp_ref, sv_ref) = (r.c64s("sp"), r.c64s("sv"));
    let k = noise.unwrap_or(sp_ref.len());
    if noise.is_none() {
        assert_eq!(sp.len(), sp_ref.len(), "{id}: number of support points");
        assert_eq!(
            fit.errors().len(),
            r.f64s("errors").len(),
            "{id}: number of iterations"
        );
        assert_eq!(
            report.froissart_doublets,
            r.usize("warn_doublets"),
            "{id}: Froissart doublets removed in the fit"
        );
    }
    if noise.is_some() {
        // SciPy may have dropped an exactly-zero-weight support point from the front, so compare as sets
        for (i, p) in sp_ref.iter().take(k).enumerate() {
            let j = sp
                .iter()
                .position(|q| same_value(*q, *p))
                .unwrap_or_else(|| panic!("{id}: support point {i} ({p}) missing"));
            assert!(
                same_value(sv[j], sv_ref[i]),
                "{id}: support value of point {i}"
            );
        }
    } else {
        for i in 0..sp.len() {
            assert!(
                same_value(sp[i], sp_ref[i]),
                "{id}: support point {i}: {} vs {}",
                sp[i],
                sp_ref[i]
            );
            assert!(
                same_value(sv[i], sv_ref[i]),
                "{id}: support value {i}: {} vs {}",
                sv[i],
                sv_ref[i]
            );
        }
    }
    // the samples the fit kept: exact for every row, noise or not (finite y, repeated x once)
    assert_eq!(
        fit.samples().0.len(),
        r.usize("n_kept"),
        "{id}: samples kept"
    );
    assert_eq!(
        fit.samples().1.len(),
        r.usize("n_kept"),
        "{id}: values kept"
    );
    if noise.is_some() {
        return w;
    }

    // errors (the late ones are rounding noise: relative to the larger of the error and 1e-13 * max|f|)
    for (i, (g, e)) in fit.errors().iter().zip(&r.f64s("errors")).enumerate() {
        let d = (g - e).abs() / e.abs().max(1e-13 * scale).max(1e-300);
        w.errors = w.errors.max(d);
        assert!(d <= ERROR_TOL, "{id}: errors[{i}] = {g:e} vs {e:e}");
    }

    // weights, after fitting the scalar factor
    let wts: Vec<C> = fit.weights().iter().map(|v| v.to_c64()).collect();
    w.weights = weight_deviation(&wts, &r.c64s("w"));
    assert!(
        w.weights <= WEIGHT_TOL,
        "{id}: weights deviate by {:e}",
        w.weights
    );

    // evaluation at the finite grid points (infinities are tested on SciPy's own weights in src/aaa/reference_tests.rs)
    let grid_c = r.c64s("grid");
    let grid: Vec<T> = to_scalar(&grid_c);
    let vals = fit.eval(&grid);
    for (i, (g, want)) in vals.iter().zip(r.c64s("val")).enumerate() {
        let (g, z) = (g.to_c64(), grid_c[i]);
        if z.re.is_infinite() || z.im.is_infinite() {
            continue;
        }
        if !want.re.is_finite() || !want.im.is_finite() {
            assert!(same_value(g, want), "{id}: r({z}) = {g}, SciPy {want}");
            continue;
        }
        if want.norm() > NEAR_POLE {
            continue;
        }
        let d = rel(g, want, 1.0);
        w.values = w.values.max(d);
        assert!(
            d <= VALUE_TOL,
            "{id}: r({z}) = {g}, SciPy {want} (relative {d:e})"
        );
    }

    // poles, residues, roots
    let xs = r.c64s("x");
    let saturated = id == "froissart_30_none_found";
    let near_tol = if saturated {
        NEAR_TOL_SATURATED
    } else {
        NEAR_TOL
    };
    let (near, far) = (
        diameter(&xs),
        1e12 * sp_ref.iter().map(|c| c.norm()).fold(1.0, f64::max),
    );
    let all_poles = fit.poles().unwrap();
    let all_res = fit.residues().unwrap();
    let keep: Vec<usize> = (0..all_poles.len())
        .filter(|&i| all_poles[i].norm() <= far)
        .collect();
    let (poles, res): (Vec<C>, Vec<C>) = (
        keep.iter().map(|&i| all_poles[i]).collect(),
        keep.iter().map(|&i| all_res[i]).collect(),
    );
    let poles_ref = finite_part(r.c64s("poles"), far);
    let keep_ref: Vec<usize> = (0..r.c64s("poles").len())
        .filter(|&i| r.c64s("poles")[i].norm() <= far)
        .collect();
    let res_ref: Vec<C> = keep_ref.iter().map(|&i| r.c64s("res")[i]).collect();
    assert_eq!(poles.len(), poles_ref.len(), "{id}: number of poles");
    for (i, &j) in match_nearest(&poles_ref, &poles).iter().enumerate() {
        let dp = rel(poles[j], poles_ref[i], 1.0);
        if nearest_sample(poles_ref[i], &xs) <= near {
            let (wp, wr) = if saturated {
                (&mut w.saturated_poles, &mut w.saturated_residues)
            } else {
                (&mut w.near_poles, &mut w.near_residues)
            };
            *wp = wp.max(dp);
            // a residue below 1e-3 * max|f| is rounding noise (a Froissart doublet) and has no digits to agree on
            let dr = if res_ref[i].re.is_finite() && res_ref[i].im.is_finite() {
                rel(res[j], res_ref[i], 1e-3 * scale)
            } else {
                0.0
            };
            *wr = wr.max(dr);
            assert!(
                dp <= near_tol,
                "{id}: pole {} vs {} (relative {dp:e})",
                poles[j],
                poles_ref[i]
            );
            assert!(
                dr <= near_tol,
                "{id}: residue {} vs {} (relative {dr:e})",
                res[j],
                res_ref[i]
            );
        } else {
            w.far_poles = w.far_poles.max(dp);
        }
    }
    let roots = finite_part(fit.roots().unwrap(), far);
    let roots_ref = finite_part(r.c64s("roots"), far);
    assert_eq!(roots.len(), roots_ref.len(), "{id}: number of roots");
    for (i, &j) in match_nearest(&roots_ref, &roots).iter().enumerate() {
        if nearest_sample(roots_ref[i], &xs) <= near {
            let d = rel(roots[j], roots_ref[i], 1.0);
            let wo = if saturated {
                &mut w.saturated_roots
            } else {
                &mut w.near_roots
            };
            *wo = wo.max(d);
            assert!(
                d <= near_tol,
                "{id}: root {} vs {} (relative {d:e})",
                roots[j],
                roots_ref[i]
            );
        }
    }
    w
}

fn all_ok_cases(print: bool) -> Worst {
    let all = rows();
    let mut worst = Worst::default();
    let mut n = 0;
    for r in all
        .iter()
        .filter(|r| r.s("snapshot") == "fit" && r.s("status") == "ok")
    {
        let w = if r.is_complex() {
            run_ok_case::<C>(r)
        } else {
            run_ok_case::<f64>(r)
        };
        if print {
            println!(
                "{:32} w {:.1e} e {:.1e} near p {:.1e} res {:.1e} roots {:.1e} far p {:.1e} val {:.1e}",
                r.id(), w.weights, w.errors, w.near_poles, w.near_residues, w.near_roots, w.far_poles, w.values
            );
        }
        worst.merge(w);
        n += 1;
    }
    assert_eq!(n, 26, "the number of ok fit rows of the data");
    worst
}

#[test]
fn reference_cases_match_scipy() {
    all_ok_cases(false);
}

/// Prints the worst deviation of every quantity over all cases (the table of the PR).
#[test]
fn reference_worst_deviations() {
    let w = all_ok_cases(true);
    println!("worst deviation over all cases:");
    println!(
        "  weights (after fitting the scalar factor)  {:.2e}  (tolerance {WEIGHT_TOL:e})",
        w.weights
    );
    println!(
        "  errors (convergence history)               {:.2e}  (tolerance {ERROR_TOL:e})",
        w.errors
    );
    println!(
        "  values at finite points                    {:.2e}  (tolerance {VALUE_TOL:e})",
        w.values
    );
    println!(
        "  near poles                                 {:.2e}  (tolerance {NEAR_TOL:e})",
        w.near_poles
    );
    println!(
        "  near residues                              {:.2e}  (tolerance {NEAR_TOL:e})",
        w.near_residues
    );
    println!(
        "  near roots                                 {:.2e}  (tolerance {NEAR_TOL:e})",
        w.near_roots
    );
    println!(
        "  saturated fit: poles / residues / roots    {:.2e} / {:.2e} / {:.2e}  (tolerance {NEAR_TOL_SATURATED:e})",
        w.saturated_poles, w.saturated_residues, w.saturated_roots
    );
    println!(
        "  far poles (reported, not asserted)         {:.2e}",
        w.far_poles
    );
}

fn refused<T: Conv>(r: &Row) -> AaaError {
    let x: Vec<T> = to_scalar(&r.c64s("x"));
    let y: Vec<T> = to_scalar(&r.c64s("y"));
    let cfg = config(r);
    let a = Aaa::fit(&x, &y, &cfg)
        .err()
        .unwrap_or_else(|| panic!("{}: accepted", r.id()));
    let b = Aaa::fit_best_effort(&x, &y, &cfg)
        .err()
        .unwrap_or_else(|| panic!("{}: accepted", r.id()));
    assert_eq!(
        format!("{a:?}"),
        format!("{b:?}"),
        "{}: both entry points refuse the same way",
        r.id()
    );
    a
}

/// Every input SciPy refuses is an `Err` here, with the variant that names SciPy's complaint.
#[test]
fn inputs_scipy_refuses_are_errors() {
    let mut n = 0;
    for r in rows().iter().filter(|r| r.s("status") == "error") {
        let id = r.id();
        assert!(
            r.s("error_message").starts_with("ValueError"),
            "{id}: {}",
            r.s("error_message")
        );
        let e = refused::<f64>(r);
        match id {
            "err_length_mismatch" => assert_eq!(e, AaaError::LengthMismatch { x: 2, y: 1 }),
            "err_x_nan" | "err_x_inf" => assert_eq!(e, AaaError::NonFiniteX { index: 1 }),
            "err_max_terms_0" => assert_eq!(e, AaaError::ZeroMaxTerms),
            "err_empty" | "err_all_y_nonfinite" => assert_eq!(e, AaaError::NoFiniteSamples),
            "err_rtol_negative" => assert_eq!(e, AaaError::InvalidRtol(-1.0)),
            "err_points_exhausted" => assert_eq!(e, AaaError::PointsExhausted { samples: 5 }),
            "err_rtol_nan" => assert!(matches!(e, AaaError::InvalidRtol(v) if v.is_nan())),
            other => panic!("unexpected refused case {other}"),
        }
        assert_eq!(
            std::mem::discriminant(&refused::<C>(r)),
            std::mem::discriminant(&e),
            "{id}: complex"
        );
        n += 1;
    }
    assert_eq!(n, 9);
}
