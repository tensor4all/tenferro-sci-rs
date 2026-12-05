//! Properties of `Aaa` and `BarycentricRational` that need no reference data: invariances, the shape contract of the batch
//! evaluation, and every error value of the API.

mod common;

use common::*;
use tsci_interpolate::{Aaa, AaaConfig, AaaError, BarycentricError, BarycentricRational, Scalar};

fn exp_samples() -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
    let y = x.iter().map(|v| v.exp()).collect();
    (x, y)
}

/// The fit depends on the set of samples, not on their order or on repeated `x` (SciPy sorts and keeps the first).
#[test]
fn input_order_and_repeats_do_not_matter() {
    let (x, y) = exp_samples();
    let reference = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    // reversed, and with a repeated x carrying a different y *after* the real sample
    let (mut xr, mut yr): (Vec<f64>, Vec<f64>) = (
        x.iter().rev().copied().collect(),
        y.iter().rev().copied().collect(),
    );
    xr.push(x[7]);
    yr.push(1e6);
    // the repeated x is the first sample among equals in the *input* order: here the reversed copy comes first
    let shuffled = Aaa::fit(&xr, &yr, &AaaConfig::default()).unwrap();
    assert_eq!(shuffled.support_points(), reference.support_points());
    assert_eq!(shuffled.weights(), reference.weights());
    assert_eq!(shuffled.errors(), reference.errors());
}

/// Real data fitted as complex data: the same support points and the same function (the weights differ by a phase).
#[test]
fn real_data_as_complex_data() {
    let (x, y) = exp_samples();
    let real = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    let (xc, yc): (Vec<C>, Vec<C>) = (
        x.iter().map(|&v| C::new(v, 0.0)).collect(),
        y.iter().map(|&v| C::new(v, 0.0)).collect(),
    );
    let cplx = Aaa::fit(&xc, &yc, &AaaConfig::default()).unwrap();
    let sp: Vec<f64> = cplx.support_points().iter().map(|c| c.re).collect();
    assert_eq!(sp, real.support_points());
    let grid: Vec<f64> = (0..50).map(|i| -0.1 + 1.2 * i as f64 / 49.0).collect();
    let gc: Vec<C> = grid.iter().map(|&v| C::new(v, 0.0)).collect();
    for ((a, b), z) in real.eval(&grid).iter().zip(cplx.eval(&gc)).zip(&grid) {
        assert!(
            (b - C::new(*a, 0.0)).norm() < 1e-9 * a.abs().max(1.0),
            "z = {z}: {a} vs {b}"
        );
    }
}

/// The stopping test is relative: scaling `y` scales the fit and leaves support points and poles alone.
#[test]
fn scaling_the_values_scales_the_fit() {
    let (x, y) = exp_samples();
    let a = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    let y3: Vec<f64> = y.iter().map(|v| 3.0e5 * v).collect();
    let b = Aaa::fit(&x, &y3, &AaaConfig::default()).unwrap();
    assert_eq!(a.support_points(), b.support_points());
    for (p, q) in a.poles().unwrap().iter().zip(b.poles().unwrap()) {
        assert!((p - q).norm() < 1e-6 * p.norm().max(1.0), "{p} vs {q}");
    }
}

/// The batch layout: `out[i * batch_len + b]` is column `b` at point `i`, equal to the scalar function of that column
/// (same weights), at ordinary points, at the support points, at +-inf and at NaN.
#[test]
fn batch_evaluation_matches_the_columns() {
    let r = row("runge_real");
    let sp: Vec<f64> = to_scalar(&r.c64s("sp"));
    let w: Vec<f64> = to_scalar(&r.c64s("w"));
    let sv: Vec<f64> = to_scalar(&r.c64s("sv"));
    let n = sp.len();
    // two trailing axes (2, 3): six functions, the column (a, b) is (1 + a + 0.5 b) times the base values
    let scales: Vec<f64> = (0..2)
        .flat_map(|a| (0..3).map(move |b| 1.0 + a as f64 + 0.5 * b as f64))
        .collect();
    let mut flat = Vec::new();
    for &f in sv.iter().take(n) {
        for s in &scales {
            flat.push(s * f);
        }
    }
    let batched = BarycentricRational::new(sp.clone(), flat, w.clone(), &[2, 3]).unwrap();
    assert_eq!(batched.batch_shape(), &[2, 3]);
    let mut z = vec![
        -0.7,
        0.0,
        0.31,
        2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    z.extend_from_slice(&sp);
    let out = batched.eval(&z);
    assert_eq!(out.len(), z.len() * 6);
    let base = BarycentricRational::new(sp, sv, w, &[]).unwrap().eval(&z);
    for (i, zi) in z.iter().enumerate() {
        for (b, s) in scales.iter().enumerate() {
            let (got, want) = (out[i * 6 + b], s * base[i]);
            assert!(
                (got.is_nan() && want.is_nan())
                    || (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "z = {zi}, column {b}: {got} vs {want}"
            );
        }
    }
    // (the loop above includes +-inf: every column has its own limit sum(w f_b) / sum(w); SciPy 1.16.3 sums over the batch axis,
    // see docs/upstream-issues.md)
}

#[test]
fn barycentric_constructor_errors() {
    assert_eq!(
        BarycentricRational::<f64>::new(vec![], vec![], vec![], &[]).unwrap_err(),
        BarycentricError::Empty
    );
    let e = BarycentricRational::new(vec![1.0, 2.0], vec![1.0, 2.0], vec![1.0], &[]).unwrap_err();
    assert_eq!(
        e,
        BarycentricError::LengthMismatch {
            points: 2,
            weights: 1,
            values: 2,
            batch_len: 1
        }
    );
    let e = BarycentricRational::new(vec![1.0, 2.0], vec![1.0, 2.0, 3.0], vec![1.0, -1.0], &[2])
        .unwrap_err();
    assert_eq!(
        e,
        BarycentricError::LengthMismatch {
            points: 2,
            weights: 2,
            values: 3,
            batch_len: 2
        }
    );
    // a batch shape whose product overflows is an error, not an overflow panic
    let e =
        BarycentricRational::new(vec![1.0], vec![1.0], vec![1.0], &[usize::MAX, 2]).unwrap_err();
    assert_eq!(e, BarycentricError::BatchShapeTooLarge(vec![usize::MAX, 2]));
    let e = BarycentricRational::new(vec![1.0, 2.0], vec![], vec![1.0, 1.0], &[usize::MAX])
        .unwrap_err();
    assert_eq!(e, BarycentricError::BatchShapeTooLarge(vec![usize::MAX]));
    // residues and roots are for scalar-valued functions
    let b = BarycentricRational::new(
        vec![1.0, 2.0],
        vec![1.0, 2.0, 0.5, 1.0],
        vec![1.0, -2.0],
        &[2],
    )
    .unwrap();
    assert_eq!(
        b.residues().unwrap_err(),
        BarycentricError::BatchedUnsupported(vec![2])
    );
    assert_eq!(
        b.roots().unwrap_err(),
        BarycentricError::BatchedUnsupported(vec![2])
    );
    assert!(b.poles().is_ok(), "the poles depend on the weights only");
}

/// Evaluation at awkward arguments of a scalar function: infinity, NaN, and a support point of a complex fit.
#[test]
fn evaluation_at_special_points() {
    let (x, y) = exp_samples();
    let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    let w = fit.weights();
    let sv = fit.support_values();
    let limit = w.iter().zip(sv).map(|(a, b)| a * b).sum::<f64>() / w.iter().sum::<f64>();
    let v = fit.eval(&[
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        fit.support_points()[1],
    ]);
    assert!((v[0] - limit).abs() < 1e-12 * limit.abs() && v[0] == v[1]);
    assert!(v[2].is_nan());
    assert_eq!(v[3], sv[1]);
    assert_eq!(fit.eval(&[]).len(), 0);
    assert_eq!(fit.eval_one(fit.support_points()[0]), sv[0]);
}

/// The API's own errors, one by one (the ones SciPy raises are in `aaa_reference.rs`).
#[test]
fn error_values() {
    let (x, y) = exp_samples();
    let c = AaaConfig::default();
    assert_eq!(
        Aaa::fit(&x, &y[1..], &c).unwrap_err(),
        AaaError::LengthMismatch { x: 30, y: 29 }
    );
    let mut xn = x.clone();
    xn[3] = f64::NAN;
    assert_eq!(
        Aaa::fit(&xn, &y, &c).unwrap_err(),
        AaaError::NonFiniteX { index: 3 }
    );
    assert_eq!(
        Aaa::fit(&x, &y, &AaaConfig { max_terms: 0, ..c }).unwrap_err(),
        AaaError::ZeroMaxTerms
    );
    assert_eq!(
        Aaa::fit(
            &x,
            &y,
            &AaaConfig {
                rtol: Some(-1e-3),
                ..c
            }
        )
        .unwrap_err(),
        AaaError::InvalidRtol(-1e-3)
    );
    assert_eq!(
        Aaa::<f64>::fit(&[], &[], &c).unwrap_err(),
        AaaError::NoFiniteSamples
    );
    // messages say what happened
    let e = Aaa::fit(
        &x,
        &y,
        &AaaConfig {
            rtol: Some(1e-14),
            max_terms: 3,
            ..c
        },
    )
    .unwrap_err();
    assert!(
        e.to_string()
            .contains("did not converge within 3 iterations"),
        "{e}"
    );
    assert!(AaaError::LengthMismatch { x: 2, y: 1 }
        .to_string()
        .contains("2 entries"));
}

/// How a caller learns that the fit did not converge: `fit` is an `Err`, `fit_best_effort` an `Ok` whose report says so, and
/// the report of a converged fit says the opposite. Never a silent success.
#[test]
fn non_convergence_is_never_silent() {
    let (x, y) = exp_samples();
    let tight = AaaConfig {
        rtol: Some(1e-14),
        max_terms: 3,
        ..AaaConfig::default()
    };
    let Err(AaaError::NotConverged {
        max_terms,
        max_error,
        atol,
    }) = Aaa::fit(&x, &y, &tight)
    else {
        panic!("fit() accepted")
    };
    assert_eq!(max_terms, 3);
    assert!(max_error > atol && atol > 0.0);
    let best = Aaa::fit_best_effort(&x, &y, &tight).unwrap();
    let rep = best.report();
    assert!(!rep.converged && rep.iterations == 3 && rep.max_terms == 3);
    assert_eq!((rep.max_error, rep.atol), (max_error, atol));
    assert_eq!(best.errors().len(), 3);
    // a converged fit says so and its error is within the tolerance
    let ok = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    assert!(ok.report().converged && ok.report().max_error <= ok.report().atol);
    // the fit that converges exactly at the last allowed iteration is converged (SciPy warns there, `docs/upstream-issues.md`)
    let k = ok.errors().len();
    let edge = AaaConfig {
        max_terms: k,
        ..AaaConfig::default()
    };
    assert!(Aaa::fit(&x, &y, &edge).unwrap().report().converged);
    assert!(Aaa::fit(
        &x,
        &y,
        &AaaConfig {
            max_terms: k - 1,
            ..AaaConfig::default()
        }
    )
    .is_err());
}

/// `clean_up: true` inside the fit is `clean_up(tol)` on the fit without it, and the report counts what it removed. (The
/// number of doublets of this fit is decided by rounding noise, so it is not compared with SciPy's; the wiring is what is tested.)
#[test]
fn clean_up_in_the_fit_is_clean_up_afterwards() {
    let r = row("froissart_50_cleanup_in_fit");
    let (x, y): (Vec<C>, Vec<C>) = (r.c64s("x"), r.c64s("y"));
    let tol = r.opt_f64("clean_up_tol").unwrap();
    let base = AaaConfig {
        rtol: Some(0.0),
        max_terms: 50,
        clean_up: false,
        clean_up_tol: tol,
    };
    let mut manual = Aaa::fit_best_effort(&x, &y, &base).unwrap();
    assert_eq!(
        manual.report().froissart_doublets,
        0,
        "no clean-up, nothing removed"
    );
    let before = manual.support_points().len();
    let removed = manual.clean_up(tol).unwrap();
    // two spurious poles can share their nearest support point, so at most `removed` support points go (np.delete of duplicate
    // indices). How many doublets this rounding-level fit has is decided by rounding noise (9 here, 8 in SciPy's data), so no
    // minimum is asserted: only that the bookkeeping is consistent, whatever the count.
    let left = manual.support_points().len();
    assert!(
        left <= before && left >= before - removed,
        "{removed} doublets, {before} -> {left} support points"
    );
    let in_fit = Aaa::fit_best_effort(
        &x,
        &y,
        &AaaConfig {
            clean_up: true,
            ..base
        },
    )
    .unwrap();
    assert_eq!(in_fit.report().froissart_doublets, removed);
    assert_eq!(in_fit.support_points(), manual.support_points());
    assert_eq!(in_fit.weights(), manual.weights());
    assert_eq!(
        in_fit.errors(),
        manual.errors(),
        "the history of the iterations is not touched by the clean-up"
    );
}

/// A rational function with a finite root: `(x - 1/4) / (1 + x^2)` has the root 1/4 and the poles `+-i`. (Unlike a constant
/// numerator, whose only eigenvalues are at infinity, a missing or misplaced root cannot hide here.)
#[test]
fn a_known_root_is_found() {
    let x: Vec<f64> = (0..50).map(|i| -1.1 + 2.0 * i as f64 / 49.0).collect();
    let y: Vec<f64> = x.iter().map(|v| (v - 0.25) / (1.0 + v * v)).collect();
    let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    let roots: Vec<C> = fit
        .roots()
        .unwrap()
        .into_iter()
        .filter(|r| r.norm() < 1e8)
        .collect();
    assert_eq!(roots.len(), 1, "{roots:?}");
    assert!(
        (roots[0] - C::new(0.25, 0.0)).norm() < 1e-10,
        "root {}",
        roots[0]
    );
    let poles: Vec<C> = fit
        .poles()
        .unwrap()
        .into_iter()
        .filter(|p| p.norm() < 1e8)
        .collect();
    assert_eq!(poles.len(), 2);
    assert!(
        poles
            .iter()
            .all(|p| p.re.abs() < 1e-10 && (p.im.abs() - 1.0).abs() < 1e-10),
        "{poles:?}"
    );
}

/// SciPy's default `rtol` is `eps ** 0.75`; the constant of the crate is that number.
#[test]
fn default_rtol_is_eps_to_the_three_quarters() {
    let (x, y) = exp_samples();
    let fit = Aaa::fit(&x, &y, &AaaConfig::default()).unwrap();
    let max_y = y.iter().cloned().fold(0.0, f64::max);
    assert_eq!(fit.report().atol, f64::EPSILON.powf(0.75) * max_y);
    const { assert!(!<f64 as Scalar>::IS_COMPLEX && <C as Scalar>::IS_COMPLEX) };
}
