//! The Struve functions `H_v` and `L_v` of real order, re-exported from
//! `few_special_functions` (#13), and `modstruve` (#102), on xsf's reference
//! tables (scipy/xsref `c5fde949`, imported by `scripts/import_xsref.py`).
//!
//! The tolerance is `1e-12` relative. xsf's own tolerances are often below one
//! ulp; these `f64` algorithms do not meet them on every row, and the test
//! prints how many rows exceed them.

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{adjust_tolerance, extended_relative_error, xsref_rows};
use tsci_specials::modstruve;
use tsci_specials::struve::struve_h;
use tsci_specials::Real;

/// The relative error of `got`. NaN and the infinities must match by class and
/// sign: xsf's metric alone takes `f64::MAX` for `inf`.
fn error_of(got: f64, want: f64) -> f64 {
    if got.is_finite() && want.is_finite() {
        extended_relative_error(got, want)
    } else if got == want || (got.is_nan() && want.is_nan()) {
        0.0
    } else {
        f64::INFINITY
    }
}

#[test]
fn comparison_rejects_wrong_classes() {
    // xsf's metric passes these two.
    assert!(extended_relative_error(f64::MAX, f64::INFINITY) <= 1e-14);
    assert!(extended_relative_error(f64::INFINITY, f64::MAX) <= 1e-14);
    for (got, want) in [
        (f64::MAX, f64::INFINITY),
        (f64::INFINITY, f64::MAX),
        (-f64::MAX, f64::NEG_INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (f64::INFINITY, f64::NAN),
    ] {
        assert!(error_of(got, want) > 1e-12, "{got:e}, {want:e}");
    }
    assert_eq!(error_of(f64::INFINITY, f64::INFINITY), 0.0);
    assert_eq!(error_of(f64::NAN, f64::NAN), 0.0);
    assert!(error_of(1.0 + 1e-11, 1.0) > 1e-12);
}

#[test]
fn xsref_tables() {
    type Function = fn(f64, f64) -> f64;
    let functions: [(&str, Function, usize); 2] =
        [("struve_h", struve_h, 605), ("struve_l", modstruve, 544)];
    for (name, f, count) in functions {
        let rows = xsref_rows(name);
        assert_eq!(rows.len(), count);
        let (mut worst, mut over) = ((0.0, 0.0, 0.0), 0);
        for r in &rows {
            let (v, x) = (r.args[0], r.args[1]);
            let got = f(v, x);
            // xsref's value, and the one computed by the import script (none where the function is complex).
            for want in [Some(r.desired), r.dd.map(|d| d.0)].into_iter().flatten() {
                let error = error_of(got, want);
                assert!(
                    error <= 1e-12,
                    "{name}({v:e}, {x:e}) = {got:e}, want {want:e}: {error:e}"
                );
                if error > worst.0 {
                    worst = (error, v, x);
                }
            }
            if error_of(got, r.desired) > adjust_tolerance(r.tol) {
                over += 1;
            }
        }
        println!("{name}: worst relative error {worst:?} (error, v, x); {over} rows above xsf's tolerance");
    }
}

/// SciPy 1.16.3's `modstruve(v, x)`.
#[test]
fn modstruve_agrees_with_scipy() {
    for (v, x, want) in [
        (0.0, 2.0, 1.9374337579914453),
        (1.0, -3.0, 3.3966129474747757),
        (2.0, -3.0, -1.7476573277362784),
        (-1.5, 4.0, 8.172633231686596),
        (-2.7, 1.5, 0.4228743996624508),
        (3.3, 25.0, 4624929162.303871),
        (30.0, 60.0, 3.563499412272782e+21),
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, core::f64::consts::FRAC_2_PI),
        (-3.0, 0.0, f64::INFINITY),
        (0.5, -1.0, f64::NAN),
        (f64::NAN, 1.0, f64::NAN),
    ] {
        let got = modstruve(v, x);
        let error = error_of(got, want);
        assert!(
            error <= 1e-14,
            "modstruve({v}, {x}) = {got:e}, SciPy {want:e}: {error:e}"
        );
    }
    // The limits, where SciPy returns +inf (L_{-3/2} = I_{3/2}, DLMF 11.4.4) and NaN.
    // H_{-3/2} = -J_{3/2}, H_{-5/2} = J_{5/2} (DLMF 11.4.3) likewise.
    for v in [-1.5, -2.5] {
        assert_eq!(modstruve(v, 0.0), 0.0);
        assert_eq!(struve_h(v, 0.0), 0.0);
    }
    assert_eq!(modstruve(0.0, f64::INFINITY), f64::INFINITY);
}
