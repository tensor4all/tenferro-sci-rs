//! The Struve functions `H_v` and `L_v` of real order, re-exported from
//! `few_special_functions` (#13), and `modstruve` (#102), on xsf's reference
//! tables (scipy/xsref `c5fde949`, imported by `scripts/import_xsref.py`).
//!
//! The `f64` tolerance is `1e-12` relative. xsf's own tolerances are often below one
//! ulp; these `f64` algorithms do not meet them on every row, and the test
//! prints how many rows exceed them.
//!
//! `Df64` is checked with the documented bound against `scripts/gen_struve_reference.py` and
//! against mpmath at the points of xsref's tables. xsf's regression cases are those of
//! `tests/xsf_tests/test_struve_l.cpp` at `31177fd9a458539cf05c04d215341245d0245e53` and
//! `test_struve_h.cpp` at `8b83283d1f86621788f37f2a644b8938d7a07f21` (BSD-3-Clause, see
//! `LICENSE-BSD-3-Clause-xsf`).

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{adjust_tolerance, extended_relative_error, xsref_rows};
use tsci_specials::struve::struve_h;
use tsci_specials::{modstruve, struve, Real};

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

/// xsf's `test_struve_l.cpp` and `test_struve_h.cpp`, for one scalar type.
fn xsf_regressions<T: Real>() {
    let c = |x: f64| T::from_dd(x, 0.0);
    for (v, x, want) in [
        (-15.5000001, 15.0, 162.7429503008563),
        (0.5, 12.5, 30278.394711096513),
    ] {
        let got = modstruve(c(v), c(x)).approx_f64();
        assert!(
            extended_relative_error(got, want) <= 5e-12,
            "{v}, {x}: {got:e}"
        );
    }
    for v in [-1.5, -2.5] {
        assert_eq!(struve(c(v), T::zero()), T::zero());
        assert_eq!(modstruve(c(v), T::zero()), T::zero());
    }
}

#[test]
fn xsf_regressions_f64() {
    xsf_regressions::<f64>();
}

/// SciPy 1.16.3's `struve(v, x)`. At (30, 60) SciPy is 1.8e-14 and this function 0.8e-14 from mpmath.
#[test]
fn struve_agrees_with_scipy() {
    for (v, x, want) in [
        (0.0, 2.0, 0.7908588495080958),
        (1.0, -3.0, 1.0201095691864503),
        (2.0, -3.0, -0.7423866696774832),
        (-1.5, 4.0, -0.1852859483542676),
        (-2.7, 1.5, 0.6062409224967943),
        (3.3, 25.0, 40.491255810662295),
        (30.0, 60.0, 81671831629.17322),
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.6366197723675813),
        (-3.0, 0.0, f64::INFINITY),
        (0.5, -1.0, f64::NAN),
    ] {
        let got = struve(v, x);
        let error = error_of(got, want);
        assert!(
            error <= 5e-14,
            "struve({v}, {x}) = {got:e}, SciPy {want:e}: {error:e}"
        );
    }
}

#[cfg(feature = "xprec")]
mod df64 {
    use super::*;
    use num_traits::Float;
    use xprec::Df64;

    type Function = fn(Df64, Df64) -> Df64;
    const FUNCTIONS: [(&str, Function); 2] = [("H", struve), ("L", modstruve)];

    /// The error over the documented bound; infinite for a wrong class.
    fn of_bound(f: usize, v: Df64, x: Df64, got: Df64, want: (f64, f64)) -> f64 {
        if !want.0.is_finite() || !got.is_finite() {
            let same = got.approx_f64() == want.0 || (got.is_nan() && want.0.is_nan());
            return if same { 0.0 } else { f64::INFINITY };
        }
        let (vf, xf) = (v.hi(), x.hi().abs());
        let size = want.0.abs();
        let half_integer = v == v.floor() + Df64::new(0.5) && vf < 0.0;
        let m = if f == 0 && (xf >= 70.0 || half_integer) {
            size.max((core::f64::consts::FRAC_2_PI / xf).sqrt())
        } else if f == 1 && xf >= 70.0 {
            size.max(tsci_specials::iv(vf.abs(), xf))
        } else {
            size
        };
        // The low word of a small result, and a subnormal result, are short of digits.
        let d = (got - Df64::new_full(want.0, want.1)).abs().hi() - 4.0 * f64::from_bits(1);
        if d <= 0.0 {
            return 0.0;
        }
        let unit = 0.25 * f64::EPSILON * f64::EPSILON;
        d / m / (16.0 * unit * (1.0 + vf.abs().min(16384.0) + m.ln().abs()))
    }

    fn rows() -> Vec<[f64; 8]> {
        include_str!("data/struve.csv")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .skip(1)
            .map(|l| {
                let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
                v.try_into().unwrap()
            })
            .collect()
    }

    #[test]
    fn matches_mpmath() {
        let rows = rows();
        assert!(rows.len() > 700);
        for (f, (name, function)) in FUNCTIONS.iter().enumerate() {
            let mut worst = (0.0, 0.0, 0.0);
            for r in &rows {
                let (v, x) = (Df64::new_full(r[0], r[1]), Df64::new_full(r[2], r[3]));
                let got = function(v, x);
                let want = (r[4 + 2 * f], r[5 + 2 * f]);
                let e = of_bound(f, v, x, got, want);
                assert!(e <= 1.0, "{name} {r:?}: {got:?}: {e} of the bound");
                if e > worst.0 {
                    worst = (e, r[0], r[2]);
                }
            }
            println!("{name}: worst {worst:?} (error/bound, v, x)");
        }
    }

    #[test]
    fn matches_mpmath_on_xsref_points() {
        for (f, (table, count)) in [("struve_h", 605), ("struve_l", 544)].iter().enumerate() {
            let rows = xsref_rows(table);
            assert_eq!(rows.len(), *count);
            for r in &rows {
                let (v, x) = (Df64::new(r.args[0]), Df64::new(r.args[1]));
                let got = FUNCTIONS[f].1(v, x);
                let e = match r.dd {
                    Some(want) => of_bound(f, v, x, got, want),
                    None => error_of(got.hi(), r.desired),
                };
                assert!(
                    e <= 1.0,
                    "{table} {:?}: {got:?}, want {:?}: {e}",
                    r.args,
                    r.dd
                );
            }
        }
    }

    #[test]
    fn comparison_rejects_wrong_results() {
        let (v, x) = (Df64::new(0.25), Df64::new(3.0));
        let want = struve(v, x);
        let pair = (want.hi(), want.lo());
        assert_eq!(of_bound(0, v, x, want, pair), 0.0);
        assert!(of_bound(0, v, x, want * Df64::new_full(1.0, 1e-29), pair) > 1.0);
        for wrong in [Df64::new(want.hi()), -want, Df64::infinity(), Df64::nan()] {
            assert!(of_bound(0, v, x, wrong, pair) > 1.0, "{wrong:?}");
        }
        assert!(of_bound(0, v, x, want, (f64::INFINITY, 0.0)) > 1.0);
    }

    #[test]
    fn special_values_are_those_of_f64() {
        let inf = f64::INFINITY;
        let values = [
            -inf,
            -4.0,
            -3.25,
            -2.5,
            -1.5,
            -1.25,
            -1.0,
            -0.5,
            0.0,
            0.5,
            2.0,
            inf,
            f64::NAN,
        ];
        for v in values {
            for x in [-inf, -1.5, -0.0, 0.0, inf, f64::NAN] {
                let pairs = [
                    (struve(Df64::new(v), Df64::new(x)).hi(), struve(v, x)),
                    (modstruve(Df64::new(v), Df64::new(x)).hi(), modstruve(v, x)),
                ];
                for (f, (got, want)) in pairs.into_iter().enumerate() {
                    assert!(
                        error_of(got, want) <= 1e-14,
                        "{f}: {v}, {x}: {got:e}, {want:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn xsf_regressions_df64() {
        xsf_regressions::<Df64>();
    }

    /// Far outside the range of the type: no long sums, and the sign of the infinity.
    /// Overflow and underflow, with the sign of `1/Γ(v+3/2)`.
    #[test]
    fn extreme_orders() {
        let inf = f64::INFINITY;
        for (v, x, h, l) in [
            ((1e300, 0.0), 1.0, 0.0, 0.0),
            ((1e6, 0.0), 60.0, 0.0, 0.0),
            ((-1e6 - 0.25, 0.0), 60.0, -inf, -inf),
            ((-1e6 - 1.25, 0.0), 60.0, inf, inf),
            // Integers that `v + 1/2` does not resolve: even, even, odd.
            ((-1e100, 1e70), 1.0, -inf, -inf),
            ((-1e300, 0.0), 1e-300, -inf, -inf),
            ((-(2.0_f64.powi(107)), -1.0), 1.0, inf, inf),
            // A half-integer only in the low word: the closed form, which underflows.
            ((-(2.0_f64.powi(60)), 0.5), 1.0, 0.0, 0.0),
        ] {
            let (order, at) = (Df64::new_full(v.0, v.1), Df64::new(x));
            assert_eq!(struve(order, at).hi(), h, "H {v:?}, {x}");
            assert_eq!(modstruve(order, at).hi(), l, "L {v:?}, {x}");
        }
    }
}
