//! Validation suite for `tsci_specials::complex` gamma family
//! (`gamma`, `loggamma`, `rgamma`, `digamma`, #173).
//!
//! * `f64_matches_complex_xsref`: every row of xsref's `cd-cd` tables for
//!   `gamma`, `loggamma`, `rgamma`, `digamma` (15,433 rows) at the crate's
//!   canonical `TOL_COLUMN` (`gcc-linux-x86_64`) using xsf's complex
//!   `extended_relative_error` and `adjust_tolerance`.
//! * `df64_matches_mpmath_on_complex_xsref_points` (`xprec` feature): `Df64`
//!   against mpmath double-double values at the same xsref inputs.
//! * `df64_matches_mpmath_on_df64_specific_points` (`xprec` feature): `Df64`
//!   at algorithm switches, low-word perturbations, near zeros/poles, branch
//!   cuts and fixed-seed random double-double complex inputs.
//! * `xsf_complex_gamma_regressions`: complex regression cases ported from
//!   xsf's `tests/xsf_tests/test_{gamma,loggamma,rgamma,digamma}.cpp` and
//!   `tests/scipy_special_tests/test_{gamma,rgamma}.cpp` (BSD-3-Clause,
//!   scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d).
//! * `complex_identities_and_branch_cuts`: functional identities and conjugate
//!   symmetry across the negative real branch cut.
//! * `comparator_rejects_bad_results`: verifies the error metrics reject
//!   classification and value mismatches.

#[path = "../src/refdata.rs"]
mod refdata;

use num_complex::Complex;
use refdata::{
    adjust_tolerance, complex_xsref_rows, extended_relative_error, extended_relative_error_complex,
};
#[cfg(feature = "xprec")]
use refdata::{complex_gamma_df64_rows, error_complex};
use tsci_specials::complex;
use tsci_specials::Real;
#[cfg(feature = "xprec")]
use xprec::Df64;

const COMPLEX_XSREF_NAMES: [&str; 4] = [
    "complex_gamma",
    "complex_loggamma",
    "complex_rgamma",
    "complex_digamma",
];

fn eval_complex<T: Real>(name: &str, z: Complex<T>) -> Complex<T> {
    match name {
        "complex_gamma" | "gamma" => complex::gamma(z),
        "complex_loggamma" | "loggamma" => complex::loggamma(z),
        "complex_rgamma" | "rgamma" => complex::rgamma(z),
        "complex_digamma" | "digamma" => complex::digamma(z),
        _ => unreachable!("{name}"),
    }
}

#[test]
fn f64_matches_complex_xsref() {
    let mut total_rows = 0usize;
    let mut failures = Vec::new();
    for name in COMPLEX_XSREF_NAMES {
        let rows = complex_xsref_rows(name);
        assert!(!rows.is_empty(), "{name}: empty table");
        total_rows += rows.len();
        let mut fn_fails = 0usize;
        for r in &rows {
            let got = eval_complex::<f64>(name, r.arg);
            let e = extended_relative_error_complex(got, r.desired);
            let tol = adjust_tolerance(r.tol);
            if e.is_nan() || e > tol {
                fn_fails += 1;
                if fn_fails <= 10 {
                    failures.push(format!(
                        "{name} line {} z=({:e}, {:e}): got=({:e}, {:e}), desired=({:e}, {:e}), err={e:e}, tol={tol:e}",
                        r.line, r.arg.re, r.arg.im, got.re, got.im, r.desired.re, r.desired.im
                    ));
                }
            }
        }
        if fn_fails > 10 {
            failures.push(format!("{name}: ... ({fn_fails} total failures)"));
        }
    }
    assert_eq!(total_rows, 963 + 1283 + 8848 + 4339);
    assert!(
        failures.is_empty(),
        "complex xsref f64 failures:\n{}",
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
fn gamma_exp_tol(base: f64, z_f64: Complex<f64>) -> f64 {
    const EPS_DD: f64 = 1.232595164407831e-32; // 2^-106
    let lg = complex::loggamma(z_f64);
    let lg_mag = if lg.re.is_finite() && lg.im.is_finite() {
        lg.re.hypot(lg.im)
    } else {
        0.0
    };
    base + 4.0 * EPS_DD * lg_mag
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_complex_xsref_points() {
    // Tolerance for Df64 across all four complex gamma functions:
    // - loggamma: fixed 1e-29 relative.
    // - digamma: 1e-29 relative, condition-aware near negative real zeros below -1
    //   where reflection ψ(1-x) - π cot(πx) cancels by ~|ψ(1-x)| / |ψ(x)|.
    // - gamma and rgamma: 2e-29 + 4 * 2^-106 * |loggamma(z)| relative on finite
    //   well-scaled results.
    // (cexp(±loggamma(z)) turns absolute error in loggamma(z) into a phase/magnitude
    // error scaling linearly with |loggamma(z)| * 2^-106.)
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for name in COMPLEX_XSREF_NAMES {
        let mut fn_fails = 0usize;
        for r in complex_xsref_rows(name) {
            let Some(dd) = r.dd else {
                continue;
            };
            checked += 1;
            let z = Complex::new(Df64::from(r.arg.re), Df64::from(r.arg.im));
            let got = eval_complex::<Df64>(name, z);
            let e = error_complex(got, dd, 0.0);
            let tol = match name {
                "complex_loggamma" => 1e-29,
                "complex_digamma" => {
                    // Near negative real zeros below -1 (e.g. x ≈ -1.573, -2.61, ...),
                    // reflection ψ(1-x) - π cot(πx) cancels by ~|ψ(1-x)| / |ψ(x)|.
                    if r.arg.im == 0.0 && r.arg.re < -1.0 {
                        let ref_mag = dd.0 .0.hypot(dd.1 .0);
                        let scale = (1.0 - r.arg.re).ln().max(1.0);
                        (1e-29 * (scale / ref_mag.max(1e-300))).max(1e-29)
                    } else {
                        1e-29
                    }
                }
                "complex_gamma" | "complex_rgamma" => gamma_exp_tol(2e-29, r.arg),
                _ => unreachable!(),
            };
            if e.is_nan() || e > tol {
                fn_fails += 1;
                if fn_fails <= 10 {
                    failures.push(format!(
                        "{name} line {} z=({:e}, {:e}): got=({:e}, {:e}), ref=({:e}, {:e}), err={e:e}, tol={tol:e}",
                        r.line,
                        r.arg.re,
                        r.arg.im,
                        got.re.hi(),
                        got.im.hi(),
                        dd.0.0,
                        dd.1.0
                    ));
                }
            }
        }
        if fn_fails > 10 {
            failures.push(format!("{name}: ... ({fn_fails} total failures)"));
        }
    }
    assert!(checked > 14_000, "expected >14000 dd rows, got {checked}");
    assert!(
        failures.is_empty(),
        "complex xsref Df64 failures:\n{}",
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_xsref_where_mpmath_is_undefined() {
    let mut checked = 0usize;
    let mut failures = Vec::new();
    for name in COMPLEX_XSREF_NAMES {
        for r in complex_xsref_rows(name) {
            if r.dd.is_some() {
                continue;
            }
            checked += 1;
            let z = Complex::new(Df64::from(r.arg.re), Df64::from(r.arg.im));
            let got = eval_complex::<Df64>(name, z);
            let got64 = Complex::new(got.re.hi(), got.im.hi());
            let is_pole = r.arg.im == 0.0
                && r.arg.re.is_finite()
                && r.arg.re <= 0.0
                && r.arg.re == r.arg.re.floor();
            let is_nonfinite_in = !r.arg.re.is_finite() || !r.arg.im.is_finite();
            if is_pole || is_nonfinite_in {
                let e = extended_relative_error_complex(got64, r.desired);
                let tol = adjust_tolerance(r.tol);
                if e.is_nan() || e > tol {
                    failures.push(format!(
                        "{name} line {} z=({:e}, {:e}): got=({:e}, {:e}), desired=({:e}, {:e}), err={e:e}, tol={tol:e}",
                        r.line, r.arg.re, r.arg.im, got64.re, got64.im, r.desired.re, r.desired.im
                    ));
                }
            } else {
                // Finite non-pole inputs whose |Re(loggamma)| > 800 and |Im(loggamma)| > 1e10:
                // the magnitude overflows or underflows cleanly, while the quadrant of cos/sin
                // depends on bits beyond 106-bit precision. Verify overflow/underflow class.
                let desired_zero = r.desired.re == 0.0 && r.desired.im == 0.0;
                let desired_inf = r.desired.re.is_infinite() || r.desired.im.is_infinite();
                let ok = if desired_zero {
                    got64.re == 0.0 && got64.im == 0.0
                } else if desired_inf {
                    (got64.re.is_infinite() || got64.im.is_infinite())
                        && !got64.re.is_nan()
                        && !got64.im.is_nan()
                } else {
                    extended_relative_error_complex(got64, r.desired) <= adjust_tolerance(r.tol)
                };
                if !ok {
                    failures.push(format!(
                        "{name} line {} z=({:e}, {:e}): class mismatch got=({:e}, {:e}), desired=({:e}, {:e})",
                        r.line, r.arg.re, r.arg.im, got64.re, got64.im, r.desired.re, r.desired.im
                    ));
                }
            }
        }
    }
    assert!(checked > 0, "expected undefined/pole rows");
    assert!(
        failures.is_empty(),
        "complex xsref Df64 undefined-row failures:\n{}",
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_df64_specific_points() {
    let rows = complex_gamma_df64_rows();
    assert!(rows.len() >= 200);
    let mut failures = Vec::new();
    for r in &rows {
        let z = r.arg_as::<Df64>();
        let got = eval_complex::<Df64>(&r.func, z);
        let e = error_complex(got, (r.ref_re, r.ref_im), 0.0);
        let tol = match r.func.as_str() {
            "loggamma" | "digamma" => 1e-29,
            "gamma" | "rgamma" => gamma_exp_tol(2e-29, Complex::new(r.arg_re.0, r.arg_im.0)),
            _ => unreachable!(),
        };
        if e.is_nan() || e > tol {
            failures.push(format!(
                "{} line {} [{}] z=(({:e},{:e}), ({:e},{:e})): got=({:e},{:e}), ref=({:e},{:e}), err={e:e}, tol={tol:e}",
                r.func,
                r.line,
                r.kind,
                r.arg_re.0,
                r.arg_re.1,
                r.arg_im.0,
                r.arg_im.1,
                got.re.hi(),
                got.im.hi(),
                r.ref_re.0,
                r.ref_im.0
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "Df64-specific complex gamma failures:\n{}",
        failures.join("\n")
    );
}

fn check_xsf_regressions<T: Real>() {
    // 1. xsf/tests/xsf_tests/test_gamma.cpp: gamma complex on the real axis.
    for &(x, desired) in &[
        (-150.7, -2.029162431825101e-264),
        (-2.5, -0.9453087204829419),
        (150.7, 1.269878477586582e+262),
    ] {
        for &y in &[0.0_f64, -0.0_f64] {
            let out = complex::gamma(Complex::new(T::from_dd(x, 0.0), T::from_dd(y, 0.0)));
            let err = extended_relative_error(out.re.approx_f64(), desired);
            assert!(err <= 1e-14, "gamma({x}, {y}): err={err:e}");
            assert_eq!(out.im.approx_f64(), 0.0);
            assert_eq!(
                out.im.approx_f64().is_sign_negative(),
                y.is_sign_negative(),
                "gamma({x}, {y}) zero sign"
            );
        }
    }

    // 2. xsf/tests/scipy_special_tests/test_gamma.cpp: huge negative, positive real, balanced huge.
    for &(re, im) in &[
        (-8.98847e307, -10.0),
        (-8.98847e307, 1e-30),
        (-8.98847e307, 2.99808e154),
    ] {
        let out = complex::gamma(Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0)));
        assert_eq!(out.re.approx_f64(), 0.0, "gamma({re}, {im})");
        assert_eq!(out.im.approx_f64(), 0.0, "gamma({re}, {im})");
    }
    for &re in &[2.99808e154, 8.98847e307] {
        let out = complex::gamma(Complex::new(T::from_dd(re, 0.0), T::zero()));
        assert_eq!(out.re.approx_f64(), f64::INFINITY, "gamma({re}, 0)");
        assert_eq!(out.im.approx_f64(), 0.0, "gamma({re}, 0)");
    }
    for &im in &[2.99808e154_f64, -2.99808e154_f64] {
        let out = complex::gamma(Complex::new(
            T::from_dd(2.99808e154, 0.0),
            T::from_dd(im, 0.0),
        ));
        assert_eq!(out.re.approx_f64(), f64::NEG_INFINITY);
        assert_eq!(out.im.approx_f64(), f64::INFINITY.copysign(im));
    }

    // 3. xsf/tests/xsf_tests/test_loggamma.cpp: tiny imag near the real axis.
    for &(re, im, desired_im) in &[
        (1e100, 1e-300, 2.302585092994046e-298),
        (8.98846567431105e307, -1e-30, -7.090895657128241e-28),
    ] {
        let out = complex::loggamma(Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0)));
        let err = extended_relative_error(out.im.approx_f64(), desired_im);
        assert!(err <= 1e-15, "loggamma({re}, {im}).im: err={err:e}");
    }

    // 4. xsf/tests/xsf_tests/test_rgamma.cpp: rgamma complex on the real axis & huge underflow.
    for &(x, desired) in &[(-169.1, 7.016094122732882e+303), (-2.5, -1.057855469152043)] {
        for &y in &[0.0_f64, -0.0_f64] {
            let out = complex::rgamma(Complex::new(T::from_dd(x, 0.0), T::from_dd(y, 0.0)));
            let err = extended_relative_error(out.re.approx_f64(), desired);
            assert!(err <= 1e-14, "rgamma({x}, {y}): err={err:e}");
            assert_eq!(out.im.approx_f64(), 0.0);
            assert_eq!(
                out.im.approx_f64().is_sign_negative(),
                y.is_sign_negative(),
                "rgamma({x}, {y}) zero sign"
            );
        }
    }
    for &im in &[8.98847e307_f64, -8.98847e307_f64] {
        let out = complex::rgamma(Complex::new(
            T::from_dd(8.98847e307, 0.0),
            T::from_dd(im, 0.0),
        ));
        assert_eq!(out.re.approx_f64(), 0.0);
        assert_eq!(out.im.approx_f64(), 0.0);
        assert_eq!(
            out.im.approx_f64().is_sign_negative(),
            im.is_sign_negative()
        );
    }

    // 5. xsf/tests/xsf_tests/test_digamma.cpp: non-finite enumeration and gh-347.
    let vals = [1.5_f64, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    for &re in &vals {
        for &im in &vals {
            let r = complex::digamma(Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0)));
            if re == f64::INFINITY && im.is_finite() {
                assert_eq!(r.re.approx_f64(), f64::INFINITY);
                assert_eq!(r.im.approx_f64(), 0.0);
            } else if !re.is_finite() || !im.is_finite() {
                assert!(r.re.is_nan(), "digamma({re}, {im}).re should be NaN");
                assert!(r.im.is_nan(), "digamma({re}, {im}).im should be NaN");
            } else {
                assert!(r.re.is_finite() && r.im.is_finite());
            }
        }
    }
    for &im in &[0.0, 1.0, -1.0, 1e30] {
        let r = complex::digamma(Complex::new(T::infinity(), T::from_dd(im, 0.0)));
        assert_eq!(r.re.approx_f64(), f64::INFINITY);
        assert_eq!(r.im.approx_f64(), 0.0);
    }
    for &(re, im, dre, dim) in &[
        (-1e-300, 16.0, 2.7729143704671935, 1.6020463267948966),
        (-1e-300, -16.0, 2.7729143704671935, -1.6020463267948966),
    ] {
        let out = complex::digamma(Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0)));
        let err = extended_relative_error_complex(
            Complex::new(out.re.approx_f64(), out.im.approx_f64()),
            Complex::new(dre, dim),
        );
        assert!(err <= 2e-16, "gh-347 digamma({re}, {im}): err={err:e}");
    }

    // 6. Poles at 0, -1, -2: gamma/loggamma/digamma -> (NaN, NaN), rgamma -> (0, 0).
    for &n in &[0.0, -0.0, -1.0, -2.0, -10.0] {
        for &im in &[0.0, -0.0] {
            let z = Complex::new(T::from_dd(n, 0.0), T::from_dd(im, 0.0));
            let g = complex::gamma(z);
            let lg = complex::loggamma(z);
            let d = complex::digamma(z);
            let rg = complex::rgamma(z);
            assert!(g.re.is_nan() && g.im.is_nan(), "gamma({n}, {im})");
            assert!(lg.re.is_nan() && lg.im.is_nan(), "loggamma({n}, {im})");
            assert!(d.re.is_nan() && d.im.is_nan(), "digamma({n}, {im})");
            assert_eq!(rg.re.approx_f64(), 0.0, "rgamma({n}, {im})");
            assert_eq!(rg.im.approx_f64(), 0.0, "rgamma({n}, {im})");
        }
    }

    // 7. Non-finite inputs for gamma and rgamma always return (NaN, NaN).
    for &re in &vals {
        for &im in &vals {
            if re.is_finite() && im.is_finite() {
                continue;
            }
            let z = Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0));
            let g = complex::gamma(z);
            let rg = complex::rgamma(z);
            assert!(g.re.is_nan() && g.im.is_nan(), "gamma({re}, {im})");
            assert!(rg.re.is_nan() && rg.im.is_nan(), "rgamma({re}, {im})");
        }
    }
}

#[test]
fn xsf_complex_gamma_regressions() {
    check_xsf_regressions::<f64>();
    #[cfg(feature = "xprec")]
    check_xsf_regressions::<Df64>();
}

fn check_identities<T: Real>(tol: f64) {
    let points = [
        (0.3, 0.7),
        (-0.5, 1.2),
        (-3.25, -2.75),
        (5.5, -8.25),
        (25.5, 14.25),
    ];
    let one = Complex::new(T::one(), T::zero());
    for &(re, im) in &points {
        let z = Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0));
        // Recurrence: Γ(z + 1) = z Γ(z)
        let lhs = complex::gamma(z + one);
        let rhs = z * complex::gamma(z);
        let rel = ((lhs - rhs)
            .re
            .approx_f64()
            .hypot((lhs - rhs).im.approx_f64()))
            / rhs.re.approx_f64().hypot(rhs.im.approx_f64());
        assert!(rel < tol, "gamma recurrence at ({re}, {im}): rel={rel:e}");

        // Reciprocal: Γ(z) * rgamma(z) = 1
        let prod = complex::gamma(z) * complex::rgamma(z);
        let err = (prod.re - T::one())
            .approx_f64()
            .hypot(prod.im.approx_f64());
        assert!(err < tol, "gamma*rgamma at ({re}, {im}): err={err:e}");

        // Digamma recurrence: ψ(z + 1) = ψ(z) + 1/z
        let d_lhs = complex::digamma(z + one);
        let inv_z = one / z;
        let d_rhs = complex::digamma(z) + inv_z;
        let d_rel = ((d_lhs - d_rhs)
            .re
            .approx_f64()
            .hypot((d_lhs - d_rhs).im.approx_f64()))
            / d_rhs.re.approx_f64().hypot(d_rhs.im.approx_f64());
        assert!(
            d_rel < tol,
            "digamma recurrence at ({re}, {im}): rel={d_rel:e}"
        );

        // Conjugate symmetry: f(conj(z)) = conj(f(z))
        let zc = Complex::new(z.re, -z.im);
        for name in ["gamma", "loggamma", "rgamma", "digamma"] {
            let fz = eval_complex(name, z);
            let fzc = eval_complex(name, zc);
            let diff = (fzc.re - fz.re)
                .approx_f64()
                .hypot((fzc.im + fz.im).approx_f64());
            let scale = fz.re.approx_f64().hypot(fz.im.approx_f64()).max(1.0);
            assert!(
                diff / scale < tol,
                "conjugate symmetry {name} at ({re}, {im}): rel={:e}",
                diff / scale
            );
        }
    }

    // Branch cut conjugate symmetry for loggamma on (-inf, 0) with ±0.0 imag:
    // Im(loggamma(-0.5 + 0i)) = -π, Im(loggamma(-0.5 - 0i)) = +π;
    // Im(loggamma(-2.5 + 0i)) = -3π, Im(loggamma(-2.5 - 0i)) = +3π.
    for &(x, k_pi) in &[(-0.5_f64, -1.0_f64), (-1.5, -2.0), (-2.5, -3.0)] {
        let up = complex::loggamma(Complex::new(T::from_dd(x, 0.0), T::from_dd(0.0, 0.0)));
        let dn = complex::loggamma(Complex::new(T::from_dd(x, 0.0), T::from_dd(-0.0, 0.0)));
        let expected_im = T::from_dd(k_pi, 0.0) * T::PI();
        assert!(
            (up.im - expected_im).abs().approx_f64() < tol * 10.0,
            "loggamma({x} + 0i).im = {:e}, expected {:e}",
            up.im.approx_f64(),
            expected_im.approx_f64()
        );
        assert!(
            (dn.im + expected_im).abs().approx_f64() < tol * 10.0,
            "loggamma({x} - 0i).im = {:e}, expected {:e}",
            dn.im.approx_f64(),
            (-expected_im).approx_f64()
        );
        assert!((up.re - dn.re).abs().approx_f64() < tol * 10.0);
    }
}

#[test]
fn complex_identities_and_branch_cuts() {
    check_identities::<f64>(1e-13);
    #[cfg(feature = "xprec")]
    check_identities::<Df64>(1e-29);
}

#[test]
fn comparator_rejects_bad_results() {
    // extended_relative_error_complex must reject wrong value, wrong class, and NaN/Inf mismatches.
    let finite = Complex::new(1.25, -0.75);
    assert_eq!(extended_relative_error_complex(finite, finite), 0.0);
    assert!(extended_relative_error_complex(Complex::new(1.26, -0.75), finite) > 5e-3);
    assert!(extended_relative_error_complex(Complex::new(f64::NAN, -0.75), finite).is_infinite());
    assert!(extended_relative_error_complex(Complex::new(f64::INFINITY, -0.75), finite) > 1e300);
    assert_eq!(
        extended_relative_error_complex(
            Complex::new(f64::NAN, f64::NAN),
            Complex::new(f64::NAN, f64::NAN)
        ),
        0.0
    );
    // Zero reference normalized by smallest subnormal rejects nonzero value.
    let tiny = Complex::new(f64::from_bits(0x19e0f), 0.0);
    assert!(
        extended_relative_error_complex(Complex::new(0.0, 0.0), tiny) >= 0.99,
        "subnormal reference must reject 0"
    );

    #[cfg(feature = "xprec")]
    {
        let r = ((1.25, 0.0), (-0.75, 0.0));
        assert!(error_complex(Complex::new(Df64::from(1.26), Df64::from(-0.75)), r, 0.0) > 5e-3);
        assert!(error_complex(
            Complex::new(Df64::from(f64::INFINITY), Df64::from(-0.75)),
            r,
            0.0
        )
        .is_infinite());
        assert!(error_complex(
            Complex::new(Df64::from(f64::NAN), Df64::from(-0.75)),
            r,
            0.0
        )
        .is_infinite());
    }
}

/// Sections of `test_digamma.cpp`, "digamma non-finite complex inputs"
/// (`double` instance; scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d,
/// BSD-3-Clause). The `float` instance has no counterpart here.
// Upstream keeps these digits.
#[allow(clippy::approx_constant)]
fn xsf_digamma_non_finite<T: Real>() {
    let eval = |re: f64, im: f64| {
        let r = complex::digamma(Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0)));
        (r.re.approx_f64(), r.im.approx_f64())
    };
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    // "+inf real -> +inf + 0j"
    for im in [0.0, 1.0, -1.0, 1e30] {
        assert_eq!(eval(inf, im), (inf, 0.0), "digamma(inf, {im})");
    }
    // "-inf real -> NaN", "imag inf -> NaN", "any NaN component -> NaN"
    for (re, im) in [
        (-inf, 0.0),
        (-inf, 1.0),
        (-inf, -1e30),
        (0.0, inf),
        (0.0, -inf),
        (1.0, inf),
        (-1.0, -inf),
        (inf, inf),
        (-inf, inf),
        (inf, -inf),
        (nan, 0.0),
        (0.0, nan),
        (nan, nan),
        (nan, 1.0),
        (1.0, nan),
        (nan, inf),
        (inf, nan),
        (-inf, nan),
    ] {
        let (r, i) = eval(re, im);
        assert!(r.is_nan() && i.is_nan(), "digamma({re}, {im}) = ({r}, {i})");
    }
    // "finite inputs still work"
    assert!((eval(1.0, 0.0).0 - -0.5772156649015329).abs() <= 1e-6);
    assert!((eval(2.0, 0.0).0 - 0.4227843350984671).abs() <= 1e-6);
    let (r, i) = eval(1.0, 1.0);
    assert!(r.is_finite() && i.is_finite());
}

#[test]
fn xsf_digamma_non_finite_inputs() {
    xsf_digamma_non_finite::<f64>();
    #[cfg(feature = "xprec")]
    xsf_digamma_non_finite::<Df64>();
}
