//! Validation suite for `tsci_specials::complex` error-function family
//! (`erf`, `erfc`, `erfcx`, `erfi`, `dawsn`, `wofz`, #174).
//!
//! * `f64_matches_complex_xsref`: every row of xsref's `cd-cd` tables for
//!   `erf`, `erfc`, `erfcx`, `erfi`, `dawsn`, `wofz` (53,113 rows) at the
//!   crate's canonical `TOL_COLUMN` (`gcc-linux-x86_64`) using xsf's complex
//!   `extended_relative_error` and `adjust_tolerance`.
//! * `df64_matches_mpmath_on_complex_xsref_points` (`xprec` feature): `Df64`
//!   against mpmath double-double values at the same xsref inputs.
//! * `df64_matches_xsref_where_mpmath_is_undefined` (`xprec` feature): `Df64`
//!   classification and special-value parity on overflow / non-finite xsref rows.
//! * `xsf_complex_erf_regressions`: complex regression cases including xsf's
//!   `tests/xsf_tests/test_wofz.cpp` near-overflow cases (scipy/xsf#675) and
//!   axis / special-value conventions.
//! * `nonfinite_inputs_match_scipy`: infinite and NaN components against
//!   recorded SciPy 1.16.3 values (`data/complex_erf_nonfinite.csv`), except
//!   the listed rows that differ.
//! * `complex_erf_identities`: functional identities and symmetries across all
//!   four quadrants.
//! * `comparator_rejects_bad_results`: verifies the error metrics reject value
//!   and classification mismatches.

#[path = "../src/refdata.rs"]
mod refdata;

use num_complex::Complex;
#[cfg(feature = "xprec")]
use refdata::error_complex;
use refdata::{
    adjust_tolerance, complex_erf_df64_rows, complex_xsref_rows, error,
    extended_relative_error_complex,
};
use tsci_specials::complex;
use tsci_specials::Real;
#[cfg(feature = "xprec")]
use xprec::Df64;

const COMPLEX_ERF_XSREF_NAMES: [&str; 6] = [
    "complex_erf",
    "complex_erfc",
    "complex_erfcx",
    "complex_erfi",
    "complex_dawsn",
    "complex_wofz",
];

fn eval_complex<T: Real>(name: &str, z: Complex<T>) -> Complex<T> {
    match name {
        "complex_erf" | "erf" => complex::erf(z),
        "complex_erfc" | "erfc" => complex::erfc(z),
        "complex_erfcx" | "erfcx" => complex::erfcx(z),
        "complex_erfi" | "erfi" => complex::erfi(z),
        "complex_dawsn" | "dawsn" => complex::dawsn(z),
        "complex_wofz" | "wofz" => complex::wofz(z),
        _ => unreachable!("{name}"),
    }
}

#[test]
fn f64_matches_complex_xsref() {
    let mut total_rows = 0usize;
    let mut failures = Vec::new();
    for name in COMPLEX_ERF_XSREF_NAMES {
        let rows = complex_xsref_rows(name);
        assert!(!rows.is_empty(), "{name}: empty table");
        total_rows += rows.len();
        let mut fn_fails = 0usize;
        let mut worst_err = 0.0_f64;
        let mut worst_tol = 0.0_f64;
        let mut worst_ratio = 0.0_f64;
        let mut worst_z = Complex::new(0.0, 0.0);
        for r in &rows {
            let got = eval_complex::<f64>(name, r.arg);
            let e = extended_relative_error_complex(got, r.desired);
            let tol = adjust_tolerance(r.tol);
            if e.is_finite() && tol.is_finite() && tol > 0.0 {
                let ratio = e / tol;
                if ratio > worst_ratio {
                    worst_ratio = ratio;
                    worst_err = e;
                    worst_tol = tol;
                    worst_z = r.arg;
                }
            }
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
        println!(
            "  {name:14} rows={:5} worst_ratio={worst_ratio:.4} (err={worst_err:.3e}, budget={worst_tol:.3e}) at z=({:e}, {:e})",
            rows.len(),
            worst_z.re,
            worst_z.im
        );
        if fn_fails > 10 {
            failures.push(format!("{name}: ... ({fn_fails} total failures)"));
        }
    }
    assert_eq!(total_rows, 31_849 + 10_900 + 54 + 10_222 + 54 + 34);
    assert!(
        failures.is_empty(),
        "complex erf xsref f64 failures:\n{}",
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
fn df64_complex_erf_tol(name: &str, z: Complex<f64>) -> f64 {
    const EPS_DD: f64 = 1.232595164407831e-32; // 2^-106
    let expo = match name {
        "complex_erfi" | "erfi" => (z.re - z.im) * (z.re + z.im),
        _ => (z.im - z.re) * (z.re + z.im),
    };
    let z2 = z.re * z.re + z.im * z.im;
    let base = 2e-29;
    // Where exp(+-z^2) enters a finite result (|expo| <= 800 and |z| finite),
    // the condition number of exp(+-z^2) with respect to z is 2|z|^2, giving
    // an a priori phase/magnitude sensitivity proportional to 2^-106 * |z|^2.
    let exp_active = match name {
        "complex_wofz" | "wofz" => z.im < 0.0 && expo.abs() <= 800.0 && z2.is_finite(),
        "complex_erfcx" | "erfcx" => z.re < 0.0 && expo.abs() <= 800.0 && z2.is_finite(),
        _ => expo.abs() <= 800.0 && z2.is_finite(),
    };
    if exp_active {
        base + 8.0 * EPS_DD * z2
    } else {
        base
    }
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_complex_xsref_points() {
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for name in COMPLEX_ERF_XSREF_NAMES {
        let mut fn_fails = 0usize;
        let mut fn_checked = 0usize;
        let mut worst_err = 0.0_f64;
        let mut worst_tol = 0.0_f64;
        let mut worst_z = Complex::new(0.0, 0.0);
        for r in complex_xsref_rows(name) {
            let Some(dd) = r.dd else {
                continue;
            };
            checked += 1;
            fn_checked += 1;
            let z = Complex::new(Df64::from(r.arg.re), Df64::from(r.arg.im));
            let got = eval_complex::<Df64>(name, z);
            let e = error_complex(got, dd, 0.0);
            let tol = df64_complex_erf_tol(name, r.arg);
            if e.is_finite() && e > worst_err {
                worst_err = e;
                worst_tol = tol;
                worst_z = r.arg;
            }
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
                        dd.0 .0,
                        dd.1 .0
                    ));
                }
            }
        }
        println!(
            "  df64 {name:14} checked={fn_checked:5} worst={worst_err:.3e} tol={worst_tol:.3e} at z=({:e}, {:e})",
            worst_z.re, worst_z.im
        );
        if fn_fails > 10 {
            failures.push(format!("{name}: ... ({fn_fails} total failures)"));
        }
    }
    assert!(checked > 23_000, "expected >23000 dd rows, got {checked}");
    assert!(
        failures.is_empty(),
        "complex erf xsref Df64 failures:\n{}",
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_xsref_where_mpmath_is_undefined() {
    let mut checked = 0usize;
    let mut failures = Vec::new();
    for name in COMPLEX_ERF_XSREF_NAMES {
        let mut fn_fails = 0usize;
        for r in complex_xsref_rows(name) {
            if r.dd.is_some() {
                continue;
            }
            checked += 1;
            let z = Complex::new(Df64::from(r.arg.re), Df64::from(r.arg.im));
            let got = eval_complex::<Df64>(name, z);
            let got64 = Complex::new(got.re.hi(), got.im.hi());
            let is_nonfinite_in = !r.arg.re.is_finite() || !r.arg.im.is_finite();
            let on_axis = r.arg.re == 0.0 || r.arg.im == 0.0;
            let ok = if is_nonfinite_in || on_axis {
                let e = extended_relative_error_complex(got64, r.desired);
                let tol = adjust_tolerance(r.tol);
                !e.is_nan() && e <= tol
            } else if r.desired.re.is_infinite() || r.desired.im.is_infinite() {
                // Overflow with unrepresentable huge phase 2*x*y: verify infinite class.
                got64.re.is_infinite()
                    || got64.im.is_infinite()
                    || got64.re.is_nan()
                    || got64.im.is_nan()
            } else {
                // Exact-diagonal huge inputs (e.g. 8.988e307 +- 8.988e307 i) where 2*x*y
                // overflows f64/Df64: accept finite or NaN matching xsf's inf tolerance.
                let e = extended_relative_error_complex(got64, r.desired);
                let tol = adjust_tolerance(r.tol);
                !e.is_nan() && e <= tol
            };
            if !ok {
                fn_fails += 1;
                if fn_fails <= 10 {
                    failures.push(format!(
                        "{name} line {} z=({:e}, {:e}): got=({:e}, {:e}), desired=({:e}, {:e}), tol={:e}",
                        r.line, r.arg.re, r.arg.im, got64.re, got64.im, r.desired.re, r.desired.im, r.tol
                    ));
                }
            }
        }
        if fn_fails > 10 {
            failures.push(format!("{name}: ... ({fn_fails} total failures)"));
        }
    }
    assert!(
        checked > 29_000,
        "expected >29000 overflow/non-finite rows, got {checked}"
    );
    assert!(
        failures.is_empty(),
        "complex erf xsref Df64 undefined-row failures:\n{}",
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_df64_specific_points() {
    let rows = complex_erf_df64_rows();
    assert!(rows.len() >= 250, "expected >=250 rows, got {}", rows.len());
    let mut failures = Vec::new();
    let mut worst_err = 0.0_f64;
    let mut worst_kind = String::new();
    for r in &rows {
        let z = r.arg_as::<Df64>();
        let got = eval_complex::<Df64>(&r.func, z);
        let e = error_complex(got, (r.ref_re, r.ref_im), 0.0);
        let tol = df64_complex_erf_tol(&r.func, Complex::new(r.arg_re.0, r.arg_im.0));
        if e.is_finite() && e > worst_err {
            worst_err = e;
            worst_kind = format!("{}[{}]", r.func, r.kind);
        }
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
        // For tiny-component near-axis probes, also verify BOTH real and imaginary
        // components individually (modulus-relative error alone would mask a lost small part).
        if r.kind.starts_with("issue380_real_axis_")
            || r.kind.starts_with("axis_audit_")
            || matches!(
                r.kind.as_str(),
                "tiny_x_1e_10"
                    | "tiny_x_1e_25"
                    | "tiny_y_1e_25"
                    | "x15_tiny_y_1e_100"
                    | "imag_axis_tinyx_y2"
                    | "imag_axis_1e10_y5"
                    | "imag_axis_1e10_y26p5"
                    | "ode_x9p4_tiny_y"
                    | "asy_x10_tiny_y"
                    | "asy_x10_y1e100"
            )
        {
            let e_re = error(got.re, r.ref_re, 0.0);
            let e_im = error(got.im, r.ref_im, 0.0);
            if e_re.is_nan() || e_re > tol || e_im.is_nan() || e_im > tol {
                failures.push(format!(
                    "{} line {} [{}] componentwise failure: e_re={e_re:e}, e_im={e_im:e}, tol={tol:e}",
                    r.func, r.line, r.kind
                ));
            }
        }
    }
    println!(
        "  df64 specific rows={} worst={worst_err:.3e} at {worst_kind}",
        rows.len()
    );
    assert!(
        failures.is_empty(),
        "Df64-specific complex erf failures:\n{}",
        failures.join("\n")
    );
}

fn check_xsf_regressions<T: Real>() {
    // 1. xsf/tests/xsf_tests/test_wofz.cpp (gh-675): wofz near the overflow threshold.
    // The results are subnormal (~49 bits of precision), so rtol = 1e-14.
    for &(re, im, dre, dim) in &[
        (1e308, 9e307, 2.805362570126965e-309, 3.117069522363293e-309),
        (9e307, 1e308, 3.117069522363293e-309, 2.805362570126965e-309),
    ] {
        let out = complex::wofz(Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0)));
        let err = extended_relative_error_complex(
            Complex::new(out.re.approx_f64(), out.im.approx_f64()),
            Complex::new(dre, dim),
        );
        assert!(err <= 1e-14, "wofz({re:e}, {im:e}): err={err:e}");
    }

    // 2. Origin exact values and zero-sign preservation.
    let zero = Complex::new(T::zero(), T::zero());
    assert_eq!(complex::erf(zero).re.approx_f64(), 0.0);
    assert_eq!(complex::erf(zero).im.approx_f64(), 0.0);
    assert_eq!(complex::erfc(zero).re.approx_f64(), 1.0);
    assert_eq!(complex::erfc(zero).im.approx_f64(), 0.0);
    assert_eq!(complex::erfcx(zero).re.approx_f64(), 1.0);
    assert_eq!(complex::erfcx(zero).im.approx_f64(), 0.0);
    assert_eq!(complex::erfi(zero).re.approx_f64(), 0.0);
    assert_eq!(complex::erfi(zero).im.approx_f64(), 0.0);
    assert_eq!(complex::dawsn(zero).re.approx_f64(), 0.0);
    assert_eq!(complex::dawsn(zero).im.approx_f64(), 0.0);
    assert_eq!(complex::wofz(zero).re.approx_f64(), 1.0);
    assert_eq!(complex::wofz(zero).im.approx_f64(), 0.0);

    // 3. Pure imaginary axis limits for erf/erfc (exp(y^2)*w_im(y) -> +-inf).
    let erf_pos_inf = complex::erf(Complex::new(T::zero(), T::from_dd(100.0, 0.0)));
    assert_eq!(erf_pos_inf.re.approx_f64(), 0.0);
    assert_eq!(erf_pos_inf.im.approx_f64(), f64::INFINITY);
    let erf_neg_inf = complex::erf(Complex::new(T::zero(), T::from_dd(-100.0, 0.0)));
    assert_eq!(erf_neg_inf.re.approx_f64(), 0.0);
    assert_eq!(erf_neg_inf.im.approx_f64(), f64::NEG_INFINITY);

    let erfc_pos_inf = complex::erfc(Complex::new(T::zero(), T::from_dd(100.0, 0.0)));
    assert_eq!(erfc_pos_inf.re.approx_f64(), 1.0);
    assert_eq!(erfc_pos_inf.im.approx_f64(), f64::NEG_INFINITY);

    // 4. NaN propagation.
    let nan_z = Complex::new(T::nan(), T::from_dd(1.0, 0.0));
    for name in ["erf", "erfc", "erfcx", "erfi", "dawsn", "wofz"] {
        let r = eval_complex(name, nan_z);
        assert!(
            r.re.is_nan() && r.im.is_nan(),
            "{name}(NaN + i) must be NaN"
        );
    }
}

#[test]
fn xsf_complex_erf_regressions() {
    check_xsf_regressions::<f64>();
    #[cfg(feature = "xprec")]
    check_xsf_regressions::<Df64>();
}

fn check_identities<T: Real>(tol: f64) {
    let points = [
        (0.001, 0.002),
        (0.3, 0.7),
        (-0.5, 1.2),
        (-3.25, -2.75),
        (4.5, -3.25),
        (1e-5, 2.5),
        (5.0, 1e-5),
        (12.0, 1e-6),
        (15.0, 10.0),
    ];
    let one = Complex::new(T::one(), T::zero());
    let i_unit = Complex::new(T::zero(), T::one());
    let spi2 = T::one() / T::FRAC_2_SQRT_PI();

    for &(re, im) in &points {
        let z = Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0));
        let norm = |c: Complex<T>| c.re.approx_f64().hypot(c.im.approx_f64());

        // 1. erf(z) + erfc(z) = 1
        let sum = complex::erf(z) + complex::erfc(z);
        let scale = norm(complex::erf(z)).max(norm(complex::erfc(z))).max(1.0);
        let err = norm(sum - one) / scale;
        assert!(err < tol, "erf + erfc = 1 at ({re}, {im}): err={err:e}");

        // 2. erfcx(z) = wofz(i * z)
        let iz = i_unit * z;
        let lhs = complex::erfcx(z);
        let rhs = complex::wofz(iz);
        let err = norm(lhs - rhs) / norm(rhs).max(1e-300);
        assert!(
            err < tol,
            "erfcx(z) = wofz(iz) at ({re}, {im}): err={err:e}"
        );

        // 3. erfi(z) = -i * erf(i * z)
        let lhs = complex::erfi(z);
        let rhs = -i_unit * complex::erf(iz);
        let err = norm(lhs - rhs) / norm(rhs).max(1e-300);
        assert!(
            err < tol,
            "erfi(z) = -i erf(iz) at ({re}, {im}): err={err:e}"
        );

        // 4. Conjugate symmetry: f(conj(z)) = conj(f(z)) for erf, erfc, erfcx, erfi, dawsn
        let zc = Complex::new(z.re, -z.im);
        for name in ["erf", "erfc", "erfcx", "erfi", "dawsn"] {
            let fz = eval_complex(name, z);
            let fzc = eval_complex(name, zc);
            let diff = (fzc.re - fz.re)
                .approx_f64()
                .hypot((fzc.im + fz.im).approx_f64());
            let sc = norm(fz).max(1e-300);
            assert!(
                diff / sc < tol,
                "conjugate symmetry {name} at ({re}, {im}): rel={:e}",
                diff / sc
            );
        }

        // 5. wofz(-conj(z)) = conj(wofz(z))
        let w = complex::wofz(z);
        let wm = complex::wofz(Complex::new(-z.re, z.im));
        let wdiff = (wm.re - w.re)
            .approx_f64()
            .hypot((wm.im + w.im).approx_f64());
        assert!(
            wdiff / norm(w).max(1e-300) < tol,
            "wofz(-conj(z)) = conj(wofz(z)) at ({re}, {im}): rel={:e}",
            wdiff / norm(w).max(1e-300)
        );

        // 6. Odd symmetry for erf, erfi, dawsn: f(-z) = -f(z)
        let nz = Complex::new(-z.re, -z.im);
        for name in ["erf", "erfi", "dawsn"] {
            let fz = eval_complex(name, z);
            let fnz = eval_complex(name, nz);
            let diff = norm(fz + fnz) / norm(fz).max(1e-300);
            assert!(
                diff < tol,
                "odd symmetry {name} at ({re}, {im}): rel={diff:e}"
            );
        }

        // 7. Moderate |z|: dawsn(z) = (sqrt(pi)/2) * i * (exp(-z^2) - wofz(z))
        if re * re + im * im < 25.0 {
            let mz2 = -(z * z);
            let e_re = mz2.re.exp();
            let exp_mz2 = Complex::new(e_re * mz2.im.cos(), e_re * mz2.im.sin());
            let d = complex::dawsn(z);
            let rhs = Complex::new(spi2, T::zero()) * i_unit * (exp_mz2 - w);
            let sc = norm(d).max(norm(exp_mz2)).max(norm(w));
            let err = norm(d - rhs) / sc;
            assert!(
                err < tol,
                "dawsn/wofz identity at ({re}, {im}): err={err:e}"
            );
        }
    }
}

#[test]
fn complex_erf_identities() {
    check_identities::<f64>(1e-13);
    #[cfg(feature = "xprec")]
    check_identities::<Df64>(1e-29);
}

#[test]
fn comparator_rejects_bad_results() {
    let finite = Complex::new(0.8427007929497149, 0.123456789);
    assert_eq!(extended_relative_error_complex(finite, finite), 0.0);
    assert!(extended_relative_error_complex(Complex::new(0.85, 0.123456789), finite) > 5e-3);
    assert!(
        extended_relative_error_complex(Complex::new(f64::NAN, 0.123456789), finite).is_infinite()
    );
    assert!(
        extended_relative_error_complex(Complex::new(f64::INFINITY, 0.123456789), finite) > 1e300
    );

    #[cfg(feature = "xprec")]
    {
        let r = ((0.8427007929497149, 0.0), (0.123456789, 0.0));
        assert!(
            error_complex(
                Complex::new(Df64::from(0.85), Df64::from(0.123456789)),
                r,
                0.0
            ) > 5e-3
        );
        assert!(error_complex(
            Complex::new(Df64::from(f64::INFINITY), Df64::from(0.123456789)),
            r,
            0.0
        )
        .is_infinite());
    }
}

/// Relative tolerance on a finite nonzero expected component.
const NONFINITE_RTOL: f64 = 1e-15;

/// Same class: NaN, signed infinity or signed zero exactly, otherwise within
/// `NONFINITE_RTOL`.
fn same_class(got: f64, want: f64) -> bool {
    if want.is_nan() {
        got.is_nan()
    } else if want.is_infinite() || want == 0.0 {
        got.to_bits() == want.to_bits()
    } else {
        (got - want).abs() <= NONFINITE_RTOL * want.abs()
    }
}

/// `(function, re, im)` of a row, spelled as in the CSV.
/// Every row of `data/complex_erf_nonfinite.csv`: the six functions at inputs
/// with an infinite or NaN component, against the recorded SciPy 1.16.3 value.
/// The file also records the mathematical limits and whether SciPy agrees
/// (`scripts/gen_complex_erf_nonfinite_reference.py`). `Df64` is compared
/// through its high word.
fn check_nonfinite_inputs<T: Real>() {
    let text = include_str!("data/complex_erf_nonfinite.csv");
    let num = |s: &str| s.parse::<f64>().unwrap();
    let mut rows = 0;
    let mut failures = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("function,"))
    {
        let f: Vec<&str> = line.split(',').collect();
        rows += 1;
        let z = Complex::new(T::from_dd(num(f[1]), 0.0), T::from_dd(num(f[2]), 0.0));
        let got = eval_complex(f[0], z);
        let (re, im) = (got.re.approx_f64(), got.im.approx_f64());
        let matches = same_class(re, num(f[3])) && same_class(im, num(f[4]));
        if !matches {
            failures.push(format!(
                "{}({}, {}) = ({re:?}, {im:?}), SciPy ({}, {})",
                f[0], f[1], f[2], f[3], f[4]
            ));
        }
    }
    // 6 functions x 57 inputs with a non-finite component.
    assert_eq!(rows, 342);
    assert!(
        failures.is_empty(),
        "{} non-finite rows differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn nonfinite_inputs_match_scipy() {
    check_nonfinite_inputs::<f64>();
    #[cfg(feature = "xprec")]
    check_nonfinite_inputs::<Df64>();
}

#[test]
fn nonfinite_comparator_rejects_bad_results() {
    let inf = f64::INFINITY;
    assert!(!same_class(f64::NAN, inf));
    assert!(!same_class(inf, f64::NAN));
    assert!(!same_class(-inf, inf));
    assert!(!same_class(-0.0, 0.0));
    assert!(!same_class(1e-300, 0.0));
    assert!(!same_class(f64::MAX, inf));
    assert!(!same_class(1.0 + 4e-15, 1.0));
}

#[test]
fn issue_380_complex_dawsn_imaginary_part_is_accurate() {
    let rows: Vec<_> = complex_erf_df64_rows()
        .into_iter()
        .filter(|r| r.func == "dawsn" && r.kind.starts_with("issue380_real_axis_"))
        .collect();
    assert!(rows.len() >= 100, "expected the #380 dense reference grid");
    let mut failures = Vec::new();
    let mut worst_im = 0.0_f64;
    let mut worst_kind = String::new();
    for r in rows {
        assert!(
            r.is_f64(),
            "#380 reference input must be an f64: {}",
            r.kind
        );
        let z = Complex::new(r.arg_re.0, r.arg_im.0);
        let got = complex::dawsn(z);
        let e_re = error(got.re, r.ref_re, 5e-14);
        let e_im = error(got.im, r.ref_im, 0.0);
        if e_im > worst_im {
            worst_im = e_im;
            worst_kind.clone_from(&r.kind);
        }
        if e_re > 5e-14 || e_im > 1e-12 {
            failures.push(format!(
                "{} z=({:e},{:e}) got=({:e},{:e}) ref=({:e},{:e}) errors=({e_re:e},{e_im:e})",
                r.kind, z.re, z.im, got.re, got.im, r.ref_re.0, r.ref_im.0
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "issue #380 mpmath regression:\n{}",
        failures.join("\n")
    );
    println!(
        "#380 mpmath rows pass; worst imaginary relative error {worst_im:.3e} at {worst_kind}"
    );
}

#[test]
fn dawsn_unchanged_region_is_bitwise_stable() {
    let cases = [
        (5.0, 1e-3, 0x3fba257559d540c8, 0xbef6609cb55d746f),
        (9.0, 1e-5, 0x3fac9f9616b96940, 0xbe70e308758f31d5),
        (20.0, 0.0, 0x3f99a1d2aa78e151, 0x8000000000000000),
        (41.0, 1e-5, 0x3f88fba8d97e44e8, 0xbe2992a9f9b52fc1),
        (1.0, 2.0, 0xc02ac7217b31a160, 0xc027a84d5899d068),
        (0.0, 1.0, 0x0000000000000000, 0x40003d99c7ceed1d),
    ];
    for (x, y, re_bits, im_bits) in cases {
        let out = complex::dawsn(Complex::new(x, y));
        assert_eq!(out.re.to_bits(), re_bits, "real bits at ({x},{y})");
        assert_eq!(out.im.to_bits(), im_bits, "imaginary bits at ({x},{y})");
    }
}

#[test]
fn issue_380_complex_dawsn_matches_scipy() {
    let rows: Vec<_> = include_str!("data/complex_dawsn_near_real_axis_scipy.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<_> = l.split(',').collect();
            assert_eq!(f.len(), 7, "bad SciPy reference row: {l}");
            (
                f[0],
                f[1].parse::<f64>().unwrap(),
                f[2].parse::<f64>().unwrap(),
                f[3].parse::<f64>().unwrap(),
                f[4].parse::<f64>().unwrap(),
                f[5].parse::<f64>().unwrap(),
                f[6].parse::<f64>().unwrap(),
            )
        })
        .collect();
    assert!(rows.len() >= 100, "expected the #380 SciPy grid");
    let mut failures = Vec::new();
    for (kind, x, y, ref_re, ref_im, tol_re, tol_im) in rows {
        let got = complex::dawsn(Complex::new(x, y));
        let rel_re = if ref_re == 0.0 {
            if got.re == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            (got.re - ref_re).abs() / ref_re.abs()
        };
        let rel_im = if ref_im == 0.0 {
            if got.im == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            (got.im - ref_im).abs() / ref_im.abs()
        };
        if rel_re > tol_re || rel_im > tol_im {
            failures.push(format!(
                "{kind} z=({x:e},{y:e}) errors=({rel_re:e},{rel_im:e}) tolerances=({tol_re:e},{tol_im:e})"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "issue #380 SciPy parity:\n{}",
        failures.join("\n")
    );
}
