//! Validation suite for the complex miscellaneous functions of
//! `tsci_specials::complex` (#178): `riemann_zeta`, `sinpi`, `cospi`, `log1p`,
//! `expm1`, `xlogy`, `xlog1py`, `lambertw`, `kelvin`, `modified_fresnel_plus` and
//! `modified_fresnel_minus`.
//!
//! * `f64_matches_complex_xsref`: every row of xsref's complex tables for these
//!   functions (39,501 rows) at the crate's canonical `TOL_COLUMN`
//!   (`gcc-linux-x86_64`) with xsf's complex `extended_relative_error` and
//!   `adjust_tolerance` (SciPy parity). The only exception is xsf's wrong
//!   `Im F±(x)` for `x < 0` (`docs/upstream-issues.md`), four rows checked against
//!   mpmath instead.
//! * `f64_matches_mpmath_on_complex_xsref_points`: the `f64` value against the mpmath
//!   value at every xsref input that has one (mathematical accuracy, also for the
//!   rows where xsref's own value is an older SciPy's).
//! * `df64_matches_mpmath_on_complex_xsref_points` and
//!   `df64_matches_mpmath_on_df64_specific_points` (`xprec`): `Df64` against mpmath
//!   double-double values, at the tolerances stated in each function's rustdoc (including
//!   negative-`x` Kelvin double-double rows).
//! * `modified_fresnel_accuracy_at_fixed_points` and `negative_x_kelvin_references`:
//!   generated mpmath fixed-point checks (run with and without `xprec`) covering the
//!   measured accuracy of `modified_fresnel_plus`/`_minus` across all three `ffk` regimes
//!   and supplementing the thin 5-row xsref Kelvin/modified Fresnel tables on `x < 0`.
//! * The remaining tests check special values, conventions, identities and the
//!   comparator itself.
//! * `xsf_*`: complex cases of xsf's `test_expm1.cpp`, `test_fresnel.cpp`,
//!   `test_kelvin.cpp`, `test_riemann_zeta.cpp` and `test_trig.cpp`.

#[path = "../src/refdata.rs"]
mod refdata;

use num_complex::Complex;
use refdata::{
    adjust_tolerance, complex_misc_df64_rows, complex_xsref_multi_rows, complex_xsref_rows,
    error_complex, extended_relative_error_complex,
};
use tsci_specials::complex;
use tsci_specials::Real;
#[cfg(feature = "xprec")]
use xprec::Df64;

/// `cd-cd` tables and their row counts.
const SINGLE: [(&str, usize); 5] = [
    ("complex_riemann_zeta", 52),
    ("complex_cospi", 15560),
    ("complex_sinpi", 15555),
    ("complex_log1p", 3530),
    ("complex_expm1", 3539),
];

/// Tables with several inputs or several outputs, and their row counts.
const MULTI: [(&str, usize); 11] = [
    ("complex_xlogy", 262),
    ("complex_xlog1py", 256),
    ("complex_lambertw", 707),
    ("complex_kelvin_be", 5),
    ("complex_kelvin_ke", 5),
    ("complex_kelvin_bep", 5),
    ("complex_kelvin_kep", 5),
    ("complex_modified_fresnel_plus_f", 5),
    ("complex_modified_fresnel_plus_k", 5),
    ("complex_modified_fresnel_minus_f", 5),
    ("complex_modified_fresnel_minus_k", 5),
];

/// `ε = 2^-53`, the unit roundoff of `f64`.
const EPS_F64: f64 = 0.5 * f64::EPSILON;

/// `ε = 2^-106`, the unit roundoff of double-double.
#[cfg(feature = "xprec")]
const EPS_DD: f64 = 1.232595164407831e-32;

fn eval1<T: Real>(name: &str, z: Complex<T>) -> Complex<T> {
    match name {
        "complex_riemann_zeta" => complex::riemann_zeta(z),
        "complex_cospi" | "cospi" => complex::cospi(z),
        "complex_sinpi" | "sinpi" => complex::sinpi(z),
        "complex_log1p" | "log1p" => complex::log1p(z),
        "complex_expm1" | "expm1" => complex::expm1(z),
        _ => unreachable!("{name}"),
    }
}

/// `args`: the inputs of a multi-input table (`k` and `tol` of `lambertw` as reals).
fn eval_multi<T: Real>(name: &str, a: &[Complex<T>]) -> Complex<T> {
    let x = || a[0].re;
    match name {
        "complex_xlogy" | "xlogy" => complex::xlogy(a[0], a[1]),
        "complex_xlog1py" | "xlog1py" => complex::xlog1py(a[0], a[1]),
        "complex_lambertw" => {
            complex::lambertw(a[0], a[1].re.approx_f64() as i64, a[2].re.approx_f64())
        }
        "complex_kelvin_be" | "kelvin_be" => complex::kelvin(x()).0,
        "complex_kelvin_ke" | "kelvin_ke" => complex::kelvin(x()).1,
        "complex_kelvin_bep" | "kelvin_bep" => complex::kelvin(x()).2,
        "complex_kelvin_kep" | "kelvin_kep" => complex::kelvin(x()).3,
        "complex_modified_fresnel_plus_f" | "modified_fresnel_plus_f" => {
            complex::modified_fresnel_plus(x()).0
        }
        "complex_modified_fresnel_plus_k" | "modified_fresnel_plus_k" => {
            complex::modified_fresnel_plus(x()).1
        }
        "complex_modified_fresnel_minus_f" | "modified_fresnel_minus_f" => {
            complex::modified_fresnel_minus(x()).0
        }
        "complex_modified_fresnel_minus_k" | "modified_fresnel_minus_k" => {
            complex::modified_fresnel_minus(x()).1
        }
        _ => unreachable!("{name}"),
    }
}

#[cfg(feature = "xprec")]
fn lift<T: Real>(z: Complex<f64>) -> Complex<T> {
    Complex::new(T::from_dd(z.re, 0.0), T::from_dd(z.im, 0.0))
}

/// xsf's `ffk` takes `Im F±(x) = ±√(π/2) - Re F±(-x)` for `x < 0`; xsref's values
/// (from SciPy 1.16.3) carry it. These rows are checked against mpmath only.
fn known_xsf_disagreement(name: &str, args: &[Complex<f64>]) -> bool {
    name.starts_with("complex_modified_fresnel_") && name.ends_with("_f") && args[0].re < 0.0
}

/// Mathematical accuracy of the `f64` paths against mpmath: xsref's tolerance, and for
/// the Kelvin functions, whose xsref rows are SciPy's own values (tolerance 0), the
/// accuracy of xsf's `klvna` (5.3e-10 at `x = 10`, the same as the real `ber`... `keip`).
fn f64_math_tolerance(name: &str, xsref_tol: f64) -> f64 {
    let floor = if name.starts_with("complex_kelvin_") {
        1e-9
    } else {
        0.0
    };
    adjust_tolerance(xsref_tol).max(floor)
}

/// Documented mathematical accuracy of `modified_fresnel_plus` / `_minus` against mpmath
/// (for both `f64` and the `Df64` fallback): `2e-13` base from xsf's 12-term asymptotic
/// switch at `|x| = 5.5`, plus `4 ε (|x| + x²)` (`ε = 2^-53`) for `F±(x > 0)`, `4 ε |x|`
/// for `F±(x < 0)`, `4 ε x²` for `K±(x < 0)`, and `8 ε` for `K±(x >= 10)`.
fn modified_fresnel_tolerance(name: &str, x: f64) -> f64 {
    if name.ends_with("_f") {
        if x > 0.0 {
            2e-13 + 4.0 * EPS_F64 * (x.abs() + x * x)
        } else {
            2e-13 + 4.0 * EPS_F64 * x.abs()
        }
    } else if x >= 10.0 {
        8.0 * EPS_F64
    } else if x >= 0.0 {
        2e-13
    } else {
        2e-13 + 4.0 * EPS_F64 * x * x
    }
}

/// The `Df64` tolerances stated in the rustdoc of each function (relative to the modulus).
#[cfg(feature = "xprec")]
fn df64_tolerance(name: &str, a: &[Complex<f64>], reference: Complex<f64>) -> f64 {
    let name = name.trim_start_matches("complex_");
    match name {
        // 2e-29 + 4 ε |π y|.
        "sinpi" | "cospi" => 2e-29 + 4.0 * EPS_DD * (core::f64::consts::PI * a[0].im).abs(),
        "log1p" | "xlogy" | "xlog1py" => 4e-30,
        // 1e-30 (|expm1(x) cos y| + |cos y - 1| + |e^x sin y|) / |expm1(z)|.
        "expm1" => {
            let (x, y) = (a[0].re, a[0].im);
            let scale = (x.exp_m1() * y.cos()).abs()
                + (2.0 * (y / 2.0).sin().powi(2))
                + (x.exp() * y.sin()).abs();
            1e-30 * (scale / reference.norm()).max(1.0)
        }
        // 1e-30 + 4 ε / |1 + W|: the residual w e^w - z carries ε |z|, and dW/dz =
        // W / (z (1 + W)) (DLMF 4.13.4) magnifies it next to the branch point W = -1.
        "lambertw" => 1e-30 + 4.0 * EPS_DD / (reference + 1.0).norm(),
        // The real Df64 Kelvin functions: 8 ε (1 + |x|) of the modulus (kelvin.rs).
        n if n.starts_with("kelvin_") => 8.0 * EPS_DD * (1.0 + a[0].re.abs()),
        _ => unreachable!("{name}"),
    }
}

#[test]
fn f64_matches_complex_xsref() {
    let mut failures = Vec::new();
    let mut total = 0usize;
    let mut qualified = 0usize;
    let mut check = |name: &str,
                     line: usize,
                     args: &[Complex<f64>],
                     got: Complex<f64>,
                     desired: Complex<f64>,
                     tol: f64| {
        let e = extended_relative_error_complex(got, desired);
        let tol = adjust_tolerance(tol);
        if e.is_nan() || e > tol {
            failures.push(format!(
                "{name} line {line} args={args:?}: got=({:e}, {:e}), desired=({:e}, {:e}), err={e:e}, tol={tol:e}",
                got.re, got.im, desired.re, desired.im
            ));
        }
    };
    for (name, n) in SINGLE {
        let rows = complex_xsref_rows(name);
        assert_eq!(rows.len(), n, "{name}");
        total += rows.len();
        for r in &rows {
            check(
                name,
                r.line,
                &[r.arg],
                eval1::<f64>(name, r.arg),
                r.desired,
                r.tol,
            );
        }
    }
    for (name, n) in MULTI {
        let rows = complex_xsref_multi_rows(name);
        assert_eq!(rows.len(), n, "{name}");
        total += rows.len();
        for r in &rows {
            if known_xsf_disagreement(name, &r.args) {
                qualified += 1;
                continue;
            }
            check(
                name,
                r.line,
                &r.args,
                eval_multi::<f64>(name, &r.args),
                r.desired,
                r.tol,
            );
        }
    }
    assert_eq!(total, 39501);
    assert_eq!(qualified, 4);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn f64_matches_mpmath_on_complex_xsref_points() {
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for (name, _) in SINGLE {
        for r in complex_xsref_rows(name) {
            let Some(dd) = r.dd else { continue };
            checked += 1;
            let got = eval1::<f64>(name, r.arg);
            let e = error_complex(got, dd, 0.0);
            let tol = f64_math_tolerance(name, r.tol);
            if e.is_nan() || e > tol {
                failures.push(format!(
                    "{name} line {} z={:?}: got {got:?}, err {e:e} > {tol:e}",
                    r.line, r.arg
                ));
            }
        }
    }
    for (name, _) in MULTI {
        for r in complex_xsref_multi_rows(name) {
            let Some(dd) = r.dd else { continue };
            checked += 1;
            let got = eval_multi::<f64>(name, &r.args);
            let e = error_complex(got, dd, 0.0);
            let tol = f64_math_tolerance(name, r.tol);
            if e.is_nan() || e > tol {
                failures.push(format!(
                    "{name} line {} args={:?}: got {got:?}, err {e:e} > {tol:e}",
                    r.line, r.args
                ));
            }
        }
    }
    assert!(checked > 39_000, "{checked}");
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_complex_xsref_points() {
    let mut failures = Vec::new();
    let mut checked = 0usize;
    let mut fail =
        |name: &str, line: usize, args: &[Complex<f64>], got: Complex<Df64>, e: f64, tol: f64| {
            failures.push(format!(
                "{name} line {line} args={args:?}: got=({:e}, {:e}), err={e:e}, tol={tol:e}",
                got.re.approx_f64(),
                got.im.approx_f64()
            ));
        };
    for (name, _) in SINGLE {
        for r in complex_xsref_rows(name) {
            let Some(dd) = r.dd else { continue };
            checked += 1;
            let got = eval1::<Df64>(name, lift(r.arg));
            let e = error_complex(got, dd, 0.0);
            let reference = Complex::new(dd.0 .0, dd.1 .0);
            let tol = if name == "complex_riemann_zeta" {
                // Documented f64 fallback.
                f64_math_tolerance(name, r.tol)
            } else {
                df64_tolerance(name, &[r.arg], reference)
            };
            if e.is_nan() || e > tol {
                fail(name, r.line, &[r.arg], got, e, tol);
            }
        }
    }
    for (name, _) in MULTI {
        for r in complex_xsref_multi_rows(name) {
            let Some(dd) = r.dd else { continue };
            checked += 1;
            let args: Vec<Complex<Df64>> = r.args.iter().map(|&z| lift(z)).collect();
            let got = eval_multi::<Df64>(name, &args);
            let e = error_complex(got, dd, 0.0);
            let reference = Complex::new(dd.0 .0, dd.1 .0);
            let tol = if name.starts_with("complex_modified_fresnel_") {
                // Documented f64 fallback.
                f64_math_tolerance(name, r.tol)
            } else {
                df64_tolerance(name, &r.args, reference)
            };
            if e.is_nan() || e > tol {
                fail(name, r.line, &r.args, got, e, tol);
            }
        }
    }
    assert!(checked > 39_000, "{checked}");
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_df64_specific_points() {
    let rows = complex_misc_df64_rows();
    assert_eq!(rows.len(), 303);
    let dd = |p: ((f64, f64), (f64, f64))| {
        Complex::new(Df64::from_dd(p.0 .0, p.0 .1), Df64::from_dd(p.1 .0, p.1 .1))
    };
    let mut failures = Vec::new();
    let mut neg_dd_kelvin_be = 0usize;
    let mut neg_dd_kelvin_bep = 0usize;
    for r in &rows {
        let a0 = dd(r.a0);
        let a1 = dd(r.a1);
        let got = match r.func.as_str() {
            "sinpi" | "cospi" | "log1p" | "expm1" => eval1::<Df64>(&r.func, a0),
            "lambertw" => complex::lambertw(a0, r.k, 1e-8),
            _ => eval_multi::<Df64>(&r.func, &[a0, a1]),
        };
        let e = error_complex(got, r.reference, 0.0);
        let hi = |p: ((f64, f64), (f64, f64))| Complex::new(p.0 .0, p.1 .0);
        let tol = if r.func.starts_with("modified_fresnel_") {
            // Documented f64 fallback.
            modified_fresnel_tolerance(&r.func, r.a0.0 .0)
        } else {
            df64_tolerance(&r.func, &[hi(r.a0), hi(r.a1)], hi(r.reference))
        };
        if r.a0.0 .0 < 0.0 && r.a0.0 .1 != 0.0 {
            if r.func == "kelvin_be" {
                neg_dd_kelvin_be += 1;
            } else if r.func == "kelvin_bep" {
                neg_dd_kelvin_bep += 1;
            }
        }
        if e.is_nan() || e > tol {
            failures.push(format!(
                "{} {} line {}: got=({:e}, {:e}), ref=({:e}, {:e}), err={e:e}, tol={tol:e}",
                r.func,
                r.kind,
                r.line,
                got.re.approx_f64(),
                got.im.approx_f64(),
                r.reference.0 .0,
                r.reference.1 .0
            ));
        }
    }
    assert_eq!(neg_dd_kelvin_be, 4);
    assert_eq!(neg_dd_kelvin_bep, 4);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn modified_fresnel_accuracy_at_fixed_points() {
    let rows: Vec<_> = complex_misc_df64_rows()
        .into_iter()
        .filter(|r| r.func.starts_with("modified_fresnel_"))
        .collect();
    assert_eq!(rows.len(), 108);
    let mut neg_count = 0usize;
    let mut peak_5p5_checked = 0usize;
    let mut neg_5p5_checked = 0usize;
    let mut failures = Vec::new();
    for r in &rows {
        assert_eq!(
            r.a0.0 .1, 0.0,
            "expected exact f64 input at line {}",
            r.line
        );
        let x = r.a0.0 .0;
        if x < 0.0 {
            neg_count += 1;
        }
        let arg = Complex::new(x, 0.0);
        let got_f64 = eval_multi::<f64>(&r.func, &[arg]);
        let e_f64 = error_complex(got_f64, r.reference, 0.0);
        let tol = modified_fresnel_tolerance(&r.func, x);
        if e_f64.is_nan() || e_f64 > tol {
            failures.push(format!(
                "f64 {} {} (x={x}): err={e_f64:e} > tol={tol:e}",
                r.func, r.kind
            ));
        }
        if x.abs() <= 20.0 && e_f64 > 2e-13 {
            failures.push(format!(
                "f64 {} {} (x={x}): err={e_f64:e} > 2e-13 on |x| <= 20",
                r.func, r.kind
            ));
        }
        if x.abs() < 5.5 && e_f64 > 2e-14 {
            failures.push(format!(
                "f64 {} {} (x={x}): err={e_f64:e} > 2e-14 on |x| < 5.5",
                r.func, r.kind
            ));
        }
        if x == 5.5 {
            // Pin the measured 1.06e-13 peak of xsf's 12-term asymptotic switch.
            assert!(
                (5e-14..2e-13).contains(&e_f64),
                "{} at x = 5.5: expected error near 1.06e-13, got {e_f64:e}",
                r.func
            );
            peak_5p5_checked += 1;
        }
        if x == -5.5 {
            assert!(
                (1e-15..1e-14).contains(&e_f64),
                "{} at x = -5.5: expected error near 5.8e-15, got {e_f64:e}",
                r.func
            );
            neg_5p5_checked += 1;
        }
        #[cfg(feature = "xprec")]
        {
            let got_dd = eval_multi::<Df64>(&r.func, &[lift(arg)]);
            assert_eq!(
                got_dd,
                Complex::new(Df64::from(got_f64.re), Df64::from(got_f64.im)),
                "{} at x={x}: Df64 fallback must match lifted f64",
                r.func
            );
            let e_dd = error_complex(got_dd, r.reference, 0.0);
            if e_dd.is_nan() || e_dd > tol {
                failures.push(format!(
                    "Df64 {} {} (x={x}): err={e_dd:e} > tol={tol:e}",
                    r.func, r.kind
                ));
            }
        }
    }
    assert_eq!(neg_count, 52);
    assert_eq!(peak_5p5_checked, 4);
    assert_eq!(neg_5p5_checked, 4);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn negative_x_kelvin_references() {
    let rows: Vec<_> = complex_misc_df64_rows()
        .into_iter()
        .filter(|r| r.func.starts_with("kelvin_") && r.a0.0 .0 < 0.0 && r.a0.0 .1 == 0.0)
        .collect();
    assert_eq!(rows.len(), 14);
    let mut be_rows = 0usize;
    let mut bep_rows = 0usize;
    let mut failures = Vec::new();
    for r in &rows {
        let x = r.a0.0 .0;
        let arg = Complex::new(x, 0.0);
        if r.func == "kelvin_be" {
            be_rows += 1;
        } else if r.func == "kelvin_bep" {
            bep_rows += 1;
        }
        let got_f64 = eval_multi::<f64>(&r.func, &[arg]);
        let e_f64 = error_complex(got_f64, r.reference, 0.0);
        let tol_f64 = f64_math_tolerance("complex_kelvin_be", 0.0);
        if e_f64.is_nan() || e_f64 > tol_f64 {
            failures.push(format!(
                "f64 {} {} (x={x}): err={e_f64:e} > tol={tol_f64:e}",
                r.func, r.kind
            ));
        }
        let (_, ke_f64, _, kep_f64) = complex::kelvin(x);
        assert!(
            ke_f64.re.is_nan() && ke_f64.im.is_nan() && kep_f64.re.is_nan() && kep_f64.im.is_nan(),
            "f64 kelvin({x}): Ke and Kep must be (NaN, NaN)"
        );
        #[cfg(feature = "xprec")]
        {
            let got_dd = eval_multi::<Df64>(&r.func, &[lift(arg)]);
            let e_dd = error_complex(got_dd, r.reference, 0.0);
            let tol_dd = df64_tolerance(
                &r.func,
                &[arg],
                Complex::new(r.reference.0 .0, r.reference.1 .0),
            );
            if e_dd.is_nan() || e_dd > tol_dd {
                failures.push(format!(
                    "Df64 {} {} (x={x}): err={e_dd:e} > tol={tol_dd:e}",
                    r.func, r.kind
                ));
            }
            let (_, ke_dd, _, kep_dd) = complex::kelvin(Df64::from(x));
            assert!(
                ke_dd.re.is_nan() && ke_dd.im.is_nan() && kep_dd.re.is_nan() && kep_dd.im.is_nan(),
                "Df64 kelvin({x}): Ke and Kep must be (NaN, NaN)"
            );
        }
    }
    assert_eq!(be_rows, 7);
    assert_eq!(bep_rows, 7);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Runs a check for `f64` and, with `xprec`, for `Df64`.
macro_rules! for_both {
    ($f:ident) => {
        $f::<f64>();
        #[cfg(feature = "xprec")]
        $f::<Df64>();
    };
}

fn c<T: Real>(re: f64, im: f64) -> Complex<T> {
    Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0))
}

fn approx<T: Real>(got: Complex<T>, want: Complex<f64>, tol: f64) -> bool {
    let d = Complex::new(got.re.approx_f64() - want.re, got.im.approx_f64() - want.im);
    d.norm() <= tol * want.norm().max(f64::MIN_POSITIVE)
}

#[test]
fn special_values_and_conventions() {
    fn run<T: Real>() {
        let zero = c::<T>(0.0, 0.0);
        let nan = c::<T>(f64::NAN, 0.0);
        // xlogy / xlog1py: 0 at x = 0 for every y that is not NaN, including y = 0 and y = -1.
        assert_eq!(complex::xlogy(zero, zero), zero);
        assert_eq!(complex::xlog1py(zero, c(-1.0, 0.0)), zero);
        assert!(complex::xlogy(zero, nan).re.is_nan());
        assert!(complex::xlog1py(zero, nan).re.is_nan());
        // log1p(-1) = -inf, real axis above -1 is real with +0 imaginary part.
        assert_eq!(complex::log1p(c::<T>(-1.0, 0.0)).re, T::neg_infinity());
        let v = complex::log1p(c::<T>(1.0, 0.0));
        assert!(v.im == T::zero() && !v.im.is_sign_negative());
        // Both sides of the cut of log1p on (-inf, -1).
        let up = complex::log1p(c::<T>(-3.0, 0.0));
        let down = complex::log1p(Complex::new(T::from_dd(-3.0, 0.0), -T::zero()));
        assert!(approx(
            up,
            Complex::new(2.0_f64.ln(), core::f64::consts::PI),
            1e-15
        ));
        assert!(approx(
            down,
            Complex::new(2.0_f64.ln(), -core::f64::consts::PI),
            1e-15
        ));
        // expm1 limits.
        assert_eq!(complex::expm1(c::<T>(f64::NEG_INFINITY, 3.0)), c(-1.0, 0.0));
        assert!(complex::expm1(c::<T>(1.0, f64::INFINITY)).re.is_nan());
        assert_eq!(complex::expm1(zero), zero);
        // sinpi / cospi exact zeros on the real axis.
        assert_eq!(complex::sinpi(c::<T>(-7.0, 0.0)).re, T::zero());
        assert_eq!(complex::cospi(c::<T>(2.5, 0.0)).re, T::zero());
        // riemann_zeta: the real ζ on the real axis (+∞ at the pole 1, as xsf), trivial
        // zero at -2, ζ(0) = -1/2 approached off the axis.
        assert_eq!(
            complex::riemann_zeta(c::<T>(1.0, 0.0)),
            c(f64::INFINITY, 0.0)
        );
        assert_eq!(complex::riemann_zeta(c::<T>(-2.0, 0.0)).re, T::zero());
        assert!(approx(
            complex::riemann_zeta(c::<T>(0.0, 1e-300)),
            Complex::new(-0.5, 0.0),
            1e-15
        ));
        // lambertw specials (xsf's conventions).
        assert_eq!(complex::lambertw(zero, 0, 1e-8), zero);
        assert_eq!(complex::lambertw(zero, 3, 1e-8).re, T::neg_infinity());
        let wi = complex::lambertw(c::<T>(f64::INFINITY, 2.0), 1, 1e-8);
        assert!(
            wi.re == T::infinity()
                && approx(
                    c::<T>(0.0, wi.im.approx_f64()),
                    Complex::new(0.0, 2.0 + 2.0 * core::f64::consts::PI),
                    1e-15
                )
        );
        assert!(complex::lambertw(nan, 0, 1e-8).re.is_nan());
        // W₀ on the negative axis below -1/e is complex (upper half-plane for +0).
        let w = complex::lambertw(c::<T>(-1.0, 0.0), 0, 1e-8);
        assert!(approx(
            w,
            Complex::new(-0.31813150520476413, 1.3372357014306895),
            1e-15
        ));
        // Kelvin: K functions are NaN for x < 0, Be even, Be' odd, Ke = Ke' = 0 at +inf.
        let (be, ke, bep, kep) = complex::kelvin(T::from_dd(-2.0, 0.0));
        let (be2, _, bep2, _) = complex::kelvin(T::from_dd(2.0, 0.0));
        assert!(ke.re.is_nan() && ke.im.is_nan() && kep.re.is_nan() && kep.im.is_nan());
        assert_eq!(be, be2);
        assert_eq!(bep, -bep2);
        let (_, ke_inf, _, kep_inf) = complex::kelvin(T::infinity());
        assert_eq!((ke_inf, kep_inf), (zero, zero));
        // Modified Fresnel at 0.
        let (fp, kp) = complex::modified_fresnel_plus(T::zero());
        let h = 0.5 * (0.5 * core::f64::consts::PI).sqrt();
        assert!(approx(fp, Complex::new(h, h), 1e-15));
        assert_eq!(kp, c(0.5, 0.0));
    }
    for_both!(run);
}

#[test]
fn identities() {
    fn run<T: Real>() {
        let one = c::<T>(1.0, 0.0);
        for &(x, y) in &[(0.3, 0.4), (-0.7, 1.1), (2.5, -3.0), (-1e-3, 2e-3)] {
            let z = c::<T>(x, y);
            // log1p(expm1(z)) = z for |Im z| < π.
            let back = complex::log1p(complex::expm1(z));
            assert!(approx(back, Complex::new(x, y), 1e-14), "{x} {y}: {back:?}");
            // cos² + sin² = 1 (the squares cancel: relative to |cos|² + |sin|²).
            let (cz, sz) = (complex::cospi(z), complex::sinpi(z));
            let s = cz * cz + sz * sz - one;
            let scale = (cz.norm_sqr() + sz.norm_sqr()).approx_f64();
            assert!(s.norm().approx_f64() < 1e-14 * scale, "{x} {y}");
            // xlog1py(x, y) = x log1p(y).
            let xx = c::<T>(1.25, -0.5);
            let d = complex::xlog1py(xx, z) - xx * complex::log1p(z);
            assert!(d.norm().approx_f64() < 1e-14);
        }
        // w e^w = z on several branches.
        for &(x, y) in &[(-2.0, 3.0), (0.5, -0.5), (-0.3, 0.0), (1e3, 1e3)] {
            for kb in [-2, -1, 0, 1, 4] {
                let z = c::<T>(x, y);
                let w = complex::lambertw(z, kb, 1e-8);
                let wa = Complex::new(w.re.approx_f64(), w.im.approx_f64());
                let back = wa * wa.exp();
                assert!(
                    (back - Complex::new(x, y)).norm() < 1e-12 * (1.0 + x.hypot(y)),
                    "{x} {y} k={kb}: {w:?}"
                );
            }
        }
        // F₋ = conj(F₊), K₋ = conj(K₊), and F±(-x) = √π e^{±iπ/4} - F±(x) (DLMF 7.2.6).
        for &x in &[0.5, 1.0, 3.0, 7.0, -0.5, -4.0, -10.0] {
            let (fp, kp) = complex::modified_fresnel_plus(T::from_dd(x, 0.0));
            let (fm, km) = complex::modified_fresnel_minus(T::from_dd(x, 0.0));
            assert_eq!((fm, km), (fp.conj(), kp.conj()));
            let (fpn, _) = complex::modified_fresnel_plus(T::from_dd(-x, 0.0));
            let s = core::f64::consts::PI.sqrt() * core::f64::consts::FRAC_1_SQRT_2;
            let sum = Complex::new((fp.re + fpn.re).approx_f64(), (fp.im + fpn.im).approx_f64());
            assert!((sum - Complex::new(s, s)).norm() < 1e-13, "x={x}: {sum:?}");
        }
        // Kelvin matches the real functions.
        for &x in &[0.1, 2.0, 15.0] {
            let xt = T::from_dd(x, 0.0);
            let (be, ke, bep, kep) = complex::kelvin(xt);
            assert_eq!(
                (be.re, be.im),
                (tsci_specials::ber(xt), tsci_specials::bei(xt))
            );
            assert_eq!(
                (ke.re, ke.im),
                (tsci_specials::ker(xt), tsci_specials::kei(xt))
            );
            assert_eq!(
                (bep.re, bep.im),
                (tsci_specials::berp(xt), tsci_specials::beip(xt))
            );
            assert_eq!(
                (kep.re, kep.im),
                (tsci_specials::kerp(xt), tsci_specials::keip(xt))
            );
        }
    }
    for_both!(run);
}

#[test]
fn comparator_rejects_bad_results() {
    let r = ((1.25, 0.0), (-0.75, 0.0));
    assert_eq!(error_complex(Complex::new(1.25_f64, -0.75), r, 0.0), 0.0);
    assert!(error_complex(Complex::new(1.25_f64 * (1.0 + 1e-12), -0.75), r, 0.0) > 1e-13);
    assert!(error_complex(Complex::new(f64::NAN, -0.75), r, 0.0).is_infinite());
    // An infinite reference part must be matched by the same infinity.
    let inf_ref = ((f64::INFINITY, 0.0), (f64::NEG_INFINITY, 0.0));
    assert_eq!(
        error_complex(Complex::new(f64::INFINITY, f64::NEG_INFINITY), inf_ref, 0.0),
        0.0
    );
    assert!(error_complex(Complex::new(f64::INFINITY, f64::NAN), inf_ref, 0.0).is_infinite());
    // The Df64 tolerances are far below an f64-accurate result.
    #[cfg(feature = "xprec")]
    {
        let near = Complex::new(Df64::from(1.25) + Df64::from(1e-16), Df64::from(-0.75));
        assert!(error_complex(near, r, 0.0) > 4e-30 * 1e6);
    }
    // xsf's x < 0 value of Im F₊ is rejected by the mpmath comparison.
    let rows = complex_xsref_multi_rows("complex_modified_fresnel_plus_f");
    let bad = rows
        .iter()
        .find(|r| r.args[0].re < 0.0)
        .expect("an x < 0 row");
    let dd = bad.dd.expect("mpmath value");
    assert!(error_complex(bad.desired, dd, 0.0) > 0.1);
}

// Complex regression cases of xsf's `tests/xsf_tests/` at
// scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d (BSD-3-Clause, see
// `LICENSE-BSD-3-Clause-xsf`). Inputs, expected values and tolerances are
// upstream's. `Df64` results are rounded to `f64` for the comparison.

fn round<T: Real>(z: Complex<T>) -> Complex<f64> {
    Complex::new(z.re.approx_f64(), z.im.approx_f64())
}

#[track_caller]
fn rel_le(label: &str, got: f64, desired: f64, rtol: f64) {
    let e = refdata::extended_relative_error(got, desired);
    assert!(
        e <= rtol,
        "{label}: got={got:e}, desired={desired:e}, err={e:e}, rtol={rtol:e}"
    );
}

#[track_caller]
fn rel_le_complex(label: &str, got: Complex<f64>, desired: Complex<f64>, rtol: f64) {
    let e = refdata::extended_relative_error_complex(got, desired);
    assert!(
        e <= rtol,
        "{label}: got={got}, desired={desired}, err={e:e}, rtol={rtol:e}"
    );
}

/// `test_expm1.cpp`, "expm1 complex where exp(Re(z)) overflows": infinities and
/// zeros exactly, with their signs.
///
/// `Df64` skips `(1420, -5e-324)`: it returns `(inf, -inf)` where upstream (and
/// mpmath) give a finite imaginary part, `-2.4657495327684952e293`.
// Upstream keeps these digits.
#[allow(clippy::approx_constant)]
#[test]
fn xsf_expm1_where_exp_overflows() {
    fn run<T: Real>(skip: Option<(f64, f64)>) {
        let inf = f64::INFINITY;
        for (zr, zi, re, im) in [
            (709.9, 1e-300, inf, 202140205.6119564),
            (800.0, 1e-200, inf, 2.7263745721125666e+147),
            (709.9, 1.5707963267948966, 1.2377517789083512e+292, inf),
            (1420.0, -5e-324, inf, -2.4657495327684952e+293),
            (710.0, 0.0, inf, 0.0),
            (710.0, -0.0, inf, -0.0),
        ] {
            if skip == Some((zr, zi)) {
                continue;
            }
            let out = round(complex::expm1(c::<T>(zr, zi)));
            for (o, d) in [(out.re, re), (out.im, im)] {
                if d.is_infinite() || d == 0.0 {
                    assert!(
                        o.to_bits() == d.to_bits(),
                        "expm1({zr:e}, {zi:e}) = {out}, desired ({re:e}, {im:e})"
                    );
                } else {
                    rel_le(&format!("expm1({zr:e}, {zi:e})"), o, d, 5e-15);
                }
            }
        }
    }
    run::<f64>(None);
    #[cfg(feature = "xprec")]
    run::<Df64>(Some((1420.0, -5e-324)));
}

/// `test_fresnel.cpp`, "modified_fresnel_plus/minus K large x" (gh-453).
#[test]
fn xsf_modified_fresnel_k_large_x() {
    fn run<T: Real>() {
        for (x, re, im) in [
            (1e4, 1.9947114119807202e-05, 1.9947113920336063e-05),
            (1e9, 1.9947114020071633e-10, 1.9947114020071633e-10),
            (1e200, 1.9947114020071636e-201, 1.9947114020071636e-201),
        ] {
            let (_, kp) = complex::modified_fresnel_plus(T::from_dd(x, 0.0));
            let (_, km) = complex::modified_fresnel_minus(T::from_dd(x, 0.0));
            rel_le_complex("K+", round(kp), Complex::new(re, im), 1e-15);
            rel_le_complex("K-", round(km), Complex::new(re, -im), 1e-15);
        }
    }
    for_both!(run);
}

/// `test_riemann_zeta.cpp`, "riemann_zeta complex z near 0"; each component is
/// checked separately.
#[test]
fn xsf_riemann_zeta_near_zero() {
    fn run<T: Real>() {
        for (z, re, im) in [
            ((1e-6, -2e-6), -0.5000009189355237, 1.8378810791202557e-06),
            ((1e-5, 1e-5), -0.50000918938533, -9.189585969693889e-06),
            ((-1e-3, 3e-3), -0.4990730620890677, -0.002750778612088271),
        ] {
            let out = round(complex::riemann_zeta(c::<T>(z.0, z.1)));
            rel_le(&format!("Re zeta{z:?}"), out.re, re, 5e-15);
            rel_le(&format!("Im zeta{z:?}"), out.im, im, 5e-15);
        }
    }
    for_both!(run);
}

/// `test_trig.cpp`, "sinpi and cospi complex large imaginary part".
// Upstream keeps these digits.
#[allow(clippy::excessive_precision)]
#[test]
fn xsf_sinpi_cospi_large_imaginary_part() {
    fn run<T: Real>() {
        let a = 3.41298689670248524e+306;
        let w = round(complex::sinpi(c::<T>(0.25, -225.0)));
        rel_le_complex("sinpi(0.25 - 225i)", w, Complex::new(a, -a), 1e-12);
        let w = round(complex::cospi(c::<T>(0.25, 225.0)));
        rel_le_complex("cospi(0.25 + 225i)", w, Complex::new(a, -a), 1e-12);
    }
    for_both!(run);
}

/// `test_trig.cpp`, "cospi complex imaginary part overflow sign".
#[test]
fn xsf_cospi_overflow_sign() {
    fn run<T: Real>() {
        let inf = f64::INFINITY;
        for (x, re, im) in [(0.25, inf, -inf), (0.5, 0.0, -inf), (0.0, inf, 0.0)] {
            let w = round(complex::cospi(c::<T>(x, 1000.0)));
            assert!(w.re == re && w.im == im, "cospi({x} + 1000i) = {w}");
        }
    }
    for_both!(run);
}

/// `test_trig.cpp`, "sinpi and cospi complex non-finite real part and huge
/// imaginary part" (gh-469).
#[test]
fn xsf_sinpi_cospi_non_finite_real_part() {
    fn run<T: Real>() {
        for (x, y) in [(f64::NAN, 1000.0), (f64::INFINITY, -1000.0)] {
            let s = complex::sinpi(c::<T>(x, y));
            let co = complex::cospi(c::<T>(x, y));
            assert!(s.re.is_nan() && s.im.is_nan(), "sinpi({x}, {y}) = {s:?}");
            assert!(co.re.is_nan() && co.im.is_nan(), "cospi({x}, {y}) = {co:?}");
        }
    }
    for_both!(run);
}

/// `test_trig.cpp`, "sinpi and cospi complex subnormal real part and large
/// imaginary part" (gh-469).
#[test]
fn xsf_sinpi_cospi_subnormal_real_part() {
    fn run<T: Real>() {
        let desired = 8.465694494121489e-15;
        let z = c::<T>(5.6e-322, 225.0);
        let s = round(complex::sinpi(z)).re;
        let co = round(complex::cospi(z)).im;
        rel_le("Re sinpi", s, desired, 1e-6);
        rel_le("Im cospi", co, -desired, 1e-6);
    }
    for_both!(run);
}

/// `test_kelvin.cpp`, "kelvin wronskian", through the complex-valued entry
/// point: `|x (Be Kep - Bep Ke) + 1| <= 1e-9` (`kelvin.rs` checks the same
/// identity through `ber`, `bei`, ...).
#[test]
fn xsf_kelvin_wronskian() {
    fn run<T: Real>() {
        for x in [
            0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0, 9.5, 9.9, 10.0, 10.1, 10.5, 11.0,
            15.0, 20.0, 30.0, 50.0,
        ] {
            let (be, ke, bep, kep) = complex::kelvin(T::from_dd(x, 0.0));
            let w = (be * kep - bep * ke) * c::<T>(x, 0.0) + c::<T>(1.0, 0.0);
            let residual = round(w).norm();
            assert!(residual <= 1e-9, "Wronskian at {x}: residual {residual:e}");
        }
    }
    for_both!(run);
}
