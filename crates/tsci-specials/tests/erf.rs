//! The error-function family of #9: `erf`, `erfc`, `erfcx`, `erfi`, `dawsn`,
//! `voigt_profile`, `erfinv`, `erfcinv`, `ndtr`, `log_ndtr`, `ndtri`,
//! `ndtri_exp`, `owens_t` and `fresnel`.
//!
//! * `f64` against xsf's own reference tables (scipy/xsref, imported by
//!   `scripts/import_xsref.py`) with xsf's criterion and the `gcc-linux-x86_64`
//!   tolerances, against mpmath and SciPy at the points of
//!   `scripts/gen_specials_reference.py`, and against SciPy's exact results.
//! * `Df64` against mpmath double-double values at the xsref points and at
//!   points chosen for the double-double code (both sides of every switch,
//!   overflow and underflow edges, fixed-seed random double-double arguments),
//!   against SciPy's values where mpmath has none, and against the exact results.
//! * xsf's hand-written real-valued regression cases for these functions
//!   (`tests/xsf_tests/test_erfcinv.cpp`, `test_fresnel.cpp` ("fresnel huge x"),
//!   `test_ndtri_exp.cpp` and `test_owens_t.cpp` at commit
//!   `31177fd9a458539cf05c04d215341245d0245e53`, BSD-3-Clause, see
//!   `LICENSE-BSD-3-Clause-xsf`), for both types.
//!
//! The family has its own file, as the elementary helpers of #19 do
//! (`tests/elementary.rs`). Only the `Df64` items are gated on `xprec`, so the
//! `f64` tests also run with `--no-default-features` (#30). Every test prints
//! its worst error per function (`cargo test --test erf -- --nocapture`).

// Reference values keep the digits xsf's tests give them.
#![allow(clippy::excessive_precision)]

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{
    adjust_tolerance, erf_special_values, error, extended_relative_error, rows, same, xsref_rows,
};
use tsci_specials::Real;

/// Functions with an xsref table.
const XSREF_NAMES: [&str; 12] = [
    "erf",
    "erfc",
    "erfcx",
    "erfi",
    "dawsn",
    "voigt_profile",
    "erfcinv",
    "ndtr",
    "ndtri",
    "owens_t",
    "fresnel_s",
    "fresnel_c",
];

/// Functions with generated reference points.
const NAMES: [&str; 15] = [
    "erf",
    "erfc",
    "erfcx",
    "erfi",
    "dawsn",
    "voigt_profile",
    "erfinv",
    "erfcinv",
    "ndtr",
    "log_ndtr",
    "ndtri",
    "ndtri_exp",
    "owens_t",
    "fresnel_s",
    "fresnel_c",
];

/// `owens_t` and `voigt_profile` exist for `f64` only (no double-double version); the
/// `Df64` tests leave them out (`F64_ONLY`), and this fails if one reaches them.
const F64_ONLY: [&str; 2] = ["voigt_profile", "owens_t"];

fn f64_only<T: Real>(v: f64) -> T {
    assert_eq!(
        T::STRATEGY,
        tsci_specials::Strategy::F64Kernels,
        "f64-only function"
    );
    T::from_dd(v, 0.0)
}

fn eval<T: Real>(name: &str, a: &[T]) -> T {
    match name {
        "erf" => tsci_specials::erf(a[0]),
        "erfc" => tsci_specials::erfc(a[0]),
        "erfcx" => tsci_specials::erfcx(a[0]),
        "erfi" => tsci_specials::erfi(a[0]),
        "dawsn" => tsci_specials::dawsn(a[0]),
        "voigt_profile" => f64_only(tsci_specials::voigt_profile(
            a[0].approx_f64(),
            a[1].approx_f64(),
            a[2].approx_f64(),
        )),
        "erfinv" => tsci_specials::erfinv(a[0]),
        "erfcinv" => tsci_specials::erfcinv(a[0]),
        "ndtr" => tsci_specials::ndtr(a[0]),
        "log_ndtr" => tsci_specials::log_ndtr(a[0]),
        "ndtri" => tsci_specials::ndtri(a[0]),
        "ndtri_exp" => tsci_specials::ndtri_exp(a[0]),
        "owens_t" => f64_only(tsci_specials::owens_t(a[0].approx_f64(), a[1].approx_f64())),
        "fresnel_s" => tsci_specials::fresnel(a[0]).0,
        "fresnel_c" => tsci_specials::fresnel(a[0]).1,
        _ => unreachable!("{name}"),
    }
}

/// Worst error of one function, for the summary printed by each test.
#[derive(Default)]
struct Worst {
    error: f64,
    tol: f64,
    args: Vec<f64>,
    rows: usize,
}

impl Worst {
    fn add(&mut self, e: f64, tol: f64, args: &[f64]) {
        self.rows += 1;
        if e.is_finite() && e > self.error {
            self.error = e;
            self.tol = tol;
            self.args = args.to_vec();
        }
    }
}

/// Asserts that `fails` is empty, and prints the worst error per function.
fn finish(what: &str, worst: &[(&str, Worst)], fails: &[String]) {
    println!("{what}: worst error per function (rows, worst, its tolerance, at)");
    for (name, w) in worst {
        println!(
            "  {name:13} {:5} {:9.2e} {:9.2e} {:?}",
            w.rows, w.error, w.tol, w.args
        );
    }
    assert!(
        fails.is_empty(),
        "{what}: {} failures\n{}",
        fails.len(),
        fails.join("\n")
    );
}

// ------------------------------------------------------------------- f64 vs xsref

/// xsref tolerances at or above this are left out of the reported worst errors:
/// the 37 `owens_t` rows at `h >= 7.88` with a tiny result, where xsref's
/// reference (and so its tolerance) is off by up to 1.6% (`docs/upstream-issues.md`,
/// "scipy/xsref: wrong `owens_t` references"), and the rows of `erfc`, `erfcx`,
/// `erfi` and `fresnel` whose tolerance marks a known disagreement. They still
/// pass xsf's criterion with their recorded tolerance; the `owens_t` rows are
/// checked against correct mpmath values in `f64_owens_t_is_accurate_where_xsref_is_not`.
const BAD_REFERENCE: f64 = 1e-13;

/// xsf's criterion on every row of every table: `extended_relative_error <=
/// adjust_tolerance(tol)` with xsref's `gcc-linux-x86_64` tolerance. The exception is `voigt_profile`
/// at `|x| = |γ| = 10`, `γ/σ < 0`, where xsref holds xsf's value with the rounding of its phase `2 x y`,
/// 8.6e-15 from mpmath's (#355): there the result has to be closer to mpmath than xsref is.
#[test]
fn f64_matches_xsref() {
    let mut worst = vec![];
    let mut fails = vec![];
    let (mut flagged, mut closer) = (0, 0);
    for name in XSREF_NAMES {
        let mut w = Worst::default();
        for r in xsref_rows(name) {
            let got = eval::<f64>(name, &r.args);
            let e = extended_relative_error(got, r.desired);
            let tol = adjust_tolerance(r.tol);
            if let (true, true, Some(d)) = (name == "voigt_profile", e > tol, r.dd) {
                if error(got, d, 0.0) < error(r.desired, d, 0.0) {
                    closer += 1;
                    continue;
                }
            }
            if r.tol < BAD_REFERENCE {
                w.add(e, tol, &r.args);
            } else {
                flagged += 1;
            }
            if e.is_nan() || e > tol {
                fails.push(format!(
                    "{name} line {} {:?}: got {got:e}, desired {:e}, error {e:e} > {tol:e}",
                    r.line, r.args, r.desired
                ));
            }
        }
        worst.push((name, w));
    }
    println!("rows with an xsref tolerance >= {BAD_REFERENCE:e}: {flagged}");
    finish("f64 against xsref", &worst, &fails);
    assert_eq!(closer, 4, "voigt_profile rows closer to mpmath than xsref");
}

/// `owens_t` and `voigt_profile` have no `Df64` version, so their general case is checked
/// here, in `f64`, against the mpmath double-double values at every xsref point that has
/// one (the closed forms `a = 0`, `h = 0`, `|a| = 1`, `σ = 0`, `γ = 0` among them).
#[test]
fn f64_only_functions_match_mpmath_on_xsref_points() {
    let mut worst = vec![];
    let mut fails = vec![];
    for name in F64_ONLY {
        let tol = if name == "owens_t" { 1e-13 } else { 5e-14 };
        let mut w = Worst::default();
        for r in xsref_rows(name) {
            let Some(d) = r.dd else { continue };
            let got = eval::<f64>(name, &r.args);
            let e = error(got, d, 0.0);
            w.add(e, tol, &r.args);
            if e.is_nan() || e > tol {
                fails.push(format!(
                    "{name} line {} {:?}: got {got:e}, mpmath {:e}, error {e:e} > {tol:e}",
                    r.line, r.args, d.0
                ));
            }
        }
        assert!(w.rows > 200, "{name}: only {} rows", w.rows);
        worst.push((name, w));
    }
    finish("f64-only functions against mpmath", &worst, &fails);
}

/// The `owens_t` rows with an xsref tolerance above 1e-13, against the mpmath
/// value of `import_xsref.py` (a quadrature checked against `T(h, 1)`): xsf is
/// accurate there (worst 5.3e-16); xsref's references are wrong.
#[test]
fn f64_owens_t_is_accurate_where_xsref_is_not() {
    let mut w = Worst::default();
    let mut fails = vec![];
    for r in xsref_rows("owens_t") {
        let Some(d) = r.dd else { continue };
        if r.tol < BAD_REFERENCE {
            continue;
        }
        let got = tsci_specials::owens_t(r.args[0], r.args[1]);
        let e = error(got, d, 0.0);
        let tol = 1e-13;
        w.add(e, tol, &r.args);
        if e.is_nan() || e > tol {
            fails.push(format!(
                "owens_t line {} {:?}: got {got:e}, mpmath {:e}, error {e:e} > {tol:e}",
                r.line, r.args, d.0
            ));
        }
    }
    assert!(w.rows > 30, "only {} rows", w.rows);
    finish("f64 owens_t against mpmath", &[("owens_t", w)], &fails);
}

// --------------------------------------------------------- f64 vs mpmath and SciPy

const EPS: f64 = f64::EPSILON;

/// Relative tolerance of the `f64` result against mpmath at the generated
/// points, given the reference value `v`.
///
/// * `erfinv`: Cephes computes `ndtri((y + 1)/2)/√2`; rounding `(y + 1)/2` costs
///   up to `ε/2` absolutely, which the inverse amplifies by `√π e^{v²}/|v|`
///   relative: `ε/|y|` near 0 (8.0e-10 measured at `y = 1.01e-7`) and growing
///   towards `±1` (see `docs/upstream-issues.md`).
/// * `voigt_profile`: Faddeeva's `w(z)` is accurate to about 1e-14 (xsref's own
///   values differ from mpmath by up to 1.1e-14).
/// * `erfc`, `erfcx`, `erfi`, `ndtr`, `log_ndtr`: `e^{±x²}` of a rounded `x²`
///   costs about `x² ε` (worst 1.65e-14 at `erfcx(-26.6)`).
/// * The rest: a few ulp (worst 9.7e-16, `owens_t(3, 1)`).
fn f64_tolerance(name: &str, a: &[f64], v: f64) -> f64 {
    match name {
        "erfinv" => 8.0 * EPS + EPS * core::f64::consts::PI.sqrt() * (v * v).exp() / v.abs(),
        "voigt_profile" => 5e-14,
        "erfc" | "erfcx" | "erfi" | "ndtr" | "log_ndtr" => (8.0 * EPS).max(4.0 * EPS * a[0] * a[0]),
        "owens_t" => 1e-14,
        "fresnel_s" | "fresnel_c" => 16.0 * EPS,
        _ => 8.0 * EPS,
    }
}

/// Points where the `f64` result is not compared with SciPy 1.16.3's, which
/// predates two xsf fixes at the pinned commit: `erfcinv` of subnormal `y`
/// (gh-309; SciPy gives `inf` at 5e-324) and `ndtri_exp` for `-2^35 < y < -2048`
/// (gh-458; SciPy is off by up to 6.6e-13). Both are checked against mpmath.
/// Also `erfc` for `x > 26.64` and `ndtr` for `x < -37.67`: xsf flushes the
/// representable subnormal tail to 0, we return it (#60). `refdata::error` ignores
/// references below `f64::MIN_POSITIVE`, so only `tests/subnormal_tails.rs`
/// pins those values (to 1 subnormal ulp).
fn scipy_comparable(name: &str, a: &[f64]) -> bool {
    match name {
        "erfcinv" => a[0] >= 2.0 * f64::MIN_POSITIVE,
        "erfc" => a[0] < 26.64,
        "ndtr" => a[0] > -37.67,
        "ndtri_exp" => !(a[0] < -2048.0 && a[0] > -2.0_f64.powi(35)),
        _ => true,
    }
}

/// The `f64` results where xsf's limits are known (`docs/upstream-issues.md`):
/// `erfi` returns `±∞` once `x² > 720`, but the value is finite up to
/// `|x| ≈ 26.71`; `erfinv(1 - 2^-53)` is `+∞` because `(y + 1)/2` rounds to 1.
fn f64_known_limit(name: &str, a: &[f64], got: f64) -> bool {
    match name {
        "erfi" => a[0] * a[0] > 709.0,
        "erfinv" => got.is_infinite() && a[0].abs() < 1.0,
        _ => false,
    }
}

#[test]
fn f64_matches_mpmath_and_scipy() {
    let mut worst = vec![];
    let mut fails = vec![];
    for name in NAMES {
        let mut w = Worst::default();
        for r in rows(name).into_iter().filter(|r| r.is_f64()) {
            let a: Vec<f64> = r.args.iter().map(|p| p.0).collect();
            let got = eval::<f64>(name, &a);
            let tol = f64_tolerance(name, &a, r.reference.0);
            let limit = f64_known_limit(name, &a, got);
            let e = error(got, r.reference, 0.0);
            if !limit {
                w.add(e, tol, &a);
                if e.is_nan() || e > tol {
                    fails.push(format!(
                        "{name} line {} {a:?}: got {got:e}, mpmath {:e}, error {e:e} > {tol:e}",
                        r.line, r.reference.0
                    ));
                }
            }
            if let Some(s) = r.scipy.filter(|_| !limit && scipy_comparable(name, &a)) {
                let es = extended_relative_error(got, s);
                let tol_s = tol.max(4.0 * EPS);
                if es > tol_s {
                    fails.push(format!(
                        "{name} line {} {a:?}: got {got:e}, SciPy {s:e}, error {es:e} > {tol_s:e}",
                        r.line
                    ));
                }
            }
        }
        worst.push((name, w));
    }
    finish("f64 against mpmath", &worst, &fails);
}

// --------------------------------------------------------------- special values

fn check_special_values<T: Real>(conv: impl Fn(f64) -> T, back: impl Fn(T) -> f64) {
    let mut fails = vec![];
    let mut n = 0;
    for (name, args, expected, _scipy) in erf_special_values() {
        if T::STRATEGY != tsci_specials::Strategy::F64Kernels && F64_ONLY.contains(&name.as_str()) {
            continue;
        }
        let a: Vec<T> = args.iter().map(|&x| conv(x)).collect();
        let got = eval::<T>(&name, &a);
        n += 1;
        if !same(got, expected) {
            fails.push(format!(
                "{name}{args:?}: got {:?}, expected {expected:?}",
                back(got)
            ));
        }
    }
    // `Df64` skips the f64-only `owens_t` and `voigt_profile` values.
    assert!(n > 80, "only {n} special values");
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// SciPy's exact results, with the sign of zero: limits at `±∞`, NaN outside the
/// domains of the inverses, the poles of `erfinv`, `erfcinv`, `ndtri` and
/// `ndtri_exp`, and the closed forms of `owens_t` and `voigt_profile`.
#[test]
fn f64_special_values() {
    check_special_values::<f64>(|x| x, |x| x);
}

// ----------------------------------------------- xsf's regression tests (real)

/// `xsf::extended_relative_error(out, desired) <= rtol`, for both types.
fn check_rel<T: Real>(what: &str, got: T, desired: f64, rtol: f64) {
    let e = extended_relative_error(got.approx_f64(), desired);
    assert!(
        e <= rtol,
        "{what}: got {:e}, desired {desired:e}, error {e:e} > {rtol:e}",
        got.approx_f64()
    );
}

/// `test_erfcinv.cpp`, "cephes::erfcinv subnormal arguments" (gh-309).
fn xsf_erfcinv_subnormal<T: Real>() {
    for (y, desired) in [
        (5e-324, 27.21329321081295),
        (1e-323, 27.200563366536258),
        (1.5e-323, 27.19311412620397),
        (f64::MIN_POSITIVE, 26.54325845425098),
        (2.0 * f64::MIN_POSITIVE, 26.530207562276377),
    ] {
        check_rel(
            &format!("erfcinv({y:e})"),
            tsci_specials::erfcinv(T::from_dd(y, 0.0)),
            desired,
            2e-16,
        );
    }
}

/// `test_fresnel.cpp`, "fresnel huge x" (gh-386): NaN for `|x| >= 2^512` before.
fn xsf_fresnel_huge<T: Real>() {
    for (x, desired) in [(2.0_f64.powi(512), 0.5), (1e155, 0.5), (-1e200, -0.5)] {
        let (s, c) = tsci_specials::fresnel(T::from_dd(x, 0.0));
        assert_eq!(s.approx_f64(), desired, "S({x:e})");
        assert_eq!(c.approx_f64(), desired, "C({x:e})");
    }
}

/// `linspace(a, b, n)` as xsf's `testing_utils.h`.
fn linspace(a: f64, b: f64, n: usize) -> impl Iterator<Item = f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n).map(move |i| a + i as f64 * step)
}

/// `test_ndtri_exp.cpp`: `log_ndtr(ndtri_exp(y))` round trips, asymptotes, domain
/// and the gh-458 cases.
fn xsf_ndtri_exp<T: Real>() {
    let t = |x: f64| T::from_dd(x, 0.0);
    let roundtrip = |y: f64, rtol: f64| {
        let out = tsci_specials::log_ndtr(tsci_specials::ndtri_exp(t(y)));
        check_rel(&format!("log_ndtr(ndtri_exp({y:e}))"), out, y, rtol);
    };
    // "ndtri_exp very small arguments"
    for scale in [-1e1, -1e2, -1e10, -1e20, -f64::MAX] {
        for p in linspace(1e-10, 1.0 - 1e-10, 1000) {
            roundtrip(scale * (0.5 * p + 0.5), 1e-14);
        }
    }
    // "ndtri_exp intervals"
    for (left, right, rtol) in [
        (-10.0, -2.0, 1e-14),
        (-2.0, -0.14542, 1e-12),
        (-0.14542, -1e-6, 1e-10),
        (-1e-6, 0.0, 1e-6),
    ] {
        for p in linspace(1e-10, 1.0 - 1e-10, 1000) {
            roundtrip((right - left) * p + left, rtol);
        }
    }
    // "ndtri_exp extreme"
    let mut bigneg = f64::MIN;
    for _ in 0..4 {
        bigneg = bigneg.next_up();
    }
    roundtrip(-f64::MIN_POSITIVE, 1e-12);
    roundtrip(bigneg, 1e-12);
    // "ndtri_exp asymptotes", "ndtri_exp outside domain"
    assert_eq!(
        tsci_specials::ndtri_exp(t(f64::NEG_INFINITY)).approx_f64(),
        f64::NEG_INFINITY
    );
    assert_eq!(tsci_specials::ndtri_exp(t(0.0)).approx_f64(), f64::INFINITY);
    assert!(tsci_specials::ndtri_exp(t(1.0)).is_nan());
    // "ndtri_exp -2^35 < y < -2048" (gh-458)
    for (y, desired) in [
        (-2e5, -632.443881253468),
        (-1e6, -1414.2077829910174),
        (-1e7, -4472.133869964196),
    ] {
        check_rel(
            &format!("ndtri_exp({y:e})"),
            tsci_specials::ndtri_exp(t(y)),
            desired,
            2e-15,
        );
    }
}

/// `test_owens_t.cpp`, "owens_t large h small a".
fn xsf_owens_t() {
    for (h, a, desired) in [
        (5.0, 1e-10, 5.931152735254122e-17),
        (6.0, 1e-14, 2.423926559560457e-23),
        (8.0, 1e-3, 2.0155423762820997e-18),
    ] {
        let out = tsci_specials::owens_t(h, a);
        check_rel(&format!("owens_t({h}, {a})"), out, desired, 1e-13);
    }
}

fn xsf_regressions<T: Real>() {
    xsf_erfcinv_subnormal::<T>();
    xsf_fresnel_huge::<T>();
    xsf_ndtri_exp::<T>();
}

#[test]
fn f64_xsf_regressions() {
    xsf_regressions::<f64>();
    xsf_owens_t();
}

// ----------------------------------------------------------------- Df64

#[cfg(feature = "xprec")]
mod df64 {
    use super::*;
    use xprec::Df64;

    /// Relative tolerance of the `Df64` result against mpmath.
    ///
    /// The figures are those of the mapping table in `lib.rs`; the worst errors
    /// measured are in the comments, each tolerance 3x or more above them.
    fn tolerance(name: &str, _a: &[f64]) -> f64 {
        match name {
            // `1 - erf` just below the switch to the continued fraction at 1.5
            // cancels by up to a factor 30 (worst 1.16e-30, `erfc(1.6317)`;
            // erfcx 1.10e-30, ndtr 1.11e-30, log_ndtr 1.12e-30).
            "erfc" | "erfcx" | "ndtr" | "log_ndtr" => 5e-30,
            // Worst: erfi 8.7e-31 (x = 6.47), dawsn 4.0e-31, fresnel_s 3.0e-31,
            // fresnel_c 6.2e-31 (x = 1.6, next to the switch at 1.5).
            "erfi" => 3e-30,
            "dawsn" | "fresnel_s" | "fresnel_c" => 2e-30,
            // Worst: erf 7.8e-32, erfinv 1.4e-31, erfcinv 3.0e-31, ndtri 1.0e-31,
            // ndtri_exp 1.5e-31.
            _ => 1e-30,
        }
    }

    /// The functions with a `Df64` version.
    fn df64_names(names: &[&'static str]) -> Vec<&'static str> {
        names
            .iter()
            .copied()
            .filter(|n| !F64_ONLY.contains(n))
            .collect()
    }

    fn check(
        what: &str,
        points: impl Fn(&str) -> Vec<(Vec<Df64>, (f64, f64), usize)>,
        names: &[&str],
    ) {
        let mut worst = vec![];
        let mut fails = vec![];
        for &name in names {
            let mut w = Worst::default();
            for (a, d, line) in points(name) {
                let args: Vec<f64> = a.iter().map(|x| x.hi()).collect();
                let tol = tolerance(name, &args);
                let got = eval::<Df64>(name, &a);
                let e = error(got, d, 0.0);
                w.add(e, tol, &args);
                if e.is_nan() || e > tol {
                    fails.push(format!(
                        "{name} line {line} {a:?}: got {got:?}, mpmath {d:?}, error {e:e} > {tol:e}"
                    ));
                }
            }
            worst.push((name, w));
        }
        finish(what, &worst, &fails);
    }

    #[test]
    fn df64_matches_mpmath_on_xsref_points() {
        check(
            "Df64 against mpmath at the xsref points",
            |name| {
                xsref_rows(name)
                    .into_iter()
                    .filter_map(|r| {
                        let d = r.dd?;
                        Some((r.args.iter().map(|&x| Df64::from(x)).collect(), d, r.line))
                    })
                    .collect()
            },
            &df64_names(&XSREF_NAMES),
        );
    }

    #[test]
    fn df64_matches_mpmath() {
        check(
            "Df64 against mpmath at the generated points",
            |name| {
                rows(name)
                    .into_iter()
                    .map(|r| (r.args_as::<Df64>(), r.reference, r.line))
                    .collect()
            },
            &df64_names(&NAMES),
        );
    }

    /// Where mpmath has no value (outside the domain, poles, non-finite
    /// arguments), the `Df64` result rounded to `f64` satisfies xsf's criterion
    /// against SciPy's value.
    #[test]
    fn df64_matches_xsref_where_mpmath_is_undefined() {
        let mut fails = vec![];
        let mut n = 0;
        for name in df64_names(&XSREF_NAMES) {
            for r in xsref_rows(name) {
                if r.dd.is_some() || r.tol.is_infinite() {
                    continue;
                }
                n += 1;
                let a: Vec<Df64> = r.args.iter().map(|&x| Df64::from(x)).collect();
                let got = eval::<Df64>(name, &a).hi();
                let e = extended_relative_error(got, r.desired);
                let tol = adjust_tolerance(r.tol);
                if e.is_nan() || e > tol {
                    fails.push(format!(
                        "{name} line {} {:?}: got {got:e}, desired {:e}, error {e:e} > {tol:e}",
                        r.line, r.args, r.desired
                    ));
                }
            }
        }
        // Without the f64-only `owens_t` and `voigt_profile` rows.
        assert!(n > 30, "only {n} rows");
        assert!(fails.is_empty(), "{}", fails.join("\n"));
    }

    #[test]
    fn df64_special_values() {
        check_special_values::<Df64>(Df64::from, |x| x.hi());
    }

    #[test]
    fn df64_xsf_regressions() {
        xsf_regressions::<Df64>();
    }
}
