//! xsf's own test tables (scipy/xsref), imported by `scripts/import_xsref.py`.
//!
//! Three tests check every row of every table:
//!
//! * `f64_matches_xsref`: the `f64` result satisfies xsf's own criterion from
//!   its test suite (`tests/testing_utils.h`, `xsf/fp_error_metrics.h`):
//!   `extended_relative_error(got, desired) <= adjust_tolerance(tol)`, where
//!   `tol` is xsref's per-row tolerance (the error xsf itself shows) and
//!   `adjust_tolerance` is `4 max(eps, tol)`.
//! * `df64_matches_mpmath_on_xsref_points`: where xsref provides an mpmath
//!   value as a double-double (`dd`), the `Df64` result must agree with it to
//!   a per-function relative tolerance (`1e-29` for gamma, lgamma, rgamma,
//!   digamma, zeta; `2e-30` for lbeta; `5e-30 max(1, |ln B|)` for beta; see
//!   `dd_tolerance` for the rest, including the elliptic family).
//! * `df64_matches_xsref_where_mpmath_is_undefined`: where mpmath has no value
//!   (poles, outside the domain, non-finite inputs), the `Df64` result rounded
//!   to `f64` must satisfy xsf's criterion against SciPy's value, i.e. the
//!   double-double path returns the same special values as SciPy.
//!
//! On macOS, the three rows in `APPLE_LIBM_ALLOWANCES` are checked against a
//! per-row allowance instead of `adjust_tolerance(tol)` (see
//! `docs/upstream-issues.md`, "Apple libm").
//!
//! `f64_matches_xsref`, `apple_libm_allowances_are_needed` and
//! `tolerance_is_the_gcc_column_on_every_platform` run in every configuration;
//! the two `Df64` tests need the `xprec` feature (opt-in, off by default).

#[path = "../src/refdata.rs"]
mod refdata;

#[cfg(feature = "xprec")]
use refdata::error;
use refdata::{adjust_tolerance, extended_relative_error, xsref_rows};
use tsci_specials::Real;
#[cfg(feature = "xprec")]
use xprec::Df64;

fn eval<T: Real>(name: &str, a: &[T]) -> T {
    match name {
        "gamma" => tsci_specials::gamma(a[0]),
        "lgamma" => tsci_specials::lgamma(a[0]),
        "rgamma" => tsci_specials::rgamma(a[0]),
        "gammasgn" => tsci_specials::gammasgn(a[0]),
        "digamma" => tsci_specials::digamma(a[0]),
        "zeta" => tsci_specials::zeta(a[0], a[1]),
        "beta" => tsci_specials::beta(a[0], a[1]),
        "lbeta" => tsci_specials::lbeta(a[0], a[1]),
        "poch" => tsci_specials::poch(a[0], a[1]),
        "lgam1p" => tsci_specials::lgam1p(a[0]),
        "binom" => tsci_specials::binom(a[0], a[1]),
        "zetac" => tsci_specials::zetac(a[0]),
        "ellipk" => tsci_specials::ellipk(a[0]),
        "ellipkm1" => tsci_specials::ellipkm1(a[0]),
        "ellipe" => tsci_specials::ellipe(a[0]),
        "ellipkinc" => tsci_specials::ellipkinc(a[0], a[1]),
        "ellipeinc" => tsci_specials::ellipeinc(a[0], a[1]),
        "ellipj_sn" => tsci_specials::ellipj(a[0], a[1]).0,
        "ellipj_cn" => tsci_specials::ellipj(a[0], a[1]).1,
        "ellipj_dn" => tsci_specials::ellipj(a[0], a[1]).2,
        "ellipj_ph" => tsci_specials::ellipj(a[0], a[1]).3,
        // Exponential and trigonometric integrals (#10). `n` and `k` are integers stored as f64.
        "exp1" => tsci_specials::exp1(a[0]),
        "expi" => tsci_specials::expi(a[0]),
        "scaled_exp1" => tsci_specials::scaled_exp1(a[0]),
        "exprel" => tsci_specials::exprel(a[0]),
        "expn" | "expn_p" => tsci_specials::expn(a[0].approx_f64() as i64, a[1]),
        "sici_si" => tsci_specials::sici(a[0]).0,
        "sici_ci" => tsci_specials::sici(a[0]).1,
        "shichi_shi" => tsci_specials::shichi(a[0]).0,
        "shichi_chi" => tsci_specials::shichi(a[0]).1,
        "spence" => tsci_specials::spence(a[0]),
        "lambertw" => tsci_specials::lambertw(a[0], a[1].approx_f64() as i64),
        "pmv" => tsci_specials::pmv(a[0], a[1], a[2]),
        "j0" => tsci_specials::j0(a[0]),
        "j1" => tsci_specials::j1(a[0]),
        "y0" => tsci_specials::y0(a[0]),
        "y1" => tsci_specials::y1(a[0]),
        "i0" => tsci_specials::i0(a[0]),
        "i0e" => tsci_specials::i0e(a[0]),
        "i1" => tsci_specials::i1(a[0]),
        "i1e" => tsci_specials::i1e(a[0]),
        "k0" => tsci_specials::k0(a[0]),
        "k0e" => tsci_specials::k0e(a[0]),
        "k1" => tsci_specials::k1(a[0]),
        "k1e" => tsci_specials::k1e(a[0]),
        _ => unreachable!("{name}"),
    }
}

/// The tables of the exponential integral family (#10), checked like the others.
const EXPINT_NAMES: [&str; 12] = [
    "exp1",
    "expi",
    "scaled_exp1",
    "exprel",
    "expn",
    "expn_p",
    "sici_si",
    "sici_ci",
    "shichi_shi",
    "shichi_chi",
    "spence",
    "lambertw",
];

/// Every table: the older families and the exponential integrals.
fn all_names() -> Vec<&'static str> {
    NAMES.into_iter().chain(EXPINT_NAMES).collect()
}

const NAMES: [&str; 34] = [
    "gamma",
    "lgamma",
    "rgamma",
    "gammasgn",
    "digamma",
    "zeta",
    "beta",
    "lbeta",
    "poch",
    "lgam1p",
    "binom",
    "zetac",
    "ellipk",
    "ellipkm1",
    "ellipe",
    "ellipkinc",
    "ellipeinc",
    "ellipj_sn",
    "ellipj_cn",
    "ellipj_dn",
    "ellipj_ph",
    "pmv",
    "j0",
    "j1",
    "y0",
    "y1",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "k0",
    "k0e",
    "k1",
    "k1e",
];

/// One failing row.
struct Failure {
    line: usize,
    args: Vec<f64>,
    got: f64,
    desired: f64,
    error: f64,
    tol: f64,
}

/// Collects failures per function and reports them all at the end.
#[derive(Default)]
struct Report {
    lines: Vec<String>,
    count: usize,
}

impl Report {
    fn add(&mut self, name: &str, fails: &[Failure]) {
        if fails.is_empty() {
            return;
        }
        self.count += fails.len();
        self.lines.push(format!("{name}: {} failures", fails.len()));
        for f in fails.iter().take(10) {
            self.lines.push(format!(
                "  line {} args {:?}: got {:e}, desired {:e}, error {:e}, tolerance {:e}",
                f.line, f.args, f.got, f.desired, f.error, f.tol
            ));
        }
    }

    fn assert_empty(&self, what: &str) {
        assert!(
            self.count == 0,
            "{what}: {} failures in total\n{}",
            self.count,
            self.lines.join("\n")
        );
    }
}

/// Rows whose `f64` result on macOS (aarch64) exceeds the `gcc-linux-x86_64`
/// bound because Apple libm is not correctly rounded; each row is described in
/// `docs/upstream-issues.md` ("Apple libm"). On macOS these rows are checked
/// against the listed allowance, the observed error rounded up; every other row,
/// and every row on other platforms, keeps the `gcc-linux-x86_64` bound.
const APPLE_LIBM_ALLOWANCES: [(&str, usize, f64); 3] = [
    // binom(458.139..., 56.000...): one ulp of `ln`; observed 4.3956e-13.
    ("binom", 2030, 4.4e-13),
    // pmv(±5, -11.3, -0.557): `lpmv0`'s digamma expansion; observed 2.54e-15, 2.53e-15.
    ("pmv", 587, 2.6e-15),
    ("pmv", 1412, 2.6e-15),
];

/// The `f64` tolerance of one xsref row: xsf's criterion on the
/// `gcc-linux-x86_64` column, widened on macOS for `APPLE_LIBM_ALLOWANCES` only.
fn f64_tolerance(name: &str, line: usize, tol: f64) -> f64 {
    let gcc = adjust_tolerance(tol);
    let allowance = APPLE_LIBM_ALLOWANCES
        .iter()
        .find(|&&(n, l, _)| n == name && l == line)
        .map(|&(_, _, allowed)| allowed);
    match allowance {
        Some(allowed) if cfg!(target_os = "macos") => gcc.max(allowed),
        _ => gcc,
    }
}

/// Every allowance names an existing row and is wider than that row's
/// `gcc-linux-x86_64` bound; on macOS the row still needs it, so an allowance
/// that a libm change makes unnecessary fails here instead of lingering.
#[test]
fn apple_libm_allowances_are_needed() {
    for &(name, line, allowed) in &APPLE_LIBM_ALLOWANCES {
        let row = xsref_rows(name)
            .into_iter()
            .find(|r| r.line == line)
            .unwrap_or_else(|| panic!("{name}.csv line {line}"));
        let gcc = adjust_tolerance(row.tol);
        assert!(
            allowed > gcc,
            "{name} line {line}: allowance {allowed:e} <= gcc bound {gcc:e}"
        );
        if cfg!(target_os = "macos") {
            let e = extended_relative_error(eval::<f64>(name, &row.args), row.desired);
            assert!(
                e > gcc,
                "{name} line {line}: error {e:e} is within the gcc bound {gcc:e}; \
                 remove its allowance"
            );
        }
    }
}

#[test]
fn f64_matches_xsref() {
    let mut report = Report::default();
    for name in all_names() {
        let mut fails = vec![];
        for r in xsref_rows(name) {
            let got = eval::<f64>(name, &r.args);
            let e = extended_relative_error(got, r.desired);
            let tol = f64_tolerance(name, r.line, r.tol);
            if e.is_nan() || e > tol {
                fails.push(Failure {
                    line: r.line,
                    args: r.args.clone(),
                    got,
                    desired: r.desired,
                    error: e,
                    tol,
                });
            }
        }
        report.add(name, &fails);
    }
    report.assert_empty("f64 against xsref");
}

/// Tolerance of the `Df64` result against the mpmath value.
#[cfg(feature = "xprec")]
fn dd_tolerance(name: &str, args: &[f64]) -> f64 {
    match name {
        "gamma" | "lgamma" | "rgamma" | "digamma" | "zeta" => 1e-29,
        "lbeta" => 2e-30,
        // Worst measured over the xsref points: poch 1.1e-30, lgam1p 9.2e-31,
        // zetac 2.1e-30 (a 5x margin or more).
        "poch" | "lgam1p" | "zetac" => 1e-29,
        // binom: 1.4e-29 where B(a, b) of large negative a goes through ln Γ
        // (error ~ |ln Γ| eps); 5e-29 is 3.6x the worst.
        "binom" => 5e-29,
        // beta is computed as exp(ln B): the relative error of B grows like
        // |ln B| eps, so the tolerance scales with max(1, |ln B|).
        "beta" => 5e-30 * tsci_specials::lbeta(args[0], args[1]).abs().max(1.0),
        // Elliptic family (#11). Worst measured over the xsref points: ellipk 1.1e-30,
        // ellipkm1 6.5e-32, ellipe 4.6e-32, ellipkinc 1.1e-31, ellipeinc 1.1e-31,
        // ellipj_ph 4.7e-32. ellipj_sn, _cn and _dn also allow an absolute error
        // of 24 eps |u| sqrt(max(1, 1 - m)) (see `refdata::jacobi_scale`).
        "ellipk" => 5e-30,
        "ellipkm1" | "ellipe" | "ellipkinc" | "ellipeinc" => 1e-30,
        "ellipj_sn" | "ellipj_cn" | "ellipj_dn" => 1e-29,
        "ellipj_ph" => 5e-30,
        // Exponential and trigonometric integrals (#10): the worst measured errors are in the
        // mapping table of `lib.rs`. Ci beyond 2^50 has the accuracy of the f64 trigonometric
        // functions; Ei, Ci and Chi also allow an absolute error next to their zeros
        // (`refdata::expint_floor`).
        "sici_ci" if args[0].abs() > 2.0_f64.powi(50) => 1e-15,
        "exp1" | "expi" | "scaled_exp1" | "expn" | "expn_p" | "sici_ci" => 1e-29,
        "exprel" | "spence" | "sici_si" | "shichi_shi" | "shichi_chi" | "lambertw" => 1e-30,
        // pmv. An integer degree is evaluated by the double-double recurrence
        // (worst measured 1.2e-29); a non-integer degree by the f64 kernel, whose
        // series stops at 1e-14 (worst measured 9.6e-14).
        "pmv" if args[1] == args[1].floor() => 1e-28,
        "pmv" => 3e-13,
        // Integer-order Bessel functions (#12). Worst measured over the xsref points: j0
        // 1.1e-30, j1 2.8e-30, y0 3.5e-32, y1 3.6e-32 (with the absolute allowance of
        // `bessel_scale` next to their zeros), i and k at most 4.2e-32.
        "j0" | "j1" | "y0" | "y1" => 1e-29,
        "i0" | "i0e" | "i1" | "i1e" | "k0" | "k0e" | "k1" | "k1e" => 1e-30,
        _ => unreachable!("{name}"),
    }
}

/// Amplitude `1/sqrt(1 + |x|)` of J and Y: near their zeros the `Df64` accuracy is absolute,
/// about 1e-31 times this (the allowance is 24 eps scale, eps = 2^-105).
#[cfg(feature = "xprec")]
fn bessel_scale(x: f64) -> f64 {
    1.0 / (1.0 + x.abs()).sqrt()
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_xsref_points() {
    let mut report = Report::default();
    // gammasgn has no double-double values.
    for name in all_names().into_iter().filter(|&n| n != "gammasgn") {
        let mut fails = vec![];
        for r in xsref_rows(name) {
            let Some(d) = r.dd else { continue };
            let a: Vec<Df64> = r.args.iter().map(|&x| Df64::from(x)).collect();
            let got = eval::<Df64>(name, &a);
            let tol = dd_tolerance(name, &r.args);
            // Absolute error 24 ε scale, ε = 2^-105 (measured worst 1.6 ε scale).
            let scale = if matches!(name, "j0" | "j1" | "y0" | "y1") {
                bessel_scale(r.args[0])
            } else {
                refdata::jacobi_scale(name, r.args[0], r.args.get(1).copied().unwrap_or(0.0), d.0)
            };
            let e = error(
                got,
                d,
                refdata::jacobi_floor(scale, 24.0, 2.0_f64.powi(-105), tol)
                    .max(refdata::expint_floor(name, tol)),
            );
            if e.is_nan() || e > tol {
                fails.push(Failure {
                    line: r.line,
                    args: r.args.clone(),
                    got: got.approx_f64(),
                    desired: d.0,
                    error: e,
                    tol,
                });
            }
        }
        report.add(name, &fails);
    }
    report.assert_empty("Df64 against mpmath");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_xsref_where_mpmath_is_undefined() {
    let mut report = Report::default();
    for name in all_names() {
        let mut fails = vec![];
        for r in xsref_rows(name) {
            // Rows with an infinite tolerance are known disagreements with
            // SciPy marked by xsref.
            if r.dd.is_some() || r.tol.is_infinite() {
                continue;
            }
            let a: Vec<Df64> = r.args.iter().map(|&x| Df64::from(x)).collect();
            let got = eval::<Df64>(name, &a).approx_f64();
            let e = extended_relative_error(got, r.desired);
            let tol = adjust_tolerance(r.tol);
            if e.is_nan() || e > tol {
                fails.push(Failure {
                    line: r.line,
                    args: r.args.clone(),
                    got,
                    desired: r.desired,
                    error: e,
                    tol,
                });
            }
        }
        report.add(name, &fails);
    }
    report.assert_empty("Df64 against xsref where mpmath is undefined");
}

/// The tolerance is xsref's `gcc-linux-x86_64` column on every platform (issue
/// #8, `lib.rs`). A macOS-only `max` with the `clang-darwin-aarch64` column used
/// to loosen 1,259 rows across all twelve tables.
#[test]
fn tolerance_is_the_gcc_column_on_every_platform() {
    let row = xsref_rows("binom")
        .into_iter()
        .find(|r| r.line == 2030)
        .expect("binom.csv line 2030");
    // Columns: clang-darwin-aarch64 4.3956158062363253e-13, gcc-linux-x86_64 1.5231444905425505e-14.
    assert_eq!(row.tol, 1.5231444905425505e-14);
}
