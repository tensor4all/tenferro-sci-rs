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
//! On macOS, the row in `APPLE_LIBM_ALLOWANCES` is checked against a
//! per-row allowance instead of `adjust_tolerance(tol)` (see
//! `docs/upstream-issues.md`, "Apple libm").
//!
//! `f64_matches_xsref`, `apple_libm_allowances_are_needed` and
//! `tolerance_is_the_gcc_column_on_every_platform` run in every configuration;
//! the two `Df64` tests need the `xprec` feature (opt-in, off by default).

#[path = "common_hyp/mod.rs"]
mod common_hyp;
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
        "wright_bessel" => tsci_specials::wright_bessel(a[0], a[1], a[2]),
        "log_wright_bessel" => tsci_specials::log_wright_bessel(a[0], a[1], a[2]),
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
        "hyp2f1" | "hyp2f1_cancel" => tsci_specials::hyp2f1(a[0], a[1], a[2], a[3]),
        "hyperu" => tsci_specials::hyperu(a[0], a[1], a[2]),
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

/// The hypergeometric tables (#15): hyp2f1 from `scipy_special_tests` and from
/// `transform_cancellation`, and the subset of the hyperu table (see its CSV header).
const HYP_NAMES: [&str; 3] = ["hyp2f1", "hyp2f1_cancel", "hyperu"];

/// Wright's generalized Bessel function (#20).
const WRIGHT_NAMES: [&str; 2] = ["wright_bessel", "log_wright_bessel"];

/// Every table: the older families, the exponential integrals and the hypergeometric functions.
fn all_names() -> Vec<&'static str> {
    NAMES
        .into_iter()
        .chain(EXPINT_NAMES)
        .chain(HYP_NAMES)
        .chain(WRIGHT_NAMES)
        .collect()
}

/// `c` a non-positive integer with `a` or `b` a non-positive integer not below it (a polynomial).
fn strict_polynomial_before_pole(a: &[f64]) -> bool {
    let nonpos = |v: f64| v <= 0.0 && v == v.floor();
    nonpos(a[2]) && ((nonpos(a[0]) && a[0] >= a[2]) || (nonpos(a[1]) && a[1] >= a[2]))
}

/// xsf's test skips the rows of the hyp2f1 table whose reference is a SciPy fallback value with
/// `a == -1` and `c != 0` (gh-4446: SciPy's old `hyp2f1(-1, b, c, x)` was wrong there). The
/// mathematical value is `1 - b x / c`, checked by `tests/xsf_hypergeometric.rs`.
fn xsf_skips(name: &str, r: &refdata::XsrefRow) -> bool {
    (name.starts_with("hyp2f1") && r.fallback && r.args[0] == -1.0 && r.args[2] != 0.0)
        // xsref's hyperu(a, b > 1, 0) rows hold SciPy's pre-gh-542 value (infinity, also for the
        // finite polynomial of a negative integer a); xsf fixed it, see xsf_hypergeometric.rs.
        || (name == "hyperu" && r.args[2] == 0.0 && r.args[1] > 1.0)
        // xsf returns NaN for 2F1(a, b; c; x) with c a non-positive integer even where a or b is a
        // non-positive integer not below c (a polynomial that ends before the pole of c); the `f64`
        // kernel returns the polynomial (`f64_returns_the_correct_value_where_xsf_is_wrong` in
        // `xsf_hypergeometric.rs`).
        || (name.starts_with("hyp2f1") && r.desired.is_nan() && strict_polynomial_before_pole(&r.args))
}

/// The value a row expects here. `ellipkinc(phi, 1)` is odd in `phi`: for
/// `phi <= -π/2` it is `-∞` where xsf (and xsref) give `+∞`
/// (`docs/upstream-issues.md`).
fn corrected(name: &str, r: &refdata::XsrefRow) -> f64 {
    if name == "ellipkinc" && r.args[1] == 1.0 && r.args[0] < 0.0 && r.desired == f64::INFINITY {
        -r.desired
    } else {
        r.desired
    }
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
const APPLE_LIBM_ALLOWANCES: [(&str, usize, f64); 1] = [
    // binom(458.139..., 56.000...): one ulp of `ln`; observed 4.3956e-13.
    ("binom", 2030, 4.4e-13),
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

/// Lines of xsref's `pmv.csv` (scipy/xsref c5fde949) whose `desired` value, computed by xsf, is wrong
/// by more than that of [`pmv_tolerances`]: `lpmv0` loses digits (`docs/upstream-issues.md`).
const PMV_XSF_ERRORS: [usize; 2] = [27, 1609];

/// The arguments and `f64` tolerances of `tests/data/pmv_degree.csv`, from the condition number of the
/// mpmath references. It has every xsref row that does not take xsf's kernel.
fn pmv_tolerances() -> Vec<([f64; 3], f64)> {
    include_str!("data/pmv_degree.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.contains('|'))
        .map(|l| {
            let f: Vec<f64> = l.split(',').map(|c| c.parse().unwrap()).collect();
            ([f[0], f[1], f[2]], f[5])
        })
        .collect()
}

#[test]
fn f64_matches_xsref() {
    let mut report = Report::default();
    let pmv = pmv_tolerances();
    for name in all_names() {
        let mut fails = vec![];
        for r in xsref_rows(name) {
            if xsf_skips(name, &r) {
                continue;
            }
            let got = eval::<f64>(name, &r.args);
            let e = extended_relative_error(got, corrected(name, &r));
            let mut tol = f64_tolerance(name, r.line, r.tol);
            if (name == "hyperu" || name == "hyp2f1") && e > tol {
                let mp = r.dd.zip(r.dd_scale);
                tol = tol.max(condition_tolerance(name, &r.args, r.desired, mp));
            }
            // `pmv` where it is not xsf's kernel. Its accuracy is checked against mpmath at these
            // rows in `pmv_degree.rs`; here it has to agree with SciPy to the same tolerance.
            let own = |p: &&([f64; 3], f64)| name == "pmv" && p.0[..] == r.args[..];
            if let Some(&(_, t)) = pmv.iter().find(own) {
                if PMV_XSF_ERRORS.contains(&r.line) {
                    let dd = r.dd.expect("mpmath value").0;
                    let xsf = extended_relative_error(r.desired, dd);
                    assert!(xsf > t, "pmv line {}: xsref is accurate", r.line);
                    continue;
                }
                tol = tol.max(t);
            }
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

/// The a priori `f64` bound of `tests/hypergeometric.rs`, `64 2^-52 (1 + κ)` relative, with
/// `κ = Σ |p ∂f/∂p| / |f|` over the arguments that are not exact integers (as the generator of
/// that file). `f64` `hyp2f1` and `hyperu` are evaluated by the algorithms of `generic`, not xsf's
/// kernels (see the mapping table), so xsf's own error envelope does not bound them where `κ` is
/// large (near a zero of `f`).
///
/// `κ` comes from the reference, never from the value under test alone: where the row has the
/// mpmath scale (`dd_scale = |f| + Σ |p ∂f/∂p|`, at 256 bits), `1 + κ = dd_scale / |dd|`; elsewhere
/// (the full hyperu table) the derivatives are central differences of the implementation with step
/// `1e-6 |p|`, divided by `|desired|`, xsref's value. A wrong result of `0` therefore cannot make
/// the tolerance infinite, and a tolerance that is not finite widens nothing (`0`).
fn condition_tolerance(
    name: &str,
    args: &[f64],
    desired: f64,
    mp: Option<((f64, f64), f64)>,
) -> f64 {
    let tol = |one_plus_kappa: f64| {
        let t = 64.0 * 2.0_f64.powi(-52) * one_plus_kappa;
        if t.is_finite() {
            t
        } else {
            0.0
        }
    };
    if let Some((d, scale)) = mp {
        return tol(scale / d.0.abs());
    }
    let mut kappa = 0.0;
    for i in 0..args.len() {
        let p = args[i];
        if p == p.trunc() {
            continue;
        }
        let h = 1e-6 * p.abs();
        let at = |d: f64| {
            let mut q = args.to_vec();
            q[i] = p + d;
            eval::<f64>(name, &q)
        };
        kappa += (p * (at(h) - at(-h)) / (2.0 * h)).abs();
    }
    tol(1.0 + kappa / desired.abs())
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
        // (worst measured 1.2e-29), any other degree along the differential equation.
        "pmv" => 1e-28,
        // Integer-order Bessel functions (#12). Worst measured over the xsref points: j0
        // 1.1e-30, j1 2.8e-30, y0 3.5e-32, y1 3.6e-32 (with the absolute allowance of
        // `bessel_scale` next to their zeros), i and k at most 4.2e-32.
        "j0" | "j1" | "y0" | "y1" => 1e-29,
        "i0" | "i0e" | "i1" | "i1e" | "k0" | "k0e" | "k1" | "k1e" => 1e-30,
        // The hypergeometric functions (#15) have their own a priori tolerance
        // (`df64_matches_mpmath_on_hyp_xsref_points`).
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
    for name in all_names()
        .into_iter()
        .filter(|&n| n != "gammasgn" && !HYP_NAMES.contains(&n))
    {
        let mut fails = vec![];
        for r in xsref_rows(name) {
            let Some(d) = r.dd else { continue };
            let a: Vec<Df64> = r.args.iter().map(|&x| Df64::from(x)).collect();
            let got = eval::<Df64>(name, &a);
            // Wright's function: the documented bound, ε (64 + 4 S) relative and, for the
            // logarithm, ε (64 |L| + 4 S) absolute, ε = 2^-106.
            let tol = if WRIGHT_NAMES.contains(&name) {
                let size = r.dd_scale.unwrap_or(0.0);
                let size = if name == "log_wright_bessel" && d.0 != 0.0 {
                    size / d.0.abs()
                } else {
                    size
                };
                2.0_f64.powi(-106) * (64.0 + 4.0 * size)
            } else {
                dd_tolerance(name, &r.args)
            };
            // Absolute error 24 ε scale, ε = 2^-105 (measured worst 1.6 ε scale).
            let scale = if matches!(name, "j0" | "j1" | "y0" | "y1") {
                bessel_scale(r.args[0])
            } else {
                refdata::jacobi_scale(name, r.args[0], r.args.get(1).copied().unwrap_or(0.0), d.0)
            };
            // Wright's function below the normal range: in units of the smallest subnormal.
            let e = if WRIGHT_NAMES.contains(&name) && d.0.abs() < f64::MIN_POSITIVE {
                let units = ((got.approx_f64() - d.0) / f64::from_bits(1)).abs();
                if units <= 4.0 && !(got.approx_f64() < 0.0 && d.0 >= 0.0) {
                    0.0
                } else {
                    f64::INFINITY
                }
            } else {
                error(
                    got,
                    d,
                    refdata::jacobi_floor(scale, 24.0, 2.0_f64.powi(-105), tol)
                        .max(refdata::expint_floor(name, tol)),
                )
            };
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

/// `Df64` hypergeometric functions on the xsref points against the double-double mpmath value, with
/// the a priori tolerance of `common_hyp::df64_tolerance` (`C 2^-104 (scale + ...)`, the `dd_scale`
/// column holds the condition scale). A row in a declared fallback region must be the `f64` kernel's
/// value bit for bit (which `f64_matches_xsref` holds to xsf's criterion).
#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_hyp_xsref_points() {
    let mut report = Report::default();
    for name in HYP_NAMES {
        let function = if name == "hyperu" { "hyperu" } else { "hyp2f1" };
        let mut fails = vec![];
        let (mut worst, mut fallbacks, mut compared) = (0.0_f64, 0, 0usize);
        let rows = xsref_rows(name);
        // Every row with an mpmath value has its scale, and is compared: `xsf_skips` is about
        // xsref's `desired` column, not about mpmath's value.
        let with_mpmath = rows.iter().filter(|r| r.dd.is_some()).count();
        for r in rows {
            let Some(d) = r.dd else {
                continue;
            };
            let scale = r.dd_scale.unwrap_or_else(|| {
                panic!("{name} line {}: mpmath value without its scale", r.line)
            });
            compared += 1;
            let a: Vec<Df64> = r.args.iter().map(|&x| Df64::from(x)).collect();
            let got = eval::<Df64>(name, &a);
            let tol =
                common_hyp::df64_tolerance(function, &r.args, d.0, scale * 2.0_f64.powi(-104));
            let e = {
                let diff = (got - Df64::from_dd(d.0, d.1)).abs().approx_f64();
                if got.is_nan() || !diff.is_finite() {
                    f64::INFINITY
                } else {
                    diff
                }
            };
            let fail = |fails: &mut Vec<Failure>, error: f64| {
                fails.push(Failure {
                    line: r.line,
                    args: r.args.clone(),
                    got: got.approx_f64(),
                    desired: d.0,
                    error,
                    tol,
                });
            };
            if common_hyp::df64_fallback(function, &r.args).is_some() {
                fallbacks += 1;
                let k = eval::<f64>(name, &r.args);
                let same = got.lo() == 0.0
                    && (got.approx_f64().to_bits() == k.to_bits() || (got.is_nan() && k.is_nan()));
                if !same {
                    fail(&mut fails, f64::INFINITY);
                }
                continue;
            }
            if !d.0.is_finite() {
                // An infinite (or NaN) mpmath value: the same, exactly.
                let same = (d.0.is_nan() && got.is_nan()) || got.approx_f64() == d.0;
                if !same {
                    fail(&mut fails, f64::INFINITY);
                }
                continue;
            }
            // A subnormal reference has no double-double low word: compare relatively at 1e-15.
            let tol = if d.0.abs() < 1e-292 {
                tol.max(1e-15 * d.0.abs())
            } else {
                tol
            };
            // A tolerance that is not finite would accept anything: a failure of the harness.
            if !(tol.is_finite() && e <= tol) {
                fail(&mut fails, e);
            } else if tol > 0.0 {
                worst = worst.max(e / tol);
            }
        }
        assert!(
            compared == with_mpmath && compared > 0,
            "{name}: {compared} rows compared of {with_mpmath} with an mpmath value"
        );
        println!(
            "{name}: Df64 worst error / tolerance {worst:.3}, {compared} rows, {fallbacks} fallback rows"
        );
        report.add(name, &fails);
    }
    report.assert_empty("Df64 hypergeometric against mpmath");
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
            if r.dd.is_some() || r.tol.is_infinite() || xsf_skips(name, &r) {
                continue;
            }
            let a: Vec<Df64> = r.args.iter().map(|&x| Df64::from(x)).collect();
            let got = eval::<Df64>(name, &a).approx_f64();
            let e = extended_relative_error(got, corrected(name, &r));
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

/// xsf's criterion, widened by [`condition_tolerance`] as in `f64_matches_xsref`, on every row
/// of the xsref hyperu table (250,814 rows), `f64` only.
///
/// The committed `tests/data/xsref/hyperu.csv` holds a deterministic subset (the rule is in its
/// header and in `scripts/import_xsref.py`). This test reads the full table from the CSV that
/// `uv run scripts/import_xsref.py --full-hyperu PATH /path/to/xsref` writes (`a,b,x,desired,tol`
/// per row, `tol` the `gcc-linux-x86_64` column); run it with
///
/// ```text
/// XSREF_HYPERU_FULL_CSV=PATH cargo test -p tsci-specials --release --test xsref -- --ignored hyperu_f64_matches_the_full_xsref_table --nocapture
/// ```
#[test]
#[ignore = "needs the full hyperu table: XSREF_HYPERU_FULL_CSV (see the doc comment)"]
fn hyperu_f64_matches_the_full_xsref_table() {
    let path = std::env::var("XSREF_HYPERU_FULL_CSV")
        .expect("set XSREF_HYPERU_FULL_CSV to the file written by import_xsref.py --full-hyperu");
    let text = std::fs::read_to_string(&path).expect("read the full table");
    let mut rows = 0usize;
    let mut skipped = 0usize;
    let mut fails = vec![];
    let mut worst = 0.0f64;
    for (i, l) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
    {
        let f: Vec<f64> = l
            .split(',')
            .map(|s| s.trim().parse().expect("number"))
            .collect();
        let (a, b, x, desired, tol) = (f[0], f[1], f[2], f[3], f[4]);
        if x == 0.0 && b > 1.0 {
            // xsref holds SciPy's pre-gh-542 infinity (see `xsf_skips`)
            skipped += 1;
            continue;
        }
        let got = tsci_specials::hyperu(a, b, x);
        let e = extended_relative_error(got, desired);
        let mut t = adjust_tolerance(tol);
        if e > t {
            t = t.max(condition_tolerance("hyperu", &[a, b, x], desired, None));
        }
        rows += 1;
        if e.is_nan() || e > t {
            fails.push(format!("line {}: hyperu({a:e}, {b:e}, {x:e}) = {got:e}, desired {desired:e}, error {e:e}, tolerance {t:e}", i + 1));
        } else {
            worst = worst.max(e / t);
        }
    }
    println!("hyperu full table: {rows} rows compared, {skipped} skipped (x = 0, b > 1), {} failures, worst error / tolerance among passing rows {worst:.3}", fails.len());
    for f in fails.iter().take(20) {
        println!("{f}");
    }
    if std::env::var("HYP_REPORT").is_ok() {
        let nonpos = |v: f64| v <= 0.0 && v == v.floor();
        let (mut poly, mut near, mut tiny) = (0, 0, 0);
        for f in &fails {
            let nums: Vec<f64> = f
                .split(['(', ')', ','])
                .skip(1)
                .take(3)
                .map(|t| t.trim().parse().unwrap_or(f64::NAN))
                .collect();
            let (a, b) = (nums[0], nums[1]);
            if nonpos(a) || nonpos(a - b + 1.0) {
                poly += 1;
            } else if (b - b.round()).abs() < 1e-3 {
                near += 1;
            } else if a.abs() < 1e-8 {
                tiny += 1;
            }
        }
        println!(
            "failures by region: polynomial {poly}, near-integer b {near}, tiny a {tiny}, other {}",
            fails.len() - poly - near - tiny
        );
    }
    assert_eq!(rows + skipped, 250_814, "the full table has 250,814 rows");
    assert!(
        fails.is_empty(),
        "{} of {rows} rows fail xsf's criterion",
        fails.len()
    );
}
