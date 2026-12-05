//! The Kelvin functions of #66: `ber`, `bei`, `ker`, `kei` and their
//! derivatives `berp`, `beip`, `kerp`, `keip`.
//!
//! * `f64` against xsf's own reference tables (scipy/xsref, imported by
//!   `scripts/import_xsref.py`) with xsf's criterion and the `gcc-linux-x86_64`
//!   tolerances; against mpmath at the points of
//!   `scripts/gen_specials_reference.py` with the tolerance of xsf's
//!   algorithm (`f64_tolerance`), and against SciPy 1.16.3 there.
//! * `Df64` against mpmath double-double values at the xsref points and the
//!   generated points (`df64::TOL`), and against SciPy where mpmath has none.
//! * Both types against SciPy's exact results (`kelvin_special_values.csv`),
//!   the parity in `x`, xsf's hand-written Wronskian test
//!   (`tests/xsf_tests/test_kelvin.cpp` at commit
//!   `31177fd9a458539cf05c04d215341245d0245e53`, BSD-3-Clause, see
//!   `LICENSE-BSD-3-Clause-xsf`) and SciPy's `TestKelvin` values
//!   (`scipy/special/tests/test_basic.py`, SciPy 1.16.3, BSD-3-Clause).
//!
//! The error is relative to `max(|f|, |f + i g|)` for `x >= 1`, where `g` is the
//! other half of the complex pair (`ber`/`bei`, `ker`/`kei`, `berp`/`beip`,
//! `kerp`/`keip`), and relative to `|f|` below: both algorithms compute the pair
//! together, so next to a zero of `f` their error is a fraction of the
//! modulus. Only the `Df64` items are gated on `xprec`, so the `f64` tests also
//! run with `--no-default-features`. Every test prints its worst error per
//! function (`cargo test --test kelvin -- --nocapture`).

// Reference values keep the digits SciPy's tests give them.
#![allow(clippy::excessive_precision)]

#[path = "../src/refdata.rs"]
mod refdata;

use std::collections::HashMap;

use refdata::{
    adjust_tolerance, error, extended_relative_error, kelvin_special_values, rows, same,
    xsref_rows, Row,
};
use tsci_specials::Real;

const NAMES: [&str; 8] = ["ber", "bei", "ker", "kei", "berp", "beip", "kerp", "keip"];

fn eval<T: Real>(name: &str, x: T) -> T {
    match name {
        "ber" => tsci_specials::ber(x),
        "bei" => tsci_specials::bei(x),
        "ker" => tsci_specials::ker(x),
        "kei" => tsci_specials::kei(x),
        "berp" => tsci_specials::berp(x),
        "beip" => tsci_specials::beip(x),
        "kerp" => tsci_specials::kerp(x),
        "keip" => tsci_specials::keip(x),
        _ => unreachable!("{name}"),
    }
}

/// The other half of the complex pair `name` belongs to.
fn partner(name: &str) -> &'static str {
    match name {
        "ber" => "bei",
        "bei" => "ber",
        "ker" => "kei",
        "kei" => "ker",
        "berp" => "beip",
        "beip" => "berp",
        "kerp" => "keip",
        "keip" => "kerp",
        _ => unreachable!("{name}"),
    }
}

/// The second-kind functions, NaN for `x < 0`.
fn second_kind(name: &str) -> bool {
    matches!(name, "ker" | "kei" | "kerp" | "keip")
}

/// Worst error of one function, for the summary printed by each test.
#[derive(Default)]
struct Worst {
    error: f64,
    tol: f64,
    x: f64,
    rows: usize,
}

impl Worst {
    fn add(&mut self, e: f64, tol: f64, x: f64) {
        self.rows += 1;
        // Reported as a fraction of the tolerance, which depends on x.
        if e.is_finite() && (self.tol == 0.0 || e / tol > self.error / self.tol) {
            self.error = e;
            self.tol = tol;
            self.x = x;
        }
    }
}

/// Asserts that `fails` is empty, and prints the worst error per function.
fn finish(what: &str, worst: &[(&str, Worst)], fails: &[String]) {
    println!(
        "{what}: worst error per function relative to its tolerance (rows, error, tolerance, x)"
    );
    for (name, w) in worst {
        println!(
            "  {name:5} {:5} {:9.2e} {:9.2e} {:e}",
            w.rows, w.error, w.tol, w.x
        );
    }
    assert!(
        fails.is_empty(),
        "{what}: {} failures\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// The reference rows of `name` keyed by the bits of both input words.
fn by_input(name: &str) -> HashMap<(u64, u64), Row> {
    rows(name)
        .into_iter()
        .map(|r| ((r.args[0].0.to_bits(), r.args[0].1.to_bits()), r))
        .collect()
}

/// The `floor` of `refdata::error` for the row `r` of `name`: the modulus of the
/// complex pair for `x >= 1` (from the partner's row at the same input), 0 below.
fn floor(r: &Row, partners: &HashMap<(u64, u64), Row>) -> f64 {
    let x = r.args[0].0.abs();
    if x < 1.0 {
        return 0.0;
    }
    let key = (r.args[0].0.to_bits(), r.args[0].1.to_bits());
    let p = partners
        .get(&key)
        .unwrap_or_else(|| panic!("no partner row at x = {x:e}"));
    let m = r.reference.0.hypot(p.reference.0);
    if m.is_finite() {
        m
    } else {
        0.0
    }
}

const EPS: f64 = f64::EPSILON;

/// Units of the smallest subnormal allowed against a reference below
/// `f64::MIN_POSITIVE` (zero included).
const SUBNORMAL_UNITS: f64 = 4.0;

/// `refdata::error`, except below `f64::MIN_POSITIVE`, where `refdata::error`
/// accepts any result up to `MIN_POSITIVE` (so a zero would pass for a
/// representable subnormal): there a result within `SUBNORMAL_UNITS` units of
/// the smallest subnormal has error 0, any other the relative error
/// `|got - ref| / max(|ref|, floor)` (1 for a zero), which the caller's
/// relative tolerance then bounds as for a normal value.
fn kerror<T: Real>(got: T, reference: (f64, f64), floor: f64) -> f64 {
    if reference.0.abs() < f64::MIN_POSITIVE {
        let r = T::from_dd(reference.0, reference.1);
        let diff = (got - r).abs().approx_f64();
        if diff <= SUBNORMAL_UNITS * f64::from_bits(1) {
            return 0.0;
        }
        let denom = reference.0.abs().max(floor);
        return if denom > 0.0 && diff.is_finite() {
            diff / denom
        } else {
            f64::INFINITY
        };
    }
    error(got, reference, floor)
}

/// `|a_k(ν)| / x^k` for `k = km + 1`, the first term xsf's asymptotic sums
/// (`km` terms) leave out, `a_k(ν) = Π_{j <= k} (4ν² - (2j - 1)²) / (k! 8^k)`
/// (DLMF 10.17.1), the larger of `ν = 0` and `ν = 1`.
fn hankel_tail(x: f64, km: i32) -> f64 {
    let mut t = [1.0_f64; 2];
    for j in 1..=km + 1 {
        let m = f64::from(2 * j - 1);
        for (nu, tv) in t.iter_mut().enumerate() {
            let nu = nu as f64;
            *tv *= (4.0 * nu * nu - m * m).abs() / (8.0 * f64::from(j) * x);
        }
    }
    t[0].max(t[1])
}

/// The tolerance of the `f64` result (xsf's algorithm) against mpmath, relative
/// to `max(|f|, |f + i g|)` for `x >= 1` (see the module).
///
/// * `x < 1`: 8 ε (worst measured 2.2 ε, `ker`).
/// * `1 <= x < 10`, the power series: `max(8 ε, 2 ε c(x))` with the cancellation
///   `c(x)` of the series, `e^{(1 - 1/√2) x} / 2` for `ber`, `bei`, `berp`,
///   `beip` and `e^{(1 + 1/√2) x} (|ln(x/2)| + 1) / (2π)` for the others (the sum
///   of the terms over the modulus): 4.0e-9 at `x = 9.9` for the second kind,
///   where 5.4e-10 is measured (`keip`).
/// * `x >= 10`: `4 (t(x) + ε (1 + x))` with `t(x)` the first neglected term of
///   xsf's 18 (`x < 40`) or 10 asymptotic terms (`hankel_tail`; 4e-10
///   just above 10) and `ε x` the rounding of the phase `x/√2`.
fn f64_tolerance(name: &str, x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        8.0 * EPS
    } else if x < 10.0 {
        let c = if second_kind(name) {
            (x * (1.0 + core::f64::consts::FRAC_1_SQRT_2)).exp() * ((x / 2.0).ln().abs() + 1.0)
                / (2.0 * core::f64::consts::PI)
        } else {
            (x * (1.0 - core::f64::consts::FRAC_1_SQRT_2)).exp() / 2.0
        };
        (8.0 * EPS).max(2.0 * EPS * c)
    } else {
        let km = if x < 40.0 { 18 } else { 10 };
        4.0 * (hankel_tail(x, km) + EPS * (1.0 + x))
    }
}

/// Inputs where the crate deliberately differs from xsf and SciPy (see the
/// `f64` kernel and `docs/upstream-issues.md`): `x / 2` subnormal (xsf takes
/// `log` of the rounded or zero `x / 2`), `keip` below `x = 2.98e-154` (xsf's
/// `bei x / x` underflows), `|x|` between 1003.78 and the overflow of the result
/// near 1010, where xsf's `e^{x/√2}` overflows, and the first kind beyond
/// `f64::MAX / (2π)` (xsf: NaN).
fn scipy_comparable(name: &str, x: f64) -> bool {
    let ax = x.abs();
    if ax < 2.0 * f64::MIN_POSITIVE {
        return !second_kind(name);
    }
    if name == "keip" && 0.25 * ax * ax < f64::MIN_POSITIVE {
        return false;
    }
    if ax > f64::MAX / (2.0 * core::f64::consts::PI) {
        return second_kind(name);
    }
    !((ax / 2.0_f64.sqrt()).exp().is_infinite() && ax < 1011.0 && !second_kind(name))
}

/// The larger modulus of `ber x + i bei x` and `ber' x + i bei' x` at each
/// generated input (keyed by the bits of both words).
fn first_kind_scale() -> HashMap<(u64, u64), f64> {
    let mut m: HashMap<(u64, u64), f64> = HashMap::new();
    for (a, b) in [("ber", "bei"), ("berp", "beip")] {
        let other = by_input(b);
        for (key, r) in by_input(a) {
            let v = r.reference.0.hypot(other[&key].reference.0);
            let e = m.entry(key).or_insert(0.0);
            *e = e.max(v);
        }
    }
    m
}

/// The `f64` result agrees with SciPy's value of the same algorithm to what
/// separates two builds of it, so that a slip in the port (a term count, a
/// stopping rule) does not pass:
///
/// * non-finite or zero results: the same value, with the sign of zero;
/// * the series of the first kind (`|x| < 10`): 2 ε relative (it uses
///   arithmetic only, so the two are identical);
/// * the series of the second kind (`x < 10`): `8 ε (1 + |ln(x/2)|) S`, one ulp
///   of the libm `log` times the first-kind values it multiplies, `S` from
///   [`first_kind_scale`];
/// * the asymptotic sums (`|x| >= 10`): `16 ε (1 + |x|)` of `max(|f|, |f + i g|)`,
///   the libm `cos`, `sin`, `exp` of the phase `x/√2` (7.5e-15 relative measured).
fn scipy_parity(name: &str, x: f64, got: f64, s: f64, floor: f64, first: f64) -> bool {
    if !(got.is_finite() && s.is_finite()) || got == 0.0 || s == 0.0 {
        return same(got, s) || (got.is_nan() && s.is_nan());
    }
    let ax = x.abs();
    let d = (got - s).abs();
    let scale = s.abs().max(floor);
    if ax >= 10.0 {
        d <= 16.0 * EPS * (1.0 + ax) * scale
    } else if !second_kind(name) {
        d <= 2.0 * EPS * scale
    } else {
        d <= 8.0 * EPS * (1.0 + (ax / 2.0).ln().abs()) * first.max(scale)
    }
}

// ------------------------------------------------------------------- f64 vs xsref

/// xsref tolerances at or above this are left out of the reported worst errors:
/// the 117 `kei` rows (`x = 0` and `x >= 1273`) whose reference is `-∞` with an
/// infinite tolerance; the values are `-π/4` and 0 (`docs/upstream-issues.md`,
/// "scipy/xsref: wrong `kei` references"). They are checked against mpmath in
/// `f64_kei_is_accurate_where_xsref_is_not`.
const BAD_REFERENCE: f64 = 1e-3;

/// xsf's criterion on every row of every table: `extended_relative_error <=
/// adjust_tolerance(tol)` with xsref's `gcc-linux-x86_64` tolerance.
#[test]
fn f64_matches_xsref() {
    let mut worst = vec![];
    let mut fails = vec![];
    let mut flagged = 0;
    for name in NAMES {
        let mut w = Worst::default();
        let table = xsref_rows(name);
        assert!(!table.is_empty(), "{name}: empty xsref table");
        for r in table {
            let got = eval::<f64>(name, r.args[0]);
            let e = extended_relative_error(got, r.desired);
            let tol = adjust_tolerance(r.tol);
            if r.tol < BAD_REFERENCE {
                w.add(e, tol, r.args[0]);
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
    assert_eq!(
        flagged, 117,
        "rows with an xsref tolerance >= {BAD_REFERENCE:e}"
    );
    finish("f64 against xsref", &worst, &fails);
}

/// The `kei` rows with an infinite xsref tolerance (reference `-∞`), against the
/// mpmath value of `import_xsref.py`: `-π/4` at 0 and an underflow to 0 above
/// 1273, which xsf returns.
#[test]
fn f64_kei_is_accurate_where_xsref_is_not() {
    let mut n = 0;
    for r in xsref_rows("kei") {
        if r.tol.is_finite() {
            continue;
        }
        n += 1;
        let d = r.dd.expect("mpmath value");
        let got = tsci_specials::kei(r.args[0]);
        assert_eq!(r.desired, f64::NEG_INFINITY, "line {}", r.line);
        let e = kerror(got, d, 0.0);
        assert!(
            e <= 8.0 * EPS,
            "kei line {} {:?}: got {got:e}, mpmath {d:?}",
            r.line,
            r.args
        );
    }
    assert_eq!(n, 117);
}

// --------------------------------------------------------- f64 vs mpmath and SciPy

#[test]
fn f64_matches_mpmath_and_scipy() {
    let mut worst = vec![];
    let mut fails = vec![];
    let mut parity = 0;
    for name in NAMES {
        let partners = by_input(partner(name));
        let first_kind = first_kind_scale();
        let mut w = Worst::default();
        for r in rows(name).into_iter().filter(|r| r.is_f64()) {
            let x = r.args[0].0;
            let got = eval::<f64>(name, x);
            let tol = f64_tolerance(name, x);
            let fl = floor(&r, &partners);
            let e = kerror(got, r.reference, fl);
            w.add(e, tol, x);
            if e.is_nan() || e > tol {
                fails.push(format!(
                    "{name} line {} x = {x:e}: got {got:e}, mpmath {:e}, error {e:e} > {tol:e}",
                    r.line, r.reference.0
                ));
            }
            if let Some(s) = r.scipy.filter(|_| scipy_comparable(name, x)) {
                parity += 1;
                let first = first_kind[&(x.to_bits(), 0.0_f64.to_bits())];
                if !scipy_parity(name, x, got, s, fl, first) {
                    fails.push(format!(
                        "{name} line {} x = {x:e}: got {got:e}, SciPy {s:e}",
                        r.line
                    ));
                }
            }
        }
        assert!(w.rows > 100, "{name}: only {} f64 rows", w.rows);
        worst.push((name, w));
    }
    assert!(parity > 800, "only {parity} SciPy comparisons");
    finish("f64 against mpmath", &worst, &fails);
}

// --------------------------------------------------------------- special values

fn check_special_values<T: Real>(conv: impl Fn(f64) -> T, back: impl Fn(T) -> f64) {
    let mut fails = vec![];
    let mut n = 0;
    for (name, x, expected, _scipy) in kelvin_special_values() {
        let got = eval::<T>(&name, conv(x));
        n += 1;
        if !same(got, expected) {
            fails.push(format!(
                "{name}({x:e}): got {:?}, expected {expected:?}",
                back(got)
            ));
        }
    }
    assert!(n >= 80, "only {n} special values");
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// SciPy's exact results, with the sign of zero: the values at `±0`, NaN at
/// NaN, at `±∞` for the first kind and for negative `x` for the second kind,
/// the overflow of the first kind and the underflow of the second kind at huge
/// `x`, `kerp` overflowing to `-∞` at subnormal `x`; and the limit 0 of the
/// second kind at `+∞` (SciPy: NaN).
#[test]
fn f64_special_values() {
    check_special_values::<f64>(|x| x, |x| x);
}

/// `ber`, `bei` are even and `berp`, `beip` odd (exactly, both types); the
/// second kind is NaN for every negative `x`.
fn check_parity<T: Real>() {
    let mut n = 0;
    for name in NAMES {
        for r in rows(name) {
            let x = r.args_as::<T>()[0];
            if x <= T::zero() {
                continue;
            }
            n += 1;
            let (p, m) = (eval::<T>(name, x), eval::<T>(name, -x));
            match name {
                "ber" | "bei" => assert!(m == p, "{name}(-{x:?})"),
                "berp" | "beip" => assert!(m == -p, "{name}(-{x:?})"),
                _ => assert!(m.is_nan(), "{name}(-{x:?}) = {m:?}"),
            }
        }
    }
    assert!(n > 1000, "only {n} parity checks");
}

#[test]
fn f64_parity() {
    check_parity::<f64>();
}

// ----------------------------------------------- xsf's and SciPy's regression tests

/// `x (Be Kep - Bep Ke) = -1` with `Be = ber + i bei`, `Ke = ker + i kei` and
/// `Bep`, `Kep` their derivatives (DLMF 10.64.1 with 10.61.1–2): the real and
/// imaginary parts of `x (Be Kep - Bep Ke) + 1` and the sum of the magnitudes of
/// the products in them.
fn wronskian<T: Real>(x: T) -> (T, T, T) {
    let (br, bi) = (tsci_specials::ber(x), tsci_specials::bei(x));
    let (kr, ki) = (tsci_specials::ker(x), tsci_specials::kei(x));
    let (bpr, bpi) = (tsci_specials::berp(x), tsci_specials::beip(x));
    let (kpr, kpi) = (tsci_specials::kerp(x), tsci_specials::keip(x));
    let re = br * kpr - bi * kpi - (bpr * kr - bpi * ki);
    let im = br * kpi + bi * kpr - (bpr * ki + bpi * kr);
    let size = (br * kpr).abs()
        + (bi * kpi).abs()
        + (bpr * kr).abs()
        + (bpi * ki).abs()
        + (br * kpi).abs()
        + (bi * kpr).abs()
        + (bpr * ki).abs()
        + (bpi * kr).abs();
    (x * re + T::one(), x * im, x * size)
}

/// The points of `test_kelvin.cpp`, "kelvin wronskian".
const WRONSKIAN_X: [f64; 20] = [
    0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0, 9.5, 9.9, 10.0, 10.1, 10.5, 11.0, 15.0,
    20.0, 30.0, 50.0,
];

/// `test_kelvin.cpp`, "kelvin wronskian": `|x (Be Kep - Bep Ke) + 1| <= 1e-9`.
fn xsf_wronskian<T: Real>() {
    for x in WRONSKIAN_X {
        let (re, im, _) = wronskian(T::from_dd(x, 0.0));
        let residual = re.approx_f64().hypot(im.approx_f64());
        assert!(residual <= 1e-9, "Wronskian at {x}: residual {residual:e}");
    }
}

/// `test_basic.py`, `TestKelvin`: `assert_almost_equal(f(2), value, 5)`, that is
/// `|f(2) - value| < 1.5e-5`.
fn scipy_test_kelvin<T: Real>() {
    for (name, v) in [
        ("bei", 0.9722916273066613),
        ("beip", 0.91701361338403631),
        ("ber", 0.75173418271380821),
        ("berp", -0.49306712470943909),
        ("kei", -0.20240006776470432),
        ("keip", 0.21980790991960536),
        ("ker", -0.041664513991509472),
        ("kerp", -0.10660096588105264),
    ] {
        let got = eval::<T>(name, T::from_dd(2.0, 0.0)).approx_f64();
        assert!((got - v).abs() < 1.5e-5, "{name}(2) = {got}, SciPy {v}");
    }
}

#[test]
fn f64_xsf_and_scipy_regressions() {
    xsf_wronskian::<f64>();
    scipy_test_kelvin::<f64>();
}

/// The Wronskian of the `f64` results over the generated points below the
/// underflow of the second kind, to the tolerance of the functions themselves
/// (`f64_tolerance` times the size of the products).
#[test]
fn f64_wronskian_on_the_reference_points() {
    let mut n = 0;
    for r in rows("ber").into_iter().filter(|r| r.is_f64()) {
        let x = r.args[0].0;
        if !(1e-300..=700.0).contains(&x) {
            continue;
        }
        n += 1;
        let (re, im, size) = wronskian(x);
        let tol = 4.0
            * ["ber", "ker", "berp", "kerp"]
                .iter()
                .map(|f| f64_tolerance(f, x))
                .fold(0.0, f64::max)
            * size.max(1.0);
        assert!(
            re.abs() <= tol && im.abs() <= tol,
            "x = {x:e}: residual ({re:e}, {im:e}) > {tol:e}"
        );
    }
    assert!(n > 100, "only {n} points");
}

// ------------------------------------------------------------ fixture coverage

/// The generated points include, for every function, both neighbours of each
/// switch (xsf: 10, and 40 where its asymptotic sums shorten; `Df64`: 2, 50 and
/// 1100) and the double-double points on both sides of each switch that differ
/// from it in the low word only (`around()` of the generator); and the zeros.
#[test]
fn fixture_covers_the_switches() {
    let up = |t: f64| f64::from_bits(t.to_bits() + 1);
    let down = |t: f64| f64::from_bits(t.to_bits() - 1);
    for name in NAMES {
        let have: Vec<(f64, f64)> = rows(name).iter().map(|r| r.args[0]).collect();
        for t in [2.0, 10.0, 40.0, 50.0, 1100.0] {
            for x in [down(t), t, up(t)] {
                assert!(have.contains(&(x, 0.0)), "{name}: no row at {x:e}");
            }
            let lo_below = have.iter().any(|&(h, l)| h == t && l < 0.0);
            let lo_above = have.iter().any(|&(h, l)| h == t && l > 0.0);
            assert!(lo_below && lo_above, "{name}: no low-word crossing at {t}");
        }
        let n_dd = have.iter().filter(|&&(_, l)| l != 0.0).count();
        assert!(n_dd >= 60, "{name}: only {n_dd} double-double rows");
        // The port's switches (x/2 subnormal below 2^-1021, x²/4 below 2^-510, the
        // overflow of xsf's e^{x/√2} after 1003.784), the double-double split of
        // ln(x/2) at 2^-900, odd subnormal mantissas, and double-double inputs
        // whose low word is subnormal.
        let xd_max = 1003.7843389117924_f64;
        for t in [2.0_f64.powi(-1021), 2.0_f64.powi(-510), 2.0_f64.powi(-900)] {
            for x in [down(t), t, up(t)] {
                assert!(have.contains(&(x, 0.0)), "{name}: no row at {x:e}");
            }
        }
        assert!((xd_max / 2.0_f64.sqrt()).exp().is_finite());
        assert!((up(xd_max) / 2.0_f64.sqrt()).exp().is_infinite());
        for x in [xd_max, up(xd_max), 1.5e-323, 2.5e-323] {
            assert!(have.contains(&(x, 0.0)), "{name}: no row at {x:e}");
        }
        let t = 2.0_f64.powi(-900);
        assert!(
            have.iter().any(|&(h, l)| h == t && l < 0.0)
                && have.iter().any(|&(h, l)| h == t && l > 0.0)
        );
        let sub_lo = have
            .iter()
            .filter(|&&(h, l)| l != 0.0 && l.abs() < f64::MIN_POSITIVE && h > 1e-302)
            .count();
        assert!(
            sub_lo >= 6,
            "{name}: only {sub_lo} rows with a subnormal low word"
        );
    }
}

/// Beyond `f64::MAX / (2π)`, where xsf's `1/√(2πx)` rounds to 0 and it returns
/// NaN, `ber`, `bei`, `berp`, `beip` overflow to an infinity (both types; the
/// sign follows the `f64` phase and is not meaningful there, see `ber`), and
/// the second kind underflows to zero.
fn huge_x_classification<T: Real>() {
    for x in [3e307, 1e308, -1e308, f64::MAX] {
        for name in NAMES {
            let v = eval::<T>(name, T::from_dd(x, 0.0));
            if second_kind(name) {
                assert!(
                    x < 0.0 && v.is_nan() || v == T::zero(),
                    "{name}({x:e}) = {v:?}"
                );
            } else {
                assert!(v.is_infinite(), "{name}({x:e}) = {v:?}");
            }
        }
    }
}

#[test]
fn f64_huge_x_classification() {
    huge_x_classification::<f64>();
}

/// The comparator rejects the results it claims to distinguish.
#[test]
fn comparator_rejects_wrong_results() {
    // A relative error of 1e-28 against a pair modulus of 1 at x >= 1.
    let tol = 8.0 * 2.0_f64.powi(-106) * 2.0;
    assert!(error(1.0 + 1e-15, (1.0, 0.0), 1.0) > tol);
    // A zero result for a representable subnormal reference, and a subnormal
    // result 5 units off.
    assert!(kerror(0.0, (f64::from_bits(0x19e0f), 0.0), 0.0) > tol);
    assert!(
        kerror(
            f64::from_bits(0x19e0f + 5),
            (f64::from_bits(0x19e0f), 0.0),
            0.0
        ) > tol
    );
    assert_eq!(
        kerror(
            f64::from_bits(0x19e0f + 4),
            (f64::from_bits(0x19e0f), 0.0),
            0.0
        ),
        0.0
    );
    // An infinite result for a finite reference, the wrong infinity, a finite result for NaN.
    assert!(error(f64::INFINITY, (1e308, 0.0), 0.0).is_infinite());
    assert!(error(f64::NEG_INFINITY, (f64::INFINITY, 0.0), 0.0).is_infinite());
    assert!(error(0.0, (f64::NAN, 0.0), 0.0).is_infinite());
    // The f64 tolerance does not admit a wrong digit away from the cancellation.
    assert!(f64_tolerance("ker", 0.5) < 1e-14);
    assert!(f64_tolerance("ber", 5.0) < 1e-14);
    assert!(f64_tolerance("ker", 45.0) < 1e-13);
    // Special values are compared with the sign of zero.
    assert!(!same(0.0_f64, -0.0));
}

// ----------------------------------------------------------------- Df64

#[cfg(feature = "xprec")]
mod df64 {
    use super::*;
    use xprec::Df64;

    /// The tolerance of the `Df64` result against mpmath, relative to
    /// `max(|f|, |f + i g|)` for `x >= 1` (see the module): `8 ε (1 + |x|)` with
    /// `ε = 2^-106`, because the phase and the exponent `x/√2` carry a relative
    /// error `ε`. Worst measured: 2.5 ε (1 + x) (`keip` at 0.022, series), 2.4
    /// (`kei` at 2.46, quadrature), 1.4 (`ker` at 98, Hankel expansion).
    fn tol(x: f64) -> f64 {
        8.0 * 2.0_f64.powi(-106) * (1.0 + x.abs())
    }

    fn check(what: &str, points: impl Fn(&str) -> Vec<(Df64, (f64, f64), f64, usize)>) {
        let mut worst = vec![];
        let mut fails = vec![];
        let mut total = 0;
        for name in NAMES {
            let mut w = Worst::default();
            for (x, d, fl, line) in points(name) {
                let t = tol(x.hi());
                let got = eval::<Df64>(name, x);
                let e = kerror(got, d, fl);
                w.add(e, t, x.hi());
                if e.is_nan() || e > t {
                    fails.push(format!(
                        "{name} line {line} x = {x:?}: got {got:?}, mpmath {d:?}, error {e:e} > {t:e}"
                    ));
                }
            }
            // The xsref tables of the derivatives have 5 or 6 rows, 3 of `kerp` with an
            // mpmath value (x = 1, 2, 10).
            assert!(w.rows >= 3, "{name}: only {} rows", w.rows);
            total += w.rows;
            worst.push((name, w));
        }
        assert!(total > 1200, "only {total} rows");
        finish(what, &worst, &fails);
    }

    #[test]
    fn df64_matches_mpmath() {
        check("Df64 against mpmath at the generated points", |name| {
            let partners = by_input(partner(name));
            rows(name)
                .into_iter()
                .map(|r| {
                    let fl = floor(&r, &partners);
                    (r.args_as::<Df64>()[0], r.reference, fl, r.line)
                })
                .collect()
        });
    }

    #[test]
    fn df64_matches_mpmath_on_xsref_points() {
        check("Df64 against mpmath at the xsref points", |name| {
            let partners: HashMap<u64, (f64, f64)> = xsref_rows(partner(name))
                .into_iter()
                .filter_map(|r| Some((r.args[0].to_bits(), r.dd?)))
                .collect();
            xsref_rows(name)
                .into_iter()
                .filter_map(|r| {
                    let d = r.dd?;
                    let x = r.args[0];
                    // The modulus from the partner table where it has the same input.
                    let fl = match partners.get(&x.to_bits()) {
                        Some(p) if x.abs() >= 1.0 => d.0.hypot(p.0),
                        _ if x.abs() >= 1.0 => d.0.abs(),
                        _ => 0.0,
                    };
                    let fl = if fl.is_finite() { fl } else { 0.0 };
                    Some((Df64::from(x), d, fl, r.line))
                })
                .collect()
        });
    }

    /// Where mpmath has no value (`x < 0` for the second kind, the poles at 0,
    /// non-finite `x`), the `Df64` result rounded to `f64` satisfies xsf's
    /// criterion against SciPy's value.
    #[test]
    fn df64_matches_xsref_where_mpmath_is_undefined() {
        let mut fails = vec![];
        let mut n = 0;
        for name in NAMES {
            for r in xsref_rows(name) {
                if r.dd.is_some() || r.tol.is_infinite() {
                    continue;
                }
                n += 1;
                let got = eval::<Df64>(name, Df64::from(r.args[0])).hi();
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
        assert!(n > 1000, "only {n} rows");
        assert!(fails.is_empty(), "{}", fails.join("\n"));
    }

    #[test]
    fn df64_special_values() {
        check_special_values::<Df64>(Df64::from, |x| x.hi());
    }

    #[test]
    fn df64_huge_x_classification() {
        huge_x_classification::<Df64>();
    }

    #[test]
    fn df64_parity() {
        check_parity::<Df64>();
    }

    #[test]
    fn df64_xsf_and_scipy_regressions() {
        xsf_wronskian::<Df64>();
        scipy_test_kelvin::<Df64>();
    }

    /// The Wronskian of the `Df64` results to `4 tol(x)` times the size of the
    /// products, at the generated points below the underflow of the second kind
    /// and at xsf's points (where `f64` reaches only 1e-9).
    #[test]
    fn df64_wronskian() {
        let mut n = 0;
        let pts = rows("ber")
            .into_iter()
            .map(|r| r.args_as::<Df64>()[0])
            .chain(WRONSKIAN_X.iter().map(|&x| Df64::from(x)));
        for x in pts {
            let h = x.hi();
            if !(1e-300..=700.0).contains(&h) {
                continue;
            }
            n += 1;
            let (re, im, size) = wronskian(x);
            let t = 4.0 * tol(h) * size.hi().max(1.0);
            assert!(
                re.hi().abs() <= t && im.hi().abs() <= t,
                "x = {x:?}: residual ({re:?}, {im:?}) > {t:e}"
            );
        }
        assert!(n > 150, "only {n} points");
    }
}
