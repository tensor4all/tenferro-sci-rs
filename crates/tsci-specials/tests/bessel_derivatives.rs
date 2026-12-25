//! Bessel-function derivatives (#99): `jvp`, `yvp`, `ivp`, `kvp` with real
//! argument and `complex::{jvp, yvp, ivp, kvp, h1vp, h2vp}`.
//!
//! References, and the tolerance of every row, come from
//! `scripts/gen_bessel_derivative_reference.py` (mpmath; SciPy 1.16.3 for
//! parity only). The tolerance is the propagated accuracy contract of the
//! Bessel functions the finite sum of DLMF 10.6.7 / 10.29.5 is built from, so
//! it is condition-aware: near a zero of the derivative, or where the terms
//! cancel, it is large relative to the value.
// `!(error <= bound)` is deliberate: a NaN error must fail.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use num_complex::Complex;
use tsci_specials::{complex, iv, ivp, jv, jvp, kv, kvp, yv, yvp};
#[cfg(feature = "xprec")]
use xprec::Df64;

type C = Complex<f64>;

const DATA: &str = include_str!("data/bessel_derivatives.csv");

struct Row {
    name: &'static str,
    v: f64,
    z: C,
    n: u32,
    /// mpmath value; for `real` rows `re` is the high and `im` the low word.
    reference: C,
    bound: f64,
    #[cfg_attr(not(feature = "xprec"), allow(dead_code))]
    bound_dd: f64,
    scipy: C,
    scipy_ok: bool,
}

fn rows() -> Vec<Row> {
    DATA.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let p: Vec<&str> = line.split(',').collect();
            assert_eq!(p.len(), 12, "{line}");
            let num = |i: usize| -> f64 { p[i].parse().expect(line) };
            Row {
                name: p[0],
                v: num(1),
                z: C::new(num(2), num(3)),
                n: p[4].parse().expect(line),
                reference: C::new(num(5), num(6)),
                bound: num(7),
                bound_dd: num(8),
                scipy: C::new(num(9), num(10)),
                scipy_ok: p[11] == "1",
            }
        })
        .collect()
}

fn eval(name: &str, v: f64, z: C, n: u32) -> C {
    match name {
        "jvp" => complex::jvp(v, z, n),
        "yvp" => complex::yvp(v, z, n),
        "ivp" => complex::ivp(v, z, n),
        "kvp" => complex::kvp(v, z, n),
        "h1vp" => complex::h1vp(v, z, n),
        "h2vp" => complex::h2vp(v, z, n),
        _ => panic!("unknown function {name}"),
    }
}

/// `None` if `got` is within `bound` of `want`; otherwise the reason. A finite
/// `want` is compared in norm. A non-finite `want` is compared component by
/// component: NaN matches NaN only, an infinity the infinity of the same sign,
/// and a finite component is within `bound`.
fn mismatch(got: C, want: C, bound: f64) -> Option<String> {
    let finite = |z: C| z.re.is_finite() && z.im.is_finite();
    let part = |got: f64, want: f64| {
        if want.is_nan() {
            got.is_nan()
        } else if want.is_infinite() {
            got == want
        } else {
            got.is_finite() && (got - want).abs() <= bound
        }
    };
    let ok = if finite(want) {
        finite(got) && (got - want).norm() <= bound
    } else {
        part(got.re, want.re) && part(got.im, want.im)
    };
    (!ok).then(|| {
        format!(
            "got {got:?}, want {want:?}, error {:e}, bound {bound:e}",
            (got - want).norm()
        )
    })
}

fn report(failures: Vec<String>, checked: usize) {
    assert!(
        failures.is_empty(),
        "{} of {checked} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Records the largest `error / bound` of each function.
fn record(worst: &mut Vec<(&'static str, f64, String)>, row: &Row, error: f64) {
    let ratio = error / row.bound;
    let at = format!("v={}, z={:?}, n={}", row.v, row.z, row.n);
    match worst.iter_mut().find(|w| w.0 == row.name) {
        Some(w) if ratio > w.1 => (w.1, w.2) = (ratio, at),
        Some(_) => {}
        None => worst.push((row.name, ratio, at)),
    }
}

#[test]
fn real_jvp_matches_mpmath() {
    let (mut failures, mut worst, mut checked) = (Vec::new(), Vec::new(), 0);
    for row in rows().iter().filter(|r| r.name == "real") {
        let got = jvp(row.v, row.z.re, row.n);
        let want = C::new(row.reference.re, 0.0);
        checked += 1;
        record(&mut worst, row, (got - want.re).abs());
        if let Some(why) = mismatch(C::new(got, 0.0), want, row.bound) {
            failures.push(format!("jvp({}, {}, {}): {why}", row.v, row.z.re, row.n));
        }
    }
    println!("worst error/bound: {worst:?}");
    assert_eq!(checked, 779);
    report(failures, checked);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_real_jvp_matches_mpmath() {
    let (mut failures, mut worst, mut checked) = (Vec::new(), 0.0_f64, 0);
    for row in rows().iter().filter(|r| r.name == "real") {
        let got = jvp(Df64::from(row.v), Df64::from(row.z.re), row.n);
        let want = Df64::from(row.reference.re) + Df64::from(row.reference.im);
        checked += 1;
        let ok = if row.reference.re.is_finite() {
            let error = f64::from(got - want).abs();
            worst = worst.max(error / row.bound_dd);
            error <= row.bound_dd
        } else {
            f64::from(got) == row.reference.re
        };
        if !ok {
            failures.push(format!(
                "jvp({}, {}, {}): got {got:?}, want {want:?}, bound {:e}",
                row.v, row.z.re, row.n, row.bound_dd
            ));
        }
    }
    println!("worst Df64 error/bound: {worst:e}");
    assert_eq!(checked, 779);
    report(failures, checked);
}

#[test]
fn complex_derivatives_match_mpmath() {
    let (mut failures, mut worst, mut checked) = (Vec::new(), Vec::new(), 0);
    for row in rows().iter().filter(|r| r.name != "real") {
        let got = eval(row.name, row.v, row.z, row.n);
        checked += 1;
        record(&mut worst, row, (got - row.reference).norm());
        if let Some(why) = mismatch(got, row.reference, row.bound) {
            failures.push(format!(
                "{}({}, {:?}, {}): {why}",
                row.name, row.v, row.z, row.n
            ));
        }
    }
    println!("worst error/bound: {worst:#?}");
    assert!(checked > 2000, "{checked}");
    report(failures, checked);
}

/// Parity, on the rows where SciPy itself is within the bound of mpmath.
#[test]
fn scipy_parity() {
    let (mut failures, mut checked) = (Vec::new(), 0);
    for row in rows().iter().filter(|r| r.scipy_ok) {
        let got = if row.name == "real" {
            C::new(jvp(row.v, row.z.re, row.n), 0.0)
        } else {
            eval(row.name, row.v, row.z, row.n)
        };
        checked += 1;
        if let Some(why) = mismatch(got, row.scipy, 2.0 * row.bound) {
            failures.push(format!(
                "{}({}, {:?}, {}): {why}",
                row.name, row.v, row.z, row.n
            ));
        }
    }
    assert!(checked > 2500, "{checked}");
    report(failures, checked);
}

#[test]
fn real_and_complex_jvp_agree() {
    let mut checked = 0;
    for row in rows().iter().filter(|r| r.name == "jvp" && r.z.im == 0.0) {
        if row.z.re < 0.0 && row.v != row.v.floor() {
            assert!(jvp(row.v, row.z.re, row.n).is_nan());
            continue;
        }
        let real = C::new(jvp(row.v, row.z.re, row.n), 0.0);
        let complex = complex::jvp(row.v, row.z, row.n);
        checked += 1;
        assert_eq!(mismatch(real, row.reference, row.bound), None);
        assert_eq!(mismatch(real, complex, 2.0 * row.bound), None);
    }
    assert!(checked > 50, "{checked}");
}

/// The comparison itself must reject wrong values.
#[test]
fn comparison_rejects_wrong_values() {
    let want = C::new(0.25, -0.5);
    assert!(mismatch(want + 3e-12, want, 1e-12).is_some());
    assert!(mismatch(C::new(0.0, 0.0), want, 1e-12).is_some());
    assert!(mismatch(C::new(f64::NAN, 0.0), want, 1e-12).is_some());
    assert!(mismatch(C::new(f64::INFINITY, 0.0), want, f64::INFINITY).is_some());
    let inf = C::new(f64::INFINITY, 0.0);
    assert!(mismatch(C::new(1e308, 0.0), inf, 1.0).is_some());
    assert!(mismatch(-inf, inf, 1.0).is_some());
    // The imaginary part counts next to a non-finite real part.
    assert!(mismatch(C::new(f64::INFINITY, 1.0), inf, 0.5).is_some());
    assert!(mismatch(C::new(f64::INFINITY, f64::NAN), inf, 0.5).is_some());
    assert!(mismatch(C::new(f64::INFINITY, 0.0), C::new(f64::INFINITY, 1.0), 0.5).is_some());
    assert!(mismatch(inf, inf, 0.5).is_none());
    let nan = C::new(f64::NAN, 0.0);
    assert!(mismatch(nan, nan, 0.5).is_none());
    assert!(mismatch(C::new(0.0, 0.0), nan, 0.5).is_some());
    // A sum without the alternating signs (the `ivp` rule applied to J) fails
    // the bound of every row it is tried on where the signs matter.
    let row = rows()
        .into_iter()
        .find(|r| r.name == "jvp" && r.v == 1.0 && r.n == 1 && r.z == C::new(1.0, 1.0))
        .expect("row");
    let wrong = (complex::jv(0.0, row.z) + complex::jv(2.0, row.z)) * 0.5;
    assert!(mismatch(wrong, row.reference, row.bound).is_some());
}

#[test]
fn order_zero_is_the_function_itself() {
    let z = C::new(-3.0, 2.0);
    for v in [0.0, -1.3, 2.5] {
        assert_eq!(jvp(v, 1.7_f64, 0).to_bits(), jv(v, 1.7_f64).to_bits());
        assert_eq!(complex::jvp(v, z, 0), complex::jv(v, z));
        assert_eq!(complex::yvp(v, z, 0), complex::yv(v, z));
        assert_eq!(complex::ivp(v, z, 0), complex::iv(v, z));
        assert_eq!(complex::kvp(v, z, 0), complex::kv(v, z));
        assert_eq!(complex::h1vp(v, z, 0), complex::hankel1(v, z));
        assert_eq!(complex::h2vp(v, z, 0), complex::hankel2(v, z));
    }
}

/// A special-value argument. `from_dd` is documented for finite pairs, so the
/// infinities come from the type's constants.
fn arg<T: tsci_specials::Real>(x: f64) -> T {
    if x == f64::INFINITY {
        T::infinity()
    } else if x == f64::NEG_INFINITY {
        T::neg_infinity()
    } else {
        T::from_dd(x, 0.0)
    }
}

fn jvp_special_cases<T: tsci_specials::Real>() {
    let j = |v, x, n| jvp(arg::<T>(v), arg::<T>(x), n).approx_f64();
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    assert_eq!(j(0.0, 0.0, 1), 0.0);
    assert_eq!(j(1.0, 0.0, 1), 0.5);
    assert_eq!(j(-1.0, 0.0, 1), -0.5);
    assert_eq!(j(0.0, 0.0, 2), -0.5);
    assert_eq!(j(2.0, 0.0, 2), 0.25);
    assert_eq!(j(1.0, 0.0, 3), -0.375);
    assert_eq!(j(0.5, 0.0, 1), inf);
    assert_eq!(j(0.5, 0.0, 2), -inf);
    assert_eq!(j(-0.5, 0.0, 1), -inf);
    // Two infinite terms of opposite signs, as in SciPy.
    assert!(j(0.5, 0.0, 3).is_nan());
    // A term that overflows next to 0 is such an infinity.
    assert_eq!(j(0.5, 5e-324, 2), -inf);
    for x in [nan, inf, -inf] {
        assert!(j(1.0, x, 1).is_nan(), "{x}");
    }
    assert!(j(nan, 1.0, 1).is_nan());
    assert!(j(0.5, -1.0, 1).is_nan());
}

#[test]
fn real_special_values() {
    jvp_special_cases::<f64>();
    #[cfg(feature = "xprec")]
    jvp_special_cases::<Df64>();
}

#[test]
fn complex_special_values() {
    let zero = C::new(0.0, 0.0);
    assert_eq!(complex::jvp(0.0, zero, 1), zero);
    assert_eq!(complex::jvp(1.0, zero, 1), C::new(0.5, 0.0));
    assert_eq!(complex::jvp(2.0, zero, 2), C::new(0.25, 0.0));
    assert_eq!(complex::ivp(0.0, zero, 2), C::new(0.5, 0.0));
    assert_eq!(complex::ivp(1.0, zero, 3), C::new(0.375, 0.0));
    // Y_0' = -Y_1 -> +inf. SciPy returns nan+nanj: NumPy multiplies the
    // infinite term by a complex weight.
    assert_eq!(complex::yvp(0.0, zero, 1).re, f64::INFINITY);
    // Infinite terms of opposite signs.
    assert!(complex::yvp(0.0, zero, 2).re.is_nan());
    let nan = |w: C| w.re.is_nan() || w.im.is_nan();
    for name in ["kvp", "h1vp", "h2vp"] {
        assert!(nan(eval(name, 0.0, zero, 1)), "{name}");
    }
    for name in ["jvp", "yvp", "ivp", "kvp", "h1vp", "h2vp"] {
        for z in [
            C::new(f64::NAN, 0.0),
            C::new(1.0, f64::NAN),
            C::new(f64::INFINITY, 0.0),
            C::new(f64::NEG_INFINITY, 0.0),
            C::new(0.0, f64::INFINITY),
            C::new(1e17, 0.0),
        ] {
            assert!(nan(eval(name, 1.0, z, 1)), "{name} {z:?}");
        }
        assert!(nan(eval(name, f64::NAN, C::new(1.0, 0.0), 1)), "{name}");
        // -0 takes the side the underlying function takes (as SciPy).
        assert_eq!(
            eval(name, 0.35, C::new(-2.0, 0.0), 1),
            eval(name, 0.35, C::new(-2.0, -0.0), 1),
            "{name}"
        );
    }
}

/// `n <= 1023`, the range in which SciPy's `2.0 ** n` does not overflow.
#[test]
fn derivative_order_limit() {
    let j = jvp(0.0_f64, 1.0, 1023);
    assert!(j.is_finite() && j.abs() <= 1.0, "{j}");
    assert!(jvp(0.0_f64, 1.0, 1024).is_nan());
    assert!(jvp(0.0_f64, 1.0, u32::MAX).is_nan());
    let z = C::new(1.0, 0.0);
    for name in ["jvp", "yvp", "ivp", "kvp", "h1vp", "h2vp"] {
        let w = eval(name, 0.0, z, 1024);
        assert!(w.re.is_nan() && w.im.is_nan(), "{name}");
    }
}

/// The documented `f64` fallback of the complex functions.
#[cfg(feature = "xprec")]
#[test]
fn df64_complex_uses_the_f64_path() {
    let z = C::new(-3.0, 2.0);
    let wide = Complex::new(Df64::from(z.re), Df64::from(z.im));
    let v = Df64::from(-1.3);
    let same = |got: Complex<Df64>, want: C| {
        assert_eq!(got.re, Df64::from(want.re));
        assert_eq!(got.im, Df64::from(want.im));
    };
    for n in [0, 1, 3] {
        same(complex::jvp(v, wide, n), complex::jvp(-1.3, z, n));
        same(complex::yvp(v, wide, n), complex::yvp(-1.3, z, n));
        same(complex::ivp(v, wide, n), complex::ivp(-1.3, z, n));
        same(complex::kvp(v, wide, n), complex::kvp(-1.3, z, n));
        same(complex::h1vp(v, wide, n), complex::h1vp(-1.3, z, n));
        same(complex::h2vp(v, wide, n), complex::h2vp(-1.3, z, n));
    }
}

// ---------------------------------------------------------------------------
// Real-argument `yvp`, `ivp`, `kvp`. The bounds are the documented bounds of
// `yv`, `iv`, `kv` for the terms, weighted (see the generator).
// ---------------------------------------------------------------------------

/// The exact numbers of rows: `[yvp, ivp, kvp]`, those with one-word inputs,
/// those where SciPy is within the bound, and those compared with `complex::*`.
const ROW_COUNTS: [usize; 3] = [1039, 1108, 779];
const ONE_WORD_ROWS: usize = 2890;
const SCIPY_ROWS: usize = 2542;
const COMPLEX_AXIS_ROWS: usize = 945;
const IVP_NEAR_ROWS: usize = 304;
const REAL_DATA: &str = include_str!("data/bessel_derivatives_real.csv");

struct RealRow {
    name: &'static str,
    v: (f64, f64),
    x: (f64, f64),
    n: u32,
    /// mpmath/Arb value as two words.
    want: (f64, f64),
    bound: f64,
    #[cfg_attr(not(feature = "xprec"), allow(dead_code))]
    bound_dd: f64,
    /// Bound of the complex function on the real axis, NaN where not compared.
    complex_bound: f64,
    scipy: Option<f64>,
    scipy_ok: bool,
}

impl RealRow {
    fn one_word(&self) -> bool {
        self.v.1 == 0.0 && self.x.1 == 0.0
    }

    fn at(&self) -> String {
        format!(
            "{}(v={:e}+{:e}, x={:e}+{:e}, n={})",
            self.name, self.v.0, self.v.1, self.x.0, self.x.1, self.n
        )
    }
}

fn real_rows() -> Vec<RealRow> {
    REAL_DATA
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let p: Vec<&str> = line.split(',').collect();
            assert_eq!(p.len(), 13, "{line}");
            let num = |i: usize| -> f64 { p[i].parse().expect(line) };
            RealRow {
                name: p[0],
                v: (num(1), num(2)),
                x: (num(3), num(4)),
                n: p[5].parse().expect(line),
                want: (num(6), num(7)),
                bound: num(8),
                bound_dd: num(9),
                complex_bound: num(10),
                scipy: (!p[11].is_empty()).then(|| num(11)),
                scipy_ok: p[12] == "1",
            }
        })
        .collect()
}

fn real_eval<T: tsci_specials::Real>(name: &str, v: T, x: T, n: u32) -> T {
    match name {
        "yvp" => yvp(v, x, n),
        "ivp" => ivp(v, x, n),
        "kvp" => kvp(v, x, n),
        _ => panic!("unknown function {name}"),
    }
}

/// `(passes, error / bound)` for the difference `error = got - want` of a finite
/// reference; an infinite reference must be returned as such.
fn real_check(got: f64, error: f64, want: f64, bound: f64) -> (bool, f64) {
    if want.is_infinite() {
        return (got == want, 0.0);
    }
    if !got.is_finite() {
        // Only an overflow that the bound itself allows.
        let allowed = got.is_infinite()
            && got.is_sign_negative() == want.is_sign_negative()
            && want.abs() + bound >= f64::MAX;
        return (allowed, 0.0);
    }
    // A value well above the subnormals keeps its sign (or is zero, if the
    // bound allows that).
    let wrong_sign = want.abs() > bound && got.is_sign_negative() != want.is_sign_negative();
    (error.abs() <= bound && !wrong_sign, error.abs() / bound)
}

fn count(rows: &[RealRow], name: &str) -> usize {
    rows.iter().filter(|r| r.name == name).count()
}

fn record_real(worst: &mut Vec<(&'static str, f64, String)>, row: &RealRow, ratio: f64) {
    match worst.iter_mut().find(|w| w.0 == row.name) {
        Some(w) if ratio > w.1 => (w.1, w.2) = (ratio, row.at()),
        Some(_) => {}
        None => worst.push((row.name, ratio, row.at())),
    }
}

#[test]
fn real_yvp_ivp_kvp_match_mpmath() {
    let (mut failures, mut worst, mut checked) = (Vec::new(), Vec::new(), 0);
    let rows = real_rows();
    assert_eq!(
        [
            count(&rows, "yvp"),
            count(&rows, "ivp"),
            count(&rows, "kvp")
        ],
        ROW_COUNTS
    );
    for row in rows.iter().filter(|r| r.one_word()) {
        let got = real_eval(row.name, row.v.0, row.x.0, row.n);
        let error = (got - row.want.0) - row.want.1;
        let (ok, ratio) = real_check(got, error, row.want.0, row.bound);
        checked += 1;
        record_real(&mut worst, row, ratio);
        if !ok {
            failures.push(format!(
                "{}: got {got:e}, want {:e}, bound {:e}",
                row.at(),
                row.want.0,
                row.bound
            ));
        }
    }
    println!("worst error/bound: {worst:#?}");
    assert_eq!(checked, ONE_WORD_ROWS);
    report(failures, checked);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_real_yvp_ivp_kvp_match_mpmath() {
    let (mut failures, mut worst, mut checked) = (Vec::new(), Vec::new(), 0);
    let dd = |w: (f64, f64)| Df64::from(w.0) + Df64::from(w.1);
    for row in &real_rows() {
        let got = real_eval(row.name, dd(row.v), dd(row.x), row.n);
        let error = if row.want.0.is_finite() {
            f64::from(got - dd(row.want))
        } else {
            0.0
        };
        let (ok, ratio) = real_check(f64::from(got), error, row.want.0, row.bound_dd);
        checked += 1;
        record_real(&mut worst, row, ratio);
        if !ok {
            failures.push(format!(
                "{}: got {got:?}, want {:?}, bound {:e}",
                row.at(),
                row.want,
                row.bound_dd
            ));
        }
    }
    println!("worst Df64 error/bound: {worst:#?}");
    assert_eq!(checked, ROW_COUNTS.iter().sum::<usize>());
    report(failures, checked);
}

/// `ivp` next to integer orders is held to more than the documented bound: the
/// bound of `iv` contains `v dI_v/dv`, which is huge next to a negative integer
/// and would hide a term evaluated at a rounded order. Here the order of every
/// term is meant to be exact, which leaves `256 eps (1 + abs(order) + x)`,
/// below `1e-12` relative for these orders and arguments (all below 20); the
/// terms of these rows do not cancel.
#[test]
fn real_ivp_next_to_integers_keeps_the_relative_accuracy() {
    let (mut failures, mut worst, mut checked) = (Vec::new(), 0.0_f64, 0);
    let near = |v: f64| v != v.round() && (v - v.round()).abs() < 2e-10 && v.abs() < 10.0;
    for row in real_rows()
        .iter()
        .filter(|r| r.name == "ivp" && r.one_word() && near(r.v.0))
    {
        if !(row.x.0 > 1e-6 && row.x.0 <= 2.0) {
            continue;
        }
        let got = ivp(row.v.0, row.x.0, row.n);
        let error = ((got - row.want.0) - row.want.1).abs() / row.want.0.abs();
        checked += 1;
        worst = worst.max(error);
        if !(error <= 1e-12) {
            failures.push(format!("{}: relative error {error:e}", row.at()));
        }
    }
    println!("worst relative error: {worst:e}");
    assert_eq!(checked, IVP_NEAR_ROWS);
    report(failures, checked);
}

/// Parity, on the rows where SciPy itself is within the bound of mpmath.
#[test]
fn real_scipy_parity() {
    let (mut failures, mut checked) = (Vec::new(), 0);
    for row in real_rows().iter().filter(|r| r.scipy_ok) {
        let got = real_eval(row.name, row.v.0, row.x.0, row.n);
        let scipy = row.scipy.expect("a SciPy value");
        checked += 1;
        if !real_check(got, got - scipy, scipy, 2.0 * row.bound).0 {
            failures.push(format!("{}: got {got:e}, SciPy {scipy:e}", row.at()));
        }
    }
    assert_eq!(checked, SCIPY_ROWS);
    report(failures, checked);
}

/// On the real axis the real functions agree with the complex ones, within the
/// sum of the two contracts.
#[test]
fn real_and_complex_yvp_ivp_kvp_agree() {
    let (mut failures, mut checked) = (Vec::new(), 0);
    for row in real_rows().iter().filter(|r| !r.complex_bound.is_nan()) {
        let z = C::new(row.x.0, 0.0);
        let real = real_eval(row.name, row.v.0, row.x.0, row.n);
        let complex = eval(row.name, row.v.0, z, row.n);
        checked += 1;
        if let Some(why) = axis_mismatch(real, complex, row.bound + row.complex_bound) {
            failures.push(format!("{}: {why}", row.at()));
        }
    }
    assert_eq!(checked, COMPLEX_AXIS_ROWS);
    report(failures, checked);
}

fn axis_mismatch(real: f64, complex: C, bound: f64) -> Option<String> {
    let ok = (complex - C::new(real, 0.0)).norm() <= bound;
    (!ok).then(|| format!("real {real:e}, complex {complex:?}, bound {bound:e}"))
}

/// The real comparisons reject wrong sums: a `K` sum without the `(-1)^n`, and
/// an `I` sum with the alternating signs of `J`.
#[test]
fn real_comparisons_reject_wrong_sums() {
    let rows = real_rows();
    let row = |name, v| {
        rows.iter()
            .find(|r| r.name == name && r.v == (v, 0.0) && r.x == (1.0, 0.0) && r.n == 1)
            .expect("row")
    };
    let kv_row = row("kvp", 1.0);
    let ivp_row = row("ivp", 1.0);
    let wrong_k = (kv(0.0_f64, 1.0) + kv(2.0, 1.0)) * 0.5;
    let wrong_i = (iv(0.0_f64, 1.0) - iv(2.0, 1.0)) * 0.5;
    for (r, wrong) in [(kv_row, wrong_k), (ivp_row, wrong_i)] {
        assert!(!real_check(wrong, wrong - r.want.0, r.want.0, r.bound).0);
        assert!(axis_mismatch(wrong, eval(r.name, 1.0, C::new(1.0, 0.0), 1), r.bound).is_some());
    }
    let inf = f64::INFINITY;
    assert!(!real_check(-inf, 0.0, inf, 1.0).0);
    assert!(!real_check(f64::NAN, 0.0, inf, 1.0).0);
    assert!(!real_check(1e308, 0.0, inf, 1.0).0);
    assert!(!real_check(f64::NAN, f64::NAN, 1.0, 1.0).0);
    assert!(!real_check(inf, inf, 1e307, 1e292).0);
    assert!(!real_check(0.0, -1e-300, 1e-300, 1e-314).0);
    assert!(!real_check(-1.0, -2.0, 1.0, 0.5).0);
}

#[test]
fn real_order_zero_is_the_function_itself() {
    for v in [0.0_f64, -1.3, 2.5, -2.5, 1e-17] {
        for x in [-1.5, 0.0, 1.7, 1e-300, 800.0, f64::INFINITY, f64::NAN] {
            assert_eq!(yvp(v, x, 0).to_bits(), yv(v, x).to_bits(), "{v} {x}");
            assert_eq!(ivp(v, x, 0).to_bits(), iv(v, x).to_bits(), "{v} {x}");
            assert_eq!(kvp(v, x, 0).to_bits(), kv(v, x).to_bits(), "{v} {x}");
        }
    }
}

/// The special values of `n >= 1`, decided from the limits and SciPy 1.16.3
/// (the documentation of each function).
fn real_special_cases<T: tsci_specials::Real>() {
    let t = arg::<T>;
    let y = |v, x, n| yvp(t(v), t(x), n).approx_f64();
    let i = |v, x, n| ivp(t(v), t(x), n).approx_f64();
    let k = |v, x, n| kvp(t(v), t(x), n).approx_f64();
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for x in [0.0, -0.0] {
        // Y_0' = -Y_1 and Y_(-1/2)' = J_(1/2)'.
        assert_eq!(y(0.0, x, 1), inf);
        assert_eq!(y(-0.5, x, 1), inf);
        assert_eq!(y(0.5, x, 1), inf);
        // Infinite terms of opposite signs, as `jvp`.
        assert!(y(0.0, x, 2).is_nan());
        assert!(y(1.0, x, 1).is_nan());
        // All terms are zeros: the sign of the limit. Y_(-3/2) = -J_(3/2).
        assert_eq!(y(-1.5, x, 1).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(y(-2.5, x, 1).to_bits(), 0.0_f64.to_bits());
        assert_eq!(y(-2.5, x, 2).to_bits(), 0.0_f64.to_bits());
        assert_eq!(i(0.0, x, 1), 0.0);
        assert_eq!(i(1.0, x, 1), 0.5);
        assert_eq!(i(-1.0, x, 1), 0.5);
        assert_eq!(i(0.0, x, 2), 0.5);
        assert_eq!(i(2.0, x, 2), 0.25);
        assert_eq!(i(1.0, x, 3), 0.375);
        assert_eq!(i(2.5, x, 2), 0.0);
        // The limits of the derivatives of x^v / (2^v Γ(v + 1)).
        assert_eq!(i(0.5, x, 1), inf);
        assert_eq!(i(0.5, x, 2), -inf);
        assert_eq!(i(0.5, x, 3), inf);
        assert_eq!(i(-0.5, x, 1), -inf);
        assert_eq!(i(-0.5, x, 2), inf);
        assert_eq!(i(-1.5, x, 1), inf);
        assert_eq!(i(2.5, x, 3), inf);
        // The order of the term rounds to -1, the limit of x^(1e-17 - 1) v.
        assert_eq!(i(1e-17, x, 1), inf);
        assert_eq!(i(-1e-17, x, 1), -inf);
        for v in [0.0, 1.0, -2.5, inf, nan] {
            assert_eq!(k(v, x, 1), -inf, "{v}");
            assert_eq!(k(v, x, 2), inf, "{v}");
        }
        assert!(y(inf, x, 1).is_nan());
        assert!(y(nan, x, 1).is_nan());
        assert!(i(nan, x, 1).is_nan());
    }
    for v in [0.0, 0.5, -2.5, 3.0] {
        assert_eq!(k(v, inf, 1).to_bits(), (-0.0_f64).to_bits(), "{v}");
        assert_eq!(k(v, inf, 2).to_bits(), 0.0_f64.to_bits(), "{v}");
        for x in [inf, -inf, nan] {
            assert!(y(v, x, 1).is_nan(), "{v} {x}");
            assert!(i(v, x, 1).is_nan(), "{v} {x}");
        }
        for x in [-inf, nan, -1.0] {
            assert!(k(v, x, 1).is_nan(), "{v} {x}");
        }
        assert!(y(v, -1.0, 1).is_nan(), "{v}");
    }
    assert!(i(0.5, -1.0, 1).is_nan());
    // The order of a term rounds to an integer; the order itself is none.
    assert!(i(1e-17, -1.0, 1).is_nan());
    assert!((i(2.0, -1.0, 1) - -i(2.0, 1.0, 1)).abs() == 0.0);
    for x in [1.0, -1.0] {
        assert_eq!(i(inf, x, 1), 0.0);
        assert_eq!(i(-inf, x, 2), 0.0);
    }
    assert!(y(inf, 1.0, 1).is_nan());
    assert!(k(inf, 1.0, 1).is_nan());
    assert!(y(nan, 1.0, 1).is_nan() && i(nan, 1.0, 1).is_nan() && k(nan, 1.0, 1).is_nan());
}

#[test]
fn real_yvp_ivp_kvp_special_values() {
    real_special_cases::<f64>();
    #[cfg(feature = "xprec")]
    real_special_cases::<Df64>();
}

#[test]
fn real_derivative_order_limit() {
    for name in ["yvp", "ivp", "kvp"] {
        assert!(real_eval(name, 0.0_f64, 500.0, 1023).is_finite(), "{name}");
        assert!(real_eval(name, 0.0_f64, 1.0, 1024).is_nan(), "{name}");
        assert!(real_eval(name, 0.0_f64, 1.0, u32::MAX).is_nan(), "{name}");
    }
}

/// No NaN at finite arguments inside the domain, also where terms of opposite
/// signs overflow.
fn never_nan<T: tsci_specials::Real>() {
    let orders = [
        0.0, 1.0, -1.0, 0.3, -0.3, 0.5, -0.5, 2.5, -7.5, 1e-17, 100.5, -100.5, 2000.5, 40000.5,
        -40000.5,
    ];
    let arguments = [5e-324, 1e-310, 1e-200, 1e-30, 1.0, 700.0, 1e5, 1e300];
    for name in ["yvp", "ivp", "kvp"] {
        for v in orders {
            for x in arguments {
                for n in [1, 2, 5] {
                    let got = real_eval(name, T::from_dd(v, 0.0), T::from_dd(x, 0.0), n);
                    assert!(!got.approx_f64().is_nan(), "{name}({v:e}, {x:e}, {n})");
                }
            }
        }
    }
}

#[test]
fn real_derivatives_are_never_nan_for_positive_finite_arguments() {
    never_nan::<f64>();
    #[cfg(feature = "xprec")]
    never_nan::<Df64>();
}
