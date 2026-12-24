//! Bessel-function derivatives (#99): `jvp` with real argument and
//! `complex::{jvp, yvp, ivp, kvp, h1vp, h2vp}`.
//!
//! References, and the tolerance of every row, come from
//! `scripts/gen_bessel_derivative_reference.py` (mpmath; SciPy 1.16.3 for
//! parity only). The tolerance is the propagated accuracy contract of the
//! Bessel functions the finite sum of DLMF 10.6.7 / 10.29.5 is built from, so
//! it is condition-aware: near a zero of the derivative, or where the terms
//! cancel, it is large relative to the value.

use num_complex::Complex;
use tsci_specials::{complex, jv, jvp};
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

#[test]
fn real_special_values() {
    assert_eq!(jvp(0.0_f64, 0.0, 1), 0.0);
    assert_eq!(jvp(1.0_f64, 0.0, 1), 0.5);
    assert_eq!(jvp(-1.0_f64, 0.0, 1), -0.5);
    assert_eq!(jvp(0.0_f64, 0.0, 2), -0.5);
    assert_eq!(jvp(2.0_f64, 0.0, 2), 0.25);
    assert_eq!(jvp(1.0_f64, 0.0, 3), -0.375);
    assert_eq!(jvp(0.5_f64, 0.0, 1), f64::INFINITY);
    assert_eq!(jvp(0.5_f64, 0.0, 2), f64::NEG_INFINITY);
    assert_eq!(jvp(-0.5_f64, 0.0, 1), f64::NEG_INFINITY);
    // Two infinite terms of opposite signs, as in SciPy.
    assert!(jvp(0.5_f64, 0.0, 3).is_nan());
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(jvp(1.0_f64, x, 1).is_nan(), "{x}");
    }
    assert!(jvp(f64::NAN, 1.0_f64, 1).is_nan());
    assert!(jvp(0.5_f64, -1.0, 1).is_nan());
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
