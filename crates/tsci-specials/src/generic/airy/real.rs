//! Real-argument `airy` and `airye` in the caller's arithmetic, written
//! independently from DLMF 9.2 and 9.7.
//!
//! For `abs(x) <= 30` a Taylor step from the nearest node `-30 + j/4`
//! ([`super::step`]); outside, the Poincare expansions 9.7.5 to 9.7.12. For
//! `x < -30` their phase `(2/3) abs(x)^(3/2) - pi/4` is reduced in
//! multiprecision arithmetic, so the error does not grow with `abs(x)`.
//! The `f64` path uses [`decaying`] beyond the range of AMOS.

use crate::real::{c, k, Real};

/// The quarter-integer nodes cover `[-TAYLOR, TAYLOR]`.
const TAYLOR: f64 = 30.;
/// `Ai(x)` is zero and `Bi(x)` infinite in `f64` from here on.
const BEYOND_RANGE: f64 = 200.;
/// `exp(zeta)/4` overflows `f64` above this `zeta`.
const ZETA_OVERFLOW: f64 = 720.;

/// `(Ai, Ai', Bi, Bi')`, or `airye`'s scaled values if `scaled`.
pub(crate) fn real_airy<T: Real>(x: T, scaled: bool) -> (T, T, T, T) {
    let nan = T::nan();
    if !x.is_finite() {
        return (nan, nan, nan, nan);
    }
    let (ai, aip, bi, bip) = if x.abs() <= k(TAYLOR) {
        taylor(x, scaled)
    } else if x > T::zero() {
        decaying(x, scaled)
    } else {
        oscillating(-x)
    };
    if scaled && x < T::zero() {
        (nan, nan, bi, bip)
    } else {
        (ai, aip, bi, bip)
    }
}

/// `zeta = (2/3) x^(3/2)` for `x >= 0`.
fn zeta<T: Real>(x: T) -> T {
    k::<T>(2.) * x * x.sqrt() / k(3.)
}

fn taylor<T: Real>(x: T, scaled: bool) -> (T, T, T, T) {
    let (ai, aip) = super::ai(x);
    let j = ((x.approx_f64() + TAYLOR) * 4.).round().clamp(0., 240.) as usize;
    let t0 = j as f64 * 0.25 - TAYLOR;
    let (b, d) = super::super::bessel::airy_bi_node(j);
    let (bi, bip) = super::step(t0, x - k::<T>(t0), c(b), c(d));
    if scaled && x > T::zero() {
        let e = zeta(x).exp();
        (ai * e, aip * e, bi / e, bip / e)
    } else {
        (ai, aip, bi, bip)
    }
}

/// The coefficients `u_k w^k` and `v_k w^k` of DLMF 9.7.2 for `k >= 1`, each
/// passed to `add`, until `u_k w^k` no longer changes a value near 1.
fn coefficients<T: Real>(w: T, mut add: impl FnMut(u32, T, T)) {
    let mut u = T::one();
    for i in 1..120_u32 {
        let m = f64::from(i);
        let num = (6. * m - 5.) * (6. * m - 3.) * (6. * m - 1.);
        u = u * k(num) / k((2. * m - 1.) * 216. * m) * w;
        let v = -u * k(6. * m + 1.) / k(6. * m - 1.);
        add(i, u, v);
        if v.approx_f64().abs() < 2.0_f64.powi(-112) {
            break;
        }
    }
}

/// `x > 30`: DLMF 9.7.5 to 9.7.8. The terms of 9.7.7 and 9.7.8 that are
/// smaller by `exp(-2 zeta)` are below `1e-95` here.
pub(crate) fn decaying<T: Real>(x: T, scaled: bool) -> (T, T, T, T) {
    if !scaled && x > k(BEYOND_RANGE) {
        return (T::zero(), -T::zero(), T::infinity(), T::infinity());
    }
    let r = x.sqrt();
    let q = r.sqrt();
    // 1 / zeta, without forming zeta, which overflows for large x.
    let w = k::<T>(1.5) / x / r;
    let one = T::one();
    let (mut a, mut ap, mut b, mut bp) = (one, one, one, one);
    coefficients(w, |i, u, v| {
        let sign = if i % 2 == 0 { one } else { -one };
        a = a + sign * u;
        ap = ap + sign * v;
        b = b + u;
        bp = bp + v;
    });
    // 1 / sqrt(pi)
    let s = T::FRAC_2_SQRT_PI() * k(0.5);
    let half = s * k(0.5);
    let ai = half * a / q;
    let aip = -(half * q * ap);
    let bi = s * b / q;
    let bip = s * q * bp;
    if scaled {
        return (ai, aip, bi, bip);
    }
    let z = zeta(x);
    // Two halves of the exponential, so that neither underflows nor overflows
    // before the value does.
    let e = (-z * k(0.5)).exp();
    // Negated after scaling: a double-double product that underflows loses the
    // sign of its zero.
    let (ai, aip) = (ai * e * e, -(-aip * e * e));
    if z > k(ZETA_OVERFLOW) {
        return (ai, aip, T::infinity(), T::infinity());
    }
    let g = (z * k(0.5)).exp();
    let grow = |y: T| {
        let t = y * g;
        if (t.approx_f64() * g.approx_f64()).is_finite() {
            t * g
        } else {
            T::infinity()
        }
    };
    (ai, aip, grow(bi), grow(bip))
}

/// `x = -z < -30`: DLMF 9.7.9 to 9.7.12.
fn oscillating<T: Real>(z: T) -> (T, T, T, T) {
    let r = z.sqrt();
    let q = r.sqrt();
    let w = k::<T>(1.5) / z / r;
    let one = T::one();
    let (mut p, mut o, mut pv, mut ov) = (one, T::zero(), one, T::zero());
    coefficients(w, |i, u, v| {
        let sign = if (i / 2) % 2 == 0 { one } else { -one };
        if i % 2 == 0 {
            p = p + sign * u;
            pv = pv + sign * v;
        } else {
            o = o + sign * u;
            ov = ov + sign * v;
        }
    });
    let theta = super::super::phase::airy(z);
    let (sin, cos) = (theta.sin(), theta.cos());
    let s = T::FRAC_2_SQRT_PI() * k(0.5);
    let (m, n) = (s / q, s * q);
    (
        m * (cos * p + sin * o),
        n * (sin * pv - cos * ov),
        m * (cos * o - sin * p),
        n * (cos * pv + sin * ov),
    )
}
