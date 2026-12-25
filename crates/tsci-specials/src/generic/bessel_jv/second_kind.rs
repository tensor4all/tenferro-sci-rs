//! Real-order cylindrical Y in the caller's arithmetic, written independently
//! from DLMF 10.2.3, 10.4.7, 10.6.1, 10.8, 10.17 and 10.19-20 (the method of
//! small arguments is Temme's: N. M. Temme, "On the numerical evaluation of the
//! ordinary Bessel function of the second kind", J. Comput. Phys. 21 (1976)).
//! The starting values are those of the parent module (`J`'s reflection needs
//! `Y` too); this module adds the second kind itself:
//!
//! * `a = abs(v) = n + mu`, `abs(mu) <= 1/2`;
//! * `x <= 2`: Temme's series for `Y_mu` and `x Y_(mu+1)` (`small_base`);
//! * `2 < x < 64`: Taylor steps of Bessel's equation from `x = 2` (`base`);
//! * `x >= 64`: Hankel's expansion (`hankel`);
//! * upward recurrence in the order to `a` (stable for `Y`), with a separate
//!   binary exponent so that neither the terms nor a small reflection weight
//!   can overflow or underflow early;
//! * `a >= 16384`: the Debye and Airy expansions (`jv_large`);
//! * `v < 0`: `Y_(-a) = sin(pi a) J_a + cos(pi a) Y_a` (10.4.7).
use super::super::elementary::{cospi, sinpi};
use super::super::hyp2f1::Sc;
use super::super::{add, div, ldexp, mul};
use super::{base, jv, jv_shifted, small_base};
use crate::real::{k, Real};

/// `floor(log2(abs(x)))` of a nonzero finite `x`, including subnormals.
fn exponent<T: Real>(x: T) -> i32 {
    let h = x.approx_f64().abs();
    let biased = (h.to_bits() >> 52) as i32;
    if biased == 0 {
        63 - h.to_bits().leading_zeros() as i32 - 1074
    } else {
        biased - 1023
    }
}

/// `weight * Y_a(x)` for `a >= 0`, finite `x > 0` and `weight != 0`,
/// `abs(weight) <= 1`.
fn weighted<T: Real>(a: T, x: T, weight: T) -> T {
    if a >= k(16384.) {
        return super::super::bessel::jv_large(a, x, weight).1;
    }
    let (q, e) = recurrence(a, x, weight, true);
    if e > 1100 {
        T::infinity().copysign(q)
    } else if e < -1200 {
        T::zero().copysign(q)
    } else {
        ldexp(q, e)
    }
}

/// [`weighted`] as a scaled number, which does not overflow, for `a < 16384`.
/// From the order 16384 on it is the value of [`weighted`].
fn weighted_sc<T: Real>(a: T, x: T, weight: T) -> Sc<T> {
    if a >= k(16384.) {
        return Sc::new(weighted(a, x, weight));
    }
    let (q, e) = recurrence(a, x, weight, false);
    Sc {
        m: q,
        e: i64::from(e),
    }
    .norm()
}

/// `(q, e)` with `q 2^e = weight Y_a(x)`, `a < 16384`. With `stop` the
/// recurrence ends as soon as the value is known to overflow.
fn recurrence<T: Real>(a: T, x: T, weight: T, stop: bool) -> (T, i32) {
    let n = a.round().approx_f64() as usize;
    let mu = a - k::<T>(n as f64);
    let we = exponent(weight);
    let w = ldexp(weight, -we);
    // (p, q) 2^e = weight (Y_(mu+r-1), Y_(mu+r)).
    let (mut p, mut q, mut e);
    if x <= k(2.) {
        let (_, _, y0, yx1) = small_base(mu, x);
        if n == 0 {
            return (mul(y0, weight), 0);
        }
        // Y_(mu+1) = (x Y_(mu+1)) / x can overflow by itself: keep the
        // exponent of x apart.
        let xe = exponent(x);
        let xm = ldexp(x, -xe);
        p = ldexp(y0 * w, xe);
        q = div(yx1 * w, xm);
        e = we - xe;
    } else {
        let (_, _, y0, y1) = base(mu, x);
        if n == 0 {
            return (mul(y0, weight), 0);
        }
        p = y0 * w;
        q = y1 * w;
        e = we;
    }
    let xe = exponent(x);
    let xm = ldexp(x, -xe);
    let small = x < T::one();
    let xf = x.approx_f64();
    for r in 1..n {
        let twice = k::<T>(2.) * (mu + k(r as f64));
        let next = if small {
            let next = div(twice * q, xm) - ldexp(p, xe);
            p = ldexp(q, xe);
            e -= xe;
            next
        } else {
            let next = div(twice * q, x) - p;
            p = q;
            next
        };
        q = next;
        let magnitude = p.abs().max(q.abs()).approx_f64();
        if magnitude > 0. && magnitude.is_finite() {
            let shift = exponent(k::<T>(magnitude));
            p = ldexp(p, -shift);
            q = ldexp(q, -shift);
            e += shift;
        }
        // Past the turning point Y only grows with the order.
        if stop && e > 1200 && r as f64 > xf + 4. {
            return (T::infinity().copysign(q), 0);
        }
    }
    (q, e)
}

/// `(cos πa, sin πa)` of `a = -(v + shift)`, from the unrounded `v`.
fn reflected_weights<T: Real>(v: T, shift: i32) -> (T, T) {
    let parity = if shift % 2 == 0 { T::one() } else { -T::one() };
    (parity * cospi(v), -parity * sinpi(v))
}

/// Whether the term `Y_{v+shift}(x)` of a derivative sum needs the unrounded
/// order: a negative order below the turning point (`x < abs(v + shift)`), `v`
/// within `1/256` of a half-integer, an inexact sum `v + shift`. The caller
/// evaluates every other term at that one sum, not at another rounding of it. There `Y_{-a}` is
/// `sin πa J_a + cos πa Y_a` with a huge `Y_a` and a tiny `cos πa`, which the
/// rounding of the order changes (`v + shift` of `v = 0.5 + 2^-53` is a
/// half-integer). Next to the other orders `Y` is insensitive to it.
fn needs_unrounded<T: Real>(v: T, shift: i32, x: T) -> bool {
    let m = k::<T>(f64::from(shift));
    let order = v + m;
    v.is_finite()
        && order < T::zero()
        && order - m != v
        && x >= T::zero()
        && x < -order
        && (v - v.floor() - k(0.5)).abs() < k(1. / 256.)
}

/// `weight Y_{v+shift}(x)` as a scaled number, finite `v` and finite `x > 0`.
pub(crate) fn y_shifted_sc<T: Real>(v: T, shift: i32, x: T, weight: T) -> Sc<T> {
    let order = v + k::<T>(f64::from(shift));
    let a = order.abs();
    let w = Sc::new(weight);
    // `weighted` takes the weight into the expansion from the order 16384 on.
    let y = |c: T| {
        if a >= k(16384.) {
            Sc::new(weighted(a, x, weight * c))
        } else {
            weighted_sc(a, x, c).mul(w)
        }
    };
    if needs_unrounded(v, shift, x) {
        let (cos, sin) = reflected_weights(v, shift);
        let j = Sc::new(sin * jv(a, x)).mul(w);
        return if cos == T::zero() { j } else { j.add(y(cos)) };
    }
    if order >= T::zero() {
        return y(T::one());
    }
    let c = cospi(a);
    if order == order.floor() {
        return y(c);
    }
    let j = Sc::new(sinpi(a) * jv(a, x)).mul(w);
    if c == T::zero() {
        j
    } else {
        j.add(y(c))
    }
}

/// `weight J_{v+shift}(x)` as a scaled number, finite `v` and finite `x > 0`:
/// [`jv_shifted`] for a term that can leave the range of the type, which only
/// the `Y_a` of the reflection DLMF 10.4.7 of a negative order can.
pub(crate) fn j_shifted_sc<T: Real>(v: T, shift: i32, x: T, weight: T) -> Sc<T> {
    let m = k::<T>(f64::from(shift));
    let order = v + m;
    let w = Sc::new(weight);
    // As in `jv_shifted`: the reflection factors of the unrounded order.
    let unrounded = v != v.floor()
        && (v - v.round()).abs() < k(1. / 256.)
        && order < T::zero()
        && order - m != v;
    if order >= T::zero() || (!unrounded && order == order.floor()) {
        return Sc::new(jv_shifted(v, shift, x)).mul(w);
    }
    let a = -order;
    let (cos, sin) = if unrounded {
        reflected_weights(v, shift)
    } else {
        (cospi(a), sinpi(a))
    };
    // As in `y_shifted_sc`, the weight goes into the expansion from 16384 on.
    let y = if a >= k(16384.) {
        Sc::new(weighted(a, x, -(weight * sin)))
    } else {
        weighted_sc(a, x, -sin).mul(w)
    };
    Sc::new(cos * jv(a, x)).mul(w).add(y)
}

/// `Y_{v+shift}(x)` where the sum `v + shift` rounds and the rounded order would
/// lose digits (see `needs_unrounded`), else `None`.
pub(crate) fn y_shifted<T: Real>(v: T, shift: i32, x: T) -> Option<T> {
    if !needs_unrounded(v, shift, x) {
        return None;
    }
    if x == T::zero() {
        return Some(T::infinity().copysign(-reflected_weights(v, shift).0));
    }
    Some(y_shifted_sc(v, shift, x, T::one()).value())
}

/// `Y_v(x)` for finite `v` and finite `x > 0`.
pub(crate) fn positive_argument<T: Real>(v: T, x: T) -> T {
    let a = v.abs();
    if v >= T::zero() {
        return weighted(a, x, T::one());
    }
    let c = cospi(a);
    if v == v.floor() {
        return weighted(a, x, c);
    }
    let reflected = sinpi(a) * jv(a, x);
    if c == T::zero() {
        // A half-integer: `(-1)^n J_a`, with its sign also where it is zero.
        return reflected;
    }
    add(reflected, weighted(a, x, c))
}

/// The value at `x = 0`: the limit from the right.
pub(crate) fn at_zero<T: Real>(v: T) -> T {
    if v >= T::zero() || v.is_infinite() {
        return T::neg_infinity();
    }
    let a = -v;
    let c = cospi(a);
    if c == T::zero() {
        // Y_(-n-1/2) = (-1)^n J_(n+1/2) (10.4.7).
        T::zero().copysign(sinpi(a))
    } else {
        T::infinity().copysign(-c)
    }
}

/// `Y_v(x)` in the caller's arithmetic with SciPy's domain: NaN for a NaN
/// input, `x < 0`, `x = +inf` and (away from `x = 0`) an infinite `v`.
pub(crate) fn yv<T: Real>(v: T, x: T) -> T {
    if v.is_nan() || x.is_nan() || x < T::zero() {
        return T::nan();
    }
    if x == T::zero() {
        return at_zero(v);
    }
    if v.is_infinite() || x.is_infinite() {
        return T::nan();
    }
    positive_argument(v, x)
}
