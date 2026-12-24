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
use super::super::{add, div, ldexp, mul};
use super::{base, jv, small_base};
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
    let n = a.round().approx_f64() as usize;
    let mu = a - k::<T>(n as f64);
    let we = exponent(weight);
    let w = ldexp(weight, -we);
    // (p, q) 2^e = weight (Y_(mu+r-1), Y_(mu+r)).
    let (mut p, mut q, mut e);
    if x <= k(2.) {
        let (_, _, y0, yx1) = small_base(mu, x);
        if n == 0 {
            return mul(y0, weight);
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
            return mul(y0, weight);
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
        if e > 1200 && r as f64 > xf + 4. {
            return T::infinity().copysign(q);
        }
    }
    if e > 1100 {
        T::infinity().copysign(q)
    } else if e < -1200 {
        T::zero().copysign(q)
    } else {
        ldexp(q, e)
    }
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
