//! Classical orthogonal polynomials continued to a real degree, precision-adaptive.
//!
//! Written from DLMF 18.5 (explicit representations) and 14.3; no code was translated.
//!
//! * Chebyshev: `T_v = cos(v t)` and `U_v = sin((v + 1) t) / sin t` with `x = cos t`, and the
//!   hyperbolic forms for `x > 1`. For `x < 0` the angle is `pi - s` with `s` computed from
//!   `1 + x`, and `sin(pi v)`, `cos(pi v)` are reduced exactly.
//! * Jacobi, Gegenbauer and Legendre: the normalization times `2F1(-v, b; c; (1 - x)/2)`, and
//!   Laguerre: the normalization times `1F1(-v; a + 1; x)`, both from
//!   [`regular_solution`](super::regular_solution).
//!
//! The argument is passed as the pair `z = (1 - x)/2`, `w = (1 + x)/2`, so that the shifted
//! polynomials (`z = 1 - x`, `w = x`) keep the digits of an argument next to 0.
//!
//! `None` means that the arguments are outside the domain treated here (`x <= -1` for the
//! hypergeometric forms, `x < -1` for Chebyshev, a pole of the normalization).

use super::gamma::{gamma, lgamma_diff_large};
use super::orthogonal::Sc;
use super::poch::poch;
use super::regular_solution::{hyp1f1_positive, hyp2f1_negative, hyp2f1_unit};
use super::{div, ldexp, mul, sqrt};
use crate::real::{k, Real};

fn two<T: Real>() -> T {
    k::<T>(2.0)
}

/// `(1 - x) / 2` and `(1 + x) / 2`.
pub(crate) fn halves<T: Real>(x: T) -> (T, T) {
    let one = T::one();
    ((one - x) / two::<T>(), (one + x) / two::<T>())
}

fn product<T: Real>(a: Sc<T>, b: Sc<T>) -> Sc<T> {
    Sc {
        m: mul(a.m, b.m),
        e: a.e + b.e,
    }
}

/// The largest number of factors that [`binom_degree`] multiplies.
const PRODUCT_MAX: f64 = 1024.0;

/// The binomial coefficient `C(v + a, v) = Γ(v + a + 1) / (Γ(v + 1) Γ(a + 1))` as a scaled value,
/// where `a1 = a + 1` is given (it may be tiny). The product over the degree has no
/// intermediate overflow; from degree [`PRODUCT_MAX`] on, a ratio of gamma functions replaces the
/// remaining factors, so that the work does not grow with the degree.
fn binom_degree<T: Real>(v: T, a1: T) -> Sc<T> {
    let one = T::one();
    if a1 == one {
        return Sc { m: one, e: 0 };
    }
    let n = v.floor().max(T::zero());
    let f = v - n;
    let mut s = Sc {
        m: div(poch(a1, f), gamma(f + one)),
        e: 0,
    };
    // Stirling's series needs `Γ(f + PRODUCT_MAX + a1)` at a large argument.
    let split = n.approx_f64() > PRODUCT_MAX && a1.approx_f64() > -0.5 * PRODUCT_MAX;
    let nf = if split { PRODUCT_MAX } else { n.approx_f64() };
    let mut j = 1.0;
    while j <= nf {
        let g = f + k::<T>(j);
        s.m = s.m * ((g - one + a1) / g);
        let big = s.m.abs().approx_f64();
        if big.is_finite() && big != 0.0 && !(2.0_f64.powi(-200)..=2.0_f64.powi(200)).contains(&big)
        {
            let ex = big.log2().floor() as i32;
            s.m = ldexp(s.m, -ex);
            s.e += i64::from(ex);
        }
        j += 1.0;
    }
    if split {
        // Γ(v + a1) / Γ(v + 1) over the same ratio at `f + PRODUCT_MAX`
        let (a, top) = (a1 - one, f + k::<T>(PRODUCT_MAX) + one);
        let rest = lgamma_diff_large(v + one, a) - lgamma_diff_large(top, a);
        s = product(s, exp_scaled(rest));
    }
    s
}

/// A negative integer or zero, where the normalized series does not exist.
fn is_pole<T: Real>(c: T) -> bool {
    c <= T::zero() && c == c.floor()
}

/// `2F1(-v, b; c; z)`; `None` for `x <= -1` and for `abs(x)` beyond about `2^500`.
fn gauss<T: Real>(v: T, b: T, c: T, z: T, w: T) -> Option<Sc<T>> {
    let zero = T::zero();
    if is_pole(c) || w.is_nan() || w <= zero || z.approx_f64() < -(2.0_f64.powi(500)) {
        None
    } else if z > zero {
        Some(hyp2f1_unit(-v, b, c, z, w))
    } else if z < zero {
        Some(hyp2f1_negative(-v, b, c, -z))
    } else {
        Some(Sc { m: T::one(), e: 0 })
    }
}

/// `P_v^(a,b)` as a scaled value.
fn jacobi_scaled<T: Real>(v: T, a: T, b: T, z: T, w: T) -> Option<Sc<T>> {
    let one = T::one();
    let c = a + one;
    let f = gauss(v, v + a + b + one, c, z, w)?;
    Some(product(binom_degree(v, c), f))
}

/// `P_v^(a,b)(x)`.
pub(crate) fn jacobi<T: Real>(v: T, a: T, b: T, (z, w): (T, T)) -> Option<T> {
    jacobi_scaled(v, a, b, z, w).map(Sc::value)
}

/// `G_v(p, q, x) = P_v^(p-q, q-1)(2x - 1) / C(2v + p - 1, v)`, with `z = 1 - x`, `w = x`.
pub(crate) fn sh_jacobi<T: Real>(v: T, p: T, q: T, (z, w): (T, T)) -> Option<T> {
    let one = T::one();
    let num = jacobi_scaled(v, p - q, q - one, z, w)?;
    let den = binom_degree(v, v + p);
    let r = Sc {
        m: div(num.m, den.m),
        e: num.e - den.e,
    };
    Some(r.value())
}

/// `C_v^(a)(x)`.
pub(crate) fn gegenbauer<T: Real>(v: T, a: T, (z, w): (T, T)) -> Option<T> {
    let c = a + k::<T>(0.5);
    let a2 = two::<T>() * a;
    if is_pole(a2) {
        return None;
    }
    let f = gauss(v, v + a2, c, z, w)?;
    Some(product(binom_degree(v, a2), f).value())
}

/// `P_v(x)`.
pub(crate) fn legendre<T: Real>(v: T, (z, w): (T, T)) -> Option<T> {
    let one = T::one();
    gauss(v, v + one, one, z, w).map(Sc::value)
}

/// `e^x` as a scaled value.
fn exp_scaled<T: Real>(x: T) -> Sc<T> {
    let e = (x / T::LN_2()).round();
    Sc {
        m: (x - e * T::LN_2()).exp(),
        e: e.approx_f64() as i64,
    }
}

/// `L_v^(a)(x)` for `a > -1`; `None` beyond `x = -1e6`.
pub(crate) fn genlaguerre<T: Real>(v: T, a: T, x: T) -> Option<T> {
    let c = a + T::one();
    if c.is_nan() || c <= T::zero() || x.approx_f64() < -1e6 {
        return None;
    }
    let f = if x > T::zero() {
        hyp1f1_positive(-v, c, x)
    } else if x < T::zero() {
        // Kummer's transformation (DLMF 13.2.39): the series in -x > 0 has positive terms.
        product(exp_scaled(x), hyp1f1_positive(c + v, c, -x))
    } else {
        Sc { m: T::one(), e: 0 }
    };
    Some(product(binom_degree(v, c), f).value())
}

/// `2 asin(sqrt(z))` for `z + w = 1`, accurate at both ends.
fn angle<T: Real>(z: T, w: T) -> T {
    two::<T>() * sqrt(z).atan2(sqrt(w))
}

/// `acosh(x)` from `y = (x - 1)/2 > 0` and `w = (x + 1)/2`.
fn hyperbolic_angle<T: Real>(y: T, w: T) -> T {
    // sinh(t/2) = sqrt(y), exp(t/2) = sqrt(y) + sqrt(w)
    let r = sqrt(y);
    let m = r + y / (T::one() + sqrt(w));
    if m.approx_f64().is_finite() {
        two::<T>() * super::elementary::log1p(m)
    } else {
        w.ln() + two::<T>() * T::LN_2()
    }
}

/// `e^l / 2`, without the overflow of `e^l` for a representable result.
fn half_exp<T: Real>(l: T) -> T {
    super::exp_sat(l - T::LN_2())
}

/// `T_v(x)`.
pub(crate) fn chebyt<T: Real>(v: T, (z, w): (T, T)) -> Option<T> {
    use super::elementary::{cospi, sinpi};
    if w.is_nan() || w < T::zero() || !v.is_finite() || !z.is_finite() {
        return None;
    }
    if z < T::zero() {
        let l = v.abs() * hyperbolic_angle(-z, w);
        return Some(super::add(half_exp(l), half_exp(-l)));
    }
    if z <= w {
        return Some((v * angle(z, w)).cos());
    }
    let s = v * angle(w, z);
    Some(cospi(v) * s.cos() + sinpi(v) * s.sin())
}

/// `U_v(x)`; infinite at `x = -1` for a degree that is not an integer.
pub(crate) fn chebyu<T: Real>(v: T, (z, w): (T, T)) -> Option<T> {
    use super::elementary::{cospi, expm1, sinpi};
    if w.is_nan() || w < T::zero() || !v.is_finite() || !z.is_finite() {
        return None;
    }
    let u = v + T::one();
    if z == T::zero() {
        return Some(u);
    }
    if z < T::zero() {
        let t = hyperbolic_angle(-z, w);
        let l = u.abs() * t;
        // sinh(l) / sinh(t)
        let sh = two::<T>() * sqrt(-z) * sqrt(w);
        let r = if l.approx_f64() > 40.0 {
            super::exp_sat(l - T::LN_2() - sh.ln())
        } else {
            let e = expm1(l);
            div((e + e / (e + T::one())) / two::<T>(), sh)
        };
        return Some(if u < T::zero() { -r } else { r });
    }
    let sn = two::<T>() * sqrt(z) * sqrt(w);
    if z <= w {
        return Some((u * angle(z, w)).sin() / sn);
    }
    let s = u * angle(w, z);
    Some(div(sinpi(u) * s.cos() - cospi(u) * s.sin(), sn))
}
