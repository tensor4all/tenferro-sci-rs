//! Modified Bessel functions `I_v(x)` and `K_v(x)` of real order and real argument,
//! precision-adaptive (#13).
//!
//! Written independently from the NIST Digital Library of Mathematical Functions (DLMF),
//! chapters 10 and 13, and N. M. Temme, "On the numerical evaluation of the modified Bessel
//! function of the third kind", J. Comput. Phys. 19 (1975), 324-337; nothing is translated
//! from xsf, Cephes, Boost or AMOS. `ν = abs(v)` below, `x > 0`.
//!
//! `K_ν` (`K_(-ν) = K_ν`, DLMF 10.27.3):
//!
//! * `ν > 100`: the uniform expansion 10.41.4 where its 26 tabulated terms reach `ε/8`.
//! * otherwise `μ = ν - round(ν)`, `K_μ` and `K_(μ+1)` by Temme's series for `x <= 2`, and for
//!   `x > 2` by Temme's backward recurrence (Miller's algorithm) on `U(μ + 1/2 + k, 2μ + 1, 2x)`
//!   (10.39.6, 13.3.7) normalised by `Σ_k (a)_k (a - b + 1)_k / k! U(a + k, b, z) = z^(-a)`;
//!   then the recurrence 10.29.1 upward in the order, whose terms are positive.
//!
//! `I_ν`:
//!
//! * `ν > 100`: the uniform expansion 10.41.3, as for `K`.
//! * otherwise, `x >= 40`: the expansion 10.40.1 for large `x`, where it reaches `ε/8` with no
//!   term above 2 (the recessive `e^(-2x)` part of 10.40.5 is below `1e-34`).
//! * otherwise the series 10.25.2, whose terms are positive.
//!
//! `I_(-ν) = I_ν + (2/π) sin(πν) K_ν` (10.27.2). The two parts cancel next to a zero in `x`
//! or `v` of `I_(-ν)`, where the accuracy is absolute relative to the conditioning.
//!
//! All intermediate values are [`Sc`] numbers, so nothing overflows or underflows before the
//! result does, and the factors `e^(∓x)` of the scaled functions are combined with the
//! exponents analytically.

use super::bessel::{debye_j_amplitude, minus_ln2_multiple};
use super::bessel_jv::{gamma_parts, sinc, sinhc};
use super::elementary::{log1p, sinpi};
use super::hyp2f1::{exp_sc, Sc};
use super::{add, div, ldexp, ln, mul, sqrt};
use crate::real::{k, Real};

/// Orders above this use the uniform expansion where it converges.
const LARGE_ORDER: f64 = 100.0;
/// `K_μ` by Temme's series up to this `x`, by the backward recurrence above.
const TEMME: f64 = 2.0;
/// `I_ν` tries the expansion for large `x` from here.
const ASYMPTOTIC: f64 = 40.0;
/// Cap of the positive series of `I_ν`; it is run for `x < max(40, ν^2/4)`, `ν <= 250`.
const SERIES_TERMS: usize = 40_000;
/// Cap of the upward recurrence of `K`: from orders above this the uniform expansion converges.
const MAX_RECURRENCE: f64 = 4096.0;

fn sc<T: Real>(m: T) -> Sc<T> {
    Sc::new(m)
}

/// `1/x` for `x > 0` as a scaled number (`1/x` may overflow).
fn recip_sc<T: Real>(x: T) -> Sc<T> {
    let s = Sc::new(x);
    Sc {
        m: s.m.recip(),
        e: -s.e,
    }
    .norm()
}

/// `sqrt(a^2 + b^2)` for finite `a, b >= 0`, not both zero.
fn hypot_dd<T: Real>(a: T, b: T) -> T {
    let (big, small) = if a >= b { (a, b) } else { (b, a) };
    let r = div(small, big);
    mul(big, sqrt(T::one() + r * r))
}

/// [`exp_sc`], in `f64` with the reduction of `unscale_exp`: with a one-word `ln 2`,
/// `l - n ln 2` loses a relative `eps * abs(l)`, five digits of `K` at `x = 700`.
fn exp_scaled<T: Real>(l: T) -> Sc<T> {
    let x = l.approx_f64();
    if !matches!(T::STRATEGY, crate::Strategy::F64Kernels) || x.is_nan() || x.abs() > 1e12 {
        return exp_sc(l);
    }
    let n = (x / core::f64::consts::LN_2).round();
    Sc {
        m: minus_ln2_multiple(l, n).exp(),
        e: n as i64,
    }
}

/// The uniform expansions 10.41.3-4 of `I_ν(x)` (`second = false`) or `K_ν(x)`, the scaled
/// functions `e^(-x) I`, `e^x K` for `scaled`; `None` where the expansion does not reach `ε`.
fn uniform<T: Real>(nu: T, x: T, second: bool, scaled: bool) -> Option<Sc<T>> {
    let order = nu;
    let r = hypot_dd(nu, x);
    // `r` overflows from `max(ν, x)` near `f64::MAX / sqrt 2`: take `ν/4` and `x/4` then. The
    // expansion depends on `ν/x` and `ν` only; `r` and the exponent are linear in the scale.
    let (nu, x, r, unit) = if r.is_finite() {
        (nu, x, r, 1.0)
    } else {
        let (nu, x) = (nu * k(0.25), x * k(0.25));
        (nu, x, hypot_dd(nu, x), 4.0)
    };
    let p = div(nu, r);
    let amplitude = debye_j_amplitude(p, if second { -order } else { order })?;
    // `ν/(r + x)` without the sum, which may overflow (nor `ν/x` for a tiny `x`)
    let ratio = || {
        if x >= nu {
            div(div(nu, x), div(r, x) + T::one())
        } else {
            div(div(nu, r), div(x, r) + T::one())
        }
    };
    // `L = ln(x/(ν + r))`
    let l = if x >= nu {
        // `(ν + r - x)/x = (ν + ν^2/(r + x))/x`
        -log1p(div(nu + mul(nu, ratio()), x))
    } else {
        // `ν + r <= (1 + sqrt 2) ν` here
        ln(x) - ln(nu) - ln(T::one() + div(r, nu))
    };
    // `ν η = r + ν L`, and `ν η - x = ν^2/(r + x) + ν L`
    let lead = if scaled { mul(nu, ratio()) } else { r };
    let exponent = mul(add(lead, mul(nu, l)), k(unit));
    let root = sqrt(r) * k(unit.sqrt());
    Some(if second {
        // (two square roots: `π/(2r)` of a huge `r` would lose its low word)
        let factor = div(sqrt(T::FRAC_PI_2()), root);
        exp_scaled(-exponent).scale(mul(factor, amplitude))
    } else {
        let factor = div(T::one(), mul(sqrt(T::PI() + T::PI()), root));
        exp_scaled(exponent).scale(mul(factor, amplitude))
    })
}

/// `e^x K_μ(x)` and `e^x K_(μ+1)(x)` by Temme's series, `abs(μ) <= 1/2`, `0 < x <= 2`.
fn temme_series<T: Real>(mu: T, x: T) -> (Sc<T>, Sc<T>) {
    let one = T::one();
    let half = k::<T>(0.5);
    let (even, odd) = gamma_parts(mu);
    // `ln(2/x)`, and `σ = μ ln(2/x)`
    let l = T::LN_2() - ln(x);
    let sigma = mu * l;
    let (cosh, shc) = if sigma.abs() > one {
        let e = sigma.exp();
        let ei = e.recip();
        ((e + ei) * half, div((e - ei) * half, sigma))
    } else {
        let e = sigma.exp();
        ((e + e.recip()) * half, sinhc(sigma))
    };
    // `f_0 = (πμ/sin πμ) [Γ_1 cosh σ + Γ_2 ln(2/x) sinh σ/σ]` with
    // `Γ_1 = (1/Γ(1-μ) - 1/Γ(1+μ))/(2μ)`, `Γ_2 = (1/Γ(1-μ) + 1/Γ(1+μ))/2`
    let c = sinc(T::PI() * mu);
    let mut f = div(-odd * cosh + even * l * shc, c);
    let power = sigma.exp(); // (x/2)^(-μ)
    let mut p = div(half * power, even + mu * odd);
    let mut q = div(half, mul(power, even - mu * odd));
    let z = x * x * k(0.25);
    let mut coef = one;
    let mut sum = f;
    let mut sum1 = p;
    for j in 1..100 {
        let h = k::<T>(j as f64);
        f = div(h * f + p + q, (h - mu) * (h + mu));
        p = div(p, h - mu);
        q = div(q, h + mu);
        coef = coef * z / h;
        sum = sum + coef * f;
        let term = coef * (p - h * f);
        sum1 = sum1 + term;
        if (coef * f).abs() <= T::epsilon() * k(0.25) * sum.abs()
            && term.abs() <= T::epsilon() * k(0.25) * sum1.abs()
        {
            break;
        }
    }
    let e = x.exp();
    (sc(sum * e), sc(sum1 * e).scale(k(2.0)).mul(recip_sc(x)))
}

/// `e^x K_μ(x)` and `e^x K_(μ+1)(x)`, `abs(μ) <= 1/2`, `x > 2`, by Temme's backward recurrence.
fn temme_backward<T: Real>(mu: T, x: T) -> (Sc<T>, Sc<T>) {
    let one = T::one();
    let half = k::<T>(0.5);
    let head = |ratio: T| {
        // `K_μ = sqrt(π/(2x)) e^(-x) / ratio`
        div(sqrt(T::FRAC_PI_2()), mul(sqrt(x), ratio))
    };
    if x.approx_f64() > 1e40 {
        // `1 + (4μ^2 - 1)/(8x)` is one to double-double
        let k0 = head(one);
        let k1 = mul(k0, one + div(mu + half, x));
        return (sc(k0), sc(k1));
    }
    // The error after `n` steps is about `exp(-2 sqrt(2 x n))`: below 1e-36 here.
    let n = (1000.0 / x.approx_f64()).ceil() as usize + 30;
    let mu2 = mu * mu;
    // `ρ_k = y_k / y_(k-1)` and `Q_k = Σ_(j>=k) (c_j/c_k) y_j / y_k`
    let mut rho = T::zero(); // ρ_(n+1)
    let mut q = one; // Q_n
    for j in (1..=n).rev() {
        let h = k::<T>(j as f64);
        // `y_(j-1) = 2 (j + x) y_j - ((j + 1/2)^2 - μ^2) y_(j+1)`
        let a = (h + half) * (h + half) - mu2;
        rho = div(one, k::<T>(2.0) * (h + x) - a * rho);
        // `c_j/c_(j-1) = (j - 1/2 + μ)(j - 1/2 - μ)/j`
        let ratio = div((h - half) * (h - half) - mu2, h);
        q = one + ratio * rho * q;
    }
    let k0 = head(q);
    // `K_(μ+1)/K_μ = (μ + 1/2 + x + (μ^2 - 1/4) y_1/y_0)/x`
    let k1 = mul(k0, div(x + mu + half + (mu2 - k(0.25)) * rho, x));
    (sc(k0), sc(k1))
}

/// `e^x K_ν(x)` for `ν >= 0` by the recurrence in the order from `ν - round(ν)`.
fn k_recurrence<T: Real>(nu: T, x: T) -> Sc<T> {
    let n = nu.round();
    let mu = nu - n;
    let (mut prev, mut cur) = if x.approx_f64() <= TEMME {
        temme_series(mu, x)
    } else {
        temme_backward(mu, x)
    };
    let n = n.approx_f64();
    if n == 0.0 {
        return prev;
    }
    if n > MAX_RECURRENCE {
        return sc(T::nan());
    }
    let two_over_x = recip_sc(x).scale(k(2.0));
    for j in 1..n as usize {
        let step = two_over_x.scale(mu + k(j as f64));
        let next = prev.add(cur.mul(step));
        prev = cur;
        cur = next;
    }
    cur
}

/// `K_ν(x)` (or `e^x K_ν(x)`) for finite `ν >= 0` and finite `x > 0`.
fn k_positive<T: Real>(nu: T, x: T, scaled: bool) -> Sc<T> {
    if nu > k(LARGE_ORDER) {
        if let Some(v) = uniform(nu, x, true, scaled) {
            return v;
        }
        if nu > k(MAX_RECURRENCE) {
            return sc(T::nan());
        }
    }
    let value = k_recurrence(nu, x);
    if scaled {
        value
    } else {
        value.mul(exp_scaled(-x))
    }
}

/// 10.40.1 for `e^(-x) I_ν(x) sqrt(2πx)`, or `None` where it is not accurate.
fn large_x_sum<T: Real>(nu: T, x: T) -> Option<T> {
    let tol = T::epsilon().approx_f64() / 8.0;
    let mu = k::<T>(4.0) * nu * nu;
    let inv = div(T::one(), x);
    let mut term = T::one();
    let mut sum = T::one();
    let mut prev = f64::INFINITY;
    for j in 1..200 {
        let odd = k::<T>((2 * j - 1) as f64);
        term = -term * (mu - odd * odd) / k::<T>((8 * j) as f64) * inv;
        let size = term.abs().approx_f64();
        if size.is_nan() || size > 2.0 || (size > prev && j as f64 > nu.approx_f64()) {
            return None;
        }
        sum = sum + term;
        if size <= tol * sum.abs().approx_f64() {
            return Some(sum);
        }
        prev = size;
    }
    None
}

/// The series 10.25.2 of `I_ν(x)`, `0 <= ν`, `x > 0`, as a scaled number.
fn i_series<T: Real>(nu: T, x: T) -> Sc<T> {
    let one = T::one();
    let n = nu.round();
    let mu = nu - n;
    let n = n.approx_f64();
    if n > MAX_RECURRENCE {
        return sc(T::nan());
    }
    // `(x/2)^ν / Γ(ν + 1) = (x/2)^μ / Γ(1 + μ) Π_(r=1)^n x/(2 (μ + r))`
    let (even, odd) = gamma_parts(mu);
    let l = ln(x) - T::LN_2();
    let mut pref = exp_scaled(mu * l).scale(even + mu * odd);
    let half_x = Sc::new(x).scale(k(0.5));
    // `x / 2` of a subnormal `x` is inexact: halve the exponent instead.
    let half_x = if x.approx_f64() < f64::MIN_POSITIVE * 2.0 {
        let s = Sc::new(x);
        Sc { m: s.m, e: s.e - 1 }
    } else {
        half_x
    };
    for r in 1..=n as usize {
        pref = pref.mul(half_x).scale(div(one, mu + k(r as f64)));
    }
    let z = x * x * k(0.25);
    let big = k::<T>(2.0_f64.powi(500));
    let mut term = one;
    let mut sum = one;
    let mut e = 0_i64;
    for j in 1..SERIES_TERMS {
        let jf = k::<T>(j as f64);
        term = term * div(z, jf * (nu + jf));
        sum = sum + term;
        if term <= T::epsilon() * k(0.125) * sum {
            return pref.mul(Sc { m: sum, e }.norm());
        }
        if sum > big {
            sum = ldexp(sum, -500);
            term = ldexp(term, -500);
            e += 500;
        }
    }
    sc(T::nan())
}

/// `I_ν(x)` (or `e^(-x) I_ν(x)`) for finite `ν >= 0` and finite `x > 0`.
fn i_positive<T: Real>(nu: T, x: T, scaled: bool) -> Sc<T> {
    if nu > k(LARGE_ORDER)
        && let Some(v) = uniform(nu, x, false, scaled)
    {
        return v;
    }
    if x.approx_f64() >= ASYMPTOTIC
        && let Some(sum) = large_x_sum(nu, x)
    {
        let v = div(sum, mul(sqrt(T::PI() + T::PI()), sqrt(x)));
        return if scaled {
            sc(v)
        } else {
            exp_scaled(x).scale(v)
        };
    }
    // The series is the fallback for `x` below about `ν^2/4`.
    let v = i_series(nu, x);
    if scaled {
        v.mul(exp_scaled(-x))
    } else {
        v
    }
}

/// `I_v(x)` for finite `v` and finite `x > 0`.
fn i_any_order<T: Real>(v: T, x: T, scaled: bool) -> Sc<T> {
    let nu = v.abs();
    let i = i_positive(nu, x, scaled);
    if v >= T::zero() || v == v.floor() {
        return i;
    }
    let s = sinpi(nu);
    let mut kv = k_positive(nu, x, scaled);
    if scaled {
        // `e^(-x) K = (e^x K) e^(-2x)`
        kv = kv.mul(exp_scaled(-add(x, x)));
    }
    i.add(kv.scale(mul(T::FRAC_2_PI(), s)))
}

/// Whether the term `I_{v+shift}(x)` of a derivative sum needs the unrounded
/// order: a negative order, `v` within `1/256` of an integer, an inexact sum
/// `v + shift`. The caller evaluates every other term at that one sum, not at
/// another rounding of it.
/// Next to a negative integer `I` is sensitive to the order: `1e-17 - 1` is
/// `-1`, and `I_{-1+1e-17} - I_1 = (2/π) sin(π 1e-17) K_1` is `2e-9` at
/// `x = 1e-8`, against `I_1 = 5e-9`.
pub(crate) fn needs_unrounded<T: Real>(v: T, shift: i32) -> bool {
    let m = k::<T>(f64::from(shift));
    let order = v + m;
    v.is_finite()
        && v != v.floor()
        && order < T::zero()
        && order - m != v
        && (v - v.round()).abs() < k(1. / 256.)
}

/// `sin πa` of `a = -(v + shift)`, from the unrounded `v`.
pub(crate) fn reflected_sine<T: Real>(v: T, shift: i32) -> T {
    let s = sinpi(v);
    if shift % 2 == 0 {
        -s
    } else {
        s
    }
}

/// `I_{v+shift}(x)` as a scaled number, which neither overflows nor underflows,
/// for finite `v` and finite `x != 0` (`x < 0` for an integer `v` only). The
/// order is not rounded where that matters (`needs_unrounded`).
pub(crate) fn i_shifted_sc<T: Real>(v: T, shift: i32, x: T) -> Sc<T> {
    let order = v + k::<T>(f64::from(shift));
    let ax = x.abs();
    let mut value = if needs_unrounded(v, shift) {
        let a = -order;
        let weight = mul(T::FRAC_2_PI(), reflected_sine(v, shift));
        i_positive(a, ax, false).add(k_positive(a, ax, false).scale(weight))
    } else {
        i_any_order(order, ax, false)
    };
    let half = order * k(0.5);
    if x < T::zero() && order == order.floor() && half != half.floor() {
        value.m = -value.m;
    }
    value
}

/// `K_{v+shift}(x)` as a scaled number, for finite `v` and finite `x > 0`.
pub(crate) fn k_shifted_sc<T: Real>(v: T, shift: i32, x: T) -> Sc<T> {
    k_positive((v + k::<T>(f64::from(shift))).abs(), x, false)
}

/// `I_v(x)`, or `e^(-abs(x)) I_v(x)` if `scaled`.
///
/// Special values follow SciPy 1.16.3 (`iv`, `ive`): `iv(±inf, x) = 0`, NaN for infinite `x`
/// and, for `ive`, for infinite `v`; at `x = 0` and a negative non-integer `v`, `iv` is `+inf`
/// and `ive` NaN.
pub(crate) fn iv<T: Real>(v: T, x: T, scaled: bool) -> T {
    if v.is_nan() || x.is_nan() {
        return T::nan();
    }
    let integer = v.is_infinite() || v == v.floor();
    if x < T::zero() && !integer {
        return T::nan();
    }
    if scaled && (v.is_infinite() || x.is_infinite()) {
        return T::nan();
    }
    if v.is_infinite() {
        return if x.is_infinite() { T::nan() } else { T::zero() };
    }
    if x.is_infinite() {
        return T::nan();
    }
    if x == T::zero() {
        return if v == T::zero() {
            T::one()
        } else if v > T::zero() || integer {
            T::zero()
        } else if scaled {
            T::nan()
        } else {
            T::infinity()
        };
    }
    let odd = integer && {
        let h = v * k(0.5);
        h != h.floor()
    };
    let value = i_any_order(v, x.abs(), scaled).value();
    if x < T::zero() && odd {
        -value
    } else {
        value
    }
}

/// `K_v(x)`, or `e^x K_v(x)` if `scaled`: NaN for `x < 0`, `+inf` at `x = 0` (also for a NaN
/// `v`, as SciPy).
pub(crate) fn kv<T: Real>(v: T, x: T, scaled: bool) -> T {
    if x < T::zero() {
        return T::nan();
    }
    if x == T::zero() {
        return T::infinity();
    }
    if v.is_nan() || x.is_nan() || v.is_infinite() {
        return T::nan();
    }
    if x.is_infinite() {
        // as SciPy: `kv` is 0, `kve` NaN
        return if scaled { T::nan() } else { T::zero() };
    }
    k_positive(v.abs(), x, scaled).value()
}
