//! The Bessel-type hypergeometric function `0F1(; v; x)` for real `x`, written for the
//! precision-adaptive scalar types.
//!
//! Written independently from DLMF (§16.2(i) the series 16.2.1 and §10.16 the relation 10.16.9
//! to the Bessel function); no code was translated and none of xsf's thresholds is used.
//!
//! For `x < 0`, with `t = sqrt(-x)` and `ν = v - 1`:
//!
//! * The series `Σ x^k / ((v)_k k!)` (DLMF 16.2.1) where it is run (`series_value`): its terms
//!   are formed by the ratio `x / ((v + k)(k + 1))` (no `Γ(v)`, no power, so nothing overflows for
//!   `v` beyond 171.6 or below -170.6). It is run where `|x| <= 2 (|v| + 1)` and, for `v < 0`,
//!   where the positive terms dominate (`4 |x| <= (|v| + 1)^2`), and accepted where the sum of the
//!   absolute values of the terms is at most [`CANCELLATION_LIMIT`] times the sum (it then loses
//!   at most `6.5 · 64` ulps), or for `|v| <= 1` (where the other methods multiply the error of
//!   `J_(v-1)` by `Γ(v) ~ 1/v`).
//! * For `v > 100` (`ν >= 99`, outside the series) `0F1 = Γ(ν+1) t^(-ν) J_ν(2t)` with
//!   `Γ(ν+1) = sqrt(2πν) e^(ν ln ν - ν + S(ν))` (Stirling, DLMF 5.11.1) is evaluated with the
//!   exponents combined analytically, so that neither `ln Γ` nor `ln t` is formed alone (their
//!   sum loses `ε` times their size, `Λ`, while the exponent of the result is much smaller):
//!   * `2t < ν` (`X = 2t/ν < 1`, `s = sqrt(1 - X^2)`): Debye's expansion 10.19.3,
//!     `J_ν(ν X) ~ e^(ν (tanh α - α)) (2πν tanh α)^(-1/2) Σ U_k(1/s)/ν^k` with `sech α = X`, so that
//!     `α = ln((1 + s)/X)` and the exponent of `Γ(ν+1) t^(-ν) J_ν(2t)` is
//!     `ν g(s)`, `g(s) = s - 1 - ln((1 + s)/2)`: `0F1 ~ s^(-1/2) e^(ν g(s) + S(ν)) Σ U_k(1/s)/ν^k`
//!     (`g(s) = -w - ln(1 - w/2)`, `w = X^2/(1 + s)`, with no cancellation of `s - 1`; for small `X`
//!     `ν g = -t^2/ν`). The sum is taken where its terms fall below `ε/8` within the 26 tabulated
//!     ones, `ν s^3` large enough (`debye_j_amplitude`), and gives `e^(-t^2/ν)`-sized values that
//!     are representable where `J_ν(2t)` itself underflows. No cancellation occurs.
//!   * otherwise (`2t >= ν`, or next to the turning point, where `J_ν` is not small):
//!     `sqrt(2πν) e^(ν (ln(ν/t) - 1) + S(ν)) J_ν(2t)` with the real-order `jv` and the exponent as
//!     a scaled number (`exp_sc`).
//!
//!   The relative error of the exponent is `ε` times its conditioning (`ν |ln(ν/t) - 1|`, or
//!   `ν |g|`), which is what `scale` of the tests contains.
//! * Otherwise (`|v| <= 100` outside the series, and `v < -100`) the Bessel relation 10.16.9
//!   `Γ(v) t^(1-v) J_(v-1)(2t)` with `jv` and the prefactor `exp(ln|Γ(v)| + (1 - v) ln t)` as a
//!   scaled number (`bessel_relation`). For `v < -100` its prefactor is formed from the two
//!   logarithms and loses up to `ε Λ` with `Λ = |ln|Γ(v)|| + |(v - 1) ln t|` (measured: within the
//!   a priori bound `C ε scale` of the tests, whose `scale` contains the sensitivity to `x` and
//!   `v` that the rounding of `ln t` and `ln Γ` also has; `Λ` reaches `2e4` for `v = -3000`).
//!
//! For `x > 0`, with `t = sqrt(x)` (`positive_x`):
//!
//! * `v > 0`: the series. Every term is positive. The largest is at `k (k + v) = x`, where
//!   `ln 0F1 >= k`, so a sum that needs more than [`MAX_TERMS`] terms overflows.
//! * `v < 0`: the series where it is accepted as above (`v >= -1`, or a cancellation of at most
//!   [`CANCELLATION_LIMIT`]). Otherwise, with `μ = 1 - v > 1`, the connection formula 10.27.2
//!   `I_(-μ) = I_μ + (2/π) sin(πμ) K_μ`, that is
//!   `0F1(; v; x) = 2 t^μ K_μ(2t) / Γ(μ) + Γ(v) t^μ I_μ(2t)`, both parts as scaled numbers. They
//!   cancel only next to a zero in `x` (absolute accuracy, the `scale` of the tests).
//!   * `μ > 100`: Debye's expansions 10.41.3 and 10.41.4 with the exponents combined with
//!     Stirling's as for `x < 0` (`s` is now `r = sqrt(1 + (2t/μ)^2) >= 1`, no turning point).
//!   * otherwise `I_μ` by its series (the positive series of `0F1(; μ + 1; x)`, 10.25.2) and `K_μ`
//!     from `K` at the fraction of `μ` and one above it (13.6.10 with `hyperu`), by the recurrence
//!     10.29.1 in the stable direction, whose terms are positive.
//!
//! For `v < 0` the terms of the series rise again at `k = 1 - v`, where `v + k` is small next to a
//! pole: the series does not end before that index unless the rest is negligible (`pole_terms`).
//!
//! **Declared limit** (NaN): `x = ±inf`, and for `x < 0` `J_(v-1)(2t)` overflows (a negative order below about `-170`).
//! Where `J` is small because `2t` is at one of its zeros, the value is small as well (absolute
//! accuracy, the `scale` of the tests); `J` cannot underflow outside the Debye range for
//! `v <= 100` (there `J_(v-1)(2t)` exceeds `1e-100`, the Debye exponent `ν g` being above `-100`).

use super::bessel::debye_j_amplitude;
use super::bessel_jv::jv;
use super::elementary::{log1p, sinpi};
use super::gamma::{gammasgn, lgamma, rgamma, stirling_tail};
use super::hyp2f1::{exp_sc, Sc};
use super::hyperu::hyperu;
use super::tables::SQRT_2PI;
use super::{add, div, ldexp, ln, mul, sqrt};
use crate::real::{c, k, Real};

/// `π`.
const PI_DD: (f64, f64) = (core::f64::consts::PI, 1.2246467991473532e-16);
/// `2 sqrt(π)`.
const TWO_SQRT_PI: (f64, f64) = (3.544907701811032, -1.5333172999651597e-16);

/// From this `v` on (exclusive) the large-order evaluation ([`large_order`]) is used.
pub(crate) const LARGE_ORDER: f64 = 100.0;

/// Terms of the series before it is given up.
const MAX_TERMS: usize = 4096;

/// `v` is a pole of `0F1(; v; x)` (`v = 0, -1, -2, ...`, also `-inf`).
pub(crate) fn is_pole<T: Real>(v: T) -> bool {
    v <= T::zero() && (v == v.floor() || v == T::neg_infinity())
}

/// `(v, x)` with both multiplied by `2^-600` for `v > 2^900`, where `(v + k)(k + 1)` overflows: the
/// terms depend on `x / (v + k)`, which is `x / v` to far below `ε` before and after the scaling.
pub(crate) fn scale_huge<T: Real>(v: T, x: T) -> (T, T) {
    if v.approx_f64() > 2.0_f64.powi(900) {
        (ldexp(v, -600), ldexp(x, -600))
    } else {
        (v, x)
    }
}

/// For `v < 0` the terms of the series fall and then rise again at `k = n + 1`, `n = round(-v)`,
/// where the factor `v + n` (the distance `δ` to the pole) enters the denominator: that term is
/// `x^(n+1) / (δ n! (n+1)!)`. Returns the number of terms that must be passed and the logarithm of a
/// bound of what follows from there (`-inf` for `v > 0`).
fn pole_terms<T: Real>(v: T, x: T) -> (f64, f64) {
    if v > T::zero() {
        return (0.0, f64::NEG_INFINITY);
    }
    let n = (-v.approx_f64()).round();
    let delta = (v + k(n)).abs().approx_f64();
    let xa = x.abs().approx_f64();
    let l = (n + 1.0) * xa.ln() - lgamma(n + 1.0) - lgamma(n + 2.0) - delta.ln() + xa / (n + 2.0);
    (n, l)
}

/// `Σ x^k / ((v)_k k!)` (DLMF 16.2.1) with the sum of the absolute values of its terms, or `None`
/// if the terms do not fall below `ε/4` of the sum within [`MAX_TERMS`] (or overflow).
pub(crate) fn series<T: Real>(v: T, x: T) -> Option<(T, T)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut term = one;
    let mut sum = one;
    let mut abs_sum = one;
    let (pole, pole_ln) = pole_terms(v, x);
    let ln_eps = eps.approx_f64().ln() - 2.0;
    for i in 0..MAX_TERMS {
        let kf = k::<T>(i as f64);
        let d = mul(v + kf, kf + one);
        if d == T::zero() {
            return None;
        }
        term = mul(term, div(x, d));
        if !term.is_finite() {
            return None;
        }
        sum = add(sum, term);
        abs_sum = add(abs_sum, term.abs());
        // The next ratio `|x| / ((v + i + 1)(i + 2))` below 1/2 (the terms fall at least
        // geometrically from here) and the term below `ε/4` of the sum.
        let next = mul(v + kf + one, kf + k(2.0)).abs();
        if term.abs() <= eps * sum.abs() * k(0.25)
            && x.abs() <= next * k(0.5)
            && (i as f64 >= pole || pole_ln <= ln_eps + sum.abs().approx_f64().ln())
        {
            return Some((sum, abs_sum));
        }
    }
    None
}

/// The Bessel relation for `x < 0` (finite) and a `v` that is not a pole, see the module header:
/// `Γ(v) t^(1-v) J_(v-1)(2t)`, the prefactor as a scaled number from the logarithms.
pub(crate) fn bessel_relation<T: Real>(v: T, x: T) -> T {
    let one = T::one();
    let t = sqrt(-x);
    let j = jv(v - one, t + t);
    if !j.is_finite() {
        // Declared limit: `J` overflows (a negative order below about -170).
        return T::nan();
    }
    // `|Γ(v)| t^(1-v)` as `e^l` (neither factor alone is in range for `v > 171.6` or
    // `v < -170.6`), and the sign of `Γ(v)`.
    let l = add(lgamma(v), mul(one - v, ln(t)));
    exp_sc(l).scale(j * gammasgn(v)).value()
}

/// `v > 100` (`ν = v - 1 >= 99`): `0F1 = Γ(ν+1) t^(-ν) J_ν(2t)` with the exponents combined, see
/// the module header. `x < 0` is finite.
pub(crate) fn large_order<T: Real>(v: T, x: T) -> T {
    let one = T::one();
    let nu = v - one;
    let t = sqrt(-x);
    let z = t + t;
    let stirling = stirling_tail(nu);
    if z < nu {
        // `s^2 = 1 - X^2 = (ν - z)/ν (ν + z)/ν`, `X = z/ν` (no overflow of `ν^2`).
        let s = sqrt(mul(div(nu - z, nu), div(nu + z, nu)));
        if let Some(amp) = debye_j_amplitude(div(one, s), nu) {
            let xx = div(z, nu);
            let w = div(mul(xx, xx), one + s);
            let g = -w - log1p(-w / k(2.0));
            let e = add(mul(nu, g), stirling);
            return exp_sc(e).scale(div(amp, sqrt(s))).value();
        }
    }
    let j = jv(nu, z);
    if !j.is_finite() {
        return T::nan();
    }
    let e = add(mul(nu, div(nu, t).ln() - one), stirling);
    exp_sc(e).scale(mul(c::<T>(SQRT_2PI) * sqrt(nu), j)).value()
}

/// The sum of the absolute values of the terms of the series may exceed the sum at most by this
/// factor (the series then loses at most `6.5 C` units of `ε`, about 9 bits).
const CANCELLATION_LIMIT: f64 = 64.0;

/// The series where it is run and accepted (see the module header), for `x < 0`: run for
/// `|x| <= 2 (|v| + 1)` (its terms fall like `2^k / k!`) and, for `v < 0`, where the terms of one
/// sign (`x < 0`, `v + k < 0`) dominate, `4 |x| <= (|v| + 1)^2`; accepted where its cancellation
/// `C` (the sum of the absolute values of the terms over the sum) is at most
/// [`CANCELLATION_LIMIT`], or `|v| <= 1` (where the other methods multiply the error of
/// `J_(v-1)` by `Γ(v) ~ 1/v` and the series is the better).
pub(crate) fn series_value<T: Real>(v: T, x: T) -> Option<T> {
    let (xa, va) = (x.abs().approx_f64(), v.abs().approx_f64());
    let attempt = xa <= 2.0 * (va + 1.0) || (v < T::zero() && 4.0 * xa <= (va + 1.0) * (va + 1.0));
    if !attempt {
        return None;
    }
    let (sum, abs_sum) = series(v, x)?;
    (va <= 1.0 || (abs_sum / sum.abs()).approx_f64() <= CANCELLATION_LIMIT).then_some(sum)
}

/// `0F1(; v; x)` for real `x`.
pub(crate) fn hyp0f1<T: Real>(v: T, x: T) -> T {
    if v.is_nan() || x.is_nan() || is_pole(v) {
        return T::nan();
    }
    if x == T::zero() {
        return T::one();
    }
    if x.is_infinite() {
        return T::nan();
    }
    if v.is_infinite() {
        return T::one();
    }
    let (v, x) = scale_huge(v, x);
    if x > T::zero() {
        return positive_x(v, x);
    }
    if let Some(f) = series_value(v, x) {
        return f;
    }
    if v > k(LARGE_ORDER) {
        return large_order(v, x);
    }
    bessel_relation(v, x)
}

// ---------------------------------------------------------------------------
// x > 0
// ---------------------------------------------------------------------------

/// Binary exponent taken out of the positive series, so that a sum next to the largest double is
/// formed without an overflow of the double-double operations.
const SEED: i64 = -200;

/// [`series`] with every term scaled by `2^SEED`: the sum and its cancellation. `None` where a
/// term overflows `2^(1024 - SEED)` or the terms do not fall within [`MAX_TERMS`].
fn series_sc<T: Real>(v: T, x: T) -> Option<(Sc<T>, f64)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut term = k::<T>(2.0_f64.powi(SEED as i32));
    let mut sum = term;
    let mut abs_sum = term;
    let (pole, pole_ln) = pole_terms(v, x);
    let ln_eps = eps.approx_f64().ln() - 2.0;
    for i in 0..MAX_TERMS {
        let kf = k::<T>(i as f64);
        let d = mul(v + kf, kf + one);
        if d == T::zero() {
            return None;
        }
        term = mul(term, div(x, d));
        if !term.is_finite() {
            return None;
        }
        sum = add(sum, term);
        abs_sum = add(abs_sum, term.abs());
        let next = mul(v + kf + one, kf + k(2.0)).abs();
        if term.abs() <= eps * sum.abs() * k(0.25)
            && x.abs() <= next * k(0.5)
            && (i as f64 >= pole
                || pole_ln
                    <= ln_eps + sum.abs().approx_f64().ln() - SEED as f64 * core::f64::consts::LN_2)
        {
            if !sum.is_finite() {
                return None;
            }
            let cancellation = (abs_sum / sum.abs()).approx_f64();
            return Some((Sc { m: sum, e: -SEED }.norm(), cancellation));
        }
    }
    None
}

/// `x > 0`, finite `v` that is not a pole (see the module header).
fn positive_x<T: Real>(v: T, x: T) -> T {
    if v > T::zero() {
        return series_sc(v, x).map_or(T::infinity(), |(s, _)| s.value());
    }
    let accepted =
        |&(_, cancellation): &(Sc<T>, f64)| v >= -T::one() || cancellation <= CANCELLATION_LIMIT;
    if let Some((s, _)) = series_sc(v, x).filter(accepted) {
        return s.value();
    }
    let mu = T::one() - v;
    let (a, b) = k_and_i_parts(v, mu, x);
    a.add(b).value()
}

/// `2 t^μ K_μ(2t) / Γ(μ)` and `Γ(v) t^μ I_μ(2t)` (`Γ(v) = π / (sin(πv) Γ(μ))`, 5.5.3), `μ = 1 - v > 1`.
fn k_and_i_parts<T: Real>(v: T, mu: T, x: T) -> (Sc<T>, Sc<T>) {
    let one = T::one();
    let two = k::<T>(2.0);
    let t = sqrt(x);
    let s = sinpi(v);
    if mu > k(LARGE_ORDER) {
        // Debye's expansions (`U_k(-p) = (-1)^k U_k(p)`) with `X = 2t/μ`, `r = sqrt(1 + X^2)`.
        let xx = div(t + t, mu);
        let r = sqrt(one + mul(xx, xx));
        let p = div(one, r);
        if let (Some(ai), Some(ak)) = (debye_j_amplitude(p, mu), debye_j_amplitude(p, -mu)) {
            let w = div(mul(xx, xx), one + r);
            let g = w - log1p(w / two);
            let st = stirling_tail(mu);
            let rs = sqrt(r);
            let a = exp_sc(-add(mul(mu, g), st)).scale(div(ak, rs));
            let l = mul(two * mu, ln(div(t, mu)) + one);
            let b = exp_sc(add(l, mul(mu, g)) - st).scale(div(ai, mul(two * s, rs)));
            return (a, b);
        }
    }
    let l = add(mul(mu, ln(x)), -add(lgamma(mu), lgamma(mu + one)));
    let b = match series_sc(mu + one, x) {
        Some((f, _)) => exp_sc(l).mul(f).scale(div(c::<T>(PI_DD), s)),
        None => Sc {
            m: if s > T::zero() {
                T::infinity()
            } else {
                T::neg_infinity()
            },
            e: 0,
        },
    };
    (k_part(mu, x, t), b)
}

/// `A_μ = 2 t^μ K_μ(2t) / Γ(μ)`, `μ > 1`, from `A_(μ+1) = A_μ + x / (μ (μ - 1)) A_(μ-1)` (10.29.1),
/// whose terms are positive, started from `K_f`, `K_(f+1)`, `f` the fraction of `μ`, by 13.6.10.
fn k_part<T: Real>(mu: T, x: T, t: T) -> Sc<T> {
    let one = T::one();
    let f = mu - mu.floor();
    let n = mu.floor().approx_f64() as i64;
    // `2 t^ν K_ν(2t) / Γ(ν + shift)`, without the common `e^(-2t)`.
    let start = |nu: T, rg: T| {
        let half = k::<T>(0.5);
        let z4 = k::<T>(4.0) * t;
        let u = hyperu(nu + half, nu + nu + one, z4);
        exp_sc(mul(nu, ln(k::<T>(4.0) * x))).scale(mul(mul(c::<T>(TWO_SQRT_PI), u), rg))
    };
    // `A_f / f` and `A_(f+1)`.
    let rg = rgamma(one + f);
    let (d, a1) = (start(f, rg), start(one + f, rg));
    let ex = exp_sc(-(t + t));
    if n == 1 {
        return a1.mul(ex);
    }
    let mut prev = a1;
    let mut cur = a1.add(d.scale(div(x, one + f)));
    for j in 2..n {
        let m = f + k(j as f64);
        let next = cur.add(prev.scale(div(x, mul(m, m - one))));
        prev = cur;
        cur = next;
    }
    cur.mul(ex)
}
