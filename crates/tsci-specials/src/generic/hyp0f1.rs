//! The Bessel-type hypergeometric function `0F1(; v; x)` for real `x <= 0`, written for the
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
//! `x > 0` (the modified Bessel function `I_(v-1)`, DLMF 10.16.9 with `-z^2/4` replaced by `z^2/4`)
//! is not provided: it needs the real-order `I_v` of issue #13 and returns NaN.
//!
//! **Declared limit** (NaN): `J_(v-1)(2t)` overflows (a negative order below about `-170`).
//! Where `J` is small because `2t` is at one of its zeros, the value is small as well (absolute
//! accuracy, the `scale` of the tests); `J` cannot underflow outside the Debye range for
//! `v <= 100` (there `J_(v-1)(2t)` exceeds `1e-100`, the Debye exponent `ν g` being above `-100`).

use super::bessel::debye_j_amplitude;
use super::bessel_jv::jv;
use super::elementary::log1p;
use super::gamma::{gammasgn, lgamma, stirling_tail};
use super::hyp2f1::exp_sc;
use super::tables::SQRT_2PI;
use super::{add, div, ln, mul, sqrt};
use crate::real::{c, k, Real};

/// From this `v` on (exclusive) the large-order evaluation ([`large_order`]) is used.
pub(crate) const LARGE_ORDER: f64 = 100.0;

/// Terms of the series before it is given up.
const MAX_TERMS: usize = 4096;

/// `v` is a pole of `0F1(; v; x)` (`v = 0, -1, -2, ...`, also `-inf`).
pub(crate) fn is_pole<T: Real>(v: T) -> bool {
    v <= T::zero() && (v == v.floor() || v == T::neg_infinity())
}

/// `Σ x^k / ((v)_k k!)` (DLMF 16.2.1) with the sum of the absolute values of its terms, or `None`
/// if the terms do not fall below `ε/4` of the sum within [`MAX_TERMS`] (or overflow).
pub(crate) fn series<T: Real>(v: T, x: T) -> Option<(T, T)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut term = one;
    let mut sum = one;
    let mut abs_sum = one;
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
        if term.abs() <= eps * sum.abs() * k(0.25) && x.abs() <= next * k(0.5) {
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

/// `0F1(; v; x)` for real `x`; NaN for `x > 0` (needs the real-order `I_v`, issue #13).
pub(crate) fn hyp0f1<T: Real>(v: T, x: T) -> T {
    if v.is_nan() || x.is_nan() || is_pole(v) {
        return T::nan();
    }
    if x == T::zero() {
        return T::one();
    }
    if x > T::zero() {
        // BLOCKED(#13): needs real-order I_v
        return T::nan();
    }
    if x.is_infinite() {
        return T::nan();
    }
    if v.is_infinite() {
        return T::one();
    }
    if let Some(f) = series_value(v, x) {
        return f;
    }
    if v > k(LARGE_ORDER) {
        return large_order(v, x);
    }
    bessel_relation(v, x)
}
