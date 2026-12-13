//! `besselpoly(a, λ, ν) = ∫_0^1 t^λ J_ν(2 a t) dt` for `f64`.
//!
//! Ported from xsf (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`,
//! BSD-3-Clause, see `LICENSE-BSD-3-Clause-xsf`): the public wrapper
//! `besselpoly` and `detail::besselpoly_neumann` of `include/xsf/cpu/bessel.h`
//! (the Neumann series added by xsf #485 for gh-452), and the power series
//! `cephes::besselpoly` of `include/xsf/cephes/besselpoly.h` (written by the
//! SciPy developers; not part of the original Cephes library).
//!
//! Deviations from upstream: `cephes::jv` is the crate's real-order [`jv`]
//! (an independent DLMF implementation; there is one `jv` in the crate), and
//! `cephes::Gamma` is the crate's Cephes port [`gamma`]. `specfun::msta2` is
//! the port in [`super::specfun_msta`].
//!
//! [`jv`]: crate::generic::bessel_jv::jv
//! [`gamma`]: super::gamma::gamma

use super::gamma::gamma;
use super::specfun_msta::msta2;
use crate::generic::bessel_jv::jv;
use crate::generic::besselpoly::{self as generic, checked_loss};

/// Upstream's stopping threshold of the power series (`besselpoly_EPS`).
const SERIES_EPS: f64 = 1.0e-17;
/// The `mp` argument of `msta2` (upstream: 15; see [`neumann`]).
const MILLER_DIGITS: i32 = 30;
/// Upstream's cap on the number of power-series terms.
const SERIES_MAX_TERMS: i32 = 1000;

/// The power series of `cephes::besselpoly`:
/// `Σ_m (-a²)^m a^ν / (m! Γ(ν + m + 1) (λ + ν + 2m + 1))`.
pub(crate) fn series(a: f64, lambda: f64, mut nu: f64) -> f64 {
    // Special handling for a = 0.0.
    if a == 0.0 {
        return if nu == 0.0 { 1.0 / (lambda + 1.0) } else { 0.0 };
    }
    // Special handling for negative and integer nu.
    let mut factor = 0;
    if nu < 0.0 && nu.floor() == nu {
        nu = -nu;
        factor = (nu as i32) % 2;
    }
    let mut sm = (nu * a.ln()).exp() / (gamma(nu + 1.0) * (lambda + nu + 1.0));
    let mut sum = 0.0;
    let mut m = 0;
    loop {
        sum += sm;
        let sol = sm;
        let mf = f64::from(m);
        sm *= -a * a * (lambda + nu + 1.0 + 2.0 * mf)
            / ((nu + mf + 1.0) * (mf + 1.0) * (lambda + nu + 1.0 + 2.0 * mf + 2.0));
        m += 1;
        let relerr = ((sm - sol) / sm).abs();
        // `do { } while (relerr > EPS && m < 1000)`: a NaN `relerr` stops.
        if !(relerr > SERIES_EPS && m < SERIES_MAX_TERMS) {
            break;
        }
    }
    if factor == 0 {
        sum
    } else {
        -sum
    }
}

/// `∫_0^1 t^λ J_ν(2at) dt` as the Neumann series DLMF 10.22.10 with `x = 2a`
/// (`detail::besselpoly_neumann`): Miller's backward recurrence of
/// `J_{ν+1+2k}(2a)`, normalized with `J_{ν+1}(2a)` and `J_{ν+2}(2a)`.
fn neumann(a: f64, lambda: f64, nu: f64) -> f64 {
    let b = 2.0 * a;
    let c0 = (lambda + nu + 1.0) / 2.0;
    let c1 = c0 - lambda;
    // J_mu(b) and J_(mu+1)(b) up to a common factor.
    let (mut f, mut g, mut sum) = (1.0, 0.0, 0.0);
    // `int k = (msta2(...) - nu) / 2`: the C conversion truncates towards zero.
    // Deviation from upstream: `mp = 30` instead of 15. Where `J_(ν+1)(2a)` is
    // recessive (`ν` above about `2a`), msta2 starts `mp/2` digits below
    // `J_(ν+1)`, and the truncation error of the recurrence is about
    // `10^(-mp/2)` relative (upstream: up to 1.5e4 ulp at `ν ≈ 1.45 · 2a`).
    let start = msta2(b, (nu + 1.0).ceil() as i32, MILLER_DIGITS);
    let mut k = ((f64::from(start) - nu) / 2.0) as i32;
    while k >= 0 {
        let mu = nu + 1.0 + 2.0 * f64::from(k);
        // J_(mu+j-1) = 2(mu+j)/b J_(mu+j) - J_(mu+j+1).
        for j in [2.0, 1.0] {
            let t = f;
            f = 2.0 * (mu + j) / b * f - g;
            g = t;
        }
        let kf = f64::from(k);
        sum = mu * f + (c1 + kf) / (c0 + kf + 1.0) * sum;
        k -= 1;
    }
    sum * (jv(nu + 1.0, b) * f + jv(nu + 2.0, b) * g) / (f * f + g * g) / b / c0
}

/// `besselpoly(a, λ, ν)`, xsf's public real path.
pub(crate) fn besselpoly(a: f64, lambda: f64, nu: f64) -> f64 {
    // J_(-n) = (-1)^n J_n.
    let n = if nu < 0.0 && nu.floor() == nu {
        -nu
    } else {
        nu
    };
    // Special values and poles: `generic::besselpoly`, whose conventions are
    // upstream's except at `a = +∞` (NaN; upstream: the power series, which
    // gives NaN or, for some `λ` and `ν`, `±∞`).
    if !(a > 0.0 && a.is_finite() && lambda.is_finite() && nu.is_finite())
        || generic::is_pole(lambda, n)
    {
        return generic::besselpoly(a, lambda, nu);
    }
    // The Neumann series where the power series cancels badly and where the
    // Neumann series is accurate (upstream's conditions).
    if (1.5..500.0).contains(&a) && n > -1.0 && n < a * a - 1.0 && lambda >= -1.0 {
        let s = neumann(a, lambda, n);
        return if n != nu && n % 2.0 == 1.0 { -s } else { s };
    }
    // Deviations from upstream: where the power series cancels beyond
    // [`checked_loss`], and where its first term `a^ν / Γ(ν + 1)` overflows
    // or underflows in its factors (`ν + 1 > 171`, where upstream returns 0 or
    // NaN for representable values), the checked candidates of
    // `generic::besselpoly` (in binary64), or NaN.
    // xsf's first term `a^n / (Γ(n + 1) (λ + n + 1))` is 0 once the denominator overflows
    // (from n = 170 at λ = 1): the adaptive algorithms there, as where the series cancels.
    let denominator = gamma(n + 1.0) * (lambda + n + 1.0);
    let loss = generic::series(a, lambda, n).1;
    if !denominator.is_finite() || loss.is_nan() || loss > checked_loss::<f64>() {
        return generic::besselpoly(a, lambda, nu);
    }
    series(a, lambda, nu)
}
