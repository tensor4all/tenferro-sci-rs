//! Complex Γ, log Γ (principal branch), 1/Γ and ψ (digamma), precision-adaptive.
//!
//! Written independently from the NIST Digital Library of Mathematical Functions
//! (DLMF 5.5.1, 5.5.2, 5.5.3, 5.5.4, 5.7.1, 5.7.3, 5.11.1, 5.11.2, 5.15.1) and
//! Hare, "Computing the Principal Branch of log-Gamma", Journal of Algorithms
//! (1997), Propositions 2.2 and 3.1. Series truncate at `Float::epsilon()` of
//! the scalar type `T` using the crate's double-double constant tables
//! (`generic::tables`), so the same code serves `f64` and `xprec::Df64`.
//! Special-value conventions (poles, non-finite inputs, signed zeros) follow
//! SciPy's xsf so that both strategies return the same non-finite values.

use num_complex::Complex;

use super::helpers::{
    cabs, cadd, ccotpi, cexp, cis_finite, cis_nan, cln, cmul, cnan, crecip, cscale, csinpi, csqr,
    csub, from_c64, reflection_loggamma_phase, to_c64,
};
use crate::generic::tables::{
    DIGAMMA_ASY, DIGAMMA_NEGROOT, DIGAMMA_NEGROOT_VAL, DIGAMMA_NEG_TAYLOR, DIGAMMA_POSROOT,
    DIGAMMA_POSROOT_VAL, DIGAMMA_POS_TAYLOR, EULER_GAMMA, LN_PI, LN_SQRT_2PI, STIRLING, ZETA_M1,
};
use crate::generic::{add, div, ldexp, mul};
use crate::real::{c, k, Real};

/// Threshold for Stirling's asymptotic series of `loggamma`: for `Re(z) >= 22`
/// or `|Im(z)| >= 22`, the 30-term Stirling series reaches `< 2.4e-39` relative
/// error (far below `Df64`'s `2^-106 ≈ 1.2e-32`).
const LOGGAMMA_STIRLING_MIN: f64 = 22.0;

/// Radius around `z = 1` where the Maclaurin series (DLMF 5.7.3) is used for
/// `loggamma`. At `|w| = 0.40`, term 80 is `0.40^80 / 80 ≈ 1.8e-34 << 2^-106`.
const LOGGAMMA_TAYLOR1_RADIUS: f64 = 0.40;

/// Radius around `z = 2` where the Maclaurin series (DLMF 5.7.3) is used for
/// `loggamma`. Because `ζ(k) - 1 ~ 2^-k`, the series converges for `|w| < 2`,
/// and at `|w| = 0.80`, term 80 is `(0.80/2)^80 / 80 ≈ 1.8e-34 << 2^-106`.
/// The discs `|z - 1| < 0.40` and `|z - 2| < 0.80` overlap across `(1.20, 1.40)`
/// and cover the low-magnitude strip `[1.30, 1.70] × [-0.35, 0.35]` where
/// backward recurrence to `Re(z) >= 22` would otherwise cancel.
const LOGGAMMA_TAYLOR2_RADIUS: f64 = 0.80;

/// Threshold for the asymptotic series of `digamma` in the right half-plane:
/// for `Re(z) >= 0` and `|z| >= 22`, the 30-term `DIGAMMA_ASY` series reaches
/// `< 1.7e-35` relative error.
const DIGAMMA_ASY_MIN: f64 = 22.0;

/// Radii of the precomputed Taylor series about the first positive and first
/// negative zeros of `digamma` (120 terms in `generic::tables`).
const DIGAMMA_POS_RADIUS: f64 = 0.5;
const DIGAMMA_NEG_RADIUS: f64 = 0.25;

/// True when `z` is zero or a negative integer (pole of Γ and ψ).
#[inline]
fn is_pole<T: Real>(z: Complex<T>) -> bool {
    z.im == T::zero() && z.re <= T::zero() && z.re == z.re.floor()
}

/// Evaluate `init + Σ coef[i] dz^(i+1)` for complex `dz` until a term drops
/// below `eps * |sum|`.
fn complex_power_series<T: Real>(coef: &[(f64, f64)], dz: Complex<T>, init: T) -> Complex<T> {
    let eps = T::epsilon();
    let mut sum = Complex::new(init, T::zero());
    let mut zn = dz;
    for &cf in coef {
        let term = cscale(zn, c::<T>(cf));
        sum = cadd(sum, term);
        if cabs(term) <= mul(eps, cabs(sum)) {
            break;
        }
        zn = cmul(zn, dz);
    }
    sum
}

/// Stirling's asymptotic series for `loggamma(z)` (DLMF 5.11.1), valid for
/// `Re(z) >= 22` or `|Im(z)| >= 22`.
fn loggamma_stirling<T: Real>(z: Complex<T>) -> Complex<T> {
    let eps = T::epsilon();
    let half = k::<T>(0.5);
    let rz = crecip(z);
    let rzz = cmul(rz, rz);
    let logz = cln(z);

    // (z - 1/2) ln(z) - z written as:
    //   Re = x (ln|z| - 1) - (1/2) ln|z| - y arg(z)
    //   Im = y (ln|z| - 1) + (x - 1/2) arg(z)
    // When x > 0 and |y| <= 2^-120 x, arg(z) = y/x to > 200 bits and
    // x arg(z) cancels -y analytically, avoiding underflow of arg(z) and
    // subnormal low words: Im = y (ln(x) - 1/(2x)).
    let logz_re_m1 = logz.re - T::one();
    let zmax = z.re.abs().approx_f64().max(z.im.abs().approx_f64());
    let (w_re, w_im) = if zmax > 2.0_f64.powi(900) {
        // Rescale z by 2^-600 to prevent spurious inf - inf = NaN in
        // (z - 1/2) ln(z) - z when |z| is near f64::MAX (e.g. -9e307 + 9e307 i).
        let xr = ldexp(z.re, -600);
        let xi = ldexp(z.im, -600);
        let half_s = ldexp(half, -600);
        let re_s = add(
            add(mul(xr, logz_re_m1), -mul(half_s, logz.re)),
            -mul(xi, logz.im),
        );
        let im_s = if z.re > T::zero()
            && z.im.abs().approx_f64() <= 2.0_f64.powi(-120) * z.re.approx_f64()
        {
            mul(xi, add(logz.re, -div(half, z.re)))
        } else {
            add(mul(xi, logz_re_m1), mul(add(xr, -half_s), logz.im))
        };
        (ldexp(re_s, 600), ldexp(im_s, 600))
    } else {
        let re = add(
            add(mul(z.re, logz_re_m1), -mul(half, logz.re)),
            -mul(z.im, logz.im),
        );
        let im = if z.re > T::zero()
            && z.im.abs().approx_f64() <= 2.0_f64.powi(-120) * z.re.approx_f64()
        {
            mul(z.im, add(logz.re, -div(half, z.re)))
        } else {
            add(mul(z.im, logz_re_m1), mul(add(z.re, -half), logz.im))
        };
        (re, im)
    };

    let mut p = rz;
    let mut tail = Complex::new(T::zero(), T::zero());
    for &cf in &STIRLING {
        let term = cscale(p, c::<T>(cf));
        tail = cadd(tail, term);
        if cabs(term) <= mul(eps, cabs(tail)) {
            break;
        }
        p = cmul(p, rzz);
    }

    let lead = Complex::new(add(w_re, c::<T>(LN_SQRT_2PI)), w_im);
    cadd(lead, tail)
}

/// Maclaurin series for `ln Γ(1 + w)` with `|w| < 0.40` (`LOGGAMMA_TAYLOR1_RADIUS`,
/// DLMF 5.7.3): `-γ w + Σ_{k>=2} (-1)^k ζ(k) w^k / k`, using `ζ(k) = 1 + (ζ(k) - 1)`.
fn loggamma_taylor1<T: Real>(w: Complex<T>) -> Complex<T> {
    if w.re == T::zero() && w.im == T::zero() {
        return Complex::new(T::zero(), T::zero().copysign(w.im));
    }
    let eps = T::epsilon();
    let mut sum = cscale(w, -c::<T>(EULER_GAMMA));
    let mw = Complex::new(-w.re, -w.im);
    let mut wk = mw;
    for (i, &cf) in ZETA_M1.iter().enumerate() {
        wk = cmul(wk, mw); // (-w)^k for k = i + 2
        let zeta_k = T::one() + c::<T>(cf);
        let term = cscale(wk, div(zeta_k, k::<T>((i + 2) as f64)));
        sum = cadd(sum, term);
        if cabs(term) <= mul(eps, cabs(sum)) {
            break;
        }
    }
    sum
}

/// Maclaurin series for `ln Γ(2 + w)` with `|w| < 0.80` (`LOGGAMMA_TAYLOR2_RADIUS`,
/// DLMF 5.7.3): `(1 - γ) w + Σ_{k>=2} (-1)^k (ζ(k) - 1) w^k / k`.
fn loggamma_taylor2<T: Real>(w: Complex<T>) -> Complex<T> {
    if w.re == T::zero() && w.im == T::zero() {
        return Complex::new(T::zero(), T::zero().copysign(w.im));
    }
    let eps = T::epsilon();
    let mut sum = cscale(w, T::one() - c::<T>(EULER_GAMMA));
    let mw = Complex::new(-w.re, -w.im);
    let mut wk = mw;
    for (i, &cf) in ZETA_M1.iter().enumerate() {
        wk = cmul(wk, mw); // (-w)^k for k = i + 2
        let term = cscale(wk, div(c::<T>(cf), k::<T>((i + 2) as f64)));
        sum = cadd(sum, term);
        if cabs(term) <= mul(eps, cabs(sum)) {
            break;
        }
    }
    sum
}

/// Backward recurrence onto `Re(z) >= limit` for `Im(z) >= 0`
/// (Hare 1997, Proposition 2.2). Near the real axis (`|Im(z)| <= 4`),
/// `|arg(z)| <= atan(4/16) ≈ 0.245` so Stirling's 30th term at `Re(z) >= 16`
/// is `< 9e-41 << 2^-106`, reducing intermediate cancellation vs shifting to 22.
fn loggamma_recurrence<T: Real>(mut z: Complex<T>) -> Complex<T> {
    let mut signflips: i32 = 0;
    let mut sb = false;
    let mut shiftprod = z;
    let limit = if z.im.abs() <= k(4.0) {
        k::<T>(16.0)
    } else {
        k::<T>(LOGGAMMA_STIRLING_MIN)
    };

    z.re = z.re + T::one();
    while z.re < limit {
        shiftprod = cmul(shiftprod, z);
        let nsb = shiftprod.im.is_sign_negative();
        if nsb && !sb {
            signflips += 1;
        }
        sb = nsb;
        z.re = z.re + T::one();
    }
    let two_pi = T::PI() + T::PI();
    let branch = Complex::new(T::zero(), mul(k::<T>(f64::from(signflips)), two_pi));
    csub(csub(loggamma_stirling(z), cln(shiftprod)), branch)
}

/// Principal branch of complex `log(Gamma(z))`.
pub(crate) fn loggamma<T: Real>(z: Complex<T>) -> Complex<T> {
    if cis_nan(z) || is_pole(z) {
        return cnan();
    }
    if !cis_finite(z) {
        return from_c64(crate::xsf::complex_gamma::loggamma_complex(to_c64(z)));
    }
    if z.re >= k(LOGGAMMA_STIRLING_MIN) || z.im.abs() >= k(LOGGAMMA_STIRLING_MIN) {
        return loggamma_stirling(z);
    }
    let wm1 = Complex::new(z.re - T::one(), z.im);
    if cabs(wm1) < k(LOGGAMMA_TAYLOR1_RADIUS) {
        return loggamma_taylor1(wm1);
    }
    let wm2 = Complex::new(z.re - k(2.0), z.im);
    if cabs(wm2) < k(LOGGAMMA_TAYLOR2_RADIUS) {
        return loggamma_taylor2(wm2);
    }
    if z.re < k(0.1) {
        // Reflection formula on the principal branch (Hare 1997, Prop. 3.1).
        let phase = reflection_loggamma_phase(z);
        let one_minus_z = Complex::new(T::one() - z.re, -z.im);
        return csub(
            csub(Complex::new(c::<T>(LN_PI), phase), cln(csinpi(z))),
            loggamma(one_minus_z),
        );
    }
    if !z.im.is_sign_negative() {
        return loggamma_recurrence(z);
    }
    loggamma_recurrence(z.conj()).conj()
}

/// Complex `Gamma(z)`.
pub(crate) fn gamma<T: Real>(z: Complex<T>) -> Complex<T> {
    if !cis_finite(z) || is_pole(z) {
        return cnan();
    }
    if z.im == T::zero() {
        return Complex::new(crate::generic::gamma::gamma(z.re), T::zero().copysign(z.im));
    }
    if cabs(z) < k(1e-20) {
        // DLMF 5.7.1: Γ(z) = 1/z - γ + O(z), relative truncation error < 1e-40.
        return csub(crecip(z), Complex::new(c::<T>(EULER_GAMMA), T::zero()));
    }
    let lg = loggamma(z);
    if lg.re.approx_f64() < -800.0 {
        return Complex::new(T::zero(), T::zero().copysign(z.im));
    }
    let log_max = f64::MAX.ln();
    let sqrt_max = f64::MAX.sqrt();
    if lg.re.approx_f64() > log_max
        && z.re.approx_f64() > sqrt_max
        && z.im.abs().approx_f64() > sqrt_max
    {
        return Complex::new(T::neg_infinity(), T::infinity().copysign(z.im));
    }
    if lg.re.approx_f64() > 800.0 && !lg.im.is_finite() {
        return Complex::new(T::infinity(), T::infinity().copysign(lg.im));
    }
    cexp(lg)
}

/// Complex `1 / Gamma(z)` (entire; zero at non-positive integers).
pub(crate) fn rgamma<T: Real>(z: Complex<T>) -> Complex<T> {
    if !cis_finite(z) {
        return cnan();
    }
    if is_pole(z) {
        return Complex::new(T::zero(), T::zero());
    }
    if z.im == T::zero() {
        return Complex::new(
            crate::generic::gamma::rgamma(z.re),
            T::zero().copysign(z.im),
        );
    }
    if cabs(z) < k(1e-20) {
        // DLMF 5.7.1: 1/Γ(z) = z + γ z^2 + O(z^3), relative truncation error < 1e-40.
        return cadd(z, cscale(csqr(z), c::<T>(EULER_GAMMA)));
    }
    let lg = loggamma(z);
    if lg.re.approx_f64() > 800.0 {
        return Complex::new(T::zero(), T::zero().copysign(z.im));
    }
    if lg.re.approx_f64() < -800.0 && !lg.im.is_finite() {
        // |1/Γ(z)| = exp(-Re(loggamma(z))) overflows unambiguously while the
        // phase Im(loggamma(z)) overflowed beyond f64::MAX. Return an infinite
        // result rather than NaN.
        return Complex::new(T::infinity(), T::infinity().copysign(-lg.im));
    }
    cexp(Complex::new(-lg.re, -lg.im))
}

/// Asymptotic series for `ψ(z)` in the right half-plane `Re(z) >= 0`, `|z| >= 22`
/// (DLMF 5.11.2): `ln(z) - 1/(2z) - Σ B_{2k} / (2k z^{2k})`.
fn digamma_asy<T: Real>(z: Complex<T>) -> Complex<T> {
    let eps = T::epsilon();
    let inv_z = crecip(z);
    let rzz = cmul(inv_z, inv_z);
    let mut sum = csub(cln(z), cscale(inv_z, k::<T>(0.5)));
    let mut p = rzz;
    for &cf in &DIGAMMA_ASY {
        let term = cscale(p, c::<T>(cf));
        sum = csub(sum, term);
        if cabs(term) <= mul(eps, cabs(sum)) {
            break;
        }
        p = cmul(p, rzz);
    }
    sum
}

/// Complex `ψ(z) = Γ'(z)/Γ(z)` (digamma).
pub(crate) fn digamma<T: Real>(mut z: Complex<T>) -> Complex<T> {
    if !cis_finite(z) {
        if z.re.is_nan() || !z.im.is_finite() || z.re <= T::zero() {
            return cnan();
        }
        return Complex::new(T::infinity(), T::zero());
    }
    if is_pole(z) {
        return cnan();
    }
    if z.im == T::zero() {
        return Complex::new(
            crate::generic::digamma::digamma(z.re),
            T::zero().copysign(z.im),
        );
    }

    let neg = c::<T>(DIGAMMA_NEGROOT);
    let dneg = Complex::new(z.re - neg, z.im);
    if cabs(dneg) < k(DIGAMMA_NEG_RADIUS) {
        return complex_power_series(&DIGAMMA_NEG_TAYLOR, dneg, c::<T>(DIGAMMA_NEGROOT_VAL));
    }

    let mut res = Complex::new(T::zero(), T::zero());
    if z.re < T::zero() {
        // Reflection formula (DLMF 5.5.4): ψ(z) = ψ(1 - z) - π cot(π z).
        // Moves every left-half-plane input to Re(1 - z) > 1.
        res = cscale(ccotpi(z), -T::PI());
        z = Complex::new(T::one() - z.re, -z.im);
    }

    if cabs(z) < k(0.5) {
        res = csub(res, crecip(z));
        z.re = z.re + T::one();
    }

    let pos = c::<T>(DIGAMMA_POSROOT);
    let dpos = Complex::new(z.re - pos, z.im);
    if cabs(dpos) < k(DIGAMMA_POS_RADIUS) {
        return cadd(
            res,
            complex_power_series(&DIGAMMA_POS_TAYLOR, dpos, c::<T>(DIGAMMA_POSROOT_VAL)),
        );
    }

    let asy_min = k::<T>(DIGAMMA_ASY_MIN);
    if cabs(z) >= asy_min {
        return cadd(res, digamma_asy(z));
    }

    let mut acc = Complex::new(T::zero(), T::zero());
    while cabs(z) < asy_min {
        acc = cadd(acc, crecip(z));
        z.re = z.re + T::one();
    }
    cadd(res, csub(digamma_asy(z), acc))
}
