//! Shared crate-private complex arithmetic and elementary helpers for
//! `Complex<T>` where `T: Real` (`f64` and, with `xprec`, `xprec::Df64`).
//!
//! Written independently from standard complex analysis and DLMF chapter 4
//! identities, avoiding intermediate overflow/underflow and the `xprec 0.2.3`
//! double-double pitfalls (infinite/overflowing operands yielding NaN,
//! subnormal low words below `2^-900`, `ln` failing above `2^1023`, `sin`/`cos`
//! failing on large or non-finite arguments).

#![allow(dead_code)]

use num_complex::Complex;

use crate::generic::elementary::{cospi as real_cospi, log1p as real_log1p, sinpi as real_sinpi};
use crate::generic::reduce::reduce_2pi;
use crate::generic::{add, div, ldexp, ln as real_ln, mul};
use crate::real::{k, Real, Strategy};

/// Convert `Complex<T>` to `Complex<f64>` by rounding each component.
#[inline]
pub(crate) fn to_c64<T: Real>(z: Complex<T>) -> Complex<f64> {
    Complex::new(z.re.approx_f64(), z.im.approx_f64())
}

/// Lift `Complex<f64>` to `Complex<T>`.
#[inline]
pub(crate) fn from_c64<T: Real>(z: Complex<f64>) -> Complex<T> {
    Complex::new(T::from_dd(z.re, 0.0), T::from_dd(z.im, 0.0))
}

/// Complex `(NaN, NaN)`.
#[inline]
pub(crate) fn cnan<T: Real>() -> Complex<T> {
    Complex::new(T::nan(), T::nan())
}

/// True when both real and imaginary parts are finite.
#[inline]
pub(crate) fn cis_finite<T: Real>(z: Complex<T>) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// True when either real or imaginary part is NaN.
#[inline]
pub(crate) fn cis_nan<T: Real>(z: Complex<T>) -> bool {
    z.re.is_nan() || z.im.is_nan()
}

/// Overflow-safe complex addition `a + b` (preserves IEEE infinities in `Df64`).
#[inline]
pub(crate) fn cadd<T: Real>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(add(a.re, b.re), add(a.im, b.im))
}

/// Overflow-safe complex subtraction `a - b` (preserves IEEE infinities in `Df64`).
#[inline]
pub(crate) fn csub<T: Real>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(add(a.re, -b.re), add(a.im, -b.im))
}

/// Scale a complex number by a real scalar `s * z`, preserving IEEE infinities in `Df64`.
#[inline]
pub(crate) fn cscale<T: Real>(z: Complex<T>, s: T) -> Complex<T> {
    Complex::new(mul(z.re, s), mul(z.im, s))
}

/// Complex multiplication `a * b` that handles infinite operands and overflow
/// cleanly in `Df64` (avoiding `xprec`'s NaN error term).
#[inline]
pub(crate) fn cmul<T: Real>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    let re = add(mul(a.re, b.re), -mul(a.im, b.im));
    let im = add(mul(a.re, b.im), mul(a.im, b.re));
    Complex::new(re, im)
}

/// Complex square `z * z`.
#[inline]
pub(crate) fn csqr<T: Real>(z: Complex<T>) -> Complex<T> {
    let re = add(mul(z.re, z.re), -mul(z.im, z.im));
    let im = mul(k::<T>(2.0), mul(z.re, z.im));
    Complex::new(re, im)
}

/// Overflow- and underflow-safe complex division `a / b` using Smith's algorithm
/// with exact power-of-two rescaling for extreme magnitudes.
pub(crate) fn cdiv<T: Real>(mut a: Complex<T>, mut b: Complex<T>) -> Complex<T> {
    let br = b.re.abs().approx_f64();
    let bi = b.im.abs().approx_f64();
    let bmax = br.max(bi);
    if bmax == 0.0 || !bmax.is_finite() {
        return Complex::new(div(a.re, b.re), div(a.im, b.im));
    }
    // Rescale both numerator and denominator by the same exact power of two
    // when |b| is extreme so intermediate products never overflow or underflow
    // the double-double low word.
    let shift = if bmax > 2.0_f64.powi(500) {
        -600
    } else if bmax < 2.0_f64.powi(-500) {
        600
    } else {
        0
    };
    if shift != 0 {
        a = Complex::new(ldexp(a.re, shift), ldexp(a.im, shift));
        b = Complex::new(ldexp(b.re, shift), ldexp(b.im, shift));
    }
    if b.re.abs() >= b.im.abs() {
        let r = div(b.im, b.re);
        let denom = add(b.re, mul(b.im, r));
        let re = div(add(a.re, mul(a.im, r)), denom);
        let im = div(add(a.im, -mul(a.re, r)), denom);
        Complex::new(re, im)
    } else {
        let r = div(b.re, b.im);
        let denom = add(b.im, mul(b.re, r));
        let re = div(add(mul(a.re, r), a.im), denom);
        let im = div(add(mul(a.im, r), -a.re), denom);
        Complex::new(re, im)
    }
}

/// Overflow- and underflow-safe complex reciprocal `1 / z`.
pub(crate) fn crecip<T: Real>(mut z: Complex<T>) -> Complex<T> {
    let zr = z.re.abs().approx_f64();
    let zi = z.im.abs().approx_f64();
    let zmax = zr.max(zi);
    if !zmax.is_finite() {
        if z.re.is_infinite() || z.im.is_infinite() {
            return Complex::new(T::zero(), T::zero());
        }
        return cnan();
    }
    if zmax == 0.0 {
        return Complex::new(T::infinity(), T::nan());
    }
    let shift = if zmax > 2.0_f64.powi(500) {
        -600
    } else if zmax < 2.0_f64.powi(-500) {
        600
    } else {
        0
    };
    if shift != 0 {
        z = Complex::new(ldexp(z.re, shift), ldexp(z.im, shift));
    }
    let out = if z.re.abs() >= z.im.abs() {
        let r = div(z.im, z.re);
        let denom = add(z.re, mul(z.im, r));
        Complex::new(div(T::one(), denom), div(-r, denom))
    } else {
        let r = div(z.re, z.im);
        let denom = add(z.im, mul(z.re, r));
        Complex::new(div(r, denom), div(-T::one(), denom))
    };
    if shift != 0 {
        Complex::new(ldexp(out.re, shift), ldexp(out.im, shift))
    } else {
        out
    }
}

/// Overflow- and underflow-safe modulus `|z| = hypot(z.re, z.im)`.
pub(crate) fn cabs<T: Real>(z: Complex<T>) -> T {
    if z.re.is_infinite() || z.im.is_infinite() {
        return T::infinity();
    }
    if z.re.is_nan() || z.im.is_nan() {
        return T::nan();
    }
    if T::STRATEGY == Strategy::F64Kernels {
        return T::from_dd(z.re.approx_f64().hypot(z.im.approx_f64()), 0.0);
    }
    let a = z.re.abs();
    let b = z.im.abs();
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi == T::zero() {
        return T::zero();
    }
    let r = div(lo, hi);
    mul(hi, (T::one() + r * r).sqrt())
}

/// Principal argument `arg(z) = atan2(z.im, z.re) ∈ [-π, π]`.
///
/// Preserves signed zeros on the negative real axis (`arg(-1 ± 0i) = ±π`) and
/// rescales extreme finite magnitudes so `xprec::Df64::atan2` never overflows
/// or loses its low word.
pub(crate) fn carg<T: Real>(z: Complex<T>) -> T {
    if z.re.is_nan() || z.im.is_nan() {
        return T::nan();
    }
    if T::STRATEGY == Strategy::F64Kernels {
        return T::from_dd(z.im.approx_f64().atan2(z.re.approx_f64()), 0.0);
    }
    if z.im == T::zero() {
        let pi_or_zero = if z.re.is_sign_negative() {
            T::PI()
        } else {
            T::zero()
        };
        return pi_or_zero.copysign(z.im);
    }
    if z.re == T::zero() {
        return T::FRAC_PI_2().copysign(z.im);
    }
    if !z.re.is_finite() || !z.im.is_finite() {
        let a = z.im.approx_f64().atan2(z.re.approx_f64());
        let sgn = k::<T>(a);
        return if a == 0.0 {
            T::zero().copysign(z.im)
        } else if a.abs() > 3.0 {
            T::PI().copysign(sgn)
        } else if a.abs() > 2.0 {
            (k::<T>(3.0) * T::FRAC_PI_4()).copysign(sgn)
        } else if a.abs() > 1.0 {
            T::FRAC_PI_2().copysign(sgn)
        } else {
            T::FRAC_PI_4().copysign(sgn)
        };
    }
    let ar = z.re.abs().approx_f64();
    let ai = z.im.abs().approx_f64();
    // Guard against huge ratio |re|/|im| or |im|/|re| where xprec::Df64::atan2
    // overflows its internal quotient. When min/max <= 2^-120, atan(r) = r to
    // > 360 bits (far beyond double-double's 106 bits).
    if ai <= 2.0_f64.powi(-120) * ar {
        let ratio = div(z.im, z.re);
        return if z.re > T::zero() {
            ratio
        } else {
            add(T::PI().copysign(z.im), ratio)
        };
    }
    if ar <= 2.0_f64.powi(-120) * ai {
        let ratio = div(z.re, z.im);
        return add(T::FRAC_PI_2().copysign(z.im), -ratio);
    }
    let m = ar.max(ai);
    let (re, im) = if m > 2.0_f64.powi(500) {
        (ldexp(z.re, -600), ldexp(z.im, -600))
    } else if m < 2.0_f64.powi(-500) {
        (ldexp(z.re, 600), ldexp(z.im, 600))
    } else {
        (z.re, z.im)
    };
    im.atan2(re)
}

/// Principal complex logarithm `ln(z) = ln(|z|) + i arg(z)`.
///
/// Computes `ln(|z|) = ln(hi) + 0.5 ln(1 + (lo/hi)^2)` so `|z|` never overflows
/// when `max(|z.re|, |z.im|)` is near `f64::MAX`.
pub(crate) fn cln<T: Real>(z: Complex<T>) -> Complex<T> {
    if cis_nan(z) {
        return cnan();
    }
    let im = carg(z);
    if z.re.is_infinite() || z.im.is_infinite() {
        return Complex::new(T::infinity(), im);
    }
    let a = z.re.abs();
    let b = z.im.abs();
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi == T::zero() {
        return Complex::new(T::neg_infinity(), im);
    }
    let re = if hi >= k(0.5) && hi <= k(2.0) {
        // Near the unit circle |z| ≈ 1, avoid cancellation in ln(hi) + 0.5 ln(1 + r^2)
        // via 0.5 * log1p((hi - 1)(hi + 1) + lo^2) (hi - 1 is exact by Sterbenz).
        let u = (hi - T::one()) * (hi + T::one()) + lo * lo;
        k::<T>(0.5) * real_log1p(u)
    } else {
        let r = div(lo, hi);
        real_ln(hi) + k::<T>(0.5) * real_log1p(r * r)
    };
    Complex::new(re, im)
}

/// `ln(1 + w)` accurate for small `|w|` without cancellation near `1`.
pub(crate) fn cln1p<T: Real>(w: Complex<T>) -> Complex<T> {
    if cis_nan(w) {
        return cnan();
    }
    let aw = cabs(w);
    if aw >= k(0.5) {
        return cln(Complex::new(T::one() + w.re, w.im));
    }
    // Re(ln(1 + w)) = 0.5 ln((1 + x)^2 + y^2) = 0.5 log1p(x (2 + x) + y^2).
    let u = w.re * (k::<T>(2.0) + w.re) + w.im * w.im;
    let re = k::<T>(0.5) * real_log1p(u);
    let im = carg(Complex::new(T::one() + w.re, w.im));
    Complex::new(re, im)
}

/// `exp(x)` for `T: Real`, handling subnormal outputs (`-745 <= x < -600`)
/// and near-overflow (`600 < x <= 709.78`) in `Df64` via exact power-of-two shifts.
fn real_exp_scaled<T: Real>(x: T) -> (T, i32) {
    // Returns `(m, e)` such that `exp(x) = m * 2^e` with `m` safely in normal range.
    if T::STRATEGY == Strategy::F64Kernels {
        let xf = x.approx_f64();
        if xf.abs() <= 700.0 {
            return (T::from_dd(xf.exp(), 0.0), 0);
        }
        // Split xf = n * ln(2) + r using exact `LN_2`? Better: only need one shift
        // of ±512 for f64 near the subnormal/overflow edges.
        if xf < -700.0 && xf > -750.0 {
            let s = xf + 512.0 * core::f64::consts::LN_2;
            return (T::from_dd(s.exp(), 0.0), -512);
        }
        if xf > 700.0 && xf < 750.0 {
            let s = xf - 512.0 * core::f64::consts::LN_2;
            return (T::from_dd(s.exp(), 0.0), 512);
        }
        return (T::from_dd(xf.exp(), 0.0), 0);
    }
    let xf = x.approx_f64();
    if (-600.0..=600.0).contains(&xf) {
        return (x.exp(), 0);
    }
    // High-precision `512 * ln(2)` split into `(hi, lo)` + 3rd word for zero bit loss:
    // 512 * ln(2) = 354.891356446691995679546128003681674896240234...
    // Actually `T::LN_2()` is already 106-bit accurate, and 512 is an exact power of 2
    // (`ldexp(T::LN_2(), 9)` is exact in every bit!).
    let shift_val = ldexp(T::LN_2(), 9); // 512 * ln(2), exact
    if xf < -600.0 {
        if xf < -800.0 {
            return (T::zero(), 0);
        }
        let mut r = x;
        let mut e = 0;
        while r.approx_f64() < -600.0 {
            r = r + shift_val;
            e -= 512;
        }
        (r.exp(), e)
    } else {
        // Above `ln(MAX) - ln(min subnormal)` (about 1454) no factor can bring
        // the product `exp(x) * s` back into range.
        if xf > 1500.0 {
            return (T::infinity(), 0);
        }
        let mut r = x;
        let mut e = 0;
        while r.approx_f64() > 600.0 {
            r = r - shift_val;
            e += 512;
        }
        (r.exp(), e)
    }
}

/// Complex exponential `exp(z) = exp(z.re) * (cos(z.im) + i sin(z.im))`.
///
/// Reduces `z.im` modulo `2π` via Payne–Hanek (`generic::reduce::reduce_2pi`)
/// for `Df64` so large imaginary parts stay accurate and never panic in `xprec`,
/// and rescales `exp(z.re)` by exact powers of two near the overflow and
/// subnormal boundaries.
pub(crate) fn cexp<T: Real>(z: Complex<T>) -> Complex<T> {
    if cis_nan(z) {
        return cnan();
    }
    if z.im == T::zero() {
        let re = if z.re.is_infinite() {
            if z.re > T::zero() {
                T::infinity()
            } else {
                T::zero()
            }
        } else {
            let (m, e) = real_exp_scaled(z.re);
            ldexp(m, e)
        };
        return Complex::new(re, T::zero().copysign(z.im));
    }
    if !z.im.is_finite() {
        if z.re == T::neg_infinity() {
            return Complex::new(T::zero(), T::zero());
        }
        return cnan();
    }
    let (c, s) = if T::STRATEGY == Strategy::F64Kernels {
        let y = z.im.approx_f64();
        (T::from_dd(y.cos(), 0.0), T::from_dd(y.sin(), 0.0))
    } else {
        let y = if z.im.abs().approx_f64() > 1e6 {
            reduce_2pi(z.im)
        } else {
            z.im
        };
        (y.cos(), y.sin())
    };
    if z.re.is_infinite() {
        if z.re > T::zero() {
            return Complex::new(mul(T::infinity(), c), mul(T::infinity(), s));
        }
        return Complex::new(T::zero().copysign(c), T::zero().copysign(s));
    }
    let (m, e) = real_exp_scaled(z.re);
    Complex::new(ldexp(mul(m, c), e), ldexp(mul(m, s), e))
}

/// Complex `sin(π z) = sin(π x) cosh(π y) + i cos(π x) sinh(π y)`.
///
/// Uses exact reduction modulo 2 for `x` and handles large `|π y|` without
/// premature overflow when `sin(π x)` or `cos(π x)` is small.
pub(crate) fn csinpi<T: Real>(z: Complex<T>) -> Complex<T> {
    if cis_nan(z) {
        return cnan();
    }
    let x = z.re;
    let piy = if z.im == T::zero() {
        z.im
    } else {
        mul(T::PI(), z.im)
    };
    let abspiy = piy.abs();
    let sinpix = real_sinpi(x);
    let cospix = real_cospi(x);

    if abspiy.approx_f64() < 700.0 {
        let (ch, sh) = if abspiy.approx_f64() < 2.0_f64.powi(-400) {
            // Avoid subnormal low word in sinh for tiny y: sinh(t) = t + O(t^3).
            (T::one(), piy)
        } else {
            (piy.cosh(), piy.sinh())
        };
        // Preserve zero sign when multiplying in Df64.
        let re = if sinpix == T::zero() {
            T::zero().copysign(sinpix)
        } else {
            mul(sinpix, ch)
        };
        let im = if cospix == T::zero() || sh == T::zero() {
            T::zero().copysign(k::<T>(cospix.approx_f64() * sh.approx_f64()))
        } else {
            mul(cospix, sh)
        };
        return Complex::new(re, im);
    }

    let sgn_cospix = T::one().copysign(piy) * cospix;
    let half_abspiy = abspiy * k::<T>(0.5);
    let exphpiy = if half_abspiy.approx_f64() > 709.78 {
        T::infinity()
    } else {
        half_abspiy.exp()
    };
    if exphpiy.is_infinite() {
        let coshfac = if sinpix == T::zero() {
            T::zero().copysign(sinpix)
        } else {
            mul(sinpix, T::infinity())
        };
        let sinhfac = if sgn_cospix == T::zero() {
            T::zero().copysign(sgn_cospix)
        } else {
            mul(sgn_cospix, T::infinity())
        };
        return Complex::new(coshfac, sinhfac);
    }
    let half = k::<T>(0.5);
    let coshfac = mul(mul(sinpix, exphpiy), half);
    let sinhfac = mul(mul(sgn_cospix, exphpiy), half);
    Complex::new(mul(coshfac, exphpiy), mul(sinhfac, exphpiy))
}

/// Complex `cos(π z) = cos(π x) cosh(π y) - i sin(π x) sinh(π y)`.
pub(crate) fn ccospi<T: Real>(z: Complex<T>) -> Complex<T> {
    if cis_nan(z) {
        return cnan();
    }
    let x = z.re;
    let piy = if z.im == T::zero() {
        z.im
    } else {
        mul(T::PI(), z.im)
    };
    let abspiy = piy.abs();
    let sinpix = real_sinpi(x);
    let cospix = real_cospi(x);

    if abspiy.approx_f64() < 700.0 {
        let (ch, sh) = if abspiy.approx_f64() < 2.0_f64.powi(-400) {
            (T::one(), piy)
        } else {
            (piy.cosh(), piy.sinh())
        };
        let re = if cospix == T::zero() {
            T::zero().copysign(cospix)
        } else {
            mul(cospix, ch)
        };
        let im = if sinpix == T::zero() || sh == T::zero() {
            T::zero().copysign(k::<T>(-(sinpix.approx_f64() * sh.approx_f64())))
        } else {
            -mul(sinpix, sh)
        };
        return Complex::new(re, im);
    }

    let sgn_sinpix = -T::one().copysign(piy) * sinpix;
    let half_abspiy = abspiy * k::<T>(0.5);
    let exphpiy = if half_abspiy.approx_f64() > 709.78 {
        T::infinity()
    } else {
        half_abspiy.exp()
    };
    if exphpiy.is_infinite() {
        let coshfac = if cospix == T::zero() {
            T::zero().copysign(cospix)
        } else {
            mul(cospix, T::infinity())
        };
        let sinhfac = if sgn_sinpix == T::zero() {
            T::zero().copysign(sgn_sinpix)
        } else {
            mul(sgn_sinpix, T::infinity())
        };
        return Complex::new(coshfac, sinhfac);
    }
    let half = k::<T>(0.5);
    let coshfac = mul(mul(cospix, exphpiy), half);
    let sinhfac = mul(mul(sgn_sinpix, exphpiy), half);
    Complex::new(mul(coshfac, exphpiy), mul(sinhfac, exphpiy))
}

/// Complex `cot(π z) = cos(π z) / sin(π z)` for the digamma reflection formula
/// (DLMF 5.5.4).
///
/// For `|Im(z)| >= 20`, `exp(-2π |Im(z)|) < 2^-181 << 2^-106`, so
/// `cot(π z) = -i sign(Im(z))` to full double-double precision without
/// evaluating `sinh`/`cosh`.
pub(crate) fn ccotpi<T: Real>(z: Complex<T>) -> Complex<T> {
    if z.im.abs().approx_f64() >= 20.0 {
        let im = if z.im.is_sign_negative() {
            T::one()
        } else {
            -T::one()
        };
        return Complex::new(T::zero(), im);
    }
    cdiv(ccospi(z), csinpi(z))
}

/// Phase adjustment `2π * sign(Im(z)) * floor(Re(z)/2 + 1/4)` in Hare (1997)
/// Proposition 3.1 for the principal branch reflection formula of `loggamma`:
/// `loggamma(z) = (ln π + i * phase) - ln(sin(π z)) - loggamma(1 - z)`.
#[inline]
pub(crate) fn reflection_loggamma_phase<T: Real>(z: Complex<T>) -> T {
    let two_pi = T::PI() + T::PI();
    let signed_two_pi = two_pi.copysign(z.im);
    let n = (k::<T>(0.5) * z.re + k::<T>(0.25)).floor();
    mul(signed_two_pi, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_helpers<T: Real>(tol: f64) {
        let a = Complex::new(T::from_dd(3.0, 0.0), T::from_dd(4.0, 0.0));
        let b = Complex::new(T::from_dd(1.0, 0.0), T::from_dd(-2.0, 0.0));

        // Arithmetic & division
        let q = cdiv(a, b);
        let prod = cmul(q, b);
        assert!(cabs(csub(prod, a)).approx_f64() < tol * 10.0);

        let inv_a = crecip(a);
        let one = Complex::new(T::one(), T::zero());
        assert!(cabs(csub(cmul(a, inv_a), one)).approx_f64() < tol * 10.0);

        // Extreme scale division and reciprocal (must not overflow/underflow)
        let huge = Complex::new(T::from_dd(1e300, 0.0), T::from_dd(1e300, 0.0));
        let ratio = cdiv(huge, huge);
        assert!(cabs(csub(ratio, one)).approx_f64() < tol * 10.0);
        let tiny = Complex::new(T::from_dd(1e-300, 0.0), T::from_dd(-1e-300, 0.0));
        let tiny_ratio = cdiv(tiny, tiny);
        assert!(cabs(csub(tiny_ratio, one)).approx_f64() < tol * 10.0);
        let inv_huge = crecip(huge);
        assert!((inv_huge.re.approx_f64() - 0.5e-300).abs() < 1e-314);
        assert!((inv_huge.im.approx_f64() + 0.5e-300).abs() < 1e-314);

        // cabs & carg & cln & cexp round-trip
        assert!((cabs(a) - T::from_dd(5.0, 0.0)).abs().approx_f64() < tol);
        assert!(
            (cabs(huge) - T::from_dd(1e300, 0.0) * T::SQRT_2())
                .abs()
                .approx_f64()
                < tol * 1e300
        );
        assert_eq!(carg(Complex::new(-T::one(), T::zero())), T::PI());
        assert_eq!(carg(Complex::new(-T::one(), -T::zero())), -T::PI());
        let l = cln(a);
        let el = cexp(l);
        assert!(cabs(csub(el, a)).approx_f64() < tol * 10.0);

        // cln near unit circle & cln1p
        let w = Complex::new(T::from_dd(1e-12, 0.0), T::from_dd(-2e-12, 0.0));
        let l1 = cln1p(w);
        assert!(cabs(csub(cexp(l1), cadd(one, w))).approx_f64() < tol * 10.0);

        // csinpi, ccospi, ccotpi
        let z = Complex::new(T::from_dd(0.25, 0.0), T::from_dd(1.5, 0.0));
        let s = csinpi(z);
        let c = ccospi(z);
        // sin^2 + cos^2 = 1 (relative to |sin^2| since cosh(1.5 pi)^2 ~ 3100)
        let sum_sq = cadd(csqr(s), csqr(c));
        let scale = cabs(csqr(s)).approx_f64().max(1.0);
        assert!(cabs(csub(sum_sq, one)).approx_f64() < tol * 10.0 * scale);
        let cot = ccotpi(z);
        assert!(cabs(csub(cmul(cot, s), c)).approx_f64() < tol * 10.0 * cabs(c).approx_f64());
        // Large Im(z): cot(πz) = ∓i
        let large_pos = Complex::new(T::from_dd(0.3, 0.0), T::from_dd(25.0, 0.0));
        assert_eq!(ccotpi(large_pos), Complex::new(T::zero(), -T::one()));
        let large_neg = Complex::new(T::from_dd(0.3, 0.0), T::from_dd(-25.0, 0.0));
        assert_eq!(ccotpi(large_neg), Complex::new(T::zero(), T::one()));
    }

    #[test]
    fn helpers_f64() {
        check_helpers::<f64>(1e-15);
    }

    #[cfg(feature = "xprec")]
    #[test]
    fn helpers_df64() {
        check_helpers::<xprec::Df64>(1e-30);
    }
}
