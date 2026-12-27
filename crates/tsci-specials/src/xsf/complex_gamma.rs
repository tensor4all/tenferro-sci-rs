//! Complex Γ, log Γ (principal branch), 1/Γ and ψ (digamma) for `f64`.
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (2026-12):
//!
//! * `include/xsf/gamma.h` (complex `gamma`)
//! * `include/xsf/loggamma.h` (complex `loggamma`, `loggamma_stirling`,
//!   `loggamma_recurrence`, `loggamma_taylor`, complex `rgamma`)
//! * `include/xsf/digamma.h` (complex `digamma`, `digamma_nonfinite_limit`,
//!   `digamma_zeta_series`, `digamma_forward_recurrence`,
//!   `digamma_backward_recurrence`, `digamma_asymptotic_series`)
//! * `include/xsf/trig.h` (complex `sinpi`, `cospi`)
//! * `include/xsf/zlog1.h` (`zlog1`)
//! * `include/xsf/evalpoly.h` (complex `evalpoly`)
//!
//! Original Cython implementations by Josh Wilson (2016), translated to C++ by
//! SciPy developers (2023–2024). BSD-3-Clause (`LICENSE-BSD-3-Clause-xsf`).
//!
//! Deviation from upstream: xsf reports singularities through the process-global
//! `sf_error`; this port returns `(NaN, NaN)` directly without global state.

use core::f64::consts::PI;

use num_complex::Complex;

use super::consts::MAXGAM;
use super::gamma::{gamma as real_gamma, rgamma as real_rgamma};
use super::zeta::cephes_sum as real_zeta;
use super::{cospi as real_cospi, sinpi as real_sinpi};

const LOGGAMMA_SMALLX: f64 = 7.0;
const LOGGAMMA_SMALLY: f64 = 7.0;
const LOGGAMMA_HLOG2PI: f64 = 0.918938533204672742; // log(2*pi)/2
const LOGGAMMA_LOGPI: f64 = 1.1447298858494001741434262; // log(pi)
const LOGGAMMA_TAYLOR_RADIUS: f64 = 0.2;

// Location and value of the positive and first negative roots of digamma
// (computed with mpmath upstream in xsf/digamma.h).
const DIGAMMA_POSROOT: f64 = 1.4616321449683623;
const DIGAMMA_POSROOTVAL: f64 = -9.2412655217294275e-17;
const DIGAMMA_NEGROOT: f64 = -0.504083008264455409;
const DIGAMMA_NEGROOTVAL: f64 = 7.2897639029768949e-17;

#[inline]
pub(crate) fn cnan() -> Complex<f64> {
    Complex::new(f64::NAN, f64::NAN)
}

/// Overflow-safe complex division matching C99/libstdc++ `std::complex<double>`
/// division (Smith's algorithm with rescaling).
#[inline]
pub(crate) fn cdiv(a: Complex<f64>, b: Complex<f64>) -> Complex<f64> {
    let br = b.re.abs();
    let bi = b.im.abs();
    if br == 0.0 && bi == 0.0 {
        return Complex::new(a.re / b.re, a.im / b.re);
    }
    if br >= bi {
        let r = b.im / b.re;
        let denom = b.re + b.im * r;
        Complex::new((a.re + a.im * r) / denom, (a.im - a.re * r) / denom)
    } else {
        let r = b.re / b.im;
        let denom = b.im + b.re * r;
        Complex::new((a.re * r + a.im) / denom, (a.im * r - a.re) / denom)
    }
}

/// Principal complex logarithm `ln(z)` matching C99/glibc `std::log`:
/// uses `0.5 * ln_1p((hi - 1)(hi + 1) + lo^2)` near the unit circle `|z| ≈ 1`
/// so `ln(hypot(x, y))` does not amplify rounding error by `1 / |ln|z||`.
#[inline]
pub(crate) fn cln(z: Complex<f64>) -> Complex<f64> {
    let im = z.im.atan2(z.re);
    let a = z.re.abs();
    let b = z.im.abs();
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let re = if (0.5..=2.0).contains(&hi) && hi.is_finite() {
        0.5 * ((hi - 1.0) * (hi + 1.0) + lo * lo).ln_1p()
    } else {
        z.re.hypot(z.im).ln()
    };
    Complex::new(re, im)
}

/// Complex exponential matching C99/libstdc++ `std::exp` (avoiding `inf * 0 = NaN`
/// when `im == 0`, and rescaling near the overflow/subnormal boundaries).
#[inline]
pub(crate) fn cexp(z: Complex<f64>) -> Complex<f64> {
    if z.re.is_nan() || z.im.is_nan() {
        return cnan();
    }
    if z.im == 0.0 {
        return Complex::new(z.re.exp(), 0.0_f64.copysign(z.im));
    }
    if !z.im.is_finite() {
        if z.re == f64::NEG_INFINITY {
            return Complex::new(0.0, 0.0);
        }
        return cnan();
    }
    let (s, c) = z.im.sin_cos();
    if z.re == f64::INFINITY {
        return Complex::new(f64::INFINITY * c, f64::INFINITY * s);
    }
    if z.re == f64::NEG_INFINITY {
        return Complex::new(0.0_f64.copysign(c), 0.0_f64.copysign(s));
    }
    if z.re > 709.0 && z.re < 1450.0 {
        let eh = (0.5 * z.re).exp();
        return Complex::new((c * eh) * eh, (s * eh) * eh);
    }
    if z.re < -709.0 && z.re > -1450.0 {
        let eh = (0.5 * z.re).exp();
        return Complex::new((c * eh) * eh, (s * eh) * eh);
    }
    let r = z.re.exp();
    Complex::new(r * c, r * s)
}

/// Evaluate a polynomial with real coefficients (in descending degree order)
/// at a complex point using Knuth's method (TAOCP Vol. II, §4.6.4 eq. 3).
/// Ported from `xsf/evalpoly.h`.
#[inline]
pub(crate) fn evalpoly(coeffs: &[f64], z: Complex<f64>) -> Complex<f64> {
    debug_assert!(!coeffs.is_empty());
    if coeffs.len() == 1 {
        return Complex::new(coeffs[0], 0.0);
    }
    let mut a = coeffs[0];
    let mut b = coeffs[1];
    let r = 2.0 * z.re;
    let s = z.re * z.re + z.im * z.im;
    for &c in &coeffs[2..] {
        let tmp = b;
        b = (-s).mul_add(a, c);
        a = r.mul_add(a, tmp);
    }
    Complex::new(z.re * a + b, z.im * a)
}

/// Complex `log(z)` accurate near `z = 1`. Ported from `xsf/zlog1.h`.
fn zlog1(mut z: Complex<f64>) -> Complex<f64> {
    if (z - Complex::new(1.0, 0.0)).norm() > 0.1 {
        return cln(z);
    }
    let mut coeff = Complex::new(-1.0, 0.0);
    let mut res = Complex::new(0.0, 0.0);
    z.re -= 1.0;
    for n in 1..17 {
        coeff *= -z;
        res += coeff / f64::from(n);
        if cdiv(res, coeff).norm() < f64::EPSILON {
            break;
        }
    }
    res
}

/// Complex `sin(π z)`. Ported from `xsf/trig.h`.
pub(crate) fn sinpi_complex(z: Complex<f64>) -> Complex<f64> {
    let x = z.re;
    let piy = PI * z.im;
    let abspiy = piy.abs();
    let sinpix = real_sinpi(x);
    let cospix = real_cospi(x);

    if abspiy < 700.0 {
        return Complex::new(sinpix * piy.cosh(), cospix * piy.sinh());
    }

    let sgn_cospix = 1.0_f64.copysign(piy) * cospix;
    let exphpiy = (abspiy / 2.0).exp();
    if exphpiy == f64::INFINITY {
        let coshfac = if sinpix == 0.0 {
            0.0_f64.copysign(sinpix)
        } else {
            sinpix * f64::INFINITY
        };
        let sinhfac = if sgn_cospix == 0.0 {
            0.0_f64.copysign(sgn_cospix)
        } else {
            sgn_cospix * f64::INFINITY
        };
        return Complex::new(coshfac, sinhfac);
    }

    let coshfac = sinpix * exphpiy * 0.5;
    let sinhfac = sgn_cospix * exphpiy * 0.5;
    Complex::new(coshfac * exphpiy, sinhfac * exphpiy)
}

/// Complex `cos(π z)`. Ported from `xsf/trig.h`.
pub(crate) fn cospi_complex(z: Complex<f64>) -> Complex<f64> {
    let x = z.re;
    let piy = PI * z.im;
    let abspiy = piy.abs();
    let sinpix = real_sinpi(x);
    let cospix = real_cospi(x);

    if abspiy < 700.0 {
        return Complex::new(cospix * piy.cosh(), -sinpix * piy.sinh());
    }

    let sgn_sinpix = -1.0_f64.copysign(piy) * sinpix;
    let exphpiy = (abspiy / 2.0).exp();
    if exphpiy == f64::INFINITY {
        let coshfac = if cospix == 0.0 {
            0.0_f64.copysign(cospix)
        } else {
            cospix * f64::INFINITY
        };
        let sinhfac = if sgn_sinpix == 0.0 {
            0.0_f64.copysign(sgn_sinpix)
        } else {
            sgn_sinpix * f64::INFINITY
        };
        return Complex::new(coshfac, sinhfac);
    }

    let coshfac = cospix * exphpiy * 0.5;
    let sinhfac = sgn_sinpix * exphpiy * 0.5;
    Complex::new(coshfac * exphpiy, sinhfac * exphpiy)
}

/// Stirling series for complex log-Gamma (`xsf/loggamma.h`).
fn loggamma_stirling(z: Complex<f64>) -> Complex<f64> {
    const COEFFS: [f64; 8] = [
        -2.955065359477124183E-2,
        6.4102564102564102564E-3,
        -1.9175269175269175269E-3,
        8.4175084175084175084E-4,
        -5.952380952380952381E-4,
        7.9365079365079365079E-4,
        -2.7777777777777777778E-3,
        8.3333333333333333333E-2,
    ];
    let rz = cdiv(Complex::new(1.0, 0.0), z);
    let rzz = cdiv(rz, z);

    let logz = cln(z);
    let mut w = (z - Complex::new(0.5, 0.0)) * logz - z;
    if z.re.is_finite() && logz.im.abs() < f64::MIN_POSITIVE {
        // arg(z) ~ y/x underflows, so use Im((z - 1/2) log(z) - z) = y (log(x) - 1/(2x))
        w.im = z.im * (logz.re - 0.5 / z.re);
    }
    w + Complex::new(LOGGAMMA_HLOG2PI, 0.0) + rz * evalpoly(&COEFFS, rzz)
}

/// Backward recurrence relation for complex log-Gamma (`xsf/loggamma.h`).
fn loggamma_recurrence(mut z: Complex<f64>) -> Complex<f64> {
    let mut signflips: i32 = 0;
    let mut sb = false;
    let mut shiftprod = z;

    z.re += 1.0;
    while z.re <= LOGGAMMA_SMALLX {
        shiftprod *= z;
        let nsb = shiftprod.im.is_sign_negative();
        if nsb && !sb {
            signflips += 1;
        }
        sb = nsb;
        z.re += 1.0;
    }
    loggamma_stirling(z) - cln(shiftprod) - Complex::new(0.0, f64::from(signflips) * 2.0 * PI)
}

/// Taylor series for complex log-Gamma around `z = 1` (`xsf/loggamma.h`).
fn loggamma_taylor(mut z: Complex<f64>) -> Complex<f64> {
    const COEFFS: [f64; 23] = [
        -4.3478266053040259361E-2,
        4.5454556293204669442E-2,
        -4.7619070330142227991E-2,
        5.000004769810169364E-2,
        -5.2631679379616660734E-2,
        5.5555767627403611102E-2,
        -5.8823978658684582339E-2,
        6.2500955141213040742E-2,
        -6.6668705882420468033E-2,
        7.1432946295361336059E-2,
        -7.6932516411352191473E-2,
        8.3353840546109004025E-2,
        -9.0954017145829042233E-2,
        1.0009945751278180853E-1,
        -1.1133426586956469049E-1,
        1.2550966952474304242E-1,
        -1.4404989676884611812E-1,
        1.6955717699740818995E-1,
        -2.0738555102867398527E-1,
        2.7058080842778454788E-1,
        -4.0068563438653142847E-1,
        8.2246703342411321824E-1,
        -5.7721566490153286061E-1,
    ];
    z.re -= 1.0;
    z * evalpoly(&COEFFS, z)
}

/// Principal branch of complex `log(Gamma(z))`. Ported from `xsf/loggamma.h`.
pub(crate) fn loggamma_complex(z: Complex<f64>) -> Complex<f64> {
    if z.re.is_nan() || z.im.is_nan() {
        return cnan();
    }
    if z.re <= 0.0 && z.im == 0.0 && z.re == z.re.floor() {
        return cnan();
    }
    if z.re > LOGGAMMA_SMALLX || z.im.abs() > LOGGAMMA_SMALLY {
        return loggamma_stirling(z);
    }
    if (z - Complex::new(1.0, 0.0)).norm() < LOGGAMMA_TAYLOR_RADIUS {
        return loggamma_taylor(z);
    }
    if (z - Complex::new(2.0, 0.0)).norm() < LOGGAMMA_TAYLOR_RADIUS {
        let zm1 = Complex::new(z.re - 1.0, z.im);
        return zlog1(zm1) + loggamma_taylor(zm1);
    }
    if z.re < 0.1 {
        let tmp = (2.0 * PI).copysign(z.im) * (0.5 * z.re + 0.25).floor();
        let one_minus_z = Complex::new(1.0 - z.re, -z.im);
        return Complex::new(LOGGAMMA_LOGPI, tmp)
            - cln(sinpi_complex(z))
            - loggamma_complex(one_minus_z);
    }
    if !z.im.is_sign_negative() {
        return loggamma_recurrence(z);
    }
    loggamma_recurrence(z.conj()).conj()
}

/// Complex `Gamma(z)`. Ported from `xsf/gamma.h`.
pub(crate) fn gamma_complex(z: Complex<f64>) -> Complex<f64> {
    if !z.re.is_finite() || !z.im.is_finite() {
        return cnan();
    }
    if z.re <= 0.0 && z.im == 0.0 && z.re == z.re.floor() {
        return cnan();
    }
    if z.im == 0.0 && -(MAXGAM - 1.0) < z.re && z.re < MAXGAM {
        return Complex::new(real_gamma(z.re), 0.0_f64.copysign(z.im));
    }
    // For real(z) <= -2**53, every representable real part has even-integer
    // parity, and Gamma(z) underflows to signed zero.
    if z.re <= -(2.0_f64.powi(f64::MANTISSA_DIGITS as i32)) {
        return Complex::new(0.0, 0.0_f64.copysign(z.im));
    }
    let lg = loggamma_complex(z);
    if lg.re == f64::NEG_INFINITY {
        return Complex::new(0.0, 0.0_f64.copysign(z.im));
    }
    let log_max = f64::MAX.ln();
    if lg.re > log_max && z.im == 0.0 {
        return Complex::new(f64::INFINITY, 0.0_f64.copysign(z.im));
    }
    let sqrt_max = f64::MAX.sqrt();
    if lg.re > log_max && z.re > sqrt_max && z.im.abs() > sqrt_max {
        return Complex::new(f64::NEG_INFINITY, f64::INFINITY.copysign(z.im));
    }
    cexp(lg)
}

/// Complex `1 / Gamma(z)`. Ported from `xsf/loggamma.h`.
pub(crate) fn rgamma_complex(z: Complex<f64>) -> Complex<f64> {
    if !z.re.is_finite() || !z.im.is_finite() {
        return cnan();
    }
    if z.re <= 0.0 && z.im == 0.0 && z.re == z.re.floor() {
        return Complex::new(0.0, 0.0);
    }
    if z.im == 0.0 && -178.0 < z.re && z.re < MAXGAM {
        return Complex::new(real_rgamma(z.re), 0.0_f64.copysign(z.im));
    }
    let lg = loggamma_complex(z);
    if lg.re == f64::INFINITY {
        return Complex::new(0.0, 0.0_f64.copysign(z.im));
    }
    cexp(-lg)
}

/// Limit of `digamma(z)` for non-finite complex `z` (`xsf/digamma.h`).
fn digamma_nonfinite_limit(z: Complex<f64>) -> Complex<f64> {
    if z.re.is_nan() || !z.im.is_finite() || z.re <= 0.0 {
        return cnan();
    }
    Complex::new(f64::INFINITY, 0.0)
}

fn digamma_zeta_series(z: Complex<f64>, root: f64, rootval: f64) -> Complex<f64> {
    let mut res = Complex::new(rootval, 0.0);
    let mut coeff = Complex::new(-1.0, 0.0);
    let dz = Complex::new(z.re - root, z.im);
    for n in 1..100 {
        coeff *= -dz;
        let term = coeff * real_zeta(f64::from(n + 1), root);
        res += term;
        if term.norm() < f64::EPSILON * res.norm() {
            break;
        }
    }
    res
}

fn digamma_forward_recurrence(z: Complex<f64>, psiz: Complex<f64>, n: i32) -> Complex<f64> {
    let mut res = psiz;
    for k in 0..n {
        res += cdiv(
            Complex::new(1.0, 0.0),
            Complex::new(z.re + f64::from(k), z.im),
        );
    }
    res
}

fn digamma_backward_recurrence(z: Complex<f64>, psiz: Complex<f64>, n: i32) -> Complex<f64> {
    let mut res = psiz;
    for k in 1..=n {
        res -= cdiv(
            Complex::new(1.0, 0.0),
            Complex::new(z.re - f64::from(k), z.im),
        );
    }
    res
}

fn digamma_asymptotic_series(z: Complex<f64>) -> Complex<f64> {
    const BERNOULLI2K: [f64; 16] = [
        0.166666666666666667,
        -0.0333333333333333333,
        0.0238095238095238095,
        -0.0333333333333333333,
        0.0757575757575757576,
        -0.253113553113553114,
        1.16666666666666667,
        -7.09215686274509804,
        54.9711779448621554,
        -529.124242424242424,
        6192.12318840579710,
        -86580.2531135531136,
        1425517.16666666667,
        -27298231.0678160920,
        601580873.900642368,
        -15116315767.0921569,
    ];
    if !(z.re.is_finite() && z.im.is_finite()) {
        return cln(z);
    }
    let inv_z = cdiv(Complex::new(1.0, 0.0), z);
    let rzz = cdiv(inv_z, z);
    let mut zfac = Complex::new(1.0, 0.0);
    let mut res = cln(z) - inv_z * 0.5;

    for (idx, &b2k) in BERNOULLI2K.iter().enumerate() {
        let k = (idx + 1) as f64;
        zfac *= rzz;
        let term = zfac * (-b2k / (2.0 * k));
        res += term;
        if term.norm() < f64::EPSILON * res.norm() {
            break;
        }
    }
    res
}

/// Complex `ψ(z)` (digamma). Ported from `xsf/digamma.h`.
pub(crate) fn digamma_complex(mut z: Complex<f64>) -> Complex<f64> {
    if !z.re.is_finite() || !z.im.is_finite() {
        return digamma_nonfinite_limit(z);
    }

    let mut absz = z.norm();
    let mut res = Complex::new(0.0, 0.0);
    const SMALLABSZ: f64 = 16.0;

    if z.re <= 0.0 && z.im == 0.0 && z.re.ceil() == z.re {
        return cnan();
    }
    if (z - Complex::new(DIGAMMA_NEGROOT, 0.0)).norm() < 0.3 {
        return digamma_zeta_series(z, DIGAMMA_NEGROOT, DIGAMMA_NEGROOTVAL);
    }

    if z.re < 0.0 && z.im.abs() < SMALLABSZ {
        res = cdiv(cospi_complex(z) * (-PI), sinpi_complex(z));
        z = Complex::new(1.0 - z.re, -z.im);
        absz = z.norm();
    }

    if absz < 0.5 {
        res = cdiv(Complex::new(-1.0, 0.0), z);
        z.re += 1.0;
        absz = z.norm();
    }

    if (z - Complex::new(DIGAMMA_POSROOT, 0.0)).norm() < 0.5 {
        res += digamma_zeta_series(z, DIGAMMA_POSROOT, DIGAMMA_POSROOTVAL);
    } else if absz > SMALLABSZ {
        res += digamma_asymptotic_series(z);
    } else if z.re >= 0.0 {
        let n = (SMALLABSZ - absz).trunc() as i32 + 1;
        let shifted = Complex::new(z.re + f64::from(n), z.im);
        let init = digamma_asymptotic_series(shifted);
        res += digamma_backward_recurrence(shifted, init, n);
    } else {
        let n = ((SMALLABSZ - absz).trunc() - 1.0).max(0.0) as i32;
        let shifted = Complex::new(z.re - f64::from(n), z.im);
        let init = digamma_asymptotic_series(shifted);
        res += digamma_forward_recurrence(shifted, init, n);
    }
    res
}
