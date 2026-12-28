//! Complex miscellaneous special functions for `f64` (#178): `log1p`, `expm1`,
//! `xlogy`, `xlog1py`, `riemann_zeta` and `lambertw` of a complex argument, and the
//! complex-valued `kelvin` and modified Fresnel integrals of a real argument.
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (2026-12):
//!
//! * `include/xsf/log.h` (`clog1p_ddouble`, complex `log1p`, complex `xlogy`,
//!   complex `xlog1py`)
//! * `include/xsf/cpu/exp.h` (complex `expm1`)
//! * `include/xsf/zeta.h` (complex `riemann_zeta`: `zeta_em_log_abs_coeff_lookup`,
//!   `zeta_em_log_coeff`, `zeta_euler_maclaurin`, `zeta_borwein_coeff`,
//!   `zeta_borwein`, `zeta_right_halfplane`, `exppi`, `logsinpi`,
//!   `zeta_reflection_factor_with_logs`, `zeta_reflection`,
//!   `zeta_regular_taylor_coeff`). The complex zeta is based on a Python
//!   implementation by Matt Haberland; Borwein's algorithm is from P. Borwein,
//!   "An efficient algorithm for the Riemann zeta function" (1995).
//! * `include/xsf/lambertw.h` (complex `lambertw`, `lambertw_branchpt`,
//!   `lambertw_pade0`, `lambertw_asy`). Original Lambert W code: Copyright Yosef
//!   Meller, 2009, distributed under the same license as SciPy.
//! * `include/xsf/cpu/fresnel.h` (`ffk`, `modified_fresnel_plus`,
//!   `modified_fresnel_minus`), from Zhang and Jin's specfun
//!   (`LICENSE-NOTICE-zhang-jin-specfun`).
//! * `include/xsf/cpu/kelvin.h` (`kelvin`, on top of the existing `klvna` port).
//!
//! BSD-3-Clause (`LICENSE-BSD-3-Clause-xsf`). Coefficient digits are verbatim.
//!
//! Deviations from upstream:
//!
//! * xsf reports singularities and loss of precision through the process-global
//!   `sf_error`; this port returns the same values without global state.
//! * `riemann_zeta`: where the reflection factor overflows to `(±∞, ±∞)`, its product
//!   with `ζ(1 - z) = 1 + iδ` recovers the infinity of each part (C99 Annex G's rule
//!   for an infinite factor) instead of the `∞ - ∞ = NaN` of a plain product, and a
//!   finite numerator over an overflowed `(k + 1)^z` in Borwein's sum is a signed zero
//!   (Annex G, as libstdc++'s division). xsref's table expects both.
//! * `ffk` for `x < 0`: xsf writes `Im F±(x) = ±√(π/2) - Re F±(-x)` (it reuses the
//!   real part it has just overwritten). The reflection is
//!   `F±(-x) = √π e^{±iπ/4} - F±(x)` (DLMF 7.2.6 with
//!   `∫_{-∞}^{∞} e^{±it²} dt = √π e^{±iπ/4}`, DLMF 7.7.1 rotated), so
//!   `Im F±(-x) = ±√(π/2) - Im F±(x)`; this port uses the latter
//!   (`docs/upstream-issues.md`). `K±` was already correct.
//! * `kelvin(+∞)` has `Ke = Kep = 0` (their limit), as this crate's real `ker`,
//!   `kei`, `kerp`, `keip`; xsf computes `0 · ∞ = NaN`.
//! * `lambertw` takes its real-axis shortcut through this crate's real `lambertw`,
//!   which replaces most of xsf's real approximation (see `lambertw.rs`).
//! * `lambertw` next to the branch point `z = -1/e` (`|2 (e z + 1)| <= 1/4`, on the branches
//!   that meet there) uses this crate's `lambertw_near_branch_point`
//!   (`complex/misc_generic.rs`). xsf iterates on `w e^w - z`, which has a double root at the
//!   branch point: at the `f64` nearest `-1/e` it does not converge and returns NaN, and
//!   nearby it loses digits as `1/|1 + W|` (`docs/upstream-issues.md`, #354).
//! * `riemann_zeta` sums Euler–Maclaurin for `|Im z| > 34` (xsf: 50; also here for
//!   `Re z >= 7`) and next to the zeros of
//!   `1 - 2^(1-z)`, by which Borwein's algorithm divides (`docs/upstream-issues.md`, #354).
//!   Its pole term is formed so that it overflows only where the value does.
//!   It returns NaN for `Im z = ±∞` and where `Im z ln n` overflows; xsf does not return.

use core::f64::consts::{E, LN_2, PI};

use num_complex::Complex;

use super::complex_gamma::{
    cdiv, cexp, cln, cnan, evalpoly, gamma_complex, loggamma_complex, sinpi_complex,
};
use super::consts::{LOGPI, MAXLOG};
use super::kelvin::klvna;
use super::two_word::{tw_add, two_prod};
use super::unity::{cosm1, expm1 as real_expm1, log1p as real_log1p};
use super::{cospi as real_cospi, sinpi as real_sinpi};

type C = Complex<f64>;

#[inline]
fn c(re: f64, im: f64) -> C {
    Complex::new(re, im)
}

// ---------------------------------------------------------------------------
// log.h
// ---------------------------------------------------------------------------

/// `clog1p_ddouble`: `log(1 + z)` with `|1 + z|^2 - 1 = x^2 + y^2 + 2x` in double-double.
fn clog1p_ddouble(zr: f64, zi: f64) -> C {
    let rsqr = two_prod(zr, zr);
    let isqr = two_prod(zi, zi);
    let rtwo = (2.0 * zr, 0.0);
    let absm1 = tw_add(tw_add(rsqr, isqr), rtwo);
    let x = 0.5 * real_log1p(absm1.0);
    let y = zi.atan2(zr + 1.0);
    c(x, y)
}

/// Complex `log1p(z) = log(1 + z)` (`xsf/log.h`).
pub(crate) fn log1p_complex(z: C) -> C {
    if !z.re.is_finite() || !z.im.is_finite() {
        let zr = z.re + 1.0;
        let zi = z.im;
        if zr.is_nan() && zi.is_nan() {
            return cnan();
        }
        return c(zr.hypot(zi).ln(), zi.atan2(zr));
    }
    let zr = z.re;
    let zi = z.im;
    if zi == 0.0 && zr >= -1.0 {
        return c(real_log1p(zr), 0.0);
    }
    let az = zr.hypot(zi);
    if az < 0.707 {
        let azi = zi.abs();
        if zr < 0.0 && (-zr - azi * azi / 2.0).abs() / (-zr) < 0.5 {
            return clog1p_ddouble(zr, zi);
        }
        let x = 0.5 * real_log1p(az * (az + 2.0 * zr / az));
        let y = zi.atan2(zr + 1.0);
        return c(x, y);
    }
    cln(c(zr + 1.0, zi))
}

/// Complex `xlogy(x, y) = x log(y)`, `0` at `x = 0` unless `y` is NaN (`xsf/log.h`).
pub(crate) fn xlogy_complex(x: C, y: C) -> C {
    if x == c(0.0, 0.0) && !y.re.is_nan() && !y.im.is_nan() {
        return c(0.0, 0.0);
    }
    x * cln(y)
}

/// Complex `xlog1py(x, y) = x log(1 + y)`, `0` at `x = 0` unless `y` is NaN (`xsf/log.h`).
pub(crate) fn xlog1py_complex(x: C, y: C) -> C {
    if x == c(0.0, 0.0) && !y.re.is_nan() && !y.im.is_nan() {
        return c(0.0, 0.0);
    }
    x * log1p_complex(y)
}

// ---------------------------------------------------------------------------
// cpu/exp.h
// ---------------------------------------------------------------------------

/// Complex `expm1(z) = exp(z) - 1` (`xsf/cpu/exp.h`):
/// `Re = expm1(x) cos y + cosm1(y)`, `Im = e^x sin y`.
pub(crate) fn expm1_complex(z: C) -> C {
    if !z.re.is_finite() || !z.im.is_finite() {
        let zr = z.re;
        let zi = z.im;
        if zr.is_nan() {
            return cnan();
        }
        if zr.is_infinite() {
            if zr < 0.0 {
                return c(-1.0, 0.0);
            }
            if zi == 0.0 {
                return c(f64::INFINITY, zi);
            }
            if zi.is_finite() {
                return c(f64::INFINITY * zi.cos(), f64::INFINITY * zi.sin());
            }
            return c(f64::INFINITY, f64::NAN);
        }
        return cnan();
    }

    if z.re > MAXLOG {
        // e^zr overflows: scale in four parts, the -1 terms are negligible.
        let zr = z.re;
        let zi = z.im;
        if zi == 0.0 {
            return c(real_expm1(zr), zi);
        }
        let h = (zr / 4.0).exp();
        let v = c(h * zi.cos(), h * zi.sin());
        return v * h * h * h;
    }
    let mut ezr = 0.0;
    let x = if z.re <= -40.0 {
        -1.0
    } else {
        ezr = real_expm1(z.re);
        ezr * z.im.cos() + cosm1(z.im)
    };

    let y = if z.re > -1.0 {
        (ezr + 1.0) * z.im.sin()
    } else {
        z.re.exp() * z.im.sin()
    };
    c(x, y)
}

// ---------------------------------------------------------------------------
// zeta.h
// ---------------------------------------------------------------------------

/// `log(|B_{2k} / (2k)!|)`, `k = 0..=50` (`zeta_em_log_abs_coeff_lookup`).
const ZETA_EM_LOG_ABS_COEFF_LOOKUP: [f64; 51] = [
    0.0,
    -2.4849066497880004,
    -6.579251212010101,
    -10.31692083029347,
    -14.005800284407405,
    -17.68462940266784,
    -21.361131560073222,
    -25.037070502911423,
    -28.712870599846948,
    -32.388636197522295,
    -36.06439319366539,
    -39.740148041995184,
    -43.41590235365616,
    -47.091656531181485,
    -50.76741067517639,
    -54.44316481078909,
    -58.11891894430628,
    -61.79467307729959,
    -65.47042721016194,
    -69.14618134299154,
    -72.82193547581296,
    -76.49768960863234,
    -80.1734437414512,
    -83.84919787426993,
    -87.52495200708863,
    -91.20070613990733,
    -94.87646027272602,
    -98.55221440554472,
    -102.2279685383634,
    -105.9037226711821,
    -109.57947680400078,
    -113.25523093681947,
    -116.93098506963817,
    -120.60673920245685,
    -124.28249333527555,
    -127.95824746809424,
    -131.63400160091294,
    -135.30975573373163,
    -138.9855098665503,
    -142.661263999369,
    -146.3370181321877,
    -150.0127722650064,
    -153.6885263978251,
    -157.36428053064375,
    -161.04003466346245,
    -164.71578879628115,
    -168.39154292909984,
    -172.06729706191854,
    -175.74305119473723,
    -179.4188053275559,
    -183.0945594603746,
];

/// `a / b` with the infinite-divisor rule of C99 Annex G (as `std::complex<double>`
/// division through `__divdc3`): a finite `a` over an infinite `b` is a signed zero.
fn cdiv_g(a: C, b: C) -> C {
    if (b.re.is_infinite() || b.im.is_infinite()) && a.re.is_finite() && a.im.is_finite() {
        let br = if b.re.is_infinite() {
            1.0_f64.copysign(b.re)
        } else {
            0.0_f64.copysign(b.re)
        };
        let bi = if b.im.is_infinite() {
            1.0_f64.copysign(b.im)
        } else {
            0.0_f64.copysign(b.im)
        };
        return c(0.0 * (a.re * br + a.im * bi), 0.0 * (a.im * br - a.re * bi));
    }
    cdiv(a, b)
}

/// `a * b`, recovering the infinities of an infinite factor (C99 Annex G's rule,
/// applied whenever a part of the product is NaN while no input part is NaN).
fn cmul_g(a: C, b: C) -> C {
    let p = a * b;
    let any_nan = |z: C| z.re.is_nan() || z.im.is_nan();
    if !any_nan(p) || any_nan(a) || any_nan(b) {
        return p;
    }
    let boxed = |z: C| {
        if z.re.is_infinite() || z.im.is_infinite() {
            let r = if z.re.is_infinite() { 1.0 } else { 0.0 };
            let i = if z.im.is_infinite() { 1.0 } else { 0.0 };
            (c(f64::copysign(r, z.re), f64::copysign(i, z.im)), true)
        } else {
            (z, false)
        }
    };
    let (ab, ainf) = boxed(a);
    let (bb, binf) = boxed(b);
    if !(ainf || binf) {
        return p;
    }
    let q = ab * bb;
    c(f64::INFINITY * q.re, f64::INFINITY * q.im)
}

/// `x^w` for real `x > 0` and complex `w`, as libstdc++'s `std::pow(double, complex)`:
/// `polar(x^Re(w), Im(w) ln x)`.
fn rpow(x: f64, w: C) -> C {
    let r = x.powf(w.re);
    let t = w.im * x.ln();
    c(r * t.cos(), r * t.sin())
}

/// Complex log of the Euler–Maclaurin coefficient `B_{2n} / (2n)!` (`zeta_em_log_coeff`).
fn zeta_em_log_coeff(n: usize) -> C {
    let mut result = if n < 50 {
        c(ZETA_EM_LOG_ABS_COEFF_LOOKUP[n], 0.0)
    } else {
        // DLMF 24.11.1 for B_{2n} and Stirling for (2n)!.
        c(LN_2 - 2.0 * n as f64 * (2.0 * PI).ln(), 0.0)
    };
    if n.is_multiple_of(2) {
        result += c(0.0, PI);
    }
    result
}

/// `zeta_euler_maclaurin`: Euler–Maclaurin summation with logarithmized terms.
fn zeta_euler_maclaurin(z: C) -> C {
    if z == c(1.0, 0.0) {
        return cnan();
    }
    let n = (z.im.abs() / 4.0).max(50.0) as usize;
    let m = n;
    let mut result = c(0.0, 0.0);
    for i in 1..n {
        let term = rpow(i as f64, -z);
        if term.is_nan() {
            // `Im z ln i` overflowed or `Im z = ±∞`; xsf never leaves this loop
            return cnan();
        }
        result += term;
        if z.re > 1.0 && term.norm() / result.norm() <= f64::EPSILON {
            return result;
        }
    }
    let big_n = n as f64;
    // `N^-z/2 + N^(1-z)/(z - 1)`. xsf forms `N/(z - 1)` first, which overflows next to the pole
    // where the product does not. `z - 1` is exact there, and `N^(1-z)` is close to 1.
    let z1 = z - 1.0;
    let pole_term = if z1.norm() < 1e-20 {
        // 1/(z - 1) - ln N + O(z - 1), also where `(z - 1) ln N` is subnormal
        cdiv(c(1.0, 0.0), z1) - big_n.ln()
    } else {
        cdiv(rpow(big_n, -z1), z1)
    };
    result += rpow(big_n, -z) * 0.5 + pole_term;
    let mut log_poch = cln(z);
    let mut log_factor = -(z + 1.0) * big_n.ln();
    for k in 1..=m {
        let term = cexp(zeta_em_log_coeff(k) + log_factor + log_poch);
        result += term;
        // xsf compares with |result| alone; next to the pole that is the size of `1/(z - 1)` and
        // stops before the other component has converged.
        if term.norm() <= f64::EPSILON * result.norm().min(1.0) {
            return result;
        }
        log_poch += cln(z + (2 * k - 1) as f64) + cln(z + (2 * k) as f64);
        log_factor -= 2.0 * big_n.ln();
    }
    let mut error = cexp(zeta_em_log_coeff(m + 1) + log_factor + log_poch).norm();
    error *= cdiv(
        z + 2.0 * m as f64 + 1.0,
        c(z.re + 2.0 * m as f64 + 1.0, 0.0),
    )
    .norm();
    error /= result.norm();
    if error > 1e-1 {
        return cnan();
    }
    result
}

/// Borwein's `d_k / d_n`, `n = 50` (`zeta_borwein_coeff`).
const ZETA_BORWEIN_COEFF: [f64; 50] = [
    1.0555078361382878e-38,
    5.278594688527578e-35,
    4.4014687322044963e-32,
    1.467453546497519e-29,
    2.617862196688831e-27,
    2.900097799958025e-25,
    2.184440361492933e-23,
    1.1890977312913296e-21,
    4.8871396166872276e-20,
    1.5672253698802734e-18,
    4.022931234264572e-17,
    8.435973533351745e-16,
    1.469296379914116e-14,
    2.1548747054571902e-13,
    2.6919530537535124e-12,
    2.8925409162768484e-11,
    2.6957505693699856e-10,
    2.194772239130839e-09,
    1.57078229370057e-08,
    9.936187220749133e-08,
    5.581721578217702e-07,
    2.796271112037765e-06,
    1.253886254275813e-05,
    5.049261002939051e-05,
    0.00018312884459703666,
    0.0005997690328552426,
    0.0017780501082460968,
    0.004781802283665968,
    0.011690432287131671,
    0.026034302929535964,
    0.052922982472754856,
    0.09842471411648858,
    0.16789610796540344,
    0.26350429194768626,
    0.3819442810600665,
    0.5137731385068898,
    0.645292538541866,
    0.7625449322050362,
    0.8556063057019102,
    0.921056062886525,
    0.9616100580028147,
    0.9835905431606953,
    0.9939187229336753,
    0.9980782525166648,
    0.9994930141459889,
    0.999891478844585,
    0.9999819091990203,
    0.9999977981288319,
    0.9999998260580315,
    0.9999999933099243,
];

/// `zeta_borwein`: Algorithm 2 of Borwein (1995), with `den = 1 - 2^(1 - z)`.
fn zeta_borwein(z: C, den: C) -> C {
    let mut result = c(0.0, 0.0);
    for k in (0..50).rev() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let power = rpow((k + 1) as f64, z);
        let term = cdiv_g(c(sign * (ZETA_BORWEIN_COEFF[k] - 1.0), 0.0), power);
        result += term;
    }
    cdiv_g(result * -1.0, den)
}

/// Above this `|Im z|`, for `Re z < ZETA_BORWEIN_ANY_IM_RE`, the right half-plane uses
/// Euler–Maclaurin summation (xsf: above 50 only). The truncation error of Borwein's 50 terms
/// grows like `e^(π |Im z| / 2)` and falls with `Re z`: on `Re z = 1/2`, relative to
/// `max(|ζ|, 0.1)`, it is 2.3e-17 at 34, 3.1e-13 at 40 and 2.1e-8 at 50 (mpmath).
const ZETA_BORWEIN_MAX_IM: f64 = 34.0;

/// From this `Re z` on, Borwein's truncation error is below 3.1e-16 up to `|Im z| = 50`
/// (3.1e-16 at `6+50i`, 6.1e-19 at `8+50i`).
const ZETA_BORWEIN_ANY_IM_RE: f64 = 7.0;

/// Below this `|1 - 2^(1 - z)|` Borwein's quotient cancels: the divisor vanishes at
/// `z = 1 + 2πik/ln 2`, where the alternating sum does too (`k != 0`) or `ζ` has its pole.
const ZETA_BORWEIN_MIN_DIVISOR: f64 = 0.25;

/// `zeta_right_halfplane`: `Re(z) >= 0`.
fn zeta_right_halfplane(z: C) -> C {
    if z == c(1.0, 0.0) {
        return cnan();
    }
    let den = c(1.0, 0.0) - rpow(2.0, c(1.0, 0.0) - z);
    let t = z.im.abs();
    let truncated = t > 50.0 || (t > ZETA_BORWEIN_MAX_IM && z.re < ZETA_BORWEIN_ANY_IM_RE);
    if z.re < 50.0 && (truncated || den.norm() < ZETA_BORWEIN_MIN_DIVISOR) {
        if z.re >= 0.0 && z.re < 2.5 && z.im.abs() > 1e9 {
            return cnan();
        }
        return zeta_euler_maclaurin(z);
    }
    zeta_borwein(z, den)
}

/// `exppi`: `exp(π z)`.
fn exppi(z: C) -> C {
    let factor1 = c(real_cospi(z.im), real_sinpi(z.im));
    let factor2 = (PI * z.re).exp();
    factor1 * factor2
}

/// `logsinpi`: a logarithm (not necessarily principal) of `sin(π z)`.
fn logsinpi(z: C) -> C {
    let result = cln(sinpi_complex(z));
    // Upstream's test, kept as it is: it returns early only for a finite real and a
    // non-finite imaginary part.
    if result.re.is_finite() && !result.im.is_finite() {
        return result;
    }
    let j = c(0.0, 1.0);
    if z.im > 0.0 {
        return -j * PI * z + cln(cdiv(exppi(2.0 * z * j) - 1.0, 2.0 * j));
    }
    j * PI * z + cln(cdiv(c(1.0, 0.0) - exppi(-2.0 * z * j), 2.0 * j))
}

/// `zeta_reflection_factor_with_logs`: `2^z π^(z-1) sin(π z / 2) Γ(1 - z)` through logs.
fn zeta_reflection_factor_with_logs(z: C) -> C {
    let t1 = z * LN_2;
    let t2 = (z - 1.0) * LOGPI;
    let t3 = logsinpi(z / 2.0);
    let t4 = loggamma_complex(c(1.0, 0.0) - z);
    cexp(t1 + t2 + t3 + t4)
}

/// `zeta_reflection`: DLMF 25.4.2 `ζ(z) = 2 (2π)^(z-1) sin(π z / 2) Γ(1 - z) ζ(1 - z)`.
fn zeta_reflection(z: C) -> C {
    let mut factor =
        2.0 * rpow(2.0 * PI, z - 1.0) * sinpi_complex(z / 2.0) * gamma_complex(c(1.0, 0.0) - z);
    if !factor.re.is_finite() || !factor.im.is_finite() {
        factor = zeta_reflection_factor_with_logs(z);
    }
    let result = zeta_right_halfplane(c(1.0, 0.0) - z);
    if result == c(1.0, 0.0) {
        factor
    } else {
        // Deviation: libstdc++ gives NaN in one part of `(±∞, ±∞) · (1 + iδ)`.
        cmul_g(factor, result)
    }
}

/// Taylor coefficients at `z = 0` of `ζ(z) - 1/(z - 1)` (DLMF 25.2.4), degrees 13 down to 1.
const ZETA_REGULAR_TAYLOR_COEFF: [f64; 13] = [
    6.539904805891015e-14,
    -4.092582630415831e-14,
    -9.406895665666177e-12,
    1.4970075941901138e-10,
    -9.110164892314166e-10,
    -5.764675979949394e-09,
    1.6861582638922007e-07,
    -1.3011460139596242e-06,
    -1.940896320456038e-06,
    0.00012070049942883505,
    -0.000785194477042408,
    -0.0031782279542924255,
    0.08106146679532726,
];

/// Complex Riemann zeta function `ζ(z)` (`xsf/zeta.h`).
pub(crate) fn riemann_zeta_complex(z: C) -> C {
    if z.im == 0.0 {
        return c(super::zetac::riemann_zeta(z.re), 0.0);
    }
    if z.re >= 0.5 {
        return zeta_right_halfplane(z);
    }
    if z.norm() < 0.5 {
        let inv = cdiv(c(1.0, 0.0), z - 1.0);
        return c(-0.5, 0.0) + z * (inv + evalpoly(&ZETA_REGULAR_TAYLOR_COEFF, z));
    }
    zeta_reflection(z)
}

// ---------------------------------------------------------------------------
// lambertw.h
// ---------------------------------------------------------------------------

const EXPN1: f64 = 0.36787944117144232159553; // exp(-1)
const OMEGA: f64 = 0.56714329040978387299997; // W(1, 0)
const LAMBERTW_REAL_Z0: f64 = -0.36787944117144232160;

/// `lambertw_branchpt`: series for `W₀` about the branch point (Corless et al. 4.22).
fn lambertw_branchpt(z: C) -> C {
    const COEFFS: [f64; 3] = [-1.0 / 3.0, 1.0, -1.0];
    let p = (2.0 * (E * z + 1.0)).sqrt();
    evalpoly(&COEFFS, p)
}

/// `lambertw_pade0`: `(3, 2)` Padé approximant of `W₀` about `0`.
fn lambertw_pade0(z: C) -> C {
    const NUM: [f64; 3] = [12.85106382978723404255, 12.34042553191489361902, 1.0];
    const DENOM: [f64; 3] = [32.53191489361702127660, 14.34042553191489361702, 1.0];
    cdiv(z * evalpoly(&NUM, z), evalpoly(&DENOM, z))
}

/// `lambertw_asy`: two terms of the asymptotic series (Corless et al. 4.20).
fn lambertw_asy(z: C, k: i64) -> C {
    let w = cln(z) + c(0.0, 2.0 * PI * k as f64);
    w - cln(w)
}

/// Complex Lambert W, branch `k` (`xsf/lambertw.h`): Halley's iteration on
/// `w e^w = z` (Corless et al. 5.9) to relative step `tol`.
pub(crate) fn lambertw_complex(z: C, k: i64, tol: f64) -> C {
    if z.im == 0.0
        && ((k == 0 && z.re > LAMBERTW_REAL_Z0)
            || (k == -1 && z.re > LAMBERTW_REAL_Z0 && z.re < 0.0))
    {
        return c(super::lambertw::lambertw(z.re, k), 0.0);
    }
    if z.re.is_nan() || z.im.is_nan() {
        return z;
    }
    if z.re == f64::INFINITY {
        return z + c(0.0, 2.0 * PI * k as f64);
    }
    if z.re == f64::NEG_INFINITY {
        return -z + c(0.0, 2.0 * PI * k as f64 + PI);
    }
    if z == c(0.0, 0.0) {
        if k == 0 {
            return z;
        }
        return c(f64::NEG_INFINITY, 0.0);
    }
    if z == c(1.0, 0.0) && k == 0 {
        return c(OMEGA, 0.0);
    }

    if let Some(w) = crate::complex::misc_generic::lambertw_near_branch_point(z, k) {
        return w;
    }

    // xsf starts `k = -1` from `ln(-z)` for real `-1/e <= z < 0`; both routines above cover it.
    let mut w = if k == 0 {
        if (z + EXPN1).norm() < 0.3 {
            lambertw_branchpt(z)
        } else if -1.0 < z.re && z.re < 1.5 && z.im.abs() < 1.0 && -2.5 * z.im.abs() - 0.2 < z.re {
            lambertw_pade0(z)
        } else {
            lambertw_asy(z, k)
        }
    } else {
        lambertw_asy(z, k)
    };

    if w.re >= 0.0 {
        for _ in 0..100 {
            let ew = cexp(-w);
            let wewz = w - z * ew;
            let wn = w - cdiv(wewz, w + 1.0 - cdiv((w + 2.0) * wewz, 2.0 * w + 2.0));
            if (wn - w).norm() <= tol * wn.norm() {
                return wn;
            }
            w = wn;
        }
    } else {
        for _ in 0..100 {
            let ew = cexp(w);
            let wew = w * ew;
            let wewz = wew - z;
            let wn = w - cdiv(wewz, wew + ew - cdiv((w + 2.0) * wewz, 2.0 * w + 2.0));
            if (wn - w).norm() <= tol * wn.norm() {
                return wn;
            }
            w = wn;
        }
    }
    cnan()
}

// ---------------------------------------------------------------------------
// cpu/fresnel.h
// ---------------------------------------------------------------------------

/// `ffk`: modified Fresnel integrals `F±(x) = ∫_x^∞ e^{±it²} dt` and
/// `K±(x) = e^{∓i(x² + π/4)} F±(x) / √π`; `ks = 0` for `+`, `1` for `-`.
///
/// Deviation (see the module): the reflection for `x < 0` uses `Im F±(x)`.
pub(crate) fn ffk(ks: i32, x: f64) -> (C, C) {
    let eps: f64 = 1.0e-15;
    let pi: f64 = 3.141592653589793;
    let pp2: f64 = 1.2533141373155;
    let p2p: f64 = 0.7978845608028654;
    let sgn = if ks == 0 { 1.0 } else { -1.0 };

    let xa = x.abs();
    let x2 = x * x;
    let x4 = x2 * x2;
    let mut f = c(0.0, 0.0);
    let mut g = c(0.0, 0.0);

    if x == 0.0 {
        f.re = 0.5 * (0.5 * pi).sqrt();
        f.im = sgn * f.re;
        g = c(0.5, 0.0);
        return (f, g);
    }

    let c1;
    let s1;
    if xa <= 2.5 {
        let mut xr = p2p * xa;
        let mut cc = xr;
        for k in 1..=50 {
            let k = f64::from(k);
            xr = -0.5 * xr * (4.0 * k - 3.0) / k / (2.0 * k - 1.0) / (4.0 * k + 1.0) * x4;
            cc += xr;
            if (xr / cc).abs() < eps {
                break;
            }
        }
        let mut ss = p2p * xa * xa * xa / 3.0;
        xr = ss;
        for k in 1..=50 {
            let k = f64::from(k);
            xr = -0.5 * xr * (4.0 * k - 1.0) / k / (2.0 * k + 1.0) / (4.0 * k + 3.0) * x4;
            ss += xr;
            if (xr / ss).abs() < eps {
                break;
            }
        }
        c1 = cc;
        s1 = ss;
    } else if xa < 5.5 {
        let m = (42.0 + 1.75 * x2) as i32;
        let mut xsu = 0.0;
        let mut xc = 0.0;
        let mut xs = 0.0;
        let mut xf1 = 0.0;
        let mut xf0 = 1.0e-100;
        for k in (0..=m).rev() {
            let kf = f64::from(k);
            let xf = (2.0 * kf + 3.0) * xf0 / x2 - xf1;
            if k % 2 == 0 {
                xc += xf;
            } else {
                xs += xf;
            }
            xsu += (2.0 * kf + 1.0) * xf * xf;
            xf1 = xf0;
            xf0 = xf;
        }
        let xq = xsu.sqrt();
        let xw = p2p * xa / xq;
        c1 = xc * xw;
        s1 = xs * xw;
    } else {
        let mut xr = 1.0;
        let mut xf = 1.0;
        for k in 1..=12 {
            let k = f64::from(k);
            xr = -0.25 * xr * (4.0 * k - 1.0) * (4.0 * k - 3.0) / x4;
            xf += xr;
        }
        xr = 1.0 / (2.0 * xa * xa);
        let mut xg = xr;
        for k in 1..=12 {
            let k = f64::from(k);
            xr = -0.25 * xr * (4.0 * k + 1.0) * (4.0 * k - 1.0) / x4;
            xg += xr;
        }
        c1 = 0.5 + (xf * x2.sin() - xg * x2.cos()) / (2.0 * pi).sqrt() / xa;
        s1 = 0.5 - (xf * x2.cos() + xg * x2.sin()) / (2.0 * pi).sqrt() / xa;
        // K±(x) = (xg ± i xf) e^{∓iπ/4} / (2√π x), DLMF 7.5.10, 7.12.2, 7.12.3.
        g.re = (xf + xg) / (2.0 * (2.0 * pi).sqrt()) / xa;
        g.im = sgn * (xf - xg) / (2.0 * (2.0 * pi).sqrt()) / xa;
    }

    f.re = pp2 * (0.5 - c1);
    let fi0 = pp2 * (0.5 - s1);
    f.im = sgn * fi0;

    if xa < 5.5 {
        let xp = x2 + pi / 4.0;
        let cs = xp.cos();
        let ss = xp.sin();
        let xq2 = 1.0 / pi.sqrt();
        g.re = xq2 * (f.re * cs + fi0 * ss);
        g.im = sgn * xq2 * (fi0 * cs - f.re * ss);
    }

    if x < 0.0 {
        f.re = pp2 - f.re;
        // Upstream: `sgn * pp2 - f.re` (deviation, see the module).
        f.im = sgn * pp2 - f.im;
        g.re = x2.cos() - g.re;
        g.im = -sgn * x2.sin() - g.im;
    }
    (f, g)
}

// ---------------------------------------------------------------------------
// cpu/kelvin.h
// ---------------------------------------------------------------------------

/// `SPECFUN_ZCONVINF` on the real part: the sentinel `±1e300` becomes `±∞`.
fn zconvinf(z: C) -> C {
    if z.re == 1.0e300 {
        c(f64::INFINITY, z.im)
    } else if z.re == -1.0e300 {
        c(f64::NEG_INFINITY, z.im)
    } else {
        z
    }
}

/// `kelvin(x) = (ber + i bei, ker + i kei, ber' + i bei', ker' + i kei')` (`xsf/cpu/kelvin.h`).
/// For `x < 0`: `Be(x) = Be(-x)`, `Bep(x) = -Bep(-x)`, `Ke` and `Kep` are NaN.
pub(crate) fn kelvin(x: f64) -> (C, C, C, C) {
    let (xa, flag) = if x < 0.0 { (-x, true) } else { (x, false) };
    let k = klvna(xa);
    let be = zconvinf(c(k.ber, k.bei));
    let mut ke = zconvinf(c(k.ger, k.gei));
    let mut bep = zconvinf(c(k.der, k.dei));
    let mut kep = zconvinf(c(k.her, k.hei));
    if xa == f64::INFINITY {
        // Deviation, as the real `ker`/`kei`/`kerp`/`keip`: the limit `+0`, where xsf
        // computes `0 · ∞ = NaN`.
        ke = c(0.0, 0.0);
        kep = c(0.0, 0.0);
    }
    if flag {
        bep = -bep;
        ke = cnan();
        kep = cnan();
    }
    (be, ke, bep, kep)
}
