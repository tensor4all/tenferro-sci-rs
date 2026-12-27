//! `itj0y0`, `it2j0y0`, `iti0k0`, `it2i0k0` and `itairy` in the caller's arithmetic (#13).
//!
//! Written independently from the NIST DLMF, chapters 9 and 10; nothing is translated from xsf
//! or specfun. For `x > 0`, with `L = ln(x/2) + γ`, `p_k = (∓x²/4)^k/k!²` and `ζ = (2/3)x^(3/2)`:
//!
//! * **Maclaurin series** integrated term by term: `J_0`, `Y_0` for `x <= 2`, `K_0` for `x <= 1`,
//!   `I_0` (all terms positive) up to the asymptotic region, `Ai`, `Bi` of `±t` for `x <= 3/2`
//!   and the integral of `Bi(t)` (all terms positive) up to the Airy asymptotic region.
//! * **Laplace integrals** in the middle range. From `K_ν(z) = e^-z ∫_0^∞ e^(-zτ)
//!   cosh(ν acosh(1+τ)) / sqrt(τ(τ+2)) dτ` (10.32.8 with `t = 1 + τ`), integrating in `z` from `x`
//!   on and putting `τ = s²`:
//!   `∫_x^∞ K_ν = e^-x ∫_0^∞ e^(-x s²) 2 cosh(ν u) / ((1+s²) sqrt(s²+2)) ds`, `u = 2 asinh(s/√2)`,
//!   `∫_x^∞ K_0(t)/t dt = e^-x ∫_0^∞ e^(-x s²) 4 s asinh(s/√2) / (1+s²) ds`.
//!   With `z = -it` (10.27.8) the same hold for `H^(1)_ν`: `2 e^(ix) / (πi)` times the integral
//!   of `e^(-x s²)` against `2 cosh(ν u) / ((s²-i) sqrt(s²-2i))` or
//!   `4 s asinh(s sqrt(i/2)) / (s²-i)`, `u = 2 asinh(s sqrt(i/2))`.
//!   The integrands are even in `s` and analytic in a strip, so the trapezoidal rule converges
//!   geometrically; its weights are in `tables.rs`. There is no cancellation: the error is
//!   relative to the modulus `|∫_x^∞ H^(1)|`, the envelope of the oscillation.
//! * **Asymptotic expansions** (10.17.5, 10.40.1-2) integrated term by term ([`expansion`]).
//!
//! The pieces are assembled by `∫_0^∞ J_0 = 1`, `∫_0^∞ Y_0 = 0`, `∫_0^∞ K_0 = π/2`,
//! `∫_0^x (1-J_0)/t = L + ∫_x^∞ J_0/t`, `∫_0^∞ Ai = 1/3`, `∫_0^∞ Ai(-t) = 2/3` and
//! `∫_0^∞ Bi(-t) = 0` (9.10.11-12), and `Ai(x) = sqrt(x/3) K_(1/3)(ζ)/π`,
//! `Ai(-x) - i Bi(-x) = sqrt(x/3) e^(iπ/6) H^(1)_(1/3)(ζ)` (9.6).

// INVARIANT: generated two-word values retain their source precision.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
mod tables;

use astro_float_num::{BigFloat, Consts, Radix, RoundingMode, Sign};

use super::reduce::reduce_2pi;
use super::tables::EULER_GAMMA;
use super::{div, ln, mul, sqrt};
use crate::real::{c, k, Real};
use crate::Strategy;

/// The series of the integrals of `J_0` and `Y_0` are used up to here.
const SERIES_JY: f64 = 2.0;
/// The series of the integrals of `K_0` are used up to here.
const SERIES_K: f64 = 1.0;
/// The series of the integrals of `Ai`, `Bi` of `±t` are used up to here.
const SERIES_AIRY: f64 = 1.5;
/// `f64` sums every second node of the trapezoidal rule up to this `x`. With the step 2/25 the
/// error is about `(2π²/(h² x)) exp(-π²/(h² x))` for the integrals with a factor `t^-1`: below
/// `1e-18` here, above `ε` from `x = 38`.
const COARSE_NODES: f64 = 32.0;
/// `ζ` below this is reduced in two `f64` words (`f64` only).
const TWO_WORD_ZETA: f64 = 1048576.0;

/// The asymptotic expansions of the Bessel integrals are used above this `x`.
fn asymptotic_min<T: Real>() -> f64 {
    match T::STRATEGY {
        Strategy::F64Kernels => 40.0,
        Strategy::Adaptive => 80.0,
    }
}

/// The same for the Airy integrals: `ζ` is then above 40 or 80.
fn airy_asymptotic_min<T: Real>() -> f64 {
    match T::STRATEGY {
        Strategy::F64Kernels => 15.5,
        Strategy::Adaptive => 24.5,
    }
}

fn int<T: Real>(m: u32) -> T {
    k(f64::from(m))
}

/// `ln(x/2) + γ`.
fn log_term<T: Real>(x: T) -> T {
    ln(x) - T::LN_2() + c(EULER_GAMMA)
}

/// The relative error of `x²` (`f64` only; 0 where the square is not normal).
fn square_error<T: Real>(x: T) -> T {
    let x2 = x * x;
    if T::STRATEGY == Strategy::F64Kernels && x2.is_normal() {
        x.mul_add(x, -x2) / x2
    } else {
        T::zero()
    }
}

// ---------------------------------------------------------------------------
// Maclaurin series.
// ---------------------------------------------------------------------------

/// `(Σ p_k w_k, Σ p_k w_k (L - w_k - H_k))` with `p_k = (sign x²/4)^k/k!²`, `H_k` the harmonic
/// numbers, and `w_k = 1/(2k+1)` from `k = 0` (`over_t` false) or `1/(2k)` from `k = 1`.
fn bessel_series<T: Real>(x: T, sign: f64, over_t: bool, l: T) -> (T, T) {
    let z = x * x * k(0.25 * sign);
    let half = 0.5 * x.approx_f64();
    let (mut a, mut b) = if over_t {
        (T::zero(), T::zero())
    } else {
        (T::one(), l - T::one())
    };
    // Σ k p_k w_k, for the rounding error of z.
    let mut slope = T::zero();
    let mut p = T::one();
    let mut h = T::zero();
    for m in 1_u32..400 {
        let kf = int::<T>(m);
        p = p * z / (kf * kf);
        h = h + kf.recip();
        let w = if over_t {
            int::<T>(2 * m).recip()
        } else {
            int::<T>(2 * m + 1).recip()
        };
        let term = p * w;
        a = a + term;
        b = b + term * (l - w - h);
        slope = slope + kf * term;
        let size = term.abs() * (T::one() + l.abs() + h);
        if f64::from(m) > half && size <= T::epsilon() * k(0.0625) * a.abs() {
            break;
        }
    }
    (a + slope * square_error(x), b)
}

/// `(c1 F - c2 G, √3 (c1 F + c2 G))`, `F` and `G` the integrals from 0 to `y` of the solutions
/// of Airy's equation with `f(0) = 1, f'(0) = 0` and `g(0) = 0, g'(0) = 1` (DLMF 9.4.1-4).
fn airy_series<T: Real>(y: T) -> (T, T) {
    let y3 = y * y * y;
    let (mut a, mut b) = (T::one(), T::one());
    let (mut f, mut g) = (T::one(), k::<T>(0.5));
    let (mut fs, mut gs) = (T::zero(), T::zero());
    let size = y.abs().approx_f64();
    let turn = size * size.sqrt() / 3.0;
    for m in 1_u32..200 {
        a = a * y3 / int(3 * m * (3 * m - 1));
        b = b * y3 / int(3 * m * (3 * m + 1));
        let (s, t) = (a / int(3 * m + 1), b / int(3 * m + 2));
        f = f + s;
        g = g + t;
        fs = fs + int::<T>(m) * s;
        gs = gs + int::<T>(m) * t;
        if f64::from(m) > turn && a.abs() + b.abs() <= T::epsilon() * k(0.0625) * f.abs() {
            break;
        }
    }
    // The relative error of y³ (`f64` only), from the two products.
    if T::STRATEGY == Strategy::F64Kernels && y3.is_normal() {
        let y2 = y * y;
        let low = y.mul_add(y, -y2) * y;
        let delta = (y2.mul_add(y, -y3) + low) / y3;
        f = f + fs * delta;
        g = g + gs * delta;
    }
    let f = c::<T>(tables::AI_0) * (y * f);
    let g = c::<T>(tables::MINUS_AIP_0) * (y * (y * g));
    (f - g, k::<T>(3.0).sqrt() * (f + g))
}

// ---------------------------------------------------------------------------
// Laplace integrals by the trapezoidal rule.
// ---------------------------------------------------------------------------

/// Calls `f(j, exp(-x s_j²))` over the nodes, and returns the factor of the sum: `f64` takes
/// every second node while that is enough (the factor is then 2).
fn nodes<T: Real>(x: T, mut f: impl FnMut(usize, T)) -> T {
    let coarse = T::STRATEGY == Strategy::F64Kernels && x.approx_f64() <= COARSE_NODES;
    let step = if coarse { 2 } else { 1 };
    let unit = k::<T>(tables::PER_UNIT * tables::PER_UNIT);
    let cut = T::epsilon().approx_f64() * 2.0_f64.powi(-12);
    for j in (0..tables::K0.len()).step_by(step) {
        let e = (-(x * k((j * j) as f64) / unit)).exp();
        if e.approx_f64() < cut {
            break;
        }
        f(j, e);
    }
    k(step as f64)
}

/// `e^x` times the integral from `x` on, by a table of real weights.
fn laplace_real<T: Real>(x: T, table: &[(f64, f64)]) -> T {
    let mut sum = T::zero();
    let step = nodes(x, |j, e| sum = sum + e * c(table[j]));
    sum * step
}

/// Complex weights: real and imaginary part, each a double-double pair.
type ComplexWeights = [((f64, f64), (f64, f64))];

/// `∫_x^∞ H^(1)` (real and imaginary part) by a table of complex weights, given `sin x` and
/// `cos x`: `(2/(πi)) e^(ix) G`.
fn laplace_hankel<T: Real>(x: T, (s, cs): (T, T), table: &ComplexWeights) -> (T, T) {
    let (mut re, mut im) = (T::zero(), T::zero());
    let step = nodes(x, |j, e| {
        re = re + e * c(table[j].0);
        im = im + e * c(table[j].1);
    });
    let scale = T::FRAC_2_PI() * step;
    (scale * (s * re + cs * im), scale * (s * im - cs * re))
}

// ---------------------------------------------------------------------------
// Asymptotic expansions.
// ---------------------------------------------------------------------------

/// The sums over `j = 0, 1, 2, 3 (mod 4)` of `a_j v^j`, up to the smallest term, where
/// `a_j = c_j + (j - 1/2 + r) a_(j-1)`, `a_0 = 1`, and `c_j = Π_(i<=j) ((2i-1)² - 4ν²)/(8i)`
/// for `ν = 0` (`airy` false) or `1/3`. Then
/// `d/dx [e^(wx) x^(-1/2-r) Σ a_j (x w)^-j] = w e^(wx) x^(-1/2-r) Σ c_j (x w)^-j`
/// for `w = ±1, i`: the integrals of the expansions 10.17.5 and 10.40.1-2.
fn expansion<T: Real>(v: T, r: f64, airy: bool) -> [T; 4] {
    let mut cj = T::one();
    let mut a = T::one();
    let mut sums = [T::one(), T::zero(), T::zero(), T::zero()];
    for j in 1_u32..200 {
        let odd = (2 * j - 1) * (2 * j - 1);
        let (num, den) = if airy {
            (9 * odd - 4, 72 * j)
        } else {
            (odd, 8 * j)
        };
        cj = cj * v * int(num) / int(den);
        let next = cj + (int::<T>(j) - k(0.5 - r)) * v * a;
        if next >= a {
            break;
        }
        a = next;
        let slot = &mut sums[(j % 4) as usize];
        *slot = *slot + a;
        if a <= T::epsilon() * k(0.125) {
            break;
        }
    }
    sums
}

/// `Σ a_j v^j`.
fn growing<T: Real>(s: [T; 4]) -> T {
    s[0] + s[1] + s[2] + s[3]
}

/// `Σ (-1)^j a_j v^j`.
fn decaying<T: Real>(s: [T; 4]) -> T {
    s[0] - s[1] + s[2] - s[3]
}

/// `e^(i(x + π/4)) √2 Σ (-i)^j a_j v^j`, from `sin x` and `cos x`.
fn oscillating<T: Real>(sums: [T; 4], (s, cs): (T, T)) -> (T, T) {
    let (p, q) = (sums[0] - sums[2], sums[1] - sums[3]);
    ((cs - s) * p + (s + cs) * q, (s + cs) * p - (cs - s) * q)
}

/// `sin x` and `cos x` for every finite `x`.
fn sin_cos<T: Real>(x: T) -> (T, T) {
    match T::STRATEGY {
        Strategy::F64Kernels => x.sin_cos(),
        Strategy::Adaptive => reduce_2pi(x).sin_cos(),
    }
}

/// `∫_x^∞ H^(1)_0(t) t^-r dt` (`r` = 0 or 1) in the asymptotic region.
fn hankel_tail<T: Real>(x: T, over_t: bool, phase: (T, T)) -> (T, T) {
    let sums = expansion(div(T::one(), x), if over_t { 1.0 } else { 0.0 }, false);
    let (re, im) = oscillating(sums, phase);
    let norm = sqrt(T::PI()) * sqrt(x);
    let (re, im) = (div(re, norm), div(im, norm));
    if over_t {
        (div(re, x), div(im, x))
    } else {
        (re, im)
    }
}

/// `∫_x^∞ K_0(t) t^-r dt` in the asymptotic region.
fn k_tail<T: Real>(x: T, over_t: bool) -> T {
    let sums = expansion(div(T::one(), x), if over_t { 1.0 } else { 0.0 }, false);
    let mut v = div(sqrt(T::FRAC_PI_2()) * decaying(sums), sqrt(x));
    if over_t {
        v = div(v, x);
    }
    let e = (-x * k(0.5)).exp();
    mul(mul(v, e), e)
}

/// The expansion of `∫_0^x I_0(t) t^-r dt` for large `x`, without the constant.
fn i_head<T: Real>(x: T, over_t: bool) -> T {
    if x.approx_f64() > 800.0 {
        return T::infinity();
    }
    let sums = expansion(div(T::one(), x), if over_t { 1.0 } else { 0.0 }, false);
    let mut v = div(growing(sums), sqrt((T::PI() + T::PI()) * x));
    if over_t {
        v = div(v, x);
    }
    // exp(x) overflows before the integral does.
    let e = (x * k(0.5)).exp();
    mul(mul(v, e), e)
}

// ---------------------------------------------------------------------------
// ζ = (2/3) x^(3/2).
// ---------------------------------------------------------------------------

fn big<T: Real>(x: T, p: usize) -> BigFloat {
    let hi = x.approx_f64();
    let lo = (x - T::from_dd(hi, 0.0)).approx_f64();
    BigFloat::from_f64(hi, p).add(&BigFloat::from_f64(lo, p), p, RoundingMode::ToEven)
}

/// The leading 192 bits of `v`, rounded into `T` (NaN if the conversion fails).
fn narrow<T: Real>(v: &BigFloat, consts: &mut Consts) -> T {
    let Ok((sign, digits, exp)) = v.convert_to_radix(Radix::Bin, RoundingMode::ToEven, consts)
    else {
        return T::nan();
    };
    let mut out = T::zero();
    for (j, chunk) in digits.chunks(48).take(4).enumerate() {
        let n = chunk.iter().fold(0_u64, |a, &b| (a << 1) | u64::from(b));
        let shift = exp - (j * 48 + chunk.len()) as i32;
        // In two steps, so that neither power of two leaves the range of f64.
        let value = n as f64 * 2.0_f64.powi(shift / 2) * 2.0_f64.powi(shift - shift / 2);
        out = out + T::from_dd(value, 0.0);
    }
    if sign == Sign::Neg {
        -out
    } else {
        out
    }
}

/// `v` as a value of `T` and what that leaves over.
fn words<T: Real>(v: &BigFloat, p: usize, consts: &mut Consts) -> (T, T) {
    let hi: T = narrow(v, consts);
    let rest = v.sub(&big(hi, p), p, RoundingMode::ToEven);
    (hi, narrow(&rest, consts))
}

/// `ζ` in multiprecision, modulo `2π` if `reduce`, as two words. With
/// `p = ceil(3/2 log2 x) + 256` the discarded absolute bits of the phase are below `2^-200`.
fn zeta_big<T: Real>(x: T, reduce: bool) -> (T, T) {
    let e = ((x.approx_f64().to_bits() >> 52) & 0x7ff) as i32 - 1022;
    let p = (e.max(0) * 3 / 2 + 256) as usize;
    let Ok(mut consts) = Consts::new() else {
        return (T::nan(), T::nan());
    };
    let even = RoundingMode::ToEven;
    let z = big(x, p);
    let mut zeta = z
        .sqrt(p, even)
        .mul(&z, p, even)
        .mul(&BigFloat::from_f64(2.0, p), p, even)
        .div(&BigFloat::from_f64(3.0, p), p, even);
    if reduce {
        let pi = consts.pi(p, even);
        zeta = zeta.rem(&pi.mul(&BigFloat::from_f64(2.0, p), p, even));
    }
    words(&zeta, p, &mut consts)
}

/// `ζ` as a value and a correction, for `ζ` within the range of `f64`.
fn zeta<T: Real>(x: T) -> (T, T) {
    let xf = x.approx_f64();
    if T::STRATEGY == Strategy::Adaptive || xf * xf.sqrt() > TWO_WORD_ZETA {
        return zeta_big(x, false);
    }
    let s = x.sqrt();
    let s_low = (-s).mul_add(s, x) / (s + s);
    let p = x * s;
    let p_low = x.mul_add(s, -p) + x * s_low;
    let three = k::<T>(3.0);
    let h = (p + p) / three;
    let l = ((-three).mul_add(h, p + p) + (p_low + p_low)) / three;
    (h, l)
}

/// `sin ζ` and `cos ζ` for every finite `x`.
fn zeta_sin_cos<T: Real>(x: T) -> (T, T) {
    let xf = x.approx_f64();
    let (h, l) = if T::STRATEGY == Strategy::Adaptive || xf * xf.sqrt() > TWO_WORD_ZETA {
        zeta_big(x, true)
    } else {
        zeta(x)
    };
    let (s, cs) = h.sin_cos();
    (s + l * cs, cs - l * s)
}

// ---------------------------------------------------------------------------
// The integrals.
// ---------------------------------------------------------------------------

/// `(∫_0^x J_0, ∫_0^x Y_0)`.
pub(crate) fn itj0y0<T: Real>(x: T) -> (T, T) {
    let a = x.abs();
    let af = a.approx_f64();
    let (j, y) = if x.is_nan() {
        return (x, x);
    } else if x == T::zero() {
        return (x, T::zero());
    } else if a.is_infinite() {
        (T::one(), T::zero())
    } else if af <= SERIES_JY {
        let (s, t) = bessel_series(a, -1.0, false, log_term(a));
        (a * s, a * (T::FRAC_2_PI() * t))
    } else {
        let (re, im) = if af <= asymptotic_min::<T>() {
            laplace_hankel(a, sin_cos(a), &tables::H0)
        } else {
            hankel_tail(a, false, sin_cos(a))
        };
        (T::one() - re, -im)
    };
    if x < T::zero() {
        (-j, T::nan())
    } else {
        (j, y)
    }
}

/// `(∫_0^x (1 - J_0(t))/t, ∫_x^∞ Y_0(t)/t)`.
pub(crate) fn it2j0y0<T: Real>(x: T) -> (T, T) {
    let a = x.abs();
    let af = a.approx_f64();
    let (j, y) = if x.is_nan() {
        return (x, x);
    } else if x == T::zero() {
        return (T::zero(), T::neg_infinity());
    } else if a.is_infinite() {
        (T::infinity(), T::zero())
    } else if af <= SERIES_JY {
        let l = log_term(a);
        let (s, t) = bessel_series(a, -1.0, true, l);
        (-s, T::PI() / k(6.0) - T::FRAC_2_PI() * (l * l * k(0.5) + t))
    } else {
        let (re, im) = if af <= asymptotic_min::<T>() {
            laplace_hankel(a, sin_cos(a), &tables::H1)
        } else {
            hankel_tail(a, true, sin_cos(a))
        };
        (log_term(a) + re, im)
    };
    (j, if x < T::zero() { T::nan() } else { y })
}

/// `(∫_0^x I_0, ∫_0^x K_0)`.
pub(crate) fn iti0k0<T: Real>(x: T) -> (T, T) {
    let a = x.abs();
    let af = a.approx_f64();
    if x.is_nan() {
        return (x, x);
    }
    if x == T::zero() {
        return (x, T::zero());
    }
    let i = if a.is_infinite() {
        T::infinity()
    } else if af <= asymptotic_min::<T>() {
        a * bessel_series(a, 1.0, false, T::zero()).0
    } else {
        i_head(a, false)
    };
    if x < T::zero() {
        return (-i, T::nan());
    }
    let kk = if a.is_infinite() {
        T::FRAC_PI_2()
    } else if af <= SERIES_K {
        -(a * bessel_series(a, 1.0, false, log_term(a)).1)
    } else {
        let tail = if af <= asymptotic_min::<T>() {
            (-a).exp() * laplace_real(a, &tables::K0)
        } else {
            k_tail(a, false)
        };
        T::FRAC_PI_2() - tail
    };
    (i, kk)
}

/// `(∫_0^x (I_0(t) - 1)/t, ∫_x^∞ K_0(t)/t)`.
pub(crate) fn it2i0k0<T: Real>(x: T) -> (T, T) {
    let a = x.abs();
    let af = a.approx_f64();
    if x.is_nan() {
        return (x, x);
    }
    if x == T::zero() {
        return (T::zero(), T::infinity());
    }
    let i = if a.is_infinite() {
        T::infinity()
    } else if af <= asymptotic_min::<T>() {
        bessel_series(a, 1.0, true, T::zero()).0
    } else {
        // The constant of the expansion is -(ln(x/2) + γ).
        let head = i_head(a, true);
        if head.is_finite() {
            head - log_term(a)
        } else {
            head
        }
    };
    if x < T::zero() {
        return (i, T::nan());
    }
    let kk = if a.is_infinite() {
        T::zero()
    } else if af <= SERIES_K {
        let l = log_term(a);
        T::PI() * T::PI() / k(24.0) + l * l * k(0.5) + bessel_series(a, 1.0, true, l).1
    } else if af <= asymptotic_min::<T>() {
        (-a).exp() * laplace_real(a, &tables::K1)
    } else {
        k_tail(a, true)
    };
    (i, kk)
}

/// `(∫_0^a Ai(t), ∫_0^a Bi(t), ∫_0^a Ai(-t), ∫_0^a Bi(-t))` for `a > 0`.
fn airy_positive<T: Real>(a: T) -> (T, T, T, T) {
    let third = T::one() / k(3.0);
    let two_thirds = k::<T>(2.0) / k(3.0);
    let af = a.approx_f64();
    if a.is_infinite() {
        return (third, T::infinity(), two_thirds, T::zero());
    }
    if af <= SERIES_AIRY {
        let (apt, bpt) = airy_series(a);
        let (m, n) = airy_series(-a);
        return (apt, bpt, -m, -n);
    }
    let sqrt3 = k::<T>(3.0).sqrt();
    if af <= airy_asymptotic_min::<T>() {
        let (h, l) = zeta(a);
        let tail = (-h).exp() * (T::one() - l) * laplace_real(h, &tables::KA);
        let apt = third - tail / (T::PI() * sqrt3);
        let bpt = airy_series(a).1;
        let (re, im) = laplace_hankel(h, zeta_sin_cos(a), &tables::HA);
        return (apt, bpt, two_thirds - re / sqrt3, im / sqrt3);
    }
    // 1/ζ, without forming ζ, which overflows for large a.
    let root = sqrt(a);
    let v = div(div(k::<T>(1.5), a), root);
    // a^(-3/4).
    let power = div(T::one(), root * sqrt(root));
    let sums = expansion(v, 0.0, true);
    let (apt, bpt) = if af > 200.0 {
        (third, T::infinity())
    } else {
        let (h, l) = zeta(a);
        let tail = sqrt(T::FRAC_PI_2() * v) * (-h).exp() * decaying(sums);
        let e = (h * k(0.5)).exp();
        let value = div(power, sqrt(T::PI())) * growing(sums) * (T::one() + l);
        (third - tail / (T::PI() * sqrt3), mul(mul(value, e), e))
    };
    let (re, im) = oscillating(sums, zeta_sin_cos(a));
    let norm = div(power, sqrt(T::PI() + T::PI()));
    (apt, bpt, two_thirds - re * norm, im * norm)
}

/// `(∫_0^x Ai(t), ∫_0^x Bi(t), ∫_0^x Ai(-t), ∫_0^x Bi(-t))`.
pub(crate) fn itairy<T: Real>(x: T) -> (T, T, T, T) {
    if x.is_nan() || x == T::zero() {
        return (x, x, x, x);
    }
    let (apt, bpt, ant, bnt) = airy_positive(x.abs());
    if x < T::zero() {
        (-ant, -bnt, -apt, -bpt)
    } else {
        (apt, bpt, ant, bnt)
    }
}
