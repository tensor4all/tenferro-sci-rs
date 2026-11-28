//! The error-function family for the precision-adaptive strategy: `erf`, `erfc`,
//! `erfcx`, `erfi`, the Dawson integral, the normal CDF and its logarithm, the
//! inverses `erfinv`, `erfcinv`, `ndtri`, `ndtri_exp`, and the Fresnel integrals.
//!
//! Written independently from the NIST Digital Library of Mathematical
//! Functions (DLMF); no code was translated:
//!
//! * `erf` for `|x| < 1.5`: DLMF 7.6.2, `erf x = (2/√π) x e^{-x²} Σ 2^n x^{2n}/(2n+1)!!`
//!   (positive terms, no cancellation).
//! * `erfc`, `erfcx` for `x >= 1.5`: the even part (J-fraction) of the continued
//!   fraction DLMF 7.9.2, `erfc z = z e^{-z²}/√π / (z² + 1/2 − (1·2/4)/(z² + 5/2 −
//!   (3·4/4)/(z² + 9/2 − …)))`, evaluated forwards with the modified Lentz method
//!   (163 terms at 1.5, 7 at 27 for 2^-107); `erfc = 1 - erf` below 1.5.
//! * `erfi`, Dawson for `|x| <= 8.75`: the series `D(x) = e^{-x²} Σ x^{2n+1}/(n!(2n+1))`,
//!   `erfi x = (2/√π) Σ x^{2n+1}/(n!(2n+1))` (DLMF 7.6.1 with `z = ix`, 7.2.5); beyond,
//!   the asymptotic series `D(x) ~ 1/(2x) Σ (2n-1)!!/(2x²)^n` (DLMF 7.12.1 with 7.5.1),
//!   summed while its terms decrease; its smallest term is about `e^{-x²} < 2^-110`.
//! * Inverses: Newton's method (DLMF 3.8.4) from the `f64` kernel's value, on
//!   `erf z - y` for `|y| <= 1/2` and on `ln erfc z - ln y = ln erfcx z - z² - ln y`
//!   (derivative `-2/(√π erfcx z)`, DLMF 7.10) otherwise, so that tiny `y` keeps its
//!   precision.
//! * Fresnel integrals: the power series DLMF 7.6.4 and 7.6.6 for `|x| <= 1.5`;
//!   beyond, `C(x) + i S(x) = (1+i)/2 erf ζ`, `ζ = (√π/2)(1 - i) x` (DLMF 7.5.7 with 7.2.5),
//!   with complex `erfc ζ` from the same continued fraction and `e^{-ζ²} = e^{iπx²/2}`;
//!   for `|x| > 2^27` the leading terms of DLMF 7.5.3–4 and 7.12.2–3.
//!
//! `x²` of a double-double `x = h + l` is split as `p + r` with `p = fl(h²)` and
//! `r = (h² - p) + l (x + h)` exactly enough, so that `e^{±x²}` and the phase
//! `πx²/2` keep their relative accuracy for large `x` (`exp_sq`, `phase_half_sq`).

use super::elementary::{cospi, expm1, log1p, sinpi};
use super::{add, div, ln, mul};
use crate::real::{k, Real};

/// Where `erf`, `erfc`, `erfcx` and the Fresnel integrals switch from their series
/// to the continued fraction.
const SERIES_MAX: f64 = 1.5;
/// Where `erfi` and the Dawson integral switch from the series to the asymptotic series.
const DAWSON_SERIES_MAX: f64 = 8.75;
/// Iteration cap of the continued fractions (the slowest case needs about 200).
const CF_MAX_TERMS: usize = 5000;
/// Iteration cap of the Newton refinements (two or three steps converge).
const NEWTON_MAX: usize = 10;

/// `1/√π`.
fn frac_1_sqrt_pi<T: Real>() -> T {
    T::FRAC_2_SQRT_PI() / k::<T>(2.0)
}

/// `x² = p + r` with `p = fl(h²)` an `f64` and `r` the rest, for `x = h + l`.
fn sq_parts<T: Real>(x: T) -> (f64, T) {
    let h = x.approx_f64();
    let p = h * h;
    if !p.is_finite() {
        return (p, T::zero());
    }
    let e = h.mul_add(h, -p); // exact
    let l = x - k::<T>(h); // exact
    (p, k::<T>(e) + l * (x + k::<T>(h)))
}

/// `e^{-s x²}` (`neg`) or `e^{s x²}` for `s` = 1 or 1/2, through [`sq_parts`]. Below
/// `e^-700` it squares `e^{-s x²/2}`, because `Df64::exp` flushes results below
/// `e^-709.78` to zero.
fn exp_sq<T: Real>(x: T, s: f64, neg: bool) -> T {
    if x.is_nan() {
        return x;
    }
    let (p, r) = sq_parts(x);
    let sp = s * p;
    if !sp.is_finite() || sp > 1500.0 {
        return if neg { T::zero() } else { T::infinity() };
    }
    let arg_r = k::<T>(s) * r;
    let (a, b) = if neg { (-sp, -arg_r) } else { (sp, arg_r) };
    let er = b.exp();
    if a < -700.0 {
        let half = k::<T>(a / 2.0).exp();
        return mul(mul(half, half), er);
    }
    if a > 700.0 {
        let half = k::<T>(a / 2.0).exp();
        return mul(mul(half, er), half);
    }
    k::<T>(a).exp() * er
}

/// `c e^{x²}`, finite as long as the product is (also for `x² > 709.78`).
fn scaled_exp_sq<T: Real>(x: T, c: T) -> T {
    let (p, r) = sq_parts(x);
    if !p.is_finite() || p > 1500.0 {
        return T::infinity().copysign(c);
    }
    let half = k::<T>(p / 2.0).exp();
    mul(mul(mul(half, c), r.exp()), half)
}

/// `x²/2` reduced modulo 2, exact for `f64` `x` and to a few units of `2^-105 x²`
/// otherwise; `None` if `x²` overflows.
fn phase_half_sq<T: Real>(x: T) -> Option<T> {
    let (p, r) = sq_parts(x);
    if !p.is_finite() {
        return None;
    }
    // p/2 is exact, and so is its remainder modulo 2 in f64.
    Some(k::<T>((p / 2.0) % 2.0) + r / k::<T>(2.0))
}

/// `Σ_{n>=0} (2u)^n / (2n+1)!!` (DLMF 7.6.2 without `(2/√π) x e^{-x²}`).
fn erf_sum<T: Real>(u: T) -> T {
    let eps = T::epsilon();
    let two_u = k::<T>(2.0) * u;
    let mut term = T::one();
    let mut sum = T::one();
    for n in 1..CF_MAX_TERMS {
        term = term * two_u / k::<T>((2 * n + 1) as f64);
        sum = sum + term;
        if term <= eps * sum {
            break;
        }
    }
    sum
}

/// `erf t` for `|t| < 1.5`, given `t2 = t²` and `e = e^{-t²}`.
fn erf_small<T: Real>(t: T, t2: T, e: T) -> T {
    T::FRAC_2_SQRT_PI() * t * e * erf_sum(t2)
}

/// The denominator `K(u) = u + 1/2 − (1·2/4)/(u + 5/2 − (3·4/4)/(u + 9/2 − …))` of the
/// continued fraction `erfc t = t e^{-t²}/(√π K(t²))`, by the modified Lentz method.
fn erfc_cf<T: Real>(u: T) -> T {
    let eps = T::epsilon();
    let tiny = k::<T>(1e-300);
    let half = k::<T>(0.5);
    let mut f = u + half;
    let mut c = f;
    let mut d = T::zero();
    for n in 1..CF_MAX_TERMS {
        let nf = n as f64;
        let a = k::<T>(-(2.0 * nf - 1.0) * (2.0 * nf) / 4.0);
        let b = u + k::<T>(2.0 * nf) + half;
        d = b + a * d;
        if d == T::zero() {
            d = tiny;
        }
        d = T::one() / d;
        c = b + a / c;
        if c == T::zero() {
            c = tiny;
        }
        let delta = c * d;
        f = f * delta;
        if (delta - T::one()).abs() <= eps {
            break;
        }
    }
    f
}

/// `erfcx t` for `t >= 1.5`.
fn erfcx_large<T: Real>(t: T) -> T {
    if t.approx_f64() > 2.0_f64.powi(27) {
        // K(t²) = t² + 1/2 + O(t^-2): erfcx t = (1 - 1/(2t²) + O(t^-4)) / (√π t).
        let inv = div(T::one(), t);
        let corr = T::one() - k::<T>(0.5) * inv * inv;
        return mul(frac_1_sqrt_pi::<T>() * corr, inv);
    }
    t * frac_1_sqrt_pi::<T>() / erfc_cf(t * t)
}

/// `erfcx t` for `t >= 0`, given `t2 = t²` and `ep = e^{t²}` (used below 1.5 only).
fn erfcx_pos<T: Real>(t: T, t2: T, ep: impl Fn() -> T) -> T {
    if t.approx_f64() >= SERIES_MAX {
        erfcx_large(t)
    } else {
        // e^{t²} erfc t = e^{t²} - (2/√π) t Σ.
        ep() - T::FRAC_2_SQRT_PI() * t * erf_sum(t2)
    }
}

/// `erfc t` for `t >= 0`, given `t2 = t²` and `e = e^{-t²}` (computed lazily).
fn erfc_pos<T: Real>(t: T, t2: T, e: impl Fn() -> T) -> T {
    if t.approx_f64() < SERIES_MAX {
        return T::one() - erf_small(t, t2, e());
    }
    let e = e();
    if e == T::zero() {
        return T::zero();
    }
    e * t * frac_1_sqrt_pi::<T>() / erfc_cf(t2)
}

/// The error function.
pub(crate) fn erf<T: Real>(x: T) -> T {
    if x.is_nan() || x == T::zero() {
        return x;
    }
    if x.is_infinite() {
        return T::one().copysign(x);
    }
    let a = x.abs();
    if a.approx_f64() < SERIES_MAX {
        return erf_small(x, x * x, exp_sq(x, 1.0, true));
    }
    let v = T::one() - erfc_pos(a, a * a, || exp_sq(a, 1.0, true));
    v.copysign(x)
}

/// The complementary error function.
pub(crate) fn erfc<T: Real>(x: T) -> T {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x > T::zero() { T::zero() } else { k(2.0) };
    }
    let a = x.abs();
    let v = erfc_pos(a, a * a, || exp_sq(a, 1.0, true));
    if x < T::zero() {
        k::<T>(2.0) - v
    } else {
        v
    }
}

/// `erfcx x = e^{x²} erfc x`.
pub(crate) fn erfcx<T: Real>(x: T) -> T {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x > T::zero() {
            T::zero()
        } else {
            T::infinity()
        };
    }
    let a = x.abs();
    let pos = erfcx_pos(a, a * a, || exp_sq(a, 1.0, false));
    if x >= T::zero() {
        pos
    } else {
        // erfcx(-a) = 2 e^{a²} - erfcx(a).
        let two_e = scaled_exp_sq(a, k(2.0));
        if two_e.is_infinite() {
            two_e
        } else {
            two_e - pos
        }
    }
}

/// `Σ_{n>=0} u^n / (n! (2n+1))`, so that `erfi x = (2/√π) x Σ` and `D(x) = x e^{-x²} Σ`.
fn erfi_sum<T: Real>(u: T) -> T {
    let eps = T::epsilon();
    let mut term = T::one(); // u^n / n!
    let mut sum = T::one();
    for n in 1..CF_MAX_TERMS {
        let nf = n as f64;
        term = term * u / k::<T>(nf);
        let t = term / k::<T>(2.0 * nf + 1.0);
        sum = sum + t;
        if nf > u.approx_f64() && t <= eps * sum {
            break;
        }
    }
    sum
}

/// `D(a)` for `a > 8.75` from its asymptotic series, summed while the terms decrease.
fn dawson_asymptotic<T: Real>(a: T) -> T {
    if a.approx_f64() > 2.0_f64.powi(500) {
        // D(a) = (1 + O(a^-2)) / (2a).
        return div(k(0.5), a);
    }
    let eps = T::epsilon();
    let v = T::one() / (k::<T>(2.0) * a * a);
    let mut term = T::one();
    let mut sum = T::one();
    for n in 1..CF_MAX_TERMS {
        let next = term * k::<T>((2 * n - 1) as f64) * v;
        if next >= term {
            break;
        }
        term = next;
        sum = sum + term;
        if term <= eps * sum {
            break;
        }
    }
    sum / (k::<T>(2.0) * a)
}

/// The imaginary error function `erfi x = -i erf(ix)`.
pub(crate) fn erfi<T: Real>(x: T) -> T {
    if x.is_nan() || x == T::zero() || x.is_infinite() {
        return x;
    }
    let a = x.abs();
    if a.approx_f64() <= DAWSON_SERIES_MAX {
        return T::FRAC_2_SQRT_PI() * x * erfi_sum(x * x);
    }
    // erfi a = (2/√π) e^{a²} D(a).
    let v = scaled_exp_sq(a, T::FRAC_2_SQRT_PI() * dawson_asymptotic(a));
    v.copysign(x)
}

/// The Dawson integral `D(x) = e^{-x²} ∫_0^x e^{t²} dt`.
pub(crate) fn dawsn<T: Real>(x: T) -> T {
    if x.is_nan() || x == T::zero() {
        return x;
    }
    if x.is_infinite() {
        return T::zero().copysign(x);
    }
    let a = x.abs();
    if a.approx_f64() <= DAWSON_SERIES_MAX {
        return x * exp_sq(x, 1.0, true) * erfi_sum(x * x);
    }
    dawson_asymptotic(a).copysign(x)
}

/// The standard normal CDF `Φ(x) = erfc(-x/√2)/2`.
pub(crate) fn ndtr<T: Real>(x: T) -> T {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x > T::zero() { T::one() } else { T::zero() };
    }
    let t = x * T::FRAC_1_SQRT_2();
    let t2 = mul(x, x) / k::<T>(2.0);
    let a = t.abs();
    if a.approx_f64() < SERIES_MAX {
        return k::<T>(0.5) + k::<T>(0.5) * erf_small(t, t2, exp_sq(x, 0.5, true));
    }
    let tail = erfc_pos(a, t2, || exp_sq(x, 0.5, true)) / k::<T>(2.0);
    if x < T::zero() {
        tail
    } else {
        T::one() - tail
    }
}

/// `ln Φ(x)`: `ln(erfcx(-x/√2)/2) - x²/2` for `x < -1`, `log1p(-erfc(x/√2)/2)` otherwise.
pub(crate) fn log_ndtr<T: Real>(x: T) -> T {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x > T::zero() { -T::zero() } else { x };
    }
    let t = x * T::FRAC_1_SQRT_2();
    // x² overflows from |x| = 2^512 on while t² = x²/2 may not.
    let t2 = if x.abs().approx_f64() > 2.0_f64.powi(500) {
        mul(t, t)
    } else {
        mul(x, x) / k::<T>(2.0)
    };
    if x < -T::one() {
        let a = -t;
        let e = erfcx_pos(a, t2, || exp_sq(x, 0.5, false));
        return add(ln(e / k::<T>(2.0)), -t2);
    }
    let a = t.abs();
    let c = if t >= T::zero() {
        erfc_pos(a, t2, || exp_sq(x, 0.5, true))
    } else {
        // t in [-1/√2, 0): erfc t = 1 + erf|t|.
        T::one() + erf_small(a, t2, exp_sq(x, 0.5, true))
    };
    if c == T::zero() {
        return -T::zero();
    }
    log1p(-c / k::<T>(2.0))
}

/// Newton's method for `erf z = y`, `|y| <= 1/2`, from the `f64` value `z0`.
fn erfinv_newton<T: Real>(y: T, z0: f64) -> T {
    let eps = T::epsilon();
    let mut z = k::<T>(z0);
    for _ in 0..NEWTON_MAX {
        let dz = (erf(z) - y) / (T::FRAC_2_SQRT_PI() * exp_sq(z, 1.0, true));
        z = z - dz;
        if dz.abs() <= eps * z.abs() {
            break;
        }
    }
    z
}

/// Newton's method for `ln erfc z = l` (`l <= ln 1/2`, so `z >= 0.47`), from `z0`:
/// `g(z) = ln erfcx z - z² - l`, `g'(z) = -2/(√π erfcx z)`.
fn erfcinv_log<T: Real>(l: T, z0: f64) -> T {
    let eps = T::epsilon();
    let mut z = k::<T>(z0);
    if l.approx_f64() < -1e300 {
        // z² ≈ -l is close to f64::MAX: iterate z = √(ln erfcx z - l) instead, which
        // never forms z² and contracts by about 1/(2z²) per step.
        for _ in 0..NEWTON_MAX {
            let next = (ln(erfcx_large(z)) - l).sqrt();
            let done = (next - z).abs() <= eps * next;
            z = next;
            if done {
                break;
            }
        }
        return z;
    }
    for _ in 0..NEWTON_MAX {
        let e = erfcx_pos(z, z * z, || exp_sq(z, 1.0, false));
        let g = add(ln(e) - mul(z, z), -l);
        let dz = g * e / (k::<T>(2.0) * frac_1_sqrt_pi::<T>());
        z = z + dz;
        if dz.abs() <= eps * z.abs() {
            break;
        }
    }
    z
}

/// The inverse error function on `-1 < y < 1`.
pub(crate) fn erfinv<T: Real>(y: T) -> T {
    if y.is_nan() || y == T::zero() {
        return y;
    }
    let a = y.abs();
    if a > T::one() {
        return T::nan();
    }
    if a == T::one() {
        return T::infinity().copysign(y);
    }
    if a.approx_f64() <= 0.5 {
        return erfinv_newton(y, crate::xsf::erfinv::erfinv(y.approx_f64()));
    }
    // erf z = |y| <=> erfc z = 1 - |y| (exact).
    let q = T::one() - a;
    erfcinv_log(ln(q), crate::xsf::erfinv::erfcinv(q.approx_f64())).copysign(y)
}

/// The inverse complementary error function on `0 < y < 2`.
pub(crate) fn erfcinv<T: Real>(y: T) -> T {
    if y.is_nan() {
        return y;
    }
    let two = k::<T>(2.0);
    if y < T::zero() || y > two {
        return T::nan();
    }
    if y == T::zero() {
        return T::infinity();
    }
    if y == two {
        return T::neg_infinity();
    }
    let h = y.approx_f64();
    if h <= 0.5 {
        erfcinv_log(ln(y), crate::xsf::erfinv::erfcinv(h))
    } else if h < SERIES_MAX {
        // erfc⁻¹(y) = -erf⁻¹(y - 1), with `y - 1` exact; -0 at y = 1, as xsf.
        let w = y - T::one();
        if w == T::zero() {
            return -T::zero();
        }
        -erfinv(w)
    } else {
        // erfc⁻¹(y) = -erfc⁻¹(2 - y), with `2 - y` exact.
        let q = two - y;
        -erfcinv_log(ln(q), crate::xsf::erfinv::erfcinv(q.approx_f64()))
    }
}

/// The inverse of the standard normal CDF: `Φ⁻¹(p) = -√2 erfc⁻¹(2p)`.
pub(crate) fn ndtri<T: Real>(p: T) -> T {
    if p.is_nan() {
        return p;
    }
    if p == T::zero() {
        return T::neg_infinity();
    }
    if p == T::one() {
        return T::infinity();
    }
    if p < T::zero() || p > T::one() {
        return T::nan();
    }
    let z = erfcinv(k::<T>(2.0) * p);
    if z == T::zero() {
        return T::zero();
    }
    -(T::SQRT_2() * z)
}

/// The inverse of `ln Φ`: the `x` with `ln Φ(x) = y`, `y <= 0`.
pub(crate) fn ndtri_exp<T: Real>(y: T) -> T {
    if y.is_nan() {
        return y;
    }
    if y > T::zero() {
        return T::nan();
    }
    if y == T::zero() {
        return T::infinity();
    }
    if y.is_infinite() {
        return y;
    }
    let h = y.approx_f64();
    if h <= -core::f64::consts::LN_2 * 2.0 {
        // p = e^y <= 1/4: x = -√2 z with ln erfc z = y + ln 2.
        let z0 = -crate::xsf::ndtri::ndtri_exp(h) * core::f64::consts::FRAC_1_SQRT_2;
        let z = erfcinv_log(add(y, T::LN_2()), z0);
        return -(T::SQRT_2() * z);
    }
    if h > (0.75_f64).ln() {
        // p > 3/4: x = -Φ⁻¹(1 - p) = √2 erfc⁻¹(2q), 2q = -2 expm1(y) < 1/2.
        let q2 = k::<T>(-2.0) * expm1(y);
        let z = erfcinv_log(ln(q2), crate::xsf::erfinv::erfcinv(q2.approx_f64()));
        return T::SQRT_2() * z;
    }
    // 1/4 < p <= 3/4: x = √2 erf⁻¹(2p - 1), |2p - 1| <= 1/2.
    let w = k::<T>(2.0) * y.exp() - T::one();
    let z = erfinv(w);
    T::SQRT_2() * z
}

/// A complex number over `T`, with what the Fresnel continued fraction needs.
#[derive(Clone, Copy)]
struct Cx<T> {
    re: T,
    im: T,
}

impl<T: Real> Cx<T> {
    fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn scale(self, s: T) -> Self {
        Self::new(self.re * s, self.im * s)
    }
    /// `1/self` by Smith's method.
    fn recip(self) -> Self {
        if self.re.abs() >= self.im.abs() {
            let r = self.im / self.re;
            let d = self.re + self.im * r;
            Self::new(T::one() / d, -r / d)
        } else {
            let r = self.re / self.im;
            let d = self.re * r + self.im;
            Self::new(r / d, -T::one() / d)
        }
    }
    fn abs1(self) -> T {
        self.re.abs() + self.im.abs()
    }
}

/// `K(u)` of [`erfc_cf`] for complex `u`, by the modified Lentz method.
fn erfc_cf_complex<T: Real>(u: Cx<T>) -> Cx<T> {
    let eps = T::epsilon();
    let half = Cx::new(k::<T>(0.5), T::zero());
    let zero = Cx::new(T::zero(), T::zero());
    let mut f = u.add(half);
    let mut c = f;
    let mut d = zero;
    for n in 1..CF_MAX_TERMS {
        let nf = n as f64;
        let a = k::<T>(-(2.0 * nf - 1.0) * (2.0 * nf) / 4.0);
        let b = u.add(Cx::new(k::<T>(2.0 * nf + 0.5), T::zero()));
        d = b.add(d.scale(a)).recip();
        c = b.add(c.recip().scale(a));
        let delta = c.mul(d);
        f = f.mul(delta);
        if delta.add(Cx::new(-T::one(), T::zero())).abs1() <= eps {
            break;
        }
    }
    f
}

/// The Fresnel integrals `(S(x), C(x))` (DLMF 7.2.7–8).
pub(crate) fn fresnel<T: Real>(x: T) -> (T, T) {
    if x.is_nan() {
        return (x, x);
    }
    if x == T::zero() {
        // +0 also at -0, as xsf (`xxa < 0.0` is false for -0).
        return (T::zero(), T::zero());
    }
    let half = k::<T>(0.5);
    if x.is_infinite() {
        let v = half.copysign(x);
        return (v, v);
    }
    let a = x.abs();
    let (s, c) = if a.approx_f64() <= SERIES_MAX {
        fresnel_series(a)
    } else {
        match phase_half_sq(a) {
            None => (half, half),
            Some(ph) => fresnel_large(a, ph),
        }
    };
    if x < T::zero() {
        (-s, -c)
    } else {
        (s, c)
    }
}

/// DLMF 7.6.4 and 7.6.6 with `v = (π/2) x²`: `C = x Σ_{k even} (-1)^{k/2} v^k/(k!(2k+1))`,
/// `S = x Σ_{k odd} (-1)^{(k-1)/2} v^k/(k!(2k+1))`.
fn fresnel_series<T: Real>(a: T) -> (T, T) {
    let eps = T::epsilon();
    let v = T::PI() / k::<T>(2.0) * a * a;
    let mut term = T::one(); // v^k / k!
    let mut c = T::one();
    let mut s = T::zero();
    for kk in 1..CF_MAX_TERMS {
        let kf = kk as f64;
        term = term * v / k::<T>(kf);
        let t = term / k::<T>(2.0 * kf + 1.0);
        let t = if (kk / 2) % 2 == 0 { t } else { -t };
        if kk % 2 == 0 {
            c = c + t;
        } else {
            s = s + t;
        }
        if kk > 2 && t.abs() <= eps * s.abs().min(c.abs()) {
            break;
        }
    }
    (a * s, a * c)
}

/// `(S, C)` for `a > 1.5` from `erfc ζ`, given `ph = a²/2 mod 2`.
fn fresnel_large<T: Real>(a: T, ph: T) -> (T, T) {
    let half = k::<T>(0.5);
    let cs = cospi(ph);
    let sn = sinpi(ph);
    if a.approx_f64() > 2.0_f64.powi(27) {
        // f = 1/(πa), g = 1/(π² a³); the next terms are below 2^-108 relative.
        let f = div(T::one(), T::PI() * a);
        let g = div(f * f, a);
        return (half - f * cs - g * sn, half + f * sn - g * cs);
    }
    // erfc ζ = ζ e^{-ζ²}/(√π K(ζ²)), ζ² = -i (π/2) a², ζ/√π = a (1 - i)/2.
    let u_im = -(T::PI() * a * a / k::<T>(2.0));
    let kk = erfc_cf_complex(Cx::new(T::zero(), u_im));
    let num = Cx::new(a * half, -(a * half)).mul(Cx::new(cs, sn));
    let e = num.mul(kk.recip());
    let c = (T::one() - (e.re - e.im)) * half;
    let s = (T::one() - (e.re + e.im)) * half;
    (s, c)
}

/// The closed forms of `voigt_profile` (a Lorentzian for `sigma = 0`, a Gaussian
/// for `gamma = 0`, as xsf); `None` for the general case, which `Df64` evaluates
/// with the `f64` kernel.
pub(crate) fn voigt_profile_closed<T: Real>(x: T, sigma: T, gamma: T) -> Option<T> {
    if sigma == T::zero() {
        if gamma == T::zero() {
            if x.is_nan() {
                return Some(x);
            }
            return Some(if x == T::zero() {
                T::infinity()
            } else {
                T::zero()
            });
        }
        return Some(div(gamma / T::PI(), add(mul(x, x), mul(gamma, gamma))));
    }
    if gamma == T::zero() {
        let sqrt_2pi = (k::<T>(2.0) * T::PI()).sqrt();
        return Some(exp_sq(div(x, sigma), 0.5, true) / (sqrt_2pi * sigma));
    }
    None
}

/// The closed forms of Owen's `T(h, a)`: `a = 0`, `h = 0` (`atan(a)/(2π)`), `|a| = 1`
/// (`Q(h)(1 - Q(h))/2`), `|a| = ∞` (`Q(|h|)/2`) and `|h| = ∞` (0), with `Q(h) = Φ(-h)`
/// (Owen 1956); `None` for the general case, which `Df64` evaluates with the `f64` kernel.
pub(crate) fn owens_t_closed<T: Real>(h: T, a: T) -> Option<T> {
    if h.is_nan() || a.is_nan() {
        return Some(T::nan());
    }
    let h = h.abs();
    let fa = a.abs();
    if a == T::zero() {
        return Some(T::zero());
    }
    let r = if fa.is_infinite() {
        k::<T>(0.5) * ndtr(-h)
    } else if h.is_infinite() {
        T::zero()
    } else if h == T::zero() {
        fa.atan() / (k::<T>(2.0) * T::PI())
    } else if fa == T::one() {
        let q = ndtr(-h);
        q * (T::one() - q) / k::<T>(2.0)
    } else {
        return None;
    };
    Some(if a < T::zero() { -r } else { r })
}
