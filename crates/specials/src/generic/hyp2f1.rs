//! The Gauss hypergeometric function `2F1(a, b; c; x)` for real arguments, written for
//! the precision-adaptive scalar types.
//!
//! Written independently from DLMF chapter 15 (§15.2 the series, §15.8(i) the
//! transformations of the argument, §15.8(ii) the degenerate case `c - a - b` an integer,
//! §15.4(ii) polynomials); no code was translated and none of xsf's rational approximations
//! or thresholds is used. Every series is truncated at `Float::epsilon()` of the type.
//!
//! * `x < 0`: Pfaff's transformation (DLMF 15.8.1), `2F1(a, b; c; x) = (1 - x)^(-a)
//!   2F1(a, c - b; c; x / (x - 1))`, which maps to `z = x/(x - 1) in (0, 1)`; the argument
//!   `w = 1 - z = 1 / (1 - x)` is formed directly, so it stays exact for `x` near `-∞`.
//! * `0 < z <= 1/2`: the Gauss series.
//! * `1/2 < z < 1`: the transformation to `w = 1 - z` (DLMF 15.8.4), or for an integer
//!   `c - a - b` the logarithmic expansion (DLMF 15.8.10, with Euler's transformation 15.8.1
//!   for a negative integer); a polynomial (`a` or `b` a non-positive integer) uses
//!   DLMF 15.8.7.
//! * `x = 1`: Gauss's sum (DLMF 15.4.20), Chu–Vandermonde (15.4.24) for a polynomial.
//! * a polynomial `2F1(-m, b; c; z)` is summed by the recurrence in the degree (DLMF 15.5.11 at
//!   `a = -k`; for `c > 0` or `m > -c`), a non-integer negative `a` or `b` by the same relation
//!   downwards from two start values in `(0, 2)` (where it is stable: the growth of the values
//!   over the result is checked), instead of the series, whose terms cancel exponentially.
//!   Where neither applies (`a` and `b` both below `-1` with `x <= 1/2`) the `f64` kernel answers.
//!
//! Prefactors that can leave the range of the type (`(1 - x)^(-a)`, `w^d`, Gamma quotients
//! of large arguments) are carried as a mantissa and a binary exponent ([`Sc`]) and
//! combined before the value is formed, so the overflow, the underflow into subnormals and
//! the finite result of an intermediate overflow behave correctly.
//!
//! Accuracy: `C ε` for the recurrences (`m` steps add `m ε`), and a few `ε` times the cancellation of the series (the ratio of the sum of the
//! absolute terms to the result), and `ε / |δ|` where `δ` is the distance of `c - a - b`
//! (or `b - a` for `x < -1`) from the nearest integer, because the two terms of DLMF 15.8.4
//! each carry `1/sin(π δ)`. Where the series needs more than [`MAX_TERMS`] terms, or an
//! integer `c - a - b` exceeds [`MAX_INTEGER_D`], the `f64` kernel is evaluated and
//! converted (documented in the SciPy mapping table of the crate).

use super::digamma::digamma;
use super::gamma::{gamma, gammasgn, lgamma, rgamma};
use super::{div, ldexp, ln, mul};
use crate::real::{c, k, Real};

/// Largest number of terms of any series.
pub(crate) const MAX_TERMS: usize = 20_000;
/// Largest integer `c - a - b` the logarithmic expansion handles (the finite sum has that many terms).
pub(crate) const MAX_INTEGER_D: f64 = 2_000.0;

/// A number `m 2^e`, so that quantities beyond the range of the type can be combined.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sc<T> {
    pub m: T,
    pub e: i64,
}

impl<T: Real> Sc<T> {
    pub fn new(m: T) -> Self {
        Sc { m, e: 0 }.norm()
    }

    pub fn zero() -> Self {
        Sc { m: T::zero(), e: 0 }
    }

    /// Scale the mantissa to `[1, 2)`.
    pub fn norm(self) -> Self {
        let h = self.m.approx_f64();
        if h == 0.0 || !h.is_finite() {
            return self;
        }
        let (hh, adj) = if h.abs() < 2.0_f64.powi(-900) {
            (h.abs() * 2.0_f64.powi(100), 100)
        } else {
            (h.abs(), 0)
        };
        let ex = ((hh.to_bits() >> 52) & 0x7ff) as i64 - 1023 - adj;
        Sc {
            m: ldexp(self.m, (-ex) as i32),
            e: self.e + ex,
        }
    }

    pub fn mul(self, o: Self) -> Self {
        Sc {
            m: mul(self.m, o.m),
            e: self.e + o.e,
        }
        .norm()
    }

    pub fn scale(self, f: T) -> Self {
        Sc {
            m: mul(self.m, f),
            e: self.e,
        }
        .norm()
    }

    pub fn add(self, o: Self) -> Self {
        if self.m == T::zero() {
            return o;
        }
        if o.m == T::zero() {
            return self;
        }
        let (hi, lo) = if self.e >= o.e { (self, o) } else { (o, self) };
        let d = hi.e - lo.e;
        if d > 400 {
            return hi;
        }
        Sc {
            m: hi.m + ldexp(lo.m, -(d as i32)),
            e: hi.e,
        }
        .norm()
    }

    /// `|self| / |o|` as an `f64` (infinite for `o = 0`, NaN for a NaN).
    pub fn value_rel(self, o: Self) -> f64 {
        let (a, b) = (self.norm(), o.norm());
        let r = (a.m.approx_f64() / b.m.approx_f64()).abs();
        let d = a.e - b.e;
        if r == 0.0 || !r.is_finite() {
            return r;
        }
        r * 2f64.powi(d.clamp(-3000, 3000) as i32)
    }

    /// The value, rounded to the type: infinite or zero (with the sign) beyond its range.
    pub fn value(self) -> T {
        let n = self.norm();
        if n.m == T::zero() || !n.m.is_finite() {
            return n.m;
        }
        if n.e > 2200 {
            return T::infinity().copysign(n.m);
        }
        if n.e < -2300 {
            return T::zero().copysign(n.m);
        }
        ldexp(n.m, n.e as i32)
    }
}

/// `exp(l)` as `(m, e)`: `m 2^e` with `m` in `[sqrt(1/2), sqrt 2]`.
pub(crate) fn exp_sc<T: Real>(l: T) -> Sc<T> {
    if l.is_nan() {
        return Sc { m: l, e: 0 };
    }
    if !l.is_finite() {
        return if l < T::zero() {
            Sc::zero()
        } else {
            Sc {
                m: T::infinity(),
                e: 0,
            }
        };
    }
    let lf = l.approx_f64();
    if lf.abs() > 1e12 {
        return if lf < 0.0 {
            Sc::zero()
        } else {
            Sc {
                m: T::infinity(),
                e: 0,
            }
        };
    }
    let n = (lf / core::f64::consts::LN_2).round();
    let r = l - k::<T>(n) * T::LN_2();
    Sc {
        m: r.exp(),
        e: n as i64,
    }
}

/// `(1 - x)^p` for `x < 1`: [`pow_sc`] of `1 - x` where that difference is exact (TwoSum), else
/// `exp(p log1p(-x))` (the rounding of `1 - x` would cost `|p|` ulps).
pub(crate) fn one_minus_pow<T: Real>(x: T, p: T) -> Sc<T> {
    let one = T::one();
    let w = one - x;
    let bb = w - one;
    let exact = (one - (w - bb)) + (-x - bb) == T::zero();
    if exact && w > T::zero() {
        pow_sc(w, p)
    } else {
        exp_sc(mul(p, super::elementary::log1p(-x)))
    }
}

/// `true` for a non-positive integer.
pub(crate) fn is_nonpos_int<T: Real>(x: T) -> bool {
    x.is_finite() && x <= T::zero() && x.floor() == x
}

/// The Gauss series of `2F1(a, b; c; z)`, `|z| <= 1/2`: `(sum, sum of |terms|)`, or `None` if it does
/// not converge within `MAX_TERMS` terms or overflows.
pub(crate) fn gauss_series<T: Real>(a: T, b: T, c_: T, z: T) -> Option<(T, T)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut t = one;
    let mut sum = one;
    let mut abs = one;
    // Past this index no factor changes sign.
    let past = (-a).max(-b).max(-c_).approx_f64().max(0.0) + 2.0;
    // The tail after a term is bounded by `t r / (1 - r)` once the ratio stays below `r`; the
    // ratio tends to |z|, so r is halfway between |z| and 1 (at least 0.6).
    let r = ((one + z.abs()) * k(0.5)).max(k(0.6));
    let half = r;
    let tiny = eps * k(1.0 / 256.0) * (one - r);
    for n in 0..MAX_TERMS {
        let nf = k::<T>(n as f64);
        let num = (a + nf) * (b + nf);
        if num == T::zero() {
            // The series terminates (a non-positive integer a or b).
            return Some((sum, abs));
        }
        let den = (c_ + nf) * (nf + one);
        let ratio = num / den * z;
        t = t * ratio;
        sum = sum + t;
        abs = abs + t.abs();
        if !sum.is_finite() || !t.is_finite() {
            return None;
        }
        // Past the last sign change the ratios are monotone enough that a ratio below 0.6 bounds the
        // tail; before it a factor `c + n` close to zero could still raise a term by `2^106`, so
        // the term must be that much below the threshold (this ends the series of a large
        // negative `c` after about 140 terms instead of `|c|`).
        let guard = if (n as f64) > past {
            T::one()
        } else {
            k(1e-50)
        };
        if ratio.abs() <= half && t.abs() <= tiny * guard * sum.abs() {
            return Some((sum, abs));
        }
        if t == T::zero() {
            return Some((sum, abs));
        }
    }
    None
}

/// The Gauss series of `2F1(a, b; c; z)`, `|z| < 1`, as a scaled number with its cancellation
/// `Σ|t| / |Σ t|`. The term and the sums carry their own binary exponents, so terms that pass far
/// beyond the range of the type (a large negative `c`: the factors `c + n` near zero) are summed.
/// It is not ended before every factor has its final sign (`n > past`), and then once a term is
/// below `epsilon` of the sum with the ratio under `(1 + |z|) / 2`, which bounds the tail. `None`
/// if it does not converge within [`MAX_TERMS`] terms.
pub(crate) fn gauss_series_sc<T: Real>(a: T, b: T, c_: T, z: T) -> Option<(Sc<T>, f64)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut t = one;
    let mut te = 0i64;
    let mut sum = one;
    let mut abs = one;
    let mut e = 0i64;
    let past = (-a).max(-b).max(-c_).approx_f64().max(0.0) + 2.0;
    let r = ((one + z.abs()) * k(0.5)).max(k(0.6));
    let tiny = eps * k(1.0 / 256.0) * (one - r);
    for n in 0..MAX_TERMS {
        let nf = k::<T>(n as f64);
        let num = (a + nf) * (b + nf);
        if num == T::zero() {
            break;
        }
        let ratio = num / ((c_ + nf) * (nf + one)) * z;
        t = t * ratio;
        if t == T::zero() {
            break;
        }
        if !t.is_finite() {
            return None;
        }
        let th = t.approx_f64().abs();
        if !(2f64.powi(-500)..=2f64.powi(500)).contains(&th) {
            let ex = th.log2().floor() as i32;
            t = ldexp(t, -ex);
            te += i64::from(ex);
        }
        let d = te - e;
        let contrib = if d < -1100 {
            T::zero()
        } else {
            ldexp(t, d.min(1100) as i32)
        };
        sum = sum + contrib;
        abs = abs + contrib.abs();
        if !abs.is_finite() {
            return None;
        }
        let h = abs.approx_f64();
        if h > 1e250 {
            let ex = h.log2().floor() as i32;
            sum = ldexp(sum, -ex);
            abs = ldexp(abs, -ex);
            e += i64::from(ex);
        }
        if (n as f64) > past && ratio.abs() <= r && contrib.abs() <= tiny * sum.abs() {
            break;
        }
        if n + 1 == MAX_TERMS {
            return None;
        }
    }
    let cancellation = (abs / sum.abs()).approx_f64();
    Some((Sc { m: sum, e }.norm(), cancellation))
}

/// `2F1(a, b; c; x)` for `|x| < 1` by the best of the Gauss series in `x` and, for `x < 0`, the two
/// Pfaff forms `(1 - x)^(-a) 2F1(a, c - b; c; x / (x - 1))` (and `a`, `b` exchanged) (DLMF 15.8.1),
/// each summed by [`gauss_series_sc`]: the first whose cancellation is at most `lim`. For large
/// parameters (a large negative `c` above all) where the transformations of [`unit`] overflow or
/// cancel; `None` where every series cancels more or `|x|` (or `|x / (x - 1)|`) exceeds `0.95`.
fn direct_series<T: Real>(a: T, b: T, c_: T, x: T, lim: f64) -> Option<Sc<T>> {
    let one = T::one();
    let near = k::<T>(0.95);
    if x.abs() <= near
        && let Some((s, canc)) = gauss_series_sc(a, b, c_, x)
        && canc <= lim
    {
        return Some(s);
    }
    if x < T::zero() {
        let sx = one - x;
        let z = div(-x, sx);
        if z <= near {
            for (p, q) in [(a, b), (b, a)] {
                if let Some((s, canc)) = gauss_series_sc(p, c_ - q, c_, z)
                    && canc <= lim
                {
                    return Some(one_minus_pow(x, -p).mul(s));
                }
            }
        }
    }
    None
}

/// Keeps the pair of recurrence values of a polynomial in range: scales both by a power of two.
pub(crate) fn rescale<T: Real>(f0: &mut T, f1: &mut T, e: &mut i64) {
    let h = f1.approx_f64().abs().max(f0.approx_f64().abs());
    if h > 1e100 || (h < 1e-100 && h > 0.0) {
        let ex = h.log2().floor() as i32;
        *f0 = ldexp(*f0, -ex);
        *f1 = ldexp(*f1, -ex);
        *e += i64::from(ex);
    }
}

/// `2F1(-m, b; c; z)` for a non-negative integer `m` by the three-term recurrence in the degree,
/// `(c + k) F_(k+1) = (2k + c - (b + k) z) F_k + k (z - 1) F_(k-1)` (the contiguous relation DLMF
/// 15.5.11 in `a`, here for `a = -k`), `F_0 = 1`, `F_1 = 1 - b z / c`.
///
/// The recurrence runs in the direction in which the polynomial is the dominant solution outside
/// its oscillatory interval and loses only `O(m)` units of the amplitude inside it, unlike the
/// terms of the Gauss series, which cancel exponentially. Work `O(m)`, `m <= MAX_TERMS`;
/// `None` for a vanishing `c + k` or a non-finite value.
pub(crate) fn poly_recurrence<T: Real>(m: usize, b: T, c_: T, z: T) -> Option<Sc<T>> {
    if m > MAX_TERMS || z.abs().approx_f64() > 1e150 || b.abs().approx_f64() > 1e150 {
        return None;
    }
    let one = T::one();
    let mut e = 0i64;
    let mut f0 = one; // F_(k-1)
    if m == 0 {
        return Some(Sc::new(one));
    }
    let mut f1 = one - div(mul(b, z), c_); // F_k, k = 1
    for kk in 1..m {
        let kf = k::<T>(kk as f64);
        let den = c_ + kf;
        if den == T::zero() {
            return None;
        }
        let f2 = div(
            mul(kf + kf + c_ - mul(b + kf, z), f1) + mul(mul(kf, z - one), f0),
            den,
        );
        f0 = f1;
        f1 = f2;
        if !f1.is_finite() {
            return None;
        }
        rescale(&mut f0, &mut f1, &mut e);
    }
    Some(Sc { m: f1, e }.norm())
}

/// [`gauss_series_sc`] unless its terms cancel by more than `lim` (`None`: the caller's fallback).
fn series_checked<T: Real>(a: T, b: T, c_: T, z: T, lim: f64) -> Option<T> {
    // Scaled: the sum of the absolute terms of an alternating series can pass the range of the
    // type while the sum is small, and the cancellation must still be measured.
    let (s, cancellation) = gauss_series_sc(a, b, c_, z)?;
    if cancellation.is_nan() || cancellation > lim {
        return None;
    }
    Some(s.value())
}

/// `Γ(num..) / Γ(den..)` as a scaled number (zero if a denominator argument is a pole).
pub(crate) fn gamma_quotient<T: Real>(num: &[T], den: &[T]) -> Sc<T> {
    if den.iter().any(|&d| is_nonpos_int(d)) {
        return Sc::zero();
    }
    let small = |v: &T| v.abs() <= k(40.0);
    if num.iter().chain(den.iter()).all(small) {
        let mut v = T::one();
        for &n in num {
            v = mul(v, gamma(n));
        }
        for &d in den {
            v = mul(v, rgamma(d));
        }
        return Sc::new(v);
    }
    let mut l = T::zero();
    let mut sign = T::one();
    for &n in num {
        l = l + lgamma(n);
        sign = sign * gammasgn(n);
    }
    for &d in den {
        l = l - lgamma(d);
        sign = sign * gammasgn(d);
    }
    let e = exp_sc(l);
    Sc {
        m: e.m * sign,
        e: e.e,
    }
}

/// `w^p` for `w > 0`, as a scaled number.
pub(crate) fn pow_sc<T: Real>(w: T, p: T) -> Sc<T> {
    if p == T::zero() {
        return Sc::new(T::one());
    }
    // `powf` of `f64` (libm: under one ulp); in double-double `exp(p ln w)` keeps `|p ln w|` ulps of
    // 2^-104, below the `powf` of `xprec`.
    if T::epsilon() < k(1e-20) {
        return exp_sc(mul(p, ln(w)));
    }
    let v = w.powf(p);
    if v.is_finite() && v.abs() >= k(1e-300) {
        return Sc::new(v);
    }
    // Out of range: `w^n w^f` with `n = floor(p)` by squaring (about `2 log2 |n|` roundings) and the
    // fraction `0 <= f < 1` by `powf`; `exp(p ln w)` would lose `|p ln w|` ulps.
    let n = p.floor();
    if w > T::zero() && w.is_finite() && n.abs() <= k(1_048_576.0) {
        let mut e = n.abs().approx_f64() as u64;
        let mut result = Sc::new(T::one());
        let mut base = Sc::new(w);
        while e > 0 {
            if e & 1 == 1 {
                result = result.mul(base);
            }
            base = base.mul(base);
            e >>= 1;
        }
        if n < T::zero() {
            result = Sc {
                m: result.m.recip(),
                e: -result.e,
            }
            .norm();
        }
        return result.mul(Sc::new(w.powf(p - n)));
    }
    exp_sc(mul(p, ln(w)))
}

/// `2F1(a, b; c; z)` for `0 <= z < 1` with `w = 1 - z` given separately, as a scaled number and the
/// largest cancellation ratio met, or `None` for the `f64` fallback.
fn unit<T: Real>(a: T, b: T, c_: T, z: T, w: T, lim: f64) -> Option<Sc<T>> {
    let half = k::<T>(0.5);
    let na = is_nonpos_int(a);
    let nb = is_nonpos_int(b);
    if z <= half && !(na || nb) {
        let s = series_checked(a, b, c_, z, lim)?;
        return Some(Sc::new(s));
    }
    if na || nb {
        // A polynomial. Past 1/2 DLMF 15.8.7 has the small argument 1 - z:
        // 2F1(-m, b; c; z) = (c - b)_m / (c)_m 2F1(-m, b; b - c - m + 1; 1 - z).
        let (m, other) = if na { (-a, b) } else { (-b, a) };
        if z > half && m <= k(MAX_INTEGER_D) {
            let c2 = other - c_ - m + T::one();
            if !(is_nonpos_int(c2) && c2 >= -m) {
                let mf = m.approx_f64() as usize;
                let mut pref = T::one();
                for j in 0..mf {
                    let jf = k::<T>(j as f64);
                    pref = mul(pref, div(c_ - other + jf, c_ + jf));
                }
                if let Some(s) = series_checked(-m, other, c2, w, lim) {
                    return Some(Sc::new(mul(pref, s)));
                }
            }
        }
        let (s, abs) = gauss_series(a, b, c_, z)?;
        // The terms of a long polynomial can cancel down to `epsilon * 1e16`: less than the f64
        // kernel's digits, so the f64 kernel answers (declared in the mapping table).
        if abs.approx_f64() > lim * s.abs().approx_f64() {
            return None;
        }
        return Some(Sc::new(s));
    }
    // 1/2 < z < 1.
    // All parameters positive: every term is positive, the direct series cannot cancel and a large
    // c makes it converge fast.
    // Past 0.92 the transformation (DLMF 15.8.4, a series in 1 - z of at most 25 terms) is cheaper
    // than the thousand terms of the direct series (87 us at z = 0.95), unless `c - a - b` is
    // within 0.1 of an integer, where the two terms of 15.8.4 cancel.
    let d = c_ - a - b;
    let dist = (d - d.round()).abs();
    if a > T::zero()
        && b > T::zero()
        && c_ > T::zero()
        && z <= k(0.99)
        && (z <= k(0.92) || dist < k(0.1))
        && let Some(s) = series_checked(a, b, c_, z, lim)
    {
        return Some(Sc::new(s));
    }
    // Up to 0.9 the direct series (at most a few hundred terms past the parameters) is kept where it
    // does not cancel: the transformation multiplies Γ quotients that round more.
    if z <= k(0.9)
        && let Some(s) = series_checked(a, b, c_, z, lim.min(MILD_LOSS))
    {
        return Some(Sc::new(s));
    }
    if dist != T::zero() && !na_or_nb_c(a, b) {
        // Next to an integer the two terms of DLMF 15.8.4 carry 1/sin(pi d) and cancel: the
        // direct series (|z| below 0.99, at most about 7,300 terms) does not.
        let zf = z.approx_f64();
        if ((zf <= 0.9 && dist < k(0.1)) || (zf <= 0.99 && dist < k(1e-3)))
            && let Some(s) = series_checked(a, b, c_, z, lim)
        {
            return Some(Sc::new(s));
        }
    }
    // A distance below 1e-17 (and beyond the reach of the series) is treated as an integer: the
    // error is of the order of the distance, below that of 15.8.4 (epsilon / distance).
    let d = if dist < k(1e-17) { d.round() } else { d };
    if d == d.floor() {
        if d >= T::zero() {
            return log_case(a, b, c_, d, w);
        }
        // Euler's transformation (DLMF 15.8.1): 2F1(a, b; c; z) = w^d 2F1(c - a, c - b; c; z).
        let inner = unit(c_ - a, c_ - b, c_, z, w, lim)?;
        return Some(inner.mul(pow_sc(w, d)));
    }
    // DLMF 15.8.4.
    let s1 = series_checked(a, b, T::one() - d, w, lim)?;
    let s2 = series_checked(c_ - a, c_ - b, T::one() + d, w, lim)?;
    let coef1 = gamma_quotient(&[c_, d], &[c_ - a, c_ - b]);
    let coef2 = gamma_quotient(&[c_, -d], &[a, b]).mul(pow_sc(w, d));
    Some(coef1.scale(s1).add(coef2.scale(s2)))
}

/// Placeholder for the (excluded) polynomial parameters: `a` or `b` a non-positive integer is handled before.
fn na_or_nb_c<T: Real>(a: T, b: T) -> bool {
    is_nonpos_int(a) || is_nonpos_int(b)
}

/// The logarithmic case `c = a + b + m`, `m >= 0` an integer (DLMF 15.8.10, times `Γ(c)`), `w = 1 - z`.
fn log_case<T: Real>(a: T, b: T, c_: T, m: T, w: T) -> Option<Sc<T>> {
    if m > k(MAX_INTEGER_D) {
        return None;
    }
    let mi = m.approx_f64() as usize;
    let one = T::one();
    let eps = T::epsilon();
    // First part: Γ(m) Γ(c) / (Γ(a + m) Γ(b + m)) Σ_{k<m} (a)_k (b)_k / (k! (1-m)_k) w^k.
    let mut first = Sc::zero();
    if mi > 0 {
        let mut t = one;
        let mut s = one;
        for j in 0..mi.saturating_sub(1) {
            let jf = k::<T>(j as f64);
            t = t * (a + jf) * (b + jf) / ((jf + one) * (jf + one - m)) * w;
            s = s + t;
        }
        let mm = gamma_quotient(&[m, c_], &[a + m, b + m]);
        first = mm.scale(s);
    }
    // Second part: -(-1)^m Γ(c) / (Γ(a) Γ(b)) Σ_k u_k w^(k+m) (ln w - ψ(k+1) - ψ(k+m+1) + ψ(a+k+m) + ψ(b+k+m)),
    // u_k = (a+m)_k (b+m)_k / (k! (k+m)!).
    let lw = ln(w);
    let mut psi_k1 = -c::<T>(super::tables::EULER_GAMMA); // ψ(1)
    let mut psi_km1 = psi_k1; // ψ(m+1) = ψ(1) + H_m
    for j in 1..=mi {
        psi_km1 = psi_km1 + k::<T>(j as f64).recip();
    }
    let mut psi_a = digamma(a + m);
    let mut psi_b = digamma(b + m);
    // u_0 w^m = w^m / m!
    let mut fact = one;
    for j in 1..=mi {
        fact = mul(fact, k::<T>(j as f64));
    }
    let wm = pow_sc(w, m);
    let mut u = div(T::one(), fact); // times w^m (kept in `wm`)
    let mut sum = T::zero();
    let mut tail_ok = false;
    let half = k::<T>(0.6);
    let past = (-(a + m)).max(-(b + m)).approx_f64().max(0.0) + 2.0;
    for n in 0..MAX_TERMS {
        let nf = k::<T>(n as f64);
        let bracket = lw - psi_k1 - psi_km1 + psi_a + psi_b;
        let term = u * bracket;
        sum = sum + term;
        if !sum.is_finite() {
            return None;
        }
        let ratio = (a + m + nf) * (b + m + nf) * w / ((nf + one) * (nf + m + one));
        if (n as f64) > past
            && ratio.abs() <= half
            && u.abs() * (T::one() + bracket.abs())
                <= eps * k(1.0 / 256.0) * sum.abs().max(k(1e-300))
        {
            tail_ok = true;
            break;
        }
        u = u * ratio;
        psi_k1 = psi_k1 + (nf + one).recip();
        psi_km1 = psi_km1 + (nf + m + one).recip();
        psi_a = psi_a + (a + m + nf).recip();
        psi_b = psi_b + (b + m + nf).recip();
    }
    if !tail_ok {
        return None;
    }
    let sign = if mi.is_multiple_of(2) {
        -T::one()
    } else {
        T::one()
    };
    let coef = gamma_quotient(&[c_], &[a, b]).mul(wm);
    let second = coef.scale(sign * sum);
    Some(first.add(second))
}

/// `2F1(a, b; c; x)` for `x < 1`, `f64`-fallback `None` outside the algorithm's range.
fn below_one<T: Real>(a: T, b: T, c_: T, x: T, lim: f64) -> Option<T> {
    let one = T::one();
    if x >= T::zero() {
        let w = one - x;
        return Some(unit(a, b, c_, x, w, lim)?.value());
    }
    // Pfaff (DLMF 15.8.1); keep the parameter that terminates a polynomial, else the smaller one.
    let sx = one - x; // 1 - x > 1
    let w = div(one, sx);
    let z = mul(-x, w);
    let keep_a = if is_nonpos_int(a) && is_nonpos_int(b) {
        // both terminate the series: the one nearer to zero does first (as in cephes)
        a >= b
    } else if is_nonpos_int(a) {
        true
    } else if is_nonpos_int(b) {
        false
    } else {
        // `(a, c - b)` or `(b, c - a)` become the parameters: all positive gives a series without
        // cancellation, so avoid a negative one.
        let (m1, m2) = (a.min(c_ - b), b.min(c_ - a));
        if m1 > T::zero() && m2 > T::zero() {
            a.abs() < b.abs()
        } else {
            m1 >= m2
        }
    };
    let (p, q) = if keep_a { (a, b) } else { (b, a) };
    let s = unit(p, c_ - q, c_, z, w, lim)?;
    let pref = one_minus_pow(x, -p);
    Some(pref.mul(s).value())
}

/// `2F1(a, b; c; x)`, `a`, `b`, `c` and `x` finite.
pub(crate) fn hyp2f1<T: Real>(a: T, b: T, c_: T, x: T) -> T {
    let f64_kernel = || -> T {
        T::from_dd(
            crate::xsf::hyp2f1::hyp2f1(
                a.approx_f64(),
                b.approx_f64(),
                c_.approx_f64(),
                x.approx_f64(),
            ),
            0.0,
        )
    };
    if !(a.is_finite() && b.is_finite() && c_.is_finite() && x.is_finite()) {
        // NaN, and the infinities: xsf's values.
        return f64_kernel();
    }
    let zero = T::zero();
    let one = T::one();
    if x == zero {
        return one;
    }
    if (a == zero || b == zero) && c_ != zero {
        return one;
    }
    let na = is_nonpos_int(a);
    let nb = is_nonpos_int(b);
    let poly = na || nb;
    if is_nonpos_int(c_) {
        // Terminating before the pole of c: a polynomial; else a pole.
        // (a)_n and (c)_n vanish together at n = -a + 1 = -c + 1: the terminated series is meant.
        let ok = (na && a >= c_) || (nb && b >= c_);
        if c_ == zero && (a == zero || b == zero) {
            // 0/0: the f64 kernel's value (cephes' limit) so that both types agree.
            return f64_kernel();
        }
        if !ok {
            if a == zero || b == zero {
                // 0/0: the f64 kernel's value (cephes' limit) so that both types agree.
                return f64_kernel();
            }
            return T::infinity();
        }
    }
    if poly && x != one {
        // Both a and b terminate the series: the one nearer to zero does first (as in cephes).
        let (m, other) = if na && nb {
            if a >= b {
                (-a, b)
            } else {
                (-b, a)
            }
        } else if na {
            (-a, b)
        } else {
            (-b, a)
        };
        // The recurrence in the degree is stable for c > 0 and where it passes the zero of the
        // denominators `c + k` (m > -c); for a negative `c` it never reaches (m < -c) the
        // wanted solution is not the dominant one.
        let recurrence = if c_ > zero || m > -c_ {
            poly_recurrence(m.approx_f64() as usize, other, c_, x)
        } else {
            None
        };
        if m <= k(4.0) {
            // At most five terms: summed exactly enough, whatever they cancel to (a zero is a zero).
            if let Some((s, _)) = gauss_series(a, b, c_, x) {
                return s;
            }
        }
        return match recurrence {
            Some(v) if !v.m.is_nan() => v.value(),
            _ => match series_checked(a, b, c_, x, SERIES_LOSS) {
                Some(v) if !v.is_nan() => v,
                _ => f64_kernel(),
            },
        };
    }
    if x > one {
        if !poly {
            // Real only when (1 - x)^(-n) with an integer exponent (b = c or a = c); else the f64
            // kernel's NaN or infinity convention.
            let exponent = if b == c_ {
                Some(a)
            } else if a == c_ {
                Some(b)
            } else {
                None
            };
            if let Some(e) = exponent
                && e == e.round()
                && e.abs() <= k(1e6)
            {
                // (1 - x)^(-e) = (-1)^e (x - 1)^(-e)
                let v = pow_sc(x - one, -e).value();
                let odd = (e.approx_f64() % 2.0).abs() == 1.0;
                return if odd { -v } else { v };
            }
            return f64_kernel();
        }
        return match series_checked(a, b, c_, x, 1e30) {
            Some(s) => s,
            None => f64_kernel(),
        };
    }
    if x == one {
        if poly {
            // Chu–Vandermonde (DLMF 15.4.24): (c - b)_m / (c)_m.
            let (m, other) = if na { (-a, b) } else { (-b, a) };
            if m > k(MAX_INTEGER_D * 10.0) {
                return f64_kernel();
            }
            let mut v = one;
            for j in 0..(m.approx_f64() as usize) {
                let jf = k::<T>(j as f64);
                v = mul(v, div(c_ - other + jf, c_ + jf));
            }
            return v;
        }
        let d = c_ - a - b;
        if d <= zero {
            return T::infinity();
        }
        return gamma_quotient(&[c_, d], &[c_ - a, c_ - b]).value();
    }
    // x < 1.
    if b == c_ && !is_nonpos_int(c_) {
        return one_minus_pow(x, -a).value();
    }
    if a == c_ && !is_nonpos_int(c_) {
        return one_minus_pow(x, -b).value();
    }
    // A series that cancels by more than `SERIES_LOSS` keeps fewer digits than the f64 kernel
    // does: for a negative parameter the recurrence in it replaces the series, otherwise the
    // f64 kernel is the declared fallback.
    if let Some(v) = below_one(a, b, c_, x, MILD_LOSS)
        && !v.is_nan()
    {
        return v;
    }
    if let Some(v) = negative_parameter_recurrence(a, b, c_, x)
        && !v.is_nan()
    {
        return v;
    }
    if let Some(v) = direct_series(a, b, c_, x, MILD_LOSS) {
        return v.value();
    }
    match below_one(a, b, c_, x, SERIES_LOSS) {
        Some(v) if !v.is_nan() => v,
        _ => f64_kernel(),
    }
}

/// A series whose terms cancel by less than this loses at most this many `epsilon`: used without
/// looking for a better method (the constant `C = 64` of the tests covers it).
const MILD_LOSS: f64 = 16.0;

/// Bits of the working precision a recurrence must keep (the growth of its values over its result
/// is at most the precision minus this): 78 of 104 (`5e-24` relative) for `Df64`, 36 of 52 for `f64`.
fn keep_bits<T: Real>() -> f64 {
    if -T::epsilon().approx_f64().log2() > 80.0 {
        78.0
    } else {
        36.0
    }
}

/// The same where `a` and `b` are both non-integers below `-5` and `x < 0`: the recurrence runs
/// through up to `2^48` times its result there (relative accuracy `1.4e-17` for `Df64`; the f64
/// kernel's error is `1e-10` and more in that region, and above this growth the fallback is its
/// value); 56 bits kept of 104 for `Df64`, 36 of 52 for `f64`.
fn keep_bits_oscillating<T: Real>() -> f64 {
    if -T::epsilon().approx_f64().log2() > 80.0 {
        56.0
    } else {
        36.0
    }
}

/// The cancellation of a series above which it is not used (the f64 kernel is the fallback): the
/// series keeps `2^-104 * 1e8 = 5e-24` relative, the accuracy stated for these regions in the
/// mapping table of `lib.rs`.
const SERIES_LOSS: f64 = 1e8;

/// `2F1(a, b; c; x)` for `x < 1` and a non-integer `a < -1` (or `b`) by the contiguous relation
/// DLMF 15.5.11 in `a`, `(c - a) F(a-1) + (2a - c + (b - a) z) F(a) + a (z - 1) F(a+1) = 0`, run
/// downwards from `F(a0)` and `F(a0 + 1)` with `a0 = a + m` in `(0, 1)`: the two series have no
/// alternating head. For `x < 0` Pfaff's `(1-x)^(-a) 2F1(a, c-b; c; x/(x-1))` makes `z` positive.
/// Work `O(|a|)`; `None` where a base series does not converge cleanly.
fn negative_parameter_recurrence<T: Real>(a: T, b: T, c_: T, x: T) -> Option<T> {
    if is_nonpos_int(c_) || x >= T::one() {
        return None;
    }
    let neg = -k::<T>(5.0);
    let bits = -T::epsilon().approx_f64().log2();
    let max_growth = bits
        - if a < neg && b < neg && x < T::zero() {
            keep_bits_oscillating::<T>()
        } else {
            keep_bits::<T>()
        };
    // x < 0: Pfaff's two forms, `(1-x)^(-a) F(a, c-b; z)` and `(1-x)^(-b) F(c-a, b; z)` with
    // `z = x/(x-1)` in (0, 1); the one whose most negative parameter is the less negative.
    let (a, b, z, pref) = if x < T::zero() {
        let w = T::one() - x;
        let z = x / (x - T::one());
        let (a1, b1) = (a, c_ - b);
        let (a2, b2) = (c_ - a, b);
        if a1.min(b1) >= a2.min(b2) {
            (a1, b1, z, Some(pow_sc(w, -a)))
        } else {
            (a2, b2, z, Some(pow_sc(w, -b)))
        }
    } else {
        (a, b, x, None)
    };
    let (p, q) = if a < b { (a, b) } else { (b, a) };
    if p.is_nan() || p >= -T::one() || is_nonpos_int(p) {
        return None;
    }
    let m = (-p).approx_f64().ceil();
    if m.is_nan() || m > 4_194_304.0 || z > k(0.9) || pref.is_none() && x < T::zero() {
        return None;
    }
    let a0 = p + k::<T>(m);
    // The two start values: the series where it is mild, else (a negative `q` too) the same
    // recurrence in `q`.
    let start = |a1: T| -> Option<T> {
        series_checked(a1, q, c_, z, MILD_LOSS)
            .or_else(|| negative_parameter_recurrence(a1, q, c_, z))
            .or_else(|| series_checked(a1, q, c_, z, SERIES_LOSS))
    };
    let f0 = start(a0)?;
    let f1 = start(a0 + T::one())?;
    // The recurrence is linear: run the parts of the two start values separately, `u` from
    // `(f0, 0)` and `v` from `(0, f1)`. `(|u| + |v|) / |u + v|` at the end is the factor by which
    // the errors of the start values reach the result.
    let zero = T::zero();
    let (mut ulo, mut uhi, mut vlo, mut vhi, mut e) = (f0, zero, zero, f1, 0i64);
    let mut peak = f0.approx_f64().abs().max(f1.approx_f64().abs()).log2();
    let mut cur = a0;
    for _ in 0..(m as usize) {
        let den = c_ - cur;
        if den == T::zero() {
            return None;
        }
        let p0 = cur + cur - c_ + mul(q - cur, z);
        let p1 = mul(cur, z - T::one());
        let un = -(mul(p0, ulo) + mul(p1, uhi)) / den;
        let vn = -(mul(p0, vlo) + mul(p1, vhi)) / den;
        uhi = ulo;
        ulo = un;
        vhi = vlo;
        vlo = vn;
        cur = cur - T::one();
        if !(ulo.is_finite() && vlo.is_finite()) {
            return None;
        }
        let h = [ulo, uhi, vlo, vhi]
            .iter()
            .map(|t| t.approx_f64().abs())
            .fold(0.0, f64::max);
        if h > 1e100 || (h < 1e-100 && h > 0.0) {
            let ex = h.log2().floor() as i32;
            ulo = ldexp(ulo, -ex);
            uhi = ldexp(uhi, -ex);
            vlo = ldexp(vlo, -ex);
            vhi = ldexp(vhi, -ex);
            e += i64::from(ex);
        }
        let mag = (ulo + vlo).approx_f64().abs().log2() + e as f64;
        if mag > peak {
            peak = mag;
        }
    }
    let lo = ulo + vlo;
    let amplification = (ulo.abs() + vlo.abs()).approx_f64() / lo.abs().approx_f64();
    // The wanted solution must not be the minimal one of the recurrence (the values it passed
    // through then dwarf the result and its rounding errors with them), and the errors of the
    // start values must not be amplified beyond the same budget.
    let lost = (peak - (lo.approx_f64().abs().log2() + e as f64)).max(amplification.log2());
    if lost.is_nan() || lost > max_growth {
        return None;
    }
    let r = Sc { m: lo, e }.norm();
    Some(match pref {
        Some(pf) => r.mul(pf).value(),
        None => r.value(),
    })
}
