//! Complex Gauss and Kummer hypergeometric functions with real `f64` parameters.
//!
//! Close Rust translation of scipy/xsf at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d`:
//! * `include/xsf/hyp2f1.h` (Albert Steppi's complex implementation),
//! * `include/xsf/tools.h` (`series_eval`, `series_eval_fixed_length`),
//! * `include/xsf/cpu/specfun.h` (complex `hyp1f1` wrapper), and
//! * `include/xsf/cpu/specfun/specfun.h` (`cchg`), and
//! * `include/xsf/cpu/exp.h` (the near-zero complex `expm1` formula).
//!
//! Distributed under SciPy's BSD-3-Clause license (`LICENSE-BSD-3-Clause-xsf`).
//! `cchg` is SciPy developers' C++ translation (Copyright (C) 2024) of Shanjie
//! Zhang and Jianming Jin's Fortran, "Computation of Special Functions", Wiley
//! 1996: "Copyrighted but permission granted to use code in programs"; see
//! `LICENSE-NOTICE-zhang-jin-specfun`.
//!
//! Mathematical references retained from `hyp2f1.h`: Zhang and Jin (1996);
//! NIST DLMF, chapter 15; Pearson, Olver and Porter, Numer Algor 74, 821–866
//! (2017), doi:10.1007/s11075-016-0173-0; Vidunas, Kyushu J. Math. 61,
//! 109–135 (2007); López and Temme, Adv Comput Math 39, 349–365 (2013),
//! doi:10.1007/s10444-012-9283-y.
//!
//! Deviations: no process-global `sf_error`; failures return NaNs or infinities.
//! The divergence shortcut applies only at `z == 1`, not at finite neighbors
//! within `1e-15` (for example `F(1,1;2;1-2^-53)` is finite). Parameter-sized
//! finite sums and recurrences are bounded as in `specfun.rs`, returning NaN
//! beyond its work limits instead of performing out-of-range C integer casts.
//! The defining 1F1/2F1 series and López–Temme expansion are independently
//! evaluated with cancellation-aware working precision using the existing
//! astro-float-num arithmetic (256–1024 bits). Direct 2F1 is preferred within
//! |z| < 0.98, before Euler's potentially ill-conditioned polynomial transform;
//! moderate 1F1 arguments bypass cchg's unstable upward-a recurrence and
//! fixed eight-term asymptotic. Tail majorants exclude isolated/parity zeros
//! and early small terms before negative parameters. The c=a/c=b power
//! identities are applied after pole/termination handling (DLMF 15.4.6).
//! For |z| > 100, 1F1 uses an independently written DLMF 13.7.2 expansion or
//! an extended-precision Kummer-reflected series before `cchg`, whose separate
//! exp(z)/exp(-z) factors return NaN for |Re z| >= 710.

use core::f64::consts::{FRAC_1_PI, PI};

use astro_float_num::{BigFloat as B, Consts, Radix, RoundingMode as R, Sign};
use num_complex::Complex;

use super::binom::binom;
use super::complex_gamma::{cdiv, cexp, cln};
use super::gamma::{gamma, gammaln, gammasgn, rgamma};
use super::lanczos::{lanczos_sum_expg_scaled, LANCZOS_G};
use super::poch::poch;
use super::psi::digamma;
use super::specfun::{cgama_ln, MAX_RECURRENCE, MAX_TERMINATING};
use super::unity::{cosm1, expm1};
use crate::generic::hyp2f1::Sc;
use crate::generic::phase::exact;

mod continuation;
use continuation::continued;

const EPS: f64 = 1e-15;
// xsf increased the older 500/1500-term limits to 3000 based on its test data.
const MAXITER: usize = 3000;
/// The terms of [`long_series`], enough to pass a parameter of -30,000.
const LONG_ITER: usize = 35_000;
/// Bits of the sums of [`long_series`].
const PRECISIONS: &[usize] = &[256, 512, 1024, 2048];
const ZERO: Complex<f64> = Complex::new(0.0, 0.0);
const ONE: Complex<f64> = Complex::new(1.0, 0.0);

fn cnan() -> Complex<f64> {
    Complex::new(f64::NAN, f64::NAN)
}

/// `std::complex` scalar subtraction negates the imaginary part, preserving
/// the side of the branch cut even for ±0. `num_complex` uses `0 - im`, which
/// loses that sign for +0.
fn one_minus(z: Complex<f64>) -> Complex<f64> {
    Complex::new(1.0 - z.re, -z.im)
}

/// Real-exponent complex power with the positive-real fast path used by
/// `std::pow(complex<double>, double)`. In particular, do not replace the real
/// power with `exp(p * log(x))`: the transform-cancellation tables resolve it.
fn cpow(z: Complex<f64>, p: f64) -> Complex<f64> {
    if z.im == 0.0 && z.re > 0.0 {
        return Complex::new(z.re.powf(p), 0.0);
    }
    // Apply the phase before the final exponential scale: the modulus can
    // overflow while both Cartesian components remain representable.
    cexp(p * cln(z))
}

/// Sum the generator exactly as `tools.h::series_eval` does, including the
/// strict inequality and NaN on non-convergence.
fn series_eval(mut g: impl FnMut() -> Complex<f64>) -> Complex<f64> {
    let mut result = ZERO;
    for _ in 0..MAXITER {
        let term = g();
        result += term;
        if term.norm() < result.norm() * EPS {
            return result;
        }
    }
    cnan()
}

/// The sum of `n` terms and the largest of their norms.
fn series_fixed_with_peak(mut g: impl FnMut() -> Complex<f64>, n: f64) -> (Complex<f64>, f64) {
    // INVARIANT: every cast/parameter-dependent loop is bounded before conversion.
    if !n.is_finite() || !(0.0..=f64::from(MAX_TERMINATING)).contains(&n) {
        return (cnan(), 0.0);
    }
    let (mut result, mut peak) = (ZERO, 0.0_f64);
    for _ in 0..n as i32 {
        let term = g();
        peak = peak.max(term.norm());
        result += term;
    }
    (result, peak)
}

/// `ln abs((v)_k)`, minus infinity where the product has a zero factor.
fn ln_poch(v: f64, k: f64) -> f64 {
    if k < 1e-6 * v.abs() {
        k * (v + 0.5 * k).abs().ln()
    } else if !is_nonpos_int(v) {
        gammaln(v + k) - gammaln(v)
    } else if k > -v {
        f64::NEG_INFINITY
    } else {
        gammaln(1.0 - v) - gammaln(1.0 - v - k)
    }
}

/// Maclaurin terms, in the same multiplication order as xsf's generator.
#[derive(Clone, Copy)]
struct HypergeometricSeries {
    a: f64,
    b: f64,
    c: f64,
    z: Complex<f64>,
    term: Complex<f64>,
    k: f64,
}

impl HypergeometricSeries {
    fn new(a: f64, b: f64, c: f64, z: Complex<f64>) -> Self {
        Self {
            a,
            b,
            c,
            z,
            term: ONE,
            k: 0.0,
        }
    }

    fn next(&mut self) -> Complex<f64> {
        let output = self.term;
        let k = self.k;
        self.term = self.term * (self.a + k) * (self.b + k) / ((k + 1.0) * (self.c + k)) * self.z;
        self.k += 1.0;
        output
    }

    /// Whether a term after the current one exceeds `floor`.
    fn rises_above(&self, floor: f64) -> bool {
        self.rises_above_ln(floor.ln(), f64::INFINITY)
    }

    /// [`Self::rises_above`] for the logarithm of `floor`, up to the term `end`. The terms can fall
    /// below the last digit of the sum and rise again, more than once. Their local maxima are where
    /// the modulus of the ratio of two terms, `z (a+k)(b+k) / ((c+k)(1+k))`, passes 1, at a root of one
    /// of two quadratics, or next to a zero or a pole of it.
    fn rises_above_ln(&self, floor: f64, end: f64) -> bool {
        if floor == f64::INFINITY {
            // The modulus of the sum overflowed, which also ends a series early.
            return true;
        }
        if self.k < end && self.term.norm().ln() > floor {
            return true;
        }
        let (a, b, c, z) = (self.a, self.b, self.c, self.z.norm());
        // The usual case: within a few terms no factor changes sign any more, the ratio is below 1, and it
        // stays there, as the difference of numerator and denominator is concave in `k` and falls.
        let last_change = (-a).max(-b).max(-c);
        let (level, mut k, mut size) = (floor.exp(), self.k, self.term.norm());
        for _ in 0..64 {
            if !(z < 1.0 && level.is_normal() && size.is_normal()) {
                break;
            }
            let (above, below) = (z * (a + k) * (b + k), (c + k) * (1.0 + k));
            if k > last_change && above < below && z * (a + b + 2.0 * k) <= c + 1.0 + 2.0 * k {
                return false;
            }
            size *= (above / below).abs();
            k += 1.0;
            if above == 0.0 || k >= end {
                return false;
            }
            if size > level {
                return true;
            }
        }
        let mut places = [-a, -b, -c, f64::NAN, f64::NAN, f64::NAN, f64::NAN];
        for (i, s) in [(3, 1.0), (5, -1.0)] {
            let (p, q, r) = (
                z - s,
                0.5 * ((a + b) * z - s * (c + 1.0)),
                a * b * z - s * c,
            );
            let t = -(q + (q * q - p * r).sqrt().copysign(q));
            places[i] = t / p;
            places[i + 1] = r / t;
        }
        places.iter().filter(|x| x.is_finite()).any(|x| {
            (-2..=3).any(|step| {
                let k = x.floor() + f64::from(step);
                k > self.k && k < end && self.ln_term(k) > floor
            })
        })
    }

    /// The logarithm of the modulus of the term `k`.
    fn ln_term(&self, k: f64) -> f64 {
        ln_poch(self.a, k) + ln_poch(self.b, k) - ln_poch(self.c, k) - gammaln(k + 1.0)
            + k * self.z.norm().ln()
    }

    /// The sum of the first `n` terms and the largest of them. A term that leaves the normal range
    /// spoils the later ones: a NaN and an infinity where one of those counts.
    fn sum_of(mut self, n: f64) -> (Complex<f64>, f64) {
        let mut left: Option<Self> = None;
        let (sum, peak) = series_fixed_with_peak(
            || {
                let term = self.next();
                if left.is_none() && !self.term.norm().is_normal() {
                    left = Some(self);
                }
                term
            },
            n,
        );
        if left.is_some_and(|rest| rest.rises_above_ln((sum.norm() * EPS).ln(), n)) {
            return (cnan(), f64::INFINITY);
        }
        (sum, peak)
    }

    /// The sum and the largest term; a NaN and an infinity where it does not converge or a later term
    /// counts.
    fn sum(mut self) -> (Complex<f64>, f64) {
        let (sum, peak) = series_eval_with_peak(|| self.next());
        if self.rises_above(sum.norm() * EPS) {
            return (cnan(), f64::INFINITY);
        }
        (sum, peak)
    }
}

// Independently implemented from the defining series (DLMF 13.2.2,
// 15.2.1). As in generic/{hyp1f1,hyp2f1}, convergence is tested only after
// the last possible ratio peak; cancellation consumes working precision.
// No transformed parameters are rounded to f64 before summation.
#[derive(Clone)]
struct WideComplex {
    re: B,
    im: B,
}

impl WideComplex {
    fn new(z: Complex<f64>, p: usize) -> Self {
        Self {
            re: exact(z.re, p),
            im: exact(z.im, p),
        }
    }
    fn add(&self, rhs: &Self, p: usize) -> Self {
        Self {
            re: self.re.add(&rhs.re, p, R::ToEven),
            im: self.im.add(&rhs.im, p, R::ToEven),
        }
    }
    fn mul(&self, rhs: &Self, p: usize) -> Self {
        Self {
            re: self.re.mul(&rhs.re, p, R::ToEven).sub(
                &self.im.mul(&rhs.im, p, R::ToEven),
                p,
                R::ToEven,
            ),
            im: self.re.mul(&rhs.im, p, R::ToEven).add(
                &self.im.mul(&rhs.re, p, R::ToEven),
                p,
                R::ToEven,
            ),
        }
    }
    fn div(&self, rhs: &Self, p: usize) -> Self {
        let denominator =
            rhs.re
                .mul(&rhs.re, p, R::ToEven)
                .add(&rhs.im.mul(&rhs.im, p, R::ToEven), p, R::ToEven);
        let numerator = self.mul(
            &Self {
                re: rhs.re.clone(),
                im: rhs.im.neg(),
            },
            p,
        );
        Self {
            re: numerator.re.div(&denominator, p, R::ToEven),
            im: numerator.im.div(&denominator, p, R::ToEven),
        }
    }
    fn scale(&self, rhs: &B, p: usize) -> Self {
        Self {
            re: self.re.mul(rhs, p, R::ToEven),
            im: self.im.mul(rhs, p, R::ToEven),
        }
    }
    fn exponent(&self) -> i32 {
        let e = |x: &B| {
            if x.is_zero() {
                i32::MIN / 4
            } else {
                x.exponent().unwrap_or(i32::MAX / 4)
            }
        };
        e(&self.re).max(e(&self.im))
    }
    fn value(&self) -> Complex<f64> {
        let Ok(mut cc) = Consts::new() else {
            return cnan();
        };
        Complex::new(
            rounded_shifted(&self.re, 0, &mut cc),
            rounded_shifted(&self.im, 0, &mut cc),
        )
    }
    /// The real part.
    fn real_sc(&self) -> Sc<f64> {
        let (value, shift) = self.scaled_value();
        Sc {
            m: value.re,
            e: i64::from(shift),
        }
    }
    /// Return `(mantissa, shift)` with `self ≈ mantissa * 2^shift` and
    /// `mantissa` normalized into `max(|re|, |im|) ∈ [0.5, 1)` (or `(0, 0)`).
    fn scaled_value(&self) -> (Complex<f64>, i32) {
        if self.re.is_zero() && self.im.is_zero() {
            return (ZERO, 0);
        }
        let shift = self.exponent();
        let Ok(mut cc) = Consts::new() else {
            return (cnan(), 0);
        };
        (
            Complex::new(
                rounded_shifted(&self.re, shift, &mut cc),
                rounded_shifted(&self.im, shift, &mut cc),
            ),
            shift,
        )
    }
}

/// Convert `x * 2^(-shift)` to `f64`, guarding overflow (`shifted_exp > 1024`)
/// and zero 32-bit limbs so `0.0 * inf` cannot form `NaN`.
fn rounded_shifted(x: &B, shift: i32, cc: &mut Consts) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_inf_pos() {
        return f64::INFINITY;
    }
    if x.is_inf_neg() {
        return f64::NEG_INFINITY;
    }
    if x.is_zero() {
        return if x.sign() == Some(Sign::Neg) {
            -0.0
        } else {
            0.0
        };
    }
    let Ok((sign, digits, exp)) = x.convert_to_radix(Radix::Bin, R::ToEven, cc) else {
        return f64::NAN;
    };
    let shifted_exp = exp.saturating_sub(shift);
    if !digits.is_empty() && digits[0] != 0 {
        if shifted_exp > 1024 {
            return if sign == Sign::Neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if shifted_exp < -1075 {
            return if sign == Sign::Neg { -0.0 } else { 0.0 };
        }
    }
    // The digits after the point, then one scaling: `2^e` itself underflows for a subnormal result.
    let mut value = 0.0;
    for (j, chunk) in digits.chunks(32).take(3).enumerate() {
        let n = chunk.iter().fold(0_u64, |a, &b| (a << 1) | u64::from(b));
        value += n as f64 * 2.0_f64.powi(-((j * 32 + chunk.len()) as i32));
    }
    if value == 0.0 {
        // zero digits only, whatever the exponent
    } else if shifted_exp < -900 {
        value = value * 2.0_f64.powi(shifted_exp + 100) * 2.0_f64.powi(-100);
    } else if shifted_exp > 900 {
        value = value * 2.0_f64.powi(shifted_exp - 100) * 2.0_f64.powi(100);
    } else {
        value *= 2.0_f64.powi(shifted_exp);
    }
    if sign == Sign::Neg {
        -value
    } else {
        value
    }
}

/// Compute `x + shift * ln(2)` at 128 bits so large opposite-sign terms do not
/// lose precision to binary64 cancellation.
fn add_scaled_ln2(x: f64, shift: i32) -> f64 {
    if shift == 0 || !x.is_finite() {
        return x;
    }
    let Ok(mut cc) = Consts::new() else {
        return x + f64::from(shift) * core::f64::consts::LN_2;
    };
    const P: usize = 128;
    let ln2 = B::from_f64(2.0, P).ln(P, R::ToEven, &mut cc);
    let sum = exact(x, P).add(
        &B::from_f64(f64::from(shift), P).mul(&ln2, P, R::ToEven),
        P,
        R::ToEven,
    );
    rounded_shifted(&sum, 0, &mut cc)
}

/// An optional second numerator distinguishes 2F1 from 1F1. At most three
/// precision attempts and MAXITER terms each. The 80-bit margin includes
/// rounding accumulated over the entire sum, not just its last term.
fn precise_series(a: f64, b: Option<f64>, c: f64, z: Complex<f64>) -> Option<Complex<f64>> {
    precise_series_with(a, b, c, z, |p| {
        (
            exact(a, p),
            b.map(|b| exact(b, p)),
            exact(c, p),
            WideComplex::new(z, p),
        )
    })
}

// The binary64 arguments below are used only for conservative tail bounds.
// `inputs` reconstructs any transformed series from the original inputs at
// working precision, so cancellation cannot amplify input-rounding errors.
fn precise_series_with(
    a: f64,
    b: Option<f64>,
    c: f64,
    z: Complex<f64>,
    inputs: impl Fn(usize) -> (B, Option<B>, B, WideComplex),
) -> Option<Complex<f64>> {
    precise_series_at(a, b, c, z, inputs, &[256, 512, 1024])
}

/// [`precise_series_with`] at the given working precisions (bits).
fn precise_series_at(
    a: f64,
    b: Option<f64>,
    c: f64,
    z: Complex<f64>,
    inputs: impl Fn(usize) -> (B, Option<B>, B, WideComplex),
    precisions: &[usize],
) -> Option<Complex<f64>> {
    precise_series_wide(a, b, c, z, inputs, precisions, MAXITER).map(|s| s.value())
}

/// Core arbitrary-precision series evaluator returning the unrounded
/// [`WideComplex`] sum, preserving exponents far outside the `f64` range.
fn precise_series_wide(
    a: f64,
    b: Option<f64>,
    c: f64,
    z: Complex<f64>,
    inputs: impl Fn(usize) -> (B, Option<B>, B, WideComplex),
    precisions: &[usize],
    max_iter: usize,
) -> Option<WideComplex> {
    if !a.is_finite()
        || !c.is_finite()
        || b.is_some_and(|b| !b.is_finite())
        || !z.norm().is_finite()
    {
        return None;
    }
    let terminating = is_nonpos_int(a) || b.is_some_and(is_nonpos_int);
    if !terminating {
        let min_terms = (-a).max(-c).max(b.map_or(0.0, |b| -b));
        if min_terms >= max_iter as f64 {
            return None;
        }
    }
    for &p in precisions {
        let mut ended = false;
        let (aa, bb, cc, zz) = inputs(p);
        let mut term = WideComplex::new(ONE, p);
        let mut sum = term.clone();
        let mut largest = 1;
        for k in 0..max_iter {
            let kk = B::from_f64(k as f64, p);
            let ak = aa.add(&kk, p, R::ToEven);
            let bk = bb.as_ref().map(|b| b.add(&kk, p, R::ToEven));
            if ak.is_zero() || bk.as_ref().is_some_and(B::is_zero) {
                if sum.exponent() + p as i32 > largest + 80 {
                    return Some(sum);
                }
                ended = true;
                break;
            }
            let denominator =
                cc.add(&kk, p, R::ToEven)
                    .mul(&B::from_f64((k + 1) as f64, p), p, R::ToEven);
            let numerator = if let Some(bk) = bk {
                ak.mul(&bk, p, R::ToEven)
            } else {
                ak
            };
            term = term
                .mul(&zz, p)
                .scale(&numerator.div(&denominator, p, R::ToEven), p);
            sum = sum.add(&term, p);
            largest = largest.max(term.exponent());
            let n = (k + 1) as f64;
            // For all j>=n, bound each linear ratio by its value here or
            // its limit. This excludes early tiny terms before negative c
            // and the later growth after a numerator sign change.
            if n + a <= 0.0 || n + c <= 0.0 || b.is_some_and(|b| n + b <= 0.0) {
                continue;
            }
            let q = if let Some(b) = b {
                let ap = a + n;
                let bp = b + n;
                let cp = c + n;
                let dp = 1.0 + n;
                let bound = ((ap * bp) / (cp * dp)).max((ap + bp) / (cp + dp)).max(1.0);
                z.norm() * bound
            } else {
                z.norm() * ((a + n) / (c + n)).max(1.0) / (n + 1.0)
            };
            if q < 1.0
                && term.exponent() as f64 + (1.0 / (1.0 - q)).log2() < sum.exponent() as f64 - 90.0
            {
                if sum.exponent() + p as i32 > largest + 80 {
                    return Some(sum);
                }
                ended = true;
                break;
            }
        }
        if !ended {
            // More bits only make the sum smaller, and the series longer.
            return None;
        }
    }
    None
}

/// The López–Temme recurrence, evaluated without losing the small
/// answer to its large, alternating phi terms. Independently implemented
/// from López and Temme (2013), using the same expansion as the xsf path.
fn precise_lopez_temme(
    a: f64,
    b: f64,
    c: f64,
    z: Complex<f64>,
    euler: bool,
) -> Option<Complex<f64>> {
    let (exact_a, exact_b) = (a, b);
    let (a, b) = if euler { (c - a, c - b) } else { (a, b) };
    let w = cdiv(z, z - 2.0);
    if !w.norm().is_finite() || w.norm() >= 0.95 || a.abs().max(b.abs()).max(c.abs()) > 20_000.0 {
        return None;
    }
    for p in [256, 512, 1024] {
        let cc = exact(c, p);
        // `c - a` rounded to binary64 can lose an `a` next to an integer.
        let parameter = |v: f64| {
            let v = exact(v, p);
            if euler {
                cc.sub(&v, p, R::ToEven)
            } else {
                v
            }
        };
        let (aa, bb) = (parameter(exact_a), parameter(exact_b));
        let d = B::from_f64(2.0, p)
            .mul(&bb, p, R::ToEven)
            .sub(&cc, p, R::ToEven);
        let mut previous = B::from_f64(1.0, p);
        let mut phi = B::from_f64(1.0, p).sub(
            &B::from_f64(2.0, p)
                .mul(&bb, p, R::ToEven)
                .div(&cc, p, R::ToEven),
            p,
            R::ToEven,
        );
        // Form z/(z-2) in working precision, not in binary64: small input
        // rounding is amplified by cancellation in the sum.
        let zz = WideComplex::new(z, p);
        let denom = zz.add(&WideComplex::new(Complex::new(-2.0, 0.0), p), p);
        let ww = zz.div(&denom, p);
        let mut factor = ww.scale(&aa, p);
        let mut sum = WideComplex::new(ONE, p);
        let mut largest = 1;
        for n in 1..20_000 {
            let nf = n as f64;
            let term = factor.scale(&phi, p);
            sum = sum.add(&term, p);
            largest = largest.max(term.exponent());
            if nf + c > 0.0 && nf + a > 0.0 {
                let q = w.norm()
                    * ((a + nf) / (nf + 1.0)).max(1.0)
                    * ((nf + (2.0 * b - c).abs()) / (nf + c)).max(1.0);
                let phi_exp = |v: &B| {
                    if v.is_zero() {
                        i32::MIN / 4
                    } else {
                        v.exponent().unwrap_or(i32::MAX / 4)
                    }
                };
                let tail_exp =
                    factor.exponent() as f64 + phi_exp(&phi).max(phi_exp(&previous)) as f64;
                if q < 1.0 && tail_exp + (1.0 / (1.0 - q)).log2() < sum.exponent() as f64 - 90.0 {
                    if sum.exponent() + p as i32 > largest + 80 {
                        return Some(sum.value());
                    }
                    break;
                }
            }
            let nn = B::from_f64(nf, p);
            let next = nn
                .mul(&previous, p, R::ToEven)
                .sub(&d.mul(&phi, p, R::ToEven), p, R::ToEven)
                .div(&cc.add(&nn, p, R::ToEven), p, R::ToEven);
            previous = phi;
            phi = next;
            factor = factor.mul(&ww, p).scale(
                &aa.add(&nn, p, R::ToEven)
                    .div(&B::from_f64(nf + 1.0, p), p, R::ToEven),
                p,
            );
        }
    }
    None
}

/// Incorporate one gamma's Lanczos sum and reflection factor; return the
/// shifted argument and the argument after reflection.
fn lanczos_factor(result: &mut f64, x: f64, numerator: bool) -> (f64, f64) {
    if x >= 0.5 {
        if numerator {
            *result *= lanczos_sum_expg_scaled(x);
        } else {
            *result /= lanczos_sum_expg_scaled(x);
        }
        (x + LANCZOS_G - 0.5, x)
    } else {
        // Not `sin(PI * x)`, which has no digits next to an integer.
        let factor = lanczos_sum_expg_scaled(1.0 - x) * super::sinpi(x) * FRAC_1_PI;
        if numerator {
            *result /= factor;
        } else {
            *result *= factor;
        }
        (0.5 - x + LANCZOS_G, 1.0 - x)
    }
}

/// Γ(u)Γ(v)/(Γ(w)Γ(x)), with x = u + v - w, |u| >= |v|,
/// |w| >= |x|. Absorb the largest factor into the other three to avoid range
/// loss. The near-one tests and log1p expressions are retained from xsf.
fn four_gammas_lanczos(u: f64, v: f64, w: f64, x: f64) -> f64 {
    if (u == u.trunc() && u <= 0.0) || (v == v.trunc() && v <= 0.0) {
        return f64::NAN;
    }
    if (w == w.trunc() && w <= 0.0) || (x == x.trunc() && x <= 0.0) {
        return 0.0;
    }
    let mut result = 1.0_f64;
    let (ugh, up) = lanczos_factor(&mut result, u, true);
    let (vgh, vp) = lanczos_factor(&mut result, v, true);
    let (wgh, wp) = lanczos_factor(&mut result, w, false);
    let (xgh, xp) = lanczos_factor(&mut result, x, false);
    // A subnormal product has lost digits, also where a later factor brings it back: NaN.
    let mut times = |factor: f64| {
        result *= factor;
        if result.abs() < f64::MIN_POSITIVE {
            result = f64::NAN;
        }
    };
    // The powers below assume `u + v = w + x`.
    let excess = u + v - w - x;
    if excess.abs() > 0.5 {
        let base = if u.abs() >= w.abs() { ugh } else { wgh };
        times((base * (-1.0_f64).exp()).powf(excess));
    }
    if u.abs() >= w.abs() {
        if ((vp - up) * (v - 0.5)).abs() < 100.0 * ugh && v > 100.0 {
            times(((v - 0.5) * ((vp - up) / ugh).ln_1p()).exp());
        } else {
            times((vgh / ugh).powf(v - 0.5));
        }
        if ((up - wp) * (w - 0.5)).abs() < 100.0 * wgh && u > 100.0 {
            times(((w - 0.5) * ((up - wp) / wgh).ln_1p()).exp());
        } else {
            times((ugh / wgh).powf(w - 0.5));
        }
        if ((up - xp) * (x - 0.5)).abs() < 100.0 * xgh && u > 100.0 {
            times(((x - 0.5) * ((up - xp) / xgh).ln_1p()).exp());
        } else {
            times((ugh / xgh).powf(x - 0.5));
        }
    } else {
        if ((up - wp) * (u - 0.5)).abs() < 100.0 * wgh && u > 100.0 {
            times(((u - 0.5) * ((up - wp) / wgh).ln_1p()).exp());
        } else {
            times((ugh / wgh).powf(u - 0.5));
        }
        if ((vp - wp) * (v - 0.5)).abs() < 100.0 * wgh && v > 100.0 {
            times(((v - 0.5) * ((vp - wp) / wgh).ln_1p()).exp());
        } else {
            times((vgh / wgh).powf(v - 0.5));
        }
        if ((wp - xp) * (x - 0.5)).abs() < 100.0 * xgh && x > 100.0 {
            times(((x - 0.5) * ((wp - xp) / xgh).ln_1p()).exp());
        } else {
            times((wgh / xgh).powf(x - 0.5));
        }
    }
    result
}

fn is_nonpos_int(x: f64) -> bool {
    x.is_finite() && x <= 0.0 && x == x.trunc()
}

fn four_gammas(mut u: f64, mut v: f64, mut w: f64, mut x: f64) -> f64 {
    if is_nonpos_int(u) || is_nonpos_int(v) {
        return f64::NAN;
    }
    if is_nonpos_int(w) || is_nonpos_int(x) {
        return if u.is_finite() && v.is_finite() && w.is_finite() && x.is_finite() {
            0.0
        } else {
            f64::NAN
        };
    }
    if v.abs() > u.abs() {
        core::mem::swap(&mut u, &mut v);
    }
    if x.abs() > w.abs() {
        core::mem::swap(&mut x, &mut w);
    }
    if u.abs() <= 100.0 && v.abs() <= 100.0 && w.abs() <= 100.0 && x.abs() <= 100.0 {
        let result = gamma(u) * gamma(v) * (rgamma(w) * rgamma(x));
        if result.is_finite() && result != 0.0 {
            return result;
        }
    }
    let result = four_gammas_lanczos(u, v, w, x);
    if result.is_finite() && result != 0.0 {
        return result;
    }
    let result = (gammaln(v) - gammaln(x) + gammaln(u) - gammaln(w)).exp();
    result * (gammasgn(u) * gammasgn(w) * gammasgn(v) * gammasgn(x))
}

/// 1-z transform, DLMF 15.8.4, away from integer c-a-b.
fn transform1(a: f64, b: f64, c: f64, z: Complex<f64>) -> Complex<f64> {
    let factor1 = four_gammas(c, c - a - b, c - a, c - b);
    let factor2 = four_gammas(c, a + b - c, a, b) * cpow(one_minus(z), c - a - b);
    let g1 = HypergeometricSeries::new(a, b, a + b - c + 1.0, one_minus(z));
    let g2 = HypergeometricSeries::new(c - a, c - b, c - a - b + 1.0, one_minus(z));
    let (sum, peak) = two_series(
        (factor1.into(), ln_four_gammas(c, c - a - b, c - a, c - b)),
        g1,
        (
            factor2,
            ln_four_gammas(c, a + b - c, a, b) + (c - a - b) * one_minus(z).norm().ln(),
        ),
        g2,
    );
    checked_gamma_sum(sum, peak, || extended(a, b, c, z))
}

/// `sum` where it is at most `RETRY` times smaller than `size`, the largest of the numbers added; else
/// the value of `fallback`. Without one, `sum` if it keeps ten digits (`KEEP`), or NaN (#353).
fn checked_sum(
    sum: Complex<f64>,
    size: f64,
    fallback: impl FnOnce() -> Option<Complex<f64>>,
) -> Complex<f64> {
    checked_sum_from(1e3, sum, size, fallback)
}

/// [`checked_sum`] of terms with gamma functions for factors, which are themselves good to about 1e-14.
fn checked_gamma_sum(
    sum: Complex<f64>,
    size: f64,
    fallback: impl FnOnce() -> Option<Complex<f64>>,
) -> Complex<f64> {
    checked_sum_from(32.0, sum, size, fallback)
}

fn checked_sum_from(
    retry: f64,
    sum: Complex<f64>,
    size: f64,
    fallback: impl FnOnce() -> Option<Complex<f64>>,
) -> Complex<f64> {
    const KEEP: f64 = 1e5;
    // An infinite size, or a modulus that overflows, says nothing about what has cancelled. A certain
    // overflow has the size 0.
    let within = |limit: f64| {
        (size == 0.0 || size.is_finite() && sum.norm().is_finite())
            && size <= limit * sum.norm()
            && !sum.re.is_nan()
            && !sum.im.is_nan()
    };
    if within(retry) {
        return sum;
    }
    match fallback() {
        Some(value) => value,
        None if within(KEEP) => sum,
        None => cnan(),
    }
}

/// The sum of two series, each times a factor given with the logarithm of its modulus, and the
/// largest term of either, since the terms of one can cancel those of the other. As
/// [`HypergeometricSeries::sum`] where a later term counts, or a term whose factor underflows.
fn two_series(
    (factor1, ln1): (Complex<f64>, f64),
    mut g1: HypergeometricSeries,
    (factor2, ln2): (Complex<f64>, f64),
    mut g2: HypergeometricSeries,
) -> (Complex<f64>, f64) {
    let mut largest = 0.0_f64;
    let (sum, _) = series_eval_with_peak(|| {
        let (u, v) = (factor1 * g1.next(), factor2 * g2.next());
        largest = largest.max(u.norm()).max(v.norm());
        u + v
    });
    let floor = (sum.norm() * EPS).ln();
    let counts = |factor: Complex<f64>, ln: f64, g: HypergeometricSeries| {
        let size = factor.norm();
        if size.is_normal() {
            g.rises_above_ln(floor - size.ln(), f64::INFINITY)
        } else {
            // Out of range: none of its terms is in the sum with its digits.
            HypergeometricSeries::new(g.a, g.b, g.c, g.z).rises_above_ln(floor - ln, f64::INFINITY)
        }
    };
    if counts(factor1, ln1, g1) || counts(factor2, ln2, g2) {
        return (cnan(), f64::INFINITY);
    }
    (sum, largest)
}

/// `ln abs(Γ(u) Γ(v) / (Γ(w) Γ(x)))`.
fn ln_four_gammas(u: f64, v: f64, w: f64, x: f64) -> f64 {
    gammaln(u) + gammaln(v) - gammaln(w) - gammaln(x)
}

/// Sum the generator as `series_eval` does, also returning the largest term
/// norm encountered so callers can detect catastrophic cancellation.
fn series_eval_with_peak(mut g: impl FnMut() -> Complex<f64>) -> (Complex<f64>, f64) {
    let mut result = ZERO;
    let mut peak = 0.0_f64;
    for _ in 0..MAXITER {
        let term = g();
        peak = peak.max(term.norm());
        result += term;
        if term.norm() < result.norm() * EPS {
            return (result, peak);
        }
    }
    (cnan(), peak)
}

/// Compute `power * ln|1 - z| + shift * ln(2)` at 128 bits so large
/// opposite-sign exponents do not lose precision before cancelling.
fn log_pow_one_minus_add_ln2(z: Complex<f64>, power: f64, fallback_re: f64, shift: i32) -> f64 {
    if shift == 0 || power == 0.0 || !fallback_re.is_finite() {
        return add_scaled_ln2(fallback_re, shift);
    }
    let Ok(mut cc) = Consts::new() else {
        return add_scaled_ln2(fallback_re, shift);
    };
    const P: usize = 128;
    let omz_re = B::from_f64(1.0, P).sub(&exact(z.re, P), P, R::ToEven);
    let ln_norm = if z.im == 0.0 {
        if omz_re.is_zero() {
            return add_scaled_ln2(fallback_re, shift);
        }
        omz_re.abs().ln(P, R::ToEven, &mut cc)
    } else {
        let im = exact(z.im, P);
        let norm_sq =
            omz_re
                .mul(&omz_re, P, R::ToEven)
                .add(&im.mul(&im, P, R::ToEven), P, R::ToEven);
        if norm_sq.is_zero() {
            return add_scaled_ln2(fallback_re, shift);
        }
        norm_sq
            .ln(P, R::ToEven, &mut cc)
            .mul(&B::from_f64(0.5, P), P, R::ToEven)
    };
    let ln2 = B::from_f64(2.0, P).ln(P, R::ToEven, &mut cc);
    let total = exact(power, P).mul(&ln_norm, P, R::ToEven).add(
        &B::from_f64(f64::from(shift), P).mul(&ln2, P, R::ToEven),
        P,
        R::ToEven,
    );
    rounded_shifted(&total, 0, &mut cc)
}

/// `value` times two powers, given as pairs of a base and an exponent, from logarithms where one of
/// the powers or a product leaves the normal range.
fn times_powers(value: Complex<f64>, powers: [(Complex<f64>, f64); 2]) -> Complex<f64> {
    let [first, second] = powers.map(|(base, power)| cpow(base, power));
    let product = second * (first * value);
    let normal = |v: Complex<f64>| v.norm().is_normal();
    if normal(first) && normal(second) && normal(first * value) && normal(product) {
        return product;
    }
    let e = powers
        .iter()
        .filter(|(_, power)| *power != 0.0)
        .fold(ZERO, |e, (base, power)| e + *power * cln(*base));
    exp_times(e, value)
}

/// Compute `(1 - z)^power * value` in log-space without forming `0 * inf`.
fn pow_one_minus_times(z: Complex<f64>, power: f64, value: Complex<f64>) -> Complex<f64> {
    let e = if power == 0.0 {
        ZERO
    } else {
        let omz = one_minus(z);
        let log_omz = if omz.im == 0.0 && omz.re > 0.0 {
            Complex::new(omz.re.ln(), 0.0)
        } else {
            cln(omz)
        };
        power * log_omz
    };
    exp_times(e, value)
}

/// Compute `(1 - z)^power * sum` in log-space from an unrounded [`WideComplex`]
/// sum, keeping exponents outside the `f64` range from overflowing or
/// underflowing into `0 * inf`.
fn pow_one_minus_times_wide(
    z: Complex<f64>,
    power: f64,
    sum: &WideComplex,
) -> Option<Complex<f64>> {
    let (mantissa, shift) = sum.scaled_value();
    if !mantissa.re.is_finite() || !mantissa.im.is_finite() {
        return None;
    }
    let e = if power == 0.0 {
        ZERO
    } else {
        let omz = one_minus(z);
        let log_omz = if omz.im == 0.0 && omz.re > 0.0 {
            Complex::new(omz.re.ln(), 0.0)
        } else {
            cln(omz)
        };
        power * log_omz
    };
    let e_re = log_pow_one_minus_add_ln2(z, power, e.re, shift);
    Some(exp_times(Complex::new(e_re, e.im), mantissa))
}

/// Evaluate `2F1(a, b; c; z)` via Pfaff's transformation in `WideComplex`
/// whenever `|z / (z - 1)| < 0.98`, combining `(1 - z)^(-a)` with the
/// arbitrary-precision exponent in log-space.
fn pfaff_precise(
    mut a: f64,
    mut b: f64,
    c: f64,
    z: Complex<f64>,
    max_iter: usize,
) -> Option<Complex<f64>> {
    let w = cdiv(z, z - 1.0);
    if !w.norm().is_finite() || w.norm() >= 0.98 {
        return None;
    }
    if (c - a).abs() < (c - b).abs() {
        core::mem::swap(&mut a, &mut b);
    }
    let sum = precise_series_wide(
        a,
        Some(c - b),
        c,
        w,
        |p| {
            let cc = exact(c, p);
            let zz = WideComplex::new(z, p);
            let denominator = zz.add(&WideComplex::new(Complex::new(-1.0, 0.0), p), p);
            (
                exact(a, p),
                Some(cc.sub(&exact(b, p), p, R::ToEven)),
                cc,
                zz.div(&denominator, p),
            )
        },
        PRECISIONS,
        max_iter,
    )?;
    pow_one_minus_times_wide(z, -a, &sum)
}

/// `(1 - z)^power * value` checked by [`checked_sum`] for a sum `value` with the largest term `peak`.
fn checked_product(
    z: Complex<f64>,
    power: f64,
    value: Complex<f64>,
    peak: f64,
    fallback: impl FnOnce() -> Option<Complex<f64>>,
) -> Complex<f64> {
    // The check is that of the sum: the factor can leave the range.
    let sum = checked_sum(value, peak, || None);
    if (sum.re.is_nan() || sum.im.is_nan() || peak > 1e3 * value.norm())
        && let Some(value) = fallback()
    {
        return value;
    }
    let factor = cpow(one_minus(z), power);
    let product = factor * sum;
    // Also where the factor underflows and the product does not.
    if (product.re.is_nan() || product.im.is_nan() || !factor.norm().is_normal())
        && sum.re.is_finite()
        && sum.im.is_finite()
    {
        return pow_one_minus_times(z, power, sum);
    }
    product
}
/// The defining series, or the one in `z / (z - 1)`, to its last term. Where a parameter is below about
/// -1000 the terms can fall below the last digit of the sum, grow to `1e400` and cancel again.
fn long_series(a: f64, b: f64, c: f64, z: Complex<f64>) -> Option<Complex<f64>> {
    let direct = || {
        if z.norm() >= 1.0 && !is_nonpos_int(a) && !is_nonpos_int(b) {
            return None;
        }
        precise_series_wide(
            a,
            Some(b),
            c,
            z,
            |p| {
                (
                    exact(a, p),
                    Some(exact(b, p)),
                    exact(c, p),
                    WideComplex::new(z, p),
                )
            },
            PRECISIONS,
            LONG_ITER,
        )
        .map(|sum| sum.value())
    };
    let pfaff = || pfaff_precise(a, b, c, z, LONG_ITER);
    if (z - 1.0).norm() < 1.0 {
        direct().or_else(pfaff)
    } else {
        pfaff().or_else(direct)
    }
}

/// `2F1` with extended precision, for a sum that has lost its digits: the whole series, or the
/// continuation. The series first, as the cost of the continuation grows with the parameters, except
/// where it needs more than about [`LONG_ITER`] terms.
fn extended(a: f64, b: f64, c: f64, z: Complex<f64>) -> Option<Complex<f64>> {
    let ratio = z.norm().min(cdiv(z, z - 1.0).norm());
    let value = if ratio < 0.998 || is_nonpos_int(a) || is_nonpos_int(b) {
        long_series(a, b, c, z).or_else(|| continued(a, b, c, z))
    } else {
        continued(a, b, c, z).or_else(|| long_series(a, b, c, z))
    }?;
    // Real on the real axis below 1; `z / (z - 1)` has a zero of the other sign.
    let real = z.im == 0.0 && z.re < 1.0 && value.im == 0.0;
    Some(if real {
        Complex::new(value.re, z.im)
    } else {
        value
    })
}

/// A series times gamma functions and a power, one of the two parts of a connection formula.
struct Part {
    value: Complex<f64>,
    /// The size of the largest term, which measures what cancels.
    size: f64,
    ln_size: f64,
    /// `value = exp(e) w`, also where it is out of range.
    e: Complex<f64>,
    w: Complex<f64>,
}

impl Part {
    /// `sign Γ(u) Γ(v) / (Γ(w) Γ(x)) base^power sum` for `gammas = [u, v, w, x]`, with `peak` the
    /// largest term of `sum`. From logarithms if any product leaves the normal range.
    fn new(
        gammas: [f64; 4],
        sign: f64,
        base: Complex<f64>,
        power: f64,
        (sum, peak): (Complex<f64>, f64),
    ) -> Self {
        let [u, v, w, x] = gammas;
        if is_nonpos_int(w) || is_nonpos_int(x) {
            return Self::none();
        }
        let ln_base = if base.im == 0.0 && base.re > 0.0 {
            Complex::new(base.re.ln(), 0.0)
        } else {
            cln(base)
        };
        let e = ln_four_gammas(u, v, w, x) + power * ln_base;
        let signed = sum * (sign * gammasgn(u) * gammasgn(v) * gammasgn(w) * gammasgn(x));
        let largest = peak.max(sum.norm());
        let ln_size = e.re + largest.ln();
        let gammas = sign * four_gammas(u, v, w, x);
        let power = cpow(base, power);
        let factor = gammas * power;
        let value = factor * sum;
        let in_range = [gammas.abs(), power.norm(), factor.norm()]
            .iter()
            .all(|v| v.is_normal())
            && (value.norm().is_normal() || sum == ZERO);
        if in_range {
            Self {
                value,
                size: factor.norm() * largest,
                ln_size,
                e,
                w: signed,
            }
        } else {
            Self {
                value: exp_times(e, signed),
                size: ln_size.exp(),
                ln_size,
                e,
                w: signed,
            }
        }
    }

    fn none() -> Self {
        Self {
            value: ZERO,
            size: 0.0,
            ln_size: f64::NEG_INFINITY,
            e: ZERO,
            w: ZERO,
        }
    }

    /// The sum of two parts and the size of the larger one. A sum that certainly overflows, which is
    /// the larger part by three orders of magnitude and has lost fewer digits, has the size 0.
    fn add(&self, other: &Self) -> (Complex<f64>, f64) {
        let mut sum = self.value + other.value;
        if sum.re.is_nan() || sum.im.is_nan() {
            sum = add_exp_terms(self.e, self.w, other.e, other.w);
        }
        if sum.re.is_infinite() || sum.im.is_infinite() {
            let ln = |part: &Self| part.e.re + part.w.norm().ln();
            let (one, two) = (ln(self), ln(other));
            let digits = 1e3_f64.ln();
            if (one - two).abs() > digits
                && self.ln_size.max(other.ln_size) - one.max(two) < digits
                && !sum.re.is_nan()
                && !sum.im.is_nan()
            {
                return (sum, 0.0);
            }
        }
        (sum, self.size.max(other.size))
    }
}

/// The sum of a series with logarithms and the largest size of its terms. `term` gives a factor, whose
/// modulus is `first` times that of the terms of `like`, the sum of digamma functions and a
/// logarithm that multiplies it, and the size of what went into that sum: next to a pole
/// of a digamma function all its digits can cancel. Does not end before the term `from`. A NaN
/// and an infinity where it does not converge or a later term counts.
fn log_series(
    mut term: impl FnMut() -> (Complex<f64>, Complex<f64>, f64),
    from: f64,
    like: Option<(HypergeometricSeries, f64)>,
) -> (Complex<f64>, f64) {
    let (mut sum, mut peak, mut weight) = (ZERO, 0.0_f64, 1.0_f64);
    for k in 0..MAXITER {
        let (factor, logs, size) = term();
        let term = logs * factor;
        sum += term;
        weight = weight.max(size);
        peak = peak.max(weight * factor.norm());
        let floor = sum.norm() * EPS;
        if floor.is_finite() && term.norm() < floor && k as f64 >= from {
            let later = like.is_some_and(|(series, first)| {
                let rest = HypergeometricSeries {
                    k: k as f64,
                    term: ZERO,
                    ..series
                };
                rest.rises_above_ln(floor.ln() - first.ln() - weight.ln(), f64::INFINITY)
            });
            if later {
                break;
            }
            return (sum, peak);
        }
    }
    (cnan(), f64::INFINITY)
}

/// The part of DLMF 15.8.10 with a logarithm, for `m >= 0`.
fn transform1_limit_series(a: f64, b: f64, m: f64, z: Complex<f64>) -> (Complex<f64>, f64) {
    let first = rgamma(m + 1.0);
    if !first.is_normal() {
        return (cnan(), f64::INFINITY);
    }
    let mut d1 = digamma(a);
    let mut d2 = digamma(b);
    let mut d3 = digamma(1.0 + m);
    let mut d4 = digamma(1.0);
    let omz = one_minus(z);
    let log_1_z = cln(omz);
    let mut factor = Complex::new(first, 0.0);
    let mut k = 0.0;
    log_series(
        || {
            let size = d1.abs() + d2.abs() + d3.abs() + log_1_z.norm();
            let term = (factor, d1 + d2 - d3 - d4 + log_1_z, size);
            d1 += 1.0 / (a + k);
            d2 += 1.0 / (b + k);
            d3 += 1.0 / (1.0 + m + k);
            d4 += 1.0 / (1.0 + k);
            factor *= (a + k) * (b + k) / ((k + 1.0) * (m + k + 1.0)) * omz;
            k += 1.0;
            term
        },
        0.0,
        Some((HypergeometricSeries::new(a, b, m + 1.0, omz), first)),
    )
}

fn transform1_limit(a: f64, b: f64, c: f64, m: f64, z: Complex<f64>) -> Complex<f64> {
    if !m.is_finite() || m.abs() > f64::from(MAX_TERMINATING) {
        return cnan();
    }
    let omz = one_minus(z);
    let sign_m = (-1.0_f64).powf(m + 1.0);
    let finite = |a: f64, b: f64, m: f64| HypergeometricSeries::new(a, b, 1.0 - m, omz).sum_of(m);
    let (finite, tail) = if m >= 0.0 {
        (
            if m == 0.0 {
                Part::none()
            } else {
                Part::new([m, c, a + m, b + m], 1.0, omz, 0.0, finite(a, b, m))
            },
            Part::new(
                [c, 1.0, a, b],
                sign_m,
                omz,
                m,
                transform1_limit_series(a + m, b + m, m, z),
            ),
        )
    } else {
        (
            Part::new([-m, c, a, b], 1.0, omz, m, finite(a + m, b + m, -m)),
            Part::new(
                [c, 1.0, a + m, b + m],
                sign_m,
                omz,
                0.0,
                transform1_limit_series(a, b, -m, z),
            ),
        )
    };
    let (sum, size) = finite.add(&tail);
    checked_gamma_sum(sum, size, || extended(a, b, c, z))
}

/// 1/z transform, DLMF 15.8.2, away from integer a-b.
fn transform2(a: f64, b: f64, c: f64, z: Complex<f64>) -> Complex<f64> {
    if let (Some(s1), Some(s2)) = (
        precise_inverse_series(a, b, c, z),
        precise_inverse_series(b, a, c, z),
    ) {
        let part = |a: f64, b: f64, sum| Part::new([c, b - a, b, c - a], 1.0, -z, -a, (sum, 0.0));
        let (sum, size) = part(a, b, s1).add(&part(b, a, s2));
        return checked_gamma_sum(sum, size, || extended(a, b, c, z));
    }
    let factor1 = four_gammas(c, b - a, b, c - a) * cpow(-z, -a);
    let factor2 = four_gammas(c, a - b, a, c - b) * cpow(-z, -b);
    let iz = cdiv(ONE, z);
    let g1 = HypergeometricSeries::new(a, a - c + 1.0, a - b + 1.0, iz);
    let g2 = HypergeometricSeries::new(b, b - c + 1.0, b - a + 1.0, iz);
    let (sum, peak) = two_series(
        (
            factor1,
            ln_four_gammas(c, b - a, b, c - a) - a * z.norm().ln(),
        ),
        g1,
        (
            factor2,
            ln_four_gammas(c, a - b, a, c - b) - b * z.norm().ln(),
        ),
        g2,
    );
    checked_gamma_sum(sum, peak, || extended(a, b, c, z))
}

fn precise_inverse_series(a: f64, b: f64, c: f64, z: Complex<f64>) -> Option<Complex<f64>> {
    precise_series_with(a, Some(a - c + 1.0), a - b + 1.0, cdiv(ONE, z), |p| {
        let aa = exact(a, p);
        let one = B::from_f64(1.0, p);
        let ac = aa.sub(&exact(c, p), p, R::ToEven).add(&one, p, R::ToEven);
        let ab = aa.sub(&exact(b, p), p, R::ToEven).add(&one, p, R::ToEven);
        (
            aa,
            Some(ac),
            ab,
            WideComplex::new(ONE, p).div(&WideComplex::new(z, p), p),
        )
    })
}

/// Infinite part of the 1/z transform at nonnegative integer a-b=m.
/// The c-a integer variant continues past the zero-times-digamma-pole limit.
fn transform2_limit_series(a: f64, b: f64, c: f64, m: f64, z: Complex<f64>) -> (Complex<f64>, f64) {
    let n = c - a;
    let integer_n = (n - n.round()).abs() < EPS;
    let mut d1 = digamma(1.0);
    let mut d2 = digamma(1.0 + m);
    let mut d3 = digamma(a);
    let mut d4 = digamma(n);
    let log_neg_z = cln(-z);
    let first = poch(b, m) * poch(1.0 - c + b, m) * rgamma(m + 1.0);
    if !first.is_normal() && first != 0.0 || first == 0.0 && !integer_n {
        return (cnan(), f64::INFINITY);
    }
    let mut factor = Complex::new(first, 0.0);
    let mut k = 0.0;
    // For an integer `n` the terms from `n` on are of another form, and their ratio stays below 1 from
    // where `(a + k) / (m + k + 1)` is below `abs(z)`.
    let (from, like) = if integer_n {
        let r = z.norm();
        (n.max((a - r * (m + 1.0)) / (r - 1.0)).max(-a) + 1.0, None)
    } else {
        let like = HypergeometricSeries::new(a, a - c + 1.0, m + 1.0, cdiv(ONE, z));
        (0.0, Some((like, first.abs())))
    };
    let mut spoilt = false;
    let (sum, peak) = log_series(
        || {
            let term = if !integer_n || k < n {
                let size = d1.abs() + d2.abs() + d3.abs() + d4.abs() + log_neg_z.norm();
                let term = (factor, d1 + d2 - d3 - d4 + log_neg_z, size);
                d1 += 1.0 / (1.0 + k);
                d2 += 1.0 / (1.0 + m + k);
                d3 += 1.0 / (a + k);
                d4 -= 1.0 / (c - a - k - 1.0);
                factor *= cdiv(
                    Complex::new(
                        (b + m + k) * (1.0 - c + b + m + k) / ((k + 1.0) * (m + k + 1.0)),
                        0.0,
                    ),
                    z,
                );
                term
            } else {
                if k == n {
                    // Reflection gives (-1)^(m+n) binom(c-1,b-1)
                    // poch(c-a+1,m-1) / z^k at the removable singularity.
                    factor = cdiv(
                        Complex::new(
                            (-1.0_f64).powf(m + n)
                                * binom(c - 1.0, b - 1.0)
                                * poch(c - a + 1.0, m - 1.0),
                            0.0,
                        ),
                        cpow(z, k),
                    );
                    spoilt = !factor.norm().is_normal();
                }
                let term = (factor, ONE, 1.0);
                factor *= cdiv(
                    Complex::new(
                        (b + m + k) * (k + a - c + 1.0) / ((k + 1.0) * (m + k + 1.0)),
                        0.0,
                    ),
                    z,
                );
                term
            };
            k += 1.0;
            term
        },
        from,
        like,
    );
    if spoilt {
        return (cnan(), f64::INFINITY);
    }
    (sum, peak)
}

fn transform2_limit(a: f64, b: f64, c: f64, m: f64, z: Complex<f64>) -> Complex<f64> {
    if !m.is_finite() || !(0.0..=f64::from(MAX_TERMINATING)).contains(&m) {
        return cnan();
    }
    let finite = if m == 0.0 {
        Part::none()
    } else {
        let series = HypergeometricSeries::new(b, b - c + 1.0, 1.0 - m, cdiv(ONE, z));
        Part::new([c, m, a, c - b], 1.0, -z, -b, series.sum_of(m))
    };
    let tail = Part::new(
        [c, 1.0, a, c - b],
        1.0,
        -z,
        -a,
        transform2_limit_series(a, b, c, m, z),
    );
    let (sum, size) = finite.add(&tail);
    checked_gamma_sum(sum, size, || extended(a, b, c, z))
}

/// `Im F(a, b; c; x + iy)` for a tiny `y != 0`, to first order in `y`: `y F'(x)` (DLMF 15.5.1), plus
/// half of the jump across the cut for `x > 1` (DLMF 15.2.3). `None` where that does not apply.
///
/// The transformations of the complex `z` round a subnormal `y`, and their phases leave about
/// `1e-16 |F|` in the imaginary part, however small it is.
fn imaginary_next_to_the_axis(a: f64, b: f64, c: f64, z: Complex<f64>) -> Option<f64> {
    // The next term is smaller by about `(y p^2 / (1 - x))^2` for parameters up to `p`.
    let tiny = z.im != 0.0 && z.im.abs() < 1e-100;
    if !tiny || z.re == 1.0 || a.abs().max(b.abs()).max(c.abs()) > 1e10 {
        return None;
    }
    let linear = slope(a, b, c, z)?.scale(z.im);
    let im = if z.re < 1.0 {
        linear
    } else {
        half_jump(a, b, c, z.re)?.scale(z.im.signum()).add(linear)
    };
    let im = im.value();
    (!im.is_nan()).then_some(im)
}

/// `Re F'(x)` for `z = x + i0` or `x - i0` (DLMF 15.5.1).
fn slope(a: f64, b: f64, c: f64, z: Complex<f64>) -> Option<Sc<f64>> {
    let side = Complex::new(z.re, 0.0_f64.copysign(z.im));
    let direct = || {
        let value = hyp2f1(a + 1.0, b + 1.0, c + 1.0, side).re;
        value.is_normal().then(|| Sc::new(value))
    };
    // (1-z)^(c-a-b-1) F(c-a, c-b; c+1; z), DLMF 15.8.1.
    let turned = || {
        let rest = hyp2f1(c - a, c - b, c + 1.0, side);
        if !rest.re.is_normal() || !rest.im.is_finite() {
            return None;
        }
        let rest = if z.re < 1.0 {
            Sc::new(rest.re)
        } else {
            // the phase of the power, from `c - a - b - 1 = near + offset - 1`
            let (near, offset) = excess(a, b, c);
            let sign = if (near * 0.5).fract() == 0.0 {
                -1.0
            } else {
                1.0
            };
            Sc::new(rest.re)
                .scale(sign * super::cospi(offset))
                .add(Sc::new(rest.im).scale(sign * super::sinpi(offset) * z.im.signum()))
        };
        let base = if z.re < 1.0 {
            [1.0, -z.re]
        } else {
            [z.re, -1.0]
        };
        let mut power = Product::new()?;
        power.power(&base, &[c, -a, -b, -1.0]);
        Some(power.value().mul(rest))
    };
    // `Im F(x + ih) / h` at the exact parameters, without a cut. It loses digits where `F'` is much
    // smaller than `F`. The next term is smaller by about `(h p^2 / (1 - x))^2`.
    let step = || {
        let h = 1e-60;
        if z.re > 1.0 {
            return None;
        }
        let im = off_axis(a, b, c, Complex::new(z.re, h)).im;
        im.is_normal().then(|| {
            Sc::new(im)
                .scale(1.0 / h)
                .scale(c)
                .over(Sc::new(a))
                .over(Sc::new(b))
        })
    };
    // Where `c - a` or `c - b` is 0, -1, ..., the second form is a power times a polynomial, and the
    // first can lose all digits. Next to these values the rounding of `a + 1` and `c + 1` decides.
    let (ca, e_ca) = difference(c, a);
    let (cb, e_cb) = difference(c, b);
    let polynomial = (e_ca == 0.0 && is_nonpos_int(ca)) || (e_cb == 0.0 && is_nonpos_int(cb));
    let nearly = |v: f64| v < 0.5 && (v - v.round()).abs() < 1e-3;
    let value = if polynomial || ca.abs().min(cb.abs()) < 1e-3 {
        turned().or_else(direct)
    } else if (nearly(ca) || nearly(cb)) && a.abs().min(b.abs()) > 1e-3 {
        step().or_else(turned).or_else(direct)
    } else {
        // `direct` is out of range where `F` is, as next to 1.
        direct().or_else(turned)
    }?;
    Some(value.scale(a).scale(b).over(Sc::new(c)))
}

fn next_to_an_integer(v: f64) -> bool {
    v != v.round() && (v - v.round()).abs() < 1e-3
}

/// `c - a - b` as an integer and the rest, with the rounding errors of both differences: next to a
/// pole of `Γ(c-a-b+1)` they decide.
fn excess(a: f64, b: f64, c: f64) -> (f64, f64) {
    let (first, e1) = difference(c, a);
    let (s, e2) = difference(first, b);
    let near = s.round();
    (near, (s - near) + (e1 + e2))
}

/// A product of Gamma functions and powers of any size. The logarithms of large factors are summed in
/// multiprecision: in `f64`, `ln Γ(1e10) = 2e11` leaves no digits of `Γ`.
struct Product {
    ln: B,
    rest: Sc<f64>,
    consts: Consts,
}

impl Product {
    /// Bits of the logarithms: their integer part has at most 50.
    const P: usize = 256;

    fn new() -> Option<Self> {
        Some(Self {
            ln: B::from_f64(0.0, Self::P),
            rest: Sc::new(1.0),
            consts: Consts::new().ok()?,
        })
    }

    fn scale(&mut self, factor: f64) {
        self.rest = self.rest.scale(factor);
    }

    /// Multiply by `Γ(v + error)`, or divide by it if `inverse`. The product is 0 after a division at
    /// a pole.
    fn gamma(&mut self, v: f64, error: f64, inverse: bool) {
        if v < 0.5 {
            // 1/Γ(v) = sin(πv) Γ(1-v) / π
            let near = v.round();
            let offset = (v - near) + error;
            let sign = if (near * 0.5).fract() == 0.0 {
                1.0
            } else {
                -1.0
            };
            let sine = if offset.abs() < 1e-100 {
                Sc::new(sign * offset) // sin(πv) would round in the subnormal range
            } else {
                Sc::new(sign * super::sinpi(offset)).scale(FRAC_1_PI)
            };
            self.rest = if inverse {
                self.rest.mul(sine)
            } else {
                self.rest.over(sine)
            };
            let (reflected, e) = difference(1.0, v);
            self.positive_gamma(reflected, e - error, !inverse);
        } else {
            self.positive_gamma(v, error, inverse);
        }
    }

    fn positive_gamma(&mut self, v: f64, error: f64, inverse: bool) {
        if v < 100.0 {
            let value = Sc::new(gamma(v + error));
            self.rest = if inverse {
                self.rest.over(value)
            } else {
                self.rest.mul(value)
            };
            return;
        }
        // Stirling's series, DLMF 5.11.1. Its sum is small enough for `f64`.
        let p = Self::P;
        let v_rounded = v + error;
        let r = 1.0 / (v_rounded * v_rounded);
        let tail = 0.5 * (2.0 * PI).ln()
            + (1.0 / 12.0 - r * (1.0 / 360.0 - r * (1.0 / 1260.0 - r / 1680.0))) / v_rounded;
        let big = exact_sum(&[v, error], p);
        let ln = big
            .ln(p, R::ToEven, &mut self.consts)
            .mul(&exact_sum(&[v, error, -0.5], p), p, R::ToEven)
            .sub(&big, p, R::ToEven)
            .add(&exact(tail, p), p, R::ToEven);
        self.ln = if inverse {
            self.ln.sub(&ln, p, R::ToEven)
        } else {
            self.ln.add(&ln, p, R::ToEven)
        };
    }

    /// Multiply by a power, with base and exponent given as exact sums.
    fn power(&mut self, base: &[f64], exponent: &[f64]) {
        let p = Self::P;
        let ln = exact_sum(base, p).ln(p, R::ToEven, &mut self.consts);
        self.ln = self
            .ln
            .add(&ln.mul(&exact_sum(exponent, p), p, R::ToEven), p, R::ToEven);
    }

    fn value(mut self) -> Sc<f64> {
        if self.rest.m == 0.0 || self.ln.is_zero() {
            return self.rest;
        }
        // e^ln = 2^k e^r
        let p = Self::P;
        let ln2 = B::from_f64(2.0, p).ln(p, R::ToEven, &mut self.consts);
        let k = rounded_shifted(&self.ln.div(&ln2, p, R::ToEven), 0, &mut self.consts).round();
        let r = self
            .ln
            .sub(&ln2.mul(&exact(k, p), p, R::ToEven), p, R::ToEven);
        let r = rounded_shifted(&r, 0, &mut self.consts);
        if !k.is_finite() {
            return Sc::new(f64::NAN);
        }
        self.rest.mul(Sc {
            m: r.exp(),
            e: k as i64,
        })
    }
}

/// The exact sum of `terms`, for a working precision `p` that holds it.
fn exact_sum(terms: &[f64], p: usize) -> B {
    terms.iter().fold(B::from_f64(0.0, p), |sum, &t| {
        sum.add(&exact(t, p), p, R::ToEven)
    })
}

/// `Im F(a, b; c; x + i0)` for `x > 1`: with `s = c - a - b`,
/// `π Γ(c) / (Γ(a) Γ(b) Γ(s+1)) (x-1)^s F(c-a, c-b; s+1; 1-x)`.
fn half_jump(a: f64, b: f64, c: f64, x: f64) -> Option<Sc<f64>> {
    let (near, offset) = excess(a, b, c);
    let s = near + offset;
    let (ca, e_ca) = difference(c, a);
    let (cb, e_cb) = difference(c, b);
    let argument = Complex::new(1.0 - x, 0.0);
    let w = Complex::new((x - 1.0) / x, 0.0);
    let bits: &[usize] = if offset.abs() < 1e-40 {
        &[1280, 2560]
    } else {
        &[256, 512, 1024]
    };
    let mut factor = Product::new()?;
    factor.scale(PI);
    factor.gamma(c, 0.0, false);
    if s < -0.5 && offset == 0.0 {
        // F/Γ(s+1) for s = -n is (c-a)_n (c-b)_n / n! (1-x)^n F(a, b; n+1; 1-x), DLMF 15.2.3_5,
        // with (c-a)_n = Γ(b) / Γ(c-a) and (c-b)_n = Γ(a) / Γ(c-b). It vanishes where `F` is a power
        // of `1-z` times a polynomial.
        let n = -near;
        factor.gamma(ca, e_ca, true);
        factor.gamma(cb, e_cb, true);
        if factor.rest.m == 0.0 {
            return Some(Sc::zero());
        }
        factor.gamma(n + 1.0, 0.0, true);
        if (n * 0.5).fract() != 0.0 {
            factor.scale(-1.0);
        }
        let f = hyp2f1(a, b, n + 1.0, argument).re;
        if f.is_normal() {
            factor.scale(f);
            return Some(factor.value());
        }
        // x^(-a) F(a, n+1-b; n+1; (x-1)/x), DLMF 15.8.1.
        let sum = precise_series_wide(
            a,
            Some(n + 1.0 - b),
            n + 1.0,
            w,
            |p| {
                let c = exact_sum(&[n, 1.0], p);
                (
                    exact(a, p),
                    Some(exact_sum(&[n, 1.0, -b], p)),
                    c,
                    ratio(x, p),
                )
            },
            bits,
            LONG_ITER,
        )?;
        factor.power(&[x], &[-a]);
        return Some(factor.value().mul(sum.real_sc()));
    }
    factor.gamma(a, 0.0, true);
    factor.gamma(b, 0.0, true);
    factor.gamma(near + 1.0, offset, true);
    factor.power(&[x, -1.0], &[c, -a, -b]);
    if factor.rest.m == 0.0 {
        return Some(Sc::zero());
    }
    let general = || {
        let f = hyp2f1(ca, cb, s + 1.0, argument).re;
        f.is_normal().then(|| Sc::new(f))
    };
    // Next to a pole of Γ(s+1), or to parameters where the series ends, the rounding of `s + 1` is too
    // large for the general function.
    let pole = s < -0.5 && offset.abs() < 1e-3;
    let rounding_decides = pole || [a, b, ca, cb].into_iter().any(next_to_an_integer);
    if !rounding_decides && let Some(f) = general() {
        return Some(factor.value().mul(f));
    }
    // x^(a-c) F(c-a, 1-a; s+1; (x-1)/x), DLMF 15.8.1, or the same with `a` and `b` exchanged. The one
    // with the smaller first parameter, 0 for a power of `1-z`, needs fewer terms.
    let orders = if ca.abs() <= cb.abs() {
        [(a, b), (b, a)]
    } else {
        [(b, a), (a, b)]
    };
    let precise = orders.into_iter().find_map(|(a, b)| {
        let sum = precise_series_wide(
            c - a,
            Some(1.0 - a),
            s + 1.0,
            w,
            |p| {
                (
                    exact_sum(&[c, -a], p),
                    Some(exact_sum(&[1.0, -a], p)),
                    exact_sum(&[c, -a, -b, 1.0], p),
                    ratio(x, p),
                )
            },
            bits,
            LONG_ITER,
        )?;
        Some((a, sum))
    });
    let Some((a, sum)) = precise else {
        // too slow for large `x`
        return if pole { None } else { general() }.map(|f| factor.value().mul(f));
    };
    factor.power(&[x], &[a, -c]);
    Some(factor.value().mul(sum.real_sc()))
}

/// `(x - 1) / x`.
fn ratio(x: f64, p: usize) -> WideComplex {
    let y = exact_sum(&[x, -1.0], p);
    WideComplex {
        re: y.div(&exact(x, p), p, R::ToEven),
        im: B::from_f64(0.0, p),
    }
}

/// `a - b` and its rounding error.
fn difference(a: f64, b: f64) -> (f64, f64) {
    let d = a - b;
    let t = d - a;
    (d, (a - (d - t)) - (b + t))
}

/// Gauss's hypergeometric function for complex z and real parameters.
pub(crate) fn hyp2f1(a: f64, b: f64, c: f64, z: Complex<f64>) -> Complex<f64> {
    if a.is_nan() || b.is_nan() || c.is_nan() || z.re.is_nan() || z.im.is_nan() {
        return cnan();
    }
    if a == 0.0 || b == 0.0 {
        return ONE;
    }
    let z_abs = z.norm();
    if !z.re.is_finite() || !z.im.is_finite() {
        return cnan();
    }
    if z_abs == 0.0 {
        return if c != 0.0 {
            ONE
        } else {
            Complex::new(f64::NAN, 0.0)
        };
    }
    let a_neg_int = a == a.trunc() && a < 0.0;
    let b_neg_int = b == b.trunc() && b < 0.0;
    let c_non_pos_int = c == c.trunc() && c <= 0.0;
    if c_non_pos_int && !((a_neg_int && c <= a && a < 0.0) || (b_neg_int && c <= b && b < 0.0)) {
        return Complex::new(f64::INFINITY, 0.0);
    }
    if a_neg_int || b_neg_int {
        if let Some(value) = precise_series(a, Some(b), c, z) {
            return value;
        }
        // Terminate at the smaller degree when both parameters are negative
        // integers, avoiding a later 0/0 if c is also nonpositive integral.
        let degree = if a_neg_int && b_neg_int {
            if a > b {
                a.abs()
            } else {
                b.abs()
            }
        } else if a_neg_int {
            a.abs()
        } else {
            b.abs()
        };
        let (sum, peak) = HypergeometricSeries::new(a, b, c, z).sum_of(degree + 1.0);
        return checked_sum(sum, peak, || extended(a, b, c, z));
    }
    // Kummer's theorem, DLMF 15.4.26, for the real part. The imaginary part is `F'(-1) Im z`; the
    // next term is smaller by about `(Im z p^2)^2` for parameters up to `p`.
    if (z + 1.0).norm() < EPS && (1.0 + a - b - c).abs() < EPS && !c_non_pos_int {
        let re = four_gammas(a - b + 1.0, 0.5 * a + 1.0, a + 1.0, 0.5 * a - b + 1.0);
        let im = if z.im == 0.0 {
            0.0
        } else if a.abs().max(b.abs()).max(c.abs()) <= 1e4
            && let Some(slope) = slope(a, b, c, z)
        {
            slope.scale(z.im).value()
        } else {
            imaginary_next_to_the_axis(a, b, c, z).unwrap_or_else(|| off_axis(a, b, c, z).im)
        };
        return Complex::new(re, im);
    }
    // Unlike xsf's tolerance shortcut, no finite neighbor is called divergent.
    // Handle the pole before the power identities can form infinity * zero.
    if z == ONE && c - a - b <= 0.0 && !c_non_pos_int {
        return Complex::new(f64::INFINITY, 0.0);
    }
    let value = off_axis(a, b, c, z);
    if z_abs >= 0.98
        && !value.re.is_nan()
        && let Some(im) = imaginary_next_to_the_axis(a, b, c, z)
    {
        // Where the two agree, the transformations have lost nothing, and need fewer logarithms.
        let agree = (value.im - im).abs() <= 1e-11 * im.abs();
        if !agree {
            return Complex::new(value.re, im);
        }
    }
    value
}

/// [`hyp2f1`] after its special values.
fn off_axis(mut a: f64, mut b: f64, c: f64, z: Complex<f64>) -> Complex<f64> {
    let z_abs = z.norm();
    let c_non_pos_int = is_nonpos_int(c);
    // DLMF 15.4.6, after polynomial/pole handling (cancellation of a
    // nonpositive integer denominator has a different terminating convention).
    if a == c {
        return cpow(one_minus(z), -b);
    }
    if b == c {
        return cpow(one_minus(z), -a);
    }
    if z_abs < 0.98
        && let Some(value) = precise_series(a, Some(b), c, z)
    {
        return value;
    }
    let ca = c - a;
    let cb = c - b;
    let ca_neg_int = ca == ca.trunc() && ca < 0.0;
    let cb_neg_int = cb == cb.trunc() && cb < 0.0;
    if ca_neg_int || cb_neg_int {
        let degree = if cb_neg_int { cb.abs() } else { ca.abs() };
        if let Some(sum) = precise_series_wide(
            ca,
            Some(cb),
            c,
            z,
            |p| {
                let cc = exact(c, p);
                (
                    cc.sub(&exact(a, p), p, R::ToEven),
                    Some(cc.sub(&exact(b, p), p, R::ToEven)),
                    cc,
                    WideComplex::new(z, p),
                )
            },
            &[256, 512, 1024],
            MAXITER,
        ) && let Some(value) = pow_one_minus_times_wide(z, c - a - b, &sum)
        {
            return value;
        }
        let (value, peak) = HypergeometricSeries::new(ca, cb, c, z).sum_of(degree + 2.0);
        return checked_product(z, c - a - b, value, peak, || extended(a, b, c, z));
    }
    // Gauss's summation theorem, DLMF 15.4.20.
    if z == ONE && c - a - b > 0.0 && !c_non_pos_int {
        return Complex::new(four_gammas(c, c - a - b, ca, cb), 0.0);
    }
    if z_abs < 0.9 && z.re >= 0.0 {
        if ca < a && cb < b {
            let (value, peak) = HypergeometricSeries::new(ca, cb, c, z).sum();
            return checked_product(z, c - a - b, value, peak, || extended(a, b, c, z));
        }
        let (sum, peak) = HypergeometricSeries::new(a, b, c, z).sum();
        return checked_sum(sum, peak, || extended(a, b, c, z));
    }
    if (0.9..1.1).contains(&z_abs) && one_minus(z).norm() >= 0.9 && z.re >= 0.0 {
        let half = one_minus(0.5 * z);
        let value = if (ca <= a && cb < b) || (ca < a && cb <= b) {
            precise_lopez_temme(a, b, c, z, true)
                .map(|v| times_powers(v, [(half, a - c), (one_minus(z), c - a - b)]))
        } else {
            precise_lopez_temme(a, b, c, z, false)
                .map(|v| times_powers(v, [(half, -a), (ONE, 0.0)]))
        };
        return value.or_else(|| extended(a, b, c, z)).unwrap_or_else(cnan);
    }
    // Pfaff's z/(z-1) transformation avoids cancellation for Re(z) < 0.
    if z_abs < 1.1 && z.re < 0.0 {
        if 0.0 < b && b < a && a < c {
            core::mem::swap(&mut a, &mut b);
        }
        let w = cdiv(z, z - 1.0);
        let mut g = HypergeometricSeries::new(a, c - b, c, w);
        let mut absolute_sum = 0.0;
        let value = series_eval(|| {
            let term = g.next();
            absolute_sum += term.norm();
            term
        });
        let value = if g.rises_above(value.norm() * EPS) {
            absolute_sum = f64::INFINITY;
            cnan()
        } else {
            value
        };
        // Retain xsf's order in well-conditioned sums (some parity rows
        // allow just four epsilons), but not after cancellation ate digits
        // or when `(1 - z)^(-a)` overflows/underflows.
        let prefactor = cpow(one_minus(z), -a);
        if absolute_sum <= 4.0 * value.norm()
            && value.re.is_finite()
            && value.im.is_finite()
            && prefactor.re.is_finite()
            && prefactor.im.is_finite()
            && prefactor.norm() >= f64::MIN_POSITIVE
        {
            let prod = prefactor * value;
            if prod.re.is_finite() && prod.im.is_finite() {
                return prod;
            }
        }
        if let Some(sum) = precise_series_wide(
            a,
            Some(c - b),
            c,
            w,
            |p| {
                let cc = exact(c, p);
                let zz = WideComplex::new(z, p);
                let denominator = zz.add(&WideComplex::new(Complex::new(-1.0, 0.0), p), p);
                (
                    exact(a, p),
                    Some(cc.sub(&exact(b, p), p, R::ToEven)),
                    cc,
                    zz.div(&denominator, p),
                )
            },
            &[256, 512, 1024],
            MAXITER,
        ) && let Some(result) = pow_one_minus_times_wide(z, -a, &sum)
        {
            return result;
        }
        return checked_product(z, -a, value, absolute_sum, || extended(a, b, c, z));
    }
    if (0.9..1.1).contains(&z_abs) {
        let m = c - a - b;
        if (m - m.round()).abs() < EPS {
            return transform1_limit(a, b, c, m.round(), z);
        }
        return transform1(a, b, c, z);
    }
    let m = a - b;
    if (m - m.round()).abs() < EPS {
        if b > a {
            core::mem::swap(&mut a, &mut b);
        }
        return transform2_limit(a, b, c, (a - b).round(), z);
    }
    transform2(a, b, c, z)
}

/// Near-zero branch of complex expm1 in `xsf/cpu/exp.h`. Called only with
/// |Re(z)| < 1 and |Im(z)| < 1, so no nonfinite/large-argument branches apply.
fn cexpm1(z: Complex<f64>) -> Complex<f64> {
    let ezr = expm1(z.re);
    Complex::new(ezr * z.im.cos() + cosm1(z.im), (ezr + 1.0) * z.im.sin())
}

/// Kummer's confluent hypergeometric M(a,b,z), including the `1e300` sentinel
/// conversion of the complex wrapper in `cpu/specfun.h`.
pub(crate) fn hyp1f1(a: f64, b: f64, z: Complex<f64>) -> Complex<f64> {
    if a.is_nan() || b.is_nan() || z.re.is_nan() || z.im.is_nan() {
        return cnan();
    }
    let mut result = cchg(a, b, z);
    if result.re == 1e300 {
        result.re = f64::INFINITY;
    }
    result
}

/// `exp(e) * w`, applying the phase before the magnitude: neither an
/// intermediate overflow nor an `inf * 0` component turns a representable or
/// signed-infinite product into NaN, and an exact zero component stays `+0.0`.
fn exp_times(e: Complex<f64>, w: Complex<f64>) -> Complex<f64> {
    if e.re.is_nan() || e.im.is_nan() || w.re.is_nan() || w.im.is_nan() {
        return cnan();
    }
    let scale = w.re.abs().max(w.im.abs());
    if scale == 0.0 {
        return ZERO;
    }
    if !scale.is_finite() {
        return cexp(e) * w;
    }
    let unit = w / scale;
    let direction = if e.im == 0.0 {
        unit
    } else {
        Complex::new(0.0, e.im).exp() * unit
    };
    let component = |v: f64| {
        if v == 0.0 {
            0.0
        } else {
            (v.abs().ln() + scale.ln() + e.re).exp().copysign(v)
        }
    };
    Complex::new(component(direction.re), component(direction.im))
}

/// `exp(e1) * w1 + exp(e2) * w2`, resolving `inf + (-inf)` via the dominant
/// exponential magnitude while preserving exact finite sums and tiny
/// orthogonal components.
fn add_exp_terms(
    e1: Complex<f64>,
    w1: Complex<f64>,
    e2: Complex<f64>,
    w2: Complex<f64>,
) -> Complex<f64> {
    if e1.re.is_nan()
        || e1.im.is_nan()
        || w1.re.is_nan()
        || w1.im.is_nan()
        || e2.re.is_nan()
        || e2.im.is_nan()
        || w2.re.is_nan()
        || w2.im.is_nan()
    {
        return cnan();
    }
    let s1 = w1.re.abs().max(w1.im.abs());
    let s2 = w2.re.abs().max(w2.im.abs());
    if s1 == 0.0 {
        return exp_times(e2, w2);
    }
    if s2 == 0.0 {
        return exp_times(e1, w1);
    }
    if !s1.is_finite() || !s2.is_finite() {
        return exp_times(e1, w1) + exp_times(e2, w2);
    }
    let m1 = e1.re + s1.ln();
    let m2 = e2.re + s2.ln();
    if m1.is_nan() || m2.is_nan() {
        return cnan();
    }
    let t1 = exp_times(e1, w1);
    let t2 = exp_times(e2, w2);
    let sum = t1 + t2;
    if !sum.re.is_nan() && !sum.im.is_nan() {
        return sum;
    }
    let (e_hi, w_hi, s_hi, m_hi, e_lo, w_lo, s_lo, m_lo) = if m1 >= m2 {
        (e1, w1, s1, m1, e2, w2, s2, m2)
    } else {
        (e2, w2, s2, m2, e1, w1, s1, m1)
    };
    let dm = m_lo - m_hi;
    let rot = |im: f64, unit: Complex<f64>| {
        if im == 0.0 {
            unit
        } else {
            Complex::new(0.0, im).exp() * unit
        }
    };
    let u_hi = rot(e_hi.im, w_hi / s_hi);
    let u_lo = rot(e_lo.im, w_lo / s_lo);
    let combined = u_hi + u_lo * dm.exp();
    let component = |v: f64, direct: f64| {
        if !direct.is_nan() {
            direct
        } else if v == 0.0 {
            f64::NAN
        } else {
            (v.abs().ln() + m_hi).exp().copysign(v)
        }
    };
    Complex::new(
        component(combined.re, sum.re),
        component(combined.im, sum.im),
    )
}

enum AsympSum {
    /// Converged to binary64 accuracy: value = mantissa * 2^shift.
    Converged(Complex<f64>, i32),
    /// Entered the shrinking regime (`r < 0.75`) without reaching full
    /// precision; carries an upper bound on `ln(|sum|)`.
    BoundedLog(f64),
    /// Did not enter a valid asymptotic regime.
    Diverged,
}

/// Evaluate the asymptotic series `2F0(p, q; ; ±1/z)` for `|z| > 100`.
/// Allows initial growth (e.g. when `|p*q| > |z|` with opposite-sign factors)
/// and switches to `WideComplex` if an initial hump causes cancellation.
fn asymptotic_2f0(p: f64, q: f64, z: Complex<f64>, neg_inv: bool) -> AsympSum {
    const K_MAX: usize = 400;
    let w = if neg_inv { cdiv(-ONE, z) } else { cdiv(ONE, z) };
    let w_abs = w.norm();
    // By AM-GM, when p, q >= 1 the ratio (p+k)(q+k)/((k+1)|z|) is bounded
    // below by (sqrt(p-1) + sqrt(q-1))^2 / |z| for all k >= 0.
    if p >= 1.0 && q >= 1.0 {
        let min_ratio = ((p - 1.0).sqrt() + (q - 1.0).sqrt()).powi(2) * w_abs;
        if min_ratio >= 0.99 {
            return AsympSum::Diverged;
        }
    }
    let mut sum = ONE;
    let mut term = ONE;
    let mut largest = 1.0_f64;
    let mut saw_small_ratio = false;
    let mut best_bound = f64::INFINITY;
    let mut needs_wide = false;
    for k in 0..K_MAX {
        let kf = k as f64;
        let ratio_num = (p + kf) * (q + kf) / (kf + 1.0);
        if ratio_num == 0.0 {
            if sum.re.is_finite() && sum.im.is_finite() && largest <= 8.0 * sum.norm() {
                return AsympSum::Converged(sum, 0);
            }
            needs_wide = true;
            break;
        }
        let r = ratio_num.abs() * w_abs;
        let next_r = ((p + kf + 1.0) * (q + kf + 1.0) / (kf + 2.0)).abs() * w_abs;
        if p + kf > 0.0 && q + kf > 0.0 && r >= 1.0 && next_r >= r {
            break;
        }
        let next = term * w * ratio_num;
        if !next.re.is_finite() || !next.im.is_finite() {
            // Check in log-space whether ratios ever shrink within K_MAX.
            let mut enters_shrink = saw_small_ratio;
            if !enters_shrink {
                for j in k..K_MAX {
                    let jf = j as f64;
                    let rj = ((p + jf) * (q + jf) / (jf + 1.0)).abs() * w_abs;
                    if rj < 0.75 {
                        enters_shrink = true;
                        break;
                    }
                    let rj_next = ((p + jf + 1.0) * (q + jf + 1.0) / (jf + 2.0)).abs() * w_abs;
                    if p + jf > 0.0 && q + jf > 0.0 && rj >= 1.0 && rj_next >= rj {
                        break;
                    }
                }
            }
            needs_wide = enters_shrink;
            break;
        }
        if r < 0.75 {
            saw_small_ratio = true;
            let bound = sum.norm() + 16.0 * next.norm() + 1e-13 * largest;
            if bound < best_bound {
                best_bound = bound;
            }
        }
        term = next;
        sum += term;
        largest = largest.max(term.norm());
        if r < 0.75 && next_r < 0.75 && term.norm() <= 0.25 * f64::EPSILON * sum.norm() {
            if largest <= 8.0 * sum.norm() {
                return AsympSum::Converged(sum, 0);
            }
            needs_wide = true;
            break;
        }
    }
    if needs_wide {
        for &prec in &[256_usize, 512] {
            let pp = exact(p, prec);
            let qq = exact(q, prec);
            let num = WideComplex::new(if neg_inv { -ONE } else { ONE }, prec);
            let ww = num.div(&WideComplex::new(z, prec), prec);
            let mut w_term = WideComplex::new(ONE, prec);
            let mut w_sum = w_term.clone();
            let mut largest_exp = 1_i32;
            for k in 0..K_MAX {
                let kf = k as f64;
                let kk = B::from_f64(kf, prec);
                let pk = pp.add(&kk, prec, R::ToEven);
                let qk = qq.add(&kk, prec, R::ToEven);
                if pk.is_zero() || qk.is_zero() {
                    if w_sum.exponent() + prec as i32 > largest_exp + 80 {
                        let (mantissa, shift) = w_sum.scaled_value();
                        return AsympSum::Converged(mantissa, shift);
                    }
                    break;
                }
                let r = ((p + kf) * (q + kf) / (kf + 1.0)).abs() * w_abs;
                let next_r = ((p + kf + 1.0) * (q + kf + 1.0) / (kf + 2.0)).abs() * w_abs;
                if p + kf > 0.0 && q + kf > 0.0 && r >= 1.0 && next_r >= r {
                    break;
                }
                let factor =
                    pk.mul(&qk, prec, R::ToEven)
                        .div(&B::from_f64(kf + 1.0, prec), prec, R::ToEven);
                w_term = w_term.mul(&ww, prec).scale(&factor, prec);
                w_sum = w_sum.add(&w_term, prec);
                largest_exp = largest_exp.max(w_term.exponent());
                if r < 0.75 && next_r < 0.75 && w_term.exponent() < w_sum.exponent() - 70 {
                    if w_sum.exponent() + prec as i32 > largest_exp + 80 {
                        let (mantissa, shift) = w_sum.scaled_value();
                        return AsympSum::Converged(mantissa, shift);
                    }
                    break;
                }
            }
        }
    }
    if saw_small_ratio && best_bound.is_finite() && best_bound > 0.0 {
        AsympSum::BoundedLog(best_bound.ln())
    } else {
        AsympSum::Diverged
    }
}

/// Large-|z| expansion of M(a,b,z), DLMF 13.7.2, independently written (not
/// xsf). Upstream `cchg` sums a fixed eight terms, multiplies exp(z) and, after
/// Kummer's transformation (DLMF 13.2.39), exp(-z) as separate factors, and
/// uses the 500-term Maclaurin series whenever the transformed `a` is negative.
/// For |Re z| >= 710 that returns NaN (inf * 0) at finite values such as
/// M(1/2,3/2,-710) = sqrt(pi) erf(sqrt(710)) / (2 sqrt(710)), and for negative
/// transformed `a` a wrong finite value already below that. Here dominant sums
/// must converge to binary64 rounding (with arbitrary-precision retry across
/// initial humps), exponentially subdominant terms may be bounded instead of
/// converging to full precision, and every exponential, power and gamma ratio
/// is combined in one exponent before scaling. Returns `None` otherwise,
/// leaving the fallback paths unchanged.
fn kummer_asymptotic(a: f64, b: f64, z: Complex<f64>) -> Option<Complex<f64>> {
    if !z.re.is_finite() || !z.im.is_finite() || !a.is_finite() || !b.is_finite() {
        return None;
    }
    // Work with Re z >= 0, where the exp(z) part dominates; the exp(-z)
    // factor of Kummer's transformation joins the exponent below.
    let (a, z, shift) = if z.re < 0.0 {
        (b - a, -z, -z)
    } else {
        (a, z, ZERO)
    };
    if is_nonpos_int(b) {
        return None;
    }
    // 1/Gamma(b-a) = 0 or 1/Gamma(a) = 0 removes that term entirely.
    let (first, second) = (!is_nonpos_int(b - a), !is_nonpos_int(a));
    if !first && !second {
        return None;
    }
    let log_z = if z.im == 0.0 && z.re > 0.0 {
        Complex::new(z.re.ln(), 0.0)
    } else {
        cln(z)
    };
    let lgb = gammaln(b);
    // e^{+-i pi a} z^{-a} / Gamma(b-a): the phase sign follows arg z (DLMF
    // 13.7.2); on the positive real axis, as in xsf, the average cos(pi a).
    let (phase, cfac) = if z.im == 0.0 {
        (0.0, (PI * a).cos())
    } else {
        ((if z.im > 0.0 { PI } else { -PI }) * a, 1.0)
    };
    // Rotate by the (possibly huge) exact Im z and Im shift separately, so
    // their rounding is not added to the small phase terms first.
    let cis = |t: f64| {
        if t == 0.0 {
            ONE
        } else {
            Complex::new(t.cos(), t.sin())
        }
    };
    let e1_base = Complex::new(
        lgb - gammaln(b - a) - a * log_z.re - shift.re,
        phase - a * log_z.im,
    );
    let e2_base = Complex::new(
        lgb - gammaln(a) + (z.re - shift.re) + (a - b) * log_z.re,
        (a - b) * log_z.im,
    );
    let res1 = if first {
        asymptotic_2f0(a, a - b + 1.0, z, true)
    } else {
        AsympSum::Diverged
    };
    let res2 = if second {
        asymptotic_2f0(b - a, 1.0 - a, z, false)
    } else {
        AsympSum::Diverged
    };
    // Integral bound on ln(|z^a U(a,b,z)|) for a > 0, Re(z) >= 0 (DLMF 13.4.4):
    // |1 + t/z| >= 1, and |1 + t/z| <= exp(t/|z|).
    let s1_integral_log_bound = || -> Option<f64> {
        if a <= 0.0 {
            return None;
        }
        let p = b - a - 1.0;
        if p <= 0.0 {
            Some(0.0)
        } else if p < 0.99 * z.norm() {
            Some(-a * (-p / z.norm()).ln_1p())
        } else {
            None
        }
    };
    let make_term1 = |m1: Complex<f64>, sh1: i32| {
        let e1 = Complex::new(add_scaled_ln2(e1_base.re, sh1), e1_base.im);
        let w1 = m1 * cis(-shift.im) * (cfac * gammasgn(b) * gammasgn(b - a));
        (e1, w1)
    };
    let make_term2 = |m2: Complex<f64>, sh2: i32| {
        let e2 = Complex::new(add_scaled_ln2(e2_base.re, sh2), e2_base.im);
        let w2 = m2 * cis(z.im - shift.im) * (gammasgn(b) * gammasgn(a));
        (e2, w2)
    };
    let value = match (first, second, res1, res2) {
        (true, true, AsympSum::Converged(m1, sh1), AsympSum::Converged(m2, sh2)) => {
            let (e1, w1) = make_term1(m1, sh1);
            let (e2, w2) = make_term2(m2, sh2);
            add_exp_terms(e1, w1, e2, w2)
        }
        (true, true, r1, AsympSum::Converged(m2, sh2)) => {
            let bound1 = match r1 {
                AsympSum::BoundedLog(b1) => Some(b1),
                AsympSum::Diverged => s1_integral_log_bound(),
                AsympSum::Converged(..) => unreachable!(),
            }?;
            let (e2, w2) = make_term2(m2, sh2);
            let s2_norm = w2.re.abs().max(w2.im.abs());
            if s2_norm == 0.0 {
                return None;
            }
            let m2_log = e2.re + s2_norm.ln();
            let m1_log = if cfac == 0.0 {
                f64::NEG_INFINITY
            } else {
                e1_base.re + bound1 + cfac.abs().ln()
            };
            if m1_log < m2_log - 60.0 {
                exp_times(e2, w2)
            } else {
                return None;
            }
        }
        (true, true, AsympSum::Converged(m1, sh1), AsympSum::BoundedLog(bound2)) => {
            let (e1, w1) = make_term1(m1, sh1);
            let s1_norm = w1.re.abs().max(w1.im.abs());
            if s1_norm == 0.0 {
                return None;
            }
            let m1_log = e1.re + s1_norm.ln();
            let m2_log = e2_base.re + bound2;
            if m2_log < m1_log - 60.0 {
                exp_times(e1, w1)
            } else {
                return None;
            }
        }
        (true, false, AsympSum::Converged(m1, sh1), _) => {
            let (e1, w1) = make_term1(m1, sh1);
            exp_times(e1, w1)
        }
        (false, true, _, AsympSum::Converged(m2, sh2)) => {
            let (e2, w2) = make_term2(m2, sh2);
            exp_times(e2, w2)
        }
        _ => return None,
    };
    (!value.re.is_nan() && !value.im.is_nan()).then_some(value)
}

/// Where the large-|z| expansion does not converge (parameters comparable to
/// |z|), sum the defining series of M(b-a,b,-z) for Re z < 0 (DLMF 13.2.39)
/// at up to 4096 bits, preserving the `BigFloat` exponent and applying exp(z)
/// in log-space without ever overflowing or forming exp(-z).
fn kummer_reflected_series(a: f64, b: f64, z: Complex<f64>) -> Option<Complex<f64>> {
    if !z.re.is_finite()
        || !z.im.is_finite()
        || z.norm() > 10_000.0
        || a.abs().max(b.abs()) > f64::from(MAX_RECURRENCE)
    {
        return None;
    }
    let precisions = [256, 512, 1024, 2048, 4096];
    let max_iter = MAXITER.max((2.0 * z.norm()) as usize + 500);
    let direct = || {
        precise_series_wide(
            a,
            None,
            b,
            z,
            |p| (exact(a, p), None, exact(b, p), WideComplex::new(z, p)),
            &precisions,
            max_iter,
        )
        .map(|s| s.value())
    };
    if z.re >= 0.0 {
        return direct();
    }
    let reflected = precise_series_wide(
        b - a,
        None,
        b,
        -z,
        |p| {
            let bb = exact(b, p);
            (
                bb.sub(&exact(a, p), p, R::ToEven),
                None,
                bb,
                WideComplex::new(-z, p),
            )
        },
        &precisions,
        max_iter,
    );
    match reflected {
        Some(sum) => {
            let (mantissa, shift) = sum.scaled_value();
            if mantissa.re.is_finite() && mantissa.im.is_finite() {
                let e_re = add_scaled_ln2(z.re, shift);
                Some(exp_times(Complex::new(e_re, z.im), mantissa))
            } else {
                direct()
            }
        }
        None => direct(),
    }
}

fn cchg(mut a: f64, b: f64, mut z: Complex<f64>) -> Complex<f64> {
    let mut a0 = a;
    if b == 0.0 || (b < 0.0 && b == b.trunc()) {
        return Complex::new(1e300, 0.0);
    }
    if a == 0.0 || z == ZERO {
        return ONE;
    }
    if a == -1.0 {
        return one_minus(z / b);
    }
    if a == b {
        return cexp(z);
    }
    if a - b == 1.0 {
        let value = (1.0 + z / b) * cexp(z);
        if (value.re.is_nan() || value.im.is_nan())
            && z.re.is_finite()
            && z.im.is_finite()
            && b.is_finite()
        {
            // Scale (b + z) / b before calling exp_times so neither exp(z) nor
            // z / b overflowing can form inf / inf or inf * 0 = NaN.
            let s = z.re.abs().max(z.im.abs()).max(b.abs());
            let w = Complex::new(b / s, 0.0) + z / s;
            let e = Complex::new(z.re + (s.ln() - b.abs().ln()), z.im);
            return exp_times(e, w * b.signum());
        }
        return value;
    }
    if a == 1.0 && b == 2.0 {
        if z.re > 709.0 && z.re.is_finite() && z.im.is_finite() {
            // DLMF 13.6.2: (exp(z)-1)/z. Combine division with the
            // exponential before it overflows (e.g. real z=710).
            return cexp(z - cln(z)) - cdiv(ONE, z);
        }
        let numerator = if z.re.abs() < 1.0 && z.im.abs() < 1.0 {
            cexpm1(z)
        } else {
            cexp(z) - 1.0
        };
        return cdiv(numerator, z);
    }
    let a_neg_int = a == a.trunc() && a < 0.0;
    if a_neg_int && (!a.is_finite() || -a > f64::from(MAX_TERMINATING)) {
        return cnan();
    }
    if a_neg_int
        && -a <= 10_000.0
        && b.abs() <= f64::from(MAX_RECURRENCE)
        && let Some(sum) = precise_series_wide(
            a,
            None,
            b,
            z,
            |p| (exact(a, p), None, exact(b, p), WideComplex::new(z, p)),
            &[256, 512, 1024, 2048, 4096],
            (-a) as usize + 1,
        )
    {
        return sum.value();
    }
    if z.norm() <= 100.0
        && a.abs().max(b.abs()) <= f64::from(MAX_RECURRENCE)
        && let Some(value) = precise_series(a, None, b, z)
    {
        return value;
    }
    if z.norm() > 100.0 {
        if let Some(value) = kummer_asymptotic(a, b, z) {
            return value;
        }
        if let Some(value) = kummer_reflected_series(a, b, z) {
            return value;
        }
    }
    if a_neg_int {
        if !z.re.is_finite() || !z.im.is_finite() {
            return cnan();
        }
        let mut cr = ONE;
        let mut chg = ONE;
        for k in 1..=(-a) as i32 {
            let k = f64::from(k);
            cr = cr * (a + (k - 1.0)) / k / (b + (k - 1.0)) * z;
            chg += cr;
        }
        return chg;
    }
    let x0 = z.re;
    if x0 < 0.0 {
        a = b - a;
        a0 = a;
        z = -z;
    }
    let mut nl = 0;
    let mut la = 0;
    if a >= 2.0 {
        // Avoid C's out-of-range cast and unbounded parameter-sized recurrence.
        if !a.is_finite() || a.trunc() > f64::from(MAX_RECURRENCE) {
            return cnan();
        }
        nl = 1;
        la = a as i32;
        a -= f64::from(la + 1);
    }
    let absorb_shift = x0 < 0.0 && z.re > 700.0 && z.re.is_finite() && z.im.is_finite();
    let shift = if absorb_shift { z } else { ZERO };
    let mut cy0 = ZERO;
    let mut cy1 = ZERO;
    let mut chg = ZERO;
    for n in 0..=nl {
        if a0 >= 2.0 {
            a += 1.0;
        }
        if z.norm() < 20.0 + b.abs() || a < 0.0 {
            chg = ONE;
            let mut chw = ZERO;
            let mut crg = ONE;
            for j in 1..501 {
                let j = f64::from(j);
                crg = crg * (a + (j - 1.0)) / (j * (b + (j - 1.0))) * z;
                chg += crg;
                if cdiv(chg - chw, chg).norm() < 1e-15 {
                    break;
                }
                chw = chg;
            }
            if absorb_shift {
                chg = exp_times(-shift, chg);
            }
        } else {
            // CGAMA is called only on real arguments in CCHG; reuse the
            // existing specfun translation to preserve its phase and rounding.
            let (re1, im1) = cgama_ln(a, 0.0);
            let (re2, im2) = cgama_ln(b, 0.0);
            let (re3, im3) = cgama_ln(b - a, 0.0);
            let cg1 = Complex::new(re1, im1);
            let cg2 = Complex::new(re2, im2);
            let cg3 = Complex::new(re3, im3);
            let mut cs1 = ONE;
            let mut cs2 = ONE;
            let mut cr1 = ONE;
            let mut cr2 = ONE;
            for i in 1..=8 {
                let i = f64::from(i);
                cr1 = cdiv(-cr1 * (a + i - 1.0) * (a - b + i), z * i);
                cr2 = cdiv(cr2 * (b - a + i - 1.0) * (i - a), z * i);
                cs1 += cr1;
                cs2 += cr2;
            }
            // DLMF 13.7.2: choose the sign of arg(z), Re(z) >= 0 here.
            let ns = if z.im > 0.0 { 1.0 } else { -1.0 };
            let cfac = if z.im == 0.0 {
                Complex::new((PI * a).cos(), 0.0)
            } else {
                cexp(Complex::new(0.0, ns * PI * a))
            };
            if absorb_shift || z.re > 700.0 {
                let log_z = cln(z);
                let e1 = cg2 - cg3 - shift - a * log_z;
                let e2 = cg2 - cg1 + (z - shift) + (a - b) * log_z;
                chg = add_exp_terms(e1, cfac * cs1, e2, cs2);
            } else {
                let chg1 = cexp(cg2 - cg3) * cpow(z, -a) * cfac * cs1;
                let chg2 = cexp(cg2 - cg1 + z) * cpow(z, a - b) * cs2;
                chg = chg1 + chg2;
            }
        }
        if n == 0 {
            cy0 = chg;
        }
        if n == 1 {
            cy1 = chg;
        }
    }
    if a0 >= 2.0 {
        for _ in 1..la {
            chg = ((2.0 * a - b + z) * cy1 + (b - a) * cy0) / a;
            cy0 = cy1;
            cy1 = chg;
            a += 1.0;
        }
    }
    if x0 < 0.0 && !absorb_shift {
        let scaled = chg * cexp(-z);
        chg = if (scaled.re.is_nan() || scaled.im.is_nan())
            && chg.re.is_finite()
            && chg.im.is_finite()
            && z.re.is_finite()
            && z.im.is_finite()
        {
            exp_times(-z, chg)
        } else {
            scaled
        };
    }
    chg
}
