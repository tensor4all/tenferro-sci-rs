//! Wright's generalized Bessel function `Φ(a, b; x)` for `a, b, x >= 0`, precision-adaptive.
//!
//! Written from the defining series (DLMF 10.46.1, `ρ = a`, `β = b`, `z = x`)
//!
//! `Φ = Σ_{k>=0} x^k / (k! Γ(ak + b))`,
//!
//! whose terms are all non-negative for these arguments, and the trapezoidal
//! rule; no code was translated.
//!
//! # Method
//!
//! `g(k) = k ln x - ln Γ(k+1) - ln Γ(ak+b)` is concave in real `k`
//! (`ln Γ` is convex), so the terms have one peak `k*`, found from
//! `g'(k) = ln x - ψ(k+1) - a ψ(ak+b) = 0`, and fall off at least
//! geometrically on both sides of it. The sum runs outwards from the peak and
//! stops where a term is below `ε/100` of it. The curvature
//! `-g'' >= ψ'(k+1)` bounds the width `σ = 1/√(-g''(k*))` by `√(k*+1)`.
//!
//! * `σ < 16`: every integer term. At most a few hundred terms.
//! * `σ >= 16`: terms at the real nodes `k* + jh`, `h = ⌊σ/2⌋`, times `h`
//!   (the trapezoidal rule). The sum over all integers equals the integral of
//!   the term over `k` up to an aliasing error of `exp(-2π²σ²)`, and the rule
//!   with step `h` equals it up to `exp(-2π²(σ/h)²) < 1e-33`. About 50 terms.
//! * `k* > 1/√ε` (6.7e7 for `f64`, 4.5e15 for double-double): Laplace's
//!   `Φ = e^{g(k*)} √(2πσ²)`, with a relative error of order `1/k*`, below the
//!   rounding error `ε k*` of `g(k*)`.
//!
//! So the work is bounded for every argument. Terms are formed relative to the
//! peak term from differences of `ln Γ` (without cancelling two large values),
//! so the sum loses nothing; the peak term `e^{g(k*)}` itself carries the
//! rounding of the parts of `g`, an error of order
//! `ε (abs(k ln x) + abs(ln Γ(k+1)) + abs(ln Γ(ak+b)))` in `ln Φ`. Where the
//! first term is the largest, `ln Φ` can be as small as the second term alone,
//! which is therefore formed as a product (`second_over_first`).

use super::digamma::digamma;
use super::gamma::{lgamma2p, lgamma_diff_large, lgamma_pos, rgamma, stirling_tail};
use super::incomplete_gamma::exp;
use super::tables::{EULER_GAMMA, LN_SQRT_2PI};
use super::{add, div, div_tiny, ldexp, ln, mul};
use crate::real::{c, k, Real};

/// From this width on the sum uses the trapezoidal rule with a step above one.
const STRIDE_WIDTH: f64 = 16.0;
/// Above this peak position `g(k*)` is evaluated with the leading parts of the
/// two logarithms of gamma combined, which cannot overflow before `g` does.
const COMBINED_PEAK: f64 = 1e15;
/// Bound on the terms on each side of the peak; never reached (see the module
/// documentation).
const MAX_TERMS: u32 = 4000;
/// `Φ` overflows above this logarithm, `ln f64::MAX` in double-double: the
/// first part alone lies 2e-14 below it.
const LN_MAX: (f64, f64) = (709.782_712_893_384, 2.363_601_707_132_359_2e-14);

/// `ln Φ = top + ln(1 + rest)`: `top` the logarithm of one term, `rest` the
/// rest of the sum relative to it.
pub(crate) struct PeakSum<T> {
    top: T,
    rest: T,
}

impl<T: Real> PeakSum<T> {
    pub(crate) fn ln(&self) -> T {
        if !self.top.is_finite() {
            return self.top;
        }
        self.top + self.rest.ln_1p()
    }

    pub(crate) fn value(&self) -> T {
        if self.top.is_nan() || self.top == T::neg_infinity() {
            return exp(self.top);
        }
        if self.top > k(-600.0) && self.top < k(700.0) {
            return mul(exp(self.top), T::one() + self.rest);
        }
        let total = self.ln();
        if total > c::<T>(LN_MAX) {
            T::infinity()
        } else if total > k(709.0) {
            // In two halves, next to the overflow of `exp`.
            let half = exp(total * k(0.5));
            mul(half, half)
        } else {
            exp(total)
        }
    }
}

/// The NaN and infinity cases, which follow SciPy.
pub(crate) fn non_finite<T: Real>(a: T, b: T, x: T) -> Option<T> {
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return Some(T::nan());
    }
    if a < T::zero() || b < T::zero() || x < T::zero() {
        return Some(T::nan());
    }
    if a.is_infinite() || b.is_infinite() {
        return Some(T::nan());
    }
    if x.is_infinite() {
        return Some(T::infinity());
    }
    None
}

/// `x - ln Γ(b)` for finite `x >= 0` and `b > 0`, the logarithm of `Φ` at
/// `a = 0` or `x = 0`.
fn minus_lgamma<T: Real>(x: T, b: T) -> T {
    let lg = lgamma_pos(b);
    if lg.is_finite() {
        return add(x, -lg);
    }
    // ln Γ(b) overflows (b above about 2.5e305) although the difference may
    // not. There ln Γ(b) = b (ln b - 1) to the last place.
    mul(add(div(x, b), T::one() - ln(b)), b)
}

/// `Φ(a, b; x)`.
pub(crate) fn wright_bessel<T: Real>(a: T, b: T, x: T) -> T {
    if let Some(v) = non_finite(a, b, x) {
        return v;
    }
    if x == T::zero() {
        return rgamma(b).abs();
    }
    if a == T::zero() {
        // e^x / Γ(b).
        if b == T::zero() {
            return T::zero();
        }
        // Above b = 150, 1/Γ(b) is so small that its low word would be subnormal.
        if x < k(700.0) && b < k(150.0) {
            return mul(x.exp(), rgamma(b));
        }
        return PeakSum {
            top: minus_lgamma(x, b),
            rest: T::zero(),
        }
        .value();
    }
    peak_sum(a, b, x).value()
}

/// `ln Φ(a, b; x)`.
pub(crate) fn log_wright_bessel<T: Real>(a: T, b: T, x: T) -> T {
    if let Some(v) = non_finite(a, b, x) {
        return v;
    }
    if x == T::zero() || a == T::zero() {
        return if b == T::zero() {
            T::neg_infinity()
        } else {
            minus_lgamma(x, b)
        };
    }
    peak_sum(a, b, x).ln()
}

/// Below this `a k + b` the low word of a double-double is subnormal, and
/// between the integers `a k` itself can round on the subnormal grid. It is then
/// formed from `a` and `b` times `2^LIFT`, both exact. `Γ(y) = 1/y` to all
/// digits there.
const TINY_ARG: f64 = f64::from_bits((1023 - 960) << 52);
const LIFT: i32 = 600;

/// Whether `a k + b` is formed with `a` and `b` lifted. `a <= 1` keeps the
/// lifted `a` finite; a larger `a` gives a tiny `a k + b` only at `k = 0`,
/// where it is `b` itself.
fn lifts(a: f64, argument: f64) -> bool {
    argument < TINY_ARG && a <= 1.0
}

/// `a / (a k + b)`; `+∞` where `a k + b = 0`.
fn a_over_argument(a: f64, b: f64, k: f64) -> f64 {
    let y = a * k + b;
    if !lifts(a, y) {
        return a / y;
    }
    let (a, b) = (ldexp(a, LIFT), ldexp(b, LIFT));
    let y = a * k + b;
    if y == 0.0 {
        f64::INFINITY
    } else {
        a / y
    }
}

/// `g'(k)` in `f64`; `+∞` where the term vanishes (`ak + b = 0`).
fn slope(a: f64, b: f64, lnx: f64, k: f64) -> f64 {
    let y = a * k + b;
    // a ψ(y) with ψ(y) = -1/y - γ + O(y): ψ itself overflows for a subnormal y.
    let a_psi = if y < 1e-8 {
        let ratio = a_over_argument(a, b, k);
        if ratio.is_infinite() {
            return f64::INFINITY;
        }
        -ratio - a * EULER_GAMMA.0
    } else {
        a * crate::xsf::psi::digamma(y)
    };
    lnx - crate::xsf::psi::digamma(k + 1.0) - a_psi
}

/// The position of the largest term for real `k >= 0`, to about `f64`
/// precision (or `0.25` near the origin), by bisection of `g'`.
fn peak(a: f64, b: f64, lnx: f64) -> f64 {
    if b > 0.0 && slope(a, b, lnx, 0.0) <= 0.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    while slope(a, b, lnx, hi) > 0.0 && hi < f64::MAX {
        lo = hi;
        hi = (hi * 16.0).min(f64::MAX);
    }
    for _ in 0..1200 {
        if hi - lo <= (1e-15 * hi).max(0.25) {
            break;
        }
        let m = if lo > 0.0 && hi > 4.0 * lo {
            lo.sqrt() * hi.sqrt()
        } else {
            lo + 0.5 * (hi - lo)
        };
        if slope(a, b, lnx, m) > 0.0 {
            lo = m;
        } else {
            hi = m;
        }
    }
    lo
}

/// `-g''(k) = ψ'(k+1) + a² ψ'(ak+b)`, to a few digits.
fn curvature(a: f64, b: f64, k: f64) -> f64 {
    let tri = |y: f64| {
        if y > 1e8 {
            1.0 / y
        } else {
            crate::xsf::trigamma::trigamma(y)
        }
    };
    let y = a * k + b;
    // ψ'(y) = 1/y² + O(1); a² ψ'(y) then must not overflow before a/y does.
    let second = if y < 1e-8 {
        a_over_argument(a, b, k) * a_over_argument(a, b, k)
    } else {
        a * (a * tri(y))
    };
    tri(k + 1.0) + second
}

/// `ln Γ(z) - ln Γ(y)` for `y, z >= 0` with `z = y + d`; `z` is given
/// separately, so that an exact zero stays one.
fn lgamma_step<T: Real>(y: T, z: T, d: T) -> T {
    if y >= k(20.0) && z >= k(20.0) && d.abs() < y * k(0.5) {
        return lgamma_diff_large(y, d);
    }
    let lg = |v: T| {
        if v == T::zero() {
            T::infinity()
        } else if v.is_infinite() {
            v
        } else {
            lgamma_pos(v)
        }
    };
    add(lg(z), -lg(y))
}

/// Up to this `a + b` the ratio of the second term to the first is formed as
/// a product.
const PRODUCT_MAX: f64 = 256.0;

/// `Γ(y)` for `0 < y <= PRODUCT_MAX` as `Γ(f) · Π up / Π down` with `f` in
/// `[1.5, 2.5)` (DLMF 5.5.1), where `ln Γ(f)` is small and so loses nothing in
/// `exp`.
fn gamma_factors<T: Real>(y: T) -> (T, impl Iterator<Item = T>, impl Iterator<Item = T>) {
    let n = (y - k(1.5)).floor().approx_f64() as i32;
    let (f, low) = if n >= 0 {
        (y - k(f64::from(n)), 0)
    } else if y >= k(0.5) {
        (y + T::one(), 1)
    } else {
        (y + k(2.0), 2)
    };
    let up = (1..=n.max(0)).map(move |j| y - k(f64::from(j)));
    let down = (0..low).map(move |j| y + k(f64::from(j)));
    (f, up, down)
}

/// `v` as `m · 2^e` with `1 <= |m| < 2`, for finite `v != 0`, subnormal
/// included.
fn split<T: Real>(v: T) -> (T, i32) {
    let (h, lift) = if v.approx_f64().abs() < f64::MIN_POSITIVE {
        (ldexp(v, 600).approx_f64(), 600)
    } else {
        (v.approx_f64(), 0)
    };
    let e = ((h.to_bits() >> 52) & 0x7ff) as i32 - 1023 - lift;
    (ldexp(v, -e), e)
}

/// `x Γ(b) / Γ(a + b)`, the ratio of the terms `k = 1` and `k = 0`, for `b > 0`
/// and `a + b <= PRODUCT_MAX`. Its relative error is a few hundred roundings
/// at most, and does not grow with the logarithms of the gamma functions. This
/// is the whole of `ln Φ` where `b = 1` and the ratio is tiny.
fn second_over_first<T: Real>(a: T, b: T, x: T) -> T {
    let (fb, up_b, down_b) = gamma_factors(b);
    let (fab, up_ab, down_ab) = gamma_factors(a + b);
    let mut num = up_b.chain(down_ab);
    let mut den = up_ab.chain(down_b);
    // The product of mantissas and the sum of exponents: a tiny factor (x, b or
    // a + b) then neither overflows a partial product nor is a divisor in the
    // range where double-double division loses digits.
    let (mut r, mut exponent) = split(x);
    r = r * (lgamma2p(fb - k(2.0)) - lgamma2p(fab - k(2.0))).exp();
    loop {
        let (m, d) = (num.next(), den.next());
        if let Some(d) = d {
            let (d, e) = split(d);
            r = r / d;
            exponent -= e;
        }
        if let Some(m) = m {
            let (m, e) = split(m);
            r = r * m;
            exponent += e;
        }
        let (mantissa, e) = split(r);
        r = mantissa;
        exponent += e;
        if m.is_none() && d.is_none() {
            return ldexp(r, exponent);
        }
    }
}

/// The arguments, with `ln x`.
struct Series<T> {
    a: T,
    b: T,
    x: T,
    lnx: T,
}

impl<T: Real> Series<T> {
    /// `a k + b` times `2^LIFT` where it is below [`TINY_ARG`], else `None`.
    fn tiny_argument(&self, kk: T) -> Option<T> {
        let y = add(mul(self.a, kk), self.b);
        if !lifts(self.a.approx_f64(), y.approx_f64()) {
            return None;
        }
        Some(add(mul(ldexp(self.a, LIFT), kk), ldexp(self.b, LIFT)))
    }

    /// `ln Γ(a k + b)`; `+∞` where `a k + b = 0`.
    fn lgamma_argument(&self, kk: T) -> T {
        match self.tiny_argument(kk) {
            Some(y) if y == T::zero() => T::infinity(),
            Some(y) => k::<T>(f64::from(LIFT)) * T::LN_2() - ln(y),
            None => {
                let y = add(mul(self.a, kk), self.b);
                if y == T::zero() {
                    T::infinity()
                } else if y.is_infinite() {
                    y
                } else {
                    lgamma_pos(y)
                }
            }
        }
    }

    /// `g(k0 + d) - g(k0)`.
    fn step(&self, k0: T, d: T) -> T {
        let one = T::one();
        let (k1, ad) = (k0 + d, mul(self.a, d));
        let y0 = add(mul(self.a, k0), self.b);
        let y1 = add(mul(self.a, k1), self.b);
        let t = add(mul(d, self.lnx), -lgamma_step(k0 + one, k1 + one, d));
        let of_argument = if y0 < k(TINY_ARG) || y1 < k(TINY_ARG) {
            add(self.lgamma_argument(k1), -self.lgamma_argument(k0))
        } else {
            lgamma_step(y0, y1, ad)
        };
        add(t, -of_argument)
    }

    /// `g(k)`.
    fn term(&self, kk: T) -> T {
        let one = T::one();
        let y = add(mul(self.a, kk), self.b);
        if kk <= k(COMBINED_PEAK) {
            let lg_y = self.lgamma_argument(kk);
            // `add`: the difference of an infinite ln Γ and a number is NaN
            // in double-double.
            return add(add(mul(kk, self.lnx), -lgamma_pos(kk + one)), -lg_y);
        }
        // ln Γ(z) = (z - ½) ln z - z + ln √(2π) + S(z) for z = k + 1 and,
        // where it is large, z = ak + b, with the terms in k collected.
        let half = k::<T>(0.5);
        let lk = ln(kk + one);
        // ln x - ln(k+1) from the quotient: the two logarithms cancel, and
        // their rounding would be multiplied by k.
        let head = ln(div(self.x, kk + one)) + one;
        let tail = one - half * lk - c::<T>(LN_SQRT_2PI) - stirling_tail(kk + one);
        if y < k(20.0) {
            return add(mul(kk, head), tail - self.lgamma_argument(kk));
        }
        let ly = ln(y);
        let bracket = add(head, -mul(self.a, ly - one));
        let small = tail + half * ly - c::<T>(LN_SQRT_2PI) - stirling_tail(y);
        let g = add(mul(kk, bracket), add(-mul(self.b, ly - one), small));
        if g.is_finite() {
            return g;
        }
        // A part overflowed where the sum of the parts may not: form it scaled
        // by an exact power of two.
        let s = k::<T>(2.0_f64.powi(-64));
        let g = add(
            mul(mul(kk, s), bracket),
            add(-mul(mul(self.b, s), ly - one), mul(small, s)),
        );
        mul(g, k(2.0_f64.powi(64)))
    }
}

/// The series for finite `a > 0`, `b >= 0`, `x > 0`.
pub(crate) fn peak_sum<T: Real>(a: T, b: T, x: T) -> PeakSum<T> {
    let (af, bf) = (a.approx_f64(), b.approx_f64());
    let lnx = ln(x);
    let s = Series { a, b, x, lnx };
    let kf = peak(af, bf, lnx.approx_f64()).floor();
    let curv = curvature(af, bf, kf);
    let width = curv.sqrt().recip();
    let one = T::one();

    let (mut k0, h) = if width >= STRIDE_WIDTH {
        // One Newton step in the type's precision: the peak of `f64` is off
        // by about 1e-15 k*, which would show in g(k*) for huge k*.
        let mut k0 = k::<T>(kf);
        // a ψ(y) = -a/y - γ a for a tiny y.
        let a_psi = match s.tiny_argument(k0) {
            Some(y) => -div(ldexp(a, LIFT), y),
            None => mul(a, digamma(add(mul(a, k0), b))),
        };
        let slope = add(lnx - digamma(k0 + one), -a_psi);
        // `curv` is below 2^-1000 next to the largest `x`.
        let delta = div_tiny(slope, k::<T>(curv));
        // At the largest `x` the step can leave the range of `f64`.
        let next = add(k0, delta);
        if delta.abs() < k(kf * 1e-6) && next.is_finite() {
            k0 = next;
        }
        (k0, k::<T>((0.5 * width).floor()))
    } else {
        let mut k0 = k::<T>(kf);
        if b == T::zero() && k0 == T::zero() {
            k0 = one;
        }
        // The largest integer term is this one or the next.
        if s.step(k0, one) > T::zero() {
            k0 = k0 + one;
        }
        (k0, one)
    };
    // Laplace: the relative error of order 1/k* is then below the rounding
    // error of g(k*), about ε k*; and the noise of the rounded term ratios,
    // about ε σ ln x, would grow without bound.
    if kf * T::epsilon().approx_f64().sqrt() > 1.0 {
        k0 = k0.max(one);
        let sum = k::<T>(width) * (T::PI() + T::PI()).sqrt();
        return PeakSum {
            top: s.term(k0),
            rest: sum - one,
        };
    }

    let top = s.term(k0);
    if !top.is_finite() {
        return PeakSum {
            top,
            rest: T::zero(),
        };
    }
    // Where the first term is the largest, the others are taken relative to the
    // second.
    let second = if k0 == T::zero() && b > T::zero() && a + b <= k(PRODUCT_MAX) {
        Some(second_over_first(a, b, x))
    } else {
        None
    };
    let small = T::epsilon() * k::<T>(0.01);
    let mut rest = T::zero();
    for dir in [h, -h] {
        let mut previous = T::infinity();
        for j in 1..=MAX_TERMS {
            let d = dir * k::<T>(f64::from(j));
            if add(k0, d) < T::zero() {
                break;
            }
            let term = match second {
                Some(r) if j == 1 => r,
                Some(r) => r * exp(s.step(one, d - one)),
                None => exp(s.step(k0, d)),
            };
            rest = rest + term;
            if term <= small * (one + rest) && term <= previous {
                break;
            }
            previous = term;
        }
    }
    // h (1 + rest) - 1, exact for h = 1.
    let rest = if h == one {
        rest
    } else {
        h * (one + rest) - one
    };
    PeakSum { top, rest }
}
