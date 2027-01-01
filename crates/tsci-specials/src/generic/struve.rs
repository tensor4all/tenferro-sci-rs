//! The Struve functions `H_v(x)` and `L_v(x)` of real order in double-double (#13, #102).
//!
//! Written independently from the NIST DLMF, chapter 11; nothing is translated from xsf. For
//! `x > 0`, with `z = x²/4`:
//!
//! * **Half-integer orders** `v = -1/2, -3/2, ...`: `H_(-n-1/2) = (-1)^n J_(n+1/2)` and
//!   `L_(-n-1/2) = I_(n+1/2)` (11.4.3-4).
//! * **Large `x`**: the algebraic expansion 11.6.1-2,
//!   `A = (x/2)^(v-1) / (sqrt(π) Γ(v+1/2)) Σ_k (1/2)_k (1/2-v)_k (∓1/z)^k`, where its terms fall
//!   below `ε` before they grow again.
//!   `H_v = A + Y_v` for `v <= x` (11.2.5). For `v > x` it is `A` alone: `Y_v` cancels the
//!   exponentially larger contribution that the expansion does not contain, and what is left is
//!   below the smallest term.
//!   `L_v = I_(-v) - A` (11.2.6) for `v < -3/2`, with `I_(-v) = I_abs(v)`. For larger `v`, `A`
//!   is below `e^(-2k)` of `I_v`, `k` the index of the largest term of the power series: `I_v`
//!   alone is used from `k = 100`.
//! * **Otherwise the power series** 11.2.1-2, in multiprecision. It is used for `x` up to about
//!   500, or where `z/abs(v)` is below about 100, so a few hundred terms suffice. The alternating
//!   sums lose up to about `1.45 x` bits; the bits left are measured, and the sum is repeated
//!   with more where they are too few. This also keeps the digits next to a zero of the function.
//!
//! The factor `(x/2)^a / Γ(g)` is evaluated in multiprecision too: its logarithm is a small
//! difference of large numbers.

use astro_float_num::{BigFloat as B, Consts, RoundingMode};

use super::bessel_ik::i_shifted_sc;
use super::bessel_jv::second_kind::{j_shifted_sc, y_shifted_sc};
use super::elementary::cospi;
use super::hyp2f1::Sc;
use super::phase::to_scalar;
use super::{div, mul};
use crate::real::{k, Real};

const R: RoundingMode = RoundingMode::ToEven;
/// Correct bits required of a multiprecision sum.
const GOOD_BITS: i32 = 128;
/// The expansion for large `x` is tried from here: its smallest term is above `e^(-x)`.
const ASYMPTOTIC: f64 = 70.0;
/// `L_v = I_v` from this index of the largest term of the power series.
const I_ONLY: f64 = 100.0;
/// Stirling's series is used from this argument, where its 12 terms reach `2^-113`.
const STIRLING: f64 = 40.0;
/// Limits of the work of the power series, far above what its region needs; NaN beyond them.
const MAX_TERMS: u32 = 20_000;
const MAX_BITS: i32 = 8192;
/// Binary exponents beyond this are not resolved.
const HUGE: f64 = 1e15;
/// `B_2k`, `k = 1..=12`, as fractions.
const BERNOULLI: [(f64, f64); 12] = [
    (1.0, 6.0),
    (-1.0, 30.0),
    (1.0, 42.0),
    (-1.0, 30.0),
    (5.0, 66.0),
    (-691.0, 2730.0),
    (7.0, 6.0),
    (-3617.0, 510.0),
    (43867.0, 798.0),
    (-174611.0, 330.0),
    (854513.0, 138.0),
    (-236364091.0, 2730.0),
];

/// Which of the two functions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    H,
    L,
}

/// `x` exactly. `BigFloat::from_f64` of astro-float-num 0.3.7 is wrong for subnormal numbers
/// (`docs/upstream-issues.md`).
fn num(x: f64, p: usize) -> B {
    if x == 0.0 || x.abs() >= f64::MIN_POSITIVE {
        return B::from_f64(x, p);
    }
    let mut value = B::from_f64(x * 2.0_f64.powi(100), p);
    if let Some(e) = value.exponent() {
        value.set_exponent(e - 100);
    }
    value
}

fn words<T: Real>(x: T) -> (f64, f64) {
    let hi = x.approx_f64();
    (hi, (x - T::from_dd(hi, 0.0)).approx_f64())
}

/// `x + c` to `p` bits: the first sum is exact, so the low word survives a cancellation.
fn shifted<T: Real>(x: T, c: f64, p: usize) -> B {
    let (hi, lo) = words(x);
    num(hi, p).add(&num(c, p), p, R).add(&num(lo, p), p, R)
}

/// Whether `v` is one of `-1/2, -3/2, ...`, and whether `1/Γ(v+3/2)` is negative. From the order
/// itself: the sum `v + 3/2` rounds for a large order, and a half-integer seems to be an integer.
fn classify<T: Real>(v: T) -> (bool, bool) {
    let floor = v.floor();
    let fraction = v - floor;
    let half = floor * k(0.5);
    let odd = half != half.floor();
    // floor(v + 3/2) is floor(v) + 1 or + 2; Γ is negative where it is odd and negative.
    let negative = v < k(-1.5) && odd != (fraction < k(0.5));
    (v < T::zero() && fraction == k(0.5), negative)
}

/// A multiprecision number as a scaled one.
fn scaled<T: Real>(v: &B, cc: &mut Consts) -> Sc<T> {
    let Some(e) = v.exponent().filter(|_| !v.is_zero()) else {
        return Sc::zero();
    };
    let mut m = v.clone();
    m.set_exponent(0);
    Sc {
        m: to_scalar(&m, cc),
        e: i64::from(e),
    }
    .norm()
}

/// `(l, c)` with `Γ(g) = exp(l) c` for `g > 0`.
fn gamma_factors(g: &B, p: usize, cc: &mut Consts) -> (B, B) {
    let (one, start) = (num(1.0, p), num(STIRLING, p));
    let mut y = g.clone();
    let mut product = one.clone();
    while y < start {
        product = product.mul(&y, p, R);
        y = y.add(&one, p, R);
    }
    let inverse = one.div(&y, p, R);
    let square = inverse.mul(&inverse, p, R);
    let mut power = inverse;
    let mut tail = num(0.0, p);
    for (j, (n, d)) in (1_u32..).zip(BERNOULLI) {
        let d = num(d * f64::from(2 * j * (2 * j - 1)), p);
        tail = tail.add(&power.mul(&num(n, p), p, R).div(&d, p, R), p, R);
        power = power.mul(&square, p, R);
    }
    // (y - 1/2) ln y - y + tail, and sqrt(2π) / product
    let l = y
        .sub(&num(0.5, p), p, R)
        .mul(&y.ln(p, R, cc), p, R)
        .sub(&y, p, R)
        .add(&tail, p, R);
    let two_pi = cc.pi(p, R).mul(&num(2.0, p), p, R);
    (l, two_pi.sqrt(p, R).div(&product, p, R))
}

/// `(x/2)^(v+a) / Γ(v+a+1/2)` for finite `v`, `x > 0` and `a` 0 or 1. Beyond `2^(±HUGE)` only the
/// sign and the direction are right.
fn prefactor<T: Real>(v: T, x: T, a: f64, cc: &mut Consts) -> Sc<T> {
    let big = v.approx_f64().abs().max(1.0);
    let p = 192 + big.log2() as usize;
    let g = shifted(v, a + 0.5, p);
    let reflect = g < num(0.5, p);
    let argument = if reflect {
        num(1.0, p).sub(&g, p, R)
    } else {
        g
    };
    let (ln_g, c) = gamma_factors(&argument, p, cc);
    let (hi, lo) = words(x);
    let half_x = num(hi, p).add(&num(lo, p), p, R).div(&num(2.0, p), p, R);
    let power = shifted(v, a, p).mul(&half_x.ln(p, R, cc), p, R);
    // 1/Γ(g) = Γ(1-g) sin(πg)/π
    let l = if reflect {
        power.add(&ln_g, p, R)
    } else {
        power.sub(&ln_g, p, R)
    };
    // exp(l) = 2^n exp(l - n ln 2)
    let ln2 = cc.ln_2(p, R);
    let n = to_scalar::<T>(&l.div(&ln2, p, R), cc).approx_f64().round();
    // sin(π(v+a+1/2)) without the sum, which rounds for a large order
    let sine = if a == 0.0 { cospi(v) } else { -cospi(v) };
    if n.is_nan() || n.abs() > HUGE {
        return Sc {
            m: if reflect {
                T::one().copysign(sine)
            } else {
                T::one()
            },
            e: HUGE.copysign(n) as i64,
        };
    }
    let m = l.sub(&num(n, p).mul(&ln2, p, R), p, R).exp(p, R, cc);
    let m = if reflect {
        m.mul(&c, p, R)
    } else {
        m.div(&c, p, R)
    };
    let value = Sc {
        m: to_scalar(&m, cc),
        e: n as i64,
    };
    if reflect {
        value.scale(sine * T::FRAC_1_PI())
    } else {
        value.norm()
    }
}

/// `Σ_k (1/2)_k (1/2-v)_k (-sign/z)^k`, `None` where the terms do not reach `ε/8`.
fn algebraic<T: Real>(v: T, x: T, kind: Kind) -> Option<T> {
    let goal = T::epsilon().approx_f64() / 8.0;
    let sign = if kind == Kind::H { T::one() } else { -T::one() };
    let beyond = v > x;
    let (v, xi) = (v - k(0.5), div(k::<T>(2.0), x));
    let mut term = T::one();
    let mut sum = T::one();
    for j in 0_u32..400 {
        let j = k::<T>(f64::from(j));
        let ratio = sign * mul(mul(j + k(0.5), xi), mul(v - j, xi));
        // For `v > x` the ratio may stay below 1, but past its largest value, at `j = v/2`, the
        // terms say nothing about the exponentially small part that is left out.
        if ratio.abs() >= T::one() || (beyond && j > v * k(0.5)) {
            return None;
        }
        term = term * ratio;
        sum = sum + term;
        if term.abs().approx_f64() <= goal * sum.abs().approx_f64() {
            return Some(sum);
        }
    }
    None
}

/// The power series relative to its first term, `Σ_j (∓z)^j / ((3/2)_j (v+3/2)_j)`.
fn power_series<T: Real>(v: T, x: T, kind: Kind, cc: &mut Consts) -> Sc<T> {
    let (vf, xf) = (v.approx_f64(), x.approx_f64());
    let zf = 0.25 * xf * xf;
    let mut lost = if kind == Kind::H {
        1.5 * peak(vf, xf)
    } else {
        0.0
    } as i32;
    // Each pass measures the loss at hand, so the second or third is enough.
    for _ in 0..8 {
        let p = (lost.max(0) + GOOD_BITS + 64) as usize;
        let (hi, lo) = words(x);
        let b = num(hi, p).add(&num(lo, p), p, R);
        let z = b.mul(&b, p, R);
        let z = if kind == Kind::H { z.neg() } else { z };
        let mut term = num(1.0, p);
        let mut sum = term.clone();
        let mut top = 1;
        let mut done = false;
        for j in 1..MAX_TERMS {
            let half = f64::from(j) + 0.5;
            // 4 (j + 1/2) (j + v + 1/2)
            let d = shifted(v, half, p).mul(&num(4.0 * half, p), p, R);
            term = term.mul(&z, p, R).div(&d, p, R);
            sum = sum.add(&term, p, R);
            let e = term.exponent().unwrap_or(i32::MIN);
            top = top.max(e);
            // From here on each term is less than half of the one before.
            let past = half + vf > 1.0 && half * (half + vf) > 2.0 * zf;
            if past && e < top - p as i32 {
                done = true;
                break;
            }
        }
        if !done {
            break;
        }
        let size = if sum.is_zero() {
            top - p as i32
        } else {
            sum.exponent().unwrap_or(top)
        };
        lost = top.saturating_sub(size);
        if lost > MAX_BITS {
            break;
        }
        if p as i32 - lost >= GOOD_BITS + 16 {
            return scaled(&sum, cc);
        }
    }
    Sc::new(T::nan())
}

/// About the index of the largest term of the power series for `v >= -3/2`, times 2.
fn peak(v: f64, x: f64) -> f64 {
    let v = v.max(0.0);
    let a = v / x;
    x / (a + a.hypot(1.0))
}

/// `ln` of the size of the first term of the power series, roughly.
fn first_term<T: Real>(v: T, x: T) -> f64 {
    let vf = v.approx_f64();
    let power = (vf + 1.0) * (x.approx_f64().ln() - core::f64::consts::LN_2);
    let ln_gamma = |g: T| super::gamma::lgamma(g).approx_f64();
    if vf > -1.0 {
        power - ln_gamma(v + k(1.5))
    } else {
        // 1/Γ(v+3/2) = -cos(πv) Γ(-v-1/2)/π
        power + ln_gamma(-v - k(0.5)) + cospi(v).abs().approx_f64().ln()
    }
}

/// `-A + I_abs(v)(x)` for `v < 0` where one of the two is beyond the exponents of [`Sc`]: the
/// larger one, by the leading terms of `ln A` and `ln I`, each a multiple of the large `x`.
fn larger<T: Real>(v: T, x: T, a: Sc<T>) -> T {
    let r = (-v).approx_f64() / x.approx_f64();
    let ln_a = r * ((2.0 * r).ln() - 1.0);
    let ln_i = r.hypot(1.0) - r * r.asinh();
    let sign = if ln_a > ln_i { -a.m } else { T::one() };
    if ln_a.max(ln_i) > 0.0 {
        T::infinity().copysign(sign)
    } else {
        T::zero().copysign(sign)
    }
}

/// The function for finite `v` and finite `x > 0`.
fn positive<T: Real>(v: T, x: T, kind: Kind) -> T {
    let (vf, xf) = (v.approx_f64(), x.approx_f64());
    let (half_integer, negative) = classify(v);
    if half_integer {
        let n = -(v + k(0.5));
        return match kind {
            Kind::H => {
                let half = n * k(0.5);
                let j = j_shifted_sc(-v, 0, x, T::one()).value();
                if half == half.floor() {
                    j
                } else {
                    -j
                }
            }
            Kind::L => i_shifted_sc(-v, 0, x).value(),
        };
    }
    let Ok(mut cc) = Consts::new() else {
        return T::nan();
    };
    let cc = &mut cc;
    if kind == Kind::L && vf >= -1.5 && peak(vf, xf) >= 2.0 * I_ONLY {
        return i_shifted_sc(v.abs(), 0, x).value();
    }
    if xf >= ASYMPTOTIC
        && (kind == Kind::H || vf < -1.5)
        && let Some(sum) = algebraic(v, x, kind)
    {
        // (x/2)^(v-1) / Γ(v+1/2) = (x/2)^v / Γ(v+1/2) 2/x
        let a = prefactor(v, x, 0.0, cc)
            .scale(sum * T::FRAC_2_SQRT_PI())
            .over(Sc::new(x));
        return match kind {
            Kind::H if v > x => a,
            Kind::H => a.add(y_shifted_sc(v, 0, x, T::one())),
            Kind::L => {
                let i = i_shifted_sc(-v, 0, x);
                if !i.m.is_finite() || a.e.abs() as f64 >= HUGE {
                    return larger(v, x, a);
                }
                i.add(a.scale(-T::one()))
            }
        }
        .value();
    }
    // Results far outside the range of the type, whose factor would be costly or not finite.
    let size = first_term(v, x);
    if vf > 0.0 {
        // H_v <= first term, L_v <= first term * exp(z/(v + 3/2)), and the exponent is at most 200.
        if size < -1000.0 || size.is_nan() {
            return T::zero();
        }
    } else if size.is_nan() || size > 1000.0 + 2.0 * xf {
        return signed_infinity(negative);
    }
    // (x/2)^(v+1) / (Γ(3/2) Γ(v+3/2))
    prefactor(v, x, 1.0, cc)
        .mul(power_series(v, x, kind, cc))
        .scale(T::FRAC_2_SQRT_PI())
        .value()
}

fn signed_infinity<T: Real>(negative: bool) -> T {
    if negative {
        T::neg_infinity()
    } else {
        T::infinity()
    }
}

/// The value at `x = 0`, the limit from the right.
fn at_zero<T: Real>(v: T) -> T {
    let (half_integer, negative) = classify(v);
    if v > -T::one() || half_integer {
        T::zero()
    } else if v == -T::one() {
        T::FRAC_2_PI()
    } else {
        signed_infinity(negative)
    }
}

/// `H_v(x)` or `L_v(x)`; NaN for `x < 0` and a non-integer `v`.
pub(crate) fn struve<T: Real>(v: T, x: T, kind: Kind) -> T {
    if v.is_nan() || x.is_nan() {
        return T::nan();
    }
    // The limits of the `f64` function.
    if v.is_infinite() || x.is_infinite() {
        return k(match kind {
            Kind::H => few_special_functions::struve::struve_h(v.approx_f64(), x.approx_f64()),
            Kind::L => few_special_functions::struve::struve_l(v.approx_f64(), x.approx_f64()),
        });
    }
    if x < T::zero() {
        if v != v.floor() {
            return T::nan();
        }
        let half = v * k(0.5);
        let value = struve(v, -x, kind);
        return if half == half.floor() { -value } else { value };
    }
    if x == T::zero() {
        return at_zero(v);
    }
    positive(v, x, kind)
}
