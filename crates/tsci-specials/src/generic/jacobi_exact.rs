//! Jacobi and Gegenbauer polynomials of a moderate degree without rounding errors: for parameters next to
//! negative integers, for [`extreme`] arguments, and where the other methods give no value.
//!
//! At `alpha = -m` the polynomial may vanish, or have a zero of order `m` at `x = 1`. For
//! `alpha = d - m` its value may then be any combination of powers of `d` and of the offsets of `beta` and
//! `x`, which can be as small as the smallest number: `P_2^(d-2,-d-2)(0) = d^2 / 2`. No working precision
//! fixed in advance resolves that. The explicit sum (DLMF 18.5.8) has integer coefficients,
//!
//! `(n!)^2 P_n = sum_m [n! / (n - m)!] [prod_(i<m) (alpha + n - i) w] [n! / m!] [prod_(i>m) (beta + i) z]`,
//!
//! `z = (x - 1)/2`, `w = (x + 1)/2`, and every floating-point number is an integer times a power of 2. So the
//! sum is formed in integer arithmetic. After each step only a number of leading limbs is kept, with a
//! bound of the error. If the bound is not small compared with the result, the number is doubled, at the
//! latest until nothing is dropped. [`gegenbauer`] does the same with the sum of powers (DLMF 18.5.10).

use super::div;
use super::orthogonal::Sc;
use super::orthogonal_real::normalized;
use crate::real::{k, Real};
use crate::xsf::two_word::{fast_two_sum, TwoWord};
use std::cmp::Ordering;

/// The work allowed for one evaluation, in products of two limbs (about half a second).
pub(super) const WORK_MAX: f64 = (1_u64 << 29) as f64;

/// The work of a product of two numbers besides the products of their limbs.
const WORK_PRODUCT: f64 = 128.0;

/// Takes the work of `products` products of numbers with `a` and `b` limbs from `left`. False, before any
/// of it is done and without taking it, if it is more than that.
fn afford(left: &mut f64, products: f64, a: usize, b: usize) -> bool {
    let work = products * (a as f64 * b as f64 + WORK_PRODUCT);
    let enough = work <= *left;
    if enough {
        *left -= work;
    }
    enough
}

/// The first number of limbs.
const LIMBS: usize = 4;

/// Bits of the result that the error bound must leave.
const ACCURATE: f64 = 112.0;

/// How close to a negative integer a parameter must be for [`jacobi`].
const NEXT: f64 = 1.0 / 1024.0;

/// A number `+-sum_i limbs[i] 2^(64 (i + exponent))`. The first and the last limb are not 0.
#[derive(Clone, Debug)]
pub(super) struct Exact {
    negative: bool,
    limbs: Vec<u64>,
    exponent: i64,
}

impl Exact {
    fn new(negative: bool, mut limbs: Vec<u64>, exponent: i64) -> Self {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        let zeros = limbs.iter().take_while(|&&l| l == 0).count();
        limbs.drain(..zeros);
        Exact {
            negative,
            limbs,
            exponent: exponent + zeros as i64,
        }
    }

    /// A finite `f64`.
    pub(super) fn word(x: f64) -> Self {
        let bits = x.to_bits();
        let (e, fraction) = ((bits >> 52) & 0x7ff, bits & ((1 << 52) - 1));
        let integer = if e == 0 {
            fraction
        } else {
            fraction | (1 << 52)
        };
        // `abs(x) = integer 2^shift`
        let shift = e.max(1) as i64 - 1075;
        let wide = u128::from(integer) << shift.rem_euclid(64);
        let limbs = vec![wide as u64, (wide >> 64) as u64];
        Self::new(x < 0.0, limbs, shift.div_euclid(64))
    }

    /// A finite `x` with its low word.
    pub(super) fn of<T: Real>(x: T) -> Self {
        let hi = x.approx_f64();
        Self::word(hi).plus(&Self::word((x - k::<T>(hi)).approx_f64()))
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    /// The limb of `2^(64 i)`.
    fn limb(&self, i: i64) -> u64 {
        usize::try_from(i - self.exponent)
            .ok()
            .and_then(|i| self.limbs.get(i))
            .copied()
            .unwrap_or(0)
    }

    /// One past the position of the last limb.
    fn end(&self) -> i64 {
        self.exponent + self.limbs.len() as i64
    }

    pub(super) fn plus(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let (low, high) = (
            self.exponent.min(other.exponent),
            self.end().max(other.end()),
        );
        let mut limbs = Vec::with_capacity((high - low) as usize + 1);
        if self.negative == other.negative {
            let mut carry = 0;
            for i in low..high {
                let s = u128::from(self.limb(i)) + u128::from(other.limb(i)) + carry;
                limbs.push(s as u64);
                carry = s >> 64;
            }
            limbs.push(carry as u64);
            return Self::new(self.negative, limbs, low);
        }
        let order = (low..high)
            .rev()
            .map(|i| self.limb(i).cmp(&other.limb(i)))
            .find(|o| o.is_ne());
        let (large, small) = match order {
            Some(Ordering::Greater) => (self, other),
            Some(_) => (other, self),
            None => return Self::new(false, Vec::new(), 0),
        };
        let mut borrow = false;
        for i in low..high {
            let (d, b1) = large.limb(i).overflowing_sub(small.limb(i));
            let (d, b2) = d.overflowing_sub(u64::from(borrow));
            limbs.push(d);
            borrow = b1 || b2;
        }
        Self::new(large.negative, limbs, low)
    }

    pub(super) fn negated(&self) -> Self {
        let mut r = self.clone();
        r.negative = !r.negative;
        r
    }

    /// `m` if the number is the integer `-m` in `[-n, -1]`.
    pub(super) fn negative_integer(&self, n: i64) -> Option<i64> {
        let (h, d) = self.offset();
        (d == 0.0 && h == h.floor() && h <= -1.0 && h >= -(n as f64)).then_some(-h as i64)
    }

    pub(super) fn minus(&self, other: &Self) -> Self {
        self.plus(&other.negated())
    }

    fn times(&self, other: &Self) -> Self {
        #[cfg(test)]
        tests::count_product(self.limbs.len(), other.limbs.len());
        let mut limbs = vec![0_u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in other.limbs.iter().enumerate() {
            let mut carry = 0;
            for (l, &b) in limbs[i..].iter_mut().zip(&self.limbs) {
                let s = u128::from(a) * u128::from(b) + u128::from(*l) + carry;
                *l = s as u64;
                carry = s >> 64;
            }
            limbs[i + self.limbs.len()] = carry as u64;
        }
        Self::new(
            self.negative != other.negative,
            limbs,
            self.exponent + other.exponent,
        )
    }

    /// The number of limbs of the sum with an integer of one limb.
    fn width(&self) -> usize {
        if self.is_zero() {
            1
        } else {
            (self.end().max(1) - self.exponent.min(0)) as usize
        }
    }

    /// The binary logarithm of the size, from above.
    fn log2(&self) -> f64 {
        let Some(&top) = self.limbs.last() else {
            return f64::NEG_INFINITY;
        };
        let next = self.limb(self.end() - 2);
        let top = top as f64 + next as f64 * 2.0_f64.powi(-64);
        64.0 * (self.end() - 1) as f64 + top.log2() + ROUNDING
    }

    /// The leading `limbs` limbs, and an upper bound of the logarithm of the rest.
    fn leading(self, limbs: usize) -> (Self, f64) {
        let position = self.end() - limbs as i64;
        self.above(position)
    }

    /// The limbs from `position` on, and an upper bound of the logarithm of the rest.
    fn above(mut self, position: i64) -> (Self, f64) {
        let drop = (position - self.exponent).clamp(0, self.limbs.len() as i64);
        if drop == 0 {
            return (self, f64::NEG_INFINITY);
        }
        let start = self.exponent + drop;
        self.limbs.drain(..drop as usize);
        (
            Self::new(self.negative, self.limbs, start),
            64.0 * start as f64,
        )
    }

    /// The value rounded to `T`, from the last three limbs: at least 129 bits.
    pub(super) fn rounded<T: Real>(&self) -> Sc<T> {
        let half = k::<T>(4_294_967_296.0);
        let mut m = T::zero();
        for i in (self.end() - 3..self.end()).rev() {
            let limb = self.limb(i);
            m = m * half + k::<T>((limb >> 32) as f64);
            m = m * half + k::<T>((limb & 0xffff_ffff) as f64);
        }
        Sc {
            m: if self.negative { -m } else { m },
            e: 64 * (self.end() - 3),
        }
    }

    /// The nearest multiple of 1/2 and the distance from it, both 0 for a huge number.
    fn offset(&self) -> (f64, f64) {
        let a: f64 = normalized(self.rounded::<f64>()).value();
        if a.abs() > 1e15 {
            return (0.0, 0.0);
        }
        let half = (2.0 * a).round() / 2.0;
        let d = self.minus(&Self::word(half));
        let size: f64 = normalized(d.rounded::<f64>()).value();
        // Not 0 for a distance below the range.
        let size = if d.is_zero() {
            0.0
        } else {
            size.abs().max(f64::MIN_POSITIVE)
        };
        (half, size)
    }
}

/// Added to a logarithm for its rounding errors.
const ROUNDING: f64 = 1e-6;

/// An upper bound of `log2(2^a + 2^b)`.
fn log2_sum(a: f64, b: f64) -> f64 {
    let (a, b) = (a.max(b), a.min(b));
    if b == f64::NEG_INFINITY {
        return a;
    }
    a + (b - a).exp2().ln_1p() / std::f64::consts::LN_2 + ROUNDING
}

/// The leading limbs of a number, with an upper bound of the logarithm of the error.
#[derive(Clone)]
struct Approximate {
    value: Exact,
    error: f64,
}

impl Approximate {
    fn leading(value: Exact, error: f64, limbs: usize) -> Self {
        let (value, dropped) = value.leading(limbs);
        Approximate {
            value,
            error: log2_sum(error, dropped),
        }
    }

    fn times(&self, factor: &Self, limbs: usize) -> Self {
        // `(v + e) (f + g) - v f = e (f + g) + v g`
        let size = log2_sum(factor.value.log2(), factor.error);
        let error = log2_sum(self.error + size, self.value.log2() + factor.error);
        // Two numbers of at most `limbs` limbs.
        Self::leading(self.value.times(&factor.value), error, limbs)
    }

    fn plus(&self, other: &Self, limbs: usize) -> Self {
        // The sizes can differ by thousands of limbs: without this the sum would hold all of them.
        let position = self.value.end().max(other.value.end()) - 2 * limbs as i64;
        let (a, dropped_a) = self.value.clone().above(position);
        let (b, dropped_b) = other.value.clone().above(position);
        let error = [other.error, dropped_a, dropped_b]
            .into_iter()
            .fold(self.error, log2_sum);
        Self::leading(a.plus(&b), error, limbs)
    }
}

/// Whether a parameter is next to or at an integer in `[-n, -1]`. With [`has_offset`] a cheap test before
/// [`jacobi`].
pub(super) fn may_apply<T: Real>(n: i64, alpha: T, beta: T) -> bool {
    let near = |a: T| {
        let a = a.approx_f64();
        a < -0.5 && a > -(n as f64) - 0.5 && (a - a.round()).abs() < NEXT
    };
    n >= 1 && (near(alpha) || near(beta))
}

/// Whether `a` is not a multiple of 1/2, but may be next to one.
pub(super) fn has_offset<T: Real>(a: T) -> bool {
    let a2 = a + a;
    let h = a2.approx_f64();
    a2 != a2.floor() && (h - h.round()).abs() < 3.0 * NEXT
}

/// Whether `a` is a multiple of 1/2.
pub(super) fn multiple_of_half<T: Real>(a: T) -> bool {
    let a2 = a + a;
    a2 == a2.floor()
}

/// The arguments of a Jacobi polynomial.
#[derive(Clone)]
pub(super) struct Arguments {
    pub alpha: Exact,
    pub beta: Exact,
    /// `x - 1`
    pub z2: Exact,
    /// `x + 1`
    pub w2: Exact,
}

impl Arguments {
    /// Whether one of the arguments is next to a multiple of 1/2 without being equal to it, and a parameter is
    /// next to an integer in `[-n, -1]`, or was one before a reduction (`reduced`). The other methods may
    /// lose that offset.
    pub(super) fn has_offset_to_lose(&self, n: i64, reduced: bool) -> bool {
        let offsets = [self.alpha.offset(), self.beta.offset()];
        let negative =
            |&(h, d): &(f64, f64)| h == h.floor() && h <= -1.0 && h >= -(n as f64) && d < NEXT;
        let beside = |&(_, d): &(f64, f64)| d != 0.0 && d < NEXT;
        (reduced || offsets.iter().any(negative))
            && (offsets.iter().any(beside) || beside(&self.z2.offset()))
    }
}

/// `P_n^(alpha,beta)(x)`, correct to the precision of `T`. Below `2^smallest` the result has only a small
/// absolute error. NaN where the value cannot be resolved with `work`, which covers the factorial and every
/// repetition of the sum, and is reduced by what was used.
pub(super) fn jacobi<T: Real>(n: i64, e: &Arguments, smallest: f64, work: &mut f64) -> Sc<T> {
    let Some((p, scale)) = fraction(n, e, smallest, work) else {
        return Sc { m: T::nan(), e: 0 };
    };
    let mut r = quotient(&p, &scale);
    r.e -= n;
    r
}

fn quotient<T: Real>(a: &Exact, b: &Exact) -> Sc<T> {
    let (a, b) = (a.rounded::<T>(), b.rounded::<T>());
    normalized(Sc {
        m: div(a.m, b.m),
        e: a.e - b.e,
    })
}

/// Whether every argument is finite, and one is so large that adding a small integer to it rounds in `f64`,
/// or that the terms of the other methods may leave the range.
pub(super) fn extreme<T: Real>(args: &[T]) -> bool {
    finite(args)
        && args
            .iter()
            .any(|a| a.approx_f64().abs() > (1_u64 << 50) as f64)
}

pub(super) fn finite<T: Real>(args: &[T]) -> bool {
    args.iter().all(|a| a.approx_f64().is_finite())
}

/// `C_n^(alpha)(x)`, `n >= 1`, with the accuracy and the work of [`jacobi`].
pub(super) fn gegenbauer<T: Real>(n: i64, alpha: T, x: T, smallest: f64, work: &mut f64) -> Sc<T> {
    let (alpha, x) = (Exact::of(alpha), Exact::of(x));
    let y = x.plus(&x);
    let widest = alpha.width().max(y.width());
    let nan = Sc { m: T::nan(), e: 0 };
    let mut limbs = LIMBS;
    if !afford(work, 1.0, widest, widest) {
        return nan;
    }
    let y2 = y.times(&y);
    // For every term one product of `alpha` and three with a factor of one limb, one with `alpha` and one with
    // `y^2`. The factors before the sum are fewer than `n + 2`.
    while afford(work, 2.0 * n as f64 + 2.0, limbs.max(widest), 1)
        && afford(work, 2.0 * n as f64 + 4.0, limbs, limbs.min(2 * widest + 1))
    {
        let (p, scale) = gegenbauer_sum(n, &alpha, &y, &y2, limbs);
        let error = p.error - scale.value.log2();
        if p.value.log2() - p.error > ACCURATE || error < smallest {
            return quotient(&p.value, &scale.value);
        }
        limbs *= 2;
    }
    nan
}

/// The numerator and the denominator of
/// `sum_k (-1)^k (alpha)_(n-k) y^(n-2k) / (k! (n-2k)!)`, `y = 2 x`, from the last `k` on.
fn gegenbauer_sum(
    n: i64,
    alpha: &Exact,
    y: &Exact,
    y2: &Exact,
    limbs: usize,
) -> (Approximate, Approximate) {
    let word = |a: i64| Exact::word(a as f64);
    let leading = |value: Exact| Approximate::leading(value, f64::NEG_INFINITY, limbs);
    let last = n / 2;
    // The factors that all terms have.
    let mut common = leading(word(if last % 2 == 0 { 1 } else { -1 }));
    if n % 2 == 1 {
        common = common.times(&leading(y.clone()), limbs);
    }
    for i in 0..n - last {
        common = common.times(&leading(alpha.plus(&word(i))), limbs);
    }
    let y2 = leading(y2.clone());
    let mut t = leading(word(1));
    let (mut p, mut scale) = (t.clone(), t.clone());
    for k in (1..=last).rev() {
        // From the term `k` to the term `k - 1`.
        let factor = alpha.plus(&word(n - k)).times(&word(-k));
        // Below 2^53 for every degree that the work admits.
        let divisor = leading(word((n - 2 * k + 1) * (n - 2 * k + 2)));
        t = t.times(&leading(factor), limbs).times(&y2, limbs);
        p = p.times(&divisor, limbs).plus(&t, limbs);
        scale = scale.times(&divisor, limbs).times(&leading(word(k)), limbs);
    }
    (p.times(&common, limbs), scale)
}

/// The same as `m 2^e` with `m` in two words.
pub(super) fn two_words(
    n: i64,
    e: &Arguments,
    smallest: f64,
    work: &mut f64,
) -> Option<(TwoWord, i64)> {
    let (mut p, mut scale) = fraction(n, e, smallest, work)?;
    if p.is_zero() {
        return Some(((0.0, 0.0), 0));
    }
    let exponent = 64 * (p.end() - scale.end()) - n;
    // Both between `2^-64` and 1.
    (p.exponent, scale.exponent) = (p.exponent - p.end(), scale.exponent - scale.end());
    let first = |a: &Exact| a.rounded::<f64>().value();
    let divisor = first(&scale);
    let high = first(&p) / divisor;
    let rest = p.minus(&Exact::word(high).times(&scale));
    let (high, low) = fast_two_sum(high, first(&rest) / divisor);
    let by = high.abs().log2().floor() as i32;
    let factor = 2.0_f64.powi(-by);
    Some(((high * factor, low * factor), exponent + i64::from(by)))
}

/// The numerator and the denominator of `2^n P_n`.
fn fraction(n: i64, e: &Arguments, smallest: f64, work: &mut f64) -> Option<(Exact, Exact)> {
    let Arguments {
        alpha,
        beta,
        z2,
        w2,
    } = e;
    if !afford(work, 2.0 * n as f64, LIMBS, 2) {
        return None;
    }
    // `(n!)^2 2^n`
    let exactly = |value: Exact| Approximate::leading(value, f64::NEG_INFINITY, LIMBS);
    let mut scale = exactly(Exact::word(1.0));
    for m in 1..=n {
        let m = Exact::word(m as f64);
        scale = scale.times(&exactly(m.times(&m)), LIMBS);
    }
    let size = scale.value.log2() + n as f64;
    let widest = [alpha, beta, z2, w2]
        .into_iter()
        .map(Exact::width)
        .max()
        .unwrap_or(1);
    let mut limbs = LIMBS;
    // Every step makes two factors `x - 1` and `x + 1` times an integer, and multiplies by four factors.
    while afford(work, 2.0 * n as f64, widest, 1)
        && afford(work, 4.0 * n as f64, limbs, limbs.min(widest + 1))
    {
        let p = sum(n, [alpha, beta, z2, w2], limbs);
        let error = p.error - size;
        if p.value.log2() - p.error > ACCURATE || error < smallest {
            return Some((p.value, scale.value));
        }
        limbs *= 2;
    }
    None
}

/// `(n!)^2 2^n P_n` with `limbs` limbs.
fn sum(n: i64, [alpha, beta, z2, w2]: [&Exact; 4], limbs: usize) -> Approximate {
    let leading = |value: Exact| Approximate::leading(value, f64::NEG_INFINITY, limbs);
    // `p` is the sum up to the term `m`, a multiple of the factors with `z2` that follow, and `t` the factors
    // of that term without `beta`.
    let mut p = leading(Exact::word(1.0));
    let mut t = p.clone();
    for m in 1..=n {
        let (i, m) = (Exact::word((n - m + 1) as f64), Exact::word(m as f64));
        t = t
            .times(&leading(alpha.plus(&i)), limbs)
            .times(&leading(w2.times(&i)), limbs);
        p = p
            .times(&leading(beta.plus(&m)), limbs)
            .times(&leading(z2.times(&m)), limbs)
            .plus(&t, limbs);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::{afford, jacobi, Approximate, Arguments, Exact, LIMBS, WORK_MAX, WORK_PRODUCT};

    #[test]
    fn a_sum_of_very_different_sizes_is_short() {
        let number = |value: Exact| Approximate::leading(value, f64::NEG_INFINITY, LIMBS);
        let mut large = number(Exact::word(3.0));
        let scale = number(Exact::word(2.0_f64.powi(1000)));
        for _ in 0..100 {
            large = large.times(&scale, LIMBS);
        }
        let small = number(Exact::word(-1.0));
        for sum in [large.plus(&small, LIMBS), small.plus(&large, LIMBS)] {
            assert!(sum.value.minus(&large.value).is_zero());
            // The bound covers the neglected 1, and is far below the sum.
            assert!(sum.error >= 0.0 && sum.error < sum.value.log2() - 400.0);
        }
        let zero = number(Exact::word(0.0));
        assert!(small.plus(&zero, LIMBS).value.minus(&small.value).is_zero());
        assert_eq!(small.plus(&zero, LIMBS).error, f64::NEG_INFINITY);
    }

    thread_local! {
        /// The work of the products made so far in this thread.
        static DONE: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    }

    /// Called by every product.
    pub(super) fn count_product(a: usize, b: usize) {
        DONE.with(|d| d.set(d.get() + a as f64 * b as f64 + WORK_PRODUCT));
    }

    #[test]
    fn all_products_are_charged() {
        let tiny = 2.0_f64.powi(-1074);
        let offsets = [0.0, 2.0_f64.powi(-11), -(2.0_f64.powi(-201)), tiny];
        let word = |hi: f64, lo: f64| Exact::word(hi).plus(&Exact::word(lo));
        let mut repeated = 0;
        for n in [1, 2, 7, 33, 130] {
            for (a, b, x) in [
                (-1.0, 1.0, 0.0),
                (-(n as f64), 2.4, 0.5),
                (-1.0, -(n as f64), 3.0),
            ] {
                for (da, dx) in offsets.iter().flat_map(|a| offsets.map(|x| (*a, x))) {
                    let (alpha, beta) = (word(a, da), word(b, dx));
                    let e = arguments(alpha, beta, word(x - 1.0, dx), word(x + 1.0, dx));
                    // Refused at different points.
                    for budget in [1e3, 1e5, 1e6, 1e7, WORK_MAX] {
                        let mut left = budget;
                        DONE.set(0.0);
                        jacobi::<f64>(n, &e, -1085.0, &mut left);
                        // A refused charge is not used.
                        let done = DONE.get();
                        assert!(
                            done <= budget.min(budget - left),
                            "{n} {a} {b} {x} {da} {dx}: {done}"
                        );
                        repeated += usize::from(done > 1500.0 * n as f64);
                    }
                }
            }
        }
        assert!(repeated > 10, "{repeated}");
    }

    fn arguments(alpha: Exact, beta: Exact, z2: Exact, w2: Exact) -> Arguments {
        Arguments {
            alpha,
            beta,
            z2,
            w2,
        }
    }

    /// `P_n^(-1,1+d)(0)` with a tiny `d` needs several repetitions of the sum.
    fn evaluate(n: i64, work: f64) -> f64 {
        let one = Exact::word(1.0);
        let beta = one.plus(&Exact::word(2.0_f64.powi(-201)));
        let e = arguments(Exact::word(-1.0), beta, Exact::word(-1.0), one);
        jacobi::<f64>(n, &e, -1085.0, &mut { work }).value()
    }

    /// The work of the factorial, and of the sum with `limbs` limbs of which a factor has at most 6.
    fn costs(n: i64, limbs: usize) -> (f64, f64) {
        let cost = |products: i64, a, b| {
            let mut left = WORK_MAX;
            assert!(afford(&mut left, products as f64, a, b));
            WORK_MAX - left
        };
        let sum = cost(2 * n, 5, 1) + cost(4 * n, limbs, limbs.min(6));
        (cost(2 * n, LIMBS, 2), sum)
    }

    #[test]
    fn the_first_sum_is_refused_without_enough_work() {
        // `P_n^(-1+2^-11,0)(1/2)` needs only one sum.
        let one_sum = |n, work| {
            let word = Exact::word;
            let alpha = word(-1.0 + 2.0_f64.powi(-11));
            let e = arguments(alpha, word(0.0), word(-0.5), word(1.5));
            jacobi::<f64>(n, &e, -1085.0, &mut { work }).value()
        };
        let (factorial, first) = costs(10, LIMBS);
        assert!(one_sum(10, factorial - 1.0).is_nan());
        assert!(one_sum(10, factorial + first / 2.0).is_nan());
        assert!(one_sum(10, factorial + first).is_finite());
        // Without a test before the first loop these calls would not end.
        assert!(one_sum(268_435_457, WORK_MAX).is_nan());
        assert!(one_sum(1 << 50, WORK_MAX).is_nan());
    }

    #[test]
    fn repetitions_are_charged_to_the_same_work() {
        let n = 130;
        let (mut total, mut limbs, mut sums, mut largest) = (costs(n, LIMBS).0, LIMBS, 0, 0.0_f64);
        loop {
            let cost = costs(n, limbs).1;
            (total, largest, sums) = (total + cost, largest.max(cost), sums + 1);
            if !evaluate(n, total).is_nan() {
                break;
            }
            limbs *= 2;
            assert!(limbs < 1024);
        }
        assert!(sums >= 2, "{sums}");
        assert_eq!(evaluate(n, total), 1.7050633468793136e-62);
        // Enough for every sum alone, but not for all of them.
        assert!(largest < total - 1.0 && evaluate(n, total - 1.0).is_nan());
    }

    #[test]
    fn sums_and_products_are_exact() {
        let words = [
            1.0,
            -3.5,
            2.0_f64.powi(-1074),
            -(2.0_f64.powi(1000)),
            0.1,
            0.0,
        ];
        for a in words {
            for b in words {
                for c in words {
                    let (a, b, c) = (Exact::word(a), Exact::word(b), Exact::word(c));
                    let left = a.plus(&b).times(&c.minus(&a));
                    let right = a.times(&c).plus(&b.times(&c)).minus(&a.times(&a.plus(&b)));
                    assert!(left.minus(&right).is_zero(), "{a:?} {b:?} {c:?}");
                }
            }
            let back: f64 = Exact::word(a).rounded::<f64>().value();
            assert_eq!(back, a);
        }
    }
}
