//! Jacobi polynomials of a moderate degree without rounding errors, for parameters next to negative
//! integers.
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
//! latest until nothing is dropped.

use super::div;
use super::orthogonal::Sc;
use super::orthogonal_real::normalized;
use crate::real::{k, Real};
use std::cmp::Ordering;

/// Largest number of products of two limbs in one evaluation (a few tenths of a second).
const WORK_MAX: f64 = (1_u64 << 28) as f64;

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

    pub(super) fn minus(&self, other: &Self) -> Self {
        let mut other = other.clone();
        other.negative = !other.negative;
        self.plus(&other)
    }

    fn times(&self, other: &Self) -> Self {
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
    fn leading(mut self, limbs: usize) -> (Self, f64) {
        if self.limbs.len() <= limbs {
            return (self, f64::NEG_INFINITY);
        }
        let drop = self.limbs.len() - limbs;
        let start = self.exponent + drop as i64;
        self.limbs.drain(..drop);
        (
            Self::new(self.negative, self.limbs, start),
            64.0 * start as f64,
        )
    }

    /// The value rounded to `T`, from the last three limbs: at least 129 bits.
    fn rounded<T: Real>(&self) -> Sc<T> {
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
        let error = log2_sum(self.error, other.error);
        Self::leading(self.value.plus(&other.value), error, limbs)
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

/// `P_n^(alpha,beta)(x)` with `z2 = x - 1`, `w2 = x + 1`, correct to the precision of `T`, where one parameter
/// is next to an integer in `[-n, -1]`, and one of them or `x` is next to a multiple of 1/2 without being
/// equal to it. The other methods may lose that offset. `None` for other arguments. Below `2^smallest` the
/// result has only a small absolute error. NaN where the value cannot be resolved with [`WORK_MAX`].
pub(super) fn jacobi<T: Real>(
    n: i64,
    alpha: &Exact,
    beta: &Exact,
    z2: &Exact,
    w2: &Exact,
    smallest: f64,
) -> Option<Sc<T>> {
    let offsets = [alpha.offset(), beta.offset()];
    let negative =
        |&(h, d): &(f64, f64)| h == h.floor() && h <= -1.0 && h >= -(n as f64) && d < NEXT;
    let beside = |&(_, d): &(f64, f64)| d != 0.0 && d < NEXT;
    if !offsets.iter().any(negative) || !(offsets.iter().any(beside) || beside(&z2.offset())) {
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
        .filter(|a| !a.limbs.is_empty())
        .map(|a| (a.end().max(1) - a.exponent.min(0)) as usize)
        .max()
        .unwrap_or(1);
    let mut limbs = LIMBS;
    loop {
        let p = sum(n, [alpha, beta, z2, w2], limbs);
        let error = p.error - size;
        if p.value.log2() - p.error > ACCURATE || error < smallest {
            let (p, scale) = (p.value.rounded::<T>(), scale.value.rounded::<T>());
            return Some(normalized(Sc {
                m: div(p.m, scale.m),
                e: p.e - scale.e - n,
            }));
        }
        limbs *= 2;
        if 4.0 * n as f64 * limbs as f64 * limbs.min(widest) as f64 > WORK_MAX {
            return Some(Sc { m: T::nan(), e: 0 });
        }
    }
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
    use super::Exact;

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
