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
//! sum is formed in integer arithmetic. Only its value is rounded.

use super::orthogonal::Sc;
use super::orthogonal_real::normalized;
use crate::real::{k, Real};
use std::cmp::Ordering;

/// Largest degree of [`jacobi`]. The time is proportional to its square and, for tiny offsets, to the
/// square of their number of bits.
pub(super) const DEGREE_MAX: i64 = 128;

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
/// equal to it. The other methods may lose that offset. `None` for other arguments.
pub(super) fn jacobi<T: Real>(
    n: i64,
    alpha: &Exact,
    beta: &Exact,
    z2: &Exact,
    w2: &Exact,
) -> Option<Sc<T>> {
    let offsets = [alpha.offset(), beta.offset()];
    let negative =
        |&(h, d): &(f64, f64)| h == h.floor() && h <= -1.0 && h >= -(n as f64) && d < NEXT;
    let beside = |&(_, d): &(f64, f64)| d != 0.0 && d < NEXT;
    if !offsets.iter().any(negative) || !(offsets.iter().any(beside) || beside(&z2.offset())) {
        return None;
    }
    // `p` is the sum up to the term `m`, a multiple of the factors with `z2` that follow, and `t` the factors
    // of that term without `beta`.
    let mut p = Exact::word(1.0);
    let mut t = p.clone();
    for m in 1..=n {
        let (i, m) = (Exact::word((n - m + 1) as f64), Exact::word(m as f64));
        t = t.times(&alpha.plus(&i)).times(&w2.times(&i));
        p = p.times(&beta.plus(&m)).times(&z2.times(&m)).plus(&t);
    }
    let mut r = p.rounded();
    r.e -= n;
    for m in 1..=n {
        let m = k::<T>(m as f64);
        r = normalized(r);
        r.m = r.m / (m * m);
    }
    Some(normalized(r))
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
