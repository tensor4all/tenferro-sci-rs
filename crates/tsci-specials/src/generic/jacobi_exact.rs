//! Jacobi polynomials of a moderate degree without rounding errors, for parameters next to negative
//! integers.
//!
//! At `alpha = -m` the polynomial may vanish, or have a zero of order `m` at `x = 1`. For
//! `alpha = d - m` its value may then be any combination of powers of `d` and of the offset of `beta`,
//! which can be as small as the smallest number: `P_2^(d-2,-d-2)(0) = d^2 / 2`. No working precision
//! fixed in advance resolves that. The explicit sum (DLMF 18.5.8) has integer coefficients,
//!
//! `(n!)^2 P_n = sum_m [n! / (n - m)!] [prod_(i<m) (alpha + n - i) w] [n! / m!] [prod_(i>m) (beta + i) z]`,
//!
//! `z = (x - 1)/2`, `w = (x + 1)/2`, so it needs only sums and products, and those are exact in the
//! expansions of J. R. Shewchuk, "Adaptive precision floating-point arithmetic and fast robust geometric
//! predicates", Discrete Comput. Geom. 18, 305 (1997): sums of `f64` numbers that do not overlap. An
//! expansion is as long as the bits of its value require, never longer than the range of `f64`.

use super::ldexp;
use super::orthogonal::Sc;
use super::orthogonal_real::normalized;
use crate::real::{k, Real};
use crate::xsf::two_word::{fast_two_sum, two_prod, two_sum};

/// Largest degree of [`jacobi`].
const DEGREE_MAX: i64 = 64;

/// How close to a negative integer a parameter must be for [`jacobi`].
const NEXT: f64 = 1.0 / 1024.0;

/// The exponent of the largest word in [`jacobi`]: the products stay in the range of `f64`, and the small
/// words have as much room as possible.
const LEVEL: i32 = 850;

/// The exponent of the smallest number.
const SMALLEST: i64 = -1074;

/// A sum of numbers that do not overlap, by increasing size, without zeros.
#[derive(Clone, Debug)]
pub(super) struct Expansion(Vec<f64>);

impl Expansion {
    /// The exact sum of `words`.
    pub(super) fn sum(words: &[f64]) -> Self {
        words
            .iter()
            .fold(Expansion(Vec::new()), |s, &w| s.plus(&Expansion(vec![w])))
    }

    /// The number `x` with its low word.
    pub(super) fn of<T: Real>(x: T) -> Self {
        let hi = x.approx_f64();
        Self::sum(&[hi, (x - k::<T>(hi)).approx_f64()])
    }

    pub(super) fn minus(&self, other: &Self) -> Self {
        self.plus(&Expansion(other.0.iter().map(|w| -w).collect()))
    }

    /// FAST-EXPANSION-SUM and COMPRESS.
    pub(super) fn plus(&self, other: &Self) -> Self {
        let mut words: Vec<f64> = Vec::with_capacity(self.0.len() + other.0.len());
        let (mut a, mut b) = (self.0.iter().peekable(), other.0.iter().peekable());
        while let Some(&w) = match (a.peek(), b.peek()) {
            (Some(p), Some(q)) if q.abs() < p.abs() => b.next(),
            (Some(_), _) => a.next(),
            (None, _) => b.next(),
        } {
            words.push(w);
        }
        let mut words = words.into_iter().filter(|&w| w != 0.0);
        let Some(mut q) = words.next() else {
            return Expansion(Vec::new());
        };
        let mut sum = Vec::with_capacity(self.0.len() + other.0.len());
        for w in words {
            let (s, r) = two_sum(q, w);
            if r != 0.0 {
                sum.push(r);
            }
            q = s;
        }
        sum.push(q);
        Expansion(sum).compressed()
    }

    fn compressed(self) -> Self {
        let mut down = Vec::with_capacity(self.0.len());
        let mut words = self.0.into_iter().rev();
        let mut q = words.next().unwrap_or(0.0);
        for w in words {
            let (s, r) = fast_two_sum(q, w);
            if r == 0.0 {
                q = s;
            } else {
                down.push(s);
                q = r;
            }
        }
        let mut up = Vec::with_capacity(down.len() + 1);
        for w in down.into_iter().rev() {
            let (s, r) = fast_two_sum(w, q);
            if r != 0.0 {
                up.push(r);
            }
            q = s;
        }
        if q != 0.0 {
            up.push(q);
        }
        Expansion(up)
    }

    /// SCALE-EXPANSION. Exact while no product leaves the normal range.
    fn times_word(&self, b: f64) -> Self {
        let mut words = self.0.iter();
        let Some(&first) = words.next() else {
            return Expansion(Vec::new());
        };
        let mut out = Vec::with_capacity(2 * self.0.len());
        let (mut q, r) = two_prod(first, b);
        out.push(r);
        for &w in words {
            let (p, r) = two_prod(w, b);
            let (s, t) = two_sum(q, r);
            out.push(t);
            let (s, t) = fast_two_sum(p, s);
            out.push(t);
            q = s;
        }
        out.push(q);
        out.retain(|&w| w != 0.0);
        Expansion(out)
    }

    fn times(&self, other: &Self) -> Self {
        other
            .0
            .iter()
            .fold(Expansion(Vec::new()), |s, &b| s.plus(&self.times_word(b)))
    }

    /// The largest word: the value to half a unit in the last place.
    fn largest(&self) -> f64 {
        self.0.last().copied().unwrap_or(0.0)
    }

    fn scaled(mut self, e: i32) -> Self {
        self.0.iter_mut().for_each(|w| *w = ldexp(*w, e));
        self.0.retain(|&w| w != 0.0);
        self
    }
}

/// The binary exponent of a nonzero number.
fn exponent(x: f64) -> i32 {
    // Subnormal numbers are treated as `2^-1023`.
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

/// `a` as a multiple of the power of 2 next to its largest word, and the exponent of that.
fn moderate(a: &Expansion) -> (Expansion, i64) {
    if a.largest() == 0.0 {
        return (a.clone(), 0);
    }
    let e = exponent(a.largest());
    (a.clone().scaled(-e), i64::from(e))
}

/// Whether a parameter is next to or at an integer in `[-n, -1]`, and the degree is not too large. With
/// [`multiple_of_half`] a cheap test before [`jacobi`].
pub(super) fn may_apply<T: Real>(n: i64, alpha: T, beta: T) -> bool {
    let near = |a: T| {
        let a = a.approx_f64();
        a < -0.5 && a > -(n as f64) - 0.5 && (a - a.round()).abs() < NEXT
    };
    (1..=DEGREE_MAX).contains(&n) && (near(alpha) || near(beta))
}

/// Whether `a` is a multiple of 1/2: it has no offset for [`jacobi`] then.
pub(super) fn multiple_of_half<T: Real>(a: T) -> bool {
    let a2 = a + a;
    a2 == a2.floor()
}

/// Whether `a` is not next to a multiple of 1/2, or equal to one.
pub(super) fn without_offset<T: Real>(a: T) -> bool {
    let a2 = 2.0 * a.approx_f64();
    multiple_of_half(a) || (a2 - a2.round()).abs() > 3.0 * NEXT
}

/// Whether [`jacobi`] applies: one parameter is next to an integer in `[-n, -1]`, and one of them is
/// next to a multiple of 1/2 without being equal to it.
fn applies(n: i64, alpha: &Expansion, beta: &Expansion) -> bool {
    let offset = |a: &Expansion| {
        let half = (2.0 * a.largest()).round() / 2.0;
        let d = a.plus(&Expansion(vec![-half])).largest();
        (half, d)
    };
    let ((ha, da), (hb, db)) = (offset(alpha), offset(beta));
    let negative =
        |h: f64, d: f64| h == h.floor() && h <= -1.0 && h >= -(n as f64) && d.abs() < NEXT;
    let beside = |d: f64| d != 0.0 && d.abs() < NEXT;
    (negative(ha, da) || negative(hb, db)) && (beside(da) || beside(db))
}

/// `P_n^(alpha,beta)(x)` with `z2 = x - 1`, `w2 = x + 1`, correct to the precision of `T`, for a degree up to
/// [`DEGREE_MAX`] and parameters where the other methods may lose the offset from an integer; otherwise
/// `None`.
pub(super) fn jacobi<T: Real>(
    n: i64,
    alpha: &Expansion,
    beta: &Expansion,
    z2: &Expansion,
    w2: &Expansion,
) -> Option<Sc<T>> {
    let finite = |a: &Expansion| a.largest().is_finite();
    let arguments = [alpha, beta, z2, w2];
    if n > DEGREE_MAX || !arguments.into_iter().all(finite) || !applies(n, alpha, beta) {
        return None;
    }
    // `p` is the sum up to the term `m`, `t` the factors of that term without `beta`. Both are multiples of
    // `2^e`, and `p` of the factors with `z2` that follow.
    let one = || Expansion(vec![1.0]).scaled(LEVEL);
    let (mut p, mut t, mut e) = (one(), one(), -n - i64::from(LEVEL));
    let ((z2, ez), (w2, ew)) = (moderate(z2), moderate(w2));
    // A bound of the exponent of what was lost below the smallest number, in `p` and in `t`.
    let (mut lost_p, mut lost_t) = (i64::MIN / 2, i64::MIN / 2);
    for m in 1..=n {
        let i = (n - m + 1) as f64;
        let (a, ea) = moderate(&alpha.plus(&Expansion(vec![i])));
        let (b, eb) = moderate(&beta.plus(&Expansion(vec![m as f64])));
        t = t.times(&a).times(&w2).times_word(i);
        p = p.times(&b).times(&z2).times_word(m as f64);
        // One exponent for both.
        let (et, ep) = (ea + ew, eb + ez);
        let top = |a: &Expansion, e: i64| {
            let size = a.largest();
            (size != 0.0).then(|| i64::from(exponent(size)) + e)
        };
        let Some(size) = top(&t, et).max(top(&p, ep)) else {
            break;
        };
        let common = size - i64::from(LEVEL);
        let by = |e: i64| (e - common).max(-4000) as i32;
        t = t.scaled(by(et));
        p = p.scaled(by(ep)).plus(&t);
        e += common;
        // Two factors below 2 and an integer; the products have at most some hundred words.
        let bound = |lost: i64, e: i64, m: i64| {
            let factors = 3 + i64::from(m.ilog2());
            (lost + factors + e - common).max(SMALLEST + 12)
        };
        lost_t = bound(lost_t, et, n - m + 1);
        lost_p = bound(lost_p, ep, m).max(lost_t) + 1;
    }
    let size = p.largest();
    // With what was lost, the value may be wrong if it is not below the range of the type.
    if (size == 0.0 || i64::from(exponent(size)) < lost_p + 110) && lost_p + e > SMALLEST {
        return None;
    }
    let low = p.0.len().checked_sub(2).map_or(0.0, |i| p.0[i]);
    let mut r = normalized(Sc {
        m: T::from_dd(p.largest(), low),
        e,
    });
    for m in 1..=n {
        let m = k::<T>(m as f64);
        r = normalized(Sc {
            m: r.m / (m * m),
            e: r.e,
        });
    }
    Some(r)
}
