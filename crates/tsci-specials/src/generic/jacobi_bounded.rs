//! Jacobi polynomials next to negative integer parameters at degrees where the integer sums of
//! [`jacobi_exact`](super::jacobi_exact) need too much work: the recurrence in the degree in two words of
//! `f64`, with a bound of its error.
//!
//! The recurrence (DLMF 18.9.1, 18.9.2) divides by `j + alpha + beta` and `2 j + alpha + beta`, and its
//! factors `j + alpha` and `j + beta` may be tiny. It therefore starts from two exact terms above all
//! these degrees. The same loop bounds the error, see [`Bound`].

use super::jacobi_exact::{self, Arguments, Exact};
use super::orthogonal::Sc;
use crate::real::Real;
use crate::xsf::two_word::{fast_two_sum, tw_add, tw_mul, tw_mul_f64, two_sum, TwoWord};

/// The unit of the error bounds, larger than the rounding error of a sum of two words.
const UNIT: f64 = 1.0 / (1_u128 << 104) as f64;

/// Bounds the rounding errors of the operations for one coefficient, in units: at most 1.25 for a product of
/// two words, 0.75 for a product with one word, 0.5 for a sum and 2.5 for a quotient, relative to the sizes of
/// the terms.
const ROUNDING: f64 = 14.0;

/// The same for the product of a coefficient and a term, and their sum.
const PRODUCT: f64 = 2.0;

/// Bounds the absolute error of a coefficient by products below the normal range, in units.
const UNDERFLOW: f64 = 1e-280;

/// The largest arguments for which no product overflows.
const LARGEST: f64 = (1_u128 << 100) as f64;

fn quotient(a: TwoWord, b: TwoWord) -> TwoWord {
    let first = a.0 / b.0;
    let product = tw_mul_f64(b, first);
    let rest = tw_add(a, (-product.0, -product.1));
    fast_two_sum(first, rest.0 / b.0)
}

fn plus(a: TwoWord, b: f64) -> TwoWord {
    let (s, e) = two_sum(a.0, b);
    fast_two_sum(s, e + a.1)
}

fn scaled(a: TwoWord, by: f64) -> TwoWord {
    (a.0 * by, a.1 * by)
}

/// A number in two words, and its rounding error in units.
#[derive(Clone, Copy)]
struct Rounded {
    value: TwoWord,
    lost: f64,
}

impl Rounded {
    fn new(a: &Exact) -> Self {
        let first = |a: &Exact| a.rounded::<f64>().value();
        let high = first(a);
        let rest = a.minus(&Exact::word(high));
        let low = first(&rest);
        Rounded {
            value: (high, low),
            lost: first(&rest.minus(&Exact::word(low))).abs() / UNIT,
        }
    }

    fn size(&self) -> f64 {
        self.value.0.abs()
    }
}

/// The arguments of the recurrence.
struct Terms {
    alpha: Rounded,
    beta: Rounded,
    /// `alpha + beta`
    sum: Rounded,
    /// `alpha + beta + 2`
    sum2: Rounded,
    /// `alpha - beta`
    difference: Rounded,
    x: Rounded,
    /// `(alpha - beta) (alpha + beta)`
    shift: TwoWord,
}

/// The coefficients of `P_(j+1) = a P_j - b P_(j-1)`, and bounds of their errors in units.
struct Step {
    a: TwoWord,
    b: TwoWord,
    lost_a: f64,
    lost_b: f64,
}

impl Terms {
    fn new(e: &Arguments) -> Self {
        let sum = e.alpha.plus(&e.beta);
        let (sum2, sum) = (
            Rounded::new(&sum.plus(&Exact::word(2.0))),
            Rounded::new(&sum),
        );
        let difference = Rounded::new(&e.alpha.minus(&e.beta));
        Terms {
            alpha: Rounded::new(&e.alpha),
            beta: Rounded::new(&e.beta),
            sum,
            sum2,
            difference,
            x: Rounded::new(&e.z2.plus(&Exact::word(1.0))),
            shift: tw_mul(difference.value, sum.value),
        }
    }

    fn step(&self, j: f64) -> Step {
        let i = j - 1.0;
        let sum2 = self.sum2.value;
        let (m, t) = (plus(sum2, i), plus(sum2, 2.0 * i));
        let (t1, t2) = (plus(sum2, 2.0 * i + 1.0), plus(sum2, 2.0 * i + 2.0));
        let (ja, jb) = (plus(self.alpha.value, j), plus(self.beta.value, j));
        let j1 = 2.0 * (j + 1.0);
        let inverse = quotient((1.0, 0.0), tw_mul_f64(tw_mul(m, t), j1));
        let slope = tw_mul(tw_mul(t2, t), self.x.value);
        let a = tw_mul(tw_mul(t1, tw_add(slope, self.shift)), inverse);
        let b = tw_mul(tw_mul_f64(tw_mul(ja, jb), 2.0), tw_mul(t2, inverse));

        // The effect of the rounded arguments. The sizes of `t1` and `t2` are enlarged, so that an error of
        // `sum2` is at most that relative error.
        let [m, t, ja, jb] = [m, t, ja, jb].map(|a| a.0.abs());
        let relative = ROUNDING + self.sum2.lost * (2.0 + 1.0 / m + 1.0 / t);
        let (t1, t2, inverse) = (t + 1.0, t + 2.0, inverse.0.abs());
        let (sum, difference) = (self.sum, self.difference);
        let slope = t2 * t * self.x.size();
        let shift = sum.size() * difference.size();
        let shift_lost = difference.lost * sum.size() + sum.lost * difference.size();
        let lost_a =
            t1 * inverse * (relative * (slope + shift) + t2 * t * self.x.lost + shift_lost);
        let lost_b = 2.0 * t2 * inverse * (self.alpha.lost * jb + self.beta.lost * ja);
        Step {
            a,
            b,
            lost_a: lost_a + UNDERFLOW,
            lost_b: lost_b + relative * b.0.abs() + UNDERFLOW,
        }
    }
}

/// Two terms `P_(degree-1)` and `P_degree` over `2^exponent`, and bounds of their errors in units.
struct Start {
    degree: i64,
    terms: (TwoWord, TwoWord),
    exponent: i64,
    errors: (f64, f64),
}

impl Start {
    /// The degrees 0 and 1.
    fn first(q: &Terms) -> Self {
        let sloped = tw_mul(q.sum2.value, q.x.value);
        let size = q.difference.size() + q.sum2.size() * q.x.size();
        let lost = q.difference.lost + q.x.size() * q.sum2.lost + q.sum2.size() * q.x.lost;
        Start {
            degree: 1,
            terms: ((1.0, 0.0), scaled(tw_add(q.difference.value, sloped), 0.5)),
            exponent: 0,
            errors: (0.0, 4.0 * size + lost + UNDERFLOW),
        }
    }

    /// The first two degrees above the zeros of the divisors and of the factors `j + alpha` and `j + beta`.
    /// `None` if `work` is not enough for their exact sums.
    fn exact(n: i64, e: &Arguments, q: &Terms, work: &mut f64) -> Option<Self> {
        let last = [q.alpha, q.beta, q.sum]
            .iter()
            .fold(0.0_f64, |last, a| last.max(-a.value.0));
        if last + 3.0 >= n as f64 {
            return None;
        }
        let degree = last as i64 + 3;
        // Far below what the recurrence can use.
        let smallest = -20_000.0;
        let (a, ea) = jacobi_exact::two_words(degree - 1, e, smallest, work)?;
        let (b, eb) = jacobi_exact::two_words(degree, e, smallest, work)?;
        let exponent = if a.0 == 0.0 {
            eb
        } else if b.0 == 0.0 {
            ea
        } else {
            ea.max(eb)
        };
        let place = |a: TwoWord, e: i64| match exponent - e {
            _ if a.0 == 0.0 => Some(a),
            // Smaller terms lose bits.
            by @ 0..=500 => Some(scaled(a, 2.0_f64.powi(-(by as i32)))),
            _ => None,
        };
        let terms = (place(a, ea)?, place(b, eb)?);
        Some(Start {
            degree,
            terms,
            exponent,
            errors: (4.0 * terms.0 .0.abs(), 4.0 * terms.1 .0.abs()),
        })
    }
}

/// A bound of the error of the recurrence `p_(j+1) = a_j p_j - b_j p_(j-1)`, in units.
///
/// An error `d` made in one term goes on as a solution of the same recurrence. Absolute values of the
/// coefficients would let it grow exponentially, therefore two other bounds are used. With a second
/// solution `r` and `w_j = p_j r_(j-1) - p_(j-1) r_j`, so that `w_(j+1) = b_j w_j`, an error at `j` gives
/// `d (p_n r_(j-1) - r_n p_(j-1)) / w_j` at `n`. And for `f_j = d_j / p_j`,
/// `f_(j+1) - f_j = (b_j p_(j-1) / p_(j+1)) (f_j - f_(j-1))` without new errors. The first is good where the
/// solutions oscillate, the second where `p` grows faster than the others.
struct Bound {
    /// Bounds of the errors of `p_(j-1)` and `p_j`.
    errors: (f64, f64),
    /// `r_(j-1)` and `r_j`
    second: (f64, f64),
    /// `abs(w_j)`
    w: f64,
    /// The sums of the errors times `r / w` and `p / w`.
    with_second: f64,
    with_first: f64,
    /// Bounds `abs(f_j - f_(j-1))`.
    ratio: f64,
}

impl Bound {
    fn new((pm, p): (f64, f64), (em, e): (f64, f64)) -> Self {
        let w = p * p + pm * pm;
        Bound {
            errors: (em, e),
            second: (p, -pm),
            w,
            with_second: (p.abs() * e + pm.abs() * em) / w,
            with_first: (pm.abs() * e + p.abs() * em) / w,
            ratio: e / p.abs() + em / pm.abs(),
        }
    }

    /// From `p_(j-1)`, `p_j` to `p_(j+1) = next`.
    fn step(&mut self, (pm, p): (f64, f64), next: f64, step: &Step) {
        let ((em, e), (rm, r)) = (self.errors, self.second);
        let (a, b) = (step.a.0, step.b.0);
        // After a very large coefficient the error may be more than the term.
        let largest = |p: f64, e: f64| p.abs() + UNIT * e;
        let known = |p: f64, e: f64| e * UNIT < 0.01 * p.abs();
        let new = (step.lost_a + PRODUCT * a.abs()) * largest(p, e)
            + (step.lost_b + PRODUCT * b.abs()) * largest(pm, em);
        let r_next = a * r - b * rm;
        self.w *= b.abs();
        self.with_second += r.abs() * new / self.w;
        self.with_first += p.abs() * new / self.w;
        // `min` leaves out a NaN.
        let by_two = next.abs() * self.with_second + r_next.abs() * self.with_first;
        let by_size = a.abs() * e + b.abs() * em + new;
        let mut error = by_two.min(by_size);
        // The ratios need terms with a known size.
        self.ratio = (b * pm / next).abs() * self.ratio + new / next.abs();
        let by_ratio = (e / p.abs() + self.ratio) * next.abs();
        if known(pm, em) && known(p, e) && known(next, by_ratio) {
            error = error.min(by_ratio);
        } else {
            self.ratio = f64::INFINITY;
        }
        self.ratio = self.ratio.min(error / next.abs() + e / p.abs());
        self.errors = (e, error);
        self.second = (r, r_next);
        // Start again where the two solutions have become nearly proportional.
        let sizes = (p * p + next * next) * (r * r + r_next * r_next);
        let independent = self.w * self.w >= 1e-6 * sizes;
        if !independent {
            let ratio = self.ratio;
            *self = Self::new((p, next), self.errors);
            self.ratio = ratio.min(self.ratio);
        }
    }

    /// Everything that belongs to the two terms times `by`.
    fn scale(&mut self, by: f64) {
        self.errors = (self.errors.0 * by, self.errors.1 * by);
        self.second = (self.second.0 * by, self.second.1 * by);
        self.w *= by * by;
    }
}

/// `P_n^(alpha,beta)(x)`, `n >= 1`, by the recurrence, or NaN if the bound of its relative error is above
/// `eps^(3/5)`. `work` is the work left for the two exact terms; without it the recurrence starts from
/// degree 0.
pub(super) fn jacobi<T: Real>(n: i64, e: &Arguments, work: &mut f64) -> Sc<T> {
    let nan = Sc { m: T::nan(), e: 0 };
    let q = Terms::new(e);
    if [q.alpha, q.beta, q.x].iter().any(|a| a.size() > LARGEST) {
        return nan;
    }
    let start = Start::exact(n, e, &q, work).unwrap_or_else(|| Start::first(&q));
    let ((mut pm, mut p), mut exponent) = (start.terms, start.exponent);
    let mut bound = Bound::new((pm.0, p.0), start.errors);
    for j in start.degree..n {
        let step = q.step(j as f64);
        let back = tw_mul(step.b, pm);
        let next = tw_add(tw_mul(step.a, p), (-back.0, -back.1));
        bound.step((pm.0, p.0), next.0, &step);
        (pm, p) = (p, next);
        let largest = p.0.abs().max(pm.0.abs());
        if !(bound.errors.1.is_finite() && largest > 0.0) {
            return nan;
        }
        if !(1e-30..=1e30).contains(&largest) {
            let by = largest.log2().floor().clamp(-1000.0, 1000.0) as i32;
            let factor = 2.0_f64.powi(-by);
            (pm, p) = (scaled(pm, factor), scaled(p, factor));
            bound.scale(factor);
            exponent += i64::from(by);
        }
    }
    let accurate = T::epsilon().approx_f64().powf(0.6) / UNIT;
    if bound.errors.1 <= accurate * p.0.abs() {
        Sc {
            m: T::from_dd(p.0, p.1),
            e: exponent,
        }
    } else {
        nan
    }
}
