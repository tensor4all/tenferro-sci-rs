//! `f64` fast path of the regularized incomplete beta function and its inverse for
//! ordinary shapes. Every function returns `None` where another method is needed;
//! the callers in `generic/incomplete_beta.rs` then use the general algorithms.
//!
//! The Lanczos form of `x^a (1-x)^b / B(a, b)` and the continued fraction (A. R.
//! DiDonato and A. H. Morris, "Algorithm 708", ACM TOMS 18(3), 360-373, 1992) follow
//! Boost.Math 1.92.0 `boost/math/special_functions/beta.hpp` (`ibeta_power_terms`,
//! `ibeta_fraction2_t`), (C) Copyright John Maddock 2006, Boost Software License 1.0
//! (`LICENSE-BSL-1.0-boost`). Not from Boost: the first-order correction of the rounded
//! bases of the two powers, which replaces its `log1p` branches, the forward recurrence
//! that evaluates the fraction, and the inverse.

use super::beta::lbeta;
use super::lanczos::{lanczos_sum_expg_scaled, LANCZOS_G};
use super::ndtri::ndtri;
use super::two_word::{two_prod, two_sum};

/// Both shapes are in `[MIN_SHAPE, MAX_SHAPE)`. From 1000 on the general algorithm
/// changes to an integral, since the fraction needs ever more terms.
const MIN_SHAPE: f64 = 0.25;
const MAX_SHAPE: f64 = 1000.0;
/// Factors and results below this are left to the general algorithm: a power or a
/// product of residuals would be subnormal.
const TINY: f64 = 1e-280;
/// The fraction takes at most about 60 terms on the accepted shapes; a point that
/// needs more goes to the general algorithm.
const MAX_TERMS: usize = 200;
/// `1 - tail` is formed for a tail up to here, where it loses at most three bits.
const MAX_COMPLEMENT: f64 = 0.875;
/// The width in `a (1-x) - b x` of that region.
const NEAR_MEAN: f64 = 0.5;

fn accepts(a: f64, b: f64) -> bool {
    (MIN_SHAPE..MAX_SHAPE).contains(&a) && (MIN_SHAPE..MAX_SHAPE).contains(&b)
}

/// An integer e with `v < 2^e`, for a normal `v > 0`.
fn exponent(v: f64) -> f64 {
    ((v.to_bits() >> 52) as i32 - 1022) as f64
}

/// `(x c/d)^p` with `x + x_low` and `c + c_low`, `d + d_low` exact: the rounding error
/// of the base would be multiplied by p, so it is found exactly and added to first order.
fn power(x: (f64, f64), c: (f64, f64), d: (f64, f64), p: f64) -> (f64, f64) {
    let (n, n_low) = two_prod(x.0, c.0);
    let base = n / d.0;
    let (m, m_low) = two_prod(base, d.0);
    let residual = (n - m) + (n_low - m_low) + x.0 * c.1 + x.1 * c.0 - base * d.1;
    (base.powf(p), p * residual / n)
}

/// `x^a y^b / B(a, b)` for `x + y + y_low = 1`.
fn power_terms(a: f64, b: f64, x: f64, y: (f64, f64)) -> Option<f64> {
    const SHIFT: f64 = LANCZOS_G - 0.5;
    let (c, c_low) = two_sum(a, b);
    let shifted = |v: f64, low: f64| {
        let (s, e) = two_sum(v, SHIFT);
        (s, e + low)
    };
    let (ag, bg, cg) = (shifted(a, 0.0), shifted(b, 0.0), shifted(c, c_low));
    let (first, e1) = power((x, 0.0), cg, ag, a);
    let (second, e2) = power(y, cg, bg, b);
    let smallest = first.min(second);
    let largest = first.max(second);
    if !(smallest >= TINY && largest <= 1.0 / TINY) {
        return None;
    }
    let sums =
        lanczos_sum_expg_scaled(c) / (lanczos_sum_expg_scaled(a) * lanczos_sum_expg_scaled(b));
    let root = (ag.0 * bg.0 / (cg.0 * core::f64::consts::E)).sqrt();
    let value = smallest * (sums * root) * largest;
    let value = value + value * (e1 + e2);
    (value >= TINY).then_some(value)
}

/// `a y - b x`, which is `a - (a + b) x`, for `x + y + y_low = 1`.
fn offset(a: f64, b: f64, x: f64, y: (f64, f64)) -> f64 {
    let (p, p_low) = two_prod(a, y.0);
    let (q, q_low) = two_prod(b, x);
    (p - q) + (p_low - q_low + a * y.1)
}

/// The fraction F with `I_x(a, b) = x^a y^b / B(a, b) F`, for `lambda = a y - b x >= 0`.
///
/// `F = a_1/(b_1 + a_2/(b_2 + ...))` with `a_1 = 1` and, for `n >= 0`,
/// `a_{n+1} = (a+n-1) (a+b+n-1) n (b-n) x^2 / (a+2n-1)^2`,
/// `b_{n+1} = n + n (b-n) x/(a+2n-1) + (a+n) (lambda + 1 + n (1+y))/(a+2n+1)`.
fn fraction(a: f64, b: f64, x: f64, y: f64, lambda: f64) -> Option<f64> {
    let mut inverse = 1.0 / (a + 1.0);
    // Numerators and denominators of two successive convergents.
    let (mut p0, mut p1) = (0.0, 1.0);
    let (mut q0, mut q1) = (1.0, a * (lambda + 1.0) * inverse);
    for j in 1..=MAX_TERMS {
        let n = j as f64;
        let next = 1.0 / (a + 2.0 * n + 1.0);
        let t = n * (b - n) * x * inverse;
        let an = t * x * ((a + n - 1.0) * inverse) * (a + b + n - 1.0);
        let bn = n + t + (a + n) * (lambda + 1.0 + n * (1.0 + y)) * next;
        inverse = next;
        let p2 = bn * p1 + an * p0;
        let q2 = bn * q1 + an * q0;
        let (left, right) = (p2 * q1, p1 * q2);
        if (left - right).abs() <= f64::EPSILON * left.abs() {
            return Some(p2 / q2);
        }
        // Keep the products above in range.
        let scale = if q2.abs() > 1e100 { 1e-100 } else { 1.0 };
        (p0, p1) = (p1 * scale, p2 * scale);
        (q0, q1) = (q1 * scale, q2 * scale);
    }
    None
}

/// One evaluation at x: the requested tail, `x (1-x)` times the density, and
/// `a (1-x) - b x`.
struct Point {
    tail: f64,
    slope: f64,
    lambda: f64,
}

fn evaluate(a: f64, b: f64, x: f64, upper: bool) -> Option<Point> {
    if !(TINY..1.0).contains(&x) {
        return None;
    }
    let y = 1.0 - x;
    // x^a y^b is below 2^-3000 and 1/B(a, b) below 1000 * 2^(a+b): the result is not
    // above TINY, and this is known before any power is taken.
    if a * exponent(x) + b * exponent(y) < -3000.0 {
        return None;
    }
    let y = (y, (1.0 - y) - x);
    let slope = power_terms(a, b, x, y)?;
    let lambda = offset(a, b, x, y);
    // For a < 1 < b the fraction from the side of b cancels near the mean, where that
    // from the side of a does not, also a little beyond the mean; likewise for b < 1 < a.
    let edge = match (a < 1.0, b < 1.0) {
        (true, false) => -NEAR_MEAN,
        (false, true) => NEAR_MEAN,
        _ => 0.0,
    };
    let reflect = lambda < edge;
    let small = slope
        * if reflect {
            fraction(b, a, y.0, x, -lambda)?
        } else {
            fraction(a, b, x, y.0, lambda)?
        };
    let tail = if upper == reflect {
        small
    } else if small <= MAX_COMPLEMENT {
        1.0 - small
    } else {
        return None;
    };
    (tail >= TINY).then_some(Point {
        tail,
        slope,
        lambda,
    })
}

/// `I_x(a, b)`, or `1 - I_x(a, b)` if `upper`.
pub(crate) fn ratio(a: f64, b: f64, x: f64, upper: bool) -> Option<f64> {
    if !accepts(a, b) {
        return None;
    }
    evaluate(a, b, x, upper).map(|v| v.tail)
}

/// A first approximation `(x, 1 - x)` of the root of `I_x(a, b) = p`, `q = 1 - p`.
fn start(a: f64, b: f64, p: f64, q: f64) -> (f64, f64) {
    // The leading term x^a/(a B) of the lower tail with the next factor of its series
    // (DLMF 8.17.7), where that factor is small enough; the same from the other end. The
    // normal approximation below does not serve shapes under 1, which accept more here.
    let limit = if a.min(b) < 1.0 { 0.5 } else { 0.05 };
    let ln_beta = lbeta(a, b);
    let end = |s: f64, t: f64, tail: f64| {
        let w = ((tail.ln() + s.ln() + ln_beta) / s).exp();
        (w * (t + s) < limit * (s + 1.0)).then_some(w * (1.0 + (t - 1.0) * w / (s + 1.0)))
    };
    if (p <= q || a < 1.0)
        && let Some(x) = end(a, b, p)
    {
        return (x, 1.0 - x);
    }
    if (q <= p || b < 1.0)
        && let Some(y) = end(b, a, q)
    {
        return (1.0 - y, y);
    }
    // Abramowitz & Stegun 26.5.22.
    let z = if p <= q { -ndtri(p) } else { ndtri(q) };
    let (u, v) = (
        1.0 / (2.0 * a.max(1.0) - 1.0),
        1.0 / (2.0 * b.max(1.0) - 1.0),
    );
    let l = (z * z - 3.0) / 6.0;
    let h = 2.0 / (u + v);
    let w = z * (h + l).max(0.0).sqrt() / h - (v - u) * (l + 5.0 / 6.0 - 2.0 / (3.0 * h));
    let odds = b / a * (2.0 * w).exp();
    (1.0 / (1.0 + odds), odds / (1.0 + odds))
}

/// The root x of `I_x(a, b) = p`, with `q = 1 - p`; the smaller of p and q is used.
///
/// Halley's method for the logarithm g of the smaller tail as a function of
/// `u = ln(x/(1-x))`. With `D = x (1-x)` times the density and tail T, `g' = D/T` and
/// `g''/g' = a (1-x) - b x - D/T` (lower tail; the signs of D change for the upper one).
/// The iteration runs in the smaller of x and `1 - x`.
pub(crate) fn inverse(a: f64, b: f64, p: f64, q: f64) -> Option<f64> {
    if !accepts(a, b) || p.min(q) < TINY {
        return None;
    }
    let (mut a, mut b) = (a, b);
    let mut upper = q < p;
    let target = p.min(q);
    let (x, y) = start(a, b, p, q);
    let mut swapped = x > 0.5;
    let mut x = if swapped { y } else { x };
    if swapped {
        (a, b) = (b, a);
        upper = !upper;
    }
    let deviation = (a * b / (a + b)).sqrt().max(1.0);
    for _ in 0..12 {
        let point = evaluate(a, b, x, upper)?;
        let sign = if upper { -1.0 } else { 1.0 };
        let g1 = sign * point.slope / point.tail;
        let newton = -((point.tail - target) / target).ln_1p() / g1;
        let bend = 1.0 + 0.5 * newton * (point.lambda - g1);
        let step = (newton / bend.max(0.5)).clamp(-8.0, 8.0);
        let e = step.exp_m1();
        let y = 1.0 - x;
        let next = x + x * y * e / (1.0 + x * e);
        // The next error is of the order of (step scale)^3.
        let scale = deviation.max(point.lambda.abs()).max(g1.abs());
        if step.abs() * scale <= 2e-6 {
            return Some(if swapped { 1.0 - next } else { next });
        }
        if next > 0.75 {
            x = y / (1.0 + x * e);
            (a, b) = (b, a);
            upper = !upper;
            swapped = !swapped;
        } else {
            x = next;
        }
    }
    None
}
