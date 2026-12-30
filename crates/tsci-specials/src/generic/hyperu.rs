//! Tricomi's confluent hypergeometric function `U(a, b, x)` for real `x >= 0`, written for
//! the precision-adaptive scalar types.
//!
//! Written independently from DLMF chapter 13 (§13.2(i) the definition and 13.2.42, 13.2.9
//! the expansions at the origin, 13.2.7 and 13.2.40 polynomials, §13.7(ii) the asymptotic
//! expansion 13.7.3); no code was translated and none of xsf's method switches
//! (`x <= 5`, `a >= 1`, 30-point quadrature) is used.
//!
//! * `x = 0`: DLMF 13.2.16–13.2.21, with xsf's conventions for `b >= 1`.
//! * `a = -m` (13.2.7) and `1 + a - b = -m` (13.2.40) are polynomials: the recurrence in the degree,
//!   and for `b < 0` also the finite sum and the recurrence in `b` ([`polynomial`]).
//! * `x` large: `U ~ x^(-a) Σ (a)_s (a-b+1)_s / (s! (-x)^s)`, used from `x >= 40` when the terms
//!   reach `Float::epsilon()` before they grow.
//! * otherwise the expansion at the origin: for non-integer `b` the two Kummer series of
//!   13.2.42, for integer `b = n + 1` the logarithmic series 13.2.9 (and
//!   `U(a, b, x) = x^(1-b) U(a - b + 1, 2 - b, x)` for `b <= 0`). Within [`NEAR_INTEGER`] of an integer
//!   each of the two Kummer series carries the pole `1/sin(π b)`: there the expansion with that pole
//!   removed analytically (`hyperu_near_integer`), which passes continuously into 13.2.9. The two parts
//!   also cancel because `U` decays like `x^(-a)` while `M` grows like `e^x`, so the series is accepted
//!   only if the estimated loss (sum of the absolute parts over the result) is below [`MAX_LOSS`]
//!   (`1e9` for `abs(a) < 1e-3`).
//! * where it is not, the differential equation `x u'' + (b - x) u' - a u = 0` integrated
//!   downwards from the asymptotic expansion at `x0 = 80, 160, ...` in Taylor steps (`ode_down`):
//!   where `x` is large against `abs(a)`, `U` is the dominant solution in that direction, so the
//!   integration does not amplify rounding errors (the steps are at most [`ODE_STEP`] long,
//!   because the starting values excite the other solution by `e^step`); for a negative `a` with
//!   `x` below about `4 abs(a)` the solutions oscillate and it can (#155). Its error is estimated,
//!   as is that of the recurrence in `a` run downwards from a positive `a + n`
//!   (`recurrence_down`, 13.3.7), and the one with the smaller estimate is used within
//!   [`checked_loss`].
//! * the remainder (`x < 1e-3` where the series cancels by more than [`LAST_LOSS`], huge `abs(a)`) has no double-double algorithm here: the `f64` kernel is
//!   evaluated and converted (documented in the SciPy mapping table of the crate).

use super::digamma::digamma;
use super::gamma::rgamma;
use super::hyp1f1::{
    common, hyp1f1_positive_sc, laguerre_recurrence, laguerre_recurrence_checked, MAX_DEGREE,
};
use super::hyp2f1::{
    exp_sc, gamma_quotient, is_nonpos_int, log2_sum, pow_sc, rescale, Sc, MAX_TERMS,
};
use super::hyperu_near_integer::near_integer_b;
use super::tables::EULER_GAMMA;
use super::{div, ldexp, ln, mul};
use crate::real::{c, k, Real};

/// Largest `m` of a polynomial `U(-m, b, x)` and largest `n` of `b = n + 1` (the finite sums are `O(m^2)`).
pub(crate) const MAX_N: f64 = 200.0;
/// Estimated loss of significance above which the series at the origin is not used in `f64`: two
/// bits of the 52. In double-double 64 (six of 104 bits; the integration of the differential
/// equation costs 100 us, the series 10 us). See [`max_loss`].
const MAX_LOSS: f64 = 2.0;
const MAX_LOSS_DD: f64 = 64.0;

/// The loss accepted for the precision of `T`.
fn max_loss<T: Real>() -> f64 {
    if -T::epsilon().approx_f64().log2() > 80.0 {
        MAX_LOSS_DD
    } else {
        MAX_LOSS
    }
}
/// The cancellation accepted for `abs(a) < 1e-3`, where nothing better exists.
const TINY_A_LOSS: f64 = 1e9;

/// Whether `a - b + 1` was computed without rounding (TwoSum error terms of both operations zero):
/// a rounded `a - b + 1` can be an integer when the exact one is not (`hyperu(-0.5 - 2^-54, 1.5, x)`).
fn exact_difference<T: Real>(a: T, b: T) -> bool {
    let two_sum_exact = |p: T, q: T| {
        let s = p + q;
        let bb = s - p;
        (p - (s - bb)) + (q - bb) == T::zero()
    };
    two_sum_exact(a, -b) && two_sum_exact(a - b, T::one())
}

/// Whether `|x| + |y|` is below half the smallest subnormal `f64` (`2^-1075`; the double-double
/// type has the same range), so that `x + y` rounds to zero whatever its cancellation.
pub(super) fn below_range<T: Real>(x: Sc<T>, y: Sc<T>) -> bool {
    let small = |s: Sc<T>| s.m == T::zero() || (s.m.approx_f64().abs() < 2.0 && s.e < -1077);
    let (x, y) = (x.norm(), y.norm());
    small(x) && small(y)
}

/// `|x / y|` of two scaled numbers, as a double (whatever their own range).
fn ratio_mag<T: Real>(x: Sc<T>, y: Sc<T>) -> f64 {
    let m = (x.m / y.m).approx_f64().abs();
    m * 2.0_f64.powi((x.e - y.e).clamp(-2000, 2000) as i32)
}

/// `|a| + |b|` over `|a + b|` of two scaled numbers.
fn loss<T: Real>(x: Sc<T>, y: Sc<T>, total: Sc<T>) -> f64 {
    // Relative to the larger part, so that a total outside the range of `f64` is measured too.
    if total.m == T::zero() {
        return f64::INFINITY;
    }
    // The larger part by exponent, never a zero: `Sc::zero()` has `e = 0`, which outranked a part
    // below `2^-1074` and made the loss infinite (#143).
    let x_first = y.m == T::zero() || (x.m != T::zero() && x.e >= y.e);
    let (hi, lo) = if x_first { (x, y) } else { (y, x) };
    let d = (hi.e - lo.e).clamp(0, 2000) as i32;
    let big = hi.m.approx_f64().abs() + lo.m.approx_f64().abs() * 2.0_f64.powi(-d);
    let denom =
        total.m.approx_f64().abs() * 2.0_f64.powi((total.e - hi.e).clamp(-2000, 2000) as i32);
    if denom == 0.0 {
        f64::INFINITY
    } else {
        big / denom
    }
}

/// `U(-m, b, x)`, `m >= 0`: the exact finite sum (`O(m^2)`; for a non-positive integer `b`).
fn polynomial_sum<T: Real>(m: usize, b: T, x: T) -> Sc<T> {
    let one = T::one();
    let mut total = Sc::zero();
    // c_k = (-m)_k (b+k)_(m-k) / k!, scaled: its partial products leave the range of the type
    // (`U(-200, -20, 1e-10)`: `inf - inf`, NaN; review of PR #115).
    for kk in 0..=m {
        let mut ck = Sc::new(one);
        for j in 0..kk {
            ck = ck.scale((-k::<T>(m as f64) + k::<T>(j as f64)) / k::<T>((j + 1) as f64));
        }
        for j in kk..m {
            ck = ck.scale(b + k::<T>(j as f64));
        }
        let term = ck.mul(pow_int(x, kk));
        total = total.add(term);
    }
    if m % 2 == 1 {
        Sc {
            m: -total.m,
            e: total.e,
        }
    } else {
        total
    }
}

/// Largest cancellation of [`kummer_sum`] accepted by [`polynomial`].
pub(super) const SUM_CANCELLATION: f64 = 16.0;

/// `U(-m, b, x)` for `m >= 0`, `x > 0` (DLMF 13.2.7).
///
/// With `b < 0` the recurrence in the degree is not stable for every `x`: for `n < -b` its other
/// solution can outgrow `U(-n, b, x)`, by up to `binomial(m, -b)` for a small `x` (#362). Hence:
///
/// * `b >= 0`, or `-b <= x`, where `U` is the dominant solution up to the degree `-b` and neither
///   solution dominates in the oscillatory region after it: [`degree_recurrence`].
/// * `b` an integer in `-m < b <= 0`: `x^(1-b) U(1 - m - b, 2 - b, x)` (13.2.40), which has the lower
///   degree `m + b - 1` and a positive `2 - b`.
/// * the finite sum where its terms do not cancel. For `b < 1 - m` they all have one sign.
/// * otherwise, for `x < -b`, [`recurrence_in_b`], and [`expansion_at_integer`] next to an integer `b`.
fn polynomial<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    if m == 1 {
        return Some(Sc::new(x).add(Sc::new(-b)));
    }
    if b <= T::zero() {
        if b == b.floor() && -b < k(m as f64) {
            let n = (one - b).approx_f64() as usize;
            let (m, b) = (m - n, one + one - b);
            // For a small `x` the sum has fewer rounding errors than the recurrence.
            let p = match kummer_sum(m, b, x) {
                Some((sum, c)) if c <= SUM_CANCELLATION => sum.mul(signed_rising(m, b)),
                _ => polynomial(m, b, x)?,
            };
            return Some(p.mul(pow_int(x, n)));
        }
        if let Some((sum, cancellation)) = kummer_sum(m, b, x)
            && cancellation <= SUM_CANCELLATION
        {
            return Some(sum.mul(signed_rising(m, b)));
        }
        if x < -b
            && -b < k(m as f64)
            && let Some(v) = expansion_at_integer(m, b, x).or_else(|| recurrence_in_b(m, b, x))
        {
            return Some(v);
        }
    }
    if let Some(v) = degree_recurrence(m, b, x) {
        return Some(v);
    }
    if m as f64 <= MAX_N {
        return Some(polynomial_sum(m, b, x));
    }
    None
}

/// `(-1)^m (b)_m`.
fn signed_rising<T: Real>(m: usize, b: T) -> Sc<T> {
    let mut p = Sc::new(T::one());
    for j in 0..m {
        // `Sc::new`: next to an integer `b` a factor can be as small as `2^-1074`.
        p = p.mul(Sc::new(-(b + k::<T>(j as f64))));
    }
    p
}

/// Largest `x` and `|b|` of [`degree_recurrence`] for `b < TINY`.
const MAX_ARGUMENT: f64 = 1e150;
/// `x / b` can overflow or lose its low word for a smaller `b`.
const TINY: f64 = f64::from_bits((1023 - 900) << 52); // 2^-900

/// `U(-m, b, x)` by the recurrence in the degree. For `b >= TINY` it is `(-1)^m (b)_m M(-m, b, x)`, `M` by
/// the Laguerre recurrence. That one divides by `b + n`, which can be tiny for a negative `b`; there
/// the recurrence of `U` itself is used, which has no division (DLMF 13.3.7):
/// `U(-n - 1, b, x) = (x - b - 2n) U(-n, b, x) - n (b + n - 1) U(1 - n, b, x)`.
fn degree_recurrence<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    if b >= k(TINY) {
        return Some(laguerre_recurrence(m, b, x)?.mul(signed_rising(m, b)));
    }
    if m > MAX_DEGREE || x > k(MAX_ARGUMENT) || b < k(-MAX_ARGUMENT) {
        return None;
    }
    let one = T::one();
    if m == 0 {
        return Some(Sc::new(one));
    }
    let (mut u0, mut u1, mut e) = (one, x - b, 0i64);
    for n in 1..m {
        let nf = k::<T>(n as f64);
        let u = mul(x - b - (nf + nf), u1) - mul(mul(nf, b + (nf - one)), u0);
        u0 = u1;
        u1 = u;
        if !u1.is_finite() {
            return None;
        }
        rescale(&mut u0, &mut u1, &mut e);
    }
    Some(Sc { m: u1, e }.norm())
}

/// `M(-m, b, x)` for a `b` with `(b)_m != 0` as its finite sum, and the cancellation of the sum
/// (the sum of the absolute terms over the absolute sum).
pub(super) fn kummer_sum<T: Real>(m: usize, b: T, x: T) -> Option<(Sc<T>, f64)> {
    scaled_series(-k::<T>(m as f64), b, x, m)
}

/// The first `terms` terms after the 1 of `M(a, b, x)`, `a > b` or a negative integer `a`, and the
/// cancellation of the sum. The divisors and `x` are scaled: next to an integer `b` a divisor can be
/// as small as `2^-1074`.
fn scaled_series<T: Real>(a: T, b: T, x: T, terms: usize) -> Option<(Sc<T>, f64)> {
    let xs = Sc::new(x);
    let mut term = Sc::new(T::one());
    let mut sum = term;
    let mut abs = term;
    let mut vanished = false;
    for j in 0..terms {
        let jf = k::<T>(j as f64);
        let den = b + jf;
        // For integers `b < a <= 0` the factors that vanish in both cancel, and the terms between them
        // are 0 (the limit in `b` with a fixed `a - b`).
        let num = a + jf;
        let (n, d) = if num == T::zero() {
            vanished = true;
            (Sc::new(T::one()), Sc::new(den))
        } else if den == T::zero() {
            vanished = false;
            (Sc::new(num), Sc::new(T::one()))
        } else {
            (Sc::new(num), Sc::new(den))
        };
        let ratio = div(mul(n.m, xs.m), mul(d.m, jf + T::one()));
        term = Sc {
            m: mul(term.m, ratio),
            e: term.e + n.e + xs.e - d.e,
        }
        .norm();
        if !term.m.is_finite() {
            return None;
        }
        if vanished {
            continue;
        }
        sum = sum.add(term);
        abs = abs.add(Sc {
            m: term.m.abs(),
            e: term.e,
        });
        // The ratios decrease in magnitude once `b + j > 0`; before that a small term can be
        // followed by large ones.
        if den > T::zero()
            && mul(a + jf, x).abs() <= mul(den, jf + T::one()) * k(0.5)
            && ratio_mag(term, abs) <= T::epsilon().approx_f64() / 64.0
        {
            break;
        }
    }
    if sum.m == T::zero() {
        return None;
    }
    Some((sum, ratio_mag(abs, sum)))
}

/// `M(-m, b, x)` for `b < 0`, not an integer in `[-m, 0]`, where the recurrence in the degree is not
/// always stable (#370).
///
/// * the finite sum where its terms do not cancel; for `x > 0` and `b < 1 - m` they have one sign;
/// * `x > 0`: `(-1)^m U(-m, b, x) / (b)_m`, `U` by [`polynomial`];
/// * `x < 0`: the method with the smallest estimate of its error, among the finite sum,
///   `e^x M(b + m, b, -x)` (13.2.39) by its series, and the recurrence in the degree. Where all of them
///   are large, [`kummer_in_parts`]. `None` if that does not apply.
pub(super) fn kummer_polynomial<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    if m > MAX_DEGREE {
        return None;
    }
    let sum = kummer_sum(m, b, x);
    if let Some((s, cancellation)) = sum
        && cancellation <= SUM_CANCELLATION
    {
        return Some(s);
    }
    if x > T::zero() {
        let u = polynomial(m, b, x)?;
        let p = signed_rising(m, b);
        return Some(
            Sc {
                m: div(u.m, p.m),
                e: u.e - p.e,
            }
            .norm(),
        );
    }
    let mut best = sum;
    let mut take = |candidate: Option<(Sc<T>, f64)>| {
        if let Some((_, error)) = candidate
            && best.is_none_or(|(_, e)| error < e)
        {
            best = candidate;
        }
        best.is_some_and(|(_, e)| e <= SUM_CANCELLATION)
    };
    // `e^x` has a relative error of `|x|` units.
    let xf = -x.approx_f64();
    let transformed = (xf < MAX_ARGUMENT)
        .then(|| scaled_series(b + k(m as f64), b, -x, MAX_DEGREE))
        .flatten();
    if !take(transformed.map(|(s, c)| (s.mul(exp_sc(x)), c + xf))) {
        take(laguerre_recurrence_checked(m, b, x));
    }
    // For `b < -m` there is no other method.
    let below = b < -k::<T>(m as f64);
    match best {
        Some((s, error)) if error <= LARGEST_ERROR || (below && error <= 1e4) => Some(s),
        _ => kummer_in_parts(m, b, -x),
    }
}

/// Largest estimate of the error, in units of the last place, accepted by [`kummer_polynomial`].
const LARGEST_ERROR: f64 = 128.0;

/// `M(-m, b, -x)` for `x > 0` and a non-integer `b`, `-m < b < 0`, in two parts that do not cancel
/// except next to a zero (DLMF 13.2.42 with 13.2.39 and 13.2.40):
/// `m! / Γ(1 - b) e^(-x) U(b + m, b, x)`, which is 1 at `x = 0` and decreases, minus
/// `m! / (Γ(1 - b) (b - 1)_(m+1)) x^(1-b) e^(-x) M(m + 1, 2 - b, x)`, which increases.
///
/// The Gamma functions of the first part cancel in the formula of [`wronskian`] for `(m + 1, 2 - b)`:
/// it is `(1 - b) / ((m + 1) [M (1 - (m + b) r) + x / (2 - b) M'])` with `M = M(m + 1, 2 - b, x)`,
/// `M' = M(m + 2, 3 - b, x)` and `r = U(m + 2, 2 - b, x) / U(m + 1, 2 - b, x)`.
fn kummer_in_parts<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    let (one, mt) = (T::one(), k::<T>(m as f64));
    if m as f64 > MAX_MILLER || b <= -mt || is_nonpos_int(b) {
        return None;
    }
    let (a1, b1) = (mt + one, one - b);
    let r = ratio_in_a(a1, b1 + one, x)?;
    let m0 = hyp1f1_positive_sc(a1, b1 + one, x)?;
    let m1 = hyp1f1_positive_sc(a1 + one, b1 + one + one, x)?;
    let bracket = m0.scale(one - mul(mt + b, r)).add(m1.scale(x / (b1 + one)));
    let decreasing = Sc {
        m: div(b1 / a1, bracket.m),
        e: -bracket.e,
    }
    .norm();
    // `1 - b = n + f`, `1 <= f < 2`, `Γ(1 - b) = Γ(f) (f)_n` and `x^(1-b) = x^n x^f`
    let n = (-b).floor().approx_f64() as usize;
    let f = one - (b + k(n as f64));
    let mut c = Sc::new(rgamma(f)).mul(pow_sc(x, f)).mul(exp_sc(-x));
    for i in 0..=m {
        let it = k::<T>(i as f64);
        let mut factor = if i == 0 { one } else { it };
        if i < n {
            factor = factor * x / (f + it);
        }
        let d = Sc::new(b - one + it);
        c = Sc {
            m: div(mul(c.m, factor), d.m),
            e: c.e - d.e,
        }
        .norm();
    }
    let increasing = m0.mul(c);
    let v = decreasing.add(Sc {
        m: -increasing.m,
        e: increasing.e,
    });
    v.m.is_finite().then_some(v)
}

/// `U(-m, b, x)` for a non-integer `b < 0`, `0 < x < -b < m`, by the recurrence in `b` (DLMF 13.3.8),
/// `(m + b' - 1) U(-m, b' - 1, x) = (b' - 1 + x) U(-m, b', x) - x U(-m, b' + 1, x)`,
/// run downwards from `b' = b + n` in `[1/2, 3/2)`, where [`degree_recurrence`] is stable.
///
/// Both solutions oscillate for `x` between the turning points `x1 < x2` of Kummer's equation,
/// `x1 x2 = b' (b' - 2)` and `x1 + x2 = 2 (2m + b')`. Below `x1`, `U` is the dominant one towards
/// smaller `b'`, and `x` stays below `x2` for every `b'` passed. All the divisors are above 1.
fn recurrence_in_b<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    let n = (k::<T>(1.5) - b).floor().approx_f64() as usize;
    let start = b + k::<T>(n as f64);
    let (mut u0, mut u1, mut e) = common(
        degree_recurrence(m, start, x)?,
        degree_recurrence(m, start + one, x)?,
    );
    for j in (0..n).rev() {
        let next = b + k::<T>(j as f64); // b' - 1
        let u = div(mul(next + x, u0) - mul(x, u1), next + k::<T>(m as f64));
        u1 = u0;
        u0 = u;
        if !u0.is_finite() {
            return None;
        }
        rescale(&mut u0, &mut u1, &mut e);
    }
    Some(Sc { m: u0, e }.norm())
}

/// Largest distance of `b` from an integer for [`expansion_at_integer`].
const NEAR: f64 = 1.0 / 256.0;

/// `U(-m, b, x)` for `b = -n + d` with an integer `0 <= n < m`, `|d| <= NEAR` and `0 < x < -b`, as its
/// Taylor series in `d`. `None` elsewhere, or where the series does not converge.
///
/// At `d = 0`, `U` is the solution of the recurrence in `b` that the other one outgrows, so near it
/// [`recurrence_in_b`] loses up to `1 / |d|`. Here the value at `d = 0` comes from the reduction to
/// a positive `2 - b` ([`polynomial`]); the higher coefficients contain the other solution, and the
/// recurrences in the degree and in `b`, applied to the series, give them without that loss.
fn expansion_at_integer<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    let near = (k::<T>(0.5) - b).floor();
    let d = b + near;
    if near >= k(m as f64) || d.abs() > k(NEAR) || m > MAX_DEGREE {
        return None;
    }
    let n = near.approx_f64() as usize;
    let at_integer = polynomial(m, -near, x)?;
    if d == T::zero() {
        return Some(at_integer);
    }
    // The coefficients grow by less than about 16 from one to the next.
    let bits = -T::epsilon().approx_f64().log2();
    let gain = -Sc::new(d).e as f64 - 5.0;
    let len = (bits / gain).ceil() as usize + 3;
    let (mut u0, e0) = degree_series(m, 1.0, x, len);
    let (mut u1, e1) = degree_series(m, 2.0, x, len);
    for v in &mut u1 {
        *v = ldexp(*v, (e1 - e0).clamp(-2000, 2000) as i32);
    }
    let mut e = e0;
    for j in (0..=n).rev() {
        // From `b'` and `b' + 1` to `b' - 1`, with `b' - 1 = j - n`.
        let i = n - j;
        let next = -k::<T>(i as f64);
        let den = k::<T>((m - i) as f64);
        let mut u = Vec::with_capacity(len);
        for s in 0..len {
            let mut v = mul(next + x, u0[s]) - mul(x, u1[s]);
            if s > 0 {
                v = v + u0[s - 1] - u[s - 1];
            }
            u.push(v / den);
        }
        u1 = u0;
        u0 = u;
        rescale_series(&mut u0, &mut u1, &mut e);
    }
    let mut sum = T::zero();
    for &c in u0[1..].iter().rev() {
        sum = mul(sum, d) + c;
    }
    let last = u0[len - 1].abs().approx_f64() * d.abs().approx_f64().powi(len as i32 - 2);
    if !sum.is_finite() || last > T::epsilon().approx_f64() * sum.abs().approx_f64() {
        return None;
    }
    Some(at_integer.add(Sc { m: sum, e }.norm().mul(Sc::new(d))))
}

/// The first `len` Taylor coefficients of `U(-m, b0 + d, x)` in `d`, as numbers times `2^e`, by the
/// recurrence of [`degree_recurrence`] without division.
fn degree_series<T: Real>(m: usize, b0: f64, x: T, len: usize) -> (Vec<T>, i64) {
    let mut u0 = vec![T::zero(); len];
    let mut u1 = u0.clone();
    u1[0] = T::one();
    let mut e = 0;
    for n in 0..m {
        let nf = k::<T>(n as f64);
        let slope = x - k(b0 + 2.0 * n as f64);
        let back = nf * k(b0 + n as f64 - 1.0);
        let mut u = Vec::with_capacity(len);
        for s in 0..len {
            let mut v = mul(slope, u1[s]) - mul(back, u0[s]);
            if s > 0 {
                v = v - u1[s - 1] - mul(nf, u0[s - 1]);
            }
            u.push(v);
        }
        u0 = u1;
        u1 = u;
        rescale_series(&mut u0, &mut u1, &mut e);
    }
    (u1, e)
}

/// [`rescale`] for two series with one exponent.
fn rescale_series<T: Real>(f0: &mut [T], f1: &mut [T], e: &mut i64) {
    let h = f0
        .iter()
        .chain(f1.iter())
        .fold(0.0, |h: f64, v| h.max(v.approx_f64().abs()));
    if h > 1e100 || (h < 1e-100 && h > 0.0) {
        let ex = h.log2().floor() as i32;
        for v in f0.iter_mut().chain(f1.iter_mut()) {
            *v = ldexp(*v, -ex);
        }
        *e += i64::from(ex);
    }
}

/// `x^n` as a scaled number, by repeated squaring on the mantissa.
fn pow_int<T: Real>(x: T, n: usize) -> Sc<T> {
    let mut result = Sc::new(T::one());
    let mut base = Sc::new(x);
    let mut e = n;
    while e > 0 {
        if e & 1 == 1 {
            result = result.mul(base);
        }
        base = base.mul(base);
        e >>= 1;
    }
    result
}

/// The asymptotic series `x^(-a) Σ (a)_s (a-b+1)_s / (s! (-x)^s)`, if it converges to `epsilon`.
fn large_x<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let eps = T::epsilon();
    let one = T::one();
    let mut t = one;
    let mut sum = one;
    let mut prev = T::infinity();
    let a2 = a - b + one;
    for s in 0..2000usize {
        let sf = k::<T>(s as f64);
        let num = (a + sf) * (a2 + sf);
        if num == T::zero() {
            return Some(pow_sc(x, -a).scale(sum));
        }
        t = -(t * num) / ((sf + one) * x);
        let at = t.abs();
        if !t.is_finite() || (at >= prev && s > 2) {
            return None;
        }
        // Small only if the terms after it stay smaller: a tiny `a` makes the first term tiny while
        // later ones grow (`U(1e-20, 150.5, 40)` stopped at `1` for `3.1e17`, and `U(1e-20, 600.5,
        // 350)` at `1` for `1.4e11` although the next term was smaller; reviews of PR #115).
        if at <= eps * k(1.0 / 8.0) * sum.abs() {
            let (worst, crossed) = ratio_ahead(a.approx_f64(), a2.approx_f64(), x.approx_f64(), s);
            // Past a negative factor the terms ahead are bounded by the geometric tail; where both
            // factors are already non-negative the error is that of the first neglected term, as
            // before (the geometric bound is far too large next to the optimal truncation).
            let tail = if crossed {
                at.approx_f64() * worst / (1.0 - worst)
            } else {
                0.0
            };
            if worst < 1.0 && tail <= (eps * k(1.0 / 8.0) * sum.abs()).approx_f64() {
                return Some(pow_sc(x, -a).scale(sum + t));
            }
        }
        sum = sum + t;
        prev = at;
    }
    None
}

/// The largest ratio `|(a + j)(a2 + j)| / ((j + 1) x)` of consecutive terms of [`large_x`] after its
/// term `s + 1` (`j > s`), up to the first `j` where both factors are non-negative. From there the
/// ratio, `(j + a)(j + a2) / ((j + 1) x)`, has at most one minimum, so the terms keep decreasing until
/// the expansion diverges. While a factor is negative the ratio can rise above 1 after a smaller
/// one (`a2 + j` stays above `x` in magnitude for `b - x` steps). Past 4096 steps the remaining
/// ratios are bounded by `max(1, |a|, |a2|) N / x`, with `N` the largest negative factor's magnitude.
/// The flag: whether a factor was negative at some `j` scanned.
fn ratio_ahead(a: f64, a2: f64, x: f64, s: usize) -> (f64, bool) {
    let mut worst = 0.0_f64;
    let mut j = s as f64 + 1.0;
    for n in 0..4096 {
        worst = worst.max(((a + j) * (a2 + j)).abs() / ((j + 1.0) * x));
        if a + j >= 0.0 && a2 + j >= 0.0 {
            return (worst, n > 0);
        }
        if worst >= 1.0 {
            return (worst, true);
        }
        j += 1.0;
    }
    let negative = (-(a + j)).max(-(a2 + j)).max(0.0);
    (
        worst.max(1.0_f64.max(a.abs()).max(a2.abs()) * negative / x),
        true,
    )
}

/// `p + q` and its rounding error (Knuth's TwoSum; for double-double numbers an estimate of it).
fn sum_with_error<T: Real>(p: T, q: T) -> (T, T) {
    let s = p + q;
    let v = s - p;
    (s, (p - (s - v)) + (q - v))
}

/// 13.2.42 for a non-integer `b`: the value and its loss (zero for a value below the range).
/// [`positive`] tests it against two limits and sums the series once.
///
/// The loss is the cancellation `(|t1| + |t2|) / |t1 + t2|` times the factor `1 + r / (eps |b - n|)`
/// for the rounding error `r` of `1 - b` and `2 - b`: each term has a pole at the integer `n`, so `r`
/// changes it by `r / |b - n|`, and the terms no longer cancel as they should, which their sum does
/// not show (#352). In the same way `1/Γ(a - b + 1)` in `t1` magnifies the rounding of `a - b + 1` by
/// its inverse distance from a non-positive integer. Where the shifts are exact the cancellation is
/// the whole loss. `None` where the rounding of `1 - b` or `2 - b` is as large as the distance.
fn non_integer_b<T: Real>(a: T, b: T, x: T) -> Option<(Sc<T>, f64)> {
    let one = T::one();
    let two = T::from_dd(2.0, 0.0);
    let distance = (b - (b + k(0.5)).floor()).abs();
    let rounding = sum_with_error(one, -b)
        .1
        .abs()
        .max(sum_with_error(two, -b).1.abs());
    if rounding >= distance * k(0.5) {
        return None;
    }
    let shifts = 1.0 + (rounding / distance).approx_f64() / T::epsilon().approx_f64();
    let (a_b, r1) = sum_with_error(a, -b);
    let (a2, r2) = sum_with_error(a_b, one);
    let r2 = (r1 + r2).abs();
    let s1 = hyp1f1_positive_sc(a, b, x)?;
    let s2 = hyp1f1_positive_sc(a2, two - b, x)?;
    let t1 = gamma_quotient(&[one - b], &[a2]).mul(s1);
    let t2 = gamma_quotient(&[b - one], &[a])
        .mul(pow_sc(x, one - b))
        .mul(s2);
    let total = t1.add(t2);
    if below_range(t1, t2) {
        return Some((Sc::zero(), 0.0));
    }
    let zero_of_t1 = if a2 < k(0.5) && r2 > T::zero() {
        let distance = (a2 - (a2 + k(0.5)).floor()).abs();
        // The larger part stands for `t1`, which is itself lost where `a2` was rounded to the integer.
        (r2 / distance).approx_f64() / T::epsilon().approx_f64()
    } else {
        0.0
    };
    Some((total, loss(t1, t2, total) * (shifts + zero_of_t1)))
}

/// 13.2.9 for `b = n + 1`, `n >= 0` an integer, `a` not a non-positive integer.
fn integer_b<T: Real>(a: T, n: usize, x: T, max_loss: f64) -> Option<Sc<T>> {
    if n as f64 > MAX_N {
        return None;
    }
    let one = T::one();
    let eps = T::epsilon();
    let nn = k::<T>(n as f64);
    // Σ_k (a)_k / ((n+1)_k k!) x^k [ln x + ψ(a+k) - ψ(1+k) - ψ(n+k+1)]
    let lx = ln(x);
    let mut psi_a = digamma(a);
    let mut psi_k = -c::<T>(EULER_GAMMA); // ψ(1)
    let mut psi_nk = -c::<T>(EULER_GAMMA);
    for j in 1..=n {
        psi_nk = psi_nk + k::<T>(j as f64).recip(); // ψ(n+1)
    }
    let mut u = one;
    let mut sum = T::zero();
    let mut abs_sum = T::zero();
    let past = (-a).approx_f64().max(0.0) + 2.0;
    let mut converged = false;
    for j in 0..MAX_TERMS {
        let jf = k::<T>(j as f64);
        let term = u * (lx + psi_a - psi_k - psi_nk);
        sum = sum + term;
        abs_sum = abs_sum + term.abs();
        if !sum.is_finite() {
            return None;
        }
        let ratio = (a + jf) * x / ((nn + jf + one) * (jf + one));
        if (j as f64) > past
            && ratio.abs() <= k(0.6)
            && u.abs() * (one + (lx + psi_a - psi_k - psi_nk).abs())
                <= eps * k(1.0 / 256.0) * abs_sum
        {
            converged = true;
            break;
        }
        u = u * ratio;
        psi_a = psi_a + (a + jf).recip();
        psi_k = psi_k + (jf + one).recip();
        psi_nk = psi_nk + (nn + jf + one).recip();
    }
    if !converged {
        return None;
    }
    // The factorials, `1/Γ(a - n)` and the coefficients below are scaled: `n!` overflows from
    // `n = 171` (`b` up to 201 here), which made `first` NaN (review of PR #115).
    let mut nfact = Sc::new(one);
    for j in 1..=n {
        nfact = nfact.scale(k::<T>(j as f64));
    }
    let inv_nfact = Sc {
        m: one / nfact.m,
        e: -nfact.e,
    }
    .norm();
    let sign = if (n + 1).is_multiple_of(2) { one } else { -one };
    // 1/Γ(a - n) = Π_{j=1..n} (a - j) / Γ(a): `a - n` would round a small `a` away.
    let rg = if a.abs() < one {
        let mut r = Sc::new(rgamma(a));
        for j in 1..=n {
            r = r.scale(a - k::<T>(j as f64));
        }
        r
    } else {
        rgamma_sc(a - nn)
    };
    let first = rg.mul(inv_nfact).scale(mul(sign, sum));
    // Σ_{k=1}^n (k-1)! (1-a+k)_(n-k) / (n-k)! x^(-k), times 1/Γ(a)
    let mut second = Sc::zero();
    let xinv = div(one, x);
    for kk in 1..=n {
        let mut ck = Sc::new(one);
        for j in 1..kk {
            ck = ck.scale(k::<T>(j as f64)); // (k-1)!
        }
        for j in kk..n {
            ck = ck.scale(one - a + k::<T>(j as f64));
        }
        for j in 1..=(n - kk) {
            ck = ck.scale(k::<T>(j as f64).recip());
        }
        second = second.add(ck.mul(pow_int(xinv, kk)));
    }
    // `1/Γ(a)` scaled: for `a > 171.6` it is subnormal, and its few bits were the result's
    // (`U(0.5, -175, 1e-4)` through `a = 176.5`: `9e-6` relative, in both types).
    let second = second.mul(rgamma_sc(a));
    let total = first.add(second);
    if below_range(first, second) {
        return Some(Sc::zero());
    }
    // The loss: the log series' own cancellation and the two parts. A NaN anywhere fails both
    // tests (a NaN compares false, which accepted a NaN total).
    let own = (abs_sum / sum.abs()).approx_f64().abs() * ratio_mag(first, total);
    let parts = loss(first, second, total);
    if total.m.is_nan() || parts.is_nan() || parts > max_loss || own.is_nan() || own > max_loss {
        return None;
    }
    Some(total)
}

/// Largest cancellation accepted in the last step of [`ratio_in_a`].
const MAX_LAST_CANCELLATION: f64 = 64.0;
/// Largest [`miller_start`] for which [`wronskian`] is tried before the series at the origin (it is
/// tried after them up to [`MAX_MILLER`]).
const CHEAP_MILLER: f64 = 4096.0;
/// `x` below which [`ode_down`] is not tried (it returns `None` there).
const ODE_FROM: f64 = 1e-3;
/// The loss of the series at the origin accepted where no other algorithm applies (`2^26`: half of the
/// bits of `f64`; what is left there is the xsf kernel, which returns NaN or a wrong value).
const LAST_LOSS: f64 = 67_108_864.0;
/// Distance of `b` from the nearest integer below which [`near_integer_b`] is tried before the two
/// series of 13.2.42 ([`non_integer_b`]), up to the `|b|` [`NEAR_INTEGER_MAX_B`].
const NEAR_INTEGER: f64 = 0.1;
const NEAR_INTEGER_MAX_B: f64 = 100.0;
/// Longest backward recurrence of [`wronskian`].
const MAX_MILLER: f64 = 8_192.0;

/// Whether [`ratio_in_a`] converges to `U(a + 1, b, x) / U(a, b, x)`: the backward recurrence follows
/// the solution that dominates downwards, which is `U` unless the two roots of the characteristic
/// equation of 13.3.7, `t^2 + (b - 2a' - x) t + a' (a' - b + 1) = 0`, change roles between `a' = a`
/// and infinity. They do where their product `a' (a' - b + 1)` is negative and their sum vanishes,
/// at `a' = (b - x) / 2` inside `(min(0, b - 1), max(0, b - 1))`. There the recurrence converges,
/// stably, to another solution (`hyperu(0.65, 84.7, 0.0256)`: wrong by 100%). Checked against mpmath
/// on 800 random representations: every one this accepts was right.
fn miller_valid(a: f64, b: f64, x: f64) -> bool {
    let p = (b - x) / 2.0;
    a >= p || !(p > b.min(1.0) - 1.0 && p < b.max(1.0) - 1.0)
}

/// Starting index of [`ratio_in_a`] for the precision of `T`: past `-a`, and far enough that the other
/// solutions have outgrown `U` by `e^4 / epsilon` (their ratio to `U` grows like `e^(4 sqrt(a x))`).
fn miller_start<T: Real>(a: f64, x: f64) -> f64 {
    let margin = 1.0 - T::epsilon().approx_f64().ln() / 4.0;
    let ap = a.max(0.0);
    let top = ((ap * x).sqrt() + margin).powi(2) / x;
    64.0 + (-a).max(0.0) + (top - ap).max(0.0)
}

/// `U(a + 1, b, x) / U(a, b, x)` by the recurrence in `a` (DLMF 13.3.7,
/// `U(a - 1) + (b - 2a - x) U(a) + a (a - b + 1) U(a + 1) = 0`) run backwards from `a + N`
/// (Miller's algorithm): `U` is its minimal solution as `a` grows (it decays like
/// `e^(-2 sqrt(a x))`, the other solutions grow like `M`), so the ratio converges as `N` grows.
/// `N` starts at [`miller_start`] and is doubled until the ratio repeats to `8 eps` (once, twice
/// for a start below [`CHEAP_MILLER`]); a difference up to `1e6 eps` is the rounding noise of the
/// recurrence and accepted. Valid where [`miller_valid`] holds.
fn ratio_in_a<T: Real>(a: T, b: T, x: T) -> Option<T> {
    let one = T::one();
    let run = |n_top: usize| -> Option<T> {
        let (mut u1, mut u0) = (T::zero(), one);
        for n in (1..=n_top).rev() {
            let an = a + k::<T>(n as f64);
            let (t0, t1) = (mul(b - an - an - x, u0), mul(an * (an - b + one), u1));
            let um = -(t0 + t1);
            // The last step gives `U(a)` itself: where it cancels (`U(a) ~ 1` for a tiny `a`, while
            // `U(a + 1)` is large) its rounding error is that cancellation, which the Miller
            // normalisation does not remove.
            if n == 1 && (t0.abs() + t1.abs()) > k::<T>(MAX_LAST_CANCELLATION) * um.abs() {
                return None;
            }
            u1 = u0;
            u0 = um;
            let h = u0.approx_f64().abs();
            if !h.is_finite() || h == 0.0 {
                return None;
            }
            if !(1e-150..=1e150).contains(&h) {
                let ex = h.log2().floor() as i32;
                u0 = ldexp(u0, -ex);
                u1 = ldexp(u1, -ex);
            }
        }
        Some(u1 / u0)
    };
    let n0 = miller_start::<T>(a.approx_f64(), x.approx_f64());
    if n0.is_nan() || n0 > MAX_MILLER {
        return None;
    }
    let mut n = n0 as usize;
    let mut prev = run(n)?;
    let eps = T::epsilon().approx_f64();
    let mut diff = f64::INFINITY;
    // The start has the margin of [`miller_start`]: one doubling checks it, a second one is
    // allowed for a cheap start.
    let doublings = if n0 <= CHEAP_MILLER { 2 } else { 1 };
    for _ in 0..doublings {
        n *= 2;
        let cur = run(n)?;
        diff = ((cur - prev) / cur).abs().approx_f64();
        prev = cur;
        if diff <= 8.0 * eps {
            return Some(cur);
        }
    }
    (diff <= 1e6 * eps).then_some(prev)
}

/// `U(a, b, x)` for `x > 0`, `b` and `a` not non-positive integers, from the Wronskian
/// `W{M(a, b, x), U(a, b, x)} = -Γ(b) / Γ(a) x^(-b) e^x` (DLMF 13.2.34). With `M' = (a/b) M(a+1, b+1)`
/// (13.3.15), `U' = (a/x) [(a - b + 1) U(a + 1, b) - U(a, b)]` (from 13.3.7, 13.3.10 and
/// `U' = U(a, b) - U(a, b + 1)`) and `r = U(a + 1, b) / U(a, b)` ([`ratio_in_a`]):
/// `U = -Γ(b) x^(-b) e^x / (Γ(a + 1) [M ((a - b + 1) r - 1) / x - M(a + 1, b + 1) / b])`. The two terms
/// of the bracket have one sign for `a > 0` (no cancellation); elsewhere the cancellation is
/// checked. Work `O(|a| + 1/x)`.
fn wronskian<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    let r = ratio_in_a(a, b, x)?;
    let m = hyp1f1_positive_sc(a, b, x)?;
    let m1 = hyp1f1_positive_sc(a + one, b + one, x)?;
    let p1 = m.scale(((a - b + one) * r - one) / x);
    let p2 = m1.scale(-(one / b));
    let br = p1.add(p2);
    if loss(p1, p2, br) > 1e3 || br.m == T::zero() || !br.m.is_finite() {
        return None;
    }
    let num = gamma_quotient(&[b], &[a + one])
        .mul(pow_sc(x, -b))
        .mul(exp_sc(x));
    Some(
        num.mul(
            Sc {
                m: -(one / br.m),
                e: -br.e,
            }
            .norm(),
        ),
    )
}

/// `U(a, b, x)` for `x > 0`, finite `a` and `b`; `None` outside the double-double algorithms.
fn positive<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    // Polynomials.
    if is_nonpos_int(a) && -a.approx_f64() <= MAX_TERMS as f64 {
        return polynomial((-a).approx_f64() as usize, b, x);
    }
    let a2 = a - b + one;
    if is_nonpos_int(a2) && exact_difference(a, b) && -a2.approx_f64() <= MAX_TERMS as f64 {
        // 13.2.40: U(a, b, x) = x^(1-b) U(a - b + 1, 2 - b, x)
        let p = polynomial((-a2).approx_f64() as usize, T::from_dd(2.0, 0.0) - b, x)?;
        return Some(p.mul(pow_sc(x, one - b)));
    }
    if x >= k(40.0)
        && let Some(v) = large_x(a, b, x)
    {
        return Some(v);
    }
    // The representation of [`wronskian`]: `(a, b)` or, by U(a, b, x) = x^(1-b) U(a - b + 1, 2 - b, x)
    // (DLMF 13.2.40), `(a - b + 1, 2 - b)`; the one where [`ratio_in_a`] applies, and the cheaper.
    let two = T::from_dd(2.0, 0.0);
    let usable = |p: T, q: T| {
        !is_nonpos_int(q) && miller_valid(p.approx_f64(), q.approx_f64(), x.approx_f64())
    };
    let start = |p: T| miller_start::<T>(p.approx_f64(), x.approx_f64());
    let rep = match (usable(a, b), usable(a2, two - b)) {
        (true, true) => Some(start(a) > start(a2)),
        (true, false) => Some(false),
        (false, true) => Some(true),
        (false, false) => None,
    };
    let (wa, wb) = if rep == Some(true) {
        (a2, two - b)
    } else {
        (a, b)
    };
    let by_wronskian = || {
        let transformed = rep?;
        let u = wronskian(wa, wb, x)?;
        Some(if transformed {
            u.mul(pow_sc(x, one - b))
        } else {
            u
        })
    };
    // Below 1 the series at the origin come first: they are short there, and [`ratio_in_a`] accepts a
    // rounding noise of up to `1e6 eps`.
    let cheap = x >= one && start(wa) <= CHEAP_MILLER;
    if cheap && let Some(w) = by_wronskian() {
        return Some(w);
    }
    // The expansion at the origin where its parts do not cancel (loss below [`MAX_LOSS`]).
    // For tiny |a| the differential equation cannot be used (its starting value is U = 1 up to
    // O(a), which the growth x^(1-b) towards the origin amplifies), but the origin series has a
    // well-conditioned sum: accept a larger cancellation, whose size is exactly the error factor.
    let base_loss = max_loss::<T>();
    let max_loss = if a.abs().approx_f64() < 1e-3 {
        TINY_A_LOSS
    } else {
        base_loss
    };
    let within = |s: Option<(Sc<T>, f64)>, lim: f64| s.and_then(|(u, l)| (l <= lim).then_some(u));
    let series = if b == b.floor() {
        // b = n + 1 with n >= 0, or b <= 0 by x^(1-b) U(a - b + 1, 2 - b, x).
        if b >= one {
            integer_b(a, (b - one).approx_f64() as usize, x, max_loss)
        } else {
            let n = (one - b).approx_f64();
            integer_b(a - b + one, n as usize, x, max_loss).map(|u| u.mul(pow_sc(x, one - b)))
        }
    } else {
        None
    };
    if series.is_some() {
        return series;
    }
    // The two series of 13.2.42, and the same with their common pole removed: the first of them within
    // the limit, else the better one, kept for the comparison below. Next to an integer the second
    // form goes first, as the plain series lose the inverse of the distance there; not for a large
    // `|b|`, where its products of `|b|` factors collect more rounding.
    let nearest = (b + k(0.5)).floor();
    let removed_first =
        (b - nearest).abs() < k(NEAR_INTEGER) && nearest.abs() <= k(NEAR_INTEGER_MAX_B);
    let mut origin: Option<(Sc<T>, f64)> = None;
    for removed in [removed_first, !removed_first] {
        let candidate = if removed {
            near_integer(a, b, x)
        } else if b == b.floor() {
            None
        } else {
            non_integer_b(a, b, x)
        };
        if let Some((u, l)) = candidate
            && u.m.is_finite()
            && !l.is_nan()
            && origin.is_none_or(|(_, l0)| l < l0)
        {
            origin = candidate;
        }
        if within(origin, base_loss).is_some() {
            break;
        }
    }
    let series = within(origin, max_loss);
    if series.is_some() {
        return series;
    }
    if !cheap && let Some(w) = by_wronskian() {
        return Some(w);
    }
    if max_loss > base_loss {
        return None;
    }
    // ... else the differential equation, integrated from the asymptotic expansion; where it does
    // not apply either, the series with its cancellation (at most [`LAST_LOSS`]) as its error factor.
    // The candidates with an error estimate (log2 of the amplification of rounding errors): the
    // integration of the equation and the recurrence in `a`, also in the representation
    // `x^(1-b) U(a - b + 1, 2 - b, x)` (DLMF 13.2.40); the one with the smallest estimate, if it is
    // within [`checked_loss`] ([`ode_down`] alone where its estimate is below [`ODE_PREFERRED`]).
    let transformed = || {
        if exact_difference(a, b) && !is_nonpos_int(two - b) {
            recurrence_down(a2, two - b, x).map(|(u, l)| (u.mul(pow_sc(x, one - b)), l))
        } else {
            None
        }
    };
    let ode = ode_down(a, b, x);
    let best = if ode.is_some_and(|(u, l)| u.m.is_finite() && l <= ODE_PREFERRED) {
        ode
    } else {
        // The series at the origin takes part too. Its loss counts the cancellation only: the Gamma
        // functions of size `m` in it carry about `m ln m` units each, which the other estimates
        // contain (measured: 140 units for 236 at `m = 62`, 440 for 540 at `m = 114`).
        let size = [a, a2, b]
            .iter()
            .map(|v| v.abs().approx_f64())
            .fold(1.0, f64::max);
        let series = origin.map(|(u, l)| (u, (l * (1.0 + size * size.ln())).log2()));
        [series, ode, recurrence_down(a, b, x), transformed()]
            .into_iter()
            .flatten()
            .filter(|(u, _)| u.m.is_finite())
            .min_by(|p, q| p.1.total_cmp(&q.1))
    };
    best.and_then(|(u, l)| (l <= checked_loss::<T>()).then_some(u))
        .or_else(|| within(origin, LAST_LOSS))
}

/// [`near_integer_b`] for any `b`: with the nearest integer `r` and `d = b - r` (exact), `b = 1 + n + d`
/// for `r >= 1`; for `r <= 0` it is `2 - b = 1 + n - d`, `n = 1 - r`, in `x^(1-b) U(a - b + 1, 2 - b, x)`
/// (DLMF 13.2.40), with `d` taken from `b` because `2 - b` rounds it.
fn near_integer<T: Real>(a: T, b: T, x: T) -> Option<(Sc<T>, f64)> {
    let one = T::one();
    let r = (b + k(0.5)).floor();
    let d = b - r;
    let a2 = a - b + one;
    if r >= one {
        near_integer_b(a, (r - one).approx_f64() as usize, d, a2, x, false)
    } else {
        near_integer_b(a2, (one - r).approx_f64() as usize, -d, a, x, true)
    }
}

/// Starting points `x0` of [`ode_down`]: the asymptotic expansion reaches `epsilon` there for moderate
/// `a`, `a - b + 1`.
const ODE_STARTS: [f64; 7] = [80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 5120.0];

/// `1/Γ(a)` as a scaled number: `rgamma` while its value is a normal number, above by
/// `1/Γ(a) = 1/Γ(a - j) / ((a - 1) ... (a - j))` from `a - j <= 160` (`j/2` units of rounding,
/// where `exp(-lnΓ(a))` of [`gamma_quotient`] loses `lnΓ(a)` units: `7e2` at `a = 176.5`), and by
/// [`gamma_quotient`] past `a = 1000`.
pub(super) fn rgamma_sc<T: Real>(a: T) -> Sc<T> {
    let limit = k::<T>(160.0);
    if a <= limit {
        return Sc::new(rgamma(a));
    }
    if a > k(1000.0) {
        return gamma_quotient(&[], &[a]);
    }
    let j = (a - limit).approx_f64().ceil() as usize;
    let mut r = Sc::new(rgamma(a - k::<T>(j as f64)));
    for i in 1..=j {
        r = r.scale((a - k::<T>(i as f64)).recip());
    }
    r
}

/// One Taylor step of Kummer's equation `x u'' + (b - x) u' - a u = 0` from `xc` to `xc + h`
/// (`|h| <= xc / 2`) for the values `(u, u')` at `xc`: the value and derivative at `xc + h` and the
/// cancellation of the value's sum (sum of absolute terms over the value). `None` where the series
/// does not converge within [`ODE_TERMS`] terms or overflows.
///
/// The series is summed in the scaled coefficients `d_j = c_j xc^j`, so that the powers are `r^j`,
/// `r = h / xc`, `|r| <= 1/2`, and cannot overflow: `d_0 = u`, `d_1 = xc u'`,
/// `d_(j+2) = [(xc - b - j)(j + 1) d_(j+1) + (j + a) xc d_j] / ((j + 2)(j + 1))` (DLMF 13.2.1).
fn taylor_step<T: Real>(a: T, b: T, xc: T, h: T, u: T, du: T) -> Option<(T, T, f64)> {
    let one = T::one();
    let r = div(h, xc);
    let mut d0 = u;
    let mut d1 = mul(xc, du);
    let mut rp = one; // r^j
    let mut val = u;
    let mut dval = T::zero();
    let mut abs = u.abs();
    let mut small = 0;
    let tol = T::epsilon() * k(1.0 / 64.0);
    for j in 0..ODE_TERMS {
        let jf = k::<T>(j as f64);
        let d2 = div(
            mul(mul(xc - b - jf, jf + one), d1) + mul(mul(jf + a, xc), d0),
            mul(jf + k(2.0), jf + one),
        );
        let rold = rp;
        rp = mul(rp, r); // r^(j+1)
        let t1 = mul(d1, rp); // d_(j+1) r^(j+1)
        val = val + t1;
        abs = abs + t1.abs();
        dval = dval + mul(mul(jf + one, d1), rold);
        d0 = d1;
        d1 = d2;
        if !val.is_finite() {
            return None;
        }
        // Ended on two consecutive terms below `tol` of the value and of the derivative (in
        // value units, `r u'`; its term is `(j + 1) t1`): a single small term can be followed by
        // a large one (#143: `hyperu(-35.94, 0.00227, 0.2201)` in `f64` stopped on one, 14
        // times beyond the a priori bound).
        let scale = val.abs().max(mul(dval, r).abs());
        if mul(jf + one, t1).abs() <= tol * scale {
            small += 1;
            if small >= 2 && j > 4 {
                if !dval.is_finite() {
                    return None;
                }
                // u' = sum (j+1) c_(j+1) h^j = sum (j+1) d_(j+1) r^j / xc
                let rho = (abs / val.abs()).approx_f64();
                return Some((val, div(dval, xc), rho));
            }
        } else {
            small = 0;
        }
    }
    None
}

/// `U(a, b, x)` by integrating Kummer's equation `x u'' + (b - x) u' - a u = 0` from the
/// asymptotic expansion (DLMF 13.7.3, `U` and `U' = -a U(a+1, b+1, x)`) at `x0 > x` down to `x`,
/// in Taylor steps ([`taylor_step`]) of at most `x_c / 2` (the singularity is at `0`) and
/// [`ODE_STEP`].
///
/// Where `x` is large against `|a|` the solution `U` dominates the other solution
/// `e^x x^(a-b) ...` towards smaller `x`, so the integration is stable, unlike the series at the
/// origin, which loses `e^x`. For a negative `a` below `x / 4` or so the solutions oscillate and `U`
/// is no longer dominant (#155: `hyperu(-132.88, 0.2534, 0.5119)` in `f64` was wrong by `1.8e-4`,
/// `1.5e5` times the a priori bound). So the error is estimated, as in `hyp2f1`'s `ode`: an error
/// `rho_k eps (|U(x_k)|, |U'(x_k)|)` made at the point `x_k` (`rho_k` the cancellation of the step's
/// Taylor sum) reaches the result as `|r_k| . (|U(x_k)|, |U'(x_k)|)`, where `r_k` is the first row
/// of the transfer matrix from `x_k` to `x`. It is the product of the steps' own matrices (the
/// solutions with `(1, 0)` and `(0, 1)` at the start of each step, two more Taylor sums per step),
/// carried backwards from `r = (1, 0)` at `x`; one long-range basis would turn parallel to `U`
/// where `U` dominates and overstate the transfer by its growth. The start values (the asymptotic
/// expansion, relative error `eps`) reach the result through `r_0`. The result is returned with
/// the log2 of the sum over the steps and the start, relative to `|U(x)|` (in units of `eps`); the
/// caller compares it with [`checked_loss`].
fn ode_down<T: Real>(a: T, b: T, x: T) -> Option<(Sc<T>, f64)> {
    let one = T::one();
    let xf = x.approx_f64();
    if xf < ODE_FROM {
        return None;
    }
    let mut start = None;
    for &x0 in &ODE_STARTS {
        if x0 <= xf {
            continue;
        }
        let x0t = k::<T>(x0);
        if let (Some(u), Some(u1)) = (large_x(a, b, x0t), large_x(a + one, b + one, x0t)) {
            start = Some((x0t, u, u1));
            break;
        }
    }
    let (mut xc, u0, u1) = start?;
    // u = u0.m, u' = -a U(a+1, b+1) in units of 2^u0.e.
    let mut s = u0.e;
    let mut u = u0.m;
    let ratio = Sc::new(-a).mul(u1);
    let mut du = ldexp(ratio.m, (ratio.e - s).clamp(-3000, 3000) as i32);
    // log2 |U(x0)|, |U'(x0)|.
    let lg = |m: T, e: i64| m.approx_f64().abs().log2() + e as f64;
    let (lu0, ldu0) = (lg(u, s), lg(du, s));
    // Per point x_k after a step: the step's matrix (the values at x_k of the solutions with
    // (1, 0) and (0, 1) at x_(k-1); rows u, u'), scaled by 2^-em, and log2 rho_k, |U|, |U'|.
    let mut path: Vec<([f64; 4], i32, f64, f64, f64)> = Vec::new();
    let mut steps = 0;
    while xc > x {
        steps += 1;
        if steps > 4000 {
            return None;
        }
        // Step at most xc/2 (convergence of the Taylor series) and at most ODE_STEP: the round-off of
        // the starting values excites the other solution, which the step multiplies by up to
        // e^|h| before the next steps damp it again.
        let h_max = (xc * k(0.5)).min(k(ODE_STEP));
        let xn = if xc - x <= h_max { x } else { xc - h_max };
        let h = xn - xc;
        let (val, dval, rho) = taylor_step(a, b, xc, h, u, du)?;
        if rho > 1e12 {
            return None;
        }
        let (p, dp, _) = taylor_step(a, b, xc, h, one, T::zero())?;
        let (q, dq, _) = taylor_step(a, b, xc, h, T::zero(), one)?;
        let m = [p, q, dp, dq].map(|v| v.approx_f64());
        let em = m
            .iter()
            .fold(0.0f64, |acc, v| acc.max(v.abs()))
            .log2()
            .floor() as i32;
        u = val;
        du = dval;
        xc = xn;
        // keep the pair in range
        let hmax = u.abs().approx_f64().max(du.abs().approx_f64());
        if hmax > 1e100 || (hmax < 1e-100 && hmax > 0.0) {
            let ex = hmax.log2().floor() as i32;
            u = ldexp(u, -ex);
            du = ldexp(du, -ex);
            s += i64::from(ex);
        }
        path.push((
            m.map(|v| ldexp::<f64>(v, -em)),
            em,
            rho.max(1.0).log2(),
            lg(u, s),
            lg(du, s),
        ));
    }
    let result = Sc { m: u, e: s }.norm();
    if !result.m.is_finite() || result.m == T::zero() {
        return None;
    }
    // The error estimate (see above), in log2: the row r of the transfer matrix from x_k to x,
    // carried backwards through the steps' matrices (r = (1, 0) at x), scaled by 2^lr.
    let lux = path.last()?.3;
    let (mut r0, mut r1, mut lr) = (1.0f64, 0.0f64, 0.0f64);
    let mut lost = f64::NEG_INFINITY;
    for &(m, em, lrho, luk, lduk) in path.iter().rev() {
        let lak = log2_sum(r0.abs().log2() + luk, r1.abs().log2() + lduk) + lr + lrho - lux;
        if lak.is_nan() {
            return None;
        }
        lost = log2_sum(lost, lak);
        // r M (the matrix maps (u, u') at x_(k-1) to x_k).
        (r0, r1) = (r0 * m[0] + r1 * m[2], r0 * m[1] + r1 * m[3]);
        lr += f64::from(em);
        let big = r0.abs().max(r1.abs());
        if !(big > 0.0 && big.is_finite()) {
            return None;
        }
        let er = big.log2().floor() as i32;
        (r0, r1) = (ldexp::<f64>(r0, -er), ldexp::<f64>(r1, -er));
        lr += f64::from(er);
    }
    // The start values at x0 (the asymptotic expansion, relative error eps).
    lost = log2_sum(
        lost,
        log2_sum(r0.abs().log2() + lu0, r1.abs().log2() + ldu0) + lr - lux,
    );
    if lost.is_nan() {
        return None;
    }
    Some((result, lost))
}

/// `U(a, b, x)` for a negative non-integer `a` by the recurrence in `a` (DLMF 13.3.7,
/// `U(a' - 1) = (2a' + x - b) U(a') - a' (a' - b + 1) U(a' + 1)`) run downwards from `a0 = a + n`,
/// the first `n > -a` where [`ratio_in_a`] applies, with `U(a0)` from [`wronskian`] and
/// `U(a0 + 1) = U(a0) U(a0 + 1) / U(a0)`.
///
/// For a negative `a` with `x` well below `4 |a|` both solutions of the recurrence oscillate with
/// comparable size, so the errors grow slowly (#155: there [`ode_down`] amplifies its errors by up
/// to `1e12`). Where the roles of the solutions change on the way (the product `a' (a' - b + 1)`
/// negative, `a'` between `0` and `b - 1`) they can grow fast, so the error is estimated as in
/// [`ode_down`]: the first row `r` of the transfer matrix from the state `(U(a'), U(a' + 1))` to
/// `U(a)` is carried backwards through the step matrices `[[2a' + x - b, -a' (a' - b + 1)], [1, 0]]`;
/// the error of a step (the cancellation `rho_k` of its two terms times the new value) reaches the
/// result through `r_0`, and the start values (a few `eps`) through the row at `a0`. The result is
/// returned with the log2 of the sum relative to `|U(a)|`.
fn recurrence_down<T: Real>(a: T, b: T, x: T) -> Option<(Sc<T>, f64)> {
    let one = T::one();
    if a >= T::zero() || a.is_nan() || a == a.floor() {
        return None;
    }
    let (af, bf, xf) = (a.approx_f64(), b.approx_f64(), x.approx_f64());
    // At most [`MAX_TERMS`] steps (the work and the path of the estimate are `O(n)`).
    if -af > MAX_TERMS as f64 {
        return None;
    }
    let n0 = (-af).ceil() as usize + 1;
    let n = (n0..n0 + 64).find(|&n| {
        let a0 = af + n as f64;
        miller_valid(a0, bf, xf) && miller_start::<T>(a0, xf) <= MAX_MILLER
    })?;
    let a0 = a + k::<T>(n as f64);
    let start = wronskian(a0, b, x)?;
    let r = ratio_in_a(a0, b, x)?;
    // U(a') and U(a' + 1) in units of 2^s.
    let (mut u0, mut u1, mut s) = (start.m, start.m * r, start.e);
    let lg = |m: T, e: i64| m.approx_f64().abs().log2() + e as f64;
    let (lua0, lua1) = (lg(u0, s), lg(u1, s));
    // Per step: (alpha, beta, log2 rho, log2 |U_new|).
    let mut path: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let ap = a0 - k::<T>(i as f64);
        let alpha = ap + ap + x - b;
        let beta = -(ap * (ap - b + one));
        let (t0, t1) = (mul(alpha, u0), mul(beta, u1));
        let um = t0 + t1;
        let rho = ((t0.abs() + t1.abs()) / um.abs()).approx_f64();
        (u1, u0) = (u0, um);
        if !u0.is_finite() || u0 == T::zero() || !rho.is_finite() {
            return None;
        }
        let h = u0.abs().approx_f64().max(u1.abs().approx_f64());
        if !(1e-100..=1e100).contains(&h) {
            let ex = h.log2().floor() as i32;
            u0 = ldexp(u0, -ex);
            u1 = ldexp(u1, -ex);
            s += i64::from(ex);
        }
        path.push((
            alpha.approx_f64(),
            beta.approx_f64(),
            rho.max(1.0).log2(),
            lg(u0, s),
        ));
    }
    let result = Sc { m: u0, e: s }.norm();
    if !result.m.is_finite() {
        return None;
    }
    // The row r of the transfer matrix from the state (U(a'), U(a' + 1)) to U(a), carried backwards
    // through the step matrices [[alpha, beta], [1, 0]] (r = (1, 0) at the end), scaled by 2^lr.
    let lu = lg(u0, s);
    let (mut r0, mut r1, mut lr) = (1.0f64, 0.0f64, 0.0f64);
    let mut lost = f64::NEG_INFINITY;
    for &(alpha, beta, lrho, lnew) in path.iter().rev() {
        // The error of the step lands on the first component of the state it produced.
        let lak = r0.abs().log2() + lr + lnew + lrho - lu;
        if lak.is_nan() {
            return None;
        }
        lost = log2_sum(lost, lak);
        (r0, r1) = (r0 * alpha + r1, r0 * beta);
        let big = r0.abs().max(r1.abs());
        if !(big > 0.0 && big.is_finite()) {
            return None;
        }
        let er = big.log2().floor() as i32;
        (r0, r1) = (ldexp::<f64>(r0, -er), ldexp::<f64>(r1, -er));
        lr += f64::from(er);
    }
    // The start values (Miller's ratio and the Wronskian, a few eps).
    lost = log2_sum(
        lost,
        log2_sum(r0.abs().log2() + lua0, r1.abs().log2() + lua1) + lr - lu,
    );
    if lost.is_nan() {
        return None;
    }
    Some((result, lost))
}

/// Longest step of [`ode_down`] (the amplification of round-off is `e^step` per step).
const ODE_STEP: f64 = 8.0;
/// Longest Taylor series of one step of [`ode_down`].
const ODE_TERMS: usize = 400;
/// log2 of the largest estimated amplification of rounding errors (in units of `eps`) for which
/// [`ode_down`] or [`recurrence_down`] is used: 20 for `f64` (32 of 52 bits kept), 24 for
/// double-double (80 of 104). The estimates add the absolute contributions of every step, so
/// they exceed the measured errors (`2^18.7` estimated, `2^15` measured at
/// `hyperu(-132.88, 0.2534, 0.5119)`); on 1,263 random points (#155) these limits gave the most
/// points within the a priori bound of `tests/hypergeometric.rs` without one that `main` had
/// within it falling outside.
fn checked_loss<T: Real>() -> f64 {
    if -T::epsilon().approx_f64().log2() > 80.0 {
        24.0
    } else {
        20.0
    }
}

/// log2 of the estimated amplification below which [`ode_down`] is taken without trying
/// [`recurrence_down`] (the common case, `x` large against `abs(a)`, costs one integration).
const ODE_PREFERRED: f64 = 6.0;

/// `U(a, b, x)`.
pub(crate) fn hyperu<T: Real>(a: T, b: T, x: T) -> T {
    let f64_kernel = || -> T {
        T::from_dd(
            crate::xsf::hyperu::hyperu(a.approx_f64(), b.approx_f64(), x.approx_f64()),
            0.0,
        )
    };
    if !(a.is_finite() && b.is_finite() && x.is_finite()) || x < T::zero() {
        return f64_kernel();
    }
    let one = T::one();
    if x == T::zero() {
        if b < one {
            // DLMF 13.2.16: U(a, b, 0) = Γ(1-b) / Γ(a-b+1), with `a - b + 1` as `(1 - b) + a`
            // (exact for `b` next to 1, where `a - b` rounds first).
            let one_b = one - b;
            return gamma_quotient(&[one_b], &[one_b + a]).value();
        }
        if b > one && is_nonpos_int(a) {
            // DLMF 13.2.7: (-1)^m (b)_m; xsf stops the product at 171 factors.
            let m = (-a).approx_f64();
            let mut r = one;
            let mut j = 0.0;
            while j < m && j < 171.0 && r.is_finite() {
                r = mul(r, b + k::<T>(j));
                j += 1.0;
            }
            // The parity of `m` in `T`: `m % 2` of the rounded `f64` was even for every
            // double-double `a` below `-2^53` (#143: `a = -2^54 - 1` gave `+inf`).
            let half = (-a) * k::<T>(0.5);
            return if half.floor() != half { -r } else { r };
        }
        return f64_kernel();
    }
    match positive(a, b, x) {
        Some(v) => {
            let r = v.value();
            if r.is_nan() {
                f64_kernel()
            } else {
                r
            }
        }
        None => f64_kernel(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #143: a zero part (`Sc::zero()`, `e = 0`) outranked a part below `2^-1074`, which made
    /// the loss `+inf` (both magnitudes were formed relative to the zero's exponent and
    /// underflowed); with one part zero nothing cancels.
    #[test]
    fn a_value_below_the_range_next_to_an_integer_b_is_zero() {
        // Far below the subnormal numbers: neither NaN nor the kernel's value.
        for b in [
            -999.999999999,
            -1000.0000000000001,
            -45.05,
            0.9999999999999999,
        ] {
            assert_eq!(hyperu(1000.5, b, 39.9), 0.0, "b = {b}");
        }
    }

    #[test]
    fn loss_with_a_zero_part_is_one() {
        let tiny = Sc {
            m: 1.5_f64,
            e: -1080,
        };
        assert_eq!(loss(Sc::zero(), tiny, tiny), 1.0);
        assert_eq!(loss(tiny, Sc::zero(), tiny), 1.0);
    }
}
