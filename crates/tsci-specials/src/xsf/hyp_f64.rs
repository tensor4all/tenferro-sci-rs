//! The `f64` entry points of `hyp2f1`, `hyp1f1` and `hyperu`: xsf's kernels, with the regions
//! where they return NaN, an infinity or a grossly wrong value routed to the precision-adaptive
//! algorithms of `generic` evaluated in `f64` (documented in the SciPy mapping table of the crate
//! and in `docs/upstream-issues.md`, each with its reproducer).
//!
//! Where xsf is only inaccurate (its relative error is between 1e-12 and 1e-5, listed per region in
//! the mapping table), its algorithm is kept.
//!
//! Routing primarily uses predicates on the arguments. Non-finite kernel results and
//! zero/subnormal shifted terms in the small-`c` relation also trigger generic evaluation.

use super::{hyp2f1, hyperu, specfun};
use crate::generic;

fn finite(v: f64) -> bool {
    v.is_finite()
}

fn nonpos_int(v: f64) -> bool {
    v <= 0.0 && v == v.floor()
}

/// Largest `max(|a|, |b|, |c|)` for which `hyp2f1` keeps xsf's kernel (with the routes below);
/// above it the algorithms of `generic` answer.
const LARGE_PARAMETER: f64 = 20.0;

/// Threshold of `|c|` below which `f64` `hyp2f1` uses Gauss's contiguous relation
/// `2F1(a, b; c; x) = 2F1(a, b; c + 1; x) + (a b x / (c (c + 1))) 2F1(a + 1, b + 1; c + 2; x)`
/// so that `c` never loses its low bits in `c + n` recurrences or `c - a - b` shifts (#139).
pub(crate) const SMALL_C: f64 = 0.25;

/// `2F1(a, b; c; x)` for `0 < |c| < SMALL_C` and `x < 1` via the exact contiguous identity
/// `F(a, b; c; x) = F(a, b; c + 1; x) + (a b x / (c (c + 1))) F(a + 1, b + 1; c + 2; x)`.
///
/// The third parameters `c + 1` and `c + 2` lie in `(0.75, 2.25)`, away from the pole at `0`,
/// while `c` itself enters the prefactor `a b x / (c (c + 1))` directly without adding an integer.
/// The shifted evaluations go through [`generic::hyp2f1::hyp2f1_small_c_term_f64`], which prefers
/// low-loss series and ODE integration over Cephes (`hyp2f1ra` / AMS 15.3.7) and high-cancellation
/// series so that negative numerators at `x > 0` and large negative `x` stay inside the crate's a
/// priori bound. The product is assembled in scaled arithmetic ([`generic::hyp2f1::Sc`]) so tiny
/// `c` or tiny `a * b` do not overflow or underflow prematurely. If a shifted evaluation leaves
/// the normal range, evaluate the original parameters with `generic` instead: rescaling an
/// already rounded subnormal, zero or infinity cannot recover its lost range or precision.
fn hyp2f1_small_c_f64(a: f64, b: f64, c: f64, x: f64) -> f64 {
    use generic::hyp2f1::Sc;
    let c1 = c + 1.0;
    let c2 = c + 2.0;
    let f1 = generic::hyp2f1::hyp2f1_small_c_term_f64(a, b, c1, x);
    let f2 = generic::hyp2f1::hyp2f1_small_c_term_f64(a + 1.0, b + 1.0, c2, x);
    if !f1.is_normal() || !f2.is_normal() {
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    let sc_c = Sc::new(c);
    let inv_c = Sc {
        m: 1.0 / sc_c.m,
        e: -sc_c.e,
    }
    .norm();
    let sc_c1 = Sc::new(c1);
    let inv_c1 = Sc {
        m: 1.0 / sc_c1.m,
        e: -sc_c1.e,
    }
    .norm();
    let term2 = Sc::new(a)
        .mul(Sc::new(b))
        .mul(Sc::new(x))
        .mul(inv_c)
        .mul(inv_c1)
        .mul(Sc::new(f2));
    Sc::new(f1).add(term2).value()
}

/// `2F1(a, b; c; x)`.
pub(crate) fn hyp2f1_f64(a: f64, b: f64, c: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(c) && finite(x)) {
        return hyp2f1::hyp2f1(a, b, c, x);
    }
    if x == 0.0 || ((a == 0.0 || b == 0.0) && c != 0.0) {
        return 1.0;
    }
    if x < 1.0 && c.abs() >= 2.0_f64.powi(-100) && !nonpos_int(c) {
        if generic::hyp2f1::is_one_for_tiny(a, b, c) {
            return 1.0;
        }
        for (p, q) in [(a, b), (b, a)] {
            if let Some(v) = generic::hyp2f1::linear_in_tiny(p, |p| hyp2f1_f64(p, q, c, x)) {
                return v;
            }
        }
    }
    if c != 0.0 && c.abs() < 2.0_f64.powi(-1000) && x < 1.0 {
        // `c` next to 0: `tiny_c` of `generic` handles cases where `F(a, b; 1; x)` and
        // `F(a+1, b+1; 2; x)` both overflow (e.g. `a = b = 1000`). Where it declines, fall through
        // to the contiguous relation below.
        let v = generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
        if !v.is_nan() && (v != 1.0 || a.abs().min(b.abs()) == 0.0) {
            return v;
        }
    }
    if c != 0.0 && c.abs() < SMALL_C && x < 1.0 && a != c && b != c {
        return hyp2f1_small_c_f64(a, b, c, x);
    }
    if a.abs().max(b.abs()).max(c.abs()) > LARGE_PARAMETER {
        // xsf's Cephes kernel returns NaN, an infinity or a grossly wrong value for 8% of the
        // random points with parameters up to 1e3 (the mid-size benchmark of #15); `generic`
        // falls back to it only where it has no algorithm.
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    if let Some(m) = terminates_before_pole(a, b, c) {
        // A negative integer `c` and a polynomial that ends at or before its pole (#158):
        // the terminated sum, the convention of `Df64` and of the mpmath references. xsf's Cephes
        // value is often not that sum and not symmetric in `a` and `b` (`2F1(-10, 10; -10; -1)`
        // is `60172`; xsf returns `(1 - x)^(-b) = 2^-10`, and `60172` with `a` and `b` swapped).
        return terminated_sum(a, b, c, x, m);
    }
    if x > 0.9 && x < 1.0 {
        // Next to x = 1 xsf's Cephes kernel is wrong beyond the conditioning of the problem: by
        // 212 for 8.56 at x = 1 - 2^-53 with c - a - b within 0.05 of an integer, by 29% at
        // `hyp2f1(-0.0258, -0.0357, -0.00556, 1 - 1.4e-15)` (κ ≈ 1e13, bound 0.16), by 2e-8 at
        // `hyp2f1(-16.6, 11.7, -0.048, 1 - 2.1e-4)` (κ ≈ 94). On 1,200 random points with
        // 1 - x from 1e-15 to 1e-2 and parameters up to 20, 51 of xsf's values exceed
        // `64 2^-52 (1 + κ)` and none of `generic`'s (worst 0.80 of it).
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    if x < 1.0 && (x < -1.0 || a < 0.0 || b < 0.0 || c < 0.0) {
        // xsf does not check what its transformations and recurrences cancel: for `x < -1` 22% of
        // 2,264 random points with parameters up to 20 exceed the a priori bound, by up to 1e7
        // (`hyp2f1(9.921, 11.276, 19.033, -2.158)`), and with parameters of any sign 5% of 693 with
        // `-1 < x < 0.9` (#137; by 48% at `hyp2f1(-30.5, -5.5, 40.5, -1.25)`). With positive
        // parameters none of 775 points with `-1 < x < 0` did.
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    if a.abs().min(b.abs()) < 1e-12 {
        // xsf's `hys2f1` breaks at `k = 0` when `|a * b * x / c| <= MACHEP`, even if subsequent
        // terms grow past `1` (`hyp2f1(1e-17, 20, 1, 0.9.next_down()) = 6.8845`, #367).
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    let v = hyp2f1::hyp2f1(a, b, c, x);
    if finite(v) {
        return v;
    }
    // A pole of c that a or b does not pass: a polynomial. xsf returns NaN for some (e.g. 2F1(1,
    // -1; -1; -1) = 1 + x = 0, 2F1(10, -1; -10; -1) = 1 + x = 0); where the series passes the pole
    // it is infinite, as in xsf.
    if nonpos_int(c) {
        let terminates = (nonpos_int(a) && a >= c) || (nonpos_int(b) && b >= c);
        if !terminates {
            return v;
        }
    }
    // `generic`'s value where it has one: also an infinity, whose sign xsf can get wrong (its pole
    // of `c` within `1e-13` of a non-positive integer gives `+inf` for `2F1(0.25, 0.75; -5e-324;
    // 0.5) = -inf`).
    let g = generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    if g.is_nan() {
        v
    } else {
        g
    }
}

/// The degree `m` of `2F1(a, b; c; x)` where `c` is a negative integer and `a` or `b` is a
/// non-positive integer at or above `c` (the series ends at or before the pole of `c`): the
/// smaller of `-a`, `-b` over those that end it. `None` elsewhere, and for `c = 0`, whose `0/0`
/// keeps xsf's limit.
fn terminates_before_pole(a: f64, b: f64, c: f64) -> Option<usize> {
    if !nonpos_int(c) || c == 0.0 {
        return None;
    }
    let ends = |p: f64| nonpos_int(p) && p >= c;
    let m = match (ends(a), ends(b)) {
        (true, true) => -a.max(b),
        (true, false) => -a,
        (false, true) => -b,
        (false, false) => return None,
    };
    Some(m as usize)
}

/// `sum_{k=0}^{m} (a)_k (b)_k / ((c)_k k!) x^k` for a series that ends at `k = m` with
/// `c + k != 0` for `k < m` ([`terminates_before_pole`]).
///
/// The terms and their sum are carried in two words (relative error about `4 k 2^-104` per term),
/// so a sum that cancels by up to about `2^45` still comes out within a few ulps: the polynomial
/// vanishes at `x = 1` for `b = c` (`(1 - x)^m`), and `2F1(-11.5, -12; -12; 0.7) = -6.4e-5` is
/// the sum of terms whose absolute values add to 447 (in one word, compensated, it was 360 times
/// beyond the a priori bound). Where a term leaves the range of the exact products (`2^900`) the
/// same sum in one word, compensated, answers.
fn terminated_sum(a: f64, b: f64, c: f64, x: f64, m: usize) -> f64 {
    use super::yn::{dw_add, dw_mul, fast_two_sum, two_prod, two_sum};
    // `(hi + lo) / d` for a double `d`, one correction step.
    let div = |n: (f64, f64), d: f64| -> (f64, f64) {
        let q = n.0 / d;
        let (p, e) = two_prod(q, d);
        fast_two_sum(q, ((n.0 - p) - e + n.1) / d)
    };
    let limit = 2.0_f64.powi(900);
    let (mut t, mut sum) = ((1.0, 0.0), (1.0, 0.0));
    for k in 0..m {
        let kf = k as f64;
        // `c + k` and `k + 1` are small integers (exact); `a + k`, `b + k` exact in two words,
        // and their product is formed first, so the sum is the same with `a` and `b` swapped.
        t = dw_mul(t, dw_mul(two_sum(a, kf), two_sum(b, kf)));
        t = dw_mul(t, (x, 0.0));
        t = div(div(t, c + kf), kf + 1.0);
        if !(t.0.abs() < limit && x.abs() < limit) {
            return terminated_sum_f64(a, b, c, x, m);
        }
        sum = dw_add(sum, t);
    }
    sum.0 + sum.1
}

/// [`terminated_sum`] in one word with Neumaier's compensated summation (error about
/// `5 k 2^-53 |t_k|` per term), for terms beyond the range of the two-word products.
fn terminated_sum_f64(a: f64, b: f64, c: f64, x: f64, m: usize) -> f64 {
    let (mut t, mut sum, mut comp) = (1.0_f64, 1.0_f64, 0.0_f64);
    for k in 0..m {
        let kf = k as f64;
        t *= (a + kf) * (b + kf) / (c + kf) / (kf + 1.0) * x;
        let s = sum + t;
        comp += if sum.abs() >= t.abs() {
            (sum - s) + t
        } else {
            (t - s) + sum
        };
        sum = s;
    }
    sum + comp
}

/// `M(a, b, x)`: the algorithms of `generic` evaluated in `f64` (xsf's `chgm` is grossly wrong for
/// large parameters, see `docs/upstream-issues.md`); `chgm` only answers where they do not apply
/// (the fallbacks of the mapping table) and for non-finite arguments.
pub(crate) fn hyp1f1_f64(a: f64, b: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(x)) {
        return specfun::hyp1f1(a, b, x);
    }
    generic::hyp1f1::hyp1f1::<f64>(a, b, x)
}

/// `U(a, b, x)`: the algorithms of `generic` evaluated in `f64` (xsf's `chgu` is wrong or
/// non-finite for large parameters and costs up to 300 us, see `docs/upstream-issues.md`); xsf's
/// wrapper answers for `x <= 0`, non-finite arguments and where `generic` has no algorithm (the
/// fallbacks of the mapping table).
pub(crate) fn hyperu_f64(a: f64, b: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(x)) || x <= 0.0 {
        return hyperu::hyperu(a, b, x);
    }
    generic::hyperu::hyperu::<f64>(a, b, x)
}
