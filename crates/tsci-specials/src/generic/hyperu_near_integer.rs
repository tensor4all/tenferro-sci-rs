//! `U(a, b, x)` from its expansion at the origin for `b` at or next to an integer.
//!
//! Written independently from DLMF 13.2.42, 13.2.9 and 5.5.3; no code was translated.
//!
//! With `b = 1 + n + d`, `n >= 0` an integer and `|d| <= 1/2`, the two Kummer series of 13.2.42 each
//! carry `1/sin(π b)`, and their difference loses `1/|d|`. The poles cancel term by term. The first
//! `n` terms of the second series are regular,
//!
//! `F = Γ(n+d)/Γ(a) x^(-n-d) Σ_(k<n) (a-n-d)_k / ((1-n-d)_k k!) x^k`,
//!
//! and its term `n + j` pairs with the term `j` of the first series:
//!
//! `U = F + (-1)^n (π d / sin(π d)) / Γ(a-n-d) Σ_j x^j D_j`, `D_j = (P_j - Q_j) / d`,
//! `P_j = x^(-d) Γ(a-d+j) / (Γ(a) Γ(1+j-d) (n+j)!)`, `Q_j = Γ(a+j) / (Γ(a) Γ(1+n+j+d) j!)`.
//!
//! The difference quotients are formed without subtracting: `D_0 = Q_0 w` with `1 + d w = P_0 / Q_0`
//! a product of factors `1 + d u` whose `u` are known in closed form, and
//! `D_(j+1) = p_j D_j + Q_j (p_j - q_j) / d` with the ratios `p_j`, `q_j` of consecutive terms, whose
//! difference has the factor `d` explicitly. Nothing divides by `d`; at `d = 0` this is 13.2.9.

use super::gamma::{lgamma_diff_large, STIRLING_MIN};
use super::hyp2f1::{pow_sc, Sc, MAX_TERMS};
use super::hyperu::below_range;
use super::hyperu::rgamma_sc;
use super::tables::STIRLING;
use super::{div, ldexp, ln, sinpi};
use crate::real::{c, k, Real};

/// `ln(1 + r) / r`.
fn ln_1p_over<T: Real>(r: T) -> T {
    if r.abs() < k(1e-33) {
        T::one()
    } else {
        div(r.ln_1p(), r)
    }
}

/// `(e^(d l) - 1) / d`.
fn exp_m1_over<T: Real>(l: T, d: T) -> T {
    let y = d * l;
    if y.abs() < k(1e-33) {
        l
    } else {
        l * div(y.exp_m1(), y)
    }
}

/// `(S(z - d) - S(z)) / d` for the Stirling correction `S` (`gamma::stirling_tail`), `z - d >= STIRLING_MIN`:
/// with `v = 1/z`, `w = 1/(z - d)`, `(w^m - v^m) / d` by its recurrence in `m` from `(w - v) / d = v w`.
fn stirling_tail_quotient<T: Real>(z: T, d: T) -> T {
    let (v, w) = (z.recip(), (z - d).recip());
    let first = v * w;
    // (w^2 - v^2) / d, and w^2.
    let (square, w2) = ((v + w) * first, w * w);
    let (mut quotient, mut vm) = (first, v);
    let mut sum = T::zero();
    for &cf in &STIRLING {
        let term = c::<T>(cf) * quotient;
        sum = sum + term;
        if term.abs() <= T::epsilon() * sum.abs() {
            break;
        }
        // (w^(m+2) - v^(m+2)) / d = w^2 (w^m - v^m) / d + v^m (w^2 - v^2) / d
        quotient = w2 * quotient + vm * square;
        vm = vm * v * v;
    }
    sum
}

/// `(ln Γ(z - d) - ln Γ(z)) / d` for `z`, `z - d >= STIRLING_MIN` (`-ψ(z)` at `d = 0`).
fn lgamma_quotient<T: Real>(z: T, d: T) -> T {
    let r = -div(d, z);
    let over = ln_1p_over(r);
    // (z - 1/2) ln(1 + r) / d + 1 = 1 - (z - 1/2) over / z
    let lead = (T::one() - over) + k::<T>(0.5) * over / z;
    lead - ln(z) - r * over + stirling_tail_quotient(z, d)
}

/// The value and the estimated amplification of rounding errors: the sum of the absolute parts over
/// the result.
///
/// `1/Γ(a - n - d)` is formed from the same differences `a + i - d` as the poles of `D_0`, which it
/// cancels, not from a separately rounded `a - b + 1`.
///
/// `e` is `a - n - d` as the caller has it without the rounding of `a` (`a - b + 1`, or the original `a`
/// where `a` is itself `a - b + 1`).
///
/// With `reflected`, the result is multiplied by `x^(n+d)` (DLMF 13.2.40): `F` then has no power of `x`
/// at all, where multiplying afterwards would round two powers that cancel.
pub(super) fn near_integer_b<T: Real>(
    a: T,
    n: usize,
    d: T,
    e: T,
    x: T,
    reflected: bool,
) -> Option<(Sc<T>, f64)> {
    let one = T::one();
    if n > MAX_TERMS || a.is_nan() || a.approx_f64() <= -(MAX_TERMS as f64) {
        return None;
    }
    let nn = k::<T>(n as f64);
    // Shift the arguments of the Gamma functions to `STIRLING_MIN + 1` or above.
    let from = STIRLING_MIN + 1.0;
    let shift = |z: f64| (from - z).ceil().max(0.0) as usize;

    // 1 + d w = P_0 / Q_0 = x^(-d) [Γ(a-d)/Γ(a)] [Γ(1)/Γ(1-d)] [Γ(1+n+d)/Γ(1+n)].
    let (sa, s1, sn) = (shift(a.approx_f64()), shift(1.0), shift(1.0 + n as f64));
    let at = a + k::<T>(sa as f64);
    let logs = [
        -ln(x),
        lgamma_quotient(at, d),
        -lgamma_quotient(k::<T>(1.0 + s1 as f64), d),
        -lgamma_quotient(k::<T>(1.0 + (n + sn) as f64), -d),
    ];
    let mut parts = T::zero();
    let mut l = T::zero();
    for v in logs {
        l = l + v;
        parts = parts + v.abs();
    }
    let mut w = exp_m1_over(l, d);
    let mut factor = |u: T| {
        w = w + u * (one + d * w);
        parts = parts + u.abs();
    };
    for i in 0..s1 {
        factor(-k::<T>(1.0 + i as f64).recip());
    }
    for i in 0..sn {
        factor(-(k::<T>(1.0 + (n + i) as f64) + d).recip());
    }
    // 1/Γ(a-n-d) = (a-d-n) ... (a-d-1) (a-d) ... (a-d+sa-1) / Γ(a-d+sa).
    let mut rg = rgamma_sc(at - d);
    for i in (0..sa).rev() {
        let t = (a + k::<T>(i as f64)) - d;
        if t == T::zero() {
            return None;
        }
        factor(t.recip());
        rg = rg.scale(t);
    }
    for i in 1..=n {
        rg = rg.scale((a - k::<T>(i as f64)) - d);
    }

    // Σ_j x^j D_j / Q_0, 1 / Q_0 = Γ(1+n+d).
    let mut dj = w;
    let mut qj = one;
    let mut sum = T::zero();
    let mut abs_sum = parts;
    let past = (-a).approx_f64().max(0.0) + 2.0;
    let mut converged = false;
    // The recurrence is linear in `(D_j, Q_j)`: rescaled before a sum of size `e^(2 sqrt(a x))` or `e^x`
    // overflows.
    let mut scale = 0;
    for j in 0..MAX_TERMS {
        if abs_sum.approx_f64() > 1e200 {
            for v in [&mut sum, &mut abs_sum, &mut dj, &mut qj] {
                *v = ldexp(*v, -512);
            }
            scale += 512;
        }
        sum = sum + dj;
        abs_sum = abs_sum + dj.abs();
        if !(sum.is_finite() && abs_sum.is_finite()) {
            return None;
        }
        let jf = k::<T>(j as f64);
        let (al, m, big) = (a + jf, jf + one, nn + jf + one);
        let p = div((al - d) * x, (m - d) * big);
        let q = div(al * x, (big + d) * m);
        if (j as f64) > past
            && p.abs().max(q.abs()) <= k(0.6)
            && dj.abs() + qj.abs() <= T::epsilon() * k(1.0 / 256.0) * abs_sum
        {
            converged = true;
            break;
        }
        // (p_j - q_j) / d
        let pq = div(
            (al * (m + big) - m * (big + d)) * x,
            (m - d) * big * (big + d) * m,
        );
        dj = p * dj + qj * pq;
        qj = qj * q;
    }
    if !converged {
        return None;
    }
    let reflection = if d.abs() < k(1e-40) {
        one
    } else {
        div(T::PI() * d, sinpi(d))
    };
    let sign = if n.is_multiple_of(2) { one } else { -one };
    let mut outer = rg.mul(rgamma_sc(nn + one + d)).scale(sign * reflection);
    outer.e += scale;
    if reflected {
        outer = outer.mul(pow_sc(x, nn + d));
    }
    let (second, second_abs) = (outer.scale(sum), outer.scale(abs_sum));

    // F, with (1-n-d)_k = (-1)^k (n+d-1) ... (n+d-k).
    let (mut first, mut first_abs) = (Sc::zero(), Sc::zero());
    if n > 0 {
        let nd = nn + d;
        let (mut term, mut total, mut absolute) = (Sc::new(one), Sc::zero(), Sc::zero());
        for i in 0..n {
            total = total.add(term);
            absolute = absolute.add(magnitude(term));
            let fi = k::<T>(i as f64);
            if i + 1 < n {
                let up = ((a - nn) + fi) - d;
                let down = (nn - fi - one + d) * (fi + one);
                term = term.scale(div(-(up * x), down));
            }
        }
        // `Γ(n+d) / Γ(a)`, `a = n + d + e`, from the smaller of `a` and `e`: the other one has rounded it.
        let mut outer = if e.abs() <= one && e.abs() < a.abs() {
            gamma_ratio(nd, e)
        } else {
            let g = rgamma_sc(nd);
            rgamma_any(a).mul(Sc {
                m: g.m.recip(),
                e: -g.e,
            })
        };
        if !reflected {
            outer = outer.mul(pow_sc(x, -nd));
        }
        (first, first_abs) = (outer.mul(total), outer.mul(absolute));
    }
    if below_range(first_abs, second_abs) {
        return Some((Sc::zero(), 0.0));
    }
    let value = first.add(second);
    if value.m.is_nan() {
        return None;
    }
    let amplification = first_abs.value_rel(value) + second_abs.value_rel(value);
    (!amplification.is_nan()).then_some((value, amplification))
}

/// `Γ(z) / Γ(z + e)` for `z > 0`, `|e| <= 1`, from `e` itself: two separate Gamma functions would lose
/// `z ψ(z)` units to the rounding of `z + e`.
fn gamma_ratio<T: Real>(z: T, e: T) -> Sc<T> {
    let shift = (STIRLING_MIN + 2.0 - z.approx_f64()).ceil().max(0.0) as usize;
    let mut r = Sc::new((-lgamma_diff_large(z + k::<T>(shift as f64), e)).exp());
    for i in 0..shift {
        r = r.scale(T::one() + div(e, z + k::<T>(i as f64)));
    }
    r
}

fn magnitude<T: Real>(s: Sc<T>) -> Sc<T> {
    Sc {
        m: s.m.abs(),
        e: s.e,
    }
}

/// `1/Γ(a)` without overflow for a negative `a`: `(a)_m / Γ(a + m)`.
fn rgamma_any<T: Real>(a: T) -> Sc<T> {
    if a >= T::zero() {
        return rgamma_sc(a);
    }
    let m = (-a).approx_f64().ceil() as usize + 1;
    let mut r = rgamma_sc(a + k::<T>(m as f64));
    for i in 0..m {
        r = r.scale(a + k::<T>(i as f64));
    }
    r
}

#[cfg(test)]
mod tests {
    use super::super::gamma::stirling_tail;
    use super::*;

    #[test]
    fn gamma_ratio_is_rational_for_integer_steps() {
        // Γ(z) / Γ(z + 1) = 1 / z, Γ(z) / Γ(z - 1) = z - 1.
        for z in [1.5_f64, 20.25, 45.0, 300.5] {
            assert!((gamma_ratio(z, 1.0).value() * z - 1.0).abs() < 32.0 * f64::EPSILON);
            assert!((gamma_ratio(z, -1.0).value() / (z - 1.0) - 1.0).abs() < 32.0 * f64::EPSILON);
        }
    }

    /// The quotients against the plain differences at `d = 1/2`, where nothing cancels.
    #[test]
    fn quotients_match_plain_differences() {
        for z in [21.0_f64, 25.5, 300.0] {
            let d = 0.5;
            let tail = (stirling_tail(z - d) - stirling_tail(z)) / d;
            assert!((stirling_tail_quotient(z, d) - tail).abs() < 1e-17);
            let lg = |v: f64| super::super::gamma::lgamma_pos(v);
            let plain = (lg(z - d) - lg(z)) / d;
            assert!((lgamma_quotient(z, d) - plain).abs() < 1e-12 * plain.abs());
            // -ψ(z) at d = 0.
            let psi = super::super::digamma::digamma(z);
            assert!((lgamma_quotient(z, 0.0) + psi).abs() < 4.0 * f64::EPSILON * psi);
        }
    }
}
