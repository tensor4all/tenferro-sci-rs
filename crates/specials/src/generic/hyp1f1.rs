//! Kummer's confluent hypergeometric function `M(a, b, x) = 1F1(a; b; x)` for real
//! arguments, written for the precision-adaptive scalar types.
//!
//! Written independently from DLMF chapter 13 (§13.2(i) the series, §13.2(vii) Kummer's
//! transformation 13.2.39, §13.7(i) the asymptotic expansion 13.7.2); no code was
//! translated and none of xsf's thresholds or fixed term counts is used.
//!
//! * `x < 0`: `M(a, b, x) = e^x M(b - a, b, -x)` (13.2.39), so the argument `X = |x|` is
//!   positive.
//! * `X` large: the expansion `M(a, b, X) = e^X P + Q`, with
//!   `P = Γ(b)/Γ(a) X^(a-b) Σ (1-a)_s (b-a)_s / (s! X^s)` and
//!   `Q = Γ(b)/Γ(b-a) cos(πa) X^(-a) Σ (a)_s (a-b+1)_s / (s! (-X)^s)`, used only when the
//!   first sum reaches `Float::epsilon()` before its terms grow. For `x < 0` the products
//!   `e^X e^(-X)` never form: `M(a, b, x) = P' + e^(-X) Q'`.
//! * otherwise the convergent series `Σ (a)_k X^k / ((b)_k k!)`, at most [`MAX_TERMS`] terms.
//!
//! A negative integer `a` is a polynomial (an exactly terminating series); `a = b` is `e^x`.
//! Where neither the expansion nor the series converges within the term limit (large `|a|`
//! or `|b|` with moderate `X`, or `X` beyond 709 without the expansion), the `f64` kernel is
//! evaluated and converted (documented in the SciPy mapping table of the crate).
//!
//! Accuracy: a few `ε` times the cancellation of the series (`Σ|t| / |Σ t|`, small for
//! `b > a > 0` and `x < 0` after Kummer's transformation, large when `a > b` and `x < 0`).

use super::elementary::cospi;
use super::hyp2f1::{exp_sc, gamma_quotient, is_nonpos_int, pow_sc, rescale, Sc, MAX_TERMS};
use super::mul;
use crate::real::{k, Real};

/// Longest degree of [`laguerre_recurrence`] (work `O(m)`).
pub(crate) const MAX_DEGREE: usize = 1 << 22;

/// `M(-m, b, x)` for a non-negative integer `m` by the Laguerre recurrence in the degree,
/// `(b + n) M_(n+1) = (2n + b - x) M_n - n M_(n-1)` (DLMF 18.9.1 with `L_n^(b-1)(x) = (b)_n / n!
/// M_n`), `M_0 = 1`, `M_1 = 1 - x / b`: stable where the Kummer series cancels (work `O(m)`).
pub(crate) fn laguerre_recurrence<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    if m > MAX_DEGREE || x.abs().approx_f64() > 1e150 || b.abs().approx_f64() > 1e150 {
        return None;
    }
    let one = T::one();
    if m == 0 {
        return Some(Sc::new(one));
    }
    let mut e = 0i64;
    let mut f0 = one;
    let mut f1 = one - x / b;
    for n in 1..m {
        let nf = k::<T>(n as f64);
        let den = b + nf;
        if den == T::zero() {
            return None;
        }
        let f2 = (mul(nf + nf + b - x, f1) - mul(nf, f0)) / den;
        f0 = f1;
        f1 = f2;
        if !f1.is_finite() {
            return None;
        }
        rescale(&mut f0, &mut f1, &mut e);
    }
    Some(Sc { m: f1, e }.norm())
}

/// `Σ (a)_k X^k / ((b)_k k!)`: `(sum, sum of |terms|)`; `None` if not converged in `MAX_TERMS` terms or overflowed.
pub(crate) fn kummer_series<T: Real>(a: T, b: T, x: T) -> Option<(T, T)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut t = one;
    let mut sum = one;
    let mut abs = one;
    let past = (-a).max(-b).approx_f64().max(0.0) + 2.0;
    let tiny = eps * k(1.0 / 256.0);
    for n in 0..MAX_TERMS {
        let nf = k::<T>(n as f64);
        let num = a + nf;
        if num == T::zero() {
            return Some((sum, abs));
        }
        let ratio = num / ((b + nf) * (nf + one)) * x;
        t = t * ratio;
        sum = sum + t;
        abs = abs + t.abs();
        if !sum.is_finite() || !t.is_finite() {
            return None;
        }
        let guard = if (n as f64) > past {
            T::one()
        } else {
            k(1e-50)
        };
        if ratio.abs() <= k(0.6) && t.abs() <= tiny * guard * sum.abs() {
            return Some((sum, abs));
        }
        if t == T::zero() {
            return Some((sum, abs));
        }
    }
    None
}

/// The sums `Σ (a1)_s (a2)_s / (s! y^s)` of the asymptotic expansions: `Some(sum)` when the terms reach
/// `eps |sum|` before they grow (`strict`) or, for the subdominant sum, whenever they stop decreasing.
fn asymptotic_sum<T: Real>(a1: T, a2: T, y: T, strict: bool) -> Option<(T, T)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut t = one;
    let mut sum = one;
    let mut prev = T::infinity();
    for s in 0..2000usize {
        let sf = k::<T>(s as f64);
        let num = (a1 + sf) * (a2 + sf);
        if num == T::zero() {
            return Some((sum, T::zero()));
        }
        t = t * num / ((sf + one) * y);
        let at = t.abs();
        if !t.is_finite() {
            return if strict { None } else { Some((sum, prev)) };
        }
        if at >= prev && s > 2 {
            // The terms have started to grow: the best truncation is behind us.
            return if strict { None } else { Some((sum, prev)) };
        }
        if at <= eps * k(1.0 / 8.0) * sum.abs() {
            return Some((sum + t, at));
        }
        sum = sum + t;
        prev = at;
    }
    None
}

/// `(P, Q)` of `M(a, b, X) = e^X P + Q` for `X > 0`, or `None`.
fn asymptotic<T: Real>(a: T, b: T, x: T) -> Option<(Sc<T>, Sc<T>, Sc<T>)> {
    let one = T::one();
    // P = Γ(b)/Γ(a) X^(a-b) Σ (1-a)_s (b-a)_s / (s! X^s)
    let (s1, _) = asymptotic_sum(one - a, b - a, x, true)?;
    let p = gamma_quotient(&[b], &[a]).mul(pow_sc(x, a - b)).scale(s1);
    // Q = Γ(b)/Γ(b-a) cos(πa) X^(-a) Σ (a)_s (a-b+1)_s / (s! (-X)^s)
    let (s2, err2) = asymptotic_sum(a, a - b + one, -x, false)?;
    let qpre = gamma_quotient(&[b], &[b - a]).mul(pow_sc(x, -a));
    let q = qpre.scale(mul(cospi(a), s2));
    // The truncation error of the second sum, as a bound on the error of Q.
    let qerr = qpre.scale(err2);
    Some((p, q, qerr))
}

/// Longest recurrence in `a` of [`downward_recurrence`].
const MAX_RECURRENCE: f64 = 4_194_304.0;

/// `M(a, b, X)` for `a < 0` not an integer, `b > 0`, `X > 0` by the three-term recurrence in `a`
/// (DLMF 13.3.1, `(b - a) M(a - 1) + (2a - b + X) M(a) - a M(a + 1) = 0`) run downwards from the two
/// values `M(a0)`, `M(a0 + 1)` with `a0 = a + m` in `(0, 1)`, whose series have positive terms.
/// Where the recurrence is oscillatory (`X` below about `4 |a| + 2 b`) it is stable; elsewhere the
/// cancellation of the series is mild and this function is not used. Work `O(|a|)`.
fn downward_recurrence<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    let m = (-a).approx_f64().ceil();
    if m.is_nan() || m > MAX_RECURRENCE || m < 1.0 {
        return None;
    }
    let a0 = a + k::<T>(m);
    if !(a0 > T::zero() && a0 < one) {
        return None;
    }
    let (v0, _) = kummer_series(a0, b, x)?;
    let (v1, _) = kummer_series(a0 + one, b, x)?;
    let (mut f0, mut f1, mut e) = (v0, v1, 0i64);
    let mut cur = a0;
    for _ in 0..(m as usize) {
        let den = b - cur;
        if den == T::zero() {
            return None;
        }
        let new = (mul(cur, f1) - mul(cur + cur - b + x, f0)) / den;
        f1 = f0;
        f0 = new;
        cur = cur - one;
        if !f0.is_finite() {
            return None;
        }
        rescale(&mut f0, &mut f1, &mut e);
    }
    Some(Sc { m: f0, e }.norm())
}

/// `M(a, b, X) e^(-X)`-free form: `M(a, b, x)` for `X = |x|`, as a scaled number, or `None`.
fn kummer<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let neg = x < T::zero();
    let xx = x.abs();
    let (ap, _) = if neg { (b - a, ()) } else { (a, ()) };
    let asymptotic_ok = xx >= k(20.0);
    if asymptotic_ok && let Some((p, q, qerr)) = asymptotic(ap, b, xx) {
        // For x < 0 the part `e^(-X) Q` must be accurate to `eps |P|`; for x > 0 it is added
        // to `e^X P`, where it is negligible once the expansion applies.
        let accurate = !neg
            || qerr.mul(exp_sc(-xx)).value().abs() <= T::epsilon() * k(1.0 / 8.0) * p.value().abs()
            || p.value() == T::zero() && qerr.mul(exp_sc(-xx)).value() == T::zero();
        if accurate {
            return Some(if neg {
                // M(a, b, -X) = P' + e^(-X) Q'
                p.add(q.mul(exp_sc(-xx)))
            } else {
                p.mul(exp_sc(xx)).add(q)
            });
        }
    }
    if is_nonpos_int(ap) {
        // After Kummer's transformation a polynomial: the exact recurrence in the degree.
        let sc = laguerre_recurrence((-ap).approx_f64() as usize, b, xx)?;
        return Some(if neg { sc.mul(exp_sc(-xx)) } else { sc });
    }
    let (s, abs) = kummer_series(ap, b, xx).unwrap_or((T::nan(), T::infinity()));
    let cancels = abs.is_nan() || abs > k::<T>(2.0) * s.abs();
    let sc = if cancels && ap < T::zero() && b > T::zero() {
        // The series alternates over its first `-ap` terms and cancels: use the recurrence in `a`.
        downward_recurrence(ap, b, xx).or_else(|| {
            if s.is_finite() {
                Some(Sc::new(s))
            } else {
                None
            }
        })?
    } else if s.is_finite() {
        Sc::new(s)
    } else {
        return None;
    };
    Some(if neg { sc.mul(exp_sc(-xx)) } else { sc })
}

/// `M(a, b, x)`.
pub(crate) fn hyp1f1<T: Real>(a: T, b: T, x: T) -> T {
    let f64_kernel = || -> T {
        T::from_dd(
            crate::xsf::specfun::hyp1f1(a.approx_f64(), b.approx_f64(), x.approx_f64()),
            0.0,
        )
    };
    if !(a.is_finite() && b.is_finite() && x.is_finite()) {
        return f64_kernel();
    }
    let zero = T::zero();
    let na = is_nonpos_int(a);
    if is_nonpos_int(b) && !(na && a > b) {
        // A pole of the series before it terminates.
        return f64_kernel();
    }
    if a == zero {
        return T::one();
    }
    if x == zero {
        return T::one();
    }
    if a == b {
        return exp_sc(x).value();
    }
    if na {
        // A polynomial: the series terminates.
        return match laguerre_recurrence((-a).approx_f64() as usize, b, x) {
            Some(v) if !v.m.is_nan() => v.value(),
            _ => f64_kernel(),
        };
    }
    match kummer(a, b, x) {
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
