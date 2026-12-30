//! Kummer's confluent hypergeometric function `M(a, b, x) = 1F1(a; b; x)` for real
//! arguments, written for the precision-adaptive scalar types.
//!
//! Written independently from DLMF chapter 13 (§13.2(i) the series, §13.2(vii) Kummer's
//! transformation 13.2.39, §13.7(i) the asymptotic expansion 13.7.2, §13.8(iii) Tricomi's
//! Bessel-function expansion 13.8.12); no code was translated and none of xsf's thresholds or
//! fixed term counts is used.
//!
//! * `x < 0`: `M(a, b, x) = e^x M(b - a, b, -x)` (13.2.39), so the argument `X = |x|` is
//!   positive.
//! * `X` large: the expansion `M(a, b, X) = e^X P + Q`, with
//!   `P = Γ(b)/Γ(a) X^(a-b) Σ (1-a)_s (b-a)_s / (s! X^s)` and
//!   `Q = Γ(b)/Γ(b-a) cos(πa) X^(-a) Σ (a)_s (a-b+1)_s / (s! (-X)^s)`, used only when the
//!   first sum reaches `Float::epsilon()` before its terms grow. For `x < 0` the products
//!   `e^X e^(-X)` never form: `M(a, b, x) = P' + e^(-X) Q'`.
//! * large negative `a`: Tricomi's convergent Bessel-function expansion (13.8.12) in
//!   `J_{b-1+n}(2 sqrt((b/2 - a) X))`, converging in `O(1)` terms without `O(|a|)` recurrences.
//! * otherwise the convergent series `Σ (a)_k X^k / ((b)_k k!)`, at most [`MAX_TERMS`] terms,
//!   or the contiguous recurrences / Taylor ODE integration where the series cancels.
//!
//! A negative integer `a` is a polynomial (an exactly terminating series), for `b < 0` by
//! [`kummer_polynomial`]; `a = b` is `e^x`.
//! Where neither the expansion nor the series converges within the term limit (large `|a|`
//! or `|b|` with moderate `X`, or `X` beyond 709 without the expansion), the `f64` kernel is
//! evaluated and converted (documented in the SciPy mapping table of the crate).
//!
//! Accuracy: a few `ε` times the cancellation of the series (`Σ|t| / |Σ t|`, small for
//! `b > a > 0` and `x < 0` after Kummer's transformation, large when `a > b` and `x < 0`).

use super::elementary::cospi;
use super::hyp2f1::{exp_sc, gamma_quotient, is_nonpos_int, pow_sc, rescale, Sc, MAX_TERMS};
use super::hyperu::{kummer_polynomial, kummer_sum, SUM_CANCELLATION};
use super::{div, ldexp, mul, sqrt};
use crate::real::{k, Real};

/// Longest degree of [`laguerre_recurrence`] (work `O(m)`).
pub(crate) const MAX_DEGREE: usize = 1 << 22;

/// Arguments above this are huge: sums and products of a few of them can overflow.
const HUGE: f64 = 1e150;
/// The unit of the coefficients of [`laguerre_recurrence`] for huge arguments.
const UNIT: f64 = f64::from_bits((1023 - 600) << 52); // 2^-600

fn is_huge<T: Real>(x: T) -> bool {
    x.abs().approx_f64() > HUGE
}

/// `M(-m, b, x)` for a non-negative integer `m` by the Laguerre recurrence in the degree,
/// `(b + n) M_(n+1) = (2n + b - x) M_n - n M_(n-1)` (DLMF 18.9.1 with `L_n^(b-1)(x) = (b)_n / n!
/// M_n`), `M_0 = 1`, `M_1 = 1 - x / b`: stable where the Kummer series cancels (work `O(m)`).
pub(crate) fn laguerre_recurrence<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    if m > MAX_DEGREE {
        return None;
    }
    let one = T::one();
    if m == 0 {
        return Some(Sc::new(one));
    }
    let mut e = 0i64;
    let mut f0 = one;
    // For huge arguments all coefficients in units of `1 / unit`: `b - x` can overflow (review of PR #382).
    let huge = is_huge(b) || is_huge(x);
    let unit = if huge { k::<T>(UNIT) } else { one };
    let difference = b * unit - x * unit;
    // `b - x` first where it can cancel: `1 - x / b` would lose the digits of an `x` next to `b`.
    let cancels = b.abs() > k(4.0 * m as f64);
    let mut f1 = if huge || cancels {
        div(difference, b * unit)
    } else {
        one - x / b
    };
    if !f1.is_finite() {
        return None; // `b = 0` (review of PR #115: `M_1` was returned as `-inf`)
    }
    for n in 1..m {
        let nf = k::<T>(n as f64);
        let den = b + nf;
        if den == T::zero() {
            return None;
        }
        let f2 = if huge {
            let nu = nf * unit;
            let v = Sc::new(mul(nu + nu + difference, f1) - mul(nu, f0));
            let v = v.over(Sc::new(den * unit));
            // The quotient can be as small as `1 / b`, a subnormal number.
            let up = (-v.e).clamp(0, 500);
            f1 = ldexp(f1, up as i32);
            e -= up;
            ldexp(v.m, (v.e + up).clamp(-3000, 3000) as i32)
        } else if cancels {
            (mul(nf + nf + difference, f1) - mul(nf, f0)) / den
        } else {
            (mul(nf + nf + b - x, f1) - mul(nf, f0)) / den
        };
        f0 = f1;
        f1 = f2;
        if !f1.is_finite() {
            return None;
        }
        rescale(&mut f0, &mut f1, &mut e);
    }
    Some(Sc { m: f1, e }.norm())
}

/// [`laguerre_recurrence`] with an estimate of its relative error in units of the last place: the error
/// of a run with a perturbation of one unit in every step, with fixed pseudo-random signs.
pub(super) fn laguerre_recurrence_checked<T: Real>(m: usize, b: T, x: T) -> Option<(Sc<T>, f64)> {
    let (bf, xf) = (b.approx_f64(), x.approx_f64());
    // Here `b` and `x` are negative: `b - x` does not overflow.
    let (mut f0, mut f1) = (1.0, (bf - xf) / bf);
    let cancels = bf.abs() > 4.0 * m as f64;
    let first = if cancels {
        f1.abs()
    } else {
        1.0 + (xf / bf).abs()
    };
    let (mut d0, mut d1) = (0.0, first);
    let mut seed = 1_u32;
    for n in 1..m {
        let nf = n as f64;
        let sum = if cancels {
            2.0 * nf + (bf - xf)
        } else {
            2.0 * nf + bf - xf
        };
        let (p, q) = (sum / (bf + nf), nf / (bf + nf));
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let sign = if seed >> 31 == 0 { 1.0 } else { -1.0 };
        let size = (p * f1).abs() + (q * f0).abs();
        (f0, f1) = (f1, p * f1 - q * f0);
        (d0, d1) = (d1, p * d1 - q * d0 + sign * size);
        let big = f0.abs().max(f1.abs()).max(d0.abs()).max(d1.abs());
        if !big.is_finite() {
            return None;
        }
        if !(1e-100..=1e100).contains(&big) {
            (f0, f1, d0, d1) = (f0 / big, f1 / big, d0 / big, d1 / big);
        }
    }
    let error = 2.0 + (d1 / f1).abs();
    Some((laguerre_recurrence(m, b, x)?, error))
}

/// `M(-m, b, x)`: for `b < 0` the recurrence in the degree is not always stable (#370), `None` if no
/// method is accurate.
fn polynomial<T: Real>(m: usize, b: T, x: T) -> Option<Sc<T>> {
    if m == 1 && b != T::zero() {
        // `1 - x / b` would lose the digits of an `x` next to `b`.
        let (b, x) = (Sc::new(b), Sc::new(-x));
        return Some(b.add(x).over(b));
    }
    // For huge arguments, also relative to `b`, the terms often do not cancel.
    if (is_huge(b) || is_huge(x) || !(x / b).abs().is_finite())
        && !is_nonpos_int(b)
        && let Some((sum, cancellation)) = kummer_sum(m, b, x)
        && cancellation <= SUM_CANCELLATION
    {
        return Some(sum);
    }
    // For an integer `b >= -m` the polynomial ends before the pole only if `b = -m`.
    if b < T::zero() && !(is_nonpos_int(b) && -b <= k(m as f64)) {
        kummer_polynomial(m, b, x)
    } else {
        laguerre_recurrence(m, b, x)
    }
}

/// The sums `Σ (a1)_s (a2)_s / (s! y^s)` of the asymptotic expansions: `Some((sum, error))` when the
/// terms reach `eps |sum|` before they grow (`strict`) or, for the subdominant sum, when they stop
/// decreasing, with the smallest term as the error.
///
/// Only inside the asymptotic regime (review of PR #115: `M(1, 100.5, 25)` was `5.4e28` for
/// `1.33`): a term counts as small only if the next one is smaller still (a small `a1` makes the
/// first term tiny while the later ones grow), and the subdominant sum must start to grow because of
/// `s`, at `s + 1 >= |y| / 2`, not because of `|a2| > |y|` from its first terms (then its terms never
/// bound its error).
fn asymptotic_sum<T: Real>(a1: T, a2: T, y: T, strict: bool) -> Option<(T, T)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut t = one;
    let mut sum = one;
    let mut prev = T::infinity();
    let mut smallest = one;
    let half_y = y.abs().approx_f64() * 0.5;
    for s in 0..2000usize {
        let sf = k::<T>(s as f64);
        let num = (a1 + sf) * (a2 + sf);
        if num == T::zero() {
            return Some((sum, T::zero()));
        }
        t = t * num / ((sf + one) * y);
        let at = t.abs();
        if !t.is_finite() || (at >= prev && s > 2) {
            // The terms have started to grow: the best truncation is behind us.
            let regime = (s as f64) + 1.0 >= half_y && smallest < one;
            return if strict || !regime {
                None
            } else {
                Some((sum, smallest))
            };
        }
        let next = ((a1 + sf + one) * (a2 + sf + one) / ((sf + k(2.0)) * y)).abs();
        if at <= eps * k(1.0 / 8.0) * sum.abs() && next < one {
            return Some((sum + t, at));
        }
        sum = sum + t;
        prev = at;
        smallest = smallest.min(at);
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

/// Longest recurrence in `a` or `b` of [`downward_recurrence`] and [`b_recurrence`].
const MAX_RECURRENCE: f64 = 4_194_304.0;

/// Maximum number of terms of Tricomi's Bessel-function expansion ([`tricomi_bessel`]).
const MAX_TRICOMI_TERMS: usize = 256;

/// Maximum cancellation (relative to the oscillation envelope) accepted from [`tricomi_bessel`].
const TRICOMI_MAX_CANC: f64 = 32.0;

/// `M(a, b, X)` for `X > 0`, `a < 0`, `kappa = b / 2 - a > 16`, `b` not a non-positive integer,
/// by Tricomi's convergent Bessel-function expansion (DLMF 13.8.12, Buchholz/Tricomi):
/// `M(a, b, X) = Γ(b) e^(X/2) (kappa X)^(-(b-1)/2) Σ_{n>=0} c_n J_{b-1+n}(2 sqrt(kappa X))`,
/// where `c_0 = 1`, `c_1 = 0`, `c_2 = (b / 2) alpha`, and
/// `n c_n = (n - 2 + b) alpha c_{n-2} - beta c_{n-3}` (`n >= 3`), with
/// `alpha = X / (4 kappa)` and `beta = X^(3/2) / (4 sqrt(kappa))`.
///
/// Converges in O(1) terms for large `|a|` when `beta` and `|b| alpha` are moderate, avoiding
/// the O(|a|) recurrences (and their `2^22` step cap and `f64` rounding drift; #138).
fn tricomi_bessel<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let zero = T::zero();
    let one = T::one();
    if !(a < zero && x > zero) || is_nonpos_int(b) || x.approx_f64() > 1e12 {
        return None;
    }
    let half = k::<T>(0.5);
    let kappa = b * half - a;
    let kf = kappa.approx_f64();
    if !kf.is_finite() || kf <= 16.0 {
        return None;
    }
    let xf = x.approx_f64();
    let sq = if kf > 1e150 || xf > 1e150 || kf < 1e-150 || xf < 1e-150 {
        mul(sqrt(kappa), sqrt(x))
    } else {
        sqrt(mul(kappa, x))
    };
    let w = sq + sq;
    let wf = w.approx_f64();
    if !wf.is_finite() || wf <= 0.0 {
        return None;
    }
    let u = div(x, w);
    let alpha = div(x, kappa) * k(0.25);
    let beta = mul(x * half, u);
    let (af, bf, betaf) = (alpha.approx_f64(), b.abs().approx_f64(), beta.approx_f64());
    if !(af.is_finite() && betaf.is_finite()) || betaf > 12.0 || bf * af > 6.0 {
        return None;
    }
    let nu = b - one;
    let j0 = super::bessel_jv::jv(nu, w);
    let j1 = super::bessel_jv::jv(nu + one, w);
    if !(j0.is_finite() && j1.is_finite()) || (j0 == zero && j1 == zero) {
        return None;
    }
    let amp = j0.abs().max(j1.abs());
    let rec_limit = 0.9 * wf;
    let nuf = nu.approx_f64();
    let can_recur_start = nuf.abs() <= rec_limit;
    let tiny = T::epsilon() * k(1.0 / 32.0);
    let two = k::<T>(2.0);

    let mut sum = j0;
    let mut abs_sum = j0.abs();
    let (mut c_m3, mut c_m2, mut c_m1) = (one, zero, mul(b * half, alpha));
    let (mut j_m2, mut j_m1) = (j0, j1);
    let mut small = 0usize;
    let mut converged = false;

    for n in 2..MAX_TRICOMI_TERMS {
        let nf = k::<T>(n as f64);
        let cn = if n == 2 {
            c_m1
        } else {
            let next = (mul(mul(nf - two + b, alpha), c_m2) - mul(beta, c_m3)) / nf;
            c_m3 = c_m2;
            c_m2 = c_m1;
            c_m1 = next;
            next
        };
        if !cn.is_finite() {
            return None;
        }
        let jn = if can_recur_start && (nuf + n as f64).abs() <= rec_limit {
            let mu = nu + k::<T>((n - 1) as f64);
            mul(div(two * mu, w), j_m1) - j_m2
        } else {
            super::bessel_jv::jv(nu + nf, w)
        };
        j_m2 = j_m1;
        j_m1 = jn;
        if !jn.is_finite() {
            return None;
        }
        let term = mul(cn, jn);
        sum = sum + term;
        abs_sum = abs_sum + term.abs();
        if !abs_sum.is_finite() {
            return None;
        }
        let scale = sum.abs().max(amp * k(1e-100));
        let bound = cn.abs() * amp.max(jn.abs());
        if n >= 3 && term.abs() <= tiny * scale && bound <= tiny * scale {
            small += 1;
            if small >= 3 {
                converged = true;
                break;
            }
        } else {
            small = 0;
        }
    }
    if !converged {
        return None;
    }
    let ref_amp = if wf >= 2.0 {
        sum.abs().max(amp)
    } else {
        sum.abs()
    };
    let canc = (abs_sum / ref_amp).approx_f64();
    if !canc.is_finite() || canc > TRICOMI_MAX_CANC {
        return None;
    }
    let pref = gamma_quotient(&[b], &[])
        .mul(exp_sc(x * half))
        .mul(pow_sc(sq, one - b));
    Some(pref.scale(sum))
}

/// The cancellation `Σ|t| / |Σ t|` of the series above which [`positive_argument`] does not use it
/// for a negative `a` with `b > 0` (the recurrence in `a` is then used), and for `b < 0`.
const SERIES_CANCELLATION: f64 = 16.0;

/// `Σ (a)_k X^k / ((b)_k k!)` as a scaled number, with its cancellation `Σ|t| / |Σ t|`; the terms,
/// the sum and the sum of the absolute terms share one binary exponent, so a sum beyond the range
/// of the type (`X` up to `MAX_TERMS` with `a` near `b`) is formed. `None` if the series does not
/// converge within [`MAX_TERMS`] terms.
pub(crate) fn series_sc<T: Real>(a: T, b: T, x: T) -> Option<(Sc<T>, f64)> {
    let eps = T::epsilon();
    let one = T::one();
    // The term `t 2^te` and the sums `sum 2^e`, `abs 2^e` have their own exponents: a term can fall
    // far below the sum and grow again (where `b + n` passes zero for `b < 0`).
    let mut t = one;
    let mut te = 0i64;
    let mut sum = one;
    let mut abs = one;
    let mut e = 0i64;
    // Past this index no factor changes sign and no factor `b + n` is near zero.
    let past = (-a).max(-b).approx_f64().max(0.0) + 2.0;
    // For `b < 0` the terms can grow again by up to `e^X`-like factors before `past`, so the series
    // is not ended before it.
    let must_pass = b < T::zero();
    let cap = MAX_TERMS as f64;
    if must_pass && past >= cap {
        return None;
    }
    let (af, bf, xf) = (a.approx_f64(), b.approx_f64(), x.approx_f64().abs());
    if bf > 0.0 && xf.is_finite() {
        let ratio_at = |n: f64| ((af + n) * xf / ((bf + n) * (n + 1.0))).abs();
        if af >= 0.0 && ratio_at(0.0) > 0.61 && ratio_at(cap - 1.0) > 0.61 {
            return None;
        }
        if af <= -cap && ratio_at(cap - 1.0) > 0.61 {
            return None;
        }
    }
    let tiny = eps * k(1.0 / 256.0);
    for n in 0..MAX_TERMS {
        let nf = k::<T>(n as f64);
        let num = a + nf;
        if num == T::zero() {
            break;
        }
        let ratio = num / ((b + nf) * (nf + one)) * x;
        t = t * ratio;
        if t == T::zero() || !t.is_finite() {
            return None;
        }
        let th = t.approx_f64().abs();
        if !(2f64.powi(-500)..=2f64.powi(500)).contains(&th) {
            let ex = th.log2().floor() as i32;
            t = ldexp(t, -ex);
            te += i64::from(ex);
        }
        let mut d = te - e;
        if d > 900 {
            // The term exceeds the running sums by more than `2^900`: rebase them onto its exponent
            // (`ldexp(t, d)` overflowed beyond `2^1024`, which ended the series as non-convergent;
            // review of PR #115). What the sums lose below `2^-900` of the term is negligible.
            sum = ldexp(sum, -(d as i32));
            abs = ldexp(abs, -(d as i32));
            e = te;
            d = 0;
        }
        let contrib = if d < -1100 {
            T::zero()
        } else {
            ldexp(t, d.min(1100) as i32)
        };
        sum = sum + contrib;
        abs = abs + contrib.abs();
        if !abs.is_finite() {
            return None;
        }
        let h = abs.approx_f64();
        if h > 1e250 {
            let ex = h.log2().floor() as i32;
            sum = ldexp(sum, -ex);
            abs = ldexp(abs, -ex);
            e += i64::from(ex);
        }
        let guard = if (n as f64) > past { one } else { k(1e-50) };
        let passed = !must_pass || (n as f64) > past;
        if passed && ratio.abs() <= k(0.6) && contrib.abs() <= tiny * guard * sum.abs() {
            break;
        }
        if n + 1 == MAX_TERMS {
            return None;
        }
    }
    let cancellation = (abs / sum.abs()).approx_f64();
    Some((Sc { m: sum, e }.norm(), cancellation))
}

/// Brings two scaled numbers to the exponent of the larger: `(m0, m1, e)`.
pub(super) fn common<T: Real>(f0: Sc<T>, f1: Sc<T>) -> (T, T, i64) {
    let e = if f0.m == T::zero() {
        f1.e
    } else if f1.m == T::zero() {
        f0.e
    } else {
        f0.e.max(f1.e)
    };
    let sh = |f: Sc<T>| {
        let d = e - f.e;
        if d > 2000 {
            T::zero()
        } else {
            ldexp(f.m, -(d as i32))
        }
    };
    (sh(f0), sh(f1), e)
}

/// `M(a, b, X)` for `a < 0` not an integer, `b > 0`, `X > 0` by the three-term recurrence in `a`
/// (DLMF 13.3.1, `(b - a) M(a - 1) + (2a - b + X) M(a) - a M(a + 1) = 0`) run downwards from the two
/// values `M(a0)`, `M(a0 + 1)` with `a0 = a + m` in `(0, 1)`, whose series have positive terms.
/// Where the recurrence is oscillatory (`X` below about `4 |a| + 2 b`) it is stable; elsewhere the
/// cancellation of the series is mild. Work `O(|a|)`.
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
    let (v0, _) = series_sc(a0, b, x)?;
    let (v1, _) = series_sc(a0 + one, b, x)?;
    let (mut f0, mut f1, mut e) = common(v0, v1);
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

/// `M(a, b, X)` for `b < 0` not an integer and `X > 0` by the three-term recurrence in `b`
/// (DLMF 13.3.2, `b (b - 1) M(b - 1) + b (1 - b - X) M(b) + X (b - a) M(b + 1) = 0`) run downwards
/// from `b0 = b + m` in `(0, 1]` and `b0 + 1`, whose values [`positive_argument`] gives. `M` is the
/// minimal solution of this recurrence as `b` grows, so the downward direction is stable. Work
/// `O(|b|)` and the work of the two start values.
fn b_recurrence<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    let m = (-b).approx_f64().ceil();
    if m.is_nan() || m > MAX_RECURRENCE || m < 1.0 {
        return None;
    }
    let b0 = b + k::<T>(m);
    if !(b0 > T::zero() && b0 <= one) {
        return None;
    }
    let v0 = positive_argument(a, b0, x)?;
    let v1 = positive_argument(a, b0 + one, x)?;
    // f0 = M(cur), f1 = M(cur + 1).
    let (mut f0, mut f1, mut e) = common(v0, v1);
    let mut cur = b0;
    for j in (0..m as usize).rev() {
        // `cur - 1` from `b` itself: `b0` has rounded the distance of `b` from an integer away.
        let below = b + k::<T>(j as f64);
        let den = cur * below;
        if den == T::zero() {
            return None;
        }
        let new = -(mul(cur * (-below - x), f0) + mul(x * (cur - a), f1)) / den;
        f1 = f0;
        f0 = new;
        cur = below;
        if !f0.is_finite() {
            return None;
        }
        rescale(&mut f0, &mut f1, &mut e);
    }
    Some(Sc { m: f0, e }.norm())
}

/// Longest backward recurrence of [`shifted_ratio`].
const MAX_MILLER: usize = 1 << 16;

/// `M(a + 1, b + 1, X) / M(a, b, X)` for `b < 0`, `X > 0`: `f_n = M(a + n, b + n, X)` satisfies
/// `B (B - 1) f_(n-1) = B (B - 1 - X) f_n + A X f_(n+1)` with `A = a + n`, `B = b + n` (from Kummer's
/// equation and `M' = (a/b) M(a + 1, b + 1)`, DLMF 13.2.1 and 13.3.15), and tends to `e^X` while
/// the other solutions grow like `Γ(B) X^(-n)`: `f` is minimal, and the recurrence run backwards
/// from `n = N` (Miller's algorithm) gives `f_1 / f_0`. `N` starts past the origin of `b + n` and is
/// doubled until the ratio repeats to `8 eps`.
fn shifted_ratio<T: Real>(a: T, b: T, x: T) -> Option<T> {
    let one = T::one();
    let run = |n_top: usize| -> Option<T> {
        let (mut f1, mut f0) = (T::zero(), one);
        for n in (1..=n_top).rev() {
            let nf = k::<T>(n as f64);
            let bb = b + nf;
            let den = bb * (bb - one);
            if den == T::zero() {
                return None;
            }
            let fm = (mul(bb * (bb - one - x), f0) + mul((a + nf) * x, f1)) / den;
            f1 = f0;
            f0 = fm;
            let h = f0.approx_f64().abs();
            if !h.is_finite() {
                return None;
            }
            if h > 1e150 {
                let ex = h.log2().floor() as i32;
                f0 = ldexp(f0, -ex);
                f1 = ldexp(f1, -ex);
            }
        }
        Some(f1 / f0)
    };
    // Past the origin of `b + n`, the other solutions outgrow `f` once `Γ(B) X^(-n)` does `e^X`:
    // about `e X` steps.
    let n0 = ((-b).approx_f64().max(0.0) + 64.0 + 3.0 * x.approx_f64()) as usize;
    if n0 > MAX_MILLER {
        return None;
    }
    let mut n = n0;
    let mut prev = run(n)?;
    let eps = T::epsilon().approx_f64();
    let mut diff = f64::INFINITY;
    for _ in 0..4 {
        n *= 2;
        let cur = run(n)?;
        diff = ((cur - prev) / cur).abs().approx_f64();
        prev = cur;
        if diff <= 8.0 * eps {
            return Some(cur);
        }
    }
    // The rounding noise of the recurrence (factors `1 / (B (B - 1))` near the origin of `B`) can stay
    // above `8 eps`: the value is accurate to that noise. A larger difference has not converged.
    (diff <= 1e6 * eps).then_some(prev)
}

/// `M(a, b, X)` for `a > 0`, `b < 0`, `X > 0` from the Wronskian (DLMF 13.2.33 with 13.3.15)
/// `W{M(a, b, z), z^(1-b) M(a - b + 1, 2 - b, z)} = (1 - b) z^(-b) e^z`, which gives
/// `M = (1 - b) e^X / [(1 - b) N + X (a - b + 1) / (2 - b) N3 - (a X / b) R N]` with `R` the ratio of
/// [`shifted_ratio`], `N = M(a - b + 1, 2 - b, X)` and `N3 = M(a - b + 2, 3 - b, X)` (positive
/// parameters: no cancellation). Used where the series cancels (`a X / |b|` large) and the
/// recurrence in `b` is unstable (`M` decreases towards `b`).
fn negative_b_wronskian<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    let two = k::<T>(2.0);
    let r = shifted_ratio(a, b, x)?;
    let n = positive_argument(a - b + one, two - b, x)?;
    let n3 = positive_argument(a - b + two, two + one - b, x)?;
    let c1 = (one - b) - a * x / b * r;
    let c3 = x * (a - b + one) / (two - b);
    let den = n.scale(c1).add(n3.scale(c3));
    if den.m == T::zero() || !den.m.is_finite() {
        return None;
    }
    let num = exp_sc(x).scale(one - b);
    Some(
        num.mul(
            Sc {
                m: one / den.m,
                e: -den.e,
            }
            .norm(),
        ),
    )
}

/// `M(a, b, X)` for `a < -1` and `X >= b` by recurrences run backwards from two values with positive
/// parameters, `M(a + s, b + t, X)` and `M(a + s - 1, b + t, X)` with `a + s` in `(1, 2)` and
/// `b + t > X` (series with positive terms): first in `a` alone (DLMF 13.3.1), then in `a` and `b`
/// together (`B (B - 1) M(A - 1, B - 1) = B (B - 1 - X) M(A, B) + A X M(A + 1, B + 1)`, from Kummer's
/// equation and DLMF 13.3.15), then in `b` alone (13.3.2), switching between the pairs with DLMF
/// 13.3.4, `(1 + a - b) M(a, b) - a M(a + 1, b) + (b - 1) M(a, b - 1) = 0`. Each phase runs in its
/// stable direction: in `a` for `a > 0`, in `a` and `b` for `a < 0 < b`, in `b` for `b < 0`. The
/// order of the phases and the lengths of the shifts follow Boost.Math 1.92
/// (`hypergeometric_1F1_backwards_recursion_on_b_for_negative_a` in
/// `boost/math/special_functions/detail/hypergeometric_1F1_recurrence.hpp`, J. Maddock, BSL-1.0);
/// the code is written from the DLMF relations. Work `O(|a| + X + |b|)`.
fn negative_a_recursion<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    let (af, bf, xf) = (a.approx_f64(), b.approx_f64(), x.approx_f64());
    if af >= -1.0 || af.is_nan() || xf < bf {
        return None;
    }
    let b_shift = (xf - bf).trunc() + 2.0;
    let mut a_shift = (-af).trunc();
    if a + k::<T>(a_shift) != T::zero() {
        a_shift += 2.0;
    }
    if b_shift > MAX_RECURRENCE || a_shift > MAX_RECURRENCE {
        return None;
    }
    let (b_shift, a_shift) = (b_shift as i64, a_shift as i64);
    let mut ab = if bf < 0.0 {
        (bf + b_shift as f64).trunc() as i64
    } else {
        b_shift
    };
    let mut lead = a_shift.min(3);
    if ab > a_shift - 3 {
        ab = (a_shift - 3).max(0);
    } else {
        lead = a_shift - ab;
    }
    let mut trail = b_shift - ab;
    if ab < 5 {
        if ab > 0 {
            lead += ab;
            trail += ab;
        }
        ab = 0;
        lead -= 1;
    }
    if trail == 0 && bf.abs() < 0.5 && ab > 0 {
        let d = ab.min(3);
        ab -= d;
        lead += d;
        trail += d;
    }
    let bt = b + k::<T>(b_shift as f64);
    let at = a + k::<T>(a_shift as f64);
    let (v1, c1) = series_sc(at, bt, x)?;
    let (v2, c2) = series_sc(at - one, bt, x)?;
    if c1 > SERIES_CANCELLATION || c2 > SERIES_CANCELLATION {
        return None;
    }
    // hi = M(cur + 1, bt), lo = M(cur, bt).
    let (mut lo, mut hi, mut e) = common(v2, v1);
    let mut cur = at - one;
    for _ in 0..lead {
        // (b - a) M(a - 1) = a M(a + 1) - (2a - b + X) M(a)
        let den = bt - cur;
        if den == T::zero() {
            return None;
        }
        let next = (mul(cur, hi) - mul(cur + cur - bt + x, lo)) / den;
        hi = lo;
        lo = next;
        cur = cur - one;
        if !lo.is_finite() {
            return None;
        }
        rescale(&mut lo, &mut hi, &mut e);
    }
    // Now hi = M(cur + 1, bt), lo = M(cur, bt).
    let (mut b_hi, mut b_lo);
    if ab > 0 {
        // lo <- M(cur, bt - 1) by 13.3.4 at (cur, bt).
        let lb = bt;
        let den = one - lb;
        let m = (mul(one + cur - lb, lo) - mul(cur, hi)) / den;
        // Joint pair: f0 = M(A, B) = m with (A, B) = (cur, bt - 1), f1 = M(A + 1, B + 1) = hi.
        let (mut f0, mut f1) = (m, hi);
        let (mut aa, mut bb) = (cur, bt - one);
        for j in (0..ab - 1).rev() {
            // `bb - 1`, from `b` itself: `bt` has rounded the distance of `b` from an integer away.
            let below = b + k::<T>((trail + j) as f64);
            let den = bb * below;
            if den == T::zero() {
                return None;
            }
            let next = (mul(bb * (below - x), f0) + mul(aa * x, f1)) / den;
            f1 = f0;
            f0 = next;
            aa = aa - one;
            bb = below;
            if !f0.is_finite() {
                return None;
            }
            rescale(&mut f0, &mut f1, &mut e);
        }
        // f0 = M(a, b + trail), f1 = M(a + 1, b + trail + 1); M(a, b + trail + 1) by 13.3.4.
        let lb = bb + one;
        let den = one + aa - lb;
        if den == T::zero() {
            return None;
        }
        let m = (mul(aa, f1) - mul(lb - one, f0)) / den;
        b_hi = m;
        b_lo = f0;
    } else {
        // M(a, bt - 1) by 13.3.4 from M(a + 1, bt) = hi, M(a, bt) = lo.
        let den = bt - one;
        if den == T::zero() {
            return None;
        }
        let m = (mul(cur, hi) - mul(one + cur - bt, lo)) / den;
        b_hi = lo;
        b_lo = m;
        trail -= 1;
    }
    // b_hi = M(a, cb + 1), b_lo = M(a, cb); run 13.3.2 downwards `trail` times.
    let mut cb = b + k::<T>(trail as f64);
    for j in (0..trail).rev() {
        let below = b + k::<T>(j as f64);
        let den = cb * below;
        if den == T::zero() {
            return None;
        }
        let next = -(mul(cb * (-below - x), b_lo) + mul(x * (cb - a), b_hi)) / den;
        b_hi = b_lo;
        b_lo = next;
        cb = below;
        if !b_lo.is_finite() {
            return None;
        }
        rescale(&mut b_lo, &mut b_hi, &mut e);
    }
    Some(Sc { m: b_lo, e }.norm())
}

/// Start point of [`ode`].
const ODE_START: f64 = 5.0;
/// `X` from which a cancelling series is replaced by [`ode`].
const ODE_FROM: f64 = 10.0;
/// Largest number of steps of [`ode`].
const ODE_MAX_STEPS: usize = 100_000;

/// `M(a, b, X)` by integrating Kummer's equation `z w'' + (b - z) w' - a w = 0` (DLMF 13.2.1) forward
/// from `z0 = ODE_START`, where `M` and `M' = (a / b) M(a + 1, b + 1)` (DLMF 13.3.15) come from
/// [`positive_argument`] without this function, to `X`. Each step sums the Taylor series of the
/// solution at `z`, whose coefficients follow from the equation:
/// `z (n+2)(n+1) c_(n+2) = -(n+1)(n + b - z) c_(n+1) + (n + a) c_n`. The step is at most `z / 2` (the
/// singularity at 0 bounds the radius of convergence) and `6 / w`, with `w = 1 + sqrt(|a| / z + 1/4)
/// + |b| / (2z)` the local rate of growth or oscillation of the solutions. `M` grows like `e^z`
/// unless `1 / Γ(a)` vanishes, so the forward direction is stable. Work `O(X + sqrt(|a| X))` steps.
fn ode<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let one = T::one();
    let z0 = k::<T>(ODE_START);
    if x <= z0 || x.is_nan() || b + one == T::zero() {
        return None;
    }
    let (af, bf, xf) = (a.abs().approx_f64(), b.abs().approx_f64(), x.approx_f64());
    // Lower bound on the step count: `h <= 6 / (1 + sqrt(|a| / z))`, so integrating `1 / h` from
    // `z0` to `x` needs at least `(xf - z0) / 6 + sqrt(|a|) * (sqrt(xf) - sqrt(z0)) / 3` steps.
    let est_steps = (xf - ODE_START) / 6.0 + af.sqrt() * (xf.sqrt() - ODE_START.sqrt()) / 3.0;
    if !est_steps.is_finite() || est_steps > (ODE_MAX_STEPS as f64) * 1.1 {
        return None;
    }
    let y0 = positive_argument_inner(a, b, z0, false, true)?;
    let d0 = positive_argument_inner(a + one, b + one, z0, false, true)?.scale(a / b);
    let (mut y, mut dy, mut e) = common(y0, d0);
    let eps = T::epsilon();
    let mut z = z0;
    for _ in 0..ODE_MAX_STEPS {
        if z >= x {
            return Some(Sc { m: y, e }.norm());
        }
        let zf = z.approx_f64();
        let w = 1.0 + (af / zf + 0.25).sqrt() + bf / (2.0 * zf);
        let hf = (0.5 * zf).min(6.0 / w);
        let last = zf + hf >= xf;
        let h = if last { x - z } else { k::<T>(hf) };
        // Taylor series of w(z + t) at t = h: value and derivative.
        let (mut c0, mut c1) = (y, dy);
        let mut sy = y + mul(dy, h);
        let mut sd = dy;
        let mut hp = h; // h^(n+1)
        let mut small = 0;
        for n in 0..2000usize {
            let nf = k::<T>(n as f64);
            let n1 = nf + one;
            let c2 = (mul(nf + a, c0) - mul(n1 * (nf + b - z), c1)) / (z * (nf + k(2.0)) * n1);
            let t = mul(c2, hp * h);
            sy = sy + t;
            sd = sd + mul(c2 * (nf + k(2.0)), hp);
            c0 = c1;
            c1 = c2;
            hp = hp * h;
            let scale = sy.abs().max(sd.abs() * h);
            if t.abs() <= eps * k(1.0 / 16.0) * scale
                && (c2 * hp).abs() <= eps * k(1.0 / 16.0) * scale
            {
                small += 1;
                if small >= 2 {
                    break;
                }
            } else {
                small = 0;
            }
            if !sy.is_finite() {
                return None;
            }
        }
        y = sy;
        dy = sd;
        z = if last { x } else { z + h };
        rescale(&mut y, &mut dy, &mut e);
    }
    None
}

/// Proves overflow of `M(a, b, X)` (after multiplying by `2^-x_bits` for Kummer's `e^-X`) when
/// `a > 0`, `X > 0`, `b` is not a non-positive integer, and every term past `n > max(0, -b) + 2`
/// has the same sign as the running sum and already exceeds `2^(2400 + x_bits)`.
///
/// Avoids wasting `MAX_TERMS` iterations in `series_sc` (or returning NaN from `chgm`) for huge
/// positive `a` like `hyp1f1(3e9, -2.5, 0.5) = -inf` or `hyp1f1(1e15, 2.5, 0.5) = +inf`.
fn positive_series_overflow<T: Real>(a: T, b: T, x: T, x_bits: i64) -> Option<Sc<T>> {
    let zero = T::zero();
    let one = T::one();
    if !(a > zero && x > zero) || is_nonpos_int(b) {
        return None;
    }
    let past = (-b).approx_f64().max(0.0) + 2.0;
    if past > 2000.0 {
        return None;
    }
    let limit = 2400_i64.saturating_add(x_bits.max(0));
    let mut t = one;
    let mut te = 0i64;
    let mut sum = one;
    let mut e = 0i64;
    for n in 0..2048usize {
        let nf = k::<T>(n as f64);
        let num = a + nf;
        let den = (b + nf) * (nf + one);
        // Form `num * x / den` in scaled arithmetic so huge `a * x` does not overflow.
        let step = Sc::new(num).mul(Sc::new(x)).mul({
            let sd = Sc::new(den);
            if sd.m == zero || !sd.m.is_finite() {
                return None;
            }
            Sc {
                m: one / sd.m,
                e: -sd.e,
            }
            .norm()
        });
        let nt = Sc { m: t, e: te }.mul(step);
        if nt.m == zero || !nt.m.is_finite() {
            return None;
        }
        t = nt.m;
        te = nt.e;
        let mut d = te - e;
        if d > 900 {
            sum = ldexp(sum, -(d.min(1100) as i32));
            e = te;
            d = 0;
        }
        let contrib = if d < -1100 {
            zero
        } else {
            ldexp(t, d.min(1100) as i32)
        };
        sum = sum + contrib;
        let h = sum.approx_f64().abs();
        if !h.is_finite() {
            return None;
        }
        if h > 1e200 {
            let ex = h.log2().floor() as i32;
            sum = ldexp(sum, -ex);
            e += i64::from(ex);
        }
        let same_sign = (sum > zero && t > zero) || (sum < zero && t < zero);
        if (n as f64) > past && same_sign && e > limit {
            return Some(Sc {
                m: T::infinity().copysign(sum),
                e: 0,
            });
        }
        if (n as f64) > past && step.e < 0 {
            // Terms are already shrinking: will not overflow further.
            return None;
        }
    }
    None
}

/// `M(a, b, X)` for `X > 0` (after Kummer's transformation), `b` not a non-positive integer, as a
/// scaled number; `None` where no algorithm applies.
fn positive_argument<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    positive_argument_inner(a, b, x, true, true)
}

/// [`positive_argument`] without [`ode`] (`allow_ode`) or without the asymptotic expansion
/// (`allow_asymptotic`: its truncation error is relative to `e^X P`, too large where the caller
/// multiplies by `e^(-X)`).
fn positive_argument_inner<T: Real>(
    a: T,
    b: T,
    x: T,
    allow_ode: bool,
    allow_asymptotic: bool,
) -> Option<Sc<T>> {
    if allow_asymptotic
        && x >= k(20.0)
        && let Some((p, q, qerr)) = asymptotic(a, b, x)
    {
        // The second sum is truncated at its smallest term, which is not always below `eps` of the
        // total (`M(2, 0.5, 25)` in double-double: 1e-23).
        let total = p.mul(exp_sc(x)).add(q);
        if qerr.value_rel(total) <= T::epsilon().approx_f64() {
            return Some(total);
        }
    }
    if is_nonpos_int(a) && (-a).approx_f64() <= 256.0 {
        // A small-degree polynomial.
        return polynomial((-a).approx_f64() as usize, b, x);
    }
    // For large negative `a` where the Kummer series would cancel heavily, try Tricomi's Bessel
    // expansion before summing up to `MAX_TERMS` series terms or running an O(|a|) recurrence (#138).
    let (af, bf, xf) = (a.approx_f64(), b.approx_f64(), x.approx_f64());
    if af < -64.0
        && (-af) * xf > 16.0 * (bf.abs() + 1.0)
        && let Some(v) = tricomi_bessel(a, b, x)
    {
        return Some(v);
    }
    if is_nonpos_int(a) {
        // Large-degree polynomial where Tricomi did not apply: up to `MAX_DEGREE`, else fall
        // through to `ode` / series.
        if let Some(v) = polynomial((-a).approx_f64() as usize, b, x) {
            return Some(v);
        }
    }
    let series = series_sc(a, b, x);
    if let Some((s, cancellation)) = series
        && cancellation <= SERIES_CANCELLATION
    {
        return Some(s);
    }
    if af < -16.0
        && let Some(v) = tricomi_bessel(a, b, x)
    {
        return Some(v);
    }
    let recurrence = if b > T::zero() {
        if a >= T::zero() {
            None
        } else if allow_ode && x >= k(ODE_FROM) && af < -4096.0 {
            ode(a, b, x)
                .or_else(|| negative_a_recursion(a, b, x))
                .or_else(|| downward_recurrence(a, b, x))
        } else if x >= b
            && let Some(v) = negative_a_recursion(a, b, x)
        {
            Some(v)
        } else if allow_ode && x >= k(ODE_FROM) {
            ode(a, b, x).or_else(|| downward_recurrence(a, b, x))
        } else {
            downward_recurrence(a, b, x)
        }
    } else if a > T::zero() {
        negative_b_wronskian(a, b, x).or_else(|| b_recurrence(a, b, x))
    } else if allow_ode && x >= k(ODE_FROM) && af < -4096.0 {
        ode(a, b, x)
            .or_else(|| negative_a_recursion(a, b, x))
            .or_else(|| b_recurrence(a, b, x))
    } else {
        negative_a_recursion(a, b, x).or_else(|| b_recurrence(a, b, x))
    };
    match (recurrence, series) {
        (Some(r), Some((s, cancellation))) => {
            // The series is accurate to `cancellation eps` relative: where that is a useful bound,
            // a recurrence value outside it is unstable, and the series answers.
            let bound = cancellation * T::epsilon().approx_f64() * 64.0;
            let diff = r.add(Sc { m: -s.m, e: s.e }).value_rel(s);
            if bound < 1e-2 && (diff.is_nan() || diff > bound) {
                Some(s)
            } else {
                Some(r)
            }
        }
        (Some(r), None) => Some(r),
        (None, s) => s.map(|(s, _)| s),
    }
}

/// `M(a, b, X)` for `X > 0` as a scaled number (for [`super::hyperu`]); `None` where no algorithm
/// applies.
pub(crate) fn hyp1f1_positive_sc<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    if is_nonpos_int(b) || x.is_nan() || x <= T::zero() {
        return None;
    }
    if a == T::zero() {
        return Some(Sc::new(T::one()));
    }
    positive_argument(a, b, x)
}

/// `M(a, b, x)` as a scaled number, or `None`.
fn kummer<T: Real>(a: T, b: T, x: T) -> Option<Sc<T>> {
    let neg = x < T::zero();
    let xx = x.abs();
    let ap = if neg { b - a } else { a };
    if neg
        && xx >= k(20.0)
        && let Some((p, q, qerr)) = asymptotic(ap, b, xx)
    {
        // M(a, b, -X) = P' + e^(-X) Q', where `e^(-X) Q` must be accurate to `eps` of the sum. Scaled
        // (an overflowing `P` made the unscaled test `<= inf` pass: `M(499.5, 500.5, -25)` was `inf`
        // for `1.5e-11`), and against the sum, which `P` and `e^(-X) Q` can cancel to.
        let e = exp_sc(-xx);
        let total = p.add(q.mul(e));
        let err = qerr.mul(e);
        let accurate = err.value_rel(total) <= T::epsilon().approx_f64() / 8.0
            || total.m == T::zero() && err.m == T::zero();
        if accurate {
            return Some(total);
        }
    }
    if ap > T::zero() && ap.approx_f64() > 1e5 {
        let xxf = xx.approx_f64();
        let x_bits = if neg {
            if xxf > 1e12 {
                i64::MAX / 2
            } else {
                (xxf / core::f64::consts::LN_2).ceil() as i64
            }
        } else {
            0
        };
        if x_bits < i64::MAX / 4
            && ap.approx_f64() * xxf > 1e6
            && let Some(ov) = positive_series_overflow(ap, b, xx, x_bits)
        {
            return Some(ov);
        }
    }
    let sc = positive_argument_inner(ap, b, xx, true, !neg)?;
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
    let nb = is_nonpos_int(b);
    if nb && !(na && a > b) {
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
    if na && (nb || (-a).approx_f64() <= 256.0 || (b < zero && x < zero)) {
        // A polynomial ending before a pole of `b`, or of small degree.
        let m = (-a).approx_f64() as usize;
        let other = || {
            let v = if nb { None } else { kummer(a, b, x) };
            v.filter(|v| !v.m.is_nan())
                .or_else(|| laguerre_recurrence(m, b, x))
        };
        return match polynomial(m, b, x).or_else(other) {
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
