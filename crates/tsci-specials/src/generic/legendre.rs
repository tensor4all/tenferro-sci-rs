//! Legendre functions of integer degree and order, precision-adaptive: the
//! associated Legendre function `P_n^m` (unnormalized and normalized), the
//! spherical Legendre function, `pmv` of an integer degree and the functions
//! of the second kind `Q_n` and `Q_n^m` with their derivatives.
//!
//! Written from the NIST Digital Library of Mathematical Functions (DLMF),
//! chapter 14; no code was translated.
//!
//! * `P_n^m` (DLMF 14.10.3): the diagonal `P_m^m = (-1)^m (2m - 1)!! (1 -
//!   x^2)^(m/2)` (DLMF 14.7.15; no phase for `x > 1`, 14.7.16) by its two-term
//!   recurrence in `m`, then the three-term recurrence in `n`. A negative order
//!   has its own diagonal recurrence (a factor `1 / (2j (2j - 2))` per step), so
//!   no factorial ratio is formed. The normalized function carries the factor
//!   `sqrt((2n + 1)(n - m)! / (2 (n + m)!))` and the spherical one in addition
//!   `1 / sqrt(2 pi)`, built into the recurrences.
//! * `Q_n` (DLMF 14.10.3): forward recurrence from `Q_0 = ln|(1 + x)/(1 - x)| / 2`
//!   for `|x| < 1` and for small `n acosh|x|` (the error grows like `exp(2 n acosh|x|)`),
//!   otherwise Miller's backward recurrence from a start index `n + 40 / acosh|x|`
//!   (`n + 20 / acosh|x|` in `f64`) normalized by `Q_0`. For `1/2 <= |x| < 2` (`|x| != 1`)
//!   both are written for the differences `n (Q_(n-1) - Q_n)`, which need only the exact
//!   `1 - |x|` or `|x| - 1`. `Q_n' = n (Q_(n-1) - x Q_n) / (1 - x^2)` (14.10.5).
//! * `Q_n^m` from `Q_n^0` and `Q_n^1 = -n (Q_(n-1) - x Q_n) / sqrt(|1 - x^2|)` by
//!   the recurrence in the order (14.10.6), which is stable upward because
//!   `P_n^m` vanishes for `m > n`.
//!
//! Terms are kept as a mantissa and a binary exponent, so a diagonal element
//! that underflows while the result does not is still correct, and `Q_n^m`
//! carries a binary exponent through the order recurrence and derivative so
//! intermediate overflow or underflow of `Q_n^0` neither corrupts representable
//! entries nor flips the sign of overflowing ones.

use super::orthogonal::{Pair, Sc};
use super::orthogonal_real::{normalized, product};
use super::regular_solution::hyp2f1_unit_scaled;
use super::{add, div, ldexp, mul, sqrt};
use crate::real::{k, Real, Strategy};

/// Normalize `m * 2^e` when a nonzero finite mantissa leaves `[2^-200, 2^200]`.
#[inline]
fn norm_sc<T: Real>(m: T, e: i64) -> Sc<T> {
    let a = m.abs().approx_f64();
    if a == 0.0 {
        Sc { m, e: 0 }
    } else if a.is_finite() && !(2.0_f64.powi(-200)..=2.0_f64.powi(200)).contains(&a) {
        let ex = a.log2().floor() as i64;
        Sc {
            m: ldexp(m, (-ex) as i32),
            e: e + ex,
        }
    } else {
        Sc { m, e }
    }
}

#[inline]
fn sc_mul<T: Real>(u: Sc<T>, v: Sc<T>) -> Sc<T> {
    norm_sc(mul(u.m, v.m), u.e + v.e)
}

#[inline]
fn sc_div<T: Real>(u: Sc<T>, v: Sc<T>) -> Sc<T> {
    norm_sc(div(u.m, v.m), u.e - v.e)
}

#[inline]
fn sc_neg<T: Real>(mut u: Sc<T>) -> Sc<T> {
    u.m = -u.m;
    u
}

#[inline]
fn sc_add<T: Real>(mut u: Sc<T>, mut v: Sc<T>) -> Sc<T> {
    if !u.m.is_finite() || !v.m.is_finite() {
        return Sc {
            m: add(u.value(), v.value()),
            e: 0,
        };
    }
    if u.m == T::zero() && v.m == T::zero() {
        return Sc { m: u.m + v.m, e: 0 };
    }
    if u.m == T::zero() {
        return v;
    }
    if v.m == T::zero() {
        return u;
    }
    if u.e == v.e {
        return norm_sc(add(u.m, v.m), u.e);
    }
    if u.e < v.e {
        core::mem::swap(&mut u, &mut v);
    }
    let de = u.e - v.e;
    if de > 600 {
        u
    } else {
        norm_sc(add(u.m, ldexp(v.m, -(de as i32))), u.e)
    }
}

/// `v / (1 - x^2)` in scaled form, also where `x^2` overflows.
fn over_one_minus_sq_sc<T: Real>(v: Sc<T>, x: T) -> Sc<T> {
    if x.abs().approx_f64() < HUGE {
        sc_div(v, norm_sc(one_minus_sq(x), 0))
    } else {
        sc_div(
            sc_div(v, norm_sc(T::one() - x, 0)),
            norm_sc(T::one() + x, 0),
        )
    }
}

fn two<T: Real>() -> T {
    k::<T>(2.0)
}

/// Exact small integer as `T`.
fn int<T: Real>(v: i64) -> T {
    k::<T>(v as f64)
}

/// `(1 - z)(1 + z)`, without the cancellation of `1 - z^2` next to `|z| = 1`.
fn one_minus_sq<T: Real>(z: T) -> T {
    (T::one() - z) * (T::one() + z)
}

/// Where the square of the argument may overflow.
pub(crate) const HUGE: f64 = 3.273390607896142e150; // 2^500

/// `v / (1 - x^2)`, also where `x^2` overflows.
fn over_one_minus_sq<T: Real>(v: T, x: T) -> T {
    if x.abs().approx_f64() < HUGE {
        v / one_minus_sq(x)
    } else {
        div(div(v, T::one() - x), T::one() + x)
    }
}

/// `P_n^m(z)` at `z = +-1`.
fn pm1<T: Real>(norm: bool, n: i64, m: i32, z: T) -> T {
    if m != 0 {
        return T::zero();
    }
    let one = T::one();
    let mut res = if z >= T::zero() || n % 2 == 0 {
        one
    } else {
        -one
    };
    if norm {
        res = res * sqrt(int::<T>(2 * n + 1) / two::<T>());
    }
    res
}

/// `P_n^m(z)` for real `z`. `outside` selects the function for `|z| > 1`
/// (xsf branch cut 3: NaN for `z < 1`), otherwise the Ferrers function (NaN
/// for `|z| > 1`). `norm` selects the normalized function. NaN for `n < 0`.
pub(crate) fn assoc_legendre_p<T: Real>(norm: bool, n: i32, m: i32, z: T, outside: bool) -> T {
    let n = i64::from(n);
    let m_abs = i64::from(m.unsigned_abs());
    if n < 0 {
        return T::nan();
    }
    if m_abs > n {
        return T::zero();
    }
    if z.abs() == T::one() {
        return pm1(norm, n, m, z);
    }
    let one = T::one();
    let s2 = one_minus_sq(z);
    let m_neg = m < 0;

    // The first two terms of the diagonal.
    let w = if outside {
        sqrt(z - one) * sqrt(z + one)
    } else {
        let w = -sqrt(s2);
        if m_neg {
            -w
        } else {
            w
        }
    };
    let (r0, r1) = if norm {
        (one / sqrt(two::<T>()), sqrt(k::<T>(3.0)) * w / two::<T>())
    } else if m_neg {
        (one, w / two::<T>())
    } else {
        (one, w)
    };
    let bcs = if outside { -one } else { one };
    let mut d = Pair::new(r0, r1);
    for kk in 2..=m_abs {
        let fac = if norm {
            bcs * sqrt(int::<T>((2 * kk + 1) * (2 * kk - 1)) / int::<T>(4 * kk * (kk - 1)))
        } else if m_neg {
            bcs / int::<T>((2 * kk) * (2 * kk - 2))
        } else {
            bcs * int::<T>((2 * kk - 1) * (2 * kk - 3))
        };
        // The second coefficient is zero but propagates a NaN of the seed.
        let next = mul(fac * s2, d.a) + T::zero() * d.b;
        d.push(next);
    }
    let diag = if m_abs == 0 { d.a } else { d.b };
    if n == m_abs {
        return Sc { m: diag, e: d.e }.value();
    }

    // The recurrence in the degree.
    let mf = i64::from(m);
    let fac = if norm {
        sqrt(int::<T>(2 * m_abs + 3))
    } else {
        // (2 |m| + 1) / (|m| + 1 - m)
        int::<T>(2 * m_abs + 1) / int::<T>(m_abs + 1 - mf)
    };
    let mut p = Pair::new(diag, fac * z * diag);
    p.e += d.e;
    for j in (m_abs + 2)..=n {
        let (c0, c1) = if norm {
            // sqrt((2j+1) ((j-1)^2 - m^2) / ((2j-3) (j^2 - m^2))) and
            // sqrt((2j+1) (4 (j-1)^2 - 1) / ((2j-3) (j^2 - m^2)))
            let den = int::<T>(2 * j - 3) * int::<T>(j - mf) * int::<T>(j + mf);
            let a = int::<T>(2 * j + 1) * int::<T>(j - 1 - mf) * int::<T>(j - 1 + mf);
            let b = int::<T>(2 * j + 1) * int::<T>(2 * j - 3) * int::<T>(2 * j - 1);
            (-sqrt(a / den), sqrt(b / den))
        } else {
            (
                -int::<T>(j + mf - 1) / int::<T>(j - mf),
                int::<T>(2 * j - 1) / int::<T>(j - mf),
            )
        };
        let next = mul(c0, p.a) + mul(c1 * z, p.b);
        p.push(next);
    }
    Sc { m: p.b, e: p.e }.value()
}

/// The normalized spherical Legendre function of integer degree and order.
pub(crate) fn sph_legendre_p<T: Real>(n: i32, m: i32, theta: T) -> T {
    let n = i64::from(n);
    let m_abs = i64::from(m.unsigned_abs());
    if n < 0 {
        return T::nan();
    }
    if m_abs > n {
        return T::zero();
    }
    let one = T::one();
    let s = theta.sin();
    let c = theta.cos();
    let pi = T::PI();

    let r0 = one / (two::<T>() * sqrt(pi));
    let mut r1 = -sqrt(k::<T>(3.0)) / (two::<T>() * sqrt(two::<T>() * pi));
    if m < 0 {
        r1 = -r1;
    }
    let r1 = r1 * s.abs();
    let mut d = Pair::new(r0, r1);
    for kk in 2..=m_abs {
        let fac = sqrt(int::<T>((2 * kk + 1) * (2 * kk - 1)) / int::<T>(4 * kk * (kk - 1)));
        let next = mul(fac * s * s, d.a) + T::zero() * d.b;
        d.push(next);
    }
    let diag = if m_abs == 0 { d.a } else { d.b };
    if n == m_abs {
        return Sc { m: diag, e: d.e }.value();
    }
    let mf = i64::from(m);
    let mut p = Pair::new(diag, sqrt(int::<T>(2 * m_abs + 3)) * c * diag);
    p.e += d.e;
    for j in (m_abs + 2)..=n {
        let den = int::<T>(2 * j - 3) * int::<T>(j - mf) * int::<T>(j + mf);
        let a = int::<T>(2 * j + 1) * int::<T>(j - 1 - mf) * int::<T>(j - 1 + mf);
        let b = int::<T>(2 * j + 1) * int::<T>(2 * j - 3) * int::<T>(2 * j - 1);
        let next = mul(-sqrt(a / den), p.a) + mul(sqrt(b / den) * c, p.b);
        p.push(next);
    }
    Sc { m: p.b, e: p.e }.value()
}

/// `Q_0(x) = ln|(1 + x)/(1 - x)| / 2` without cancellation, for real `x != +-1`.
fn lq0<T: Real>(x: T) -> T {
    let ax = x.abs();
    let t = if ax < T::one() {
        two::<T>() * ax / (T::one() - ax)
    } else {
        two::<T>() / (ax - T::one())
    };
    let q = super::elementary::log1p(t) / two::<T>();
    if x < T::zero() {
        -q
    } else {
        q
    }
}

/// `acosh|x|` in `f64`, for `|x| > 1`.
fn acosh_f64(x: f64) -> f64 {
    let ax = x.abs();
    (ax + (ax * ax - 1.0).sqrt()).ln()
}

/// The largest `n acosh|x|` for which `Q_n(x)` takes the forward recurrence, whose error grows
/// like `exp(2 n acosh|x|)`. Double-double has digits to spare; `f64` keeps the factor below 3.
fn forward_limit<T: Real>() -> f64 {
    match T::STRATEGY {
        Strategy::F64Kernels => 0.5,
        Strategy::Adaptive => 2.0,
    }
}

/// Half of the exponent `E` by which the dominant solution has to grow between degree `n` and
/// the start of the backward recurrence, so that the truncation error `exp(-E)` is below the
/// rounding error of `T`.
fn miller_half_exponent<T: Real>() -> f64 {
    match T::STRATEGY {
        Strategy::F64Kernels => 20.0,
        Strategy::Adaptive => 40.0,
    }
}

#[inline]
fn in_safe_range<T: Real>(v: T) -> bool {
    let a = v.abs().approx_f64();
    a == 0.0 || (a.is_finite() && (2.0_f64.powi(-400)..=2.0_f64.powi(400)).contains(&a))
}

#[inline]
fn coef_in_range<T: Real>(v: T) -> bool {
    let a = v.abs().approx_f64();
    a == 0.0 || (a.is_finite() && (2.0_f64.powi(-200)..=2.0_f64.powi(200)).contains(&a))
}

/// [`q_values`] for `|x| < 1` or `n == 0`.
fn q_values_inside<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
    let one = T::one();
    if n == 0 || x.abs() < k(0.5) {
        let mut q = vec![T::zero(); n + 1];
        q[0] = lq0(x);
        if n >= 1 {
            q[1] = x * q[0] - one;
        }
        for j in 2..=n {
            let jf = k::<T>(j as f64);
            q[j] = (mul((two::<T>() * jf - one) * x, q[j - 1]) - mul(jf - one, q[j - 2])) / jf;
        }
        let g = weighted_derivative(x, &q);
        return (q, g);
    }
    let (mut q, mut g) = q_values_inside_near_one(x.abs(), n);
    if x < T::zero() {
        q.iter_mut().step_by(2).for_each(|v| *v = -*v);
        g.iter_mut().skip(1).step_by(2).for_each(|v| *v = -*v);
    }
    (q, g)
}

/// `Q_k(x)` and `k (Q_(k-1)(x) - x Q_k(x))` (the derivative times `1 - x^2`; `0` for `k = 0`) for
/// `k = 0..=n`, `x` finite with `|x| != 1`.
fn q_values<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
    if x.abs() < T::one() || n == 0 {
        return q_values_inside(x, n);
    }
    // Q_k(-x) = (-1)^(k+1) Q_k(x)
    let ax = x.abs();
    let (mut q, mut g) = if ax < two() {
        q_values_near_one(ax, n)
    } else {
        q_values_backward(ax, n)
    };
    if x < T::zero() {
        q.iter_mut().step_by(2).for_each(|v| *v = -*v);
        g.iter_mut().skip(1).step_by(2).for_each(|v| *v = -*v);
    }
    (q, g)
}

/// Scaled variant of [`q_values`] preserving binary exponents across underflow.
fn q_values_sc<T: Real>(x: T, n: usize) -> (Vec<Sc<T>>, Vec<Sc<T>>) {
    if x.abs() < T::one() || n == 0 {
        let (q, g) = q_values_inside(x, n);
        return (
            q.into_iter().map(|v| norm_sc(v, 0)).collect(),
            g.into_iter().map(|v| norm_sc(v, 0)).collect(),
        );
    }
    let ax = x.abs();
    let (mut q, mut g) = if ax < two() {
        q_values_near_one_sc(ax, n)
    } else {
        q_values_backward_sc(ax, n)
    };
    if x < T::zero() {
        q.iter_mut().step_by(2).for_each(|v| v.m = -v.m);
        g.iter_mut().skip(1).step_by(2).for_each(|v| v.m = -v.m);
    }
    (q, g)
}

/// `k (Q_(k-1) - x Q_k)` from the values.
fn weighted_derivative<T: Real>(x: T, q: &[T]) -> Vec<T> {
    let mut g = vec![T::zero(); q.len()];
    for j in 1..q.len() {
        g[j] = mul(k::<T>(j as f64), q[j - 1] - x * q[j]);
    }
    g
}

/// [`q_values`] for `1/2 <= x < 1`, by the recurrence of the differences `E_k = k (Q_(k-1) - Q_k)`:
/// `E_(k+1) = E_k + (2k + 1) (1 - x) Q_k`. Using exact `1 - x` avoids the `n^2` phase/value error growth
/// of `(2k + 1) x Q_k` and avoids cancelling `Q_(k-1) - x Q_k` in `g_k` near `x = 1`.
fn q_values_inside_near_one<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
    let one = T::one();
    let d = one - x;
    let q0 = lq0(x);
    let mut q = vec![T::zero(); n + 1];
    let mut g = vec![T::zero(); n + 1];
    let mut e = one + mul(d, q0);
    q[0] = q0;
    for j in 1..=n {
        let jf = k::<T>(j as f64);
        q[j] = q[j - 1] - e / jf;
        g[j] = e + mul(jf * d, q[j]);
        e = e + mul((two::<T>() * jf + one) * d, q[j]);
    }
    (q, g)
}

/// Forward difference recurrence for `1 < x < 2` when `n acosh x <= forward_limit`.
fn q_values_near_one_forward<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
    let one = T::one();
    let d = x - one;
    let q0 = lq0(x);
    let mut q = vec![T::zero(); n + 1];
    let mut g = vec![T::zero(); n + 1];
    let mut e = one - mul(d, q0);
    q[0] = q0;
    for j in 1..=n {
        let jf = k::<T>(j as f64);
        q[j] = q[j - 1] - e / jf;
        g[j] = e - mul(jf * d, q[j]);
        e = e - mul((two::<T>() * jf + one) * d, q[j]);
    }
    (q, g)
}

/// Unnormalized Miller difference recurrence for `1 < x < 2` (`n acosh x > forward_limit`).
fn q_values_near_one_miller<T: Real>(x: T, n: usize, ach: f64) -> (T, Vec<T>, Vec<T>, Vec<i64>) {
    let one = T::one();
    let d = x - one;
    let q0 = lq0(x);
    let mut q = vec![T::zero(); n + 1];
    let mut g = vec![T::zero(); n + 1];
    let start = n + (miller_half_exponent::<T>() / ach).ceil() as usize + 5;
    let mut expo = vec![0_i64; n + 1];
    let mut p = Pair::new(k::<T>(start as f64 + 1.0), one);
    for j in (0..=start).rev() {
        let jf = k::<T>(j as f64);
        // `p.a` is E_(j+1).
        p.a = p.a + mul((two::<T>() * jf + one) * d, p.b);
        if j <= n {
            q[j] = p.b;
            g[j] = p.a - mul(jf * d, p.b);
            expo[j] = p.e;
        }
        if j > 0 {
            p.b = p.b + p.a / jf;
            p.renorm();
        }
    }
    g[0] = T::zero();
    (q0, q, g, expo)
}

/// [`q_values`] for `1 < x < 2`, by the recurrence of the differences `E_k = k (Q_(k-1) - Q_k) >
/// 0`: `E_(k+1) = E_k - (2k + 1) (x - 1) Q_k`. The rounding of `(2k + 1) x Q_k` in the three-term
/// recurrence acts like a perturbation of `x`, which costs a factor of up to about `n^2` next to
/// 1; here `x - 1` is exact. Backward, every term is positive.
fn q_values_near_one<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
    let ach = acosh_f64(x.approx_f64());
    if n as f64 * ach <= forward_limit::<T>() {
        return q_values_near_one_forward(x, n);
    }
    let (q0, mut q, mut g, expo) = q_values_near_one_miller(x, n, ach);
    let (m0, e0) = (q[0], expo[0]);
    for j in 0..=n {
        let ex = (expo[j] - e0).clamp(-3000, 3000) as i32;
        q[j] = ldexp(mul(q0, div(q[j], m0)), ex);
        g[j] = ldexp(mul(q0, div(g[j], m0)), ex);
    }
    g[0] = T::zero();
    (q, g)
}

fn q_values_near_one_sc<T: Real>(x: T, n: usize) -> (Vec<Sc<T>>, Vec<Sc<T>>) {
    let ach = acosh_f64(x.approx_f64());
    if n as f64 * ach <= forward_limit::<T>() {
        let (q, g) = q_values_near_one_forward(x, n);
        return (
            q.into_iter().map(|v| norm_sc(v, 0)).collect(),
            g.into_iter().map(|v| norm_sc(v, 0)).collect(),
        );
    }
    let (q0, q, g, expo) = q_values_near_one_miller(x, n, ach);
    scale_outside_sc(q0, &q, &g, &expo, &expo)
}

/// Unnormalized Miller recurrence for `x >= 2`, with scaling `2^s` when `x >= HUGE`.
fn q_values_backward_raw<T: Real>(x: T, n: usize) -> (T, Vec<T>, Vec<T>, Vec<i64>, Vec<i64>) {
    let one = T::one();
    let q0 = lq0(x);
    let ach = acosh_f64(x.approx_f64());
    let start = n + (miller_half_exponent::<T>() / ach).ceil() as usize + 5;
    // With x = xs 2^s the recurrence is for u_j = 2^(s j) q_j, so that no product overflows.
    let s: i32 = if x.approx_f64() < HUGE { 0 } else { 600 };
    let xs = ldexp(x, -s);
    let shrink = k::<T>(2.0_f64.powi(-2 * s));
    let mut q = vec![T::zero(); n + 1];
    let mut g = vec![T::zero(); n + 1];
    let mut eq = vec![0_i64; n + 1];
    let mut eg = vec![0_i64; n + 1];
    let mut p = Pair::new(T::zero(), one);
    for j in (1..=start).rev() {
        let jf = k::<T>(j as f64);
        // q_(j-1) = ((2j + 1) x q_j - (j + 1) q_(j+1)) / j
        let next = (mul((two::<T>() * jf + one) * xs, p.b) - mul((jf + one) * shrink, p.a)) / jf;
        p.push(next);
        // The pair is (u_j, u_(j-1)).
        if j <= n {
            g[j] = mul(jf, p.b - mul(xs, p.a));
        }
        if j - 1 <= n {
            q[j - 1] = p.b;
            let e_shifted = p.e - i64::from(s) * (j - 1) as i64;
            eq[j - 1] = e_shifted;
            if j <= n {
                eg[j] = e_shifted;
            }
        }
    }
    (q0, q, g, eq, eg)
}

fn scale_outside_sc<T: Real>(
    q0: T,
    q: &[T],
    g: &[T],
    eq: &[i64],
    eg: &[i64],
) -> (Vec<Sc<T>>, Vec<Sc<T>>) {
    let n = q.len() - 1;
    let q0_sc = norm_sc(q0, 0);
    let m0_sc = norm_sc(q[0], eq[0]);
    let mut q_sc = vec![Sc { m: T::zero(), e: 0 }; n + 1];
    let mut g_sc = vec![Sc { m: T::zero(), e: 0 }; n + 1];
    for j in 0..=n {
        q_sc[j] = sc_mul(q0_sc, sc_div(norm_sc(q[j], eq[j]), m0_sc));
    }
    for j in 1..=n {
        g_sc[j] = sc_mul(q0_sc, sc_div(norm_sc(g[j], eg[j]), m0_sc));
    }
    (q_sc, g_sc)
}

/// [`q_values`] for `x >= 2`: Miller's algorithm, backward from a start index beyond which the
/// dominant solution has grown enough, normalized by `Q_0`.
fn q_values_backward<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
    let (q0, mut q, mut g, eq, eg) = q_values_backward_raw(x, n);
    let (m0, e0) = (q[0], eq[0]);
    let scaled = |v: T, e: i64| ldexp(mul(q0, div(v, m0)), (e - e0).clamp(-3000, 3000) as i32);
    for j in (1..=n).rev() {
        g[j] = scaled(g[j], eg[j]);
    }
    for j in 0..=n {
        q[j] = scaled(q[j], eq[j]);
    }
    (q, g)
}

fn q_values_backward_sc<T: Real>(x: T, n: usize) -> (Vec<Sc<T>>, Vec<Sc<T>>) {
    let (q0, q, g, eq, eg) = q_values_backward_raw(x, n);
    scale_outside_sc(q0, &q, &g, &eq, &eg)
}

/// `Q_n(x)` and `Q_n'(x)` for `n = 0..qn.len()`, `x` finite. At `x = +-1` the
/// values are infinite and the derivatives NaN.
pub(crate) fn lqn<T: Real>(x: T, qn: &mut [T], qd: &mut [T]) {
    let n = qn.len() - 1;
    if x.abs() == T::one() {
        // Q_j(1) = +inf, Q_j(-1) = (-1)^(j+1) inf; the derivative has opposite infinities on
        // the two sides of the point.
        for j in 0..=n {
            qn[j] = if x > T::zero() || j % 2 == 1 {
                T::infinity()
            } else {
                -T::infinity()
            };
            qd[j] = T::nan();
        }
        return;
    }
    let (q, g) = q_values(x, n);
    qn[..=n].copy_from_slice(&q);
    qd[0] = over_one_minus_sq(T::one(), x);
    for j in 1..=n {
        qd[j] = over_one_minus_sq(g[j], x);
    }
}

/// Compute one column `j` of `lqmn` using scaled [`Sc`] arithmetic so intermediate overflow or
/// underflow never corrupts the sign or representable result.
#[allow(clippy::too_many_arguments)]
fn lqmn_col_sc<T: Real>(
    j: usize,
    mmax: usize,
    nmax: usize,
    ls: T,
    qj: Sc<T>,
    gj: Sc<T>,
    xq_sc: Sc<T>,
    x_over_xq: Sc<T>,
    one_over_omsq: Sc<T>,
    x_over_omsq: Sc<T>,
    inv_neg_xq: Sc<T>,
    qm: &mut [T],
    qd: &mut [T],
) {
    let w = nmax + 1;
    let one = T::one();
    let zero = T::zero();
    let jf = k::<T>(j as f64);

    let deriv = |ord: usize, prev: Sc<T>, curr: Sc<T>| -> Sc<T> {
        let fi = k::<T>(ord as f64);
        let t1 = sc_mul(Sc { m: fi, e: 0 }, sc_mul(x_over_omsq, curr));
        let t2 = if prev.m == zero || (jf - fi + one) == zero {
            Sc { m: zero, e: 0 }
        } else {
            sc_mul(
                sc_div(
                    Sc {
                        m: (fi + jf) * (jf - fi + one),
                        e: 0,
                    },
                    xq_sc,
                ),
                prev,
            )
        };
        sc_add(t1, t2)
    };

    let mut q_prev = qj;
    qm[j] = q_prev.value();
    qd[j] = if j == 0 {
        one_over_omsq.value()
    } else {
        sc_mul(gj, one_over_omsq).value()
    };
    if mmax == 0 {
        return;
    }
    let mut q_curr = if j == 0 {
        inv_neg_xq
    } else {
        sc_div(sc_neg(gj), xq_sc)
    };
    qm[w + j] = q_curr.value();
    qd[w + j] = deriv(1, q_prev, q_curr).value();

    // Q_n^(i+2) = -2 (i + 1) x / xq Q_n^(i+1) - ls (n - i)(n + i + 1) Q_n^i
    for i in 0..mmax.saturating_sub(1) {
        let fi = k::<T>(i as f64);
        let a = sc_mul(
            Sc {
                m: -two::<T>() * (fi + one),
                e: 0,
            },
            sc_mul(x_over_xq, q_curr),
        );
        let b = if j == i || q_prev.m == zero {
            Sc { m: zero, e: 0 }
        } else {
            sc_mul(
                Sc {
                    m: ls * (jf - fi) * (jf + fi + one),
                    e: 0,
                },
                q_prev,
            )
        };
        let q_next = sc_add(a, sc_neg(b));
        qm[(i + 2) * w + j] = q_next.value();
        q_prev = q_curr;
        q_curr = q_next;
        qd[(i + 2) * w + j] = deriv(i + 2, q_prev, q_curr).value();
    }
}

/// `Q_n^m(x)` and its derivative for `m = 0..=mmax`, `n = 0..=nmax`, row-major with
/// `nmax + 1` columns, `x` finite. At `x = +-1` the values are infinite and the derivatives NaN.
pub(crate) fn lqmn<T: Real>(x: T, mmax: usize, nmax: usize, qm: &mut [T], qd: &mut [T]) {
    let w = nmax + 1;
    let one = T::one();
    if x.abs() == one {
        // Q_j^i(1) = (-1)^i inf, Q_j^i(-1) = (-1)^(j+1) inf; the derivatives are NaN.
        for i in 0..=mmax {
            for j in 0..=nmax {
                let negative = if x > T::zero() {
                    i % 2 == 1
                } else {
                    j % 2 == 0
                };
                qm[i * w + j] = if negative {
                    -T::infinity()
                } else {
                    T::infinity()
                };
                qd[i * w + j] = T::nan();
            }
        }
        return;
    }
    let zero = T::zero();
    let outside = x.abs() > one;
    let ls = if outside { -one } else { one };
    let fast_x = x.abs().approx_f64() < HUGE;
    let xq = if fast_x {
        sqrt(ls * one_minus_sq(x))
    } else {
        // sqrt(x^2 - 1) to more than the precision of `T`
        x.abs()
    };
    let xq_sc = norm_sc(xq, 0);
    let x_sc = norm_sc(x, 0);
    let x_over_xq_sc = sc_div(x_sc, xq_sc);
    let one_over_omsq_sc = over_one_minus_sq_sc(Sc { m: one, e: 0 }, x);
    let x_over_omsq_sc = sc_mul(x_sc, one_over_omsq_sc);
    let inv_neg_xq_sc = sc_div(Sc { m: -one, e: 0 }, xq_sc);

    if fast_x {
        let inv_xq = one / xq;
        let x_over_xq = div(x, xq);
        let one_over_omsq = over_one_minus_sq(one, x);
        let x_over_omsq = over_one_minus_sq(x, x);
        if coef_in_range(inv_xq)
            && coef_in_range(x_over_xq)
            && coef_in_range(one_over_omsq)
            && coef_in_range(x_over_omsq)
        {
            let (q, g) = q_values(x, nmax);
            let outside_ok = !outside
                || (q[nmax].abs().approx_f64() >= 2.0_f64.powi(-900)
                    && (nmax == 0 || g[nmax].abs().approx_f64() >= 2.0_f64.powi(-900)));
            if outside_ok {
                let inv_neg_xq = -inv_xq;
                for j in 0..=nmax {
                    let jf = k::<T>(j as f64);
                    let mut q_prev = q[j];
                    let d0 = if j == 0 {
                        one_over_omsq
                    } else {
                        mul(g[j], one_over_omsq)
                    };
                    let mut ok = in_safe_range(q_prev) && in_safe_range(d0);
                    if ok {
                        qm[j] = q_prev;
                        qd[j] = d0;
                    }
                    if ok && mmax >= 1 {
                        let mut q_curr = if j == 0 {
                            inv_neg_xq
                        } else {
                            mul(-g[j], inv_xq)
                        };
                        let d1 = add(
                            mul(x_over_omsq, q_curr),
                            if j == 0 {
                                zero
                            } else {
                                mul(k::<T>((1 + j as i64) as f64) * jf * inv_xq, q_prev)
                            },
                        );
                        ok = in_safe_range(q_curr) && in_safe_range(d1);
                        if ok {
                            qm[w + j] = q_curr;
                            qd[w + j] = d1;
                            for i in 0..mmax.saturating_sub(1) {
                                let fi = k::<T>(i as f64);
                                let a = mul(-two::<T>() * (fi + one) * x_over_xq, q_curr);
                                let b = if j == i {
                                    zero
                                } else {
                                    mul(ls * (jf - fi) * (jf + fi + one), q_prev)
                                };
                                let q_next = add(a, -b);
                                let fi_d = fi + two::<T>();
                                let t1 = mul(fi_d * x_over_omsq, q_next);
                                let t2 = if j + 1 == i + 2 {
                                    zero
                                } else {
                                    mul((fi_d + jf) * (jf - fi_d + one) * inv_xq, q_curr)
                                };
                                let d_next = add(t1, t2);
                                if !(in_safe_range(q_next) && in_safe_range(d_next)) {
                                    ok = false;
                                    break;
                                }
                                qm[(i + 2) * w + j] = q_next;
                                qd[(i + 2) * w + j] = d_next;
                                q_prev = q_curr;
                                q_curr = q_next;
                            }
                        }
                    }
                    if !ok {
                        lqmn_col_sc(
                            j,
                            mmax,
                            nmax,
                            ls,
                            norm_sc(q[j], 0),
                            norm_sc(g[j], 0),
                            xq_sc,
                            x_over_xq_sc,
                            one_over_omsq_sc,
                            x_over_omsq_sc,
                            inv_neg_xq_sc,
                            qm,
                            qd,
                        );
                    }
                }
                return;
            }
        }
    }

    let (q_sc, g_sc) = q_values_sc(x, nmax);
    for j in 0..=nmax {
        lqmn_col_sc(
            j,
            mmax,
            nmax,
            ls,
            q_sc[j],
            g_sc[j],
            xq_sc,
            x_over_xq_sc,
            one_over_omsq_sc,
            x_over_omsq_sc,
            inv_neg_xq_sc,
            qm,
            qd,
        );
    }
}

/// `P_v^m(x)` of integer order and degree, as xsf's `pmv` defines it: `None` where
/// the arguments are not finite integers in range (the caller takes the `f64`
/// kernel). `m = 0` is the Legendre polynomial `P_v(x)` for every `x`; `m != 0`
/// is the Ferrers function, NaN for `|x| > 1` (xsf takes `sqrt(1 - x^2)`) and for a
/// negative order beyond the degree (where xsf does not apply DLMF 14.9.3).
pub(crate) fn pmv_int<T: Real>(m: T, v: T, x: T) -> Option<T> {
    let lim = 2.0_f64.powi(31);
    let (mf, vf) = (m.approx_f64(), v.approx_f64());
    if !(m.is_finite() && v.is_finite() && x.is_finite())
        || m != m.floor()
        || v != v.floor()
        || mf.abs() >= lim
        || vf.abs() >= lim
    {
        return None;
    }
    let vx = if vf < 0.0 { -vf - 1.0 } else { vf } as i64;
    let mi = mf as i64;
    if mi < 0 && vx + mi < 0 {
        return Some(T::nan());
    }
    if mi == 0 {
        return Some(super::orthogonal::legendre(vx, x));
    }
    if x.abs() > T::one() {
        return Some(T::nan());
    }
    Some(assoc_legendre_p(false, vx as i32, mi as i32, x, false))
}

/// Largest `|m|` treated by [`pmv_real`], whose prefactor is a product of `|m|` terms.
const MAX_ORDER: f64 = 1e6;

/// `P_v^m(x)` of integer order and a degree that is not an integer, for `-1 < x < 1`; `None`
/// elsewhere.
///
/// DLMF 14.3.1: `P_v^(-M)(x) = ((1 - x)/(1 + x))^(M/2) / M! 2F1(-v, v + 1; M + 1; (1 - x)/2)` for
/// `M = |m|`, and `P_v^M = (-1)^M prod_(j=1..M) (v + j)(v + 1 - j) P_v^(-M)` (14.9.3). No Gamma
/// function is formed, and the series is not expanded about `x = -1`, where the coefficients
/// have poles at the integer degrees.
pub(crate) fn pmv_real<T: Real>(m: T, v: T, x: T) -> Option<T> {
    let one = T::one();
    if !(m.is_finite() && v.is_finite() && x.abs() < one)
        || m != m.floor()
        || v == v.floor()
        || m.abs().approx_f64() > MAX_ORDER
    {
        return None;
    }
    // P_(-v-1) = P_v (14.9.5)
    let v = if v < -k::<T>(0.5) { -v - one } else { v };
    // Neither `1 + x` nor the ratio of the two distances need be in the range where the arithmetic
    // is accurate: `x` may have a tiny low word.
    let (z, w2) = ((one - x) / two::<T>(), one + x);
    let w = Sc { m: w2, e: -1 };
    let mut s = hyp2f1_unit_scaled(-v, v + one, m.abs() + one, z, w);
    let t = sqrt(one - x) / sqrt(w2);
    let mut times = |f: T| s = normalized(product(s, normalized(Sc { m: f, e: 0 })));
    for j in 1..=m.abs().approx_f64() as i64 {
        let jf = int::<T>(j);
        times(t / jf);
        if m > T::zero() {
            // The second factor is `v`, possibly tiny, at `j = 1`.
            times(-(v + jf));
            times(v - (jf - one));
        }
    }
    Some(s.value())
}
