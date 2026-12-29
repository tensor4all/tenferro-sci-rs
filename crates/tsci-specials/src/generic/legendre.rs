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
//! that underflows while the result does not is still correct.

use super::orthogonal::{Pair, Sc};
use super::orthogonal_real::{normalized, product};
use super::regular_solution::hyp2f1_unit_scaled;
use super::{div, ldexp, mul, sqrt};
use crate::real::{k, Real, Strategy};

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

/// `Q_k(x)` and `k (Q_(k-1)(x) - x Q_k(x))` (the derivative times `1 - x^2`; `0` for `k = 0`) for
/// `k = 0..=n`, `x` finite with `|x| != 1`.
fn q_values<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
    let one = T::one();
    if x.abs() < one || n == 0 {
        let (mut q, mut g) = if n == 0 || x.abs() < k(0.5) {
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
        } else {
            q_values_inside_near_one(x.abs(), n)
        };
        if x < T::zero() {
            q.iter_mut().step_by(2).for_each(|v| *v = -*v);
            g.iter_mut().skip(1).step_by(2).for_each(|v| *v = -*v);
        }
        return (q, g);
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

/// [`q_values`] for `1 < x < 2`, by the recurrence of the differences `E_k = k (Q_(k-1) - Q_k) >
/// 0`: `E_(k+1) = E_k - (2k + 1) (x - 1) Q_k`. The rounding of `(2k + 1) x Q_k` in the three-term
/// recurrence acts like a perturbation of `x`, which costs a factor of up to about `n^2` next to
/// 1; here `x - 1` is exact. Backward, every term is positive.
fn q_values_near_one<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
    let one = T::one();
    let d = x - one;
    let q0 = lq0(x);
    let mut q = vec![T::zero(); n + 1];
    let mut g = vec![T::zero(); n + 1];
    let ach = acosh_f64(x.approx_f64());
    if n as f64 * ach <= forward_limit::<T>() {
        let mut e = one - mul(d, q0);
        q[0] = q0;
        for j in 1..=n {
            let jf = k::<T>(j as f64);
            q[j] = q[j - 1] - e / jf;
            g[j] = e - mul(jf * d, q[j]);
            e = e - mul((two::<T>() * jf + one) * d, q[j]);
        }
        return (q, g);
    }
    // Miller's algorithm, as in `q_values_backward`; the pair is (E_j, Q_j).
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
    let (m0, e0) = (q[0], expo[0]);
    for j in 0..=n {
        let ex = (expo[j] - e0).clamp(-3000, 3000) as i32;
        q[j] = ldexp(mul(q0, div(q[j], m0)), ex);
        g[j] = ldexp(mul(q0, div(g[j], m0)), ex);
    }
    g[0] = T::zero();
    (q, g)
}

/// [`q_values`] for `x >= 2`: Miller's algorithm, backward from a start index beyond which the
/// dominant solution has grown enough, normalized by `Q_0`. The derivative is formed from the
/// scaled values, before `Q_k` can underflow.
fn q_values_backward<T: Real>(x: T, n: usize) -> (Vec<T>, Vec<T>) {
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
    let mut expo = vec![0_i64; n + 1];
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
            expo[j - 1] = p.e;
        }
    }
    let (m0, e0) = (q[0], expo[0]);
    let scaled = |v: T, e: i64| ldexp(mul(q0, div(v, m0)), (e - e0).clamp(-3000, 3000) as i32);
    let shift = |j: usize| i64::from(s) * j as i64;
    // g_j was formed together with u_(j-1)
    for j in (1..=n).rev() {
        g[j] = scaled(g[j], expo[j - 1] - shift(j - 1));
    }
    for j in 0..=n {
        q[j] = scaled(q[j], expo[j] - shift(j));
    }
    (q, g)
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
    let outside = x.abs() > one;
    let ls = if outside { -one } else { one };
    let xq = if x.abs().approx_f64() < HUGE {
        sqrt(ls * one_minus_sq(x))
    } else {
        // sqrt(x^2 - 1) to more than the precision of `T`
        x.abs()
    };
    let (q, g) = q_values(x, nmax);

    // Rows 0 and 1.
    qm[..=nmax].copy_from_slice(&q);
    if mmax >= 1 {
        qm[w] = -one / xq;
        for j in 1..=nmax {
            qm[w + j] = -g[j] / xq;
        }
    }
    // Q_n^(i+2) = -2 (i + 1) x / xq Q_n^(i+1) - ls (n - i)(n + i + 1) Q_n^i
    for i in 0..mmax.saturating_sub(1) {
        let fi = k::<T>(i as f64);
        for j in 0..=nmax {
            let jf = k::<T>(j as f64);
            let a = mul(-two::<T>() * (fi + one) * div(x, xq), qm[(i + 1) * w + j]);
            let b = if j == i && qm[i * w + j].is_infinite() {
                T::zero()
            } else {
                mul(ls * (jf - fi) * (jf + fi + one), qm[i * w + j])
            };
            let diff = a - b;
            qm[(i + 2) * w + j] = if diff.is_nan() && a.is_infinite() {
                a
            } else {
                diff
            };
        }
    }

    // Derivatives.
    qd[0] = over_one_minus_sq(one, x);
    for j in 1..=nmax {
        qd[j] = over_one_minus_sq(g[j], x);
    }
    for i in 1..=mmax {
        let fi = k::<T>(i as f64);
        for j in 0..=nmax {
            let jf = k::<T>(j as f64);
            let t1 = mul(fi * over_one_minus_sq(x, x), qm[i * w + j]);
            let t2 = if j + 1 == i && qm[(i - 1) * w + j].is_infinite() {
                T::zero()
            } else {
                mul(div((fi + jf) * (jf - fi + one), xq), qm[(i - 1) * w + j])
            };
            let sum = t1 + t2;
            qd[i * w + j] = if sum.is_nan() && t1.is_infinite() {
                t1
            } else {
                sum
            };
        }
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
