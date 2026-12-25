//! Spherical Bessel functions `j_n`, `y_n`, `i_n = i_n^(1)`, `k_n` of integer order `n >= 0` and
//! their derivatives, in the caller's arithmetic (#13).
//!
//! Written independently from the NIST DLMF, chapter 10; nothing is translated from xsf. With
//! `ν = n + 1/2` and `x > 0`:
//!
//! * **Power series** (DLMF 10.53.1-2) for `j_n` and `i_n` where `x² <= 2n + 3`: each term is at
//!   most half the one before, so the alternating sum does not cancel. The prefactor
//!   `x^n/(2n+1)!!` carries its own binary exponent.
//! * **Upward recurrence** (10.51.1) from the closed forms (10.49.3, 10.49.5) for `j_n` where
//!   `n <= x` (both solutions have the same size there) and for `y_n` and `k_n` (dominant
//!   solutions). The recurrence of `k_n` runs on `exp(x) k_n(x)`.
//! * **Miller's backward recurrence** (§10.74(iv)) for `j_n` where `x < n`, normalised by the
//!   larger of `j_0` and `j_1`; for `i_n` the ratios `i_k/i_(k-1) = 1/((2k+1)/x + i_(k+1)/i_k)`
//!   by the same recurrence, multiplied onto `i_0 = sinh(x)/x` (all terms positive).
//! * **Large orders**, with work independent of `n`: `j_n` and `y_n` from the Debye and Airy-type
//!   expansions of `J_ν` and `Y_ν` from [`JY_LARGE`] on, `i_n` and `k_n` from Debye's expansions
//!   of `I_ν` and `K_ν` from [`IK_LARGE`] on (`bessel/debye.rs`).
//! * **Riccati–Bessel functions** `x j_i`, `x y_i` for all orders up to `n` (#102) in one pass of
//!   the same recurrences ([`riccati_j`], [`riccati_y`]).
//!
//! The derivatives use the form of 10.51.2 and 10.51.5 whose two terms do not cancel where the
//! function is monotonic, and the differentiated series in the series region.

use super::bessel::{ik_debye, jv_large, unscale_exp, Modified};
use super::reduce::reduce_2pi;
use super::{add, div, div_tiny, ldexp, mul, sqrt};
use crate::real::{k, Real};

/// `j_n` and `y_n` use the expansions for large orders from here on.
const JY_LARGE: i64 = 16_384;
/// `i_n` and `k_n` use Debye's expansions from here on.
const IK_LARGE: i64 = 1000;
/// `n + 1/2` is an `f64` for `n` below this; from here on `j_n` and `y_n` are NaN for `x >= n/10`
/// (they underflow and overflow below).
const JY_MAX: i64 = 1 << 52;
/// `i_n(x)` overflows for `n <= IK_LARGE` above this `x` (`x - n²/(2x) - ln(2x) > 1700`).
const I_OVERFLOW: f64 = 2000.0;

/// `m` as `T`, for `0 <= m < 2^53`.
fn int<T: Real>(m: i64) -> T {
    k(m as f64)
}

/// `n` as `T`, both words of it.
fn order<T: Real>(n: i64) -> T {
    let hi = n as f64;
    T::from_dd(hi, (i128::from(n) - hi as i128) as f64)
}

/// `v` or `-v`.
fn signed<T: Real>(negative: bool, v: T) -> T {
    if negative {
        -v
    } else {
        v
    }
}

/// `v n/x`, 0 for an underflowed `v` (`n/x` can overflow there).
fn over_x<T: Real>(n: i64, v: T, x: T) -> T {
    if v == T::zero() {
        v
    } else {
        mul(v, div(order(n), x))
    }
}

fn odd(n: i64) -> bool {
    n & 1 == 1
}

/// `(sin x, cos x)`, the double-double argument reduced exactly.
fn sin_cos<T: Real>(x: T) -> (T, T) {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => x.sin_cos(),
        crate::Strategy::Adaptive => reduce_2pi(x).sin_cos(),
    }
}

/// [`sin_cos`] with a relatively accurate sine for small `x > 0` (the reduction has an absolute
/// error).
fn sin_cos_relative<T: Real>(x: T) -> (T, T) {
    if x < T::one() {
        x.sin_cos()
    } else {
        sin_cos(x)
    }
}

/// `sqrt(π/(2x))`, the factor of `J_ν`, `Y_ν`, `I_ν`, `K_ν` (10.47.3-9).
fn factor<T: Real>(x: T) -> T {
    div(sqrt(T::FRAC_PI_2()), sqrt(x))
}

/// Whether the power series is used (`x² <= 2n + 3`).
fn use_series<T: Real>(n: i64, x: T) -> bool {
    let xf = x.approx_f64();
    xf * xf <= 2.0 * n as f64 + 3.0
}

/// The power series of `j_n` (`sign = -1`) or `i_n` (`sign = 1`), or of its derivative (`n >= 1`):
/// `x^n/(2n+1)!! Σ_m c_m`, `c_m = c_(m-1) sign (x²/2)/(m (2n + 2m + 1))`; the derivative has
/// `x^(n-1)` and `(n + 2m) c_m`.
fn series<T: Real>(n: i64, x: T, sign: f64, derivative: bool) -> T {
    // The prefactor as `p 2^e`. Factors below `x/3 < 1/2` or, for `x` above 1, first growing and
    // then falling; it stays below `exp(x)`, `x < 182`.
    let small = k::<T>(2.0_f64.powi(-400));
    let up = 2.0_f64.powi(600);
    // A tiny `x` keeps its low word in the products as `x 2^600`.
    let (xs, ex) = if x < small { (x * k(up), -600) } else { (x, 0) };
    let mut p = T::one();
    let mut e = 0;
    let powers = if derivative { n - 1 } else { n };
    for j in 1..=powers {
        p = p * xs / int(2 * j + 1);
        e += ex;
        if p < small {
            p = p * k(up);
            e -= 600;
        }
        if e < -2400 {
            // Below `2^-1800`, and the remaining factors are below 1 (for `x > 1` the product
            // only falls below 1 where they are).
            return T::zero();
        }
    }
    if derivative {
        p = p / int(2 * n + 1);
    }
    let z = x * x * k(0.5 * sign);
    let mut c = T::one();
    let weight = |m: i64| if derivative { int(n + 2 * m) } else { T::one() };
    let mut sum = weight(0);
    let mut m = 0;
    loop {
        m += 1;
        c = c * z / (int::<T>(m) * int(2 * (n + m) + 1));
        let term = c * weight(m);
        sum = sum + term;
        if term.abs() <= T::epsilon() * k(0.125) * sum.abs() {
            break;
        }
    }
    ldexp(p * sum, e)
}

/// The order `m > n` at which a backward recurrence started with `f_(m+1) = 0` has forgotten the
/// other solution at `n`: the product of the squared ratios of successive minimal solutions,
/// `1/(a + sqrt(a² + sign))` with `a = (k + 1/2)/x`, is below the unit roundoff.
fn miller_start<T: Real>(n: i64, x: f64, sign: f64) -> i64 {
    let goal = T::epsilon().approx_f64().log2() - 8.0;
    let mut bits = 0.0;
    let mut m = n + 1;
    while bits > goal {
        m += 1;
        let a = (m as f64 + 0.5) / x;
        bits -= 2.0 * (a + (a * a + sign).max(0.0).sqrt()).log2().max(0.0);
    }
    m
}

/// `(j_n(x), j_(n+1)(x))` for `x > 0`.
fn j_pair<T: Real>(n: i64, x: T) -> (T, T) {
    if n >= JY_MAX {
        let v = if x < k(0.1 * n as f64) {
            T::zero()
        } else {
            T::nan()
        };
        return (v, v);
    }
    if n >= JY_LARGE {
        let f = factor(x);
        let j = |m: i64| mul(jv_large(order::<T>(m) + k(0.5), x, T::zero()).0, f);
        return (j(n), j(n + 1));
    }
    let (s, c) = sin_cos(x);
    let j0 = div(s, x);
    // Not used for `x` below 1.7, where it cancels.
    let j1 = div(j0 - c, x);
    if x >= int(n) {
        let (mut a, mut b) = (j0, j1);
        for i in 1..=n {
            let next = div(int::<T>(2 * i + 1) * b, x) - a;
            a = b;
            b = next;
        }
        return (a, b);
    }
    let big = k::<T>(2.0_f64.powi(400));
    let down = k::<T>(2.0_f64.powi(-400));
    let (mut above, mut f) = (T::zero(), T::one());
    let mut saved = (T::zero(), T::zero());
    // Scalings by `2^-400` since the pair was saved.
    let mut e = 0;
    for i in (1..=miller_start::<T>(n, x.approx_f64(), -1.0)).rev() {
        if i == n {
            saved = (f, above);
            e = 0;
        }
        let below = int::<T>(2 * i + 1) * f / x - above;
        above = f;
        f = below;
        if f.abs() > big {
            f = f * down;
            above = above * down;
            e -= 400;
        }
    }
    // f = C j_0, above = C j_1; the zeros of j_0 and j_1 are apart.
    let norm = if f.abs() >= above.abs() {
        j0 / f
    } else {
        j1 / above
    };
    let value = |v: T| ldexp(v * norm, e);
    (value(saved.0), value(saved.1))
}

/// `(y_(n-1)(x), y_n(x))` for `x > 0` (the first is unspecified for `n = 0`).
fn y_pair<T: Real>(n: i64, x: T) -> (T, T) {
    if n >= JY_MAX {
        let v = if x < k(0.1 * n as f64) {
            T::neg_infinity()
        } else {
            T::nan()
        };
        return (v, v);
    }
    if n > JY_LARGE {
        // The factor goes in as the weight: `Y_ν` can overflow where `y_n` does not.
        let f = factor(x);
        let y = |m: i64| jv_large(order::<T>(m) + k(0.5), x, f).1;
        return (y(n - 1), y(n));
    }
    let (s, c) = sin_cos(x);
    let y0 = -div_tiny(c, x);
    if n == 0 || y0.is_infinite() {
        return (y0, y0);
    }
    let (mut a, mut b) = (y0, div_tiny(y0 - s, x));
    let down = k::<T>(2.0_f64.powi(-64));
    let up = k::<T>(2.0_f64.powi(64));
    for i in 1..n {
        if b.is_infinite() {
            return (b, b);
        }
        let step = |a: T, b: T| add(div_tiny(mul(int(2 * i + 1), b), x), -a);
        let mut next = step(a, b);
        if !next.is_finite() {
            // The product can overflow where the difference does not.
            next = mul(step(a * down, b * down), up);
        }
        a = b;
        b = next;
    }
    (a, b)
}

/// `(i_n(x), i_(n+1)(x))` for `x > 0`.
fn i_pair<T: Real>(n: i64, x: T) -> (T, T) {
    if n >= IK_LARGE {
        let f = factor(x);
        // `n + 1` can be `2^63`.
        let n = n.unsigned_abs();
        let i = |m: u64| {
            let (v, q) = ik_debye(m, true, Modified::I, x);
            ldexp(mul(v, f), q)
        };
        return (i(n), i(n + 1));
    }
    if x > k(I_OVERFLOW) {
        return (T::infinity(), T::infinity());
    }
    let mut r = T::zero();
    // `p 2^e` is the product of the ratios up to `n`.
    let (mut p, mut e, mut last) = (T::one(), 0, T::zero());
    for i in (1..=miller_start::<T>(n, x.approx_f64(), 1.0)).rev() {
        r = (int::<T>(2 * i + 1) / x + r).recip();
        if i == n + 1 {
            last = r;
        } else if i <= n {
            p = p * r;
            if p < k(2.0_f64.powi(-400)) {
                p = p * k(2.0_f64.powi(400));
                e -= 400;
            }
        }
    }
    // exp(-x) i_0(x).
    let i0 = -super::elementary::expm1(-(x + x)) / (x + x);
    let v = p * i0;
    (unscale_exp(v, e, -x), unscale_exp(v * last, e, -x))
}

/// `(k_(n-1)(x), k_n(x))` for `x > 0` (the first is unspecified for `n = 0`).
fn k_pair<T: Real>(n: i64, x: T) -> (T, T) {
    if n > IK_LARGE {
        let f = factor(x);
        let v = |m: i64| {
            let (v, q) = ik_debye(m.unsigned_abs(), true, Modified::K, x);
            ldexp(mul(v, f), q)
        };
        return (v(n - 1), v(n));
    }
    // exp(x) k_n(x) 2^-e; it only grows with n.
    let k0 = div_tiny(T::FRAC_PI_2(), x);
    if k0.is_infinite() {
        return (k0, k0);
    }
    let (mut a, mut b) = (k0, k0);
    let mut e = 0;
    let scale = k::<T>(2.0_f64.powi(-512));
    for i in 0..n {
        let step = |a: T, b: T| {
            let t = div_tiny(mul(int(2 * i + 1), b), x);
            // k_1 = k_0 (1 + 1/x): `a` is `k_0` for `i = 0` too.
            add(a, t)
        };
        let mut next = step(a, b);
        if !next.is_finite() {
            a = a * scale;
            b = b * scale;
            e += 512;
            next = step(a, b);
            if !next.is_finite() {
                // `(2i+1)/x > 2^512`, so `exp(-x) = 1`.
                return (T::infinity(), T::infinity());
            }
        }
        a = b;
        b = next;
    }
    (unscale_exp(a, e, x), unscale_exp(b, e, x))
}

/// `j_n(x)`; NaN for `n < 0` and for `n >= 2^52` where `n/10 <= x < inf`.
pub(crate) fn jn<T: Real>(n: i64, x: T) -> T {
    if n < 0 || x.is_nan() {
        return T::nan();
    }
    if x == T::zero() {
        return if n == 0 { T::one() } else { T::zero() };
    }
    if x.is_infinite() {
        return T::zero();
    }
    let a = x.abs();
    let v = if n < JY_LARGE && use_series(n, a) {
        series(n, a, -1.0, false)
    } else {
        j_pair(n, a).0
    };
    signed(x < T::zero() && odd(n), v)
}

/// `j_n'(x)`.
pub(crate) fn jn_derivative<T: Real>(n: i64, x: T) -> T {
    if n == 0 {
        return -jn(1, x);
    }
    if n < 0 || x.is_nan() {
        return T::nan();
    }
    if x == T::zero() {
        return if n == 1 { T::one() / k(3.0) } else { T::zero() };
    }
    if x.is_infinite() {
        return T::zero();
    }
    let a = x.abs();
    let v = if n < JY_LARGE && use_series(n, a) {
        series(n, a, -1.0, true)
    } else {
        let (j, next) = j_pair(n, a);
        over_x(n, j, a) - next
    };
    signed(x < T::zero() && !odd(n), v)
}

/// `y_n(x)`; `-inf` at 0, NaN as [`jn`].
pub(crate) fn yn<T: Real>(n: i64, x: T) -> T {
    if n < 0 || x.is_nan() {
        return T::nan();
    }
    if x == T::zero() {
        return T::neg_infinity();
    }
    if x.is_infinite() {
        return T::zero();
    }
    signed(x < T::zero() && !odd(n), y_pair(n, x.abs()).1)
}

/// `y_n'(x)`; `+inf` at 0.
pub(crate) fn yn_derivative<T: Real>(n: i64, x: T) -> T {
    if n == 0 {
        return -yn(1, x);
    }
    if n < 0 || x.is_nan() {
        return T::nan();
    }
    if x == T::zero() {
        return T::infinity();
    }
    if x.is_infinite() {
        return T::zero();
    }
    let a = x.abs();
    let (below, y) = y_pair(n, a);
    let t = mul(y, div_tiny(order::<T>(n) + T::one(), a));
    let v = if t.is_infinite() { -t } else { below - t };
    signed(x < T::zero() && odd(n), v)
}

/// The Riccati–Bessel functions `u_i(x) = x j_i(x)` and `u_i'(x)` for `i = 0..=n`.
///
/// For `i <= x`, `u_i` comes from the upward recurrence (10.51.1). Beyond, `u_i` is positive (the
/// first zero of `j_i` is above `i + 1/2`) and minimal, and the ratios `u_i/u_(i-1) = x q_i` come
/// from the same recurrence run backwards, `q_i = 1/(2i + 1 - x² q_(i+1))`, multiplied onto the
/// last value of the first part. The derivative `u_i' = u_(i-1) - (i/x) u_i` (10.51.2) is
/// `u_(i-1) (1 - i q_i)` there, so nothing divides by a small `x`.
pub(crate) fn riccati_j<T: Real>(n: usize, x: T) -> (Vec<T>, Vec<T>) {
    if !x.is_finite() {
        return (vec![T::nan(); n + 1], vec![T::nan(); n + 1]);
    }
    let a = x.abs();
    let (sin, cos) = sin_cos_relative(a);
    let (mut u, mut du) = (vec![sin; n + 1], vec![cos; n + 1]);
    // The last order of the upward recurrence.
    let last = a.approx_f64().min(n as f64) as usize;
    if last >= 1 {
        u[1] = div(sin, a) - cos;
        for i in 1..last {
            u[i + 1] = div(mul(int(2 * i as i64 + 1), u[i]), a) - u[i - 1];
        }
        for i in 1..=last {
            du[i] = u[i - 1] - div(mul(int(i as i64), u[i]), a);
        }
    }
    if last < n {
        let mut r = T::zero(); // x q_(i+1)
        let mut i = miller_start::<T>(n as i64, a.approx_f64(), -1.0);
        while i > last as i64 {
            let q = (int::<T>(2 * i + 1) - a * r).recip();
            r = a * q;
            if i <= n as i64 {
                u[i as usize] = r;
                du[i as usize] = T::one() - int::<T>(i) * q;
            }
            i -= 1;
        }
        for i in last + 1..=n {
            du[i] = du[i] * u[i - 1];
            u[i] = u[i] * u[i - 1];
        }
    }
    if x < T::zero() {
        // u_i(-x) = (-1)^(i+1) u_i(x).
        for i in 0..=n {
            if i % 2 == 0 {
                u[i] = -u[i];
            } else {
                du[i] = -du[i];
            }
        }
    }
    (u, du)
}

/// The Riccati–Bessel functions `v_i(x) = x y_i(x)` and `v_i'(x)` for `i = 0..=n`, by the upward
/// recurrence (10.51.1); at 0 the limits for `x -> 0+`.
pub(crate) fn riccati_y<T: Real>(n: usize, x: T) -> (Vec<T>, Vec<T>) {
    if !x.is_finite() {
        return (vec![T::nan(); n + 1], vec![T::nan(); n + 1]);
    }
    let a = x.abs();
    let (sin, cos) = sin_cos_relative(a);
    // Beyond the first overflow every value is infinite.
    let mut v = vec![T::neg_infinity(); n + 1];
    let mut dv = vec![T::infinity(); n + 1];
    v[0] = -cos;
    dv[0] = sin;
    if n >= 1 && a > T::zero() {
        v[1] = add(-div_tiny(cos, a), -sin);
        let down = k::<T>(2.0_f64.powi(-64));
        let up = k::<T>(2.0_f64.powi(64));
        for i in 1..=n {
            if v[i].is_infinite() {
                break;
            }
            // `sign (below - c v_i/x)`; the product with `c` can overflow where the result does not.
            let (below, value) = (v[i - 1], v[i]);
            let combine = |c: i64, sign: f64| {
                let at = |s: T| {
                    let t = div_tiny(mul(int(c), value * s), a);
                    add(below * s * k(sign), if sign < 0.0 { t } else { -t })
                };
                let sum = at(T::one());
                if sum.is_finite() {
                    sum
                } else {
                    mul(at(down), up)
                }
            };
            dv[i] = combine(i as i64, 1.0);
            if i < n {
                v[i + 1] = combine(2 * i as i64 + 1, -1.0);
            }
        }
    }
    if x < T::zero() {
        // v_i(-x) = (-1)^i v_i(x).
        for i in 0..=n {
            if i % 2 == 1 {
                v[i] = -v[i];
            } else {
                dv[i] = -dv[i];
            }
        }
    }
    (v, dv)
}

/// `i_n(x)`, the modified function of the first kind (`i_n^(1)` of the DLMF).
pub(crate) fn i_n<T: Real>(n: i64, x: T) -> T {
    if n < 0 || x.is_nan() {
        return T::nan();
    }
    if x == T::zero() {
        return if n == 0 { T::one() } else { T::zero() };
    }
    let a = x.abs();
    let v = if a.is_infinite() {
        T::infinity()
    } else if n < IK_LARGE && use_series(n, a) {
        series(n, a, 1.0, false)
    } else {
        i_pair(n, a).0
    };
    signed(x < T::zero() && odd(n), v)
}

/// `i_n'(x)`.
pub(crate) fn i_n_derivative<T: Real>(n: i64, x: T) -> T {
    if n == 0 {
        return i_n(1, x);
    }
    if n < 0 || x.is_nan() {
        return T::nan();
    }
    if x == T::zero() {
        return if n == 1 { T::one() / k(3.0) } else { T::zero() };
    }
    let a = x.abs();
    let v = if a.is_infinite() {
        T::infinity()
    } else if n < IK_LARGE && use_series(n, a) {
        series(n, a, 1.0, true)
    } else {
        let (i, next) = i_pair(n, a);
        if next.is_infinite() {
            next
        } else {
            add(over_x(n, i, a), next)
        }
    };
    signed(x < T::zero() && !odd(n), v)
}

/// `k_n(x)`: `+inf` at 0; for `x < 0` the real continuation
/// `k_n(-x) = -π i_n(x) - (-1)^n k_n(x)` (10.47.17 with 10.47.11).
pub(crate) fn kn<T: Real>(n: i64, x: T) -> T {
    if n < 0 || x.is_nan() {
        return T::nan();
    }
    if x == T::zero() {
        return T::infinity();
    }
    let a = x.abs();
    let v = if a.is_infinite() {
        T::zero()
    } else {
        k_pair(n, a).1
    };
    if x > T::zero() {
        return v;
    }
    -add(mul(T::PI(), i_n(n, a)), signed(odd(n), v))
}

/// `k_n'(x)`: `-inf` at 0; the derivative of the continuation of [`kn`] for `x < 0`.
pub(crate) fn kn_derivative<T: Real>(n: i64, x: T) -> T {
    if n < 0 || x.is_nan() {
        return T::nan();
    }
    if x == T::zero() {
        return T::neg_infinity();
    }
    let a = x.abs();
    let v = if a.is_infinite() {
        -T::zero()
    } else if n == 0 {
        -k_pair(1, a).1
    } else {
        let (below, kn) = k_pair(n, a);
        -add(below, mul(kn, div_tiny(order::<T>(n) + T::one(), a)))
    };
    if x > T::zero() {
        return v;
    }
    add(mul(T::PI(), i_n_derivative(n, a)), signed(odd(n), v))
}
