//! The Jahnke-Emden Lambda functions, SciPy's `lmbda`.
//!
//! Written independently from the DLMF recurrences and series of `J_u`
//! (§10.2, §10.6, §10.74(iv)); the interface follows `lmbda` of SciPy v1.16.3
//! (`scipy/special/_basic.py`). Neither it nor Zhang and Jin's `lamv`/`lamn`
//! is translated.

use std::collections::TryReserveError;

use thiserror::Error;

use crate::generic::{div, ldexp, ln, mul};
use crate::real::k;
use crate::{gamma, jv, Real, Strategy};

/// The largest `floor(v)` that [`lmbda`] accepts.
const MAX_ORDER: usize = 10_000_000;

/// Errors returned by [`lmbda`].
///
/// ```
/// use tsci_specials::{lmbda, LmbdaError};
///
/// assert!(matches!(lmbda(-1.0_f64, 2.0), Err(LmbdaError::InvalidOrder(_))));
/// ```
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LmbdaError {
    /// The order is negative, NaN or infinite.
    #[error("lmbda needs a finite order v >= 0, got {0}; pass a non-negative order")]
    InvalidOrder(f64),
    /// The order asks for more than `10_000_001` entries.
    #[error("lmbda supports floor(v) <= 10000000, got v = {0}; pass a smaller order")]
    OrderTooLarge(f64),
    /// The output could not be allocated.
    #[error("lmbda could not allocate its output; pass a smaller order or free memory")]
    Allocation(#[from] TryReserveError),
}

/// `m 2^e` with `m` kept near one, for products that leave the exponent range.
#[derive(Clone, Copy)]
struct Scaled<T> {
    m: T,
    e: i32,
}

impl<T: Real> Scaled<T> {
    fn new(m: T) -> Self {
        Self { m, e: 0 }.normalized()
    }

    fn normalized(mut self) -> Self {
        const STEP: i32 = 256;
        loop {
            let size = self.m.approx_f64().abs();
            if size > 2.0_f64.powi(STEP) && size.is_finite() {
                self.m = ldexp(self.m, -STEP);
                self.e = self.e.saturating_add(STEP);
            } else if size < 2.0_f64.powi(-STEP) && size != 0.0 {
                self.m = ldexp(self.m, STEP);
                self.e = self.e.saturating_sub(STEP);
            } else {
                return self;
            }
        }
    }

    fn times(self, rhs: Self) -> Self {
        Self {
            m: self.m * rhs.m,
            e: self.e.saturating_add(rhs.e),
        }
        .normalized()
    }

    /// `a / b`, formed from the mantissas: a double-double quotient near
    /// `1e-300` would have a subnormal low word.
    fn ratio(a: T, b: T) -> Self {
        let (a, b) = (Self::new(a), Self::new(b));
        Self {
            m: div(a.m, b.m),
            e: a.e.saturating_sub(b.e),
        }
        .normalized()
    }

    fn value(self) -> T {
        // Outside this range the result is zero or infinite for any `m`.
        ldexp(self.m, self.e.clamp(-2000, 2000))
    }
}

/// `0F1(; v0+1; -h^2)` for `h <= 1`, where the terms do not exceed one and the
/// sum is at least `J_0(2) = 0.22`.
fn series<T: Real>(v0: T, h: T) -> T {
    let q = -(h * h);
    let mut term = T::one();
    let mut sum = T::one();
    let mut j = T::zero();
    // The term of index 40 is below 1/40!^2, far under either precision.
    for _ in 0..40 {
        j = j + T::one();
        term = term * q / (j * (v0 + j));
        sum = sum + term;
        if term.approx_f64().abs() < 2.0_f64.powi(-112) {
            break;
        }
    }
    sum
}

/// An index past `top` at which the backward recurrence of the ratios may start:
/// the error of the start value is damped by the product of
/// `(J_{u+1}/J_u)^2 ~ (x / (u + sqrt(u^2 - x^2)))^2` down to `max(top, x)`.
fn start_index(top: usize, x: f64, v0: f64) -> usize {
    let mut index = top.max((x - v0).max(0.0) as usize) + 1;
    let mut damping = 1.0;
    while damping > 1e-35 {
        let u = v0 + index as f64;
        let ratio = (x / (u + ((u - x) * (u + x)).max(0.0).sqrt())).min(1.0);
        damping *= ratio * ratio;
        index += 1;
    }
    index
}

/// The Jahnke-Emden Lambda functions and their derivatives (SciPy's `lmbda(v, x)`):
/// `Lambda_u(x) = Gamma(u + 1) J_u(x) / (x/2)^u` and `Lambda_u'(x)` for the
/// `floor(v) + 1` orders `u = v0, v0 + 1, ..., v`, with `v0 = v - floor(v)`.
///
/// `Lambda_u` is entire and even in `x`, so negative `x` is accepted for every
/// order: the values are even and the derivatives odd. `Lambda_u(0) = 1`, the
/// derivative there is `-x/2/(u+1)` (a zero of the opposite sign), and at
/// `x = ±∞` both are zero. A NaN `x` gives NaN in every entry.
///
/// `abs(Lambda_u(x)) <= 1` for every `u >= 0`; values below the range of `f64`
/// are zero. Both types are computed in their own precision, and `Df64` keeps
/// the low words of `v` and `x`.
///
/// # Algorithm
///
/// For `abs(x) > 2`, the orders `u <= abs(x)` follow the upward recurrence of
/// `J_u` from [`jv`] at `v0` and `v0 + 1`. The higher orders (and all orders for
/// `abs(x) <= 2`) multiply the ratios `Lambda_{u+1}/Lambda_u`, found by the
/// backward recurrence, onto the last of those values, or onto the power series
/// of `Lambda_v0`. The work is linear in `floor(v)`.
///
/// # Accuracy
///
/// Against mpmath (`tests/lmbda.rs`): `(128 + 8 k + 2 v0 ln(abs(x)/2)) eps M` for
/// entry `k`, with `eps` `2^-52` (`f64`) or `2^-104` (`Df64`); `M` is the value's
/// magnitude, or, where the function oscillates (`u <= abs(x)`, `abs(x) > 2`),
/// the amplitude `Gamma(u+1) (2/abs(x))^u sqrt(J_u^2 + Y_u^2)`.
///
/// # Deviations from SciPy
///
/// SciPy 1.16.3 returns some wrong values and crashes on some non-finite
/// arguments (`docs/upstream-issues.md`). Its order limit is the memory;
/// this function accepts `floor(v) <= 10_000_000`.
///
/// # Errors
///
/// [`LmbdaError::InvalidOrder`] for a negative, NaN or infinite `v`,
/// [`LmbdaError::OrderTooLarge`] for `floor(v) > 10_000_000`, and
/// [`LmbdaError::Allocation`] if the output cannot be allocated.
///
/// # Examples
///
/// ```
/// use tsci_specials::lmbda;
///
/// // Lambda_{1/2}(x) = sin(x) / x, and the next order up.
/// let (values, derivatives) = lmbda(1.5_f64, 2.0)?;
/// assert_eq!((values.len(), derivatives.len()), (2, 2));
/// assert!((values[0] - 2.0_f64.sin() / 2.0).abs() < 1e-15);
/// assert!((derivatives[0] + 2.0 / 3.0 * values[1]).abs() < 1e-15);
/// # Ok::<(), tsci_specials::LmbdaError>(())
/// ```
pub fn lmbda<T: Real>(v: T, x: T) -> Result<(Vec<T>, Vec<T>), LmbdaError> {
    let order = v.approx_f64();
    if !v.is_finite() || v < T::zero() {
        return Err(LmbdaError::InvalidOrder(order));
    }
    let whole = v.floor();
    if whole > k(MAX_ORDER as f64) {
        return Err(LmbdaError::OrderTooLarge(order));
    }
    let n = whole.approx_f64() as usize;
    let v0 = v - whole;
    let mut values = Vec::new();
    values.try_reserve_exact(n + 1)?;
    let mut derivatives = Vec::new();
    derivatives.try_reserve_exact(n + 1)?;

    let ax = x.abs();
    if !ax.is_finite() {
        let (value, derivative) = if x.is_nan() {
            (x, x)
        } else {
            (
                T::zero(),
                if x > T::zero() { -T::zero() } else { T::zero() },
            )
        };
        values.resize(n + 1, value);
        derivatives.resize(n + 1, derivative);
        return Ok((values, derivatives));
    }

    // Takes `Lambda_{v0+j}` for `j = 0..=n+1` in order.
    let mut j = 0;
    let mut emit = |lambda: Scaled<T>| {
        if j <= n {
            values.push(lambda.value());
        }
        if j > 0 {
            // Lambda_{u-1}' = -x/(2u) Lambda_u.
            let u = v0 + k(j as f64);
            let slope = if x == T::zero() {
                // Keeps the sign of the zero, which a double-double product drops.
                k(-x.approx_f64())
            } else {
                Scaled::new(div(-x, u + u)).times(lambda).value()
            };
            derivatives.push(slope);
        }
        j += 1;
    };

    let top = n + 1;
    let h = ax * k(0.5);
    let (last, anchor) = if ax <= k(2.0) {
        let first = Scaled::new(series(v0, h));
        emit(first);
        (0, first)
    } else {
        let power = match T::STRATEGY {
            Strategy::F64Kernels => h.powf(-v0),
            Strategy::Adaptive => (-v0 * ln(h)).exp(),
        };
        let mut factor = Scaled::new(mul(gamma(v0 + T::one()), power));
        let turn = (ax - v0).floor().approx_f64().min(top as f64) as usize;
        let mut below = jv(v0, ax);
        let mut current = jv(v0 + T::one(), ax);
        emit(factor.times(Scaled::new(below)));
        let mut anchor = factor;
        for index in 1..=turn {
            let u = v0 + k(index as f64);
            let step = div(u + u, ax);
            factor = factor.times(Scaled::ratio(u + u, ax));
            anchor = factor.times(Scaled::new(current));
            emit(anchor);
            let next = step * current - below;
            below = current;
            current = next;
        }
        (turn, anchor)
    };

    if last < top {
        // ratios[i] = Lambda_{last+i+1} / Lambda_{last+i}.
        let mut ratios: Vec<T> = Vec::new();
        ratios.try_reserve_exact(top - last)?;
        ratios.resize(top - last, T::one());
        let mut ratio = T::one();
        for index in (last + 1..=start_index(top, ax.approx_f64(), v0.approx_f64())).rev() {
            let u = v0 + k(index as f64);
            ratio = T::one() / (T::one() - (h / u) * (h / (u + T::one())) * ratio);
            // `ratio` is now that of order `index - 1`.
            if index <= top {
                ratios[index - 1 - last] = ratio;
            }
        }
        let mut lambda = anchor;
        for &ratio in &ratios {
            lambda = lambda.times(Scaled::new(ratio));
            emit(lambda);
        }
    }
    Ok((values, derivatives))
}
