//! Additional real scalar special functions.
//!
//! The SciPy API and conventions follow SciPy v1.16.3, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`: `scipy/special/_basic.py`
//! (`polygamma`, `bernoulli`, and `euler`) and
//! `scipy/special/_spfun_stats.py` (`multigammaln`). The implementations here
//! are independent Rust code from the formulas cited on each function; the
//! SciPy source is not translated. Bernoulli and Euler numbers use DLMF §24.2
//! rather than Zhang and Jin's `specfun` routines.
//!
//! `multigammaln` retains Enthought's source notice in
//! `LICENSE-NOTICE-enthought-multigammaln` because its domain and interface
//! behavior are derived from that source.

use std::collections::TryReserveError;

use thiserror::Error;

const LOG_2: f64 = core::f64::consts::LN_2;
const LOG_PI: f64 = 1.144729885849400174143427351353;
const LOG_2_PI: f64 = 1.837877066409345483560659472811;
// (2k)!/B_(2k) for the Euler–Maclaurin tail in DLMF 25.11.43.
const EM_COEFFICIENT_DENOMINATORS: [f64; 12] = [
    12.0,
    -720.0,
    30240.0,
    -1209600.0,
    47900160.0,
    -1.892_437_580_318_379_2e9,
    7.47242496e10,
    -2.950_130_727_918_164e12,
    1.164_678_281_435_006_7e14,
    -4.597_978_722_407_473e15,
    1.815_210_540_194_354_6e17,
    -7.166_165_256_175_667e18,
];

/// Errors returned by the multivariate gamma and integer sequence functions.
///
/// # Examples
///
/// ```
/// use tsci_specials::{SpecialFunctionError, multigammaln};
///
/// assert!(matches!(
///     multigammaln(1.0, 0),
///     Err(SpecialFunctionError::InvalidDimension(0))
/// ));
/// ```
#[derive(Debug, Error)]
pub enum SpecialFunctionError {
    /// The multivariate dimension must be positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{SpecialFunctionError, multigammaln};
    ///
    /// assert!(matches!(
    ///     multigammaln(1.0, 0),
    ///     Err(SpecialFunctionError::InvalidDimension(0))
    /// ));
    /// ```
    #[error("multigammaln dimension must be positive, got {0}")]
    InvalidDimension(usize),

    /// The first parameter does not satisfy `a > (d - 1)/2`.
    ///
    /// The tuple contains the supplied `a` and the domain boundary.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{SpecialFunctionError, multigammaln};
    ///
    /// assert!(matches!(
    ///     multigammaln(0.5, 2),
    ///     Err(SpecialFunctionError::MultigammalnDomain(0.5, 0.5))
    /// ));
    /// ```
    #[error("multigammaln requires a ({0}) > (d - 1)/2 ({1})")]
    MultigammalnDomain(f64, f64),

    /// The requested sequence length `n + 1` overflowed `usize`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{SpecialFunctionError, bernoulli};
    ///
    /// assert!(matches!(
    ///     bernoulli(usize::MAX),
    ///     Err(SpecialFunctionError::SequenceLengthOverflow(usize::MAX))
    /// ));
    /// ```
    #[error("sequence length for order {0} overflows usize")]
    SequenceLengthOverflow(usize),

    /// The allocator could not reserve space for all `n + 1` results.
    ///
    /// The tuple contains the requested order and the standard allocation
    /// error. No partial sequence is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{SpecialFunctionError, euler};
    ///
    /// let order = usize::MAX / core::mem::size_of::<f64>();
    /// assert!(matches!(
    ///     euler(order),
    ///     Err(SpecialFunctionError::SequenceAllocation(..))
    /// ));
    /// ```
    #[error("could not reserve sequence through order {0}: {1}")]
    SequenceAllocation(usize, #[source] TryReserveError),
}

/// The polygamma derivative `ψ⁽ⁿ⁾(x)` for integer `n >= 0` and real `x`.
///
/// `n = 0` and `n = 1` use the crate's existing [`crate::digamma`] and
/// [`crate::trigamma`] kernels. For `n >= 2`, positive arguments use
/// `(-1)^(n+1) n! ζ(n+1, x)` in the log domain. Negative nonintegers use the
/// shifted Hurwitz-zeta identity, also combined in the log domain. Thus the
/// factorial and zeta factor are not separately overflowed or underflowed.
///
/// The committed mpmath references check relative error at `5e-13` for
/// `2 <= n <= 20` on both sides of zero, including inputs `1e-8` from tested
/// poles. For larger orders, references through `n = 200` check the same
/// relative tolerance whenever the result is normal; results below the normal
/// range are checked within two minimum-subnormal units. These figures are
/// checked on the committed inputs, not proven uniform bounds. Near a zero of
/// a negative-argument derivative, relative accuracy is governed by
/// cancellation in the reflection identity. For `n >= 2`, exact non-positive
/// integer poles follow SciPy's order-dependent signed-infinity convention
/// and `+∞` returns a parity-signed zero. At `n = 0`, digamma's existing
/// conventions apply; at `n = 1`, trigamma's apply. `-∞` and NaN return NaN.
///
/// This higher-order entry point is `f64` only. The complex form is not
/// provided.
///
/// # Examples
///
/// ```
/// use tsci_specials::polygamma;
///
/// // ψ⁽²⁾(1) = -2 ζ(3).
/// let expected = -2.0 * 1.2020569031595942;
/// assert!((polygamma(2, 1.0) - expected).abs() <= 2e-15);
/// assert!((polygamma(0, 1.0) + 0.5772156649015329).abs() <= 1e-15);
/// ```
pub fn polygamma(n: usize, x: f64) -> f64 {
    if n == 0 {
        return crate::digamma(x);
    }
    if n == 1 {
        return crate::trigamma(x);
    }
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return if n.is_multiple_of(2) { -0.0 } else { 0.0 };
    }
    if x <= 0.0 && x == x.floor() {
        return if n.is_multiple_of(2) {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }

    let order = n as f64;
    let s = order + 1.0;
    let log_factorial = crate::lgamma(order + 1.0);
    if x > 0.0 {
        let log_zeta = log_hurwitz_zeta_integer(s, x);
        let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
        return sign * (log_factorial + log_zeta).exp();
    }

    let integer_part = x.floor();
    let log_left = log_hurwitz_zeta_integer(s, 1.0 - x);
    // Offset from the nearest half-integer centre. The subtraction is the same
    // one as before; it is exact inside the window by Sterbenz's lemma (the
    // centre and `x` agree within a factor of two), not because of any new
    // arithmetic.
    let offset = x - (integer_part + 0.5);
    if offset.abs() <= HALF_INTEGER_WINDOW {
        // ζ(s, 1/2 - t) - ζ(s, 1/2 + t) is far smaller than either term, so
        // it is summed from its odd Taylor series instead of subtracted.
        let log_difference = log_odd_hurwitz_difference(s, offset.abs());
        let difference_positive = offset >= 0.0;
        if n.is_multiple_of(2) {
            // ζ(c) - ζ(f) - ζ(left) with D = ζ(c) - ζ(f) = ±|D|.
            let (sign, log_abs) = if offset == 0.0 {
                (-1.0, log_left)
            } else if difference_positive {
                signed_log_difference(log_difference, log_left)
            } else {
                (-1.0, log_add_exp(log_difference, log_left))
            };
            return sign * (log_factorial + log_abs).exp();
        }
    }
    let fractional = x - integer_part;
    let complementary_fractional = (integer_part + 1.0) - x;
    let log_fractional = log_hurwitz_zeta_integer(s, fractional);
    let log_complement = log_hurwitz_zeta_integer(s, complementary_fractional);
    let (sign, log_abs) = if n.is_multiple_of(2) {
        let log_negative = log_add_exp(log_left, log_fractional);
        signed_log_difference(log_complement, log_negative)
    } else {
        let log_positive = log_add_exp(log_complement, log_fractional);
        signed_log_difference(log_positive, log_left)
    };
    sign * (log_factorial + log_abs).exp()
}

/// Half-width, around a half-integer, of the window where the reflected
/// difference `ζ(s, 1/2 - t) - ζ(s, 1/2 + t)` uses its Taylor series.
const HALF_INTEGER_WINDOW: f64 = 1e-2;

/// `ln(ζ(s, 1/2 - t) - ζ(s, 1/2 + t))` for `0 < t <= HALF_INTEGER_WINDOW`
/// (and `-∞` at `t = 0`), from
/// `2 Σ_{k odd} (s)_k / k! ζ(s + k, 1/2) t^k`.
fn log_odd_hurwitz_difference(s: f64, t: f64) -> f64 {
    if t == 0.0 {
        return f64::NEG_INFINITY;
    }
    let log_t = t.ln();
    let mut logs: Vec<f64> = Vec::new();
    // log of (s)_k / k! for the current k.
    let mut log_coefficient = 0.0;
    let mut previous = f64::NEG_INFINITY;
    let mut k = 0_usize;
    while k < 400 {
        k += 1;
        let kf = k as f64;
        log_coefficient += ((s + kf - 1.0) / kf).ln();
        if k.is_multiple_of(2) {
            continue;
        }
        let term = log_coefficient + kf * log_t + log_hurwitz_zeta_integer(s + kf, 0.5);
        let peak = logs.iter().copied().fold(term, f64::max);
        logs.push(term);
        if logs.len() > 2 && term < previous && term < peak - 45.0 {
            break;
        }
        previous = term;
    }
    let peak = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logs.iter().map(|value| (value - peak).exp()).sum();
    core::f64::consts::LN_2 + peak + sum.ln()
}

/// The logarithm of the multivariate gamma function, `ln Γ_d(a)`.
///
/// This is
/// `d(d-1) ln(π)/4 + Σ[j=0..d-1] ln|Γ(a-j/2)|`, as in SciPy's
/// `multigammaln` and DLMF's multivariate-gamma product formula. `d` must be
/// positive and `a > (d-1)/2`; NaN is propagated, and positive infinity gives
/// positive infinity. The sum uses compensated binary64 addition.
///
/// The committed mpmath references cover dimensions through `d = 200` and
/// check `3e-13` relative error with `2e-15` absolute tolerance. SciPy parity
/// is checked at `3e-12` relative error with the same absolute tolerance.
/// This function is `f64` only.
///
/// # Errors
///
/// Returns [`SpecialFunctionError::InvalidDimension`] when `d == 0`, and
/// [`SpecialFunctionError::MultigammalnDomain`] when `a <= (d - 1)/2`.
///
/// # Examples
///
/// ```
/// use tsci_specials::multigammaln;
///
/// // Γ₂(2) = π^(1/2) Γ(2) Γ(3/2) = π/2.
/// let expected = core::f64::consts::PI.ln() - 2.0_f64.ln();
/// assert!((multigammaln(2.0, 2).unwrap() - expected).abs() <= 2e-15);
/// ```
pub fn multigammaln(a: f64, d: usize) -> Result<f64, SpecialFunctionError> {
    if d == 0 {
        return Err(SpecialFunctionError::InvalidDimension(d));
    }
    if a.is_nan() {
        return Ok(f64::NAN);
    }
    if a == f64::INFINITY {
        return Ok(f64::INFINITY);
    }

    let boundary = 0.5 * (d - 1) as f64;
    if a <= boundary {
        return Err(SpecialFunctionError::MultigammalnDomain(a, boundary));
    }

    let mut sum = (d as f64) * ((d - 1) as f64) * 0.25 * LOG_PI;
    let mut correction = 0.0;
    for j in 0..d {
        let term = crate::lgamma(a - 0.5 * j as f64);
        let adjusted = term - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    Ok(sum)
}

/// The Bernoulli numbers `B₀` through `Bₙ` using SciPy's `B₁ = -1/2` convention.
///
/// The values are computed independently from the DLMF even-index formula;
/// odd values above `B₁` are exactly zero. The committed reference set checks
/// all orders through 300 against exact rational values rounded by mpmath to
/// `3e-13` relative error (including overflow classifications). SciPy parity
/// is checked through order 20 at `3e-12` relative error. This function is
/// `f64` only.
///
/// # Errors
///
/// Returns [`SpecialFunctionError::SequenceLengthOverflow`] if `n + 1` does
/// not fit in `usize`, or [`SpecialFunctionError::SequenceAllocation`] if the
/// result vector cannot be reserved.
///
/// # Examples
///
/// ```
/// use tsci_specials::bernoulli;
///
/// let b = bernoulli(4).unwrap();
/// assert_eq!(b[0], 1.0);
/// assert_eq!(b[1], -0.5);
/// assert!((b[2] - 1.0 / 6.0).abs() <= 5e-17);
/// assert_eq!(b[3], 0.0);
/// assert!((b[4] + 1.0 / 30.0).abs() <= 1e-17);
/// ```
pub fn bernoulli(n: usize) -> Result<Vec<f64>, SpecialFunctionError> {
    let mut values = sequence_buffer(n)?;
    for order in 0..=n {
        let value = match order {
            0 => 1.0,
            1 => -0.5,
            odd if !odd.is_multiple_of(2) => 0.0,
            even => {
                let log_abs = LOG_2
                    + crate::lgamma(even as f64 + 1.0)
                    + (1.0 + crate::zetac(even as f64)).ln()
                    - even as f64 * LOG_2_PI;
                if (even / 2).is_multiple_of(2) {
                    -log_abs.exp()
                } else {
                    log_abs.exp()
                }
            }
        };
        values.push(value);
    }
    Ok(values)
}

/// The Euler numbers `E₀` through `Eₙ` in SciPy's secant-number convention.
///
/// Odd-index values are exactly zero. Even-index values use the DLMF relation
/// to the Dirichlet beta function and a finite-difference Euler transform for
/// its alternating series. The committed reference set checks all orders
/// through 300 against exact integer values rounded by mpmath to `3e-13`
/// relative error (including overflow classifications). SciPy parity is
/// checked through order 20 at `3e-12` relative error. This function is `f64`
/// only.
///
/// # Errors
///
/// Returns [`SpecialFunctionError::SequenceLengthOverflow`] if `n + 1` does
/// not fit in `usize`, or [`SpecialFunctionError::SequenceAllocation`] if the
/// result vector cannot be reserved.
///
/// # Examples
///
/// ```
/// use tsci_specials::euler;
///
/// let e = euler(6).unwrap();
/// assert_eq!(e[0], 1.0);
/// assert_eq!(e[1], 0.0);
/// assert!((e[2] + 1.0).abs() <= 2e-15);
/// assert_eq!(e[3], 0.0);
/// assert!((e[4] - 5.0).abs() <= 1e-14);
/// assert_eq!(e[5], 0.0);
/// assert!((e[6] + 61.0).abs() <= 1e-12);
/// ```
pub fn euler(n: usize) -> Result<Vec<f64>, SpecialFunctionError> {
    let mut values = sequence_buffer(n)?;
    for order in 0..=n {
        let value = if order == 0 {
            1.0
        } else if !order.is_multiple_of(2) {
            0.0
        } else {
            let beta = dirichlet_beta_odd(order as f64 + 1.0);
            let log_abs =
                (order as f64 + 2.0) * LOG_2 + crate::lgamma(order as f64 + 1.0) + beta.ln()
                    - (order as f64 + 1.0) * LOG_PI;
            if (order / 2).is_multiple_of(2) {
                log_abs.exp()
            } else {
                -log_abs.exp()
            }
        };
        values.push(value);
    }
    Ok(values)
}

fn sequence_buffer(order: usize) -> Result<Vec<f64>, SpecialFunctionError> {
    let length = order
        .checked_add(1)
        .ok_or(SpecialFunctionError::SequenceLengthOverflow(order))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|error| SpecialFunctionError::SequenceAllocation(order, error))?;
    Ok(values)
}

fn dirichlet_beta_odd(s: f64) -> f64 {
    if s >= 35.0 {
        return 1.0;
    }
    const TERMS: usize = 64;
    let mut differences = [0.0; TERMS];
    for (index, value) in differences.iter_mut().enumerate() {
        *value = (2.0 * index as f64 + 1.0).powf(-s);
    }
    let mut beta = 0.0;
    let mut weight = 0.5;
    for remaining in (1..=TERMS).rev() {
        beta += weight * differences[0];
        for index in 0..remaining - 1 {
            differences[index] -= differences[index + 1];
        }
        weight *= 0.5;
    }
    beta
}

fn log_hurwitz_zeta_integer(s: f64, q: f64) -> f64 {
    let log_q = q.ln();
    let cutoff = (2.0 * s).max(8.0);
    if q >= cutoff {
        return log_hurwitz_zeta_euler_maclaurin(s, q);
    }

    let log_base = -s * log_q;
    let mut sum = 1.0;
    let mut compensation = 0.0;
    let mut k = 0_usize;
    loop {
        let next_k = k + 1;
        let ratio_log = ((next_k as f64) / q).ln_1p();
        let tail_start = q + next_k as f64;
        if tail_start >= cutoff {
            let log_tail_scaled = log_q + (1.0 - s) * ratio_log - (s - 1.0).ln()
                + euler_maclaurin_factor(s, tail_start).ln();
            return log_base + (sum + log_tail_scaled.exp()).ln();
        }

        let log_first_tail = -s * ratio_log;
        let log_integral_tail = log_q - (s - 1.0).ln() - (s - 1.0) * ratio_log;
        if log_add_exp(log_first_tail, log_integral_tail) <= sum.ln() - 36.0 {
            return log_base + sum.ln();
        }

        let term = log_first_tail.exp();
        let adjusted = term - compensation;
        let next_sum = sum + adjusted;
        compensation = (next_sum - sum) - adjusted;
        sum = next_sum;
        k = next_k;
    }
}

fn log_hurwitz_zeta_euler_maclaurin(s: f64, q: f64) -> f64 {
    (1.0 - s) * q.ln() - (s - 1.0).ln() + euler_maclaurin_factor(s, q).ln()
}

fn euler_maclaurin_factor(s: f64, q: f64) -> f64 {
    let mut factor = 1.0 + 0.5 * ((s - 1.0) / q);
    let mut term = ((s - 1.0) / q) * (s / q) / EM_COEFFICIENT_DENOMINATORS[0];
    factor += term;
    for index in 0..EM_COEFFICIENT_DENOMINATORS.len() - 1 {
        let first = (s + (2 * index + 1) as f64) / q;
        let second = (s + (2 * index + 2) as f64) / q;
        term *= first * second * EM_COEFFICIENT_DENOMINATORS[index]
            / EM_COEFFICIENT_DENOMINATORS[index + 1];
        factor += term;
    }
    factor
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    let high = a.max(b);
    let low = a.min(b);
    if high.is_infinite() {
        return high;
    }
    high + (low - high).exp().ln_1p()
}

fn signed_log_difference(a: f64, b: f64) -> (f64, f64) {
    if a == b {
        return (0.0, f64::NEG_INFINITY);
    }
    if a > b {
        (1.0, a + (-(b - a).exp_m1()).ln())
    } else {
        (-1.0, b + (-(a - b).exp_m1()).ln())
    }
}
