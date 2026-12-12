//! f64 convenience functions translated from SciPy v1.16.3 at
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`: `special/_logsumexp.py`,
//! `special/_basic.py`, `special/_comb.pyx`, and
//! `special/_convex_analysis.pxd`.

use thiserror::Error;

/// Errors returned by the f64 convenience functions.
///
/// # Examples
///
/// ```
/// use tsci_specials::{logsumexp_with_weights, ConvenienceError};
///
/// assert!(matches!(
///     logsumexp_with_weights(&[0.0, 1.0], &[1.0]),
///     Err(ConvenienceError::WeightLengthMismatch { .. })
/// ));
/// ```
#[derive(Debug, Error, PartialEq)]
pub enum ConvenienceError {
    /// An exact integer result did not fit in `u128`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{factorial_exact, ConvenienceError};
    ///
    /// assert!(matches!(factorial_exact(35), Err(ConvenienceError::Overflow { .. })));
    /// ```
    #[error("{function} result does not fit in u128")]
    Overflow {
        /// Name of the exact integer operation that overflowed.
        function: &'static str,
    },

    /// The input and weight slices had different lengths.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{logsumexp_with_weights, ConvenienceError};
    ///
    /// assert!(matches!(
    ///     logsumexp_with_weights(&[0.0, 1.0], &[1.0]),
    ///     Err(ConvenienceError::WeightLengthMismatch { .. })
    /// ));
    /// ```
    #[error("logsumexp input length {input_len} differs from weight length {weight_len}")]
    WeightLengthMismatch {
        /// Number of input values.
        input_len: usize,
        /// Number of supplied weights.
        weight_len: usize,
    },

    /// A multifactorial step was zero or negative.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{factorialk, ConvenienceError};
    ///
    /// assert!(matches!(factorialk(5.0, 0), Err(ConvenienceError::InvalidStep { step: 0 })));
    /// ```
    #[error("factorialk step must be positive, received {step}")]
    InvalidStep {
        /// The invalid step supplied by the caller.
        step: i64,
    },

    /// A factorial-family f64 argument was not a finite integer.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_specials::{factorial2, ConvenienceError};
    ///
    /// assert!(matches!(factorial2(2.5), Err(ConvenienceError::NonIntegralInput { .. })));
    /// ```
    #[error("{function} requires a finite integer input, received {value}")]
    NonIntegralInput {
        /// Name of the factorial-family operation.
        function: &'static str,
        /// The value that was not a finite integer.
        value: f64,
    },
}

fn overflow(function: &'static str) -> ConvenienceError {
    ConvenienceError::Overflow { function }
}

fn max_propagating_nan(values: &[f64]) -> f64 {
    let mut maximum = f64::NEG_INFINITY;
    for &value in values {
        if value.is_nan() {
            return f64::NAN;
        }
        if value > maximum {
            maximum = value;
        }
    }
    maximum
}

const LN2_HI: f64 = 6.931_471_803_691_238e-1;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

/// A finite-precision mantissa with an unbounded binary exponent.
#[derive(Clone, Copy)]
struct ScaledSum {
    mantissa: f64,
    exponent: i64,
}

/// Splits a finite nonzero `x` into `(m, e)` with `|m|` in `[0.5, 1)`.
fn split_binary(x: f64) -> (f64, i64) {
    let (x, bias) = if x.abs() < f64::MIN_POSITIVE {
        (x * 2.0_f64.powi(100), -100)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64 - 1022;
    let mantissa = f64::from_bits((bits & !(0x7ff_u64 << 52)) | (1022_u64 << 52));
    (mantissa, exponent + bias)
}

impl ScaledSum {
    const ZERO: Self = Self {
        mantissa: 0.0,
        exponent: 0,
    };

    fn add(self, mantissa: f64, exponent: i64) -> Self {
        if mantissa == 0.0 {
            return self;
        }
        if self.mantissa == 0.0 {
            return Self { mantissa, exponent };
        }
        let (high, low) = if self.exponent >= exponent {
            (self, Self { mantissa, exponent })
        } else {
            (Self { mantissa, exponent }, self)
        };
        let gap = high.exponent - low.exponent;
        if gap > 2000 {
            return high;
        }
        let total = high.mantissa + low.mantissa * 2.0_f64.powi(-(gap as i32));
        if total == 0.0 {
            return Self::ZERO;
        }
        let (mantissa, shift) = split_binary(total);
        Self {
            mantissa,
            exponent: high.exponent + shift,
        }
    }
}

/// `log|sum_i w_i exp(a_i)|` and its sign for finite `a_i` and finite nonzero
/// `w_i`. Each term is kept as a mantissa and an unbounded binary exponent,
/// relative to the largest `a_i`, so the weights are never folded into the
/// exponent (which rounds for large `a_i`) and a term that survives a
/// cancellation of larger ones is not flushed to zero by a fixed scale.
fn finite_signed_logsumexp(
    values: &[f64],
    weights: Option<&[f64]>,
    return_sign: bool,
) -> (f64, f64) {
    let mut reference = f64::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if weights.is_none_or(|slice| slice[index] != 0.0) && value > reference {
            reference = value;
        }
    }
    let mut terms: Vec<(i64, f64)> = Vec::with_capacity(values.len());
    for (index, &value) in values.iter().enumerate() {
        let weight = weights.map_or(1.0, |slice| slice[index]);
        if weight == 0.0 {
            continue;
        }
        let difference = value - reference;
        let steps = (difference / core::f64::consts::LN_2).round();
        let remainder = (difference - steps * LN2_HI) - steps * LN2_LO;
        let (weight_mantissa, weight_exponent) = split_binary(weight);
        terms.push((
            steps as i64 + weight_exponent,
            weight_mantissa * remainder.exp(),
        ));
    }
    terms.sort_by_key(|term| core::cmp::Reverse(term.0));
    let mut total = ScaledSum::ZERO;
    for (exponent, mantissa) in terms {
        total = total.add(mantissa, exponent);
    }
    if total.mantissa == 0.0 {
        return (f64::NEG_INFINITY, 0.0);
    }
    let sign = total.mantissa.signum();
    if !return_sign && sign < 0.0 {
        return (f64::NAN, sign);
    }
    let exponent = total.exponent as f64;
    let log_scale = exponent * LN2_HI + (total.mantissa.abs().ln() + exponent * LN2_LO);
    (reference + log_scale, sign)
}

fn logsumexp_inner(
    values: &[f64],
    weights: Option<&[f64]>,
    return_sign: bool,
) -> Result<(f64, f64), ConvenienceError> {
    if let Some(weights) = weights.filter(|weights| weights.len() != values.len()) {
        return Err(ConvenienceError::WeightLengthMismatch {
            input_len: values.len(),
            weight_len: weights.len(),
        });
    }

    if values.is_empty() {
        return Ok((f64::NEG_INFINITY, 0.0));
    }

    let mut terms_log = Vec::with_capacity(values.len());
    let mut maximum = f64::NEG_INFINITY;
    let mut has_nan = false;
    let mut all_finite = true;
    for (index, &value) in values.iter().enumerate() {
        let weight = weights.map_or(1.0, |slice| slice[index]);
        if weight == 0.0 {
            // SciPy masks zero-weight entries before combining with `a`.
            continue;
        }
        if !value.is_finite() || !weight.is_finite() {
            all_finite = false;
        }
        let log_magnitude = value + weight.abs().ln();
        if log_magnitude.is_nan() {
            has_nan = true;
        } else if log_magnitude > maximum {
            maximum = log_magnitude;
        }
        terms_log.push((log_magnitude, weight.signum()));
    }
    if all_finite && !terms_log.is_empty() {
        return Ok(finite_signed_logsumexp(values, weights, return_sign));
    }
    if has_nan {
        maximum = f64::NAN;
    }
    let shift = if maximum.is_finite() { maximum } else { 0.0 };
    let mut scaled_sum = 0.0;
    for (log_magnitude, sign) in terms_log {
        scaled_sum += (log_magnitude - shift).exp() * sign;
    }

    let log_value = if return_sign {
        scaled_sum.abs().ln() + shift
    } else {
        scaled_sum.ln() + shift
    };
    let sign = if scaled_sum == 0.0 {
        0.0
    } else if !scaled_sum.is_finite() {
        // SciPy normalizes by abs(sum); +∞ / +∞ and -∞ / +∞ are NaN.
        f64::NAN
    } else {
        scaled_sum.signum()
    };
    Ok((log_value, sign))
}

/// The stabilized logarithm of the sum of exponentials of `values`.
///
/// The empty slice returns negative infinity. NaNs propagate, zero-weight
/// masking is available through [`logsumexp_with_weights`], and the max shift
/// keeps finite large inputs from overflowing.
///
/// # Examples
///
/// ```
/// use tsci_specials::logsumexp;
///
/// let got = logsumexp(&[1000.0, 999.0]);
/// let expected = 1000.0 + (-1.0_f64).exp().ln_1p();
/// assert!((got - expected).abs() <= 2e-13);
/// ```
pub fn logsumexp(values: &[f64]) -> f64 {
    match logsumexp_inner(values, None, false) {
        Ok((value, _)) => value,
        Err(_) => f64::NAN,
    }
}

/// The stabilized weighted logarithmic sum of exponentials.
///
/// Entries whose weight is zero are ignored, including when the corresponding
/// input is NaN. A negative signed sum returns NaN, matching SciPy when
/// `return_sign` is false.
///
/// # Errors
///
/// Returns [`ConvenienceError::WeightLengthMismatch`] when the slices differ
/// in length.
///
/// # Examples
///
/// ```
/// use tsci_specials::logsumexp_with_weights;
///
/// let expected = (1.0 + 2.0 * 1.0_f64.exp()).ln();
/// assert!(matches!(
///     logsumexp_with_weights(&[0.0, 1.0], &[1.0, 2.0]),
///     Ok(got) if (got - expected).abs() <= 2e-15
/// ));
/// ```
pub fn logsumexp_with_weights(values: &[f64], weights: &[f64]) -> Result<f64, ConvenienceError> {
    logsumexp_inner(values, Some(weights), false).map(|(value, _)| value)
}

/// The stabilized logarithmic sum and sign, with optional signed weights.
///
/// The sign is zero when the finite weighted sum cancels exactly. For
/// infinite scaled sums SciPy returns a NaN sign (`∞ / abs(∞)`); this function
/// keeps that parity. On an empty slice it returns SciPy 1.16.3's special pair
/// `(-∞, -1)`.
///
/// # Errors
///
/// Returns [`ConvenienceError::WeightLengthMismatch`] when `weights` is
/// present and has a different length from `values`.
///
/// # Examples
///
/// ```
/// use tsci_specials::logsumexp_with_sign;
///
/// assert!(matches!(
///     logsumexp_with_sign(&[1.0, 2.0], Some(&[1.0, -1.0])),
///     Ok((log_abs, -1.0)) if (log_abs - 1.5413248546129181).abs() <= 2e-15
/// ));
/// ```
pub fn logsumexp_with_sign(
    values: &[f64],
    weights: Option<&[f64]>,
) -> Result<(f64, f64), ConvenienceError> {
    let result = logsumexp_inner(values, weights, true)?;
    if values.is_empty() {
        Ok((result.0, -1.0))
    } else {
        Ok(result)
    }
}

/// Softmax probabilities for a one-dimensional slice.
///
/// Finite values are shifted by their maximum before exponentiation. An empty
/// slice returns an empty vector; SciPy raises `ValueError` for that input.
///
/// # Examples
///
/// ```
/// use tsci_specials::softmax;
///
/// let values = softmax(&[1.0, 2.0, 3.0]);
/// assert!((values[0] - 0.09003057317038046).abs() <= 2e-16);
/// assert!((values.iter().sum::<f64>() - 1.0).abs() <= 2e-16);
/// ```
pub fn softmax(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let maximum = max_propagating_nan(values);
    let exponentials: Vec<_> = values.iter().map(|value| (value - maximum).exp()).collect();
    let total: f64 = exponentials.iter().sum();
    exponentials
        .into_iter()
        .map(|value| value / total)
        .collect()
}

/// Log-softmax values for a one-dimensional slice.
///
/// The max-shifted calculation preserves finite results at large magnitudes.
/// An empty slice returns an empty vector; SciPy raises `ValueError` for that
/// input.
///
/// # Examples
///
/// ```
/// use tsci_specials::log_softmax;
///
/// let values = log_softmax(&[1.0, 2.0, 3.0]);
/// assert!((values[0] - -2.4076059644443806).abs() <= 5e-15);
/// assert!((values.iter().map(|value| value.exp()).sum::<f64>() - 1.0).abs() <= 2e-16);
/// ```
pub fn log_softmax(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let maximum = max_propagating_nan(values);
    let shift = if maximum.is_finite() { maximum } else { 0.0 };
    let exponentials: Vec<_> = values.iter().map(|value| (value - shift).exp()).collect();
    let total: f64 = exponentials.iter().sum();
    let log_total = total.ln();
    values
        .iter()
        .map(|value| (value - shift) - log_total)
        .collect()
}

/// Stable `log(1 + exp(x))` (the softplus function).
///
/// # Examples
///
/// ```
/// use tsci_specials::softplus;
///
/// assert!((softplus(1000.0) - 1000.0).abs() <= 1e-15);
/// assert!((softplus(0.0) - 2.0_f64.ln()).abs() <= 1e-15);
/// ```
pub fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// The generalized binomial coefficient, with optional combinations with
/// repetition.
///
/// This `f64` form accepts noninteger `n` and `k`; negative inputs or `k > n`
/// return zero. NaN inputs return zero, matching SciPy's wrapper.
///
/// # Examples
///
/// ```
/// use tsci_specials::comb;
///
/// assert!((comb(10.0, 3.0, false) - 120.0).abs() <= 1e-13);
/// assert_eq!(comb(3.0, 2.0, true), 6.0);
/// ```
pub fn comb(n: f64, k: f64, repetition: bool) -> f64 {
    if n.is_nan() || k.is_nan() || k < 0.0 {
        return 0.0;
    }
    let n = if repetition { n + k - 1.0 } else { n };
    if n < 0.0 || k > n {
        return 0.0;
    }
    crate::binom(n, k)
}

/// The exact nonnegative-integer binomial coefficient as a `u128`.
///
/// Negative inputs and `k > n` return zero. With repetition this computes
/// `C(n + k - 1, k)`, including SciPy's `comb(0, 0, repetition=true) == 0`.
///
/// # Errors
///
/// Returns [`ConvenienceError::Overflow`] when the exact result exceeds
/// `u128::MAX`.
///
/// # Examples
///
/// ```
/// use tsci_specials::comb_exact;
///
/// assert_eq!(comb_exact(100, 50, false), Ok(100_891_344_545_564_193_334_812_497_256));
/// assert_eq!(comb_exact(3, 2, true), Ok(6));
/// ```
pub fn comb_exact(n: i64, k: i64, repetition: bool) -> Result<u128, ConvenienceError> {
    if n < 0 || k < 0 {
        return Ok(0);
    }
    let (n, k) = if repetition {
        if k == 0 {
            return Ok(u128::from(n > 0));
        }
        (n as u128 + k as u128 - 1, k as u128)
    } else {
        (n as u128, k as u128)
    };
    binomial_u128(n, k, "comb")
}

fn binomial_u128(n: u128, k: u128, function: &'static str) -> Result<u128, ConvenienceError> {
    if k > n {
        return Ok(0);
    }
    let k = k.min(n - k);
    // C(258, 129) already exceeds u128::MAX; by monotonicity no larger
    // reduced k can fit for any n >= 2k.
    if k > 128 {
        return Err(overflow(function));
    }
    let mut result = 1_u128;
    for i in 1..=k {
        let mut numerator = n - k + i;
        let mut denominator = i;
        let common = gcd_u128(numerator, denominator);
        numerator /= common;
        denominator /= common;
        let common = gcd_u128(result, denominator);
        result /= common;
        denominator /= common;
        if denominator != 1 {
            return Err(overflow(function));
        }
        result = result
            .checked_mul(numerator)
            .ok_or_else(|| overflow(function))?;
    }
    Ok(result)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

/// The generalized falling factorial `n (n-1) ... (n-k+1)`.
///
/// Negative inputs, negative `k`, or `k > n` return zero. Noninteger finite
/// inputs are supported by the `f64` rising-factorial identity.
///
/// # Examples
///
/// ```
/// use tsci_specials::perm;
///
/// assert_eq!(perm(10.0, 3.0), 720.0);
/// assert_eq!(perm(4.0, 5.0), 0.0);
/// ```
pub fn perm(n: f64, k: f64) -> f64 {
    if n.is_nan() || k.is_nan() || n < 0.0 || k < 0.0 || k > n {
        return 0.0;
    }
    crate::poch(n - k + 1.0, k)
}

/// The exact nonnegative-integer permutation count as a `u128`.
///
/// Negative inputs and `k > n` return zero.
///
/// # Errors
///
/// Returns [`ConvenienceError::Overflow`] when the exact result exceeds
/// `u128::MAX`.
///
/// # Examples
///
/// ```
/// use tsci_specials::perm_exact;
///
/// assert_eq!(perm_exact(10, 3), Ok(720));
/// assert_eq!(perm_exact(100, 0), Ok(1));
/// ```
pub fn perm_exact(n: i64, k: i64) -> Result<u128, ConvenienceError> {
    if n < 0 || k < 0 || k > n {
        return Ok(0);
    }
    let mut result = 1_u128;
    let mut factor = n as u128;
    for _ in 0..k {
        result = result.checked_mul(factor).ok_or_else(|| overflow("perm"))?;
        factor -= 1;
    }
    Ok(result)
}

/// The factorial `Γ(n + 1)` for nonnegative real `n`.
///
/// Negative inputs return zero, NaN propagates, and positive infinity remains
/// positive infinity, matching `scipy.special.factorial(exact=false)`.
///
/// # Examples
///
/// ```
/// use tsci_specials::factorial;
///
/// assert_eq!(factorial(5.0), 120.0);
/// assert!((factorial(0.5) - 0.886226925452758).abs() <= 2e-15);
/// ```
pub fn factorial(n: f64) -> f64 {
    if n.is_nan() {
        f64::NAN
    } else if n < 0.0 {
        0.0
    } else {
        crate::gamma(n + 1.0)
    }
}

/// The exact nonnegative-integer factorial as a `u128`.
///
/// Negative inputs return zero.
///
/// # Errors
///
/// Returns [`ConvenienceError::Overflow`] when the exact result exceeds
/// `u128::MAX`.
///
/// # Examples
///
/// ```
/// use tsci_specials::factorial_exact;
///
/// assert_eq!(factorial_exact(10), Ok(3_628_800));
/// ```
pub fn factorial_exact(n: i64) -> Result<u128, ConvenienceError> {
    if n < 0 {
        return Ok(0);
    }
    let mut result = 1_u128;
    for factor in 2..=n as u128 {
        result = result
            .checked_mul(factor)
            .ok_or_else(|| overflow("factorial"))?;
    }
    Ok(result)
}

/// The double factorial `n!!` for a finite integer-valued `f64` input.
///
/// Negative integers return zero. SciPy rejects noninteger and nonfinite
/// values; the same inputs return [`ConvenienceError::NonIntegralInput`].
///
/// # Errors
///
/// Returns [`ConvenienceError::NonIntegralInput`] if `n` is nonfinite or not
/// integer-valued.
///
/// # Examples
///
/// ```
/// use tsci_specials::factorial2;
///
/// assert_eq!(factorial2(7.0), Ok(105.0));
/// assert!(factorial2(2.5).is_err());
/// ```
pub fn factorial2(n: f64) -> Result<f64, ConvenienceError> {
    if !n.is_finite() || n.fract() != 0.0 {
        return Err(ConvenienceError::NonIntegralInput {
            function: "factorial2",
            value: n,
        });
    }
    if n < 0.0 {
        return Ok(0.0);
    }
    if n > 300.0 {
        return Ok(f64::INFINITY);
    }
    let mut result = 1.0;
    let mut factor = n;
    while factor > 1.0 {
        result *= factor;
        if result.is_infinite() {
            return Ok(result);
        }
        factor -= 2.0;
    }
    Ok(result)
}

/// The exact nonnegative-integer double factorial as a `u128`.
///
/// Negative inputs return zero.
///
/// # Errors
///
/// Returns [`ConvenienceError::Overflow`] when the exact result exceeds
/// `u128::MAX`.
///
/// # Examples
///
/// ```
/// use tsci_specials::factorial2_exact;
///
/// assert_eq!(factorial2_exact(7), Ok(105));
/// ```
pub fn factorial2_exact(n: i64) -> Result<u128, ConvenienceError> {
    if n < 0 {
        return Ok(0);
    }
    let mut result = 1_u128;
    let mut factor = n as u128;
    while factor > 1 {
        result = result
            .checked_mul(factor)
            .ok_or_else(|| overflow("factorial2"))?;
        factor -= 2;
    }
    Ok(result)
}

/// The multifactorial `n (n-k) (n-2k) ...` for integer-valued `n`.
///
/// Negative integers return zero. SciPy requires finite integer-valued `n`
/// and a positive integer step.
///
/// # Errors
///
/// Returns [`ConvenienceError::InvalidStep`] for `k <= 0`, and
/// [`ConvenienceError::NonIntegralInput`] when `n` is nonfinite or not an
/// integer.
///
/// # Examples
///
/// ```
/// use tsci_specials::factorialk;
///
/// assert_eq!(factorialk(17.0, 4), Ok(9_945.0));
/// assert!(factorialk(5.0, 0).is_err());
/// ```
pub fn factorialk(n: f64, k: i64) -> Result<f64, ConvenienceError> {
    if k <= 0 {
        return Err(ConvenienceError::InvalidStep { step: k });
    }
    if !n.is_finite() || n.fract() != 0.0 {
        return Err(ConvenienceError::NonIntegralInput {
            function: "factorialk",
            value: n,
        });
    }
    if n < 0.0 {
        return Ok(0.0);
    }
    let step = k as f64;
    let mut factor = n;
    let mut result = 1.0;
    while factor > 0.0 {
        result *= factor;
        if result.is_infinite() {
            return Ok(result);
        }
        let next = factor - step;
        if next == factor {
            return Ok(f64::INFINITY);
        }
        factor = next;
    }
    Ok(result)
}

/// The exact nonnegative-integer multifactorial as a `u128`.
///
/// Negative inputs return zero.
///
/// # Errors
///
/// Returns [`ConvenienceError::InvalidStep`] for `k <= 0`, and
/// [`ConvenienceError::Overflow`] when the exact result exceeds `u128::MAX`.
///
/// # Examples
///
/// ```
/// use tsci_specials::factorialk_exact;
///
/// assert_eq!(factorialk_exact(17, 4), Ok(9_945));
/// ```
pub fn factorialk_exact(n: i64, k: i64) -> Result<u128, ConvenienceError> {
    if k <= 0 {
        return Err(ConvenienceError::InvalidStep { step: k });
    }
    if n < 0 {
        return Ok(0);
    }
    let mut factor = n as u64;
    let step = k as u64;
    let mut result = 1_u128;
    while factor > 0 {
        result = result
            .checked_mul(u128::from(factor))
            .ok_or_else(|| overflow("factorialk"))?;
        if factor < step {
            break;
        }
        factor -= step;
    }
    Ok(result)
}

/// The entropy integrand `-x ln(x)` with SciPy's domain convention.
///
/// It returns zero at zero, negative infinity for negative inputs, and NaN
/// propagates.
///
/// # Examples
///
/// ```
/// use tsci_specials::entr;
///
/// assert_eq!(entr(0.0), 0.0);
/// assert!((entr(0.5) - 0.34657359027997264).abs() <= 2e-16);
/// ```
pub fn entr(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x == 0.0 {
        0.0
    } else if x > 0.0 {
        -x * x.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// The relative entropy integrand `x ln(x/y)` with SciPy's domain convention.
///
/// It returns zero for `x = 0, y >= 0`, positive infinity outside the
/// nonnegative domain, and NaN when the logarithmic expression is undefined
/// for infinite positive operands.
///
/// # Examples
///
/// ```
/// use tsci_specials::rel_entr;
///
/// assert_eq!(rel_entr(0.0, 1.0), 0.0);
/// assert!((rel_entr(2.0, 3.0) - (-0.8109302162163288)).abs() <= 2e-15);
/// ```
pub fn rel_entr(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 && y >= 0.0 {
        return 0.0;
    }
    if x > 0.0 && y > 0.0 {
        if x.is_infinite() || y.is_infinite() {
            if x.is_infinite() && y.is_infinite() {
                return f64::NAN;
            }
            return if x.is_infinite() {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        let relative = (x - y) / y;
        if relative.abs() <= 0.5 {
            x * relative.ln_1p()
        } else {
            x * (x.ln() - y.ln())
        }
    } else {
        f64::INFINITY
    }
}

/// The Kullback–Leibler divergence integrand `x ln(x/y) - x + y`.
///
/// It returns `y` for `x = 0, y >= 0`, positive infinity outside the
/// nonnegative domain, and NaN for infinite positive operands where the
/// defining expression is indeterminate.
///
/// # Examples
///
/// ```
/// use tsci_specials::kl_div;
///
/// assert_eq!(kl_div(0.0, 1.0), 1.0);
/// assert_eq!(kl_div(2.0, 2.0), 0.0);
/// ```
pub fn kl_div(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 && y >= 0.0 {
        return y;
    }
    if x > 0.0 && y > 0.0 {
        if x.is_infinite() || y.is_infinite() {
            return f64::NAN;
        }
        let difference = x - y;
        let relative = difference / y;
        if relative.abs() <= 1e-2 {
            // (1 + r) ln(1 + r) - r = r²/2 - r³/6 + r⁴/12 - ... .
            // Factoring out r² avoids losing the quadratic result to the
            // subtraction of the two O(r) terms in the defining expression.
            let mut sum = 0.5;
            let mut term = 0.5;
            for index in 0..12 {
                term *= -relative * (index + 1) as f64 / (index + 3) as f64;
                sum += term;
            }
            return ((y * relative) * relative) * sum;
        }
        if relative.abs() <= 0.5 {
            x * relative.ln_1p() - difference
        } else {
            // x ln(x/y) - x + y, factored so the product cannot overflow
            // while the finite result can still be represented.
            x.mul_add((x.ln() - y.ln()) - 1.0, y)
        }
    } else {
        f64::INFINITY
    }
}

/// The Huber loss with threshold `delta` and residual `r`.
///
/// A negative threshold returns positive infinity.
///
/// # Examples
///
/// ```
/// use tsci_specials::huber;
///
/// assert_eq!(huber(1.0, 0.5), 0.125);
/// assert_eq!(huber(1.0, 2.0), 1.5);
/// ```
pub fn huber(delta: f64, r: f64) -> f64 {
    if delta < 0.0 {
        return f64::INFINITY;
    }
    if delta.is_nan() || r.is_nan() {
        return f64::NAN;
    }
    if r.abs() <= delta {
        0.5 * r * r
    } else {
        delta * (r.abs() - 0.5 * delta)
    }
}

/// The pseudo-Huber loss `delta² (sqrt(1 + (r/delta)²) - 1)`.
///
/// The calculation avoids cancellation near zero. A negative threshold
/// returns positive infinity; a zero threshold returns zero.
///
/// # Examples
///
/// ```
/// use tsci_specials::pseudo_huber;
///
/// assert!((pseudo_huber(1.0, 2.0) - 1.2360679774997898).abs() <= 2e-15);
/// assert_eq!(pseudo_huber(0.0, 2.0), 0.0);
/// ```
pub fn pseudo_huber(delta: f64, r: f64) -> f64 {
    if delta < 0.0 {
        return f64::INFINITY;
    }
    if delta == 0.0 || r == 0.0 {
        return 0.0;
    }
    if delta.is_nan() || r.is_nan() {
        return f64::NAN;
    }
    if delta.is_infinite() {
        return f64::NAN;
    }
    let magnitude = r.abs();
    if magnitude.is_infinite() {
        return f64::INFINITY;
    }
    // delta (hypot(delta, r) - delta) = delta r² / (hypot(delta, r) + delta),
    // arranged with the smaller of delta and |r| as the ratio. For |r| <= delta
    // the result is (|r| / (1 + hypot(1, ratio))) * |r| ~ r²/2: no intermediate
    // underflows before the final product, which is subnormal or zero only when
    // the true r²/2 is. For |r| > delta, delta/|r| is the ratio.
    if magnitude <= delta {
        let ratio = magnitude / delta;
        (magnitude / (1.0 + 1.0_f64.hypot(ratio))) * magnitude
    } else {
        let ratio = delta / magnitude;
        (delta / (1.0_f64.hypot(ratio) + ratio)) * magnitude
    }
}

/// The periodic Dirichlet sinc `sin(n x/2) / (n sin(x/2))`.
///
/// `n` must be a positive integer; invalid orders and nonfinite `x` return
/// NaN. At removable singularities where `x` is an integer multiple of `2π`,
/// the limit is returned for integer `n`. The phase `n x/2` is kept exactly as
/// a rounded value plus its rounding error, and reduced modulo `2π` from its
/// exact binary significand when it overflows, so large `x` and `n` are
/// accurate as well.
///
/// # Examples
///
/// ```
/// use tsci_specials::diric;
///
/// assert_eq!(diric(0.0, 4.0), 1.0);
/// assert_eq!(diric(2.0 * core::f64::consts::PI, 2.0), -1.0);
/// ```
pub fn diric(x: f64, n: f64) -> f64 {
    if !x.is_finite() || !n.is_finite() || n <= 0.0 || n.fract() != 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || n == 1.0 {
        return 1.0;
    }
    if x.abs() < 2.0 * f64::MIN_POSITIVE {
        // x/2 would be subnormal (and zero for the smallest subnormal x), so
        // use sin(x/2) = x/2 and evaluate sin(n x/2) / (n x/2) from the exact
        // product n x = t + e, which is finite because |x| < 2^-1021.
        let t = n * x;
        if t.abs() < 2.0_f64.powi(-500) {
            // 1 - (n x/2)^2/6 rounds to 1.
            return 1.0;
        }
        let e = n.mul_add(x, -t);
        // t and e are normal here, so the halving is exact.
        let (hi, lo) = (0.5 * t, 0.5 * e);
        return sin_of_sum(hi, lo) / (hi + lo);
    }
    let half_x = 0.5 * x;
    let phase = n * half_x;
    let numerator = if phase.is_finite() {
        // n x/2 = phase + residual exactly; the residual (up to half an ulp of
        // the phase, i.e. up to 0.25 rad for |phase| near 2^53) is kept
        // through the sine addition formula instead of a first-order term.
        let residual = n.mul_add(half_x, -phase);
        sin_of_sum(phase, residual)
    } else {
        // The product overflows but is still m 2^e with an exact integer m;
        // reduce it modulo 2π without forming it.
        crate::generic::reduce::reduce_overflowing_product(n, half_x).sin()
    };
    numerator / (n * half_x.sin())
}

/// `sin(hi + lo)` for an unevaluated sum, by the addition formula.
fn sin_of_sum(hi: f64, lo: f64) -> f64 {
    if lo == 0.0 {
        return hi.sin();
    }
    let (sine, cosine) = hi.sin_cos();
    let (sin_lo, cos_lo) = lo.sin_cos();
    sine.mul_add(cos_lo, cosine * sin_lo)
}
