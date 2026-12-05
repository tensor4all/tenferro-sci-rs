//! Domain and endpoint conventions ported from scipy/xsf, include/xsf/cephes/pdtr.h,
//! 31177fd9a458539cf05c04d215341245d0245e53 (Cephes, Stephen L. Moshier,
//! 1984, 1987, 1995; SciPy developers 2024). See LICENSE-BSD-3-Clause-cephes.
//! Evaluation composes the crate's incomplete gamma functions. The large-count
//! recurrence is independently implemented from DLMF 8.8.6.
use crate::generic::incomplete_gamma::{exp, log_factor};
use crate::generic::ln;
use crate::Real;

fn probability<T: Real>(k: T, mean: T, upper_tail: bool) -> T {
    if k < T::zero() || mean < T::zero() {
        return T::nan();
    }
    // xsf checks the zero mean before propagating a NaN count.
    if mean == T::zero() {
        return if upper_tail { T::zero() } else { T::one() };
    }
    if k.is_nan() || mean.is_nan() || (k.is_infinite() && mean.is_infinite()) {
        return T::nan();
    }
    if k.is_infinite() || mean.is_infinite() {
        return if k.is_infinite() != upper_tail {
            T::one()
        } else {
            T::zero()
        };
    }
    let count = k.floor();
    let shape = count + T::one();
    if count.is_finite() && shape - count != T::one() {
        // Q(k+1,m) = Q(k,m) + m^k exp(-m)/Gamma(k+1).
        // At large counts k+1 may round to k or k+2 even though the mass
        // remains significant. Apply the unit recurrence without rounding k+1.
        let mass = exp(log_factor(count, mean) - ln(count));
        if upper_tail {
            crate::gammainc(count, mean) - mass
        } else {
            crate::gammaincc(count, mean) + mass
        }
    } else if upper_tail {
        crate::gammainc(shape, mean)
    } else {
        crate::gammaincc(shape, mean)
    }
}

/// Poisson cumulative probability `P(N <= floor(k))` for a given `mean`.
///
/// The real count is floored in the caller's scalar type. Negative counts or
/// means return NaN. At zero mean the result is one, including for a NaN count;
/// other NaN inputs propagate. An infinite count and finite mean give one,
/// an infinite mean and finite count give zero, and two infinities give NaN.
///
/// Accuracy budgets and iteration limits are inherited from [`crate::gammaincc`].
/// The inclusive unit shift is retained even when `floor(k) + 1` is unrepresentable.
///
/// ```
/// assert!((tsci_specials::pdtr(0.5_f64, 1.) - (-1_f64).exp()).abs() < 1e-15);
/// ```
pub fn pdtr<T: Real>(k: T, mean: T) -> T {
    probability(k, mean, false)
}

/// Poisson survival probability `P(N > floor(k))` for a given `mean`.
///
/// Evaluates the upper tail directly. The count is floored in the caller's
/// scalar type. Domains and NaN ordering match [`pdtr`], with zero mean giving
/// zero, infinite count giving zero, and infinite mean giving one. Accuracy
/// budgets and iteration limits are inherited from [`crate::gammainc`].
///
/// ```
/// assert!((tsci_specials::pdtrc(0_f64, 1.) - (1. - (-1_f64).exp())).abs() < 1e-15);
/// ```
pub fn pdtrc<T: Real>(k: T, mean: T) -> T {
    probability(k, mean, true)
}

/// Mean `m` satisfying `pdtr(k, m) = p`, for an integer count `k`.
///
/// The domain is `k >= 0` and `0 <= p < 1`; invalid inputs return NaN.
/// Probability zero returns positive infinity. Probability one is outside the
/// legacy Poisson inverse domain. The full `i64` count is accepted without
/// overflowing `k + 1`; double-double evaluation retains its exact shape.
/// Unlike SciPy's legacy wrapper, this API requires an integer count explicitly.
/// Accuracy budgets and convergence behavior are those of [`crate::gammainccinv`].
///
/// ```
/// assert!((tsci_specials::pdtri(0, 0.5_f64) - 2_f64.ln()).abs() < 1e-15);
/// assert!(tsci_specials::pdtri(0, 1_f64).is_nan());
/// ```
pub fn pdtri<T: Real>(k: i64, p: T) -> T {
    if k < 0 || p.is_nan() || p < T::zero() || p >= T::one() {
        return T::nan();
    }
    if p == T::zero() {
        return T::infinity();
    }
    let n = i128::from(k) + 1;
    let hi = n as f64;
    let lo = (n - hi as i128) as f64;
    crate::gammainccinv(T::from_dd(hi, lo), p)
}
