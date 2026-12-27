//! `gdtrib` in the scalar's own arithmetic: the root of `ln(F(b, y) / t)` for
//! the smaller tail (`F = P, t = p`, or `F = Q, t = 1 - p`), with the incomplete
//! gamma of [`super::incomplete_gamma`] and the bracketing of `xsf/cdflib.rs`.
//! No `f64` result enters as a value or as a starting point. The `f64` path
//! also comes here for a subnormal `p`.

use super::elementary::{expm1, log1p};
use super::incomplete_gamma::{exp, inverse_tail};
use super::lgam1p::lgam1p;
use super::{div, ldexp, ln, mul};
use crate::real::{k, Real};
use crate::xsf::cdflib::{
    boundary, bracket_root_for_cdf_inversion, find_root_chandrupatla, Bracket,
};

pub(crate) fn gdtrib<T: Real>(a: T, p: T, x: T) -> T {
    if let Some(value) = boundary(a, p, x) {
        return value;
    }
    let upper = p > k(0.5);
    let t = if upper { T::one() - p } else { p };
    shape(a, x, t, upper)
}

/// The shape `b` with `P(b, a x) = t`, or `Q(b, a x) = t` if `upper`, for
/// `a > 0`, `x > 0` and `0 < t <= 1/2`.
pub(crate) fn shape<T: Real>(a: T, x: T, t: T, upper: bool) -> T {
    let y = mul(a, x);
    if y.is_infinite() {
        return T::infinity();
    }
    // Below this the values near the root lose their low words, so both
    // sides are scaled by 2^600.
    let scaled = t < k(1e-280);
    let shift = if scaled {
        k::<T>(600.0) * T::LN_2()
    } else {
        T::zero()
    };
    let target = if scaled { ldexp(t, 600) } else { t };
    // Below 2^-800 the product a x keeps few digits or none: DLMF 8.7.1,
    // P(b, y) = y^b / Gamma(b + 1) (1 + O(y)), from ln a + ln x.
    let ln_y = (y < k(2.0_f64.powi(-800))).then(|| ln(a) + ln(x));
    let tail = |b: T| -> T {
        match ln_y {
            Some(ln_y) => {
                let log_lower = mul(b, ln_y) - lgam1p(b);
                if upper {
                    mul(-expm1(log_lower), exp(shift))
                } else {
                    exp(log_lower + shift)
                }
            }
            None => inverse_tail(b, y, upper, shift),
        }
    };
    // For b <= 2^-200, Q(b, y) = b E1(y) (1 + O(b ln y)): the shape is linear
    // in q, and no kernel is evaluated at a shape whose low word is lost.
    let smallest = k::<T>(2.0_f64.powi(-200));
    if upper {
        let at_smallest = tail(smallest);
        if at_smallest >= target {
            return mul(div(target, at_smallest), smallest);
        }
    }
    // Decreasing in b, as in the f64 objective.
    let func = |b: T| -> T {
        let value = tail(b);
        if value.is_nan() {
            return value;
        }
        let ratio = if value == T::zero() {
            k(-1e4)
        } else if (value - target).abs() < target * k(0.5) {
            log1p((value - target) / target)
        } else {
            ln(value) - ln(target)
        };
        if upper {
            -ratio
        } else {
            ratio
        }
    };
    match bracket_root_for_cdf_inversion(
        func,
        T::one(),
        k(f64::MIN_POSITIVE),
        k(f64::MAX),
        k(-0.875),
        k(7.0),
        k(0.125),
        k(8.0),
        false,
        342,
    ) {
        // Bisection alone needs about 110 steps from a bracket of ratio 8.
        Bracket::Found(xl, xr, fl, fr) => {
            find_root_chandrupatla(func, xl, xr, fl, fr, T::epsilon(), T::zero(), 200)
                .unwrap_or(T::nan())
        }
        Bracket::Underflow => T::zero(),
        Bracket::Overflow => T::infinity(),
        Bracket::Failed => T::nan(),
    }
}
