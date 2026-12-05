//! Real `powm1`, following Boost.Math's `boost/math/special_functions/powm1.hpp`
//! behavior and SciPy v1.16.3's wrapper in `special/boost_special_functions.h` at
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`.

/// Computes `x.powf(y) - 1` with accuracy near `x = 1`.
///
/// The real-valued domain follows SciPy's Boost.Math wrapper: a negative base
/// with a noninteger exponent returns NaN, zero to a negative exponent returns
/// positive infinity, and `x == 1` or `y == 0` returns zero.
///
/// # Examples
///
/// ```
/// use tsci_specials::powm1;
///
/// let got = powm1(1.0 + 1e-10, 10_000.0);
/// let expected = 1.0000005826906204e-6;
/// assert!((got - expected).abs() <= 2e-20);
/// assert!(powm1(-2.0, 0.5).is_nan());
/// ```
pub fn powm1(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 0.0;
    }
    if x == 0.0 {
        if y < 0.0 {
            return f64::INFINITY;
        }
        if y > 0.0 {
            return -1.0;
        }
        return f64::NAN;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if y == 1.0 {
        return x - 1.0;
    }
    if x < 0.0 {
        if !y.is_finite() || y.fract() != 0.0 {
            return f64::NAN;
        }
        if y % 2.0 == 0.0 {
            // The positive-base path uses ln_1p/exp_m1 near one and avoids
            // cancellation in (-x)^y - 1 for even integer exponents.
            return powm1(-x, y);
        }
        let magnitude = (-x).powf(y);
        return -magnitude - 1.0;
    }
    let logarithm = if (x - 1.0).abs() < 0.5 {
        (x - 1.0).ln_1p()
    } else {
        x.ln()
    };
    (y * logarithm).exp_m1()
}
