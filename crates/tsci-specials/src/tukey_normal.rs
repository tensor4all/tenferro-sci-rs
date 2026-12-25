//! `tklmbda` (the Tukey lambda distribution function) and `nrdtrimn`, `nrdtrisd` (a normal
//! distribution's mean or standard deviation from one point of its CDF), with SciPy 1.16.3's
//! names and argument order.
//!
//! `tklmbda` is written independently: SciPy (commit `b9105ccc`) uses xsf's `cephes/tukey.h`,
//! a bisection to the absolute width `1e-14`. `nrdtrimn` and `nrdtrisd` are the closed forms
//! of the normal CDF `Φ((x - mean)/std) = p` (DLMF 7.2.1), which SciPy evaluates with CDFLIB's
//! `cdfnor`; the normal quantile is the crate's [`ndtri`](crate::ndtri).
//!
//! # `tklmbda`
//!
//! The quantile is `Q(p) = (p^l - (1-p)^l)/l`, and `Q(1-p) = -Q(p)`, so only the lower tail
//! `p <= 1/2` is solved, for `y = abs(x)`. With `s = ln(p/(1-p))` the equation is
//! `-Q(p) = max(p^l, (1-p)^l) * (1 - e^(-abs(l s)))/abs(l) = y`: a product of positive
//! factors, with no cancellation for any `l`, and `-s = y` at `l = 0`. Towards the end of the
//! support (`l > 0`, `l y > 1/2`) the equation is `1 - (1-p)^l + p^l = 1 - l y`, two positive
//! terms against a right side computed with one rounding. The root is found by bisection on the
//! bit pattern of `p`, at most 62 steps down to adjacent doubles.

use crate::xsf::ndtri::ndtri;

/// The Tukey lambda distribution function (SciPy's `tklmbda(x, lmbda)`): the `p` with
/// `(p^lmbda - (1-p)^lmbda)/lmbda = x`, and `1/(1 + e^-x)` (logistic) at `lmbda = 0`. `f64`
/// only.
///
/// For `lmbda > 0` the support is `[-1/lmbda, 1/lmbda]`, decided in exact arithmetic; outside
/// it the value is 0 or 1. `x = 0` gives 1/2 for every `lmbda`. The limits are returned at
/// `x = ±inf` (0, 1), `lmbda = +inf` (a step at 0) and `lmbda = -inf` (1/2). A NaN argument
/// gives NaN.
///
/// Accuracy: the smaller tail `p` is right to `8 ε (1 + κ) p` (`ε = 2^-52`) plus 4
/// minimum-subnormal units, where `κ` is the condition number of the equation solved
/// (below about 1100 wherever `p` is a normal number); for `x > 0` the value is `1 - p`
/// with `ε` more. SciPy 1.16.3 has an absolute accuracy of about `1e-14`.
///
/// # Examples
///
/// ```
/// use tsci_specials::tklmbda;
///
/// // lmbda = 1 is the uniform distribution on [-1, 1], lmbda = 0 the logistic one.
/// assert_eq!(tklmbda(0.5, 1.0), 0.75);
/// assert!((tklmbda(-3.0, 0.0) - 0.04742587317756678).abs() < 1e-16);
/// // The lower tail keeps its relative accuracy.
/// assert!((tklmbda(-1e10, -1.0) / 1e-10 - 1.0).abs() < 1e-9);
/// ```
pub fn tklmbda(x: f64, lmbda: f64) -> f64 {
    if x.is_nan() || lmbda.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.5;
    }
    let p = lower_tail(x.abs(), lmbda);
    if x < 0.0 {
        p
    } else {
        1.0 - p
    }
}

/// The `p` in `[0, 1/2]` with `-Q(p) = y`, for `y > 0`.
fn lower_tail(y: f64, l: f64) -> f64 {
    if y == f64::INFINITY || l == f64::INFINITY {
        return 0.0;
    }
    if l == f64::NEG_INFINITY {
        return 0.5;
    }
    if l == 0.0 {
        let e = (-y).exp();
        return e / (1.0 + e);
    }
    if l > 0.0 {
        // 1 - l y with one rounding: its sign says whether y is inside the support.
        let t = (-l).mul_add(y, 1.0);
        if t <= 0.0 {
            return 0.0;
        }
        if t < 0.5 {
            return bisect(|p| -(l * (-p).ln_1p()).exp_m1() + p.powf(l) < t);
        }
    }
    let m = l.abs();
    bisect(move |p| {
        // -ln(p/(1-p)), with 1 - 2p exact next to 1/2.
        let minus_s = if p > 0.25 {
            ((1.0 - 2.0 * p) / p).ln_1p()
        } else {
            (-p).ln_1p() - p.ln()
        };
        let z = m * minus_s;
        let gap = -(-z).exp_m1();
        if l >= 1.0 {
            // l y <= 1/2 here; dividing by a huge l would lose bits.
            let ly = l * y;
            if ly > 1e-290 {
                (l * (-p).ln_1p()).exp() * gap > ly
            } else {
                // (1-p)^l is next to the subnormals: compare the logarithms.
                l * (-p).ln_1p() + gap.ln() > l.ln() + y.ln()
            }
        } else {
            let e = if z < 1e-17 { minus_s } else { gap / m };
            let power = if l > 0.0 {
                (l * (-p).ln_1p()).exp()
            } else {
                p.powf(l)
            };
            if power.is_finite() {
                power * e > y
            } else {
                // Only l < 0: p^l overflows where p^l gap / abs(l) may not. Split it into two
                // factors h = sqrt(p^l / abs(l)) in range (l / 2 is exact), so that no
                // logarithm of the size of 700 is rounded. gap goes in between: h * h alone
                // can overflow next to p = 1/2, where gap is small and the product is not.
                let h = p.powf(0.5 * l) / m.sqrt();
                h * gap * h > y
            }
        }
    })
}

/// The upper end of the last interval of a bisection over the doubles of `[0, 1/2]`;
/// `below(p)` says that the root lies above `p`. 0 if the root is below the smallest subnormal.
fn bisect(below: impl Fn(f64) -> bool) -> f64 {
    let (mut lo, mut hi) = (0_u64, 0.5_f64.to_bits());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if below(f64::from_bits(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if lo == 0 && hi == 1 {
        0.0
    } else {
        f64::from_bits(hi)
    }
}

/// The mean of the normal distribution with standard deviation `std` whose CDF at `x` is `p`
/// (SciPy's `nrdtrimn(p, std, x)`): `x - std * ndtri(p)`. `f64` only.
///
/// `p = 0` gives `+inf` and `p = 1` gives `-inf`, the limits (SciPy 1.16.3: NaN). NaN for
/// `std <= 0`, `p` outside `[0, 1]`, a NaN argument, or a difference of infinities.
///
/// The result is a difference and can cancel, so its error bound is absolute:
/// `ε (8 std abs(ndtri(p)) + abs(mean))` (`ε = 2^-52`) plus 2 minimum-subnormal units. There
/// is no relative accuracy next to `x = std * ndtri(p)`: the relative bound is `8 ε κ`, with
/// `κ = std abs(ndtri(p)) / abs(mean)`.
///
/// # Examples
///
/// ```
/// use tsci_specials::{ndtr, nrdtrimn};
///
/// let mean = nrdtrimn(0.3, 2.0, 1.0);
/// assert!((ndtr((1.0 - mean) / 2.0) - 0.3).abs() < 1e-15);
/// assert_eq!(nrdtrimn(0.5, 3.0, 1.5), 1.5);
/// ```
pub fn nrdtrimn(p: f64, std: f64, x: f64) -> f64 {
    if x.is_nan() || std.is_nan() || std <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.5 {
        // Also for std = inf, where std * ndtri(p) would be inf * 0.
        return x;
    }
    // One rounding, and no overflow of std * z on the way to a finite mean.
    (-std).mul_add(ndtri(p), x)
}

/// The standard deviation of the normal distribution with mean `mn` whose CDF at `x` is `p`
/// (SciPy's `nrdtrisd(mn, p, x)`): `(x - mn) / ndtri(p)`. `f64` only.
///
/// Only a positive result is returned:
///
/// * NaN if no standard deviation solves it: `x - mn` and `p - 1/2` differ in sign, or
///   `x = mn` and `p != 1/2` (SciPy 1.16.3 returns a negative number or zero);
/// * NaN at `p = 1/2` with `x = mn`, where every standard deviation does;
/// * `+inf` at `p = 1/2` with `x != mn`, the limit (SciPy: about `1.5e16 (x - mn)`);
/// * `+0` at `p = 0` or `p = 1` with the matching sign, the limit (SciPy: NaN);
/// * NaN for `p` outside `[0, 1]`, a NaN argument, or a difference of infinities.
///
/// The relative error is at most `8 ε` (`ε = 2^-52`), plus 2 minimum-subnormal units.
///
/// # Examples
///
/// ```
/// use tsci_specials::{ndtr, nrdtrisd};
///
/// let std = nrdtrisd(1.0, 0.3, -0.5);
/// assert!((ndtr((-0.5 - 1.0) / std) - 0.3).abs() < 1e-15);
/// assert!(nrdtrisd(1.0, 0.7, -0.5).is_nan());
/// ```
pub fn nrdtrisd(mn: f64, p: f64, x: f64) -> f64 {
    let d = x - mn;
    if d.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.5 {
        return if d == 0.0 { f64::NAN } else { f64::INFINITY };
    }
    let z = ndtri(p);
    if d == 0.0 || (d > 0.0) != (z > 0.0) {
        return f64::NAN;
    }
    if d.is_infinite() && x.is_finite() && mn.is_finite() {
        // x - mn overflows; the quotient need not.
        (0.5 * x - 0.5 * mn) / z * 2.0
    } else {
        d / z
    }
}
