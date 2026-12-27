//! The Box-Cox transforms and their inverses, precision-adaptive (#20).
//!
//! Written independently from the definitions
//! `y = (x^lmbda - 1)/lmbda` (`ln x` for `lmbda = 0`) and
//! `x = (1 + lmbda y)^(1/lmbda)` (`e^y` for `lmbda = 0`), with the type's own
//! `exp`, `ln`, `ln_1p` and `exp_m1`; no code was translated.
//!
//! * Forward: with `l = ln x` (`ln(1 + (x - 1))` near 1, where `x - 1` is
//!   exact) and `z = lmbda l`, `l (e^z - 1)/z` for `|z| <= 1`, which holds
//!   for `lmbda -> 0`; `-1/lmbda` for `z < -80`, where `e^z` is below the
//!   epsilon; `e^(z/2) (e^(z/2)/lmbda)` for `z > 700`, where `e^z` overflows
//!   before the quotient does.
//! * Inverse: `w = ln(1 + lmbda y)/lmbda`, then `e^w` or `e^w - 1`. Next to
//!   `lmbda y = -1` the sum `1 + lmbda y` is formed exactly from the partial
//!   products of the four words and rounded once.
//!
//! NaN, infinite `lmbda` and infinite `y` take SciPy's values from the `f64`
//! port, and so does
//! `lmbda y` that rounds to -1 although `1 + lmbda y < 0`.

use super::elementary::{expm1, exprel, log1p};
use super::{div, div_tiny, ln, mul};
use crate::real::{k, Real};
use crate::xsf::boxcox as kernels;

/// `ln x`, with `x - 1` (exact) as the argument near 1.
fn ln_near_one<T: Real>(x: T) -> T {
    if x == T::zero() {
        T::neg_infinity()
    } else if x < T::zero() {
        T::nan()
    } else if x.is_infinite() {
        x
    } else if (x - T::one()).abs() < k(0.5) {
        log1p(x - T::one())
    } else {
        ln(x)
    }
}

/// `(e^(lmbda l) - 1)/lmbda` for finite or infinite `l` and finite `lmbda`.
fn from_log<T: Real>(l: T, lmbda: T) -> T {
    if l.is_nan() {
        return l;
    }
    if lmbda == T::zero() || l == T::zero() {
        return l;
    }
    let negative = lmbda < T::zero();
    // -1/lmbda, also where 1/lmbda overflows the double-double division.
    let minus_reciprocal = || {
        if negative {
            div_tiny(T::one(), -lmbda)
        } else {
            div_tiny(-T::one(), lmbda)
        }
    };
    if l.is_infinite() {
        return if (l > T::zero()) == negative {
            minus_reciprocal()
        } else {
            l
        };
    }
    let z = mul(lmbda, l);
    let zf = z.approx_f64();
    if zf.abs() <= 1.0 {
        mul(l, exprel(z))
    } else if zf < -80.0 {
        minus_reciprocal()
    } else if zf < 700.0 {
        div(expm1(z), lmbda)
    } else if zf < 1500.0 {
        let h = (z * k(0.5)).exp();
        mul(h, div(h, lmbda))
    } else if negative {
        T::neg_infinity()
    } else {
        T::infinity()
    }
}

pub(crate) fn boxcox<T: Real>(x: T, lmbda: T) -> T {
    let (xf, lf) = (x.approx_f64(), lmbda.approx_f64());
    // An infinite x goes on: -1/lmbda needs both words.
    if xf.is_nan() || !lf.is_finite() {
        return T::from_dd(kernels::boxcox(xf, lf), 0.0);
    }
    from_log(ln_near_one(x), lmbda)
}

pub(crate) fn boxcox1p<T: Real>(x: T, lmbda: T) -> T {
    let (xf, lf) = (x.approx_f64(), lmbda.approx_f64());
    // An infinite x goes on: -1/lmbda needs both words.
    if xf.is_nan() || !lf.is_finite() {
        return T::from_dd(kernels::boxcox1p(xf, lf), 0.0);
    }
    // ln(1 + x) = x below the epsilon; this also keeps subnormal x and -0.
    let l = if xf.abs() < 2.0_f64.powi(-120) {
        x
    } else {
        log1p(x)
    };
    from_log(l, lmbda)
}

/// `(a + b, the rounding error)`, exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// The two `f64` words of `x`.
fn words<T: Real>(x: T) -> [f64; 2] {
    let hi = x.approx_f64();
    [hi, (x - T::from_dd(hi, 0.0)).approx_f64()]
}

/// `1 + a b` with a relative error of the epsilon also under cancellation, for
/// `a b` near -1: the four partial products with their `fma` errors and 1 are
/// distilled by repeated exact additions.
fn one_plus_product<T: Real>(a: T, b: T) -> T {
    let mut v = [0.0_f64; 9];
    v[8] = 1.0;
    let mut n = 0;
    for p in words(a) {
        for q in words(b) {
            let product = p * q;
            v[n] = p.mul_add(q, -product);
            v[n + 1] = product;
            n += 2;
        }
    }
    // Each pass moves the sum into the last element and leaves the exact
    // rounding errors before it, gaining about 53 bits.
    for _ in 0..6 {
        for i in 1..v.len() {
            let (s, e) = two_sum(v[i], v[i - 1]);
            v[i] = s;
            v[i - 1] = e;
        }
    }
    v.iter().fold(T::zero(), |sum, &x| sum + k(x))
}

/// `ln(1 + lmbda y)/lmbda` for finite `y` and finite nonzero `lmbda`.
fn exponent<T: Real>(y: T, lmbda: T) -> T {
    let t = mul(lmbda, y);
    let tf = t.approx_f64();
    if tf.abs() < 2.0_f64.powi(-110) {
        // ln(1 + t)/lmbda = y (1 - t/2 + ...).
        return y;
    }
    if tf > 2.0_f64.powi(900) {
        // ln(1 + t) = ln|lmbda| + ln|y| + 1/t, and 1/t is negligible; the
        // product itself may overflow.
        return div(ln(lmbda.abs()) + ln(y.abs()), lmbda);
    }
    if (-2.0..-0.5).contains(&tf) {
        let s = one_plus_product(lmbda, y);
        if s > T::zero() {
            return div(ln(s), lmbda);
        }
        if s == T::zero() || t == -T::one() {
            return div(T::neg_infinity(), lmbda);
        }
        return T::nan();
    }
    div(log1p(t), lmbda)
}

/// `e^w`, also next to the overflow threshold, and in `f64` below -708, where
/// the low word is subnormal and the type's `exp` returns 0 early.
fn exp<T: Real>(w: T) -> T {
    let wf = w.approx_f64();
    if wf > 710.0 {
        T::infinity()
    } else if wf > 700.0 {
        let h = (w * k(0.5)).exp();
        mul(h, h)
    } else if wf < -708.0 {
        let low = words(w)[1];
        T::from_dd(
            wf.exp() * (1.0 + if wf.is_finite() { low } else { 0.0 }),
            0.0,
        )
    } else {
        w.exp()
    }
}

pub(crate) fn inv_boxcox<T: Real>(y: T, lmbda: T) -> T {
    let (yf, lf) = (y.approx_f64(), lmbda.approx_f64());
    if !yf.is_finite() || !lf.is_finite() {
        return T::from_dd(kernels::inv_boxcox(yf, lf), 0.0);
    }
    if lmbda == T::zero() {
        exp(y)
    } else {
        exp(exponent(y, lmbda))
    }
}

pub(crate) fn inv_boxcox1p<T: Real>(y: T, lmbda: T) -> T {
    let (yf, lf) = (y.approx_f64(), lmbda.approx_f64());
    if !yf.is_finite() || !lf.is_finite() {
        return T::from_dd(kernels::inv_boxcox1p(yf, lf), 0.0);
    }
    let w = if lmbda == T::zero() {
        y
    } else {
        exponent(y, lmbda)
    };
    if w == T::zero() {
        // e^w - 1 keeps the sign of y.
        y
    } else if w.approx_f64() > 700.0 {
        // The 1 is below the epsilon of e^w.
        exp(w)
    } else if w.approx_f64() < -80.0 {
        -T::one()
    } else {
        expm1(w)
    }
}
