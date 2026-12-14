//! The evaluation kernels: interval search and the de Boor recursion, translated from SciPy's `__fitpack.cc`.

use crate::Scalar;

/// `numpy.remainder` / Python `%` for floats: the result has the sign of the divisor.
pub(crate) fn py_mod(a: f64, b: f64) -> f64 {
    let mut modulus = a % b;
    if modulus != 0.0 {
        if (b < 0.0) != (modulus < 0.0) {
            modulus += b;
        }
    } else {
        modulus = 0.0f64.copysign(b);
    }
    modulus
}

/// `divmod(a, b)` for floats (numpy's `npy_divmod`, CPython's `float_divmod`).
pub(crate) fn py_divmod(a: f64, b: f64) -> (f64, f64) {
    let mut modulus = a % b;
    let mut div = (a - modulus) / b;
    if modulus != 0.0 {
        if (b < 0.0) != (modulus < 0.0) {
            modulus += b;
            div -= 1.0;
        }
    } else {
        modulus = 0.0f64.copysign(b);
    }
    let floordiv = if div != 0.0 {
        let floor = div.floor();
        if div - floor > 0.5 {
            floor + 1.0
        } else {
            floor
        }
    } else {
        0.0f64.copysign(a / b)
    };
    (floordiv, modulus)
}

/// The interval `l` with `t[l] <= x < t[l + 1]` among `k ..= n - 1` (`n = len(t) - k - 1`), the first or last one outside
/// the base interval when `extrapolate` is set; `None` for NaN, or outside the base interval without extrapolation.
///
/// SciPy's `_find_interval` walks from the previous query's interval; its result does not depend on the start, so a binary
/// search over the interior knots `t[k + 1 .. n]` gives the same interval.
pub(crate) fn find_interval(t: &[f64], k: usize, x: f64, extrapolate: bool) -> Option<usize> {
    let n = t.len() - k - 1;
    if x.is_nan() {
        return None;
    }
    if (x < t[k] || x > t[n]) && !extrapolate {
        return None;
    }
    Some(k + t[k + 1..n].partition_point(|&knot| knot <= x))
}

/// The `k + 1` basis functions of degree `k` (or their `m`-th derivatives) that are nonzero on the interval `ell`, at `x`:
/// `[B_{ell-k}, ..., B_{ell}]` in `result[..=k]`. `result` needs `2 k + 2` entries as scratch.
///
/// `m <= k`; the caller handles `m > k`. Translation of `_deBoor_D`, including its handling of a zero knot span.
pub(crate) fn de_boor(t: &[f64], x: f64, k: usize, ell: usize, m: usize, result: &mut [f64]) {
    debug_assert!(m <= k && result.len() >= 2 * k + 2);
    let (h, hh) = result.split_at_mut(k + 1);
    h[0] = 1.0;
    // k - m standard de Boor iterations
    for j in 1..=(k - m) {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for n in 1..=j {
            let ind = ell + n;
            let (xb, xa) = (t[ind], t[ind - j]);
            if xb == xa {
                h[n] = 0.0;
                continue;
            }
            let w = hh[n - 1] / (xb - xa);
            h[n - 1] += w * (xb - x);
            h[n] = w * (x - xa);
        }
    }
    // m derivative recursions
    for j in (k - m + 1)..=k {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for n in 1..=j {
            let ind = ell + n;
            let (xb, xa) = (t[ind], t[ind - j]);
            if xb == xa {
                // SciPy zeroes `h[m]` here, not `h[n]` (`__fitpack.cc`, `_deBoor_D`); the case needs a zero span on a
                // nonempty interval, so it does not arise for knots with t[ell] < t[ell + 1]. Kept for fidelity.
                h[m] = 0.0;
                continue;
            }
            let w = j as f64 * hh[n - 1] / (xb - xa);
            h[n - 1] -= w;
            h[n] = w;
        }
    }
}

/// `coefficient * weight` for a real weight, componentwise (SciPy evaluates a complex spline as two real ones).
#[inline]
pub(crate) fn scale<T: Scalar>(value: T, weight: f64) -> T {
    T::from_parts(value.re() * weight, value.im() * weight)
}

/// Evaluates the `nu`-th derivative of the spline `(t, c, k)` with `batch` coefficient columns at each `x`, in `[x, batch]`
/// order; NaN where SciPy's is. A derivative order above `k` is the zero polynomial.
pub(crate) fn evaluate<T: Scalar>(
    t: &[f64],
    c: &[T],
    batch: usize,
    k: usize,
    xs: &[f64],
    nu: usize,
    extrapolate: bool,
) -> Vec<T> {
    let mut out = Vec::with_capacity(xs.len() * batch);
    let mut work = vec![0.0; 2 * k + 2];
    let nan = T::from_parts(f64::NAN, f64::NAN);
    for &x in xs {
        let Some(interval) = find_interval(t, k, x, extrapolate) else {
            out.extend(std::iter::repeat_n(nan, batch));
            continue;
        };
        if nu > k {
            out.extend(std::iter::repeat_n(T::zero(), batch));
            continue;
        }
        de_boor(t, x, k, interval, nu, &mut work);
        for b in 0..batch {
            let mut acc = T::zero();
            for (a, &weight) in work[..=k].iter().enumerate() {
                acc = acc + scale(c[(interval + a - k) * batch + b], weight);
            }
            out.push(acc);
        }
    }
    out
}
