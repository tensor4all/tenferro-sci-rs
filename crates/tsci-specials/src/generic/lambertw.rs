//! The real branches `W₀` and `W₋₁` of the Lambert W function, precision-adaptive (#10).
//!
//! Written independently from the NIST Digital Library of Mathematical
//! Functions (DLMF 4.13) and Corless et al. (1996), not translated from xsf.
//! `w = W(x)` solves `w e^w = x`.
//!
//! * Near the branch point `x = -1/e`, with `p = ±√(2 (e x + 1))` (`+` for `W₀`,
//!   `-` for `W₋₁`) and `v = w + 1`: `(v - 1) e^v + 1 = p²/2`, i.e.
//!   `p = v √h(v)` with `h(v) = Σ_{j>=0} 2 (j + 1) v^j/(j + 2)!`, which is
//!   solved by Newton's method without cancellation. `e x + 1 = e (x + 1/e)`
//!   is formed from an exact sum of `x` and `1/e` in four `f64` pieces, so the
//!   result keeps its accuracy down to `x + 1/e = 1e-33` (the residual form
//!   `w e^w - x` would lose a factor `1/p`). Used for `|p| <= 1/2`.
//! * Near zero (`|x| < 1e-20`, `W₀`): the Taylor series
//!   `Σ (-n)^(n-1) x^n/n!` (Corless et al., eq. 3.1).
//! * Elsewhere: one Halley step (DLMF 4.13(iii), cubic) from the `f64` kernel's
//!   value (`xsf::lambertw`, within 2 ulp, used as the starting guess only), on
//!   `w e^w - x`; on `w + ln|w| - ln|x|` for `W₋₁` with `x > -1e-280` (no underflow
//!   of `e^w`) and for `W₀` with `x > 1e300` (no overflow of `w e^w`). Next to the
//!   branch point the Newton iteration in `v` starts from the kernel's value too.
//!
//! The `f64` branch point of xsf (`-0.36787944117144233`, which lies 1.2e-17
//! below `-1/e`) is not special here: `x < -1/e` is exact and gives NaN.

use super::ln;
use super::tables::INV_E_PIECES;
use crate::real::{k, Real};
use crate::xsf;

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `x + 1/e` as a normalized pair, exact to about `2^-210` absolute.
pub(crate) fn branch_distance<T: Real>(x: T) -> T {
    let xh = x.approx_f64();
    let xl = (x - k::<T>(xh)).approx_f64();
    // Shewchuk's grow-expansion of the exact sum of the six terms.
    let terms = [
        xh,
        xl,
        INV_E_PIECES[0],
        INV_E_PIECES[1],
        INV_E_PIECES[2],
        INV_E_PIECES[3],
    ];
    let mut e = [0.0; 6];
    for (n, &t) in terms.iter().enumerate() {
        let mut q = t;
        for h in e[..n].iter_mut() {
            let (s, err) = two_sum(q, *h);
            q = s;
            *h = err;
        }
        e[n] = q;
    }
    // e is increasing in magnitude: the last entry is the leading part.
    let rest: f64 = e[..5].iter().rev().sum();
    let (s, err) = two_sum(e[5], rest);
    T::from_dd(s, err)
}

/// `h(v) = Σ 2 (j + 1) v^j/(j + 2)!` and `h'(v)`, with one division per term:
/// `q = v^(j-1)/(j + 2)!` from the previous `v^(j-1)/(j + 1)!`.
fn h_and_derivative<T: Real>(v: T) -> (T, T) {
    let eps = T::epsilon();
    let mut h = k::<T>(1.0); // j = 0: 2/2!
    let mut dh = T::zero();
    let mut prev = k::<T>(0.5); // v^(j-1)/(j + 1)! at j = 1
    for j in 1..60 {
        let jf = f64::from(j);
        let q = prev / k::<T>(jf + 2.0); // v^(j-1)/(j + 2)!
        prev = q * v; // v^j/(j + 2)!
        let th = k::<T>(2.0 * (jf + 1.0)) * prev;
        let tdh = k::<T>(2.0 * (jf + 1.0) * jf) * q;
        h = h + th;
        dh = dh + tdh;
        if th.abs() <= eps * h.abs() && tdh.abs() <= eps * h.abs() {
            break;
        }
    }
    (h, dh)
}

/// `w = -1 + v` with `p = v √h(v)`, by Newton's method from `v0` (the `f64` kernel's `w + 1`,
/// or `p` where that has the wrong sign).
fn from_branch_point<T: Real>(p: T, v0: f64) -> T {
    if p == T::zero() {
        return -T::one();
    }
    let eps = T::epsilon();
    let mut v = if v0 != 0.0 && (v0 > 0.0) == (p > T::zero()) {
        k::<T>(v0)
    } else {
        p
    };
    for _ in 0..40 {
        let (h, dh) = h_and_derivative(v);
        let sh = h.sqrt();
        let f = v * sh - p;
        let fp = sh + v * dh / (k::<T>(2.0) * sh);
        let dv = f / fp;
        v = v - dv;
        // Quadratic convergence: the next step would change v by about dv^2 (|w| >= 1/2).
        if dv.abs() <= eps * v.abs() || dv.abs() * dv.abs() <= eps * k::<T>(1e-2) {
            break;
        }
    }
    v - T::one()
}

/// `W₀(x)` from its Taylor series for small `|x|`.
fn near_zero<T: Real>(x: T) -> T {
    let eps = T::epsilon();
    let mut sum = T::zero();
    let mut xn = T::one();
    for n in 1..60 {
        let nf = f64::from(n);
        xn = xn * x;
        // c_n = (-n)^(n-1)/n!
        let mut c = T::one();
        for i in 1..n {
            c = c * k::<T>(-nf) / k::<T>(f64::from(i));
        }
        c = c / k::<T>(nf);
        let term = c * xn;
        sum = sum + term;
        if term.abs() <= eps * sum.abs() {
            break;
        }
    }
    sum
}

/// One Halley step on `w e^w - x` (DLMF 4.13(iii)): the start is the `f64` kernel's value,
/// within 2 ulp, so the cubic step leaves an error far below `Float::epsilon()`.
fn halley_residual<T: Real>(x: T, w: T) -> T {
    let ew = w.exp();
    let f = w * ew - x;
    let w1 = w + T::one();
    w - f / (ew * w1 - (w + k::<T>(2.0)) * f / (k::<T>(2.0) * w1))
}

/// One Halley step on `w + ln|w| - ln|x|` (no underflow of `e^w`), for `W₋₁` next to 0.
fn halley_log<T: Real>(x: T, w: T) -> T {
    let f = w + ln(w.abs()) - ln(x.abs());
    let f1 = T::one() + w.recip();
    let f2 = -(w * w).recip();
    w - k::<T>(2.0) * f * f1 / (k::<T>(2.0) * f1 * f1 - f * f2)
}

/// `W_k(x)` for `k = 0` or `-1`; NaN where the value is not real.
pub(crate) fn lambertw<T: Real>(x: T, k_branch: i64) -> T {
    if x.is_nan() || (k_branch != 0 && k_branch != -1) {
        return T::nan();
    }
    if k_branch == -1 && x == T::zero() {
        return T::neg_infinity();
    }
    if k_branch == -1 && x > T::zero() {
        return T::nan();
    }
    if k_branch == 0 && x == T::zero() {
        // W₀(±0) = +0 as SciPy (xsf's series ends with `+ 0.0`).
        return T::zero();
    }
    if x.is_infinite() {
        return if x > T::zero() && k_branch == 0 {
            x
        } else {
            T::nan()
        };
    }
    let d = branch_distance(x);
    if d < T::zero() {
        return T::nan();
    }
    let seed = xsf::lambertw::lambertw_real(x.approx_f64(), k_branch);
    // p^2 = 2 e (x + 1/e). This is only needed near the branch point; for large positive
    // `x`, forming the product first would overflow the Df64 intermediate.
    if d < k::<T>(0.1) {
        let p2 = k::<T>(2.0) * T::E() * d;
        if p2.approx_f64() <= 0.25 {
            let p = p2.sqrt();
            let v0 = if seed.is_finite() { seed + 1.0 } else { 0.0 };
            return from_branch_point(if k_branch == 0 { p } else { -p }, v0);
        }
    }
    let w = k::<T>(seed);
    if k_branch == 0 {
        if x.abs().approx_f64() < 1e-20 {
            // Two or three terms; e^w - 1 would be all rounding.
            return near_zero(x);
        }
        if x.approx_f64() > 1e300 {
            // w e^w would round to +inf next to f64::MAX.
            return halley_log(x, w);
        }
        halley_residual(x, w)
    } else if x.approx_f64() > -1e-280 {
        halley_log(x, w)
    } else {
        halley_residual(x, w)
    }
}
