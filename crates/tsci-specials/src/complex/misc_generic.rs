//! Precision-adaptive (`Strategy::Adaptive`, `Df64`) complex miscellaneous
//! functions (#178).
//!
//! Written independently from the DLMF; no code is ported:
//!
//! * `log1p`, `xlogy`, `xlog1py`: `ln w = (1/2) ln|w|² + i ph w` (DLMF 4.2.3), with
//!   `|w|² - 1` (for `w = 1 + z`: `2x + x² + y²`) summed exactly from the words of
//!   the double-double inputs (Dekker's product and Knuth's TwoSum, combined by
//!   Shewchuk's expansion growth) for `1/4 <= |w|² < 4`ish, so the real part keeps its
//!   relative accuracy next to the circle `|w| = 1`; elsewhere `ln|w|` directly.
//! * `expm1`: `Re = expm1(x) cos y + (cos y - 1)`, `Im = e^x sin y` (DLMF 4.5.7 and
//!   4.21.10 with `cos y - 1 = -2 sin²(y/2)`).
//! * `lambertw`: the `f64` value refined by Halley's iteration on `w e^w = z`
//!   (DLMF 4.13.1), with the real branches through the crate's real `Df64` `lambertw`.
//!   Next to the branch point `z = -1/e`, where that residual cancels and the iteration
//!   need not converge, `lambertw_near_branch_point` solves for `w + 1` instead (`f64` too).
//! * `kelvin`: the crate's real `Df64` Kelvin functions combined as
//!   `ber + i bei` etc. (DLMF 10.61.1-2).

use num_complex::Complex;

use super::helpers::{
    cabs, carg, cdiv, cexp, cis_finite, cis_nan, cln, cmul, cnan, cscale, from_c64, to_c64,
};
use crate::generic::elementary::{cosm1, expm1 as real_expm1, log1p as real_log1p};
use crate::generic::reduce::reduce_2pi;
use crate::real::{k, Real};
use crate::xsf::two_word::{two_prod, two_sum};

/// The two words `(hi, lo)` of `x` (`lo = 0` for `f64`).
fn words<T: Real>(x: T) -> (f64, f64) {
    let hi = x.approx_f64();
    if !hi.is_finite() {
        return (hi, 0.0);
    }
    (hi, (x - k::<T>(hi)).approx_f64())
}

/// Push the terms of `x²` for `x = h + l` (exact up to `l²`, which is rounded once).
fn push_square(terms: &mut Vec<f64>, (h, l): (f64, f64)) {
    let (p, e) = two_prod(h, h);
    terms.push(p);
    terms.push(e);
    let (p, e) = two_prod(2.0 * h, l);
    terms.push(p);
    terms.push(e);
    terms.push(l * l);
}

/// The sum of `terms`, exact as a non-overlapping expansion (Shewchuk's
/// `GROW-EXPANSION`), then rounded to `T` by adding the components from the smallest.
fn expansion_sum<T: Real>(terms: &[f64]) -> T {
    let mut e: Vec<f64> = Vec::with_capacity(terms.len());
    for &t in terms {
        let mut q = t;
        let mut next = Vec::with_capacity(e.len() + 1);
        for &ei in &e {
            let (s, err) = two_sum(q, ei);
            if err != 0.0 {
                next.push(err);
            }
            q = s;
        }
        next.push(q);
        e = next;
    }
    let mut acc = T::zero();
    for &ei in &e {
        acc = acc + k::<T>(ei);
    }
    acc
}

/// `|w|² - 1` exactly up to the final rounding, for `|w| < 4`.
fn norm_sq_minus_one<T: Real>(w: Complex<T>) -> T {
    let mut terms = Vec::with_capacity(11);
    push_square(&mut terms, words(w.re));
    push_square(&mut terms, words(w.im));
    terms.push(-1.0);
    expansion_sum(&terms)
}

/// `|1 + z|² - 1 = 2x + x² + y²` exactly up to the final rounding, for `|z| < 4`.
fn norm_sq_one_plus_minus_one<T: Real>(z: Complex<T>) -> T {
    let mut terms = Vec::with_capacity(12);
    let (h, l) = words(z.re);
    terms.push(2.0 * h);
    terms.push(2.0 * l);
    push_square(&mut terms, (h, l));
    push_square(&mut terms, words(z.im));
    expansion_sum(&terms)
}

/// Principal `ln w`, accurate in the real part next to `|w| = 1` (DLMF 4.2.3).
fn cln_accurate<T: Real>(w: Complex<T>) -> Complex<T> {
    if !cis_finite(w) {
        return cln(w);
    }
    let m = w.re.abs().approx_f64().max(w.im.abs().approx_f64());
    if (0.5..2.0).contains(&m) {
        let u = norm_sq_minus_one(w);
        return Complex::new(k::<T>(0.5) * real_log1p(u), carg(w));
    }
    cln(w)
}

/// `atan2` of non-finite arguments, which are multiples of `π/4`, with `T`'s `π`.
fn arg_nonfinite<T: Real>(y: f64, x: f64) -> T {
    let a = y.atan2(x);
    if a.is_nan() {
        return T::nan();
    }
    let q = (a / core::f64::consts::FRAC_PI_4).round();
    k::<T>(q) * T::FRAC_PI_4()
}

/// Complex `log(1 + z)`.
pub(super) fn log1p<T: Real>(z: Complex<T>) -> Complex<T> {
    if !cis_finite(z) {
        let zr = z.re.approx_f64() + 1.0;
        let zi = z.im.approx_f64();
        if zr.is_nan() && zi.is_nan() {
            return cnan();
        }
        return Complex::new(T::from_dd(zr.hypot(zi).ln(), 0.0), arg_nonfinite(zi, zr));
    }
    if z.im == T::zero() && z.re >= -T::one() {
        return Complex::new(real_log1p(z.re), T::zero());
    }
    let one_plus = Complex::new(T::one() + z.re, z.im);
    if cabs(z).approx_f64() < 4.0 {
        let u = norm_sq_one_plus_minus_one(z);
        if u.approx_f64() >= -0.75 {
            return Complex::new(k::<T>(0.5) * real_log1p(u), carg(one_plus));
        }
        // |1 + z| < 1/2: u = |1 + z|^2 - 1 next to -1 cannot carry |1 + z|^2 in two words,
        // while 1 + x is exact here (x in [-3/2, -1/2], Sterbenz's lemma in each word) and
        // ln|1 + z| has no cancellation.
    }
    cln(one_plus)
}

/// Complex `exp(z) - 1`.
pub(super) fn expm1<T: Real>(z: Complex<T>) -> Complex<T> {
    if !cis_finite(z) {
        // Exact special values (`-1`, `±∞`, NaN, signed zero).
        return from_c64(crate::xsf::complex_misc::expm1_complex(to_c64(z)));
    }
    if z.im == T::zero() {
        return Complex::new(real_expm1(z.re), z.im);
    }
    let x = z.re;
    if x.approx_f64() > 700.0 {
        // `-1` is below the last bit; `cexp` rescales near overflow.
        return cexp(z);
    }
    let y = if z.im.abs().approx_f64() > 1e6 {
        reduce_2pi(z.im)
    } else {
        z.im
    };
    let (c, s) = (y.cos(), y.sin());
    let em1 = real_expm1(x);
    let re = em1 * c + cosm1(y);
    let im = if x.approx_f64() > -1.0 {
        (em1 + T::one()) * s
    } else {
        x.exp() * s
    };
    Complex::new(re, im)
}

/// Complex `x ln y`, `0` at `x = 0` unless `y` is NaN.
pub(super) fn xlogy<T: Real>(x: Complex<T>, y: Complex<T>) -> Complex<T> {
    if x.re == T::zero() && x.im == T::zero() && !cis_nan(y) {
        return Complex::new(T::zero(), T::zero());
    }
    cmul(x, cln_accurate(y))
}

/// Complex `x ln(1 + y)`, `0` at `x = 0` unless `y` is NaN.
pub(super) fn xlog1py<T: Real>(x: Complex<T>, y: Complex<T>) -> Complex<T> {
    if x.re == T::zero() && x.im == T::zero() && !cis_nan(y) {
        return Complex::new(T::zero(), T::zero());
    }
    cmul(x, log1p(y))
}

/// Principal square root (DLMF 4.2.29). `below` selects the side of the cut, `Im z = -0`: the
/// caller reads it from its own argument, since arithmetic in `Df64` can lose the sign of a zero.
fn csqrt<T: Real>(z: Complex<T>, below: bool) -> Complex<T> {
    let m = cabs(z);
    if m == T::zero() {
        return Complex::new(T::zero(), z.im);
    }
    let two = k::<T>(2.0);
    if z.re >= T::zero() {
        let r = ((m + z.re) / two).sqrt();
        Complex::new(r, z.im / (two * r))
    } else {
        let i = ((m - z.re) / two).sqrt();
        let re = z.im.abs() / (two * i);
        Complex::new(re, if below { -i } else { i })
    }
}

/// `h(v) = Σ_{j>=0} 2 (j + 1) v^j/(j + 2)!` and `h'(v)` for `|v| < 1`.
fn branch_series<T: Real>(v: Complex<T>) -> (Complex<T>, Complex<T>) {
    let eps = T::epsilon();
    let mut h = Complex::new(T::one(), T::zero());
    let mut dh = Complex::new(T::zero(), T::zero());
    let mut prev = Complex::new(k::<T>(0.5), T::zero()); // v^(j-1)/(j + 1)! at j = 1
    for j in 1..60 {
        let jf = f64::from(j);
        let q = cscale(prev, k::<T>(jf + 2.0).recip()); // v^(j-1)/(j + 2)!
        prev = cmul(q, v);
        let tdh = cscale(q, k::<T>(2.0 * (jf + 1.0) * jf));
        h = h + cscale(prev, k::<T>(2.0 * (jf + 1.0)));
        dh = dh + tdh;
        // The term of `h` is `v/j` times this one, and |h| is of order 1.
        if cabs(tdh) <= eps {
            break;
        }
    }
    (h, dh)
}

/// `W_k(z)` for `|2 (e z + 1)| <= 1/4` on the branches that meet at the branch point
/// `z = -1/e`, `W = -1`; `None` elsewhere.
///
/// Written independently from DLMF 4.13.1, as the real case in `generic/lambertw.rs`: with
/// `v = W + 1`, `w e^w = z` is `v² h(v) = p²`, `p² = 2 (e z + 1)`, so `v √h(v) = ±p` has no
/// cancellation and a simple root, where `w e^w - z` has a double root at the branch point.
/// `z + 1/e` is formed exactly. The branches (Corless et al., 1996, section 4): `W₀` has
/// `v ≈ p` with the principal root, and `v ≈ -p` is `W₋₁` for `Im z >= +0` and `W₁` for
/// `Im z <= -0`.
pub(crate) fn lambertw_near_branch_point<T: Real>(z: Complex<T>, kb: i64) -> Option<Complex<T>> {
    let below = z.im.approx_f64().is_sign_negative();
    let positive = match (kb, below) {
        (0, _) => true,
        (-1, false) | (1, true) => false,
        _ => return None,
    };
    if !((z.re.approx_f64() + 0.37).abs() < 0.1 && z.im.approx_f64().abs() < 0.1) {
        return None;
    }
    let d = Complex::new(crate::generic::lambertw::branch_distance(z.re), z.im);
    let p2 = cscale(d, k::<T>(2.0) * T::E());
    if cabs(p2).approx_f64() > 0.25 {
        return None;
    }
    let one = Complex::new(T::one(), T::zero());
    let root = csqrt(p2, below);
    let p = if positive { root } else { -root };
    if p.re == T::zero() && p.im == T::zero() {
        return Some(-one);
    }
    // v = p - p²/3 + 11 p³/72 + O(p⁴) (Corless et al., 1996, 4.22), then Newton's method.
    let inner = cscale(p, k::<T>(11.0 / 72.0)) - Complex::new(k::<T>(1.0 / 3.0), T::zero());
    let mut v = cmul(p, one + cmul(p, inner));
    let eps = T::epsilon();
    for _ in 0..12 {
        let (h, dh) = branch_series(v);
        let sh = csqrt(h, false); // Re h > 0: away from the cut
        let fp = sh + cdiv(cmul(v, dh), cscale(sh, k::<T>(2.0)));
        let dv = cdiv(cmul(v, sh) - p, fp);
        v = v - dv;
        let (step, size) = (cabs(dv), cabs(v));
        // Quadratic convergence: the next step would be about step².
        if step <= eps * size || step * step <= eps * k::<T>(1e-2) * size {
            break;
        }
    }
    Some(v - one)
}

/// Branch `k` of the complex Lambert W function.
pub(super) fn lambertw<T: Real>(z: Complex<T>, kb: i64, tol: f64) -> Complex<T> {
    let two_pi_k = k::<T>(2.0 * kb as f64) * T::PI();
    if z.im == T::zero() && (kb == 0 || (kb == -1 && z.re < T::zero())) {
        // The real branches, NaN exactly where the value is not real (`x < -1/e`,
        // compared exactly).
        let r = crate::generic::lambertw::lambertw(z.re, kb);
        if !r.is_nan() {
            return Complex::new(r, T::zero());
        }
    }
    if cis_nan(z) {
        return z;
    }
    if z.re == T::infinity() {
        return Complex::new(z.re, z.im + two_pi_k);
    }
    if z.re == T::neg_infinity() {
        return Complex::new(-z.re, -z.im + two_pi_k + T::PI());
    }
    if z.re == T::zero() && z.im == T::zero() {
        if kb == 0 {
            return z;
        }
        return Complex::new(T::neg_infinity(), T::zero());
    }
    if let Some(w) = lambertw_near_branch_point(z, kb) {
        return w;
    }
    let w0 = crate::xsf::complex_misc::lambertw_complex(to_c64(z), kb, tol);
    if !(w0.re.is_finite() && w0.im.is_finite()) {
        return from_c64(w0);
    }
    let mut w: Complex<T> = from_c64(w0);
    let one = Complex::new(T::one(), T::zero());
    let two = Complex::new(k::<T>(2.0), T::zero());
    let eps = 2.0_f64.powi(-104);
    for _ in 0..6 {
        // Halley's step on f(w) = w e^w - z (or w - z e^{-w} for Re(w) >= 0, which avoids
        // the overflow of e^w), as xsf's `f64` iteration (Corless et al., 1996, 5.9).
        let wn = if w.re >= T::zero() {
            let ew = cexp(-w);
            let wewz = w - cmul(z, ew);
            let den = w + one - cdiv(cmul(w + two, wewz), cmul(two, w) + two);
            w - cdiv(wewz, den)
        } else {
            let ew = cexp(w);
            let wew = cmul(w, ew);
            let wewz = wew - z;
            let den = wew + ew - cdiv(cmul(w + two, wewz), cmul(two, w) + two);
            w - cdiv(wewz, den)
        };
        if !cis_finite(wn) {
            break;
        }
        let step = cabs(wn - w).approx_f64();
        w = wn;
        if step <= eps * cabs(w).approx_f64() {
            break;
        }
    }
    w
}

/// `(ber + i bei, ker + i kei, ber' + i bei', ker' + i kei')` of real `x`.
pub(super) fn kelvin<T: Real>(x: T) -> [Complex<T>; 4] {
    use crate::generic::kelvin as kv;
    let be = Complex::new(kv::ber(x), kv::bei(x));
    let bep = Complex::new(kv::berp(x), kv::beip(x));
    if x < T::zero() {
        return [be, cnan(), bep, cnan()];
    }
    let ke = Complex::new(kv::ker(x), kv::kei(x));
    let kep = Complex::new(kv::kerp(x), kv::keip(x));
    [be, ke, bep, kep]
}
