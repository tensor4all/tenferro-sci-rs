//! Complex error-function family (`erf`, `erfc`, `erfcx`, `erfi`, `dawsn`,
//! `wofz`), precision-adaptive for `T: Real` (`f64` and, with `xprec`,
//! `xprec::Df64`).
//!
//! Written independently from the NIST Digital Library of Mathematical
//! Functions (DLMF 7.2.1–7.2.5, 7.4.1–7.4.3, 7.6.1–7.6.2, 7.7.2, 7.9.2,
//! 7.10.2, 7.12.1) and the trapezoidal / Poisson-summation representation of
//! the Faddeeva integral (Salzer 1951; Chiarella & Reichel 1968; Zaghloul &
//! Ali 2011):
//!
//! * `wofz(z) = exp(-z^2) erfc(-i z)`:
//!   - Pure real and pure imaginary axes delegate to `generic::erf::{erfcx,
//!     dawsn}` with split-square `exp(-x^2)`.
//!   - Symmetry `w(-conj(z)) = conj(w(z))` and `w(z) = 2 exp(-z^2) - w(-z)`
//!     reduce to the first quadrant `x > 0, y > 0`.
//!   - For `max(x, y) > 2^54`, the leading asymptotic term `(i/√π) / z` is
//!     accurate to `< 2^-109` relative and overflow-safe up to `f64::MAX`.
//!   - For `y >= 8`, `(x >= 9.5 && y >= 0.5)`, or `x >= 28`, Laplace's
//!     continued fraction (DLMF 7.9.2) evaluated by the modified Lentz method
//!     converges to `T::epsilon()` in 2–30 steps.
//!   - In the remaining bounded rectangle `0 < x < 28, 0 < y < 8`, Poisson
//!     summation with exact dyadic step `a = 11/32 = 0.34375` has
//!     discretization error `exp(-π²/a²) ≈ 5.3e-37 << 2^-106`, using a
//!     small-`x` `sinh` formulation for `x < 1e-2` and `n0`-centered sums for
//!     `x >= 9.5`.
//! * `erfcx(z) = wofz(i z)` (DLMF 7.2.3).
//! * `erfc(z)` uses `exp(-z^2) wofz(i z)` for `Re(z) >= 0` and
//!   `2 - exp(-z^2) wofz(-i z)` for `Re(z) < 0` with exact power-of-two
//!   rescaling of `exp(Re(-z^2))`.
//! * `erf(z)` uses the Maclaurin series (DLMF 7.6.1) for `|z| < 1.5`, the
//!   exact Hermite Taylor expansion about `i y` (DLMF 7.10.2) near the
//!   imaginary axis (`|x| < 0.25 && |2xy| < 0.5 && y^2 < 709`), and
//!   `1 - erfc(z)` (for `Re(z) >= 0`) / `erfc(-z) - 1` (for `Re(z) < 0`)
//!   elsewhere.
//! * `erfi(z) = -i erf(i z)` (DLMF 7.2.5).
//! * `dawsn(z)` uses the Maclaurin series (DLMF 7.6.2) for `|z| < 1.5`, the
//!   exact ODE Taylor recurrence `D'(z) = 1 - 2 z D(z)` near the real axis
//!   for `|x| < 9.5`, the asymptotic series (DLMF 7.12.1) for `|x| >= 9.5,
//!   |y| <= 1`, and `(√π/2) i (exp(-z^2) - wofz(z))` (with odd symmetry
//!   `D(-z) = -D(z)`) elsewhere.
//!
//! The entry points take finite `z`; [`super`] sends an infinite or NaN
//! component to the `xsf` port.

use num_complex::Complex;

use super::helpers::{cabs, cadd, cdiv, cis_finite, cis_nan, cmul, cnan, crecip, cscale, csub};
use crate::generic::erf as real_erf;
use crate::generic::phase;
use crate::generic::reduce::{cis_neg_2xy, reduce_2pi};
use crate::generic::{add, div, ldexp, mul};
use crate::real::{c, k, Real, Strategy};

/// Exact dyadic Poisson-summation step `a = 11 / 32 = 0.34375`.
/// Discretization error `exp(-π² / a²) ≈ 5.3e-37 << 2^-106`.
const POISSON_A: f64 = 11.0 / 32.0;
const POISSON_A2: f64 = POISSON_A * POISSON_A; // 121 / 1024, exact

/// Maximum iterations for continued fractions and power series.
const MAX_ITERS: usize = 512;

/// Precomputed `exp(-a^2 n^2)` for `a = 11/32`, `n = 1..=60`, generated to
/// double-double precision with mpmath at 256 bits.
const EXPA2N2_DD: [(f64, f64); 60] = [
    (0.8885502628781267, -4.9688715996993014e-17),
    (0.6233443089596343, 4.2848890949542706e-17),
    (0.34525342634454376, 1.6418297616988595e-17),
    (0.1509774184559146, -4.182247046592897e-18),
    (0.052125471022558476, 2.804836071469813e-18),
    (0.014208622931196246, -2.8490142833506133e-19),
    (0.003057862726327566, -6.508833523436454e-20),
    (0.0005195746821548384, 3.7249016762197856e-20),
    (6.970147610116654e-05, -4.9176521616024644e-21),
    (7.382440743334239e-06, -4.127026870234954e-22),
    (6.173365113169632e-07, -1.0129472340794103e-23),
    (4.075753933568295e-08, -7.240487456030506e-25),
    (2.1245059355929288e-09, 1.7296802180401218e-25),
    (8.743230754733761e-11, -4.534401972127383e-27),
    (2.84086065394846e-12, 1.1628225051523641e-28),
    (7.287724095819692e-14, 2.3339070041631973e-30),
    (1.4760392713214577e-15, -4.670136663904017e-32),
    (2.3603037795421644e-17, 1.7893780993249102e-34),
    (2.9799013751633327e-19, 2.144433239475901e-35),
    (2.970297015029756e-21, -9.722187117789858e-38),
    (2.3375551520518643e-23, 1.38662117297173e-40),
    (1.4524053946493149e-25, -4.9616316617473e-42),
    (7.124884684080461e-28, 2.599603369696523e-44),
    (2.759509067522042e-30, -1.1784304449261855e-46),
    (8.438199920538591e-33, -6.7469016997647165e-49),
    (2.0371912171674995e-35, 7.965501370042214e-52),
    (3.8830928845064094e-38, 5.675625719160094e-55),
    (5.843697983265554e-41, -4.321161817357811e-57),
    (6.943233090607079e-44, 9.089501949358531e-61),
    (6.51327968175315e-47, -1.0915866839656986e-64),
    (4.82393790479783e-50, -2.5452946712490317e-66),
    (2.820770088460135e-53, 1.9646479846115724e-69),
    (1.302259906935024e-56, -8.121775646808474e-73),
    (4.7466985279525247e-60, 2.3723994314099173e-77),
    (1.3659966327817484e-63, -1.2809131031028284e-79),
    (3.103641906838704e-67, 1.288049319480801e-83),
    (5.567466149301256e-71, 1.232586727574214e-87),
    (7.885106480850442e-75, 3.0742032267876354e-91),
    (8.817014177083645e-79, 5.675330467795864e-95),
    (7.783940636500696e-83, 2.7622899636457363e-99),
    (5.4255215224795225e-87, 2.385728084412841e-103),
    (2.985708919025186e-91, 1.0442696389144914e-107),
    (1.2972313621132663e-95, 4.099094089151458e-112),
    (4.449911905229566e-100, 7.00734198029204e-117),
    (1.2051729804501275e-104, 7.386055197959474e-121),
    (2.576981844276253e-109, 2.1465081100762636e-125),
    (4.350481544336152e-114, 4.84173719061717e-131),
    (5.798655418564038e-119, 3.117293167445378e-136),
    (6.102127426145256e-124, 1.8813057155986615e-140),
    (5.069898239169267e-129, -2.7040543633350388e-145),
    (3.325685767484692e-134, -7.708111089808175e-151),
    (1.722372888094688e-139, 1.1594994339787536e-155),
    (7.042666915342547e-145, -3.3174813455966725e-161),
    (2.2735845867406998e-150, 4.742819460120289e-168),
    (5.794941863573309e-156, 5.121849670709946e-172),
    (1.1661409593955257e-161, -4.7170238395771065e-178),
    (1.85275082568989e-167, -1.1196558297249699e-184),
    (2.3240580983562712e-173, -4.876728443565705e-190),
    (2.301658807043194e-179, -1.4531237169986186e-195),
    (1.7996949960372673e-185, -1.0701622995754513e-202),
];

/// `1 / √π`.
#[inline]
fn frac_1_sqrt_pi<T: Real>() -> T {
    ldexp(T::FRAC_2_SQRT_PI(), -1)
}

/// `√π / 2`.
#[inline]
fn sqrt_pi_over_2<T: Real>() -> T {
    div(T::one(), T::FRAC_2_SQRT_PI())
}

/// Split `x^2 = p + r` with `p = fl(h^2)` exact in `f64` and `r` the remainder.
#[inline]
fn sq_parts<T: Real>(x: T) -> (f64, T) {
    let h = x.approx_f64();
    let p = h * h;
    if !p.is_finite() {
        return (p, T::zero());
    }
    let e = h.mul_add(h, -p);
    let l = x - k::<T>(h);
    (p, add(k::<T>(e), mul(l, add(x, k::<T>(h)))))
}

/// `exp(-x^2)` accurate to full `T` precision (including subnormal range).
fn exp_neg_sq<T: Real>(x: T) -> T {
    if x.is_nan() {
        return x;
    }
    let (p, r) = sq_parts(x);
    if !p.is_finite() || p > 1500.0 {
        return T::zero();
    }
    let er = (-r).exp();
    if p > 600.0 {
        let half = k::<T>(-p / 2.0).exp();
        return mul(mul(half, half), er);
    }
    mul(k::<T>(-p).exp(), er)
}

/// `exp(x^2)` accurate to full `T` precision.
fn exp_pos_sq<T: Real>(x: T) -> T {
    exp_pos_sq_mul(x, T::one())
}

/// `exp(x^2) f` for `f` near 1, finite wherever the product is.
fn exp_pos_sq_mul<T: Real>(x: T, f: T) -> T {
    if x.is_nan() {
        return x;
    }
    let (p, r) = sq_parts(x);
    if !p.is_finite() || p > 1500.0 {
        return T::infinity();
    }
    let er = r.exp();
    if p > 600.0 {
        let half = k::<T>(p / 2.0).exp();
        return mul(mul(mul(half, er), f), half);
    }
    mul(mul(k::<T>(p).exp(), er), f)
}

/// Next to the imaginary axis, `z = x + i y` with `|x|` this small, one component is `x` times a
/// function of `y`, to a relative `(x y)^2`. `sin(2 x y)` would lose the digits of a subnormal
/// `x`, which `exp(y^2)` can bring back into the normal range. Above the upper bound on `y`, where
/// `x y` need not be small, every component is infinite.
fn next_to_imag_axis<T: Real>(ax: T, ay: T) -> bool {
    let y = ay.approx_f64();
    ax.approx_f64() < 2.0_f64.powi(-500) && y < 2.0_f64.powi(300)
}

/// `x f exp(y^2)` for `|x| < 2^-500` and `f` of moderate size, finite wherever the product is.
fn tiny_mul_exp_sq<T: Real>(x: T, f: T, y: T) -> T {
    let (p, r) = sq_parts(y);
    if !p.is_finite() || p > EXP_MUL_MAX {
        return infinite_mul(x);
    }
    // a subnormal x is brought into the normal range before it is multiplied
    let shift = if p < 700.0 { 500 } else { 0 };
    let q = k::<T>(p / 4.0).exp();
    let scaled = mul(mul(mul(ldexp(x, shift), q), mul(r.exp(), f)), q);
    ldexp(mul(mul(scaled, q), q), -shift)
}

/// Above this `x`, `exp(x)` times any nonzero `f64` is infinite (`709.8 + 744.5 < 1500`).
const EXP_MUL_MAX: f64 = 1500.0;

/// `f` times an infinite exponential, with an exact zero kept.
fn infinite_mul<T: Real>(f: T) -> T {
    if f == T::zero() {
        f
    } else {
        mul(T::infinity(), f)
    }
}

/// Compute `exp(re)` as `(m, e)` with `exp(re) = m * 2^e` and `m` safely normal,
/// avoiding `Df64::exp` flush/overflow near `±709.78`.
fn exp_real_scaled<T: Real>(re: T) -> (T, i32) {
    let rf = re.approx_f64();
    if (-600.0..=600.0).contains(&rf) {
        return (re.exp(), 0);
    }
    if rf < -800.0 {
        return (T::zero(), 0);
    }
    if rf > EXP_MUL_MAX {
        return (T::infinity(), 0);
    }
    let shift_val = ldexp(T::LN_2(), 9); // 512 * ln(2), exact
    let mut r = re;
    let mut e = 0;
    if rf < -600.0 {
        while r.approx_f64() < -600.0 {
            r = add(r, shift_val);
            e -= 512;
        }
    } else {
        while r.approx_f64() > 600.0 {
            r = add(r, -shift_val);
            e += 512;
        }
    }
    (r.exp(), e)
}

/// Compute `(cos(im), sin(im))` accurately even for large `|im|`.
#[inline]
fn cos_sin_real<T: Real>(im: T) -> (T, T) {
    if T::STRATEGY == Strategy::F64Kernels {
        let y = im.approx_f64();
        return (k::<T>(y.cos()), k::<T>(y.sin()));
    }
    let y = if im.abs().approx_f64() > 1e6 {
        reduce_2pi(im)
    } else {
        im
    };
    (y.cos(), y.sin())
}

/// Evaluate `exp(re + i im) * w` without premature overflow/underflow or
/// `inf - inf = NaN` in complex multiplication.
fn exp_mul_c<T: Real>(re: T, im: T, w: Complex<T>) -> Complex<T> {
    if re.is_nan() || im.is_nan() || cis_nan(w) {
        return cnan();
    }
    if im == T::zero() {
        let (m, e) = exp_real_scaled(re);
        if m.is_infinite() {
            return Complex::new(infinite_mul(w.re), infinite_mul(w.im));
        }
        if m == T::zero() {
            return Complex::new(T::zero(), T::zero());
        }
        return Complex::new(ldexp(mul(m, w.re), e), ldexp(mul(m, w.im), e));
    }
    if !im.is_finite() {
        if re.approx_f64() < -800.0 {
            return Complex::new(T::zero(), T::zero());
        }
        return cnan();
    }
    let (cs, sn) = cos_sin_real(im);
    exp_mul_real(re, cmul(Complex::new(cs, sn), w))
}

/// `exp(re) prod` without premature overflow or underflow, for finite `re`.
fn exp_mul_real<T: Real>(re: T, prod: Complex<T>) -> Complex<T> {
    let rf = re.approx_f64();
    if rf < -800.0 {
        return Complex::new(T::zero(), T::zero());
    }
    if rf > EXP_MUL_MAX {
        return Complex::new(infinite_mul(prod.re), infinite_mul(prod.im));
    }
    let (m, e) = exp_real_scaled(re);
    Complex::new(ldexp(mul(m, prod.re), e), ldexp(mul(m, prod.im), e))
}

/// `exp(-z^2) c` for a real `c`, or, for `erfc`, `exp(-z^2) w` for `w = w(i z)` (`Re z >= 0`) or `w(-i z)`.
/// Where the exponential can overflow or the phase `2 x y` is large, each component keeps its own
/// relative accuracy, up to any phase.
fn exp_neg_z2_mul<T: Real>(z: Complex<T>, w: Complex<T>, erfc: bool) -> Complex<T> {
    let (re, im) = neg_z2_parts(z);
    let t = im.abs().approx_f64();
    let finite = z.re.is_finite() && z.im.is_finite() && !cis_nan(w);
    let r = re.approx_f64();
    if finite && r < -800.0 {
        return Complex::new(T::zero(), T::zero());
    }
    if !finite || im == T::zero() || (r <= 700.0 && t <= 100.0) {
        return exp_mul_c(re, im, w);
    }
    let (cs, sn) = if t < 0.5 {
        cos_sin_real(im)
    } else {
        cis_neg_2xy(z.re, z.im)
    };
    let prod = cmul(Complex::new(cs, sn), w);
    // the absolute error of the phase is 2^-126; that of the product with `w` is 2^-106
    let ratio = if erfc { 1e-3 } else { 1e-8 };
    if t < 1e-3 || !phase::cancels(prod.re, prod.im, ratio) {
        return exp_mul_real(re, prod);
    }
    let (a, b) = phase::exp_neg_z2(z.re, z.im, erfc);
    let prod = if erfc {
        Complex::new(a, b)
    } else {
        Complex::new(mul(a, w.re), mul(b, w.re))
    };
    exp_mul_real(re, prod)
}

/// `Re(-z^2) = y^2 - x^2 = (y - x)(x + y)` and `Im(-z^2) = -2 x y`.
#[inline]
fn neg_z2_parts<T: Real>(z: Complex<T>) -> (T, T) {
    let re = if z.re.abs() == z.im.abs() && z.re.is_finite() {
        T::zero() // x + y can overflow
    } else {
        mul(add(z.im, -z.re), add(z.re, z.im))
    };
    let im = -ldexp(mul(z.re, z.im), 1);
    (re, im)
}

/// `sin(u) / u`, using Taylor series for `|u| < 1e-2` to preserve full precision.
fn sinc_real<T: Real>(u: T, sin_u: T) -> T {
    if u.abs().approx_f64() < 1e-2 {
        let u2 = mul(u, u);
        let mut sum = T::one();
        let mut term = T::one();
        let eps = T::epsilon();
        for n in 1..=10 {
            let d = (2 * n) as f64 * (2 * n + 1) as f64;
            term = -div(mul(term, u2), k::<T>(d));
            sum = add(sum, term);
            if term.abs() <= mul(eps, sum.abs()) {
                break;
            }
        }
        return sum;
    }
    div(sin_u, u)
}

/// `sinh(t)` for small `|t| < 1`, accurate to full `T` precision down to subnormal `t`.
fn sinh_small<T: Real>(t: T) -> T {
    let at = t.abs().approx_f64();
    if at < 2.0_f64.powi(-60) {
        // sinh(t) = t + O(t^3) with t^2 < 2^-120 << 2^-106
        return t;
    }
    if at < 0.25 {
        let t2 = mul(t, t);
        let mut sum = T::one();
        let mut term = T::one();
        let eps = T::epsilon();
        for n in 1..=16 {
            let d = (2 * n) as f64 * (2 * n + 1) as f64;
            term = div(mul(term, t2), k::<T>(d));
            sum = add(sum, term);
            if term.abs() <= mul(eps, sum.abs()) {
                break;
            }
        }
        return mul(t, sum);
    }
    t.sinh()
}

/// Regime predicate for the 1-term large-`|z|` asymptotic in `wofz_cf_q1`
/// and `dawsn_asymptotic_real_axis`: `max(|x|, |y|) > 2^54`.
#[inline]
fn use_1term_large_z<T: Real>(ax: T, ay: T) -> bool {
    ax.max(ay) > k::<T>(2.0_f64.powi(54))
}

/// Regime predicate for `wofz_q1`: use Laplace's continued fraction instead of
/// Poisson summation when `y >= 8`, `(x >= 9.5 && y >= 0.5)`, or `x >= 28`.
#[inline]
fn wofz_use_cf<T: Real>(x: T, y: T) -> bool {
    y >= k::<T>(8.0) || (x >= k::<T>(9.5) && y >= k::<T>(0.5)) || x >= k::<T>(28.0)
}

/// Regime predicate for `wofz_poisson_q1`: full 5-sum form (`x < 9.5`) vs.
/// `n0`-centered form (`9.5 <= x < 28, 0 < y < 0.5`).
#[inline]
fn wofz_poisson_use_low_x<T: Real>(x: T) -> bool {
    x < k::<T>(9.5)
}

/// Regime predicate for `wofz_poisson_q1`: small-`x` `sinh` formulation
/// (`x < 1e-2`) to avoid cancellation between `exp(±2 a n x)`.
#[inline]
fn wofz_poisson_use_small_x<T: Real>(x: T) -> bool {
    x < k::<T>(1e-2)
}

/// Regime predicate for the Maclaurin series of `erf` and `dawsn`: `|z| < 1.5`.
#[inline]
fn use_maclaurin_series<T: Real>(ax: T, ay: T) -> bool {
    ax < k::<T>(1.5) && ay < k::<T>(1.5) && add(mul(ax, ax), mul(ay, ay)) < k::<T>(2.25)
}

/// Regime predicate for `erf_taylor_imag_axis`: `|x| < 0.25 && |2xy| < 0.5 && y^2 < 709`.
/// (When `|z| >= 1.5`, `|x| < 0.25` guards against the near-real-axis strip where
/// `|2xy| < 0.5` also holds.)
#[inline]
fn erf_use_taylor_imag_axis<T: Real>(ax: T, ay: T) -> bool {
    ax < k::<T>(0.25) && ldexp(mul(ax, ay), 1) < k::<T>(0.5) && mul(ay, ay) < k::<T>(709.0)
}

/// Regime predicate for `dawsn` on the pure imaginary axis: `|y| < 1.5`.
#[inline]
fn dawsn_im_axis_use_series<T: Real>(ay: T) -> bool {
    ay < k::<T>(1.5)
}

/// Regime predicate for `dawsn_taylor_real_axis`: `|y| < 0.25 && |2xy| < 0.5 && |x| < 9.5`.
#[inline]
fn dawsn_use_taylor_real_axis<T: Real>(ax: T, ay: T) -> bool {
    ay < k::<T>(0.25) && ldexp(mul(ax, ay), 1) < k::<T>(0.5) && ax < k::<T>(9.5)
}

/// Regime predicate for `dawsn_asymptotic_real_axis`: `|x| >= 9.5 && |y| <= 1 && |x| > |y|`.
#[inline]
fn dawsn_use_asymptotic<T: Real>(ax: T, ay: T) -> bool {
    ax >= k::<T>(9.5) && ay <= T::one() && ax > ay
}

/// `a / z` for a real `a` of ordinary size and a large `z`, each component accurate also where the other
/// is far larger (`cdiv` scales `a` with `z`, and then a small product underflows).
fn real_over_large<T: Real>(a: T, z: Complex<T>) -> Complex<T> {
    let shift = if z.re.abs().max(z.im.abs()).approx_f64() > 2.0_f64.powi(500) {
        -600
    } else {
        0
    };
    let (x, y) = (ldexp(z.re, shift), ldexp(z.im, shift));
    let parts = |large: T, small: T| {
        let r = div(small, large);
        let v = div(a, add(large, mul(small, r)));
        (ldexp(v, shift), ldexp(mul(v, r), shift))
    };
    if x.abs() >= y.abs() {
        let (re, im) = parts(x, y);
        Complex::new(re, -im)
    } else {
        let (im, re) = parts(y, x);
        Complex::new(re, -im)
    }
}

/// Laplace continued fraction for `w(z)` (DLMF 7.9.2) in Q1 (`x > 0, y > 0`),
/// evaluated via the modified Lentz method:
/// `w(z) = (i / √π) / (z - (1/2) / (z - 1 / (z - (3/2) / ...)))`.
fn wofz_cf_q1<T: Real>(x: T, y: T) -> Complex<T> {
    let z = Complex::new(x, y);
    if use_1term_large_z(x, y) {
        // 1-term asymptotic: w(z) = (i / sqrt(pi)) / z, error < 1/(2|z|^2) < 2^-109
        let v = real_over_large(frac_1_sqrt_pi(), z);
        return Complex::new(-v.im, v.re);
    }
    let eps = T::epsilon();
    let tiny = Complex::new(k::<T>(1e-300), T::zero());
    let one = Complex::new(T::one(), T::zero());
    let mut f = z;
    let mut c_val = f;
    let mut d_val = Complex::new(T::zero(), T::zero());
    for n in 1..MAX_ITERS {
        let a = k::<T>(-0.5 * (n as f64));
        d_val = cadd(z, cscale(d_val, a));
        if d_val.re == T::zero() && d_val.im == T::zero() {
            d_val = tiny;
        }
        d_val = crecip(d_val);
        c_val = cadd(z, cscale(crecip(c_val), a));
        if c_val.re == T::zero() && c_val.im == T::zero() {
            c_val = tiny;
        }
        let delta = cmul(c_val, d_val);
        f = cmul(f, delta);
        if cabs(csub(delta, one)) <= eps {
            break;
        }
    }
    cdiv(Complex::new(T::zero(), frac_1_sqrt_pi()), f)
}

/// Poisson-summation evaluation of `w(x + i y)` in Q1 (`0 < x < 28, 0 < y < 8`),
/// with exact dyadic step `a = 11/32` (`exp(-π²/a²) ≈ 5.3e-37 << 2^-106`).
fn wofz_poisson_q1<T: Real>(x: T, y: T) -> Complex<T> {
    let eps = T::epsilon();
    let a = k::<T>(POISSON_A);
    let a2 = k::<T>(POISSON_A2);
    let c_fac = div(ldexp(a, 1), T::PI()); // (2 / pi) * a
    let half_c = ldexp(c_fac, -1); // a / pi
    let y2 = mul(y, y);

    if wofz_poisson_use_low_x(x) {
        let expx2 = exp_neg_sq(x);
        let two_a = ldexp(a, 1);
        let two_ax = mul(two_a, x);
        let exp2ax = two_ax.exp();
        let expm2ax = div(T::one(), exp2ax);

        let mut prod2ax = T::one();
        let mut prodm2ax = T::one();
        let mut sum1 = T::zero();
        let mut sum2 = T::zero();
        let mut sum3 = T::zero();
        let mut sum4 = T::zero();
        let mut sum5 = T::zero();
        let small_x = wofz_poisson_use_small_x(x);

        for (idx, &ea_dd) in EXPA2N2_DD.iter().enumerate() {
            let nf = (idx + 1) as f64;
            let n_t = k::<T>(nf);
            let an = mul(a, n_t);
            let denom = add(mul(an, an), y2);
            let coef = div(mul(c::<T>(ea_dd), expx2), denom);
            prod2ax = mul(prod2ax, exp2ax);
            let t3 = mul(coef, prod2ax);
            sum1 = add(sum1, coef);
            sum3 = add(sum3, t3);

            if prodm2ax.approx_f64() > 1e-280 {
                prodm2ax = mul(prodm2ax, expm2ax);
                let t2 = mul(coef, prodm2ax);
                sum2 = add(sum2, t2);
                if !small_x {
                    sum4 = add(sum4, mul(t2, an));
                }
            } else {
                prodm2ax = T::zero();
            }

            if small_x {
                // sum5 accumulates (sum5 - sum4) = sum coef * 2 * a * n * sinh(2 * a * n * x)
                // without catastrophic cancellation between prod2ax and prodm2ax.
                let arg = mul(two_ax, n_t);
                let t54 = mul(mul(coef, ldexp(an, 1)), sinh_small(arg));
                sum5 = add(sum5, t54);
                if t3 <= mul(eps, sum3) {
                    break;
                }
            } else {
                let t5 = mul(t3, an);
                sum5 = add(sum5, t5);
                if t5 <= mul(eps, sum5) {
                    break;
                }
            }
        }

        let expx2_erfcxy = mul(expx2, real_erf::erfcx(y));
        let xy = mul(x, y);
        let two_xy = ldexp(xy, 1);
        let (cos2xy, sin2xy) = cos_sin_real(two_xy);
        let (_, sinxy) = cos_sin_real(xy);

        let coef1 = add(expx2_erfcxy, -mul(mul(c_fac, y), sum1));
        let coef2 = mul(mul(c_fac, x), expx2);

        let re = add(
            add(
                mul(coef1, cos2xy),
                mul(mul(coef2, sinxy), sinc_real(xy, sinxy)),
            ),
            mul(mul(half_c, y), add(sum2, sum3)),
        );
        let im = add(
            add(mul(coef2, sinc_real(two_xy, sin2xy)), -mul(coef1, sin2xy)),
            mul(half_c, add(sum5, -sum4)),
        );
        Complex::new(re, im)
    } else {
        // 9.5 <= x < 28, 0 < y < 0.5: exp(-x^2) <= 6.8e-40 << 2^-106, so sum1,
        // sum2, sum4 are negligible; sum symmetrically around n0 = round(x / a).
        let n0_f = (x.approx_f64() / POISSON_A + 0.5).floor();
        let n0 = k::<T>(n0_f);
        let dx = add(mul(a, n0), -x);
        let mut sum3 = div(exp_neg_sq(dx), add(mul(a2, mul(n0, n0)), y2));
        let mut sum5 = mul(mul(a, n0), sum3);

        let exp1 = (ldexp(mul(a, dx), 2)).exp(); // exp(4 * a * dx)
        let mut exp1dn = T::one();
        let mut dn_f = 1.0_f64;
        let mut done = false;
        while n0_f - dn_f > 0.0 {
            let dn = k::<T>(dn_f);
            let np = add(n0, dn);
            let nm = add(n0, -dn);
            let tp_exp = exp_neg_sq(add(mul(a, dn), dx));
            exp1dn = mul(exp1dn, exp1);
            let tm_exp = mul(tp_exp, exp1dn);
            let tp = div(tp_exp, add(mul(a2, mul(np, np)), y2));
            let tm = div(tm_exp, add(mul(a2, mul(nm, nm)), y2));
            sum3 = add(sum3, add(tp, tm));
            let s5_term = mul(a, add(mul(np, tp), mul(nm, tm)));
            sum5 = add(sum5, s5_term);
            if s5_term <= mul(eps, sum5) {
                done = true;
                break;
            }
            dn_f += 1.0;
        }
        if !done {
            for _ in 0..MAX_ITERS {
                let dn = k::<T>(dn_f);
                let np = add(n0, dn);
                let tp = div(
                    exp_neg_sq(add(mul(a, dn), dx)),
                    add(mul(a2, mul(np, np)), y2),
                );
                sum3 = add(sum3, tp);
                let s5_term = mul(mul(a, np), tp);
                sum5 = add(sum5, s5_term);
                if s5_term <= mul(eps, sum5) {
                    break;
                }
                dn_f += 1.0;
            }
        }
        let two_xy = ldexp(mul(x, y), 1);
        let (cos2xy, _) = cos_sin_real(two_xy);
        let re = add(mul(exp_neg_sq(x), cos2xy), mul(mul(half_c, y), sum3));
        let im = mul(half_c, sum5);
        Complex::new(re, im)
    }
}

/// First-quadrant `w(x + i y)` for `x > 0, y > 0`.
fn wofz_q1<T: Real>(x: T, y: T) -> Complex<T> {
    if wofz_use_cf(x, y) {
        wofz_cf_q1(x, y)
    } else {
        wofz_poisson_q1(x, y)
    }
}

/// Complex Faddeeva function `w(z) = exp(-z^2) erfc(-i z)` (DLMF 7.2.3).
pub(crate) fn wofz<T: Real>(z: Complex<T>) -> Complex<T> {
    if z.re == T::zero() {
        return Complex::new(real_erf::erfcx(z.im), z.re);
    }
    if z.im == T::zero() {
        return Complex::new(
            exp_neg_sq(z.re),
            mul(T::FRAC_2_SQRT_PI(), real_erf::dawsn(z.re)),
        );
    }
    let x = z.re.abs();
    let ya = z.im.abs();
    let w_q1 = wofz_q1(x, ya);

    if z.im > T::zero() {
        if z.re >= T::zero() {
            w_q1
        } else {
            Complex::new(w_q1.re, -w_q1.im)
        }
    } else {
        // Im(z) < 0: w(z) = 2 exp(-z^2) - w(-z) (DLMF 7.4.3).
        // Im(-z) = ya > 0; Re(-z) = -z.re.
        let w_neg = if z.re < T::zero() {
            w_q1
        } else {
            Complex::new(w_q1.re, -w_q1.im)
        };
        if next_to_imag_axis(x, ya) {
            // w'(z) = -2 z w(z) + 2i/sqrt(pi), and w(-i ya) = 2 e^(ya^2) - erfcx(ya)
            let growing = tiny_mul_exp_sq(z.re, ldexp(ya, 2), ya);
            let rest = add(T::FRAC_2_SQRT_PI(), -ldexp(mul(ya, real_erf::erfcx(ya)), 1));
            return Complex::new(real_erf::erfcx(z.im), add(growing, mul(z.re, rest)));
        }
        let (re_m, _) = neg_z2_parts(z);
        if re_m.approx_f64() < -800.0 {
            return Complex::new(-w_neg.re, -w_neg.im);
        }
        let two_exp = exp_neg_z2_mul(z, Complex::new(k::<T>(2.0), T::zero()), false);
        if !cis_finite(two_exp) {
            return two_exp;
        }
        csub(two_exp, w_neg)
    }
}

/// Complex scaled complementary error function `erfcx(z) = exp(z^2) erfc(z) = w(i z)`.
pub(crate) fn erfcx<T: Real>(z: Complex<T>) -> Complex<T> {
    wofz(Complex::new(-z.im, z.re))
}

/// Complex complementary error function `erfc(z) = 1 - erf(z)` (DLMF 7.2.2).
pub(crate) fn erfc<T: Real>(z: Complex<T>) -> Complex<T> {
    if z.re == T::zero() {
        return Complex::new(T::one(), -real_erf::erfi(z.im));
    }
    if z.im == T::zero() {
        return Complex::new(real_erf::erfc(z.re), T::zero());
    }
    if next_to_imag_axis(z.re.abs(), z.im.abs()) {
        let e = erf(z);
        return Complex::new(add(T::one(), -e.re), -e.im);
    }
    let (re_m, _) = neg_z2_parts(z);
    if re_m.approx_f64() < -750.0 {
        return Complex::new(
            if z.re >= T::zero() { T::zero() } else { k(2.0) },
            T::zero(),
        );
    }
    if z.re >= T::zero() {
        exp_neg_z2_mul(z, wofz(Complex::new(-z.im, z.re)), true)
    } else {
        let ew = exp_neg_z2_mul(z, wofz(Complex::new(z.im, -z.re)), true);
        csub(Complex::new(k::<T>(2.0), T::zero()), ew)
    }
}

/// Maclaurin series for `erf(z)` (DLMF 7.6.1), valid for `|z| < 1.5`:
/// `erf(z) = (2 / √π) z Σ_{n>=0} (-z^2)^n / (n! (2n + 1))`.
fn erf_series<T: Real>(z: Complex<T>) -> Complex<T> {
    let eps = T::epsilon();
    let mz2 = Complex::new(
        add(mul(z.im, z.im), -mul(z.re, z.re)),
        -ldexp(mul(z.re, z.im), 1),
    );
    let mut term = Complex::new(T::one(), T::zero()); // (-z^2)^n / n!
    let mut sum = term;
    for n in 1..MAX_ITERS {
        let nf = n as f64;
        term = cscale(cmul(term, mz2), div(T::one(), k::<T>(nf)));
        let addend = cscale(term, div(T::one(), k::<T>(2.0 * nf + 1.0)));
        sum = cadd(sum, addend);
        if cabs(addend) <= mul(eps, cabs(sum)) {
            break;
        }
    }
    cscale(cmul(z, sum), T::FRAC_2_SQRT_PI())
}

/// Exact Hermite-polynomial Taylor expansion of `erf(x + i y)` around `i y`
/// (DLMF 7.10.2), avoiding cancellation in `Re(erf)` when `|x| < 0.25` and
/// `|2 x y| < 0.5`:
///
/// `erf(i y + x) = i erfi(y) + (2/√π) e^{y²} Σ_{n>=1} (-1)^{n-1} H_{n-1}(iy) x^n / n!`,
/// where `H_k(i y) = i^k h_k(y)` with `h_0 = 1, h_1 = 2y, h_{k+1} = 2y h_k + 2k h_{k-1}`.
fn erf_taylor_imag_axis<T: Real>(x: T, y: T) -> Complex<T> {
    let eps = T::epsilon();
    let two_y = ldexp(y, 1);
    let x2 = mul(x, x);

    // Maintain u_k = h_k(y) * x^(k+1) / (k+1)! directly so h_k never overflows.
    // u_0 = x
    // u_1 = (2 y) * x^2 / 2! = y * x^2
    // u_{k+1} = (2 y x * u_k + 2 x^2 * u_{k-1}) / (k + 2)  (since k / ((k+1)(k+2)) ... wait:
    //   let's check the recurrence on v_k = h_k(y) * x^k / k!:
    //   v_0 = 1, v_1 = 2 y x,
    //   v_{k+1} = (2 y x * v_k + 2 x^2 * v_{k-1}) / (k + 1).
    //   Then term n = k + 1 has magnitude v_k * x / (k + 1)!
    //   Wait: check k=1: v_2 = (2 y x (2 y x) + 2 x^2 (1)) / 2 = (2 y^2 + 1) x^2 = (4y^2 + 2) x^2 / 2! = h_2 x^2 / 2!. EXACT!
    //   Check k=2: v_3 = (2 y x * v_2 + 2 x^2 * v_1) / 3 = (2 y x (2 y^2 + 1) x^2 + 4 y x^3) / 3
    //              = (4 y^3 + 6 y) x^3 / 3 = (8 y^3 + 12 y) x^3 / 6 = h_3 x^3 / 3!. EXACT!
    //   And n = k + 1: term = v_k * x / (k + 1):
    //   - k = 2m (even, n = 2m+1): Re += (-1)^m * v_{2m} * x / (2m+1)
    //   - k = 2m-1 (odd, n = 2m):  Im += (-1)^m * v_{2m-1} * x / (2m)
    let two_yx = mul(two_y, x);
    let two_x2 = ldexp(x2, 1);

    let mut v_prev = T::one(); // v_0
    let mut v_curr = two_yx; // v_1

    let mut sum_re = x; // k = 0 -> +v_0 * x / 1
    let mut sum_im = -div(mul(v_curr, x), k::<T>(2.0)); // k = 1 -> -v_1 * x / 2

    let mut sign_re = -T::one(); // next even k=2 has (-1)^1 = -1
    let mut sign_im = T::one(); // next odd k=3 has (-1)^2 = +1

    for kk in 2..MAX_ITERS {
        let kf = kk as f64;
        let v_next = div(add(mul(two_yx, v_curr), mul(two_x2, v_prev)), k::<T>(kf));
        let term = div(mul(v_next, x), k::<T>(kf + 1.0));
        if kk % 2 == 0 {
            sum_re = add(sum_re, mul(sign_re, term));
            sign_re = -sign_re;
        } else {
            sum_im = add(sum_im, mul(sign_im, term));
            sign_im = -sign_im;
        }
        v_prev = v_curr;
        v_curr = v_next;
        if kk >= 4 && term.abs() <= mul(eps, sum_re.abs().max(sum_im.abs())) {
            break;
        }
    }

    let factor = mul(T::FRAC_2_SQRT_PI(), exp_pos_sq(y));
    let re = mul(factor, sum_re);
    let im = add(real_erf::erfi(y), mul(factor, sum_im));
    Complex::new(re, im)
}

/// Complex error function `erf(z)` (DLMF 7.2.1).
pub(crate) fn erf<T: Real>(z: Complex<T>) -> Complex<T> {
    if z.re == T::zero() {
        return Complex::new(z.re, real_erf::erfi(z.im));
    }
    if z.im == T::zero() {
        return Complex::new(real_erf::erf(z.re), z.im);
    }
    let ax = z.re.abs();
    let ay = z.im.abs();
    if use_maclaurin_series(ax, ay) {
        return erf_series(z);
    }
    if next_to_imag_axis(ax, ay) {
        // erf'(i y) = 2/sqrt(pi) e^(y^2)
        return Complex::new(
            tiny_mul_exp_sq(z.re, T::FRAC_2_SQRT_PI(), z.im),
            real_erf::erfi(z.im),
        );
    }
    if erf_use_taylor_imag_axis(ax, ay) {
        return erf_taylor_imag_axis(z.re, z.im);
    }

    let (re_m, _) = neg_z2_parts(z);
    if re_m.approx_f64() < -750.0 {
        return Complex::new(
            if z.re >= T::zero() {
                T::one()
            } else {
                -T::one()
            },
            T::zero(),
        );
    }
    if z.re >= T::zero() {
        let ew = exp_neg_z2_mul(z, wofz(Complex::new(-z.im, z.re)), true);
        csub(Complex::new(T::one(), T::zero()), ew)
    } else {
        let ew = exp_neg_z2_mul(z, wofz(Complex::new(z.im, -z.re)), true);
        csub(ew, Complex::new(T::one(), T::zero()))
    }
}

/// Complex imaginary error function `erfi(z) = -i erf(i z)` (DLMF 7.2.5).
pub(crate) fn erfi<T: Real>(z: Complex<T>) -> Complex<T> {
    let e = erf(Complex::new(-z.im, z.re));
    Complex::new(e.im, -e.re)
}

/// Maclaurin series for `dawsn(z)` (DLMF 7.6.2), valid for `|z| < 1.5`:
/// `D(z) = z Σ_{n>=0} (-2 z^2)^n / (2n + 1)!!`.
fn dawsn_series<T: Real>(z: Complex<T>) -> Complex<T> {
    let eps = T::epsilon();
    let m2z2 = Complex::new(
        ldexp(add(mul(z.im, z.im), -mul(z.re, z.re)), 1),
        -ldexp(mul(z.re, z.im), 2),
    );
    let mut term = Complex::new(T::one(), T::zero());
    let mut sum = term;
    for n in 1..MAX_ITERS {
        term = cscale(cmul(term, m2z2), div(T::one(), k::<T>((2 * n + 1) as f64)));
        sum = cadd(sum, term);
        if cabs(term) <= mul(eps, cabs(sum)) {
            break;
        }
    }
    cmul(z, sum)
}

/// Exact ODE Taylor expansion of `dawsn(x + i y)` around real `x`
/// (`D'(z) = 1 - 2 z D(z)`), for `|x| < 9.5`, `|y| < 0.25`, `|2 x y| < 0.5`.
fn dawsn_taylor_real_axis<T: Real>(x: T, y: T) -> Complex<T> {
    let eps = T::epsilon();
    let mut c_prev = real_erf::dawsn(x); // c_0 = D(x)
    let mut c_curr = add(T::one(), -ldexp(mul(x, c_prev), 1)); // c_1 = 1 - 2 x D(x)

    let mut sum_re = c_prev;
    let mut sum_im = mul(c_curr, y);
    let mut y_pow = y; // y^k
    let mut sign_re = -T::one(); // k=2 -> i^2 = -1
    let mut sign_im = -T::one(); // k=3 -> i^3 = -i

    for kk in 2..MAX_ITERS {
        let kf = kk as f64;
        // k * c_k = -2 * (x * c_{k-1} + c_{k-2})
        let c_next = div(-ldexp(add(mul(x, c_curr), c_prev), 1), k::<T>(kf));
        y_pow = mul(y_pow, y);
        let term = mul(c_next, y_pow);
        if kk % 2 == 0 {
            sum_re = add(sum_re, mul(sign_re, term));
            sign_re = -sign_re;
        } else {
            sum_im = add(sum_im, mul(sign_im, term));
            sign_im = -sign_im;
        }
        c_prev = c_curr;
        c_curr = c_next;
        if kk >= 4 && term.abs() <= mul(eps, sum_re.abs().max(sum_im.abs())) {
            break;
        }
    }
    Complex::new(sum_re, sum_im)
}

/// Asymptotic series for `dawsn(z)` near the real axis (`|x| >= 9.5, |y| <= 1`,
/// `|x| > |y|`), DLMF 7.12.1: `D(z) ~ (1 / (2 z)) Σ (2n - 1)!! / (2 z^2)^n`.
fn dawsn_asymptotic_real_axis<T: Real>(z: Complex<T>) -> Complex<T> {
    if use_1term_large_z(z.re.abs(), z.im.abs()) {
        return real_over_large(k::<T>(0.5), z);
    }
    let inv_2z = cdiv(Complex::new(k::<T>(0.5), T::zero()), z);
    let eps = T::epsilon();
    // u = 1 / (2 z^2) = 2 * (1 / (2z))^2
    let u = cscale(cmul(inv_2z, inv_2z), k::<T>(2.0));
    let mut term = Complex::new(T::one(), T::zero());
    let mut sum = term;
    let mut prev_mag = T::one();
    for n in 1..MAX_ITERS {
        let next = cscale(cmul(term, u), k::<T>((2 * n - 1) as f64));
        let mag = cabs(next);
        if mag >= prev_mag {
            break;
        }
        term = next;
        prev_mag = mag;
        sum = cadd(sum, term);
        if mag <= mul(eps, cabs(sum)) {
            break;
        }
    }
    cmul(inv_2z, sum)
}

/// Complex Dawson's integral `F(z) = (√π / 2) exp(-z^2) erfi(z)` (DLMF 7.2.5).
pub(crate) fn dawsn<T: Real>(z: Complex<T>) -> Complex<T> {
    if z.im == T::zero() {
        return Complex::new(real_erf::dawsn(z.re), -z.im);
    }
    if z.re == T::zero() {
        let ay = z.im.abs();
        if dawsn_im_axis_use_series(ay) {
            // D(i y) = i y Σ (2 y^2)^n / (2n + 1)!! (all positive terms)
            let eps = T::epsilon();
            let two_y2 = ldexp(mul(z.im, z.im), 1);
            let mut term = T::one();
            let mut sum = T::one();
            for n in 1..MAX_ITERS {
                term = div(mul(term, two_y2), k::<T>((2 * n + 1) as f64));
                sum = add(sum, term);
                if term <= mul(eps, sum) {
                    break;
                }
            }
            return Complex::new(z.re, mul(z.im, sum));
        }
        let spi2 = sqrt_pi_over_2::<T>();
        let mag = if ay.approx_f64() > 26.0 {
            // e^(y²) overflows before the product does; erfcx is far below its last bit
            exp_pos_sq_mul(ay, spi2)
        } else {
            mul(spi2, add(exp_pos_sq(ay), -real_erf::erfcx(ay)))
        };
        return Complex::new(z.re, if z.im > T::zero() { mag } else { -mag });
    }

    let ax = z.re.abs();
    let ay = z.im.abs();
    if use_maclaurin_series(ax, ay) {
        return dawsn_series(z);
    }
    if next_to_imag_axis(ax, ay) {
        // D'(z) = 1 - 2 z D(z), and D(i y) = i sqrt(pi)/2 (e^(y^2) - erfcx(y))
        let spi2 = sqrt_pi_over_2::<T>();
        let growing = tiny_mul_exp_sq(z.re, mul(ldexp(ay, 1), spi2), ay);
        let rest = add(T::one(), -mul(ldexp(ay, 1), mul(spi2, real_erf::erfcx(ay))));
        let on_axis = dawsn(Complex::new(T::zero(), z.im));
        return Complex::new(add(growing, mul(z.re, rest)), on_axis.im);
    }
    if dawsn_use_taylor_real_axis(ax, ay) {
        return dawsn_taylor_real_axis(z.re, z.im);
    }
    if dawsn_use_asymptotic(ax, ay) {
        return dawsn_asymptotic_real_axis(z);
    }

    // Odd symmetry D(-z) = -D(z) reduces to Im(z) > 0.
    let (zp, flip) = if z.im < T::zero() {
        (Complex::new(-z.re, -z.im), true)
    } else {
        (z, false)
    };
    let (re_m, _) = neg_z2_parts(zp);
    let spi2 = sqrt_pi_over_2::<T>();
    let wz = wofz(zp);
    // i * spi2 * (exp(-z^2) - w(z)) = -Im(diff) + i Re(diff)
    let diff = if re_m.approx_f64() > 700.0 {
        // spi2 * exp(-z^2) can be finite where exp(-z^2) is not
        let exp_mz2 = exp_neg_z2_mul(zp, Complex::new(spi2, T::zero()), false);
        csub(exp_mz2, cscale(wz, spi2))
    } else {
        let exp_mz2 = exp_neg_z2_mul(zp, Complex::new(T::one(), T::zero()), false);
        cscale(csub(exp_mz2, wz), spi2)
    };
    let out = Complex::new(-diff.im, diff.re);
    if flip {
        Complex::new(-out.re, -out.im)
    } else {
        out
    }
}

#[cfg(all(test, feature = "xprec"))]
mod tests {
    use std::collections::BTreeMap;

    use num_complex::Complex;
    use xprec::Df64;

    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum WofzBranch {
        AxisX0,
        AxisY0,
        CfOneTerm,
        CfLentz,
        PoissonSmallX,
        PoissonLowX,
        PoissonN0,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Branch {
        Wofz(WofzBranch),
        ErfcAxis,
        ErfcPosRe,
        ErfcNegRe,
        ErfAxis,
        ErfSeries,
        ErfTaylorImagAxis,
        ErfViaWofz,
        DawsnRealAxis,
        DawsnImAxisSeries,
        DawsnImAxisErfcx,
        DawsnSeries,
        DawsnTaylorRealAxis,
        DawsnAsymptoticOneTerm,
        DawsnAsymptotic,
        DawsnViaWofz,
    }

    fn classify_wofz<T: Real>(z: Complex<T>) -> WofzBranch {
        if z.re == T::zero() {
            return WofzBranch::AxisX0;
        }
        if z.im == T::zero() {
            return WofzBranch::AxisY0;
        }
        let x = z.re.abs();
        let y = z.im.abs();
        if wofz_use_cf(x, y) {
            if use_1term_large_z(x, y) {
                WofzBranch::CfOneTerm
            } else {
                WofzBranch::CfLentz
            }
        } else if wofz_poisson_use_low_x(x) {
            if wofz_poisson_use_small_x(x) {
                WofzBranch::PoissonSmallX
            } else {
                WofzBranch::PoissonLowX
            }
        } else {
            WofzBranch::PoissonN0
        }
    }

    fn classify_erf<T: Real>(z: Complex<T>) -> Branch {
        if z.re == T::zero() || z.im == T::zero() {
            return Branch::ErfAxis;
        }
        let ax = z.re.abs();
        let ay = z.im.abs();
        if use_maclaurin_series(ax, ay) {
            Branch::ErfSeries
        } else if erf_use_taylor_imag_axis(ax, ay) {
            Branch::ErfTaylorImagAxis
        } else {
            Branch::ErfViaWofz
        }
    }

    fn classify<T: Real>(func: &str, z: Complex<T>) -> Branch {
        match func {
            "wofz" => Branch::Wofz(classify_wofz(z)),
            "erfcx" => Branch::Wofz(classify_wofz(Complex::new(-z.im, z.re))),
            "erfc" => {
                if z.re == T::zero() || z.im == T::zero() {
                    Branch::ErfcAxis
                } else if z.re >= T::zero() {
                    Branch::ErfcPosRe
                } else {
                    Branch::ErfcNegRe
                }
            }
            "erf" => classify_erf(z),
            "erfi" => classify_erf(Complex::new(-z.im, z.re)),
            "dawsn" => {
                if z.im == T::zero() {
                    return Branch::DawsnRealAxis;
                }
                if z.re == T::zero() {
                    return if dawsn_im_axis_use_series(z.im.abs()) {
                        Branch::DawsnImAxisSeries
                    } else {
                        Branch::DawsnImAxisErfcx
                    };
                }
                let ax = z.re.abs();
                let ay = z.im.abs();
                if use_maclaurin_series(ax, ay) {
                    Branch::DawsnSeries
                } else if dawsn_use_taylor_real_axis(ax, ay) {
                    Branch::DawsnTaylorRealAxis
                } else if dawsn_use_asymptotic(ax, ay) {
                    if use_1term_large_z(ax, ay) {
                        Branch::DawsnAsymptoticOneTerm
                    } else {
                        Branch::DawsnAsymptotic
                    }
                } else {
                    Branch::DawsnViaWofz
                }
            }
            other => unreachable!("unexpected function {other}"),
        }
    }

    #[test]
    fn df64_switch_pairs_cross_opposite_branches() {
        let rows = crate::refdata::complex_erf_df64_rows();
        let mut pairs: BTreeMap<(String, String), Vec<(String, Branch)>> = BTreeMap::new();
        let mut ser_interior_hits = 0usize;

        for r in &rows {
            let z = r.arg_as::<Df64>();
            let branch = classify(&r.func, z);
            if r.kind.starts_with("ser_x0p25_y0p9_") || r.kind.starts_with("rot_ser_x0p25_y0p9_") {
                assert_eq!(
                    branch,
                    Branch::ErfSeries,
                    "{} [{}] should land in ErfSeries",
                    r.func,
                    r.kind
                );
                ser_interior_hits += 1;
                continue;
            }
            if !r.kind.starts_with("switch_") && !r.kind.starts_with("rot_switch_") {
                continue;
            }
            let base = ["_lo", "_hi", "_in", "_out", "_neg", "_pos"]
                .iter()
                .find_map(|suf| r.kind.strip_suffix(suf))
                .unwrap_or_else(|| panic!("unrecognized switch suffix: {} [{}]", r.func, r.kind));
            pairs
                .entry((r.func.clone(), base.to_string()))
                .or_default()
                .push((r.kind.clone(), branch));
        }

        assert_eq!(
            ser_interior_hits, 4,
            "expected erf/erfi interior series pair"
        );
        assert_eq!(pairs.len(), 39, "expected 39 switch pairs");

        for ((func, base), entries) in &pairs {
            assert_eq!(
                entries.len(),
                2,
                "{func} [{base}]: expected a pair, got {entries:?}"
            );
            assert_ne!(
                entries[0].1, entries[1].1,
                "{func} [{base}] failed to cross switch: {} -> {:?}, {} -> {:?}",
                entries[0].0, entries[0].1, entries[1].0, entries[1].1
            );
        }

        // Spot-check that the key boundary transitions match the intended regimes.
        let pair_branches = |func: &str, base: &str| {
            let e = &pairs[&(func.to_string(), base.to_string())];
            (e[0].1, e[1].1)
        };
        assert_eq!(
            pair_branches("wofz", "switch_y8_x0p5"),
            (
                Branch::Wofz(WofzBranch::PoissonLowX),
                Branch::Wofz(WofzBranch::CfLentz)
            )
        );
        assert_eq!(
            pair_branches("wofz", "switch_x9p5_y0p1"),
            (
                Branch::Wofz(WofzBranch::PoissonLowX),
                Branch::Wofz(WofzBranch::PoissonN0)
            )
        );
        assert_eq!(
            pair_branches("wofz", "switch_x9p5_y5"),
            (
                Branch::Wofz(WofzBranch::PoissonLowX),
                Branch::Wofz(WofzBranch::CfLentz)
            )
        );
        assert_eq!(
            pair_branches("wofz", "switch_y0p5_x9p6"),
            (
                Branch::Wofz(WofzBranch::PoissonN0),
                Branch::Wofz(WofzBranch::CfLentz)
            )
        );
        assert_eq!(
            pair_branches("wofz", "switch_x28_y0p1"),
            (
                Branch::Wofz(WofzBranch::PoissonN0),
                Branch::Wofz(WofzBranch::CfLentz)
            )
        );
        assert_eq!(
            pair_branches("wofz", "switch_smallx_y0p5"),
            (
                Branch::Wofz(WofzBranch::PoissonSmallX),
                Branch::Wofz(WofzBranch::PoissonLowX)
            )
        );
        assert_eq!(
            pair_branches("wofz", "switch_asy_2p54"),
            (
                Branch::Wofz(WofzBranch::CfLentz),
                Branch::Wofz(WofzBranch::CfOneTerm)
            )
        );
        assert_eq!(
            pair_branches("erf", "switch_ser_to_imag"),
            (Branch::ErfSeries, Branch::ErfTaylorImagAxis)
        );
        assert_eq!(
            pair_branches("erf", "switch_imag_2xy0p5"),
            (Branch::ErfTaylorImagAxis, Branch::ErfViaWofz)
        );
        assert_eq!(
            pair_branches("erfi", "rot_switch_ser_to_imag"),
            (Branch::ErfSeries, Branch::ErfTaylorImagAxis)
        );
        assert_eq!(
            pair_branches("dawsn", "switch_ser_re1p5"),
            (Branch::DawsnSeries, Branch::DawsnTaylorRealAxis)
        );
        assert_eq!(
            pair_branches("dawsn", "switch_x9p5_y0p02"),
            (Branch::DawsnTaylorRealAxis, Branch::DawsnAsymptotic)
        );
        assert_eq!(
            pair_branches("dawsn", "switch_2xy0p5_x4"),
            (Branch::DawsnTaylorRealAxis, Branch::DawsnViaWofz)
        );
        assert_eq!(
            pair_branches("dawsn", "switch_asy_2p54"),
            (Branch::DawsnAsymptotic, Branch::DawsnAsymptoticOneTerm)
        );
    }
}
