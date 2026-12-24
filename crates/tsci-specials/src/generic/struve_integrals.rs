//! Integrals of the Struve functions of order 0, in the caller's arithmetic (#13):
//! `∫_0^x H_0(t) dt`, `∫_x^∞ H_0(t)/t dt` and `∫_0^x L_0(t) dt`.
//!
//! Written independently from the NIST DLMF, chapters 10 and 11; nothing is translated from xsf.
//! For `x > 0`, with `O_m = Σ_(k<m) 1/(2k+1)` and `R_m = Σ_(k<m) 1/(2k+1)²`:
//!
//! * **Power series** 11.2.1-2 integrated term by term: for `x <= 2` (`H_0`), and up to the
//!   asymptotic region for `L_0`, whose terms are all positive.
//! * **Neumann series** for `H_0` up to the asymptotic region. From
//!   `H_0 = (4/π) Σ_k J_(2k+1)/(2k+1)` (11.4.21), `∫_0^x J_ν = 2 Σ_m J_(ν+2m+1)` (from `J_(n-1) - J_(n+1) = 2 J_n'`) and
//!   `J_n/t = (J_(n-1) + J_(n+1))/(2n)` (10.6.1):
//!   `∫_0^x H_0 = (8/π) Σ_(m>=1) O_m J_2m(x)`,
//!   `∫_0^x H_0/t = (4/π) Σ_(m>=0) (1/(2m+1)² + 2 R_m) J_(2m+1)(x)`.
//!   The `J_n(x)` come from Miller's recurrence, normalised by `J_0 + 2 Σ J_2m = 1`. The terms
//!   have the size of the result, where the power series cancels by `exp(x)`.
//! * **Asymptotic expansions**, whose smallest term is about `exp(-x)`: `H_0 = K_0 + Y_0` (11.2.5)
//!   with 11.6.1 for `K_0` and Hankel's expansion 10.17.4 for `Y_0`, and 10.40.1 for `I_0`, which
//!   is `L_0` up to about `exp(-x)`, all integrated term by term ([`hankel_integral`]). The
//!   constant is that of `∫_0^x H_0 ~ (2/π)(ln(2x) + γ)`.

use super::reduce::reduce_2pi;
use super::tables::EULER_GAMMA;
use super::{div, ln, mul, sqrt};
use crate::real::{c, k, Real};

/// The power series of the integrals of `H_0` is used up to here.
const SERIES: f64 = 2.0;

/// The asymptotic expansions are used above this `x`: `exp(-x) < ε/4`.
fn asymptotic_min<T: Real>() -> f64 {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => 40.0,
        crate::Strategy::Adaptive => 80.0,
    }
}

fn int<T: Real>(m: u32) -> T {
    k(f64::from(m))
}

/// `Σ_(m>=0) sign^m x^(2m)/((2m+1)!!)² w_m` with `w_m = 1/(2m+2)` (`over_t` false) or `1/(2m+1)`.
fn power_series<T: Real>(x: T, sign: f64, over_t: bool) -> T {
    let z = x * x * k(sign);
    let shift = if over_t { 1 } else { 2 };
    let mut p = T::one();
    let mut sum = T::one() / int(shift);
    for m in 1.. {
        let odd = int::<T>(2 * m + 1);
        p = p * z / (odd * odd);
        let term = p / int(2 * m + shift);
        sum = sum + term;
        if term.abs() <= T::epsilon() * k(0.25) * sum.abs() {
            break;
        }
    }
    sum
}

/// `Σ_(m>=1) O_m J_2m(x)` (`over_t` false) or `Σ_(m>=0) (1/(2m+1)² + 2 R_m) J_(2m+1)(x)`.
fn neumann<T: Real>(x: T, over_t: bool) -> T {
    // J_n(x) is below (e x/(2n))^n; the start is where that is below the unit roundoff.
    let xf = x.approx_f64();
    let goal = T::epsilon().approx_f64().log2() - 10.0;
    let mut m = (xf / 2.0) as u32 + 1;
    while f64::from(2 * m) * (core::f64::consts::E * xf / f64::from(4 * m)).log2() > goal {
        m += 1;
    }
    // The coefficients at `m`, reduced to `m = 0` along the recurrence.
    let term = |j: u32| {
        let odd = int::<T>(2 * j + 1);
        if over_t {
            (odd * odd).recip()
        } else {
            odd.recip()
        }
    };
    let mut partial = (0..m).fold(T::zero(), |s, j| s + term(j));
    // `f` runs over J_(2j+1), then J_2j, times one common factor.
    let (mut above, mut f) = (T::zero(), T::min_positive_value() * k(2.0_f64.powi(300)));
    let mut sum = T::zero();
    let mut norm = T::zero();
    let two = k::<T>(2.0);
    for j in (0..=m).rev() {
        // f = J_(2j+1), partial = Σ_(i<j).
        if over_t {
            sum = sum + (term(j) + two * partial) * f;
        }
        let even = int::<T>(2 * (2 * j + 1)) * f / x - above;
        if !over_t {
            sum = sum + partial * even;
        }
        if j == 0 {
            norm = norm + even;
            break;
        }
        norm = norm + two * even;
        above = even;
        f = int::<T>(4 * j) * even / x - f;
        partial = partial - term(j - 1);
    }
    sum / norm
}

/// `(P, Q)` of the integrated Hankel expansions, `Σ_j a_j (∓i/x)^j = P ∓ i Q`, or `(Σ_j a_j/x^j, 0)`
/// (`growing`). With `c_j = ((2j-1)!!)²/(j! 8^j)` (10.17.1 at `ν = 0`),
/// `a_j = c_j + (j - 1/2 + r) a_(j-1)`, `a_0 = 1`, is such that
/// `d/dx [exp(x) x^(-1/2-r) Σ a_j x^-j] = exp(x) x^(-1/2-r) Σ c_j x^-j`, and likewise with
/// `exp(±ix)`: the integrals of `I_0(t) t^-r` and of `J_0(t) t^-r`, `Y_0(t) t^-r`.
fn hankel_integral<T: Real>(x: T, r: f64, growing: bool) -> (T, T) {
    let v = div(T::one(), x);
    // c_j/x^j and a_j/x^j.
    let mut cj = T::one();
    let mut a = T::one();
    let (mut p, mut q) = (T::one(), T::zero());
    for j in 1_u32.. {
        let odd = int::<T>(2 * j - 1);
        cj = cj * v * (odd * odd) / int(8 * j);
        let next = cj + (int::<T>(j) - k(0.5 - r)) * v * a;
        if next >= a {
            break;
        }
        a = next;
        match (growing, j % 4) {
            (true, _) | (_, 0) => p = p + a,
            (_, 1) => q = q + a,
            (_, 2) => p = p - a,
            _ => q = q - a,
        }
        if a <= T::epsilon() * k(0.125) {
            break;
        }
    }
    (p, q)
}

/// `∫_x^∞ Y_0(t) t^-r dt`, `r = 0` or 1.
fn y0_tail<T: Real>(x: T, over_t: bool) -> T {
    let (s, cs) = match T::STRATEGY {
        crate::Strategy::F64Kernels => x.sin_cos(),
        crate::Strategy::Adaptive => reduce_2pi(x).sin_cos(),
    };
    let (p, q) = hankel_integral(x, if over_t { 1.0 } else { 0.0 }, false);
    // sqrt(2/(πx)) (cos θ P + sin θ Q), θ = x - π/4.
    let v = div((cs + s) * p + (s - cs) * q, sqrt(T::PI()) * sqrt(x));
    if over_t {
        div(v, x)
    } else {
        v
    }
}

/// `Σ_(j>=1) (-1)^j ((2j-1)!!)²/(2j x^2j)` (`over_t` false) or
/// `Σ_(j>=0) (-1)^j ((2j-1)!!)²/((2j+1) x^2j)`: 11.6.1 integrated.
fn algebraic<T: Real>(x: T, over_t: bool) -> T {
    let v = div(T::one(), x);
    let shift = u32::from(over_t);
    let mut p = T::one();
    let mut sum = if over_t { T::one() } else { T::zero() };
    for j in 1_u32.. {
        let f = int::<T>(2 * j - 1) * v;
        if f >= T::one() {
            break;
        }
        p = -(p * f * f);
        let term = p / int(2 * j + shift);
        sum = sum + term;
        if term.abs() <= T::epsilon() * k(0.125) {
            break;
        }
    }
    sum
}

/// `ln(2x) + γ`.
fn log_term<T: Real>(x: T) -> T {
    ln(x) + (T::LN_2() + c(EULER_GAMMA))
}

/// `∫_0^x H_0(t) dt`, even in `x`.
pub(crate) fn itstruve0<T: Real>(x: T) -> T {
    let x = x.abs();
    let xf = x.approx_f64();
    if !x.is_finite() {
        x // NaN or +inf
    } else if xf <= SERIES {
        x * (x * (T::FRAC_2_PI() * power_series(x, -1.0, false)))
    } else if xf <= asymptotic_min::<T>() {
        k::<T>(4.0) * T::FRAC_2_PI() * neumann(x, false)
    } else {
        T::FRAC_2_PI() * (log_term(x) - algebraic(x, false)) - y0_tail(x, false)
    }
}

/// `∫_x^∞ H_0(t)/t dt`; `π` minus the value at `-x` for `x < 0`.
pub(crate) fn it2struve0<T: Real>(x: T) -> T {
    let a = x.abs();
    let af = a.approx_f64();
    // The integral over (0, a), up to the asymptotic region.
    let below = if x.is_nan() {
        return x;
    } else if af <= SERIES {
        a * (T::FRAC_2_PI() * power_series(a, -1.0, true))
    } else if af <= asymptotic_min::<T>() {
        k::<T>(2.0) * T::FRAC_2_PI() * neumann(a, true)
    } else {
        let tail = if a.is_infinite() {
            T::zero()
        } else {
            div(T::FRAC_2_PI() * algebraic(a, true), a) + y0_tail(a, true)
        };
        return if x < T::zero() { T::PI() - tail } else { tail };
    };
    if x < T::zero() {
        T::FRAC_PI_2() + below
    } else {
        T::FRAC_PI_2() - below
    }
}

/// `∫_0^x L_0(t) dt`, even in `x`.
pub(crate) fn itmodstruve0<T: Real>(x: T) -> T {
    let x = x.abs();
    let xf = x.approx_f64();
    if !x.is_finite() {
        return x;
    }
    if xf <= asymptotic_min::<T>() {
        return x * (x * (T::FRAC_2_PI() * power_series(x, 1.0, false)));
    }
    if xf > 800.0 {
        return T::infinity();
    }
    let (p, _) = hankel_integral(x, 0.0, true);
    // The rest, `-(2/π)(ln(2x) + γ) - ...`, is about `exp(-x)` of this: below the roundoff.
    // exp(x) overflows before the integral does.
    let e = (x * k(0.5)).exp();
    mul(mul(div(p, sqrt(T::PI() * k(2.0) * x)), e), e)
}
