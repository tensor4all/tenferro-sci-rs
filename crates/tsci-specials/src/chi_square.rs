//! Chi-square reductions and public boundary conventions follow scipy/xsf
//! include/xsf/{stats.h,cephes/chdtr.h}, chdtr/chdtrc/chdtri, at
//! 31177fd9a458539cf05c04d215341245d0245e53. The Cephes source is copyright
//! 1984, 1987 Stephen L. Moshier; its C++ translation is by SciPy (2024).
//! The `f64` leading term for tiny `x` follows chdtr.h at 92888e60c07b78ee6c6709b1d50a4f6079abf43d.
//! See LICENSE-BSD-3-Clause-xsf and LICENSE-BSD-3-Clause-cephes.
//! The range refinements are independently written from DLMF 8.7.3 and 8.4.4:
//! the small-x gamma series and the small-shape limit Q(a,x)/a -> E1(x).

use crate::generic::elementary::expm1;
use crate::generic::incomplete_gamma::exp;
use crate::generic::lgam1p::lgam1p;
use crate::generic::tables::EULER_GAMMA;
use crate::generic::{div, ldexp, ln, mul};
use crate::real::{c, k, Real, Strategy};

fn half<T: Real>(x: T) -> T {
    mul(x, k(0.5))
}

/// Chi-square cumulative probability with `v` degrees of freedom, P(v/2,x/2).
///
/// For v>0 and x>=0. Negative inputs and NaNs return NaN. At v=0 the
/// pointwise limit is one for x>0; (v,x)=(0,0) is NaN. Infinite v with finite
/// x returns zero; finite v with infinite x returns one; two infinities are NaN.
///
/// Uses [`crate::gammainc`] in the caller's scalar type. Logarithmic small-x
/// and linear small-shape limits retain information that halving a subnormal
/// input would erase. The tested relative error budget is
/// `2e-13 + 16*f64::EPSILON*abs(ln(result))` for f64, or
/// `2e-29 + 32*2^-106*abs(ln(result))` for Df64, plus four minimum-subnormal
/// units in absolute error. SciPy parity is checked separately.
/// Computational work and nonconvergence follow the incomplete-gamma API;
/// the range refinements have constant work and allocate no memory.
///
/// # Examples
/// ```
/// assert!((tsci_specials::chdtr(2.0_f64, 4.0) - (1.0 - (-2.0_f64).exp())).abs() < 1e-14);
/// ```
pub fn chdtr<T: Real>(v: T, x: T) -> T {
    ratio(v, x, false)
}

/// Chi-square survival probability with `v` degrees of freedom, Q(v/2,x/2).
///
/// Evaluates the upper tail directly through [`crate::gammaincc`]. At v=0
/// the pointwise limit is zero for x>0. Other domain, precision and convergence
/// conventions are the complementary versions of [`chdtr`].
///
/// # Examples
/// ```
/// assert!((tsci_specials::chdtrc(2.0_f64, 4.0) - (-2.0_f64).exp()).abs() < 1e-14);
/// ```
pub fn chdtrc<T: Real>(v: T, x: T) -> T {
    ratio(v, x, true)
}

/// `(x/2)^a / Gamma(a+1)`, `a = v/2`, the leading term of DLMF 8.7.1, for `x` below
/// `2^-1021`: xsf's `chdtr` there (`include/xsf/cephes/chdtr.h` at
/// 92888e60c07b78ee6c6709b1d50a4f6079abf43d). `exp(a ln(x/2))` would multiply the
/// rounding error by `abs(a ln(x/2))`, up to 745.
fn leading_term(v: f64, x: f64) -> f64 {
    let a = v / 2.0;
    // `x^a` in two factors, so that the product rounds only once where it is subnormal.
    let p = x.powf(a / 2.0);
    p * (p * (2.0_f64.powf(-a) * crate::xsf::gamma::rgamma(a + 1.0)))
}

fn ratio<T: Real>(v: T, x: T, upper: bool) -> T {
    if v.is_nan() || x.is_nan() || v < T::zero() || x < T::zero() {
        return T::nan();
    }
    if v == T::zero() {
        return if x == T::zero() {
            T::nan()
        } else if upper {
            T::zero()
        } else {
            T::one()
        };
    }
    if x == T::zero() {
        return if upper { T::one() } else { T::zero() };
    }
    let cutoff = k::<T>(2. * f64::MIN_POSITIVE);
    if v.is_finite() && x.is_finite() && x > T::zero() {
        if v < cutoff {
            // Halving a subnormal shape can erase it or change it by 1/3.
            // Normalize first and round only the final tail. Q(v,y)/2 would
            // double-round 0.522 minimum subnormals to zero. The raised shape
            // is <2e-127, so its linear-limit error is below 2e-124 relative.
            let scaled_v = ldexp(v, 600);
            let scaled_q = if x < cutoff {
                mul(scaled_v, -ln(x) + T::LN_2() - c::<T>(EULER_GAMMA))
            } else {
                crate::gammaincc(scaled_v, half(x))
            };
            let q = ldexp(scaled_q, -601);
            return if upper { q } else { T::one() - q };
        }
        if x < cutoff {
            // Evaluate log(x/2) before the division can round away input bits.
            // The omitted small-x correction is O(x), below 5e-308 here.
            if v == k(2.) {
                // 1-exp(-x/2) lies just below x/2. At an odd-subnormal
                // halfway case that infinitesimal correction selects the
                // lower neighbor, even when ties-to-even chose the upper.
                // Below cutoff a normalized low word cannot be represented.
                let mut p = half(x);
                if mul(k(2.), p) > x {
                    p = k(p.approx_f64().next_down());
                }
                return if upper { T::one() - p } else { p };
            }
            if v >= k(4.) {
                return if upper { T::one() } else { T::zero() };
            }
            let a = half(v);
            if !upper && matches!(T::STRATEGY, Strategy::F64Kernels) {
                return k(leading_term(v.approx_f64(), x.approx_f64()));
            }
            let logp = a * (ln(x) - T::LN_2()) - lgam1p(a);
            return if upper { -expm1(logp) } else { exp(logp) };
        }
    }
    if upper {
        crate::gammaincc(half(v), half(x))
    } else {
        crate::gammainc(half(v), half(x))
    }
}

/// Inverse chi-square survival probability: x satisfying chdtrc(v,x)=p.
///
/// For v>0 and 0<=p<=1. Returns infinity at p=0 and zero at p=1, including
/// v=0 or infinity at those endpoints. Interior probabilities with v=0 or
/// infinity, negative v, probabilities outside `[0,1]`, or NaNs return NaN.
///
/// Computes `2*gammainccinv(v/2,p)` with range refinements for subnormal
/// shapes and tiny results. The factor two is retained before underflow can
/// erase a representable output. The tested relative error budget is `2e-29`
/// for Df64, or `2e-13 + 16*f64::EPSILON*abs(ln(result))` for f64, plus
/// eight minimum-subnormal units in absolute error. The incomplete-gamma
/// iteration caps and NaN-on-nonconvergence contract apply; no heap allocation
/// or native dependency is added.
///
/// # Examples
/// ```
/// assert!((tsci_specials::chdtri(2.0_f64, 0.5) - 2.0*2.0_f64.ln()).abs() < 1e-14);
/// ```
pub fn chdtri<T: Real>(v: T, p: T) -> T {
    if v.is_nan() || p.is_nan() || v < T::zero() || p < T::zero() || p > T::one() {
        return T::nan();
    }
    if p == T::zero() {
        return T::infinity();
    }
    if p == T::one() {
        return T::zero();
    }
    if v == T::zero() || !v.is_finite() {
        return T::nan();
    }
    if v < k(2. * f64::MIN_POSITIVE) {
        if p > k(0.5) {
            return T::zero();
        }
        // Keep shape and target normal before applying the linear E1 limit.
        let shape = ldexp(v, 600);
        let target = ldexp(p, 601);
        // E1(x/2)>800 puts even the doubled root below half the minimum
        // subnormal. Check before a huge target/shape ratio could overflow.
        if target > mul(shape, k(800.)) {
            return T::zero();
        }
        let logx = T::LN_2() - c::<T>(EULER_GAMMA) - div(target, shape);
        if logx < k(-700.) {
            return exp(logx);
        }
        return mul(
            k(2.),
            crate::generic::incomplete_gamma::inverse(shape, target, true),
        );
    }
    let a = half(v);
    if v <= k(2.) && p > k(0.5) {
        // At tiny x the defining series gives x = 2*(q*Gamma(a+1))^(1/a).
        // Keep the factor two inside the exponent so a representable chi-square
        // result survives even when the intermediate gamma inverse rounds to 0.
        let logx = div(ln(T::one() - p) + lgam1p(a), a) + T::LN_2();
        if logx < k(-700.) {
            return exp(logx);
        }
    }
    mul(k(2.), crate::gammainccinv(a, p))
}
