//! Classical orthogonal polynomials continued to a real degree, precision-adaptive.
//!
//! Written from DLMF 18.5 (explicit representations) and 14.3; no code was translated.
//!
//! * Chebyshev: `T_v = cos(v t)` and `U_v = sin((v + 1) t) / sin t` with `x = cos t`, and the
//!   hyperbolic forms for `x > 1`. For `x < 0` the angle is `pi - s` with `s` computed from
//!   `1 + x`, and `sin(pi v)`, `cos(pi v)` are reduced exactly.
//! * Jacobi, Gegenbauer and Legendre: the normalization times `2F1(-v, b; c; (1 - x)/2)`, and
//!   Laguerre: the normalization times `1F1(-v; a + 1; x)`, both from
//!   [`regular_solution`](super::regular_solution).
//!
//! The argument is passed as the pair `z = (1 - x)/2`, `w = (1 + x)/2`, so that the shifted
//! polynomials (`z = 1 - x`, `w = x`) keep the digits of an argument next to 0.
//!
//! At `x = -1` the hypergeometric forms are Gauss's sum (DLMF 15.4.20), or infinite.
//!
//! `None` means that the arguments are outside the domain treated here (`x < -1`, a pole of the
//! normalization, `alpha <= -1` for Laguerre).

use super::elementary::{cospi, sinpi};
use super::gamma::{gamma, lgamma, lgamma_diff_large};
use super::orthogonal::Sc;
use super::poch::poch;
use super::regular_solution::{hyp1f1_negative, hyp1f1_positive, hyp2f1_negative, hyp2f1_unit};
use super::{div, ldexp, mul, sqrt};
use crate::real::{k, Real};

fn two<T: Real>() -> T {
    k::<T>(2.0)
}

/// `(1 - x) / 2` and `(1 + x) / 2`.
pub(crate) fn halves<T: Real>(x: T) -> (T, T) {
    let one = T::one();
    ((one - x) / two::<T>(), (one + x) / two::<T>())
}

pub(crate) fn product<T: Real>(a: Sc<T>, b: Sc<T>) -> Sc<T> {
    Sc {
        m: mul(a.m, b.m),
        e: a.e + b.e,
    }
}

/// `s` with `abs(m)` moved near 1 when it leaves `[2^-200, 2^200]`.
pub(crate) fn normalized<T: Real>(mut s: Sc<T>) -> Sc<T> {
    let big = s.m.abs().approx_f64();
    if big.is_finite() && big != 0.0 && !(2.0_f64.powi(-200)..=2.0_f64.powi(200)).contains(&big) {
        let ex = big.log2().floor() as i32;
        s.m = ldexp(s.m, -ex);
        s.e += i64::from(ex);
    }
    s
}

/// The number of factors that [`binom_degree`] multiplies before Stirling's series replaces the
/// remaining ones.
const PRODUCT_MAX: f64 = 1024.0;

/// The largest number of factors where Stirling's series does not apply.
const LONGEST_PRODUCT: f64 = (1_u32 << 20) as f64;

/// The binomial coefficient `C(v + a, v) = Γ(v + a + 1) / (Γ(v + 1) Γ(a + 1))` as a scaled value,
/// where `a1 = a + 1` is given (it may be tiny). The product over the degree has no
/// intermediate overflow; from degree [`PRODUCT_MAX`] on, a ratio of gamma functions replaces the
/// remaining factors, so that the work does not grow with the degree. NaN where more than
/// [`LONGEST_PRODUCT`] factors would be needed (`abs(a1)` and the degree beyond that size).
pub(crate) fn binom_degree<T: Real>(v: T, a1: T) -> Sc<T> {
    let one = T::one();
    if a1 == one {
        return Sc { m: one, e: 0 };
    }
    if v <= -one {
        return binom_negative_degree(v, a1);
    }
    let n = v.floor().max(T::zero());
    let f = v - n;
    let mut s = normalized(Sc {
        m: div(poch(a1, f), gamma(f + one)),
        e: 0,
    });
    // Stirling's series needs `Γ(f + most + a1)` at a large argument.
    let most = PRODUCT_MAX + (-a1).approx_f64().max(0.0).ceil();
    let nf = n.approx_f64().min(most);
    if nf > LONGEST_PRODUCT {
        return Sc { m: T::nan(), e: 0 };
    }
    let mut j = 1.0;
    while j <= nf {
        let g = f + k::<T>(j);
        let top = g - one + a1;
        let m = s.m * (top / g);
        let normal = |v: T| (2.0_f64.powi(-900)..f64::INFINITY).contains(&v.approx_f64().abs());
        s = if normal(m) && normal(top) {
            normalized(Sc { m, e: s.e })
        } else {
            // A large `a1`, or one next to a negative integer.
            let top = normalized(Sc { m: top, e: 0 });
            normalized(product(
                s,
                Sc {
                    m: top.m / g,
                    e: top.e,
                },
            ))
        };
        j += 1.0;
    }
    if n.approx_f64() > most {
        // Γ(v + a1) / Γ(v + 1) over the same ratio at `f + most`
        let (a, top) = (a1 - one, f + k::<T>(most) + one);
        let rest = lgamma_diff_large(v + one, a) - lgamma_diff_large(top, a);
        s = product(s, exp_scaled(rest));
    }
    s
}

/// [`binom_degree`] for `v <= -1`, where `Γ(v + 1)` and `Γ(v + a1)` have poles and leave the range
/// of the type while their ratio does not. It is 0 at an integer `v`, unless `a1` is an integer
/// too.
fn binom_negative_degree<T: Real>(v: T, a1: T) -> Sc<T> {
    let one = T::one();
    let mut s = Sc { m: one, e: 0 };
    let a1f = a1.approx_f64();
    if a1 == a1.floor() && a1 > T::zero() && a1f <= LONGEST_PRODUCT {
        // The polynomial (v + 1)...(v + a) / a!
        let mut i = 1.0;
        while i < a1f {
            s.m = s.m * ((v + k::<T>(i)) / k::<T>(i));
            s = normalized(s);
            i += 1.0;
        }
        return s;
    }
    let n = -v.floor();
    let f = v + n;
    s.m = div(poch(a1, f), gamma(f + one));
    // Γ(f + a1) / Γ(f + 1) times prod_(i=1..n) (v + i) / (v + i - 1 + a1). The factors with i <= skip
    // are far from the poles.
    let nf = n.approx_f64();
    let most = PRODUCT_MAX + a1f.max(0.0).ceil();
    let skip = (nf - most).max(0.0);
    if nf - skip > LONGEST_PRODUCT {
        return Sc { m: T::nan(), e: 0 };
    }
    let mut i = nf;
    while i > skip {
        let g = v + k::<T>(i);
        s.m = s.m * (g / (g - one + a1));
        s = normalized(s);
        i -= 1.0;
    }
    if skip > 0.0 {
        let (u, a) = (-v, one - a1);
        let rest = lgamma_diff_large(u - k::<T>(skip), a) - lgamma_diff_large(u, a);
        s = product(s, exp_scaled(rest));
    }
    s
}

/// A negative integer or zero, where the normalized series does not exist.
fn is_pole<T: Real>(c: T) -> bool {
    c <= T::zero() && c == c.floor()
}

/// `2F1(-v, b; c; z)`; `None` for `x <= -1`.
fn gauss<T: Real>(v: T, b: T, c: T, z: T, w: T) -> Option<Sc<T>> {
    let zero = T::zero();
    if is_pole(c) || w.is_nan() || w <= zero {
        None
    } else if z > zero {
        Some(hyp2f1_unit(-v, b, c, z, w))
    } else if z < zero {
        Some(hyp2f1_negative(-v, b, c, -z))
    } else {
        Some(Sc { m: T::one(), e: 0 })
    }
}

/// Whether `Γ(x)` is negative.
fn gamma_is_negative<T: Real>(x: T) -> bool {
    let h = x.floor() / two::<T>();
    x < T::zero() && h != h.floor()
}

/// An infinity, negative if `negative`.
fn infinite<T: Real>(negative: bool) -> Sc<T> {
    let m = if negative {
        -T::infinity()
    } else {
        T::infinity()
    };
    Sc { m, e: 0 }
}

/// `P_v^(a,b)(-1) = Γ(-b) / (Γ(v + 1) Γ(-v - b))` for `b < 0` (DLMF 15.4.20), otherwise infinite.
/// `None` where an infinity has a factor 0.
fn jacobi_at_minus_one<T: Real>(v: T, a: T, b: T) -> Option<Sc<T>> {
    let (zero, one) = (T::zero(), T::one());
    if b >= zero {
        // Γ(v + a + 1) Γ(b) / (Γ(v + 1) Γ(-v) Γ(v + a + b + 1)) times a power of 1/(1 + x), and
        // 1 / (Γ(v + 1) Γ(-v)) = -sin(pi v) / pi.
        let (s, p, q) = (sinpi(v), v + a + one, v + a + b + one);
        if s == zero || is_pole(p) || is_pole(q) {
            return None;
        }
        return Some(infinite(
            (s > zero) ^ gamma_is_negative(p) ^ gamma_is_negative(q),
        ));
    }
    let u = -v - b;
    if u == u.floor() && u > zero {
        // C(-b - 1, v), where the next form is 0 times a pole.
        return Some(binom_degree(v, u));
    }
    if b != b.floor() {
        // By the reflection formula C(v + b, v) sin(pi (v + b)) / sin(pi b).
        let m = sinpi(v + b) / sinpi(b);
        return Some(product(binom_degree(v, b + one), Sc { m, e: 0 }));
    }
    // b = -m: (-1)^(m-1) (m - 1)! sin(pi v) / (pi v (v - 1)...(v - m + 1))
    let m = -b.approx_f64();
    if m > LONGEST_PRODUCT {
        return None;
    }
    let mut s = Sc {
        m: sinpi(v) / T::PI() / v,
        e: 0,
    };
    let mut i = 1.0;
    while i < m {
        s.m = s.m * (-k::<T>(i) / (v - k::<T>(i)));
        s = normalized(s);
        i += 1.0;
    }
    Some(s)
}

/// `P_v^(a,b)` as a scaled value.
fn jacobi_scaled<T: Real>(v: T, a: T, b: T, z: T, w: T) -> Option<Sc<T>> {
    let one = T::one();
    let c = a + one;
    if is_pole(c) || w.is_nan() || w < T::zero() {
        return None;
    }
    let norm = binom_degree(v, c);
    if !norm.m.is_finite() {
        // A pole in the degree, or too many factors.
        return Some(Sc { m: T::nan(), e: 0 });
    }
    if norm.m == T::zero() {
        return Some(Sc { m: T::zero(), e: 0 });
    }
    if w == T::zero() {
        return jacobi_at_minus_one(v, a, b);
    }
    let f = gauss(v, v + a + b + one, c, z, w)?;
    Some(product(norm, f))
}

/// `P_v^(a,b)(x)`.
pub(crate) fn jacobi<T: Real>(v: T, a: T, b: T, (z, w): (T, T)) -> Option<T> {
    jacobi_scaled(v, a, b, z, w).map(Sc::value)
}

/// `G_v(p, q, x) = P_v^(p-q, q-1)(2x - 1) / C(2v + p - 1, v)`, with `z = 1 - x`, `w = x`.
pub(crate) fn sh_jacobi<T: Real>(v: T, p: T, q: T, (z, w): (T, T)) -> Option<T> {
    let one = T::one();
    let num = jacobi_scaled(v, p - q, q - one, z, w)?;
    let den = binom_degree(v, v + p);
    let r = Sc {
        m: div(num.m, den.m),
        e: num.e - den.e,
    };
    Some(r.value())
}

/// `C_v^(a)(x)`.
pub(crate) fn gegenbauer<T: Real>(v: T, a: T, (z, w): (T, T)) -> Option<T> {
    let (zero, half) = (T::zero(), k::<T>(0.5));
    let c = a + half;
    let a2 = two::<T>() * a;
    if is_pole(a2) || is_pole(c) || w.is_nan() || w < zero {
        return None;
    }
    let norm = binom_degree(v, a2);
    if !norm.m.is_finite() {
        return Some(T::nan());
    }
    if norm.m == zero {
        return Some(zero);
    }
    if w == zero {
        // 2F1(-v, v + 2a; a + 1/2; 1) = cos(pi (v + a)) / cos(pi a) for a < 1/2
        if a < half {
            let m = cospi(v + a) / cospi(a);
            return Some(product(norm, Sc { m, e: 0 }).value());
        }
        let s = sinpi(v);
        return (s != zero).then(|| infinite::<T>(s > zero).m);
    }
    let f = gauss(v, v + a2, c, z, w)?;
    Some(product(norm, f).value())
}

/// `P_v(x)`.
pub(crate) fn legendre<T: Real>(v: T, (z, w): (T, T)) -> Option<T> {
    let one = T::one();
    if w == T::zero() {
        if v != v.floor() {
            return Some(infinite::<T>(sinpi(v) > T::zero()).m);
        }
        return Some(cospi(if v < T::zero() { -v - one } else { v }));
    }
    gauss(v, v + one, one, z, w).map(Sc::value)
}

/// `e^x` as a scaled value.
pub(crate) fn exp_scaled<T: Real>(x: T) -> Sc<T> {
    let e = (x / T::LN_2()).round();
    Sc {
        m: (x - e * T::LN_2()).exp(),
        e: e.approx_f64() as i64,
    }
}

/// `L_v^(a)(-y) ~ y^v / Γ(v + 1) sum_j (-v)_j (-v - a)_j / (j! y^j)` (DLMF 13.7.2) where the first 40
/// terms fall by a factor of at least 2 each and `e^(-y)` is negligible.
fn genlaguerre_far<T: Real>(v: T, a: T, y: T) -> Option<Sc<T>> {
    let (zero, one) = (T::zero(), T::one());
    let size = (v.abs() + a.abs()).approx_f64() + 40.0;
    if y.approx_f64() < 2.0 * size * size || (v < zero && v == v.floor()) {
        return None;
    }
    let (mut t, mut sum) = (one, one);
    for j in 0..120 {
        let j = k::<T>(f64::from(j));
        t = t * ((j - v) * (j - v - a) / (j + one)) / y;
        sum = sum + t;
        if t.abs() <= T::epsilon() * sum.abs() {
            break;
        }
    }
    let power = product(exp_scaled(v * super::ln(y)), Sc { m: sum, e: 0 });
    let rgamma = if v > -one {
        exp_scaled(-lgamma(v + one))
    } else {
        let mut r = exp_scaled(lgamma(-v));
        r.m = -r.m * sinpi(v) / T::PI();
        r
    };
    Some(product(power, rgamma))
}

/// `L_v^(a)(x)` for `a > -1`.
pub(crate) fn genlaguerre<T: Real>(v: T, a: T, x: T) -> Option<T> {
    let c = a + T::one();
    if c.is_nan() || c <= T::zero() {
        return None;
    }
    let norm = binom_degree(v, c);
    if !norm.m.is_finite() {
        return Some(T::nan());
    }
    if norm.m == T::zero() {
        return Some(T::zero());
    }
    let f = if x > T::zero() {
        hyp1f1_positive(-v, c, x, 1500 - norm.e)
    } else if x < T::zero() {
        if let Some(r) = genlaguerre_far(v, a, -x) {
            return Some(r.value());
        }
        hyp1f1_negative(-v, c, -x)
    } else {
        Sc { m: T::one(), e: 0 }
    };
    Some(product(norm, f).value())
}

/// `2 asin(sqrt(z))` for `z + w = 1`, accurate at both ends.
fn angle<T: Real>(z: T, w: T) -> T {
    two::<T>() * sqrt(z).atan2(sqrt(w))
}

/// `acosh(x)` from `y = (x - 1)/2 > 0` and `w = (x + 1)/2`.
fn hyperbolic_angle<T: Real>(y: T, w: T) -> T {
    // sinh(t/2) = sqrt(y), exp(t/2) = sqrt(y) + sqrt(w)
    let r = sqrt(y);
    let m = r + y / (T::one() + sqrt(w));
    if m.approx_f64().is_finite() {
        two::<T>() * super::elementary::log1p(m)
    } else {
        w.ln() + two::<T>() * T::LN_2()
    }
}

/// `e^l / 2`, without the overflow of `e^l` for a representable result.
fn half_exp<T: Real>(l: T) -> T {
    super::exp_sat(l - T::LN_2())
}

/// `T_v(x)`.
pub(crate) fn chebyt<T: Real>(v: T, (z, w): (T, T)) -> Option<T> {
    if w.is_nan() || w < T::zero() || !v.is_finite() || !z.is_finite() {
        return None;
    }
    if z < T::zero() {
        let l = v.abs() * hyperbolic_angle(-z, w);
        return Some(super::add(half_exp(l), half_exp(-l)));
    }
    if z <= w {
        return Some((v * angle(z, w)).cos());
    }
    let s = v * angle(w, z);
    Some(cospi(v) * s.cos() + sinpi(v) * s.sin())
}

/// `U_v(x)`; infinite at `x = -1` for a degree that is not an integer.
pub(crate) fn chebyu<T: Real>(v: T, (z, w): (T, T)) -> Option<T> {
    use super::elementary::expm1;
    if w.is_nan() || w < T::zero() || !v.is_finite() || !z.is_finite() {
        return None;
    }
    let u = v + T::one();
    if z == T::zero() {
        return Some(u);
    }
    if z < T::zero() {
        let t = hyperbolic_angle(-z, w);
        let l = u.abs() * t;
        // sinh(l) / sinh(t)
        let sh = two::<T>() * sqrt(-z) * sqrt(w);
        let r = if l.approx_f64() > 40.0 {
            super::exp_sat(l - T::LN_2() - sh.ln())
        } else {
            let e = expm1(l);
            div((e + e / (e + T::one())) / two::<T>(), sh)
        };
        return Some(if u < T::zero() { -r } else { r });
    }
    if w == T::zero() && v == v.floor() {
        // (-1)^v (v + 1)
        return Some(cospi(v) * u + T::zero());
    }
    let sn = two::<T>() * sqrt(z) * sqrt(w);
    if z <= w {
        return Some((u * angle(z, w)).sin() / sn);
    }
    let s = u * angle(w, z);
    Some(div(sinpi(u) * s.cos() - cospi(u) * s.sin(), sn))
}
