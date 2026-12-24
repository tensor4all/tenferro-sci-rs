//! Real-order cylindrical J, independently implemented from DLMF 10.2.2,
//! 10.8, 10.6.1, 10.17 and 10.19-20. Real wrapper conventions follow xsf
//! cpu/bessel.h at 31177fd9a458539cf05c04d215341245d0245e53 (BSD-3-Clause-xsf).
use super::elementary::{cospi, sinpi};
use super::{add, div, div_tiny, ldexp, ln, mul, sqrt};
use crate::real::{c, k, Real};
mod binary64;
pub(crate) mod second_kind;
// INVARIANT: independently generated two-word coefficients retain their digits.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
mod tables;

pub(super) fn exp<T: Real>(x: T) -> T {
    if x < k(-1500.) {
        T::zero()
    } else if x < k(-600.) {
        let e = (x / k(2.)).exp();
        mul(e, e)
    } else {
        x.exp()
    }
}
pub(super) fn gamma_parts<T: Real>(mu: T) -> (T, T) {
    let z = mu * mu;
    let mut even = T::zero();
    let mut odd = T::zero();
    for i in (0..=40).rev() {
        even = even * z + c::<T>(tables::RGAMMA[2 * i]);
    }
    for i in (0..40).rev() {
        odd = odd * z + c::<T>(tables::RGAMMA[2 * i + 1]);
    }
    (even, odd)
}
pub(super) fn sinc<T: Real>(z: T) -> T {
    let zz = -z * z;
    let mut t = T::one();
    let mut s = t;
    for j in 1..40 {
        t = t * zz / k::<T>((2 * j * (2 * j + 1)) as f64);
        s = s + t;
        if t.abs() < T::epsilon() * s.abs() {
            break;
        }
    }
    s
}
pub(super) fn sinhc<T: Real>(z: T) -> T {
    if z.abs() > k(0.5) {
        return div(z.sinh(), z);
    }
    let zz = z * z;
    let mut t = T::one();
    let mut s = t;
    for j in 1..40 {
        t = t * zz / k::<T>((2 * j * (2 * j + 1)) as f64);
        s = s + t;
        if t.abs() < T::epsilon() * s.abs() {
            break;
        }
    }
    s
}
fn y_initial<T: Real>(mu: T, l: T) -> T {
    if mu < T::zero() {
        let a = -mu;
        let (e, o) = gamma_parts(a);
        return cospi(a) * y_initial(a, l) + sinpi(a) * exp(a * l) * (e + a * o);
    }
    let (e, o) = gamma_parts(mu);
    let w = mu * l;
    let d = div(T::one(), T::PI() * sinc(T::PI() * mu));
    k::<T>(2.) * d * (l * sinhc(w) * e + w.cosh() * o)
        - (T::FRAC_PI_2() * mu).tan() * exp(w) * (e + mu * o)
}
/// `J_{v+shift}(x)` for an integer `shift`, a term of the derivative sum.
///
/// Next to a negative integer `J` is very sensitive to the order, and `v +
/// shift` can round: `1e-17 - 1` is `-1`, and `J_{-1}` differs from
/// `J_{-1+1e-17}` in the first digit at `x = 1e-8`. In that case (a negative
/// order, `v` within `1/256` of an integer, an inexact sum) the reflection
/// DLMF 10.4.7 is evaluated with `cos πv` and `sin πv` of the unrounded `v`;
/// the positive-order `J` and `Y` in it are insensitive to the rounding.
/// Everywhere else this is `jv(v + shift, x)`.
pub(crate) fn jv_shifted<T: Real>(v: T, shift: i32, x: T) -> T {
    let m = k::<T>(f64::from(shift));
    let order = v + m;
    let near_integer = v != v.floor() && (v - v.round()).abs() < k(1. / 256.);
    if !near_integer || order >= T::zero() || order - m == v || !x.is_finite() {
        return jv(order, x);
    }
    if x < T::zero() {
        return T::nan();
    }
    let parity = if shift % 2 == 0 { T::one() } else { -T::one() };
    let cos = parity * cospi(v);
    let sin = -parity * sinpi(v);
    if x == T::zero() {
        return T::infinity().copysign(sin);
    }
    let a = -order;
    let (_, sin_y) = positive(a, x, true, sin);
    add(cos * jv(a, x), -sin_y)
}
fn small_j<T: Real>(v: T, x: T) -> T {
    if v == T::one() && x < k(1e-100) {
        return x / k(2.);
    }
    let l = ln(x) - T::LN_2();
    let n = v.round().approx_f64() as usize;
    let mu = v - k::<T>(n as f64);
    let (even, odd) = gamma_parts(mu);
    let mut pref = exp(mu * l) * (even + mu * odd);
    for r in 1..=n {
        // Multiply by x before dividing: dividing a subnormal x first can
        // discard many bits even when the amplified final value is normal.
        pref = div(mul(pref, x), k::<T>(2.) * (mu + k(r as f64)));
        if pref == T::zero() {
            return pref;
        }
    }
    let z = -x * x / k(4.);
    let mut t = T::one();
    let mut s = t;
    for j in 1..400 {
        let jf = k::<T>(j as f64);
        t = t * div(z, jf * (v + jf));
        s = s + t;
        if t.abs() < T::epsilon() * s.abs() {
            break;
        }
    }
    mul(pref, s)
}
/// Fractional-order starting values at x<=2; the Y recurrence is the
/// divided difference of the two defining J series (DLMF 10.8).
fn small_base<T: Real>(mu: T, x: T) -> (T, T, T, T) {
    let l = ln(x) - T::LN_2();
    let (even, odd) = gamma_parts(mu);
    let gp = even + mu * odd;
    let gm = even - mu * odd;
    let z = -x * x / k(4.);
    let mut factor = T::one();
    let mut n = y_initial(mu, l);
    let d = div(T::one(), T::PI() * sinc(T::PI() * mu));
    let mut b = exp(-mu * l) * gm;
    let mut y = n;
    let mut yp = d * b;
    let mut sj = T::one();
    let mut sj1 = T::one();
    let mut tj = T::one();
    let mut tj1 = T::one();
    for j in 1..100 {
        let h = k::<T>(j as f64);
        n = div((h - mu) * n - k::<T>(2.) * d * b, (h - mu) * (h + mu));
        b = div(b, h - mu);
        factor = factor * z / h;
        y = y + factor * n;
        yp = yp + factor * (h * n + d * b);
        tj = tj * div(z, h * (h + mu));
        sj = sj + tj;
        tj1 = tj1 * div(z, h * (h + mu + T::one()));
        sj1 = sj1 + tj1;
        if j > 16 && factor.abs() * (n.abs() + b.abs()) < T::epsilon() * (y.abs() + yp.abs()) {
            break;
        }
    }
    (
        exp(mu * l) * gp * sj,
        exp((mu + T::one()) * l) * div(gp, mu + T::one()) * sj1,
        y,
        -k::<T>(2.) * yp,
    )
}
fn ode<T: Real>(mu: T, t: T, h: T, y: T, d: T) -> (T, T) {
    let mut cm2 = T::zero();
    let mut cm1 = T::zero();
    let mut cn = y;
    let mut cp = d;
    let mut value = y + d * h;
    let mut deriv = d;
    let mut hp = h;
    for n in 0..40 {
        let nf = k::<T>(n as f64);
        let next = -div(
            t * (nf + T::one()) * (k::<T>(2.) * nf + T::one()) * cp
                + (nf * nf + t * t - mu * mu) * cn
                + k::<T>(2.) * t * cm1
                + cm2,
            t * t * (nf + k(2.)) * (nf + T::one()),
        );
        let hm1 = hp;
        hp = hp * h;
        value = value + next * hp;
        deriv = deriv + (nf + k(2.)) * next * hm1;
        cm2 = cm1;
        cm1 = cn;
        cn = cp;
        cp = next;
    }
    (value, deriv)
}
fn hankel<T: Real>(nu: T, x: T) -> (T, T) {
    let phase = super::reduce::reduce_2pi(x) - T::FRAC_PI_2() * nu - T::FRAC_PI_4();
    let (sn, cs) = (phase.sin(), phase.cos());
    let mut p = T::one();
    let mut q = T::zero();
    let mut a = T::one();
    let mut small = 0;
    for j in 1..200 {
        let jf = k::<T>(j as f64);
        let odd = k::<T>((2 * j - 1) as f64);
        a = a * div((k::<T>(4.) * nu * nu - odd * odd) / (k::<T>(8.) * jf), x);
        match j % 4 {
            0 => p = p + a,
            1 => q = q + a,
            2 => p = p - a,
            _ => q = q - a,
        }
        if a.abs() < T::epsilon() * k(0.01) {
            small += 1;
            if small == 4 {
                break;
            }
        } else {
            small = 0;
        }
    }
    let amp = div(sqrt(T::FRAC_2_PI()), sqrt(x));
    (amp * (cs * p - sn * q), amp * (sn * p + cs * q))
}
fn base<T: Real>(mu: T, x: T) -> (T, T, T, T) {
    if x <= k(2.) {
        let (j, j1, y, yx1) = small_base(mu, x);
        return (j, j1, y, div_tiny(yx1, x));
    }
    if x >= k(64.) {
        let (j, y) = hankel(mu, x);
        let (j1, y1) = hankel(mu + T::one(), x);
        return (j, j1, y, y1);
    }
    let (j, j1, y, yx1) = small_base(mu, k(2.));
    let y1 = yx1 / k::<T>(2.);
    let mut jd = mu / k::<T>(2.) * j - j1;
    let mut yd = mu / k::<T>(2.) * y - y1;
    let (mut j, mut y) = (j, y);
    let mut at = k::<T>(2.);
    while at < x {
        let h = (x - at).min(k(0.25));
        (j, jd) = ode(mu, at, h, j, jd);
        (y, yd) = ode(mu, at, h, y, yd);
        at = at + h;
    }
    (j, div(mu * j, x) - jd, y, div(mu * y, x) - yd)
}
fn miller<T: Real>(mu: T, n: usize, x: T, j0: T, j1: T) -> T {
    let mut previous = T::nan();
    let mut stable = 0;
    for extra in [32, 64, 128, 256, 512, 1024, 2048, 4096] {
        let mut cur = T::one();
        let mut next = T::zero();
        let mut target = T::zero();
        let mut target_scale = T::zero();
        for k0 in (1..=n + extra).rev() {
            if k0 == n {
                target = cur;
                target_scale = cur.abs().max(next.abs());
            }
            let prev = div(k::<T>(2.) * (mu + k(k0 as f64)) * cur, x) - next;
            next = cur;
            cur = prev;
            if cur.abs() > k(1e200) {
                cur = ldexp(cur, -500);
                next = ldexp(next, -500);
                target = ldexp(target, -500);
                target_scale = ldexp(target_scale, -500);
            }
        }
        if n == 0 {
            target = cur;
        }
        let (denominator, normalization) = if j0.abs() > j1.abs() {
            (cur, j0)
        } else {
            (next, j1)
        };
        let result = div(target, denominator) * normalization;
        // Compare relative to the requested order, not the starting values:
        // a recessive target can be hundreds of decades smaller. Allow
        // accumulated recurrence roundoff and require two stable depths.
        let recurrence_floor = k::<T>(32. * (n + extra) as f64)
            * T::epsilon()
            * div(target_scale * normalization.abs(), denominator.abs());
        if (result - previous).abs()
            <= k::<T>(32. * (n + extra) as f64) * T::epsilon() * result.abs()
                + recurrence_floor
                + k(2. * f64::from_bits(1))
        {
            stable += 1;
            if stable == 2 {
                return result;
            }
        } else {
            stable = 0;
        }
        previous = result;
    }
    T::nan()
}
fn positive<T: Real>(v: T, x: T, need_y: bool, weight: T) -> (T, T) {
    if v >= k(16384.) {
        return super::bessel::jv_large(v, x, weight);
    }
    if x <= k(2.) && !need_y {
        return (small_j(v, x), T::zero());
    }
    let n = v.round().approx_f64() as usize;
    let mu = v - k::<T>(n as f64);
    let (j0, j1, y0, y1) = if x < T::one() {
        small_base(mu, x)
    } else {
        base(mu, x)
    };
    let j = if x <= k(2.) {
        small_j(v, x)
    } else if n == 0 {
        j0
    } else if x > v + k(16.) {
        let mut a = j0;
        let mut b = j1;
        for j in 1..n {
            let q = div(k::<T>(2.) * (mu + k(j as f64)) * b, x) - a;
            a = b;
            b = q;
        }
        b
    } else {
        miller(mu, n, x, j0, j1)
    };
    if !need_y {
        return (j, T::zero());
    }
    // Normalize the weighted dominant solution before a recurrence can
    // overflow; weighting at the end could lose finite reflected results.
    let wh = weight.approx_f64().abs();
    let we = if wh == 0. {
        0
    } else {
        wh.log2().floor() as i32
    };
    let w = ldexp(weight, -we);
    let mut a = y0 * w;
    let mut b = y1 * w;
    let mut e = we;
    if x < T::one() {
        let xe = x.approx_f64().log2().floor() as i32;
        let xm = ldexp(x, -xe);
        a = ldexp(y0 * w, xe);
        b = div(y1 * w, xm);
        e -= xe;
    }
    if n == 0 {
        return (j, mul(y0, weight));
    }
    for r in 1..n {
        let next = if x < T::one() {
            let xe = x.approx_f64().log2().floor() as i32;
            let xm = ldexp(x, -xe);
            let c = div(k::<T>(2.) * (mu + k(r as f64)) * b, xm) - ldexp(a, xe);
            a = ldexp(b, xe);
            e -= xe;
            c
        } else {
            let c = div(k::<T>(2.) * (mu + k(r as f64)) * b, x) - a;
            a = b;
            c
        };
        b = next;
        let mag = a.abs().max(b.abs()).approx_f64();
        if mag > 0. && mag.is_finite() {
            let re = mag.log2().floor() as i32;
            a = ldexp(a, -re);
            b = ldexp(b, -re);
            e += re;
        }
        if x <= k(2.) && r > 4 && e > 1200 {
            return (j, T::infinity().copysign(b));
        }
    }
    let out = if e > 1100 {
        T::infinity().copysign(b)
    } else if e < -1200 {
        T::zero().copysign(b)
    } else {
        ldexp(b, e)
    };
    (j, out)
}

/// [`binary64::yv`], the two-word `Y_v(x)` in `f64` for large arguments.
pub(crate) fn yv_binary64(v: f64, x: f64) -> f64 {
    binary64::yv(v, x)
}

pub(crate) fn jv<T: Real>(v: T, x: T) -> T {
    if v.is_nan() || x.is_nan() || x.is_infinite() {
        return T::nan();
    }
    if v.is_infinite() {
        return T::zero();
    }
    let integer = v == v.floor();
    if x < T::zero() && !integer {
        return T::nan();
    }
    if x == T::zero() {
        return if v == T::zero() {
            T::one()
        } else if v > T::zero() {
            T::zero()
        } else if integer {
            T::zero().copysign(cospi(v))
        } else {
            T::infinity().copysign(sinpi(-v))
        };
    }
    if matches!(T::STRATEGY, crate::Strategy::F64Kernels) && v.abs() < k(16384.) && x.abs() > k(2.)
    {
        return k(binary64::jv(v.approx_f64(), x.approx_f64()));
    }
    let a = v.abs();
    let s = if v < T::zero() && !integer {
        sinpi(a)
    } else {
        T::zero()
    };
    let (j, sy) = positive(a, x.abs(), s != T::zero(), s);
    if integer && j == T::zero() {
        let odd = cospi(a) < T::zero();
        let negative = odd && ((v < T::zero()) != (x < T::zero()));
        return T::zero().copysign(if negative { k(-1.) } else { T::one() });
    }
    let mut out = if v < T::zero() {
        add(cospi(a) * j, -sy)
    } else {
        j
    };
    if x < T::zero() {
        out = out * cospi(v);
    }
    out
}
