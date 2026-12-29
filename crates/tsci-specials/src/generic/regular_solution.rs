//! The hypergeometric functions `2F1(a, b; c; z)` for real `z < 1` and `1F1(a; c; x)` for
//! real `x` at parameters where their power series cancel, precision-adaptive.
//!
//! Written from the differential equations DLMF 15.10.1 and 13.2.1; no code was translated.
//! Both functions are the solution of a second-order equation that is regular at the origin.
//! The power series at the origin loses `exp(2 sqrt(abs(a b) z))` for a large negative `a`
//! (the degree of an orthogonal polynomial), so it is summed only up to a point where it does
//! not cancel. From there the value and the derivative are carried to the argument by Taylor
//! expansions of the solution about intermediate points (analytic continuation), each over a
//! step short enough that its own series does not cancel.
//!
//! This direction is the stable one: away from the origin the regular solution does not decay
//! relative to the other solution (`z^(1-c)` at the origin). It oscillates with it, or it
//! grows. (For `c < 0` it does decay up to about `abs(a b) z = c^2 / 4`, so there the series is
//! summed up to a point that grows with `abs(c)`.) No connection formula is used, so parameters
//! for which such a formula has poles (`c - a - b` next to an integer) need no special treatment.
//!
//! The work is proportional to the number of oscillations, that is to the degree. Beyond
//! [`MAX_STEPS`] steps the result is NaN rather than an unbounded computation.

use super::elementary::exprel;
use super::orthogonal::Sc;
use super::orthogonal_real::{exp_scaled, product};
use crate::real::{k, Real};

/// Longest path, in Taylor steps. One step covers a phase of about 2, so the largest degree is
/// about a million.
const MAX_STEPS: u32 = 1 << 20;

/// Longest single series; never reached for the step sizes chosen here.
const MAX_TERMS: u32 = 2000;

/// The largest step as a fraction of the distance to the nearest singular point.
const RADIUS: f64 = 1.0 / 3.0;

/// The largest phase (or exponent) that one Taylor step covers.
const PHASE: f64 = 2.0;

/// Whether a path over the total phase `phase` (the integral of `sqrt(abs(q))`) is certain to need
/// more than [`MAX_STEPS`] steps, so that the caller need not walk it. A step covers at most
/// `PHASE` at its first point, and at most `sqrt(3/2)` times that over its length.
fn too_long(phase: f64) -> bool {
    phase > 1.25 * PHASE * f64::from(MAX_STEPS)
}

/// `x` rounded to 30 significant bits, so that sums and differences of path points are exact.
fn short(x: f64) -> f64 {
    let s = x * f64::from(1 << 23);
    // Veltkamp splitting: keeps the upper 53 - 23 bits.
    let hi = s - (s - x);
    if hi.is_finite() {
        hi
    } else {
        x
    }
}

/// Value and derivative of the solution at a path point, with the common factor `2^e`.
struct State<T> {
    y: T,
    d: T,
    e: i64,
}

/// Whether the terms `t` of the value `y` and `u` of the scaled derivative `d` are below the
/// rounding error of both sums. The derivative counts on its own: next to degree 0 it is tiny
/// against the value, but it is what grows towards the other singular point. (Next to a zero of
/// one of the sums the square of `eps` ends the series.)
fn negligible<T: Real>(t: T, u: T, y: T, d: T, eps: f64) -> bool {
    let [t, u, y, d] = [t, u, y, d].map(|v| v.abs().approx_f64());
    let floor = eps * eps * y.max(d);
    t <= (eps * y).max(floor) && u <= (eps * d).max(floor)
}

impl<T: Real> State<T> {
    fn renorm(&mut self) {
        let big = self.y.abs().max(self.d.abs()).approx_f64();
        if big.is_finite() && big != 0.0 && !(2.0_f64.powi(-200)..=2.0_f64.powi(200)).contains(&big)
        {
            let ex = big.log2().floor() as i32;
            self.y = super::ldexp(self.y, -ex);
            self.d = super::ldexp(self.d, -ex);
            self.e += i64::from(ex);
        }
    }

    /// Advance by `h`, for a solution whose Taylor coefficients `f_j` about the current point
    /// satisfy `lead (j + 1)(j + 2) f_(j+2) = (j + 1)(p0 + p1 j) f_(j+1) + q(j) f_j`.
    fn step(&mut self, h: T, lead: T, p0: T, p1: T, q: impl Fn(T) -> T) {
        let eps = T::epsilon().approx_f64() / 4.0;
        let one = T::one();
        // g_j = f_j h^j
        let hl = h / lead;
        let h2l = h * hl;
        let (mut g0, mut g1) = (self.y, self.d * h);
        let mut y = g0 + g1;
        let mut dh = g1; // h y'
        let mut j = T::zero();
        let mut small = 0;
        for _ in 0..MAX_TERMS {
            let j1 = j + one;
            let j2 = j1 + one;
            let g2 = (j1 * (p0 + p1 * j) * hl * g1 + q(j) * h2l * g0) / (j1 * j2);
            y = y + g2;
            let t = j2 * g2;
            dh = dh + t;
            if negligible(g2, t, y, dh, eps) {
                small += 1;
                if small == 2 {
                    break;
                }
            } else {
                small = 0;
            }
            g0 = g1;
            g1 = g2;
            j = j1;
        }
        self.y = y;
        self.d = dh / h;
        self.renorm();
    }
}

/// The power series of `2F1(a, b; c; z)` (`gauss`) or `1F1(a; c; z)` at the origin, and its
/// derivative.
fn origin_series<T: Real>(gauss: Option<T>, a: T, c: T, z: T) -> State<T> {
    let eps = T::epsilon().approx_f64() / 4.0;
    let one = T::one();
    let (mut t, mut y, mut zd, mut j) = (one, one, T::zero(), T::zero());
    let mut small = 0;
    for _ in 0..MAX_TERMS {
        let j1 = j + one;
        let num = match gauss {
            Some(b) => (a + j) * (b + j),
            None => a + j,
        };
        if num == T::zero() {
            // The polynomial has ended, possibly before `c + j` vanishes.
            break;
        }
        t = t * (num / ((c + j) * j1)) * z;
        y = y + t;
        let u = j1 * t;
        zd = zd + u;
        if negligible(t, u, y, zd, eps) && (c + j).approx_f64() > 0.0 {
            small += 1;
            if small == 2 {
                break;
            }
        } else {
            small = 0;
        }
        j = j1;
    }
    let mut s = State { y, d: zd / z, e: 0 };
    s.renorm();
    s
}

/// `2F1(a, b; c; z)` for `0 < z < 1` with `w = 1 - z` given separately (exact next to `z = 1`),
/// as a scaled value. `c` must not be zero or a negative integer, unless the series ends
/// before it divides by zero. NaN beyond [`MAX_STEPS`].
pub(crate) fn hyp2f1_unit<T: Real>(a: T, b: T, c: T, z: T, w: T) -> Sc<T> {
    hyp2f1_unit_scaled(a, b, c, z, Sc { m: w, e: 0 })
}

/// [`hyp2f1_unit`] for a `w` that need not be a normal number.
pub(crate) fn hyp2f1_unit_scaled<T: Real>(a: T, b: T, c: T, z: T, w: Sc<T>) -> Sc<T> {
    if z == T::zero() {
        // Rounded from less than the smallest number.
        return Sc { m: T::one(), e: 0 };
    }
    // Up to `near = 2^-e` from `z = 1` the solution is `A + B w^(c-a-b)`: the relative corrections
    // are of the order `(abs(a) + abs(b) + abs(c))^2 w`.
    let size = (a.abs() + b.abs() + c.abs()).approx_f64() + 1.0;
    let e = (16.0 * size * size / T::epsilon().approx_f64())
        .log2()
        .ceil();
    let near = (-e).exp2();
    // `w^2` has to stay in the range of the type.
    if e.is_nan() || e >= 400.0 || w.value().approx_f64() >= near {
        let s = unit_interval(a, b, c, z, w.value());
        return Sc { m: s.y, e: s.e };
    }
    if w.m <= T::zero() {
        return Sc { m: T::nan(), e: 0 };
    }
    // With `d = c - a - b`, `r = max(0, -d)`, `s = abs(d)` and `t = ln(near / w)` it is
    // `e^(r t) (f + (near f' - r f) (1 - e^(-s t)) / s)`, from the values at `w = near`.
    let nt = k::<T>(near);
    let f = unit_interval(a, b, c, T::one() - nt, nt);
    let t = -super::ln(super::ldexp(w.m, (w.e + e as i64) as i32));
    let d = c - a - b;
    let (r, s) = ((-d).max(T::zero()), d.abs());
    // `(1 - e^(-s t)) / s`, also for a tiny or zero `s`
    let fade = t * exprel(-s * t);
    let m = f.y + (nt * f.d - r * f.y) * fade;
    product(exp_scaled(r * t), Sc { m, e: f.e })
}

/// The solution of [`hyp2f1_unit`] and its derivative.
fn unit_interval<T: Real>(a: T, b: T, c: T, z: T, w: T) -> State<T> {
    let nan = State {
        y: T::nan(),
        d: T::nan(),
        e: 0,
    };
    let (zt, wt) = (z.approx_f64(), w.approx_f64());
    let ab = a * b;
    let (abf, cf) = (ab.approx_f64(), c.approx_f64());
    let sum1 = a + b + T::one();
    let s1f = sum1.approx_f64();
    if !(abf.is_finite() && cf.is_finite() && s1f.is_finite() && zt > 0.0 && wt > 0.0) {
        return nan;
    }

    // The series at the origin cancels by at most a few bits up to here.
    let z1 = (2.0 * (1.0 + cf.abs()) / abf.abs()).min(0.3);
    if zt <= z1 {
        return origin_series(Some(b), a, c, z);
    }
    if too_long(2.0 * abf.abs().sqrt() * (zt.sqrt().asin() - z1.sqrt().asin())) {
        return nan;
    }
    let mut zc = short(z1);
    let mut wc = 1.0 - zc;
    let mut s = origin_series(Some(b), a, c, k::<T>(zc));

    for _ in 0..MAX_STEPS {
        let zw = zc * wc;
        let p = (cf - s1f * zc).abs() / zw;
        let q = (abf.abs() / zw).sqrt();
        let h = (RADIUS * zc.min(wc)).min(PHASE / p.max(q));
        // The next path point, exact as a distance from the nearer end.
        let last = if zt <= 0.5 {
            zc + h >= zt
        } else {
            wc - h <= wt
        };
        let (zn, wn, step);
        if last {
            (zn, wn) = (zt, wt);
            step = if zt <= 0.5 {
                z - k::<T>(zc)
            } else {
                k::<T>(wc) - w
            };
        } else if zc + h < 0.5 {
            zn = short(zc + h);
            wn = 1.0 - zn;
            step = k::<T>(zn) - k::<T>(zc);
        } else {
            wn = short(wc - h);
            zn = 1.0 - wn;
            step = k::<T>(wc) - k::<T>(wn);
        }
        if step == T::zero() {
            return s;
        }
        // The smaller of the two is the short one; `1 - x` of it may need more than an `f64`.
        let (zk, wk) = if zc < 0.5 {
            (k::<T>(zc), T::one() - k::<T>(zc))
        } else {
            (T::one() - k::<T>(wc), k::<T>(wc))
        };
        s.step(step, zk * wk, sum1 * zk - c, zk - wk, |j| (a + j) * (b + j));
        if last {
            return s;
        }
        if wn == wc {
            return nan;
        }
        (zc, wc) = (zn, wn);
    }
    nan
}

/// `2F1(a, b; c; -y)` for `y > 0` as a scaled value. `c` must not be zero or a negative
/// integer. NaN beyond [`MAX_STEPS`].
pub(crate) fn hyp2f1_negative<T: Real>(a: T, b: T, c: T, y: T) -> Sc<T> {
    // From `far = 2^e` on the solution is `A y^(-a) + B y^(-b)`: the relative corrections are of the
    // order `(abs(a) + abs(b) + abs(c))^2 / y`.
    let size = (a.abs() + b.abs() + c.abs()).approx_f64() + 1.0;
    let e = (16.0 * size * size / T::epsilon().approx_f64())
        .log2()
        .ceil();
    // `y^2` has to stay in the range of the type.
    if e.is_nan() || e >= 400.0 || y.approx_f64() <= e.exp2() {
        if y.approx_f64() > 2.0_f64.powi(400) {
            return Sc { m: T::nan(), e: 0 };
        }
        let s = negative_axis(a, b, c, y);
        return Sc { m: s.y, e: s.e };
    }
    // With `r = max(-a, -b)`, `s = abs(a - b)` and `t = ln(y / far)` it is
    // `e^(r t) (f + (y f' - r f) (1 - e^(-s t)) / s)`, from the values at `far`.
    let far = k::<T>(e.exp2());
    let f = negative_axis(a, b, c, far);
    let t = super::ldexp(y, -(e as i32)).ln();
    let (r, s) = ((-a).max(-b), (a - b).abs());
    // `(1 - e^(-s t)) / s`, also for a tiny or zero `s`
    let fade = t * exprel(-s * t);
    let m = f.y - (far * f.d + r * f.y) * fade;
    product(exp_scaled(r * t), Sc { m, e: f.e })
}

/// The state of `2F1(a, b; c; z)` at `z = -y`, `0 < y <= 2^400`.
fn negative_axis<T: Real>(a: T, b: T, c: T, y: T) -> State<T> {
    let nan = State {
        y: T::nan(),
        d: T::nan(),
        e: 0,
    };
    let one = T::one();
    let yt = y.approx_f64();
    let sum1 = a + b + one;
    let (abf, cf, s1f) = ((a * b).approx_f64(), c.approx_f64(), sum1.approx_f64());
    if !(abf.is_finite() && cf.is_finite() && s1f.is_finite() && yt > 0.0) {
        return nan;
    }
    let y1 = (2.0 * (1.0 + cf.abs()) / abf.abs()).min(0.3);
    if yt <= y1 {
        return origin_series(Some(b), a, c, -y);
    }
    if too_long(2.0 * abf.abs().sqrt() * (yt.sqrt().asinh() - y1.sqrt().asinh())) {
        return nan;
    }
    let mut yc = short(y1);
    let mut s = origin_series(Some(b), a, c, -k::<T>(yc));
    for _ in 0..MAX_STEPS {
        let lead = yc * (1.0 + yc);
        let p = (cf + s1f * yc).abs() / lead;
        let q = (abf.abs() / lead).sqrt();
        let h = (RADIUS * yc).min(PHASE / p.max(q));
        let last = yc + h >= yt;
        let yn = short(yc + h);
        if !last && yn == yc {
            return nan;
        }
        let yk = k::<T>(yc);
        let step = if last { y - yk } else { k::<T>(yn) - yk };
        if step == T::zero() {
            return s;
        }
        s.step(
            -step,
            -yk * (one + yk),
            -sum1 * yk - c,
            -one - two(yk),
            |j| (a + j) * (b + j),
        );
        if last {
            return s;
        }
        yc = yn;
    }
    nan
}

fn two<T: Real>(x: T) -> T {
    x + x
}

/// `1F1(a; c; x)` for `x > 0` as a scaled value. `c` must not be zero or a negative integer.
/// NaN beyond [`MAX_STEPS`]. Where the function only grows and has passed `2^stop`, some such
/// value is returned: the caller's result overflows.
pub(crate) fn hyp1f1_positive<T: Real>(a: T, c: T, x: T, stop: i64) -> Sc<T> {
    let nan = Sc { m: T::nan(), e: 0 };
    let (af, cf, xt) = (a.approx_f64(), c.approx_f64(), x.approx_f64());
    if !(af.is_finite() && cf.is_finite() && xt.is_finite() && xt > 0.0) {
        return nan;
    }
    let x1 = (2.0 * (1.0 + cf.max(0.0)) / af.abs()).min(1.0 + cf.max(0.0));
    if xt <= x1 {
        let s = origin_series(None, a, c, x);
        return Sc { m: s.y, e: s.e };
    }
    // The solution grows monotonically beyond this point, the last turning point.
    let turning = 4.0 * af.abs() + 2.0 * cf.abs() + 2.0;
    if too_long(2.0 * af.abs().sqrt() * (xt.min(turning).sqrt() - x1.sqrt())) {
        return nan;
    }
    let mut xc = short(x1);
    let mut s = origin_series(None, a, c, k::<T>(xc));
    for _ in 0..MAX_STEPS {
        if s.e > stop && xc > turning {
            return Sc { m: s.y, e: s.e };
        }
        let p = (cf - xc).abs() / xc;
        let q = (af.abs() / xc).sqrt();
        let h = (RADIUS * xc).min(PHASE / p.max(q));
        let last = xc + h >= xt;
        let xn = short(xc + h);
        if !last && xn == xc {
            return nan;
        }
        let xk = k::<T>(xc);
        let step = if last { x - xk } else { k::<T>(xn) - xk };
        if step == T::zero() {
            return Sc { m: s.y, e: s.e };
        }
        s.step(step, xk, xk - c, -T::one(), |j| a + j);
        if last {
            return Sc { m: s.y, e: s.e };
        }
        xc = xn;
    }
    nan
}

/// `1F1(a; c; -y)` for `y > 0` and `c > 0` as a scaled value. NaN beyond [`MAX_STEPS`]. The other
/// solutions decay like `e^(-y)` relative to this one, so nothing is lost for a large `y`.
pub(crate) fn hyp1f1_negative<T: Real>(a: T, c: T, y: T) -> Sc<T> {
    let nan = Sc { m: T::nan(), e: 0 };
    let (af, cf, yt) = (a.approx_f64(), c.approx_f64(), y.approx_f64());
    // A step is at most `PHASE` long.
    if !(af.is_finite() && cf.is_finite() && yt > 0.0) || yt > PHASE * f64::from(MAX_STEPS) {
        return nan;
    }
    let y1 = (2.0 * (1.0 + cf) / af.abs()).min(1.0 + cf);
    if yt <= y1 {
        let s = origin_series(None, a, c, -y);
        return Sc { m: s.y, e: s.e };
    }
    if too_long(2.0 * af.abs().sqrt() * (yt.sqrt() - y1.sqrt())) {
        return nan;
    }
    let mut yc = short(y1);
    let mut s = origin_series(None, a, c, -k::<T>(yc));
    for _ in 0..MAX_STEPS {
        let p = (cf + yc) / yc;
        let q = (af.abs() / yc).sqrt();
        let h = (RADIUS * yc).min(PHASE / p.max(q));
        let last = yc + h >= yt;
        let yn = short(yc + h);
        if !last && yn == yc {
            return nan;
        }
        let yk = k::<T>(yc);
        let step = if last { y - yk } else { k::<T>(yn) - yk };
        if step == T::zero() {
            return Sc { m: s.y, e: s.e };
        }
        s.step(-step, -yk, -yk - c, -T::one(), |j| a + j);
        if last {
            return Sc { m: s.y, e: s.e };
        }
        yc = yn;
    }
    nan
}
