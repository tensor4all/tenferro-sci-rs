//! Second evaluation of the Mathieu functions, which checks the kernels of
//! `xsf::mathieu` and replaces their result where it is wrong.
//!
//! [`make_matrix`] and [`sum_fourier_series`] are ported from xsf (scipy/xsf at
//! `31177fd9a458539cf05c04d215341245d0245e53`) `include/xsf/mathieu.h`
//! (BSD-3-Clause, `LICENSE-BSD-3-Clause-xsf`), which follows Stuart Brorson's
//! code (<https://github.com/scipy/xsf/pull/99>). xsf leaves the eigenpair to its
//! callers. Everything else here is written from DLMF and ports no code:
//!
//! - the characteristic value is that of `few_special_functions::mathieu`
//!   (Sturm bisection), or the expansion DLMF 28.8.1 for very large `|q|`;
//! - the coefficients come from the twisted factorization of the tridiagonal
//!   matrix `T - a`. Each is a product of pivots, so that coefficients far from
//!   the largest one keep their relative accuracy, which the second kind needs;
//! - the modified functions are the series DLMF 28.24.2-5 with `s` at the
//!   largest coefficient. Zhang and Jin take `s = 0`, where the terms cancel
//!   as soon as `A_0` is small. For `x < 0`, where the series of the second kind
//!   cancels for every `s`, parity and the value at 0 give the result.

use few_special_functions::mathieu::{MathieuFunction, Parity};

use crate::xsf::cospi;
use crate::xsf::j0::{j0, y0};
use crate::xsf::j1::{j1, y1};
use crate::xsf::mathieu::{cvql, Kind, Radial};
use crate::xsf::sinpi;

/// From this `q` on, orders that are small against `sqrt(q)` use DLMF 28.8.1.
const EXPANSION_Q: f64 = 1.0e8;

/// Largest `q` for which the matrix (`4 sqrt(q)` rows) is used.
const MAX_MATRIX_Q: f64 = 1.0e10;

impl Kind {
    /// Wavenumber of the first coefficient.
    fn first(self) -> usize {
        match self {
            Kind::CeEven => 0,
            Kind::CeOdd | Kind::SeOdd => 1,
            Kind::SeEven => 2,
        }
    }

    /// Position of order `m` among the eigenvalues.
    fn index(self, m: i32) -> usize {
        (m as usize - self.first()) / 2
    }

    fn is_even(self) -> bool {
        matches!(self, Kind::CeEven | Kind::CeOdd)
    }
}

/// Diagonal and off-diagonal of the recurrence matrix (`make_matrix` of xsf).
fn make_matrix(kd: Kind, q: f64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d: Vec<f64> = (0..n)
        .map(|j| {
            let root = (2 * j + kd.first()) as f64;
            root * root
        })
        .collect();
    match kd {
        Kind::CeOdd => d[0] = 1.0 + q,
        Kind::SeOdd => d[0] = 1.0 - q,
        _ => {}
    }
    let mut e = vec![q; n - 1];
    if kd == Kind::CeEven {
        e[0] = core::f64::consts::SQRT_2 * q;
    }
    (d, e)
}

/// Sum of the Fourier series and of its derivative at `v` degrees
/// (`sum_fourier_series` of xsf with `AngleUnitPolicy::Degrees`).
fn sum_fourier_series(kd: Kind, x: &[f64], v: f64) -> (f64, f64) {
    let (mut plus, mut minus, mut d_plus, mut d_minus) = (0.0, 0.0, 0.0, 0.0);
    for (k, &c) in x.iter().enumerate().rev() {
        let r = (2 * k + kd.first()) as f64;
        let phi = r * v / 180.0;
        let (tt, td) = if kd.is_even() {
            (c * cospi(phi), -r * c * sinpi(phi))
        } else {
            (c * sinpi(phi), r * c * cospi(phi))
        };
        if tt < 0.0 {
            minus += tt;
        } else {
            plus += tt;
        }
        if td < 0.0 {
            d_minus += td;
        } else {
            d_plus += td;
        }
    }
    (plus + minus, d_plus + d_minus)
}

/// Characteristic value for `q >= 0`; NaN if `q > 1e10` and `m` is not small
/// against `sqrt(q)`.
pub(crate) fn characteristic_value(kd: Kind, m: i32, q: f64) -> f64 {
    if q > EXPANSION_Q && f64::from(2 * m + 1) <= 0.1 * q.sqrt() {
        // The first omitted term of DLMF 28.8.1 is below 1e-14 q here.
        return cvql(kd, m, q);
    }
    if q > MAX_MATRIX_Q {
        return f64::NAN;
    }
    let parity = if kd.is_even() {
        Parity::Even
    } else {
        Parity::Odd
    };
    MathieuFunction::new(parity, m as u32, q).map_or(f64::NAN, |f| f.characteristic_value())
}

/// Fourier coefficients normalized as in DLMF 28.2.30, positive first one.
struct Coefficients {
    c: Vec<f64>,
    /// Position of the largest coefficient.
    largest: usize,
}

fn coefficients(kd: Kind, m: i32, q: f64) -> Coefficients {
    let index = kd.index(m);
    let n = index + 30 + (4.0 * q.sqrt()).ceil() as usize;
    let mut c = vec![0.0; n];
    if q == 0.0 {
        c[index] = if m == 0 {
            core::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        return Coefficients { c, largest: index };
    }

    let a = characteristic_value(kd, m, q);
    let (d, e) = make_matrix(kd, q, n);
    let nonzero = |p: f64| {
        if p == 0.0 {
            f64::EPSILON * f64::EPSILON * q
        } else {
            p
        }
    };
    // Pivots of T - a from the top and from the bottom.
    let mut up = vec![0.0; n];
    let mut down = vec![0.0; n];
    for j in 0..n {
        let t = if j > 0 {
            e[j - 1] / up[j - 1] * e[j - 1]
        } else {
            0.0
        };
        up[j] = nonzero(d[j] - a - t);
    }
    for j in (0..n).rev() {
        let t = if j + 1 < n {
            e[j] / down[j + 1] * e[j]
        } else {
            0.0
        };
        down[j] = nonzero(d[j] - a - t);
    }
    let twist = |j: usize| (up[j] + down[j] - (d[j] - a)).abs();
    let k = (0..n)
        .min_by(|&i, &j| twist(i).total_cmp(&twist(j)))
        .unwrap_or(index);
    c[k] = 1.0;
    // c[0] may underflow: its sign is followed separately.
    let mut negative = false;
    for j in (0..k).rev() {
        let ratio = -e[j] / up[j];
        negative ^= ratio < 0.0;
        c[j] = ratio * c[j + 1];
    }
    for j in k + 1..n {
        c[j] = -e[j - 1] / down[j] * c[j - 1];
    }
    let norm = c.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scale = if negative { -1.0 / norm } else { 1.0 / norm };
    c.iter_mut().for_each(|v| *v *= scale);
    if kd == Kind::CeEven {
        c[0] *= core::f64::consts::FRAC_1_SQRT_2;
    }
    let largest = (0..n)
        .max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs()))
        .unwrap_or(index);
    Coefficients { c, largest }
}

/// `ce_m` or `se_m` and the derivative in radians at `x` degrees, `q >= 0`.
pub(crate) fn angular(kd: Kind, m: i32, q: f64, x: f64) -> (f64, f64) {
    sum_fourier_series(kd, &coefficients(kd, m, q).c, x % 360.0)
}

/// `J_0(x), ..., J_n(x)`, `x >= 0`.
fn bessel_j(n: usize, x: f64) -> Vec<f64> {
    let mut f = vec![0.0; n + 1];
    if x < 1.0e-150 {
        // J_2 and above underflow; the quotients below would overflow.
        f[0] = 1.0;
        f[1] = 0.5 * x;
        return f;
    }
    if x > n as f64 {
        f[0] = j0(x);
        f[1] = j1(x);
        for k in 2..=n {
            f[k] = 2.0 * (k as f64 - 1.0) / x * f[k - 1] - f[k - 2];
        }
        return f;
    }
    // Miller's recurrence, normalized by J_0 + 2 J_2 + 2 J_4 + ... = 1.
    let top = (n + 40) / 2 * 2;
    let (mut above, mut here, mut sum) = (0.0_f64, 1.0e-200_f64, 0.0_f64);
    for k in (0..=top).rev() {
        if k <= n {
            f[k] = here;
        }
        if k % 2 == 0 {
            sum += if k == 0 { here } else { 2.0 * here };
        }
        if k > 0 {
            (above, here) = (here, 2.0 * k as f64 / x * here - above);
            if here.abs() > 1.0e100 {
                // The scale stays above 1, so that no representable J_k underflows.
                const DOWN: f64 = 1.0e-100;
                above *= DOWN;
                here *= DOWN;
                sum *= DOWN;
                f.iter_mut().skip(k).for_each(|v| *v *= DOWN);
            }
        }
    }
    f.iter_mut().for_each(|v| *v /= sum);
    f
}

/// Scale of [`bessel_y`], `2^-600`: the terms of a series can exceed `f64` where
/// their sum does not.
const Y_SCALE: f64 = f64::from_bits((1023 - 600) << 52);

/// `Y_SCALE` times `Y_0(x), ..., Y_n(x)`, `x > 0`.
fn bessel_y(n: usize, x: f64) -> Vec<f64> {
    let mut f = vec![0.0; n + 1];
    f[0] = y0(x) * Y_SCALE;
    f[1] = y1(x) * Y_SCALE;
    for k in 2..=n {
        f[k] = 2.0 * (k as f64 - 1.0) / x * f[k - 1] - f[k - 2];
        if f[k].is_infinite() {
            f[k..].fill(f64::NEG_INFINITY);
            break;
        }
    }
    f
}

/// A table of `C_k` extended to negative `k` by `C_-k = (-1)^k C_k`.
struct Cylinder(Vec<f64>);

impl Cylinder {
    fn at(&self, k: isize) -> f64 {
        let v = self.0[k.unsigned_abs()];
        if k < 0 && k % 2 != 0 {
            -v
        } else {
            v
        }
    }

    fn derivative(&self, k: isize) -> f64 {
        0.5 * (self.at(k - 1) - self.at(k + 1))
    }
}

/// DLMF 28.24.2-5 with `s` at the largest coefficient, for `x >= 0`, `q > 0`.
fn radial_series(kd: Kind, kc: Radial, m: i32, q: f64, f: &Coefficients, x: f64) -> (f64, f64) {
    let (c, s) = (&f.c, f.largest);
    let root = q.sqrt();
    let (u1, u2) = (root * (-x).exp(), root * x.exp());
    if !u2.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    // C_(l+s+shift) is the larger order.
    let shift = kd.first();
    let n = c.len() + s + shift + 1;
    let first = Cylinder(bessel_j(n, u1));
    let second = Cylinder(match kc {
        Radial::First => bessel_j(n, u2),
        Radial::Second => bessel_y(n, u2),
    });
    let sign = if kd.is_even() { 1.0 } else { -1.0 };
    let term = |l: usize| {
        let low = l as isize - s as isize;
        let high = (l + s + shift) as isize;
        let w = if l.is_multiple_of(2) { c[l] } else { -c[l] } / c[s];
        let value = first.at(low) * second.at(high) + sign * first.at(high) * second.at(low);
        let outer = first.at(low) * second.derivative(high)
            + sign * first.at(high) * second.derivative(low);
        let inner = first.derivative(low) * second.at(high)
            + sign * first.derivative(high) * second.at(low);
        (w * value, w * (u2 * outer - u1 * inner))
    };
    let mut scale = if kd.index(m).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    if kd == Kind::CeEven && s == 0 {
        scale = 0.5;
    }
    // Outwards from s, until the terms no longer count.
    let (mut value, mut slope) = term(s);
    let mut overflow = !value.is_finite() || !slope.is_finite();
    let mut add = |range: &mut dyn Iterator<Item = usize>| {
        let mut small = 0;
        for l in range {
            let (v, d) = term(l);
            if !v.is_finite() || !d.is_finite() {
                overflow = true;
                break;
            }
            value += v;
            slope += d;
            let done = v.abs() <= 1e-18 * value.abs() && d.abs() <= 1e-18 * slope.abs();
            small = if done { small + 1 } else { 0 };
            if small == 3 {
                break;
            }
        }
    };
    add(&mut (s + 1..c.len()));
    add(&mut (0..s).rev());
    if overflow {
        // Only Y can overflow, and only where x is so small that the second kind is
        // still monotonic, negative and rising like Y_m.
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    if kc == Radial::Second {
        scale /= Y_SCALE;
    }
    (scale * value, scale * slope)
}

/// `Mc_m^(1,2)` or `Ms_m^(1,2)` and the derivative for `q > 0`.
pub(crate) fn radial(kd: Kind, kc: Radial, m: i32, q: f64, x: f64) -> (f64, f64) {
    let f = coefficients(kd, m, q);
    let at = |kc, x| radial_series(kd, kc, m, q, &f, x);
    if x >= 0.0 {
        return at(kc, x);
    }
    let parity = if kd.is_even() { 1.0 } else { -1.0 };
    let (v1, d1) = at(Radial::First, -x);
    if kc == Radial::First {
        return (parity * v1, -parity * d1);
    }
    // The second kind is c times the first kind plus a solution of the other
    // parity: Mc(2)(0) = c Mc(1)(0), and Ms(2)'(0) = c Ms(1)'(0).
    let (o1, o2) = (at(Radial::First, 0.0), at(Radial::Second, 0.0));
    let (o1, o2) = if kd.is_even() {
        (o1.0, o2.0)
    } else {
        (o1.1, o2.1)
    };
    let (v2, d2) = at(Radial::Second, -x);
    let combine = |first: f64, second: f64| {
        // c = o2 / o1 alone can overflow. Where o1 underflows, c times the first kind does.
        let t = if o1 == 0.0 {
            o2 * if first < 0.0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        } else {
            2.0 * o2 * (first / o1)
        };
        // c times the first kind dominates where it overflows.
        if t.is_finite() {
            t - second
        } else {
            t
        }
    };
    (parity * combine(v1, v2), -parity * combine(d1, d2))
}

#[cfg(test)]
mod tests;
