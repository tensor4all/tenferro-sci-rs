//! Shared Taylor propagation for Airy solutions, independently from DLMF 9.2.1.
//! The Bi step is extracted unchanged from the existing integer-order Bessel
//! implementation; Ai uses independently generated two-word starting nodes.
use crate::real::{c, k, Real};
// INVARIANT: generated two-word coefficients retain their source precision.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
mod tables;

pub(crate) fn step<T: Real>(t0: f64, h: T, c0: T, c1: T) -> (T, T) {
    let scale = c0.approx_f64().abs() + c1.approx_f64().abs() * 0.2;
    let hf = h.approx_f64().abs();
    // c_(m+2) = (t0 c_m + c_(m-1)) / ((m + 2)(m + 1)), c_2 = t0 c_0 / 2.
    let mut cm1 = c0; // c_(m-1)
    let mut cm = c1; // c_m
    let mut value = c0 + c1 * h;
    let mut deriv = c1;
    let mut hp = h; // h^m
    let t0t = k::<T>(t0);
    let mut c_next = t0t * c0 * k(0.5); // c_2
    let mut small = 0;
    for m in 2..60_u64 {
        // c_next is c_m here; cm is c_(m-1), cm1 is c_(m-2).
        let hm1 = hp; // h^(m-1)
        hp = hp * h;
        value = value + c_next * hp;
        deriv = deriv + k::<T>(m as f64) * c_next * hm1;
        let mag = c_next.approx_f64().abs() * hf.powi(m as i32 - 1) * (m as f64 + hf);
        if mag < 2.0_f64.powi(-112) * scale {
            small += 1;
            if small == 2 {
                break;
            }
        } else {
            small = 0;
        }
        // c_(m+1) = (t0 c_(m-1) + c_(m-2)) / ((m + 1) m).
        let next = (t0t * cm + cm1) * inv_int::<T>((m + 1) * m);
        cm1 = cm;
        cm = c_next;
        c_next = next;
    }
    (value, deriv)
}
fn inv_int<T: Real>(n: u64) -> T {
    let x = n as f64;
    let h = 1. / x;
    T::from_dd(h, (-h).mul_add(x, 1.) / x)
}
// INVARIANT: the next Jv feature consumes this shared transition primitive.
#[allow(dead_code)]
pub(crate) fn ai<T: Real>(t: T) -> (T, T) {
    if !t.is_finite() || t.abs() > k(30.) {
        return (T::nan(), T::nan());
    }
    let j = ((t.approx_f64() + 30.) * 4.).round().clamp(0., 240.) as usize;
    let t0 = j as f64 * 0.25 - 30.;
    let (a, d) = tables::AI[j];
    step(t0, t - k::<T>(t0), c(a), c(d))
}
#[cfg(test)]
mod tests;
