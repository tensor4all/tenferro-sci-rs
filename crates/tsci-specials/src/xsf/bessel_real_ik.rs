//! Real-argument `ive`, `kv`, `kve` over the AMOS port, for `f64`.
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d`, `include/xsf/cpu/bessel.h`: the
//! real-argument templates `cyl_bessel_ie(T, T)`, `cyl_bessel_k(T, T)` and
//! `cyl_bessel_ke(T, T)`, which `scipy.special.ive`, `kv` and `kve` call for a
//! real argument (`iv` calls Cephes, see [`super::scipy_iv`]). Copyright (C)
//! 2024 SciPy developers, BSD-3-Clause (`LICENSE-BSD-3-Clause-xsf`).

use num_complex::Complex;

use super::amos::besk;
use super::bessel_complex::{cyl_bessel_ie, cyl_bessel_k, cyl_bessel_ke};

/// `besk` of a real `x` at one order: `(value, nz, ierr)`.
fn besk_real(x: f64, w: f64, kode: i32) -> (f64, i32, i32) {
    let mut cy = [Complex::new(f64::NAN, f64::NAN)];
    let (nz, ierr) = besk(Complex::new(x, 0.0), w, kode, &mut cy);
    (cy[0].re, nz, ierr)
}

/// `cyl_bessel_ie(double, double)`.
pub(crate) fn ive(v: f64, x: f64) -> f64 {
    if v != v.floor() && x < 0.0 {
        return f64::NAN;
    }
    // Deviation from xsf: the complex code multiplies `e^x K` by `exp(-2x)`, which
    // underflows from `x = 354` on although the product is representable
    // (`ive(-1000.5, 662.74)` loses seven eighths of its value). Apply `e^(-x)` twice.
    if v < 0.0 && v != v.floor() && x > 354.0 {
        let u = -v;
        let z = Complex::new(x, 0.0);
        let k = cyl_bessel_ke(u, z).re;
        if k.is_finite() {
            let e = (-x).exp();
            let s = (u * core::f64::consts::PI).sin() * (2.0 / core::f64::consts::PI);
            return cyl_bessel_ie(u, z).re + s * (k * e) * e;
        }
    }
    cyl_bessel_ie(v, Complex::new(x, 0.0)).re
}

/// `cyl_bessel_k(double, double)`.
pub(crate) fn kv(v: f64, x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x > 710.0 * (1.0 + v.abs()) {
        // Underflow (uniform expansion, DLMF 10.41); a working restriction of AMOS.
        return 0.0;
    }
    let w = v.abs();
    if w > 1.0 && !x.is_nan() {
        let (cy, nz, ierr) = besk_real(x, w, 1);
        if nz == 0 && ierr == 0 {
            return cy;
        }
        if ierr == 2 {
            // AMOS overflows above about 1e304; recur from lower orders (DLMF 10.29.1)
            let z = Complex::new(x, 0.0);
            let r = cyl_bessel_k(w - 2.0, z).re + 2.0 * (w - 1.0) / x * cyl_bessel_k(w - 1.0, z).re;
            if r.is_finite() {
                return r;
            }
        }
    }
    // |v| <= 1, or recompute to report the error
    cyl_bessel_k(v, Complex::new(x, 0.0)).re
}

/// `cyl_bessel_ke(double, double)`.
pub(crate) fn kve(v: f64, x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    let w = v.abs();
    if w > 1.0 && !x.is_nan() {
        let (cy, nz, ierr) = besk_real(x, w, 2);
        if nz == 0 && ierr == 0 {
            return cy;
        }
        if ierr == 2 {
            let z = Complex::new(x, 0.0);
            let r =
                cyl_bessel_ke(w - 2.0, z).re + 2.0 * (w - 1.0) / x * cyl_bessel_ke(w - 1.0, z).re;
            if r.is_finite() {
                return r;
            }
        }
    }
    cyl_bessel_ke(v, Complex::new(x, 0.0)).re
}
