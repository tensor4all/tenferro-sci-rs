//! Complex Bessel, Hankel and Airy wrappers over the AMOS port, for `f64`.
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d`: `include/xsf/cpu/bessel.h`
//! (`cyl_bessel_{j,je,y,ye,i,ie,k,ke}`, `cyl_hankel_{1,1e,2,2e}` for
//! `std::complex<double>`, and the `detail` helpers `rotate`, `rotate_jy`,
//! `reflect_jy`, `reflect_i`, `rotate_i`, `cyl_bessel_k_overflows`) and
//! `include/xsf/cpu/airy.h` (`airy`, `airye` for `std::complex<double>`).
//! Copyright (C) 2024 SciPy developers, BSD-3-Clause (`LICENSE-BSD-3-Clause-xsf`).
//!
//! Deviation from upstream: `set_error_and_nan` is replaced by
//! [`nan_on_error`], which applies the same value rule (NaN for AMOS
//! `ierr = 1, 2, 4, 5`; the value is kept for underflow `nz != 0` and for
//! partial loss of significance `ierr = 3`) and never sets a process-global
//! error flag.

use num_complex::Complex;

use super::amos::{airy as amos_airy, besh, besi, besj, besk, besy, biry};
use super::{cospi, sinpi};

type C = Complex<f64>;

const CNAN: C = Complex::new(f64::NAN, f64::NAN);

/// xsf `set_error_and_nan(name, ierr_to_sferr(nz, ierr), value)` without the
/// global error flag: `nz != 0` (underflow), `ierr = 0, 3` (and the port-only
/// allocation code 6) keep the value; `ierr = 1, 2, 4, 5` give `(NaN, NaN)`.
fn nan_on_error(nz: i32, ierr: i32, value: &mut C) {
    if nz != 0 {
        return;
    }
    if matches!(ierr, 1 | 2 | 4 | 5) {
        *value = CNAN;
    }
}

fn any_nan(v: f64, z: C) -> bool {
    v.is_nan() || z.re.is_nan() || z.im.is_nan()
}

/// `detail::rotate`: `z * exp(i π v)`.
fn rotate(z: C, v: f64) -> C {
    let c = cospi(v);
    let s = sinpi(v);
    C::new(c * z.re - s * z.im, s * z.re + c * z.im)
}

/// `detail::rotate_jy`: `cos(π v) j - sin(π v) y`.
fn rotate_jy(j: C, y: C, v: f64) -> C {
    let c = cospi(v);
    let s = sinpi(v);
    if c == 0.0 {
        // half-integer v: c * j is 0, but NaN if j overflowed
        return y * (-s);
    }
    j * c - y * s
}

/// `detail::reflect_jy`: for integer `v`, apply `(-1)^v` and report `true`.
fn reflect_jy(jy: &mut C, v: f64) -> bool {
    // NB: Y_v may be huge near negative integers -- so handle exact integers carefully
    if v != v.floor() {
        return false;
    }
    let i = (v - 16384.0 * (v / 16384.0).floor()) as i32;
    if i & 1 != 0 {
        *jy = -*jy;
    }
    true
}

/// `detail::reflect_i`: `I` is symmetric for integer `v`.
fn reflect_i(v: f64) -> bool {
    v == v.floor()
}

/// `detail::rotate_i`: `i + (2/π) sin(π v) k`.
fn rotate_i(i: C, k: C, v: f64) -> C {
    let s = (v * core::f64::consts::PI).sin() * (2.0 / core::f64::consts::PI);
    i + k * s
}

/// `detail::cyl_bessel_k_overflows`.
///
/// AMOS rejects orders above `0.5 / tol` (~2e15). For real `z = x > 0`, check
/// if `K_v(x)` (times `exp(x)` if scaled) overflows, with the lower bound
/// `K_v(x) >= sqrt(pi / (2 v)) (2 v / (e x))^v exp(-x^2 / (4 (v - 1)))`.
fn cyl_bessel_k_overflows(v: f64, z: C, scaled: bool) -> bool {
    let x = z.re;
    if v <= f64::from(i32::MAX) * 0.5 || z.im != 0.0 || x.is_nan() || x <= 0.0 {
        return false;
    }
    let logk = v * ((v / x * 2.0).ln() - 1.0)
        - x / (v - 1.0) * x / 4.0
        - (v / core::f64::consts::FRAC_PI_2).ln() / 2.0;
    logk + (if scaled { x } else { 0.0 }) > f64::MAX.ln()
}

fn call1(f: impl FnOnce(&mut [C]) -> (i32, i32)) -> (C, i32, i32) {
    let mut cy = [CNAN];
    let (nz, ierr) = f(&mut cy);
    (cy[0], nz, ierr)
}

/// `cyl_bessel_je(double, complex<double>)`.
pub(crate) fn cyl_bessel_je(mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    let mut sign = 1;
    if v < 0.0 {
        v = -v;
        sign = -1;
    }
    let (mut cy_j, nz, ierr) = call1(|cy| besj(z, v, 2, cy));
    nan_on_error(nz, ierr, &mut cy_j);
    if sign == -1 && !reflect_jy(&mut cy_j, v) {
        let (mut cy_y, nz, ierr) = call1(|cy| besy(z, v, 2, cy));
        nan_on_error(nz, ierr, &mut cy_y);
        if ierr == 2 && z.re >= 0.0 && z.im == 0.0 {
            cy_y = C::new(f64::NEG_INFINITY, 0.0);
        }
        cy_j = rotate_jy(cy_j, cy_y, v);
    }
    cy_j
}

/// `cyl_bessel_ye(double, complex<double>)`.
pub(crate) fn cyl_bessel_ye(mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    let mut sign = 1;
    if v < 0.0 {
        v = -v;
        sign = -1;
    }
    let (mut cy_y, nz, ierr) = call1(|cy| besy(z, v, 2, cy));
    nan_on_error(nz, ierr, &mut cy_y);
    if ierr == 2 && z.re >= 0.0 && z.im == 0.0 {
        // overflow
        cy_y = C::new(f64::NEG_INFINITY, 0.0);
    }
    if sign == -1 && !reflect_jy(&mut cy_y, v) {
        let (mut cy_j, nz, ierr) = call1(|cy| besj(z, v, 2, cy));
        nan_on_error(nz, ierr, &mut cy_j);
        cy_y = rotate_jy(cy_y, cy_j, -v);
    }
    cy_y
}

/// `cyl_bessel_ie(double, complex<double>)`.
pub(crate) fn cyl_bessel_ie(mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    let mut sign = 1;
    if v < 0.0 {
        v = -v;
        sign = -1;
    }
    let (mut cy, nz, ierr) = call1(|c| besi(z, v, 2, c));
    nan_on_error(nz, ierr, &mut cy);
    if sign == -1 && !reflect_i(v) {
        let (mut cy_k, nz, ierr) = call1(|c| besk(z, v, 2, c));
        nan_on_error(nz, ierr, &mut cy_k);
        // adjust scaling to match zbesi
        cy_k *= C::new(z.im.cos(), -z.im.sin());
        if z.re > 0.0 {
            let e = (-2.0 * z.re).exp();
            cy_k = C::new(cy_k.re * e, cy_k.im * e);
        }
        // v -> -v
        cy = rotate_i(cy, cy_k, v);
    }
    cy
}

/// `cyl_bessel_ke(double, complex<double>)`.
pub(crate) fn cyl_bessel_ke(mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    if v < 0.0 {
        // K_v == K_{-v} even for non-integer v
        v = -v;
    }
    if cyl_bessel_k_overflows(v, z, true) {
        return C::new(f64::INFINITY, 0.0);
    }
    let (mut cy, nz, ierr) = call1(|c| besk(z, v, 2, c));
    nan_on_error(nz, ierr, &mut cy);
    if ierr == 2 && z.re >= 0.0 && z.im == 0.0 {
        // overflow
        cy = C::new(f64::INFINITY, 0.0);
    }
    cy
}

/// `cyl_hankel_1e` / `cyl_hankel_2e` (`m = 1, 2`).
pub(crate) fn cyl_hankel_e(m: i32, mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    let mut sign = 1;
    if v < 0.0 {
        v = -v;
        sign = -1;
    }
    let (mut cy, nz, ierr) = call1(|c| besh(z, v, 2, m, c));
    nan_on_error(nz, ierr, &mut cy);
    if sign == -1 {
        cy = rotate(cy, if m == 1 { v } else { -v });
    }
    cy
}

/// `cyl_bessel_j(double, complex<double>)`.
pub(crate) fn cyl_bessel_j(mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    let mut sign = 1;
    if v < 0.0 {
        v = -v;
        sign = -1;
    }
    let (mut cy_j, nz, ierr) = call1(|cy| besj(z, v, 1, cy));
    nan_on_error(nz, ierr, &mut cy_j);
    if ierr == 2 {
        // overflow
        let e = cyl_bessel_je(v, z);
        cy_j = C::new(e.re * f64::INFINITY, e.im * f64::INFINITY);
    }
    if sign == -1 && !reflect_jy(&mut cy_j, v) {
        let (mut cy_y, nz, ierr) = call1(|cy| besy(z, v, 1, cy));
        nan_on_error(nz, ierr, &mut cy_y);
        if ierr == 2 && z.re >= 0.0 && z.im == 0.0 {
            cy_y = C::new(f64::NEG_INFINITY, 0.0);
        }
        cy_j = rotate_jy(cy_j, cy_y, v);
    }
    cy_j
}

/// `cyl_bessel_y(double, complex<double>)`.
pub(crate) fn cyl_bessel_y(mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    let mut sign = 1;
    if v < 0.0 {
        v = -v;
        sign = -1;
    }
    let mut cy_y;
    if z.re == 0.0 && z.im == 0.0 {
        // overflow
        cy_y = C::new(f64::NEG_INFINITY, 0.0);
    } else {
        let (y, nz, ierr) = call1(|cy| besy(z, v, 1, cy));
        cy_y = y;
        nan_on_error(nz, ierr, &mut cy_y);
        if ierr == 2 && z.re >= 0.0 && z.im == 0.0 {
            // overflow
            cy_y = C::new(f64::NEG_INFINITY, 0.0);
        }
    }
    if sign == -1 && !reflect_jy(&mut cy_y, v) {
        let (mut cy_j, nz, ierr) = call1(|cy| besj(z, v, 1, cy));
        nan_on_error(nz, ierr, &mut cy_j);
        cy_y = rotate_jy(cy_y, cy_j, -v);
    }
    cy_y
}

/// `cyl_bessel_i(double, complex<double>)`.
pub(crate) fn cyl_bessel_i(mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    let mut sign = 1.0;
    if v < 0.0 {
        v = -v;
        sign = -1.0;
    }
    let (mut cy, nz, ierr) = call1(|c| besi(z, v, 1, c));
    nan_on_error(nz, ierr, &mut cy);
    if ierr == 2 {
        // overflow
        if z.im == 0.0 && (z.re >= 0.0 || v == v.floor()) {
            let re = if z.re < 0.0 && v / 2.0 != (v / 2.0).floor() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            cy = C::new(re, 0.0);
        } else {
            let e = cyl_bessel_ie(v * sign, z);
            cy = C::new(e.re * f64::INFINITY, e.im * f64::INFINITY);
        }
    }
    if sign == -1.0 && !reflect_i(v) {
        let (mut cy_k, nz, ierr) = call1(|c| besk(z, v, 1, c));
        nan_on_error(nz, ierr, &mut cy_k);
        cy = rotate_i(cy, cy_k, v);
    }
    cy
}

/// `cyl_bessel_k(double, complex<double>)`.
pub(crate) fn cyl_bessel_k(mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    if v < 0.0 {
        // K_v == K_{-v} even for non-integer v
        v = -v;
    }
    if cyl_bessel_k_overflows(v, z, false) {
        return C::new(f64::INFINITY, 0.0);
    }
    let (mut cy, mut nz, ierr) = call1(|c| besk(z, v, 1, c));
    if nz != 0 && (ierr == 0 || ierr == 3) {
        // AMOS flushes K to 0 near Re(z) = 700, also where K is normal: scale
        // K exp(z) by exp(-z) in two steps
        let (ke, nz_e, ierr_e) = call1(|c| besk(z, v, 2, c));
        if nz_e == 0 && ierr_e == ierr {
            let h = (-z.re / 2.0).exp();
            cy = ke * h * C::from_polar(1.0, -z.im) * h;
            nz = i32::from(cy.re == 0.0 && cy.im == 0.0);
        }
    }
    nan_on_error(nz, ierr, &mut cy);
    if ierr == 2 && z.re >= 0.0 && z.im == 0.0 {
        // overflow
        cy = C::new(f64::INFINITY, 0.0);
    }
    cy
}

/// `cyl_hankel_1` / `cyl_hankel_2` (`m = 1, 2`).
pub(crate) fn cyl_hankel(m: i32, mut v: f64, z: C) -> C {
    if any_nan(v, z) {
        return CNAN;
    }
    if m == 2 && v == 0.0 && z.re == 0.0 && z.im == 0.0 {
        return C::new(f64::NAN, f64::INFINITY);
    }
    let mut sign = 1;
    if v < 0.0 {
        v = -v;
        sign = -1;
    }
    let (mut cy, nz, ierr) = call1(|c| besh(z, v, 1, m, c));
    nan_on_error(nz, ierr, &mut cy);
    if sign == -1 {
        cy = rotate(cy, if m == 1 { v } else { -v });
    }
    cy
}

/// `airy` (`kode = 1`) / `airye` (`kode = 2`) for `complex<double>`:
/// `(Ai, Ai', Bi, Bi')`.
pub(crate) fn airy(z: C, kode: i32) -> (C, C, C, C) {
    if z.re.is_nan() || z.im.is_nan() {
        return (CNAN, CNAN, CNAN, CNAN);
    }
    let (mut ai, nz, ierr) = amos_airy(z, 0, kode);
    nan_on_error(nz, ierr, &mut ai);
    let (mut bi, ierr) = biry(z, 0, kode);
    nan_on_error(0, ierr, &mut bi);
    let (mut aip, nz, ierr) = amos_airy(z, 1, kode);
    nan_on_error(nz, ierr, &mut aip);
    let (mut bip, ierr) = biry(z, 1, kode);
    nan_on_error(0, ierr, &mut bip);
    (ai, aip, bi, bip)
}
