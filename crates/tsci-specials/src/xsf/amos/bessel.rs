//! AMOS complex Bessel and Hankel functions (`besh`, `besi`, `besj`, `besk`, `besy`).
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`include/xsf/cpu/amos/amos.h`,
//! lines 1136–2624), SciPy's C++ translation (Copyright (C) 2024 SciPy
//! developers, BSD-3-Clause) of Donald E. Amos's Fortran package TOMS
//! Algorithm 644 (Sandia Laboratories, approved for unlimited release).
//! See `LICENSE-NOTICE-amos` and `LICENSE-BSD-3-Clause-xsf`.

use core::f64::consts::{FRAC_PI_2, PI};

use num_complex::Complex;

use super::helpers::{acon, binu, bknu};
use super::uniform::{bunk, uoik};
use super::{c64, C64, LOG10_2, RTOL_MIN, THRESHOLD_MIN};

fn with_c64_buf<F>(out: &mut [Complex<f64>], f: F) -> (i32, i32)
where
    F: FnOnce(&mut [C64]) -> (i32, i32),
{
    if out.len() == 1 {
        let mut buf = [C64::from(out[0])];
        let res = f(&mut buf);
        out[0] = buf[0].into();
        res
    } else if out.len() == 2 {
        let mut buf = [C64::from(out[0]), C64::from(out[1])];
        let res = f(&mut buf);
        out[0] = buf[0].into();
        out[1] = buf[1].into();
        res
    } else {
        let mut buf: Vec<C64> = out.iter().map(|&c| C64::from(c)).collect();
        let res = f(&mut buf);
        for (dst, src) in out.iter_mut().zip(buf.iter()) {
            *dst = (*src).into();
        }
        res
    }
}

/// Compute a sequence of complex Hankel functions `H^(m)_{fnu + j}(z)`
/// (`m = 1` or `2`), unscaled (`kode = 1`) or exponentially scaled (`kode = 2`).
///
/// Returns `(nz, ierr)`.
pub(crate) fn besh(
    z: Complex<f64>,
    fnu: f64,
    kode: i32,
    m: i32,
    cy: &mut [Complex<f64>],
) -> (i32, i32) {
    with_c64_buf(cy, |buf| besh_c64(C64::from(z), fnu, kode, m, buf))
}

pub(super) fn besh_c64(z: C64, fnu: f64, kode: i32, m: i32, cy: &mut [C64]) -> (i32, i32) {
    let n = cy.len() as i32;
    let mut nz = 0;
    let xx = z.re;
    let yy = z.im;
    let mut ierr = 0;

    if xx == 0.0 && yy == 0.0 {
        ierr = 1;
    }
    if fnu < 0.0 {
        ierr = 1;
    }
    if !(1..=2).contains(&m) {
        ierr = 1;
    }
    if !(1..=2).contains(&kode) {
        ierr = 1;
    }
    if n < 1 {
        ierr = 1;
    }
    if ierr != 0 {
        return (nz, ierr);
    }

    let mut nn = n;
    let tol = RTOL_MIN;
    let k1 = f64::MIN_EXP;
    let k2 = f64::MAX_EXP;
    let r1m5 = LOG10_2;
    let k = k1.abs().min(k2.abs());
    let elim = 2.303 * (f64::from(k) * r1m5 - 3.0);
    let k1 = (f64::MANTISSA_DIGITS - 1) as i32;
    let mut aa = r1m5 * f64::from(k1);
    let dig = aa.min(18.0);
    aa *= 2.303;
    let alim = elim + (-aa).max(-41.45);
    let fnul = 10.0 + 6.0 * (dig - 3.0);
    let rl = 1.2 * dig + 3.0;
    let fn_val = fnu + f64::from(nn - 1);
    let mm = 3 - m - m;
    let fmm = f64::from(mm);
    let mut zn = z * c64(0.0, -fmm);
    let xn = zn.re;
    let yn = zn.im;

    // Test for proper range
    let az = z.abs();
    // `f64::MAX * 0.5` (not `I1MACH(9) / 2`), as the pinned amos.h:1358-1359;
    // see the module docs in `mod.rs` ("Range gates").
    let bb = f64::MAX * 0.5;
    aa = (0.5 / tol).min(bb);
    if az > aa || fn_val > aa {
        return (0, 4);
    }
    aa = aa.sqrt();
    if az > aa {
        ierr = 3;
    }
    if fn_val > aa {
        ierr = 3;
    }

    // Overflow test on the last member of the sequence
    if az < THRESHOLD_MIN {
        return (0, 2);
    }
    if fnu <= fnul {
        if fn_val > 1.0 && fn_val <= 2.0 && az <= tol {
            let arg = 0.5 * az;
            let aln = -fn_val * arg.ln();
            if aln > elim {
                return (0, 2);
            }
        } else if fn_val > 2.0 {
            let nuf = uoik(zn, fnu, kode, 2, nn, cy, tol, elim, alim);
            if nuf < 0 {
                return (0, 2);
            }
            nz += nuf;
            nn -= nuf;
            if nn == 0 {
                if xn < 0.0 {
                    return (0, 2);
                }
                return (nz, ierr);
            }
        }

        if xn < 0.0 || (xn == 0.0 && yn < 0.0 && m == 2) {
            let mr = -mm;
            let nw = acon(zn, fnu, kode, mr, nn, cy, rl, fnul, tol, elim, alim);
            if nw < 0 {
                if nw == -1 {
                    return (0, 2);
                }
                return (0, 5);
            }
            nz = nw;
        } else {
            nz = bknu(zn, fnu, kode, nn, cy, tol, elim, alim);
        }
    } else {
        // Uniform asymptotic expansions for fnu > fnul
        let mut mr = 0;
        if !(xn >= 0.0 && (xn != 0.0 || yn >= 0.0 || m != 2)) {
            mr = -mm;
            if xn == 0.0 && yn < 0.0 {
                zn = -zn;
            }
        }
        let nw = bunk(zn, fnu, kode, mr, nn, cy, tol, elim, alim);
        if nw < 0 {
            if nw == -1 {
                return (0, 2);
            }
            return (0, 5);
        }
        nz += nw;
    }

    // H(m, fnu, z) = -fmm * (i / hpi) * (zt^fnu) * K(fnu, -z * zt)
    let sgn = if -fmm < 0.0 { -FRAC_PI_2 } else { FRAC_PI_2 };
    let inu = fnu as i64;
    let inuh = inu / 2;
    let ir = inu - 2 * inuh;
    let arg = (fnu - (inu - ir) as f64) * sgn;
    let rhpi = 1.0 / sgn;
    let cpn = rhpi * arg.cos();
    let spn = -rhpi * arg.sin();
    let mut csgn = c64(spn, cpn);
    if inuh % 2 == 1 {
        csgn = -csgn;
    }
    let zt = c64(0.0, -fmm);
    let rtol = 1.0 / tol;
    let ascle = THRESHOLD_MIN * rtol;
    for item in cy.iter_mut().take(nn as usize) {
        let mut zn = *item;
        let mut atol = 1.0;
        if zn.re.abs().max(zn.im.abs()) <= ascle {
            zn *= rtol;
            atol = tol;
        }
        zn *= csgn;
        *item = zn * atol;
        csgn *= zt;
    }
    (nz, ierr)
}

/// Compute a sequence of modified Bessel functions of the first kind
/// `I_{fnu + j}(z)`, unscaled (`kode = 1`) or scaled by `exp(-|Re(z)|)` (`kode = 2`).
///
/// Returns `(nz, ierr)`.
pub(crate) fn besi(z: Complex<f64>, fnu: f64, kode: i32, cy: &mut [Complex<f64>]) -> (i32, i32) {
    with_c64_buf(cy, |buf| besi_c64(C64::from(z), fnu, kode, buf))
}

fn besi_c64(z: C64, fnu: f64, kode: i32, cy: &mut [C64]) -> (i32, i32) {
    let n = cy.len() as i32;
    let mut ierr = 0;
    let mut nz = 0;
    if fnu < 0.0 {
        ierr = 1;
    }
    if !(1..=2).contains(&kode) {
        ierr = 1;
    }
    if n < 1 {
        ierr = 1;
    }
    if ierr != 0 {
        return (nz, ierr);
    }
    let xx = z.re;
    let yy = z.im;

    let tol = RTOL_MIN;
    let k1 = f64::MIN_EXP;
    let k2 = f64::MAX_EXP;
    let r1m5 = LOG10_2;
    let k = k1.abs().min(k2.abs());
    let elim = 2.303 * (f64::from(k) * r1m5 - 3.0);
    let k1 = (f64::MANTISSA_DIGITS - 1) as i32;
    let mut aa = r1m5 * f64::from(k1);
    let dig = aa.min(18.0);
    aa *= 2.303;
    let alim = elim + (-aa).max(-41.45);
    let rl = 1.2 * dig + 3.0;
    let fnul = 10.0 + 6.0 * (dig - 3.0);

    // Test for proper range
    let az = z.abs();
    let fn_val = fnu + f64::from(n - 1);
    aa = 0.5 / tol;
    let bb = f64::from(i32::MAX) * 0.5;
    aa = aa.min(bb);
    // ierr = 4 gate: unclamped `0.5 / tol`, as the pinned amos.h (amos.h:1711-1715); see
    // the module docs in `mod.rs` ("Range gates").
    if az > 0.5 / tol || fn_val > 0.5 / tol {
        return (0, 4);
    }
    aa = aa.sqrt();
    if az > aa {
        ierr = 3;
    }
    if fn_val > aa {
        ierr = 3;
    }
    let mut zn = z;
    let mut csgn = C64::ONE;
    if xx < 0.0 {
        zn = -z;
        let inu = fnu as i64;
        let mut arg = (fnu - inu as f64) * PI;
        if yy < 0.0 {
            arg = -arg;
        }
        csgn = c64(arg.cos(), arg.sin());
        if inu % 2 == 1 {
            csgn = -csgn;
        }
    }
    nz = binu(zn, fnu, kode, n, cy, rl, fnul, tol, elim, alim);
    if nz < 0 {
        if nz == -2 {
            return (0, 5);
        }
        return (0, 2);
    }
    if xx >= 0.0 {
        return (nz, ierr);
    }
    // Analytic continuation to the left half plane
    let nn = n - nz;
    if nn == 0 {
        return (nz, ierr);
    }
    let rtol = 1.0 / tol;
    let ascle = THRESHOLD_MIN * rtol;
    for item in cy.iter_mut().take(nn as usize) {
        let mut zn = *item;
        let mut atol = 1.0;
        if zn.re.abs().max(zn.im.abs()) <= ascle {
            zn *= rtol;
            atol = tol;
        }
        *item = atol * (zn * csgn);
        csgn = -csgn;
    }
    (nz, ierr)
}

/// Compute a sequence of Bessel functions of the first kind `J_{fnu + j}(z)`,
/// unscaled (`kode = 1`) or scaled by `exp(-|Im(z)|)` (`kode = 2`).
///
/// Returns `(nz, ierr)`.
pub(crate) fn besj(z: Complex<f64>, fnu: f64, kode: i32, cy: &mut [Complex<f64>]) -> (i32, i32) {
    with_c64_buf(cy, |buf| besj_c64(C64::from(z), fnu, kode, buf))
}

fn besj_c64(z: C64, fnu: f64, kode: i32, cy: &mut [C64]) -> (i32, i32) {
    let n = cy.len() as i32;
    let mut ierr = 0;
    let mut nz = 0;
    if fnu < 0.0 {
        ierr = 1;
    }
    if !(1..=2).contains(&kode) {
        ierr = 1;
    }
    if n < 1 {
        ierr = 1;
    }
    if ierr != 0 {
        return (nz, ierr);
    }

    let tol = RTOL_MIN;
    let k1 = f64::MIN_EXP;
    let k2 = f64::MAX_EXP;
    let r1m5 = LOG10_2;
    let k = k1.abs().min(k2.abs());
    let elim = 2.303 * (f64::from(k) * r1m5 - 3.0);
    let k1 = (f64::MANTISSA_DIGITS - 1) as i32;
    let mut aa = r1m5 * f64::from(k1);
    let dig = aa.min(18.0);
    aa *= 2.303;
    let alim = elim + (-aa).max(-41.45);
    let fnul = 10.0 + 6.0 * (dig - 3.0);
    let rl = 1.2 * dig + 3.0;

    // Test for proper range
    let yy = z.im;
    let az = z.abs();
    let fn_val = fnu + f64::from(n - 1);

    aa = 0.5 / tol;
    // `f64::MAX * 0.5` (not `I1MACH(9) / 2`), as the pinned amos.h:1972-1974;
    // see the module docs in `mod.rs` ("Range gates").
    let bb = f64::MAX * 0.5;
    aa = aa.min(bb);
    if az > aa || fn_val > aa {
        return (0, 4);
    }
    aa = aa.sqrt();
    if az > aa {
        ierr = 3;
    }
    if fn_val > aa {
        ierr = 3;
    }

    // Calculate csgn = exp(fnu * hpi * i)
    let mut ci = C64::I;
    let inu = fnu as i64;
    let inuh = inu / 2;
    let ir = inu - 2 * inuh;
    let arg = (fnu - (inu - ir) as f64) * FRAC_PI_2;
    let r1 = arg.cos();
    let r2 = arg.sin();
    let mut csgn = c64(r1, r2);
    if inuh % 2 == 1 {
        csgn = -csgn;
    }

    // zn is in the right half plane
    let mut zn = -z * ci;
    if yy < 0.0 {
        zn = -zn;
        csgn = csgn.conj();
        ci = ci.conj();
    }
    nz = binu(zn, fnu, kode, n, cy, rl, fnul, tol, elim, alim);
    if nz < 0 {
        if nz == -2 {
            return (0, 5);
        }
        return (0, 2);
    }
    let nl = n - nz;
    if nl == 0 {
        return (nz, ierr);
    }
    let rtol = 1.0 / tol;
    let ascle = THRESHOLD_MIN * rtol;
    for item in cy.iter_mut().take(nl as usize) {
        let mut zn = *item;
        let aa = zn.re;
        let bb = zn.im;
        let mut atol = 1.0;
        if aa.abs().max(bb.abs()) <= ascle {
            zn *= rtol;
            atol = tol;
        }
        *item = atol * (zn * csgn);
        csgn *= ci;
    }
    (nz, ierr)
}

/// Compute a sequence of modified Bessel functions of the second kind
/// `K_{fnu + j}(z)`, unscaled (`kode = 1`) or scaled by `exp(z)` (`kode = 2`).
///
/// Returns `(nz, ierr)`.
pub(crate) fn besk(z: Complex<f64>, fnu: f64, kode: i32, cy: &mut [Complex<f64>]) -> (i32, i32) {
    with_c64_buf(cy, |buf| besk_c64(C64::from(z), fnu, kode, buf))
}

fn besk_c64(z: C64, fnu: f64, kode: i32, cy: &mut [C64]) -> (i32, i32) {
    let n = cy.len() as i32;
    let xx = z.re;
    let yy = z.im;
    let mut ierr = 0;
    let mut nz = 0;

    if yy == 0.0 && xx == 0.0 {
        ierr = 1;
    }
    if fnu < 0.0 {
        ierr = 1;
    }
    if !(1..=2).contains(&kode) {
        ierr = 1;
    }
    if n < 1 {
        ierr = 1;
    }
    if ierr != 0 {
        return (nz, ierr);
    }

    let mut nn = n;
    let tol = RTOL_MIN;
    let k1 = f64::MIN_EXP;
    let k2 = f64::MAX_EXP;
    let r1m5 = LOG10_2;
    let k = k1.abs().min(k2.abs());
    let elim = 2.303 * (f64::from(k) * r1m5 - 3.0);
    let k1 = (f64::MANTISSA_DIGITS - 1) as i32;
    let mut aa = r1m5 * f64::from(k1);
    let dig = aa.min(18.0);
    aa *= 2.303;
    let alim = elim + (-aa).max(-41.45);
    let fnul = 10.0 + 6.0 * (dig - 3.0);
    let rl = 1.2 * dig + 3.0;

    // Test for proper range
    let az = z.abs();
    let fn_val = fnu + f64::from(nn - 1);
    aa = 0.5 / tol;
    let bb = f64::from(i32::MAX) * 0.5;
    aa = aa.min(bb);
    // ierr = 4 gate: unclamped `0.5 / tol`, as the pinned amos.h (amos.h:2247-2251); see
    // the module docs in `mod.rs` ("Range gates").
    if az > 0.5 / tol || fn_val > 0.5 / tol {
        return (0, 4);
    }
    aa = aa.sqrt();
    if az > aa {
        ierr = 3;
    }
    if fn_val > aa {
        ierr = 3;
    }

    // Overflow test on the last member of the sequence
    if az < THRESHOLD_MIN {
        return (0, 2);
    }
    if fnu <= fnul {
        if fn_val > 1.0 {
            if fn_val <= 2.0 {
                if az <= tol {
                    let arg = 0.5 * az;
                    let aln = -fn_val * arg.ln();
                    if aln > elim {
                        return (0, 2);
                    }
                }
            } else {
                let nuf = uoik(z, fnu, kode, 2, nn, cy, tol, elim, alim);
                if nuf < 0 {
                    return (0, 2);
                }
                nz += nuf;
                nn -= nuf;
                if nn == 0 {
                    if xx < 0.0 {
                        return (0, 2);
                    }
                    return (nz, ierr);
                }
            }
        }

        if xx >= 0.0 {
            let nw = bknu(z, fnu, kode, nn, cy, tol, elim, alim);
            if nw < 0 {
                if nw == -1 {
                    return (0, 2);
                }
                return (0, 5);
            }
            return (nw, ierr);
        }

        // Left half plane computation
        if nz != 0 {
            return (0, 2);
        }
        let mr = if yy < 0.0 { -1 } else { 1 };
        let nw = acon(z, fnu, kode, mr, nn, cy, rl, fnul, tol, elim, alim);
        if nw < 0 {
            if nw == -1 {
                return (0, 2);
            }
            return (0, 5);
        }
        return (nw, ierr);
    }

    // Uniform asymptotic expansions for fnu > fnul
    let mut mr = 0;
    if xx < 0.0 {
        mr = if yy < 0.0 { -1 } else { 1 };
    }
    let nw = bunk(z, fnu, kode, mr, nn, cy, tol, elim, alim);
    if nw < 0 {
        if nw == -1 {
            return (0, 2);
        }
        return (0, 5);
    }
    nz += nw;
    (nz, ierr)
}

/// Compute a sequence of Bessel functions of the second kind `Y_{fnu + j}(z)`,
/// unscaled (`kode = 1`) or scaled by `exp(-|Im(z)|)` (`kode = 2`).
///
/// Returns `(nz, ierr)`.
pub(crate) fn besy(z: Complex<f64>, fnu: f64, kode: i32, cy: &mut [Complex<f64>]) -> (i32, i32) {
    with_c64_buf(cy, |buf| besy_c64(C64::from(z), fnu, kode, buf))
}

fn besy_c64(z: C64, fnu: f64, kode: i32, cy: &mut [C64]) -> (i32, i32) {
    let n = cy.len();
    let xx = z.re;
    let yy = z.im;
    let mut ierr = 0;
    let mut nz = 0;

    if xx == 0.0 && yy == 0.0 {
        ierr = 1;
    }
    if fnu < 0.0 {
        ierr = 1;
    }
    if !(1..=2).contains(&kode) {
        ierr = 1;
    }
    if n < 1 {
        ierr = 1;
    }
    if ierr != 0 {
        return (nz, ierr);
    }

    let hci = c64(0.0, 0.5);
    let (nz1, err1) = besh_c64(z, fnu, kode, 1, cy);
    ierr = err1;
    if ierr != 0 && ierr != 3 {
        return (0, ierr);
    }

    let mut stack_buf = [C64::ZERO; 2];
    let mut heap_buf = Vec::new();
    let cwrk: &mut [C64] = if n <= 2 {
        &mut stack_buf[..n]
    } else {
        if heap_buf.try_reserve_exact(n).is_err() {
            return (0, 6);
        }
        heap_buf.resize(n, C64::ZERO);
        &mut heap_buf[..]
    };

    let (nz2, err2) = besh_c64(z, fnu, kode, 2, cwrk);
    ierr = err2;
    if ierr != 0 && ierr != 3 {
        return (0, ierr);
    }

    nz = nz1.min(nz2);
    if kode != 2 {
        for i in 0..n {
            cy[i] = hci * (cwrk[i] - cy[i]);
        }
        return (nz, ierr);
    }

    let tol = RTOL_MIN;
    let k1 = f64::MIN_EXP;
    let k2 = f64::MAX_EXP;
    let r1m5 = LOG10_2;
    let k = k1.abs().min(k2.abs());
    let elim = 2.303 * (f64::from(k) * r1m5 - 3.0);
    let exr = xx.cos();
    let exi = xx.sin();
    let mut ey = 0.0;
    let tay = (yy + yy).abs();
    if tay < elim {
        ey = (-tay).exp();
    }
    let (c1, c2) = if yy < 0.0 {
        (c64(exr, exi), ey * c64(exr, -exi))
    } else {
        (ey * c64(exr, exi), c64(exr, -exi))
    };

    nz = 0;
    let rtol = 1.0 / tol;
    let ascle = THRESHOLD_MIN * rtol;
    for i in 0..n {
        let mut aa = cwrk[i].re;
        let mut bb = cwrk[i].im;
        let mut atol = 1.0;
        if aa.abs().max(bb.abs()) <= ascle {
            aa *= rtol;
            bb *= rtol;
            atol = tol;
        }

        let mut st = c64(aa, bb) * c2 * atol;
        aa = cy[i].re;
        bb = cy[i].im;
        atol = 1.0;
        if aa.abs().max(bb.abs()) <= ascle {
            aa *= rtol;
            bb *= rtol;
            atol = tol;
        }

        st -= c64(aa, bb) * c1 * atol;
        cy[i] = st * hci;
        if st == C64::ZERO && ey == 0.0 {
            nz += 1;
        }
    }

    (nz, ierr)
}
