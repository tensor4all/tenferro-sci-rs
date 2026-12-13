//! AMOS complex Airy functions `Ai(z)`, `Ai'(z)`, `Bi(z)`, `Bi'(z)` (`airy`, `biry`).
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`include/xsf/cpu/amos/amos.h`,
//! `airy` lines 634–998 and `biry` lines 2784–3126), SciPy's C++ translation
//! (Copyright (C) 2024 SciPy developers, BSD-3-Clause) of Donald E. Amos's
//! Fortran package TOMS Algorithm 644 (Sandia Laboratories, approved for
//! unlimited release). See `LICENSE-NOTICE-amos` and `LICENSE-BSD-3-Clause-xsf`.

use core::f64::consts::PI;

use num_complex::Complex;

use super::helpers::{acai, binu, bknu};
use super::{c64, C64, LOG10_2, RTOL_MIN, THRESHOLD_MIN};

/// Compute the complex Airy function `Ai(z)` (`id = 0`) or `Ai'(z)` (`id = 1`),
/// unscaled (`kode = 1`) or exponentially scaled by `exp(zeta)` (`kode = 2`),
/// where `zeta = (2/3) * z^(3/2)`.
///
/// Returns `(ai, nz, ierr)`.
pub(crate) fn airy(z: Complex<f64>, id: i32, kode: i32) -> (Complex<f64>, i32, i32) {
    let mut z = C64::from(z);
    let tth = 2.0 / 3.0;
    let c1 = 0.35502805388781723926; // 1/(Gamma(2/3) * 3**(2/3))
    let c2 = 0.25881940379280679841; // 1/(Gamma(1/3) * 3**(1/3))
    let coef = 0.18377629847393068317; // 1 / (sqrt(3) * PI)

    let mut ierr = 0;
    let mut nz = 0;
    let mut ai = C64::ZERO;
    if !(0..=1).contains(&id) {
        ierr = 1;
    }
    if !(1..=2).contains(&kode) {
        ierr = 1;
    }
    if ierr != 0 {
        return (Complex::new(0.0, 0.0), nz, ierr);
    }
    if z.im == 0.0 {
        z = c64(z.re, 0.0);
    }
    let az = z.abs();
    let tol = f64::EPSILON;
    let fid = f64::from(id);

    if az <= 1.0 {
        // Power series for |z| <= 1.
        let mut s1 = C64::ONE;
        let mut s2 = C64::ONE;
        if az < tol {
            let mut aa = THRESHOLD_MIN;
            s1 = C64::ZERO;
            if id != 1 {
                if az > aa {
                    s1 = c2 * z;
                }
                ai = c1 - s1;
                return (ai.into(), nz, ierr);
            }
            ai = C64::from(-c2);
            aa = aa.sqrt();
            if az > aa {
                s1 = z * z * 0.5;
            }
            ai += s1 * c1;
            return (ai.into(), nz, ierr);
        }
        let aa = az * az;
        if aa >= tol / az {
            let mut trm1 = C64::ONE;
            let mut trm2 = C64::ONE;
            let mut atrm = 1.0;
            let z3 = z * z * z;
            let az3 = az * aa;
            let mut ak = 2.0 + fid;
            let mut bk = 3.0 - fid - fid;
            let ck = 4.0 - fid;
            let dk = 3.0 + fid + fid;
            let mut d1 = ak * dk;
            let mut d2 = bk * ck;
            let mut ad = if d1 > d2 { d2 } else { d1 };
            ak = 24.0 + 9.0 * fid;
            bk = 30.0 - 9.0 * fid;
            for _ in 1..26 {
                trm1 *= z3 / d1;
                s1 += trm1;
                trm2 *= z3 / d2;
                s2 += trm2;
                atrm *= az3 / ad;
                d1 += ak;
                d2 += bk;
                ad = if d1 > d2 { d2 } else { d1 };
                if atrm < tol * ad {
                    break;
                }
                ak += 18.0;
                bk += 18.0;
            }
        }
        if id != 1 {
            ai = s1 * c1 - z * s2 * c2;
            if kode == 1 {
                return (ai.into(), nz, ierr);
            }
            let zta = z * z.sqrt() * tth;
            ai *= zta.exp();
            return (ai.into(), nz, ierr);
        }
        ai = -s2 * c2;
        if az > tol {
            ai += z * z * s1 * c1 / (1.0 + fid);
        }
        if kode == 1 {
            return (ai.into(), nz, ierr);
        }
        let zta = z * z.sqrt() * tth;
        return ((ai * zta.exp()).into(), nz, ierr);
    }

    // Case for |z| > 1.0
    let fnu = (1.0 + fid) / 3.0;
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
    let alaz = az.ln();

    // Test for range
    aa = 0.5 / tol;
    let bb = f64::from(i32::MAX) * 0.5;
    aa = aa.min(bb);
    aa = aa.powf(tth);
    // ierr = 4 gate: unclamped `0.5 / tol`, as the pinned amos.h (amos.h:895-901); see
    // the module docs in `mod.rs` ("Range gates").
    if az > (0.5 / tol).powf(tth) {
        return (Complex::new(0.0, 0.0), 0, 4);
    }
    aa = aa.sqrt();
    if az > aa {
        ierr = 3;
    }
    let csq = z.sqrt();
    let mut zta = z * csq * tth;

    // Re(zta) <= 0 when Re(z) < 0, especially when Im(z) is small
    let mut iflag = 0;
    let mut sfac = 1.0;
    let zi = z.im;
    let zr = z.re;
    let ak = zta.im;
    if zr < 0.0 {
        let bk = zta.re;
        let ck = -bk.abs();
        zta = c64(ck, ak);
    }
    if zi == 0.0 && zr <= 0.0 {
        zta = c64(0.0, ak);
    }
    aa = zta.re;
    let mut cy = [C64::ZERO; 1];
    if aa < 0.0 || zr <= 0.0 {
        if kode != 2 && aa <= -alim {
            aa = -aa + 0.25 * alaz;
            iflag = 1;
            sfac = tol;
            if aa > elim {
                return (ai.into(), 0, 2);
            }
        }
        let mr = if zi < 0.0 { -1 } else { 1 };
        let nn = acai(zta, fnu, kode, mr, 1, &mut cy, rl, tol, elim, alim);
        if nn < 0 {
            if nn == -1 {
                return (Complex::new(0.0, 0.0), 0, 2);
            } else {
                return (Complex::new(0.0, 0.0), 0, 5);
            }
        }
        nz += nn;
    } else {
        if kode != 2 && aa >= alim {
            aa = -aa - 0.25 * alaz;
            iflag = 2;
            sfac = 1.0 / tol;
            if aa < -elim {
                return (Complex::new(0.0, 0.0), 1, ierr);
            }
        }
        nz = bknu(zta, fnu, kode, 1, &mut cy, tol, elim, alim);
    }
    let mut s1 = cy[0] * coef;

    if iflag == 0 {
        if id != 1 {
            return ((csq * s1).into(), nz, ierr);
        }
        return ((-z * s1).into(), nz, ierr);
    }
    s1 *= sfac;
    if id != 1 {
        s1 *= csq;
        return ((s1 / sfac).into(), nz, ierr);
    }
    s1 *= -z;
    ((s1 / sfac).into(), nz, ierr)
}

/// Compute the complex Airy function `Bi(z)` (`id = 0`) or `Bi'(z)` (`id = 1`),
/// unscaled (`kode = 1`) or exponentially scaled by `exp(-|Re(zeta)|)` (`kode = 2`),
/// where `zeta = (2/3) * z^(3/2)`.
///
/// Returns `(bi, ierr)`.
pub(crate) fn biry(z: Complex<f64>, id: i32, kode: i32) -> (Complex<f64>, i32) {
    let mut z = C64::from(z);
    let mut cy = [C64::ZERO; 2];
    let tth = 2.0 / 3.0;
    let c1 = 0.614926627446000735150922369; // 1/( 3**(1/6) Gamma(2/3))
    let c2 = 0.448288357353826357914823710; // 3**(1/6) / Gamma(1/3)
    let coef = 0.577350269189625764509148780; // sqrt( 1 / 3)

    let mut ierr = 0;
    if !(0..=1).contains(&id) {
        ierr = 1;
    }
    if !(1..=2).contains(&kode) {
        ierr = 1;
    }
    if ierr != 0 {
        return (Complex::new(0.0, 0.0), ierr);
    }
    if z.im == 0.0 {
        z = c64(z.re, 0.0);
    }
    let az = z.abs();
    let tol = RTOL_MIN;
    let fid = f64::from(id);

    if az <= 1.0 {
        // Power series for |z| <= 1.
        let mut s1 = C64::ONE;
        let mut s2 = C64::ONE;
        if az < tol {
            let aa = c1 * (1.0 - fid) + fid * c2;
            return (Complex::new(aa, 0.0), ierr);
        }
        let aa = az * az;
        if aa >= tol / az {
            let mut trm1 = C64::ONE;
            let mut trm2 = C64::ONE;
            let mut atrm = 1.0;
            let z3 = z * z * z;
            let az3 = az * aa;
            let mut ak = 2.0 + fid;
            let mut bk = 3.0 - fid - fid;
            let ck = 4.0 - fid;
            let dk = 3.0 + fid + fid;
            let mut d1 = ak * dk;
            let mut d2 = bk * ck;
            let mut ad = d1.min(d2);
            ak = 24.0 + 9.0 * fid;
            bk = 30.0 - 9.0 * fid;
            for _ in 1..26 {
                trm1 *= z3 / d1;
                s1 += trm1;
                trm2 *= z3 / d2;
                s2 += trm2;
                atrm *= az3 / ad;
                d1 += ak;
                d2 += bk;
                ad = d1.min(d2);
                if atrm < tol * ad {
                    break;
                }
                ak += 18.0;
                bk += 18.0;
            }
        }
        if id != 1 {
            let mut bi = s1 * c1 + z * s2 * c2;
            if kode == 1 {
                return (bi.into(), ierr);
            }
            let zta = z * z.sqrt() * tth;
            let aa = -zta.re.abs();
            bi *= aa.exp();
            return (bi.into(), ierr);
        }
        let mut bi = s2 * c2;
        if az > tol {
            bi += z * z * s1 * c1 / (1.0 + fid);
        }
        if kode == 1 {
            return (bi.into(), ierr);
        }
        let zta = z * z.sqrt() * tth;
        let aa = -zta.re.abs();
        bi *= aa.exp();
        return (bi.into(), ierr);
    }

    // Case for |z| > 1.0
    let mut fnu = (1.0 + fid) / 3.0;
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

    // Test for range
    aa = 0.5 / tol;
    let mut bb = f64::from(i32::MAX) * 0.5;
    aa = aa.min(bb);
    aa = aa.powf(tth);
    // ierr = 4 gate: unclamped `0.5 / tol`, as the pinned amos.h (amos.h:3033-3039); see
    // the module docs in `mod.rs` ("Range gates").
    if az > (0.5 / tol).powf(tth) {
        return (Complex::new(0.0, 0.0), 4);
    }
    aa = aa.sqrt();
    if az > aa {
        ierr = 3;
    }
    let csq = z.sqrt();
    let mut zta = z * csq * tth;

    // Re(zta) <= 0 when Re(z) < 0, especially when Im(z) is small
    let mut sfac = 1.0;
    let zi = z.im;
    let zr = z.re;
    let ak = zta.im;
    if zr < 0.0 {
        let bk = zta.re;
        let ck = -bk.abs();
        zta = c64(ck, ak);
    }
    if zi == 0.0 && zr <= 0.0 {
        zta = c64(0.0, ak);
    }
    aa = zta.re;
    if kode != 2 {
        bb = aa.abs();
        if bb >= alim {
            bb += 0.25 * az.ln();
            sfac = tol;
            if bb > elim {
                return (Complex::new(0.0, 0.0), 2);
            }
        }
    }
    let mut fmr = 0.0;
    if aa < 0.0 || zr <= 0.0 {
        fmr = PI;
        if zi < 0.0 {
            fmr = -PI;
        }
        zta = -zta;
    }

    let nz = binu(zta, fnu, kode, 1, &mut cy, rl, fnul, tol, elim, alim);
    if nz < 0 {
        if nz == -1 {
            ierr = 2;
        } else {
            ierr = 5;
        }
        return (Complex::new(0.0, 0.0), ierr);
    }
    aa = fmr * fnu;
    let z3 = C64::from(sfac);
    let mut s1 = cy[0] * c64(aa.cos(), aa.sin()) * z3;
    fnu = (2.0 - fid) / 3.0;
    let _nz = binu(zta, fnu, kode, 2, &mut cy, rl, fnul, tol, elim, alim);
    cy[0] *= z3;
    cy[1] *= z3;

    // Backward recur one step for orders -1/3 or -2/3
    let s2 = cy[0] * (fnu + fnu) / zta + cy[1];
    aa = fmr * (fnu - 1.0);
    s1 = (s1 + s2 * c64(aa.cos(), aa.sin())) * coef;
    if id != 1 {
        s1 *= csq;
        return ((s1 / sfac).into(), ierr);
    }
    s1 *= z;
    ((s1 / sfac).into(), ierr)
}
