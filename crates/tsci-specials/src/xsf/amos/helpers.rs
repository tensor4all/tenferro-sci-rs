//! AMOS internal helper routines (`acai`, `acon`, `asyi`, `binu`, `bknu`,
//! `gamln`, `mlri`, `kscl`, `rati`, `seri`, `s1s2`, `uchk`, `wrsk`).
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`include/xsf/cpu/amos/amos.h`),
//! SciPy's C++ translation (Copyright (C) 2024 SciPy developers, BSD-3-Clause)
//! of Donald E. Amos's Fortran package TOMS Algorithm 644 (Sandia Laboratories,
//! approved for unlimited release). See `LICENSE-NOTICE-amos` and
//! `LICENSE-BSD-3-Clause-xsf`.

use core::f64::consts::{FRAC_1_PI, PI};

use super::tables::{DGAMLN_CF, DGAMLN_GLN};
use super::uniform::{buni, uoik};
use super::{c64, C64, LOG10_2, RTOL_MIN, THRESHOLD_MIN};

#[allow(clippy::too_many_arguments)]
pub(super) fn acai(
    z: C64,
    fnu: f64,
    kode: i32,
    mr: i32,
    n: i32,
    y: &mut [C64],
    rl: f64,
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let mut nz = 0;
    let zn = -z;
    let az = z.abs();
    let nn = n;
    let dfnu = fnu + f64::from(n - 1);
    if az > 2.0 && az * az * 0.25 > dfnu + 1.0 {
        let nw = if az >= rl {
            asyi(zn, fnu, kode, nn, y, rl, tol, elim, alim)
        } else {
            mlri(zn, fnu, kode, nn, y, tol)
        };
        if nw < 0 {
            return if nw == -2 { -2 } else { -1 };
        }
    } else {
        seri(zn, fnu, kode, nn, y, tol, elim, alim);
    }

    let mut cy = [C64::ZERO; 2];
    let nw = bknu(zn, fnu, kode, 1, &mut cy, tol, elim, alim);
    if nw != 0 {
        return if nw == -2 { -2 } else { -1 };
    }
    let fmr = f64::from(mr);
    let sgn = if fmr < 0.0 { PI } else { -PI };
    let mut csgn = c64(0.0, sgn);
    if kode != 1 {
        let yy = -zn.im;
        let cpn = yy.cos();
        let spn = yy.sin();
        csgn *= c64(cpn, spn);
    }
    let inu = fnu as i32;
    let arg = (fnu - f64::from(inu)) * sgn;
    let cpn = arg.cos();
    let spn = arg.sin();
    let mut cspn = c64(cpn, spn);
    if inu % 2 == 1 {
        cspn = -cspn;
    }
    let mut c1 = cy[0];
    let mut c2 = y[0];
    if kode != 1 {
        let mut iuf = 0;
        let ascle = THRESHOLD_MIN / tol;
        let nw = s1s2(zn, &mut c1, &mut c2, ascle, alim, &mut iuf);
        nz += nw;
    }
    y[0] = cspn * c1 + csgn * c2;
    nz
}

#[allow(clippy::too_many_arguments)]
pub(super) fn acon(
    z: C64,
    fnu: f64,
    kode: i32,
    mr: i32,
    n: i32,
    y: &mut [C64],
    rl: f64,
    fnul: f64,
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let mut nz = 0;
    let zn = -z;
    let mut nn = n;
    let mut nw = binu(zn, fnu, kode, nn, y, rl, fnul, tol, elim, alim);
    if nw >= 0 {
        nn = n.min(2);
        let mut cy = [C64::ZERO; 2];
        nw = bknu(zn, fnu, kode, nn, &mut cy, tol, elim, alim);
        if nw == 0 {
            let mut s1 = cy[0];
            let fmr = f64::from(mr);
            let sgn = if fmr < 0.0 { PI } else { -PI };
            let mut csgn = c64(0.0, sgn);
            if kode != 1 {
                let yy = -zn.im;
                csgn *= c64(yy.cos(), yy.sin());
            }
            let inu = fnu as i32;
            let arg = (fnu - f64::from(inu)) * sgn;
            let mut cspn = c64(arg.cos(), arg.sin());
            if inu % 2 == 1 {
                cspn = -cspn;
            }
            let mut iuf = 0;
            let mut c1 = s1;
            let mut c2 = y[0];
            let ascle = THRESHOLD_MIN / tol;
            let mut sc1;
            let mut sc2 = C64::ZERO;
            if kode != 1 {
                nw = s1s2(zn, &mut c1, &mut c2, ascle, alim, &mut iuf);
                nz += nw;
            }
            y[0] = cspn * c1 + csgn * c2;
            if n == 1 {
                return nz;
            }
            cspn = -cspn;
            let mut s2 = cy[1];
            c1 = s2;
            c2 = y[1];
            if kode != 1 {
                nw = s1s2(zn, &mut c1, &mut c2, ascle, alim, &mut iuf);
                nz += nw;
                sc2 = c1;
            }
            y[1] = cspn * c1 + csgn * c2;
            if n == 2 {
                return nz;
            }
            cspn = -cspn;
            let rz = 2.0 / zn;
            let mut ck = (fnu + 1.0) * rz;

            // Scale near exponent extremes during recurrence on K functions
            let cscl = C64::from(1.0 / tol);
            let cscr = C64::from(tol);
            let css = [cscl, C64::ONE, cscr];
            let csr = [cscr, C64::ONE, cscl];
            let bry = [ascle, 1.0 / ascle, f64::MAX];
            let as2 = s2.abs();
            let mut kflag: usize = 2;
            if as2 <= bry[0] {
                kflag = 1;
            } else if as2 >= bry[1] {
                kflag = 3;
            }
            let mut bscle = bry[kflag - 1];
            s1 *= css[kflag - 1];
            s2 *= css[kflag - 1];
            let mut cs = csr[kflag - 1];
            for i in 3..=n {
                let mut st = s2;
                s2 = ck * s2 + s1;
                s1 = st;
                c1 = s2 * cs;
                st = c1;
                c2 = y[(i - 1) as usize];
                if kode != 1 && iuf >= 0 {
                    nw = s1s2(zn, &mut c1, &mut c2, ascle, alim, &mut iuf);
                    nz += nw;
                    sc1 = sc2;
                    sc2 = c1;
                    if iuf == 3 {
                        iuf = -4;
                        s1 = sc1 * css[kflag - 1];
                        s2 = sc2 * css[kflag - 1];
                        st = sc2;
                    }
                }
                y[(i - 1) as usize] = cspn * c1 + csgn * c2;
                ck += rz;
                cspn = -cspn;
                if kflag < 3 {
                    let c1r = c1.re.abs();
                    let c1i = c1.im.abs();
                    let c1m = c1r.max(c1i);
                    if c1m > bscle {
                        kflag += 1;
                        bscle = bry[kflag - 1];
                        s1 *= cs;
                        s2 = st;
                        s1 *= css[kflag - 1];
                        s2 *= css[kflag - 1];
                        cs = csr[kflag - 1];
                    }
                }
            }
            return nz;
        }
    }
    if nw == -2 {
        -2
    } else {
        -1
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn asyi(
    z: C64,
    fnu: f64,
    kode: i32,
    n: i32,
    y: &mut [C64],
    rl: f64,
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let nz = 0;
    let az = z.abs();
    let x = z.re;
    let arm = THRESHOLD_MIN;
    let rtr1 = arm.sqrt();
    let il = n.min(2);
    let dfnu = fnu + f64::from(n - il);

    // Overflow test
    let mut ak1 = ((0.5 * FRAC_1_PI) / z).sqrt();
    let mut cz = z;
    if kode == 2 {
        cz = c64(0.0, z.im);
    }
    let acz = cz.re;
    if acz.abs() <= elim {
        let dnu2 = dfnu + dfnu;
        let mut koded = 1;
        if !(acz.abs() > alim && n > 2) {
            koded = 0;
            ak1 *= cz.exp();
        }
        let mut fdn = 0.0;
        if dnu2 > rtr1 {
            fdn = dnu2 * dnu2;
        }
        let ez = z * 8.0;
        let aez = 8.0 * az;
        let s = tol / aez;
        let jl = (rl + rl) as i32 + 2;
        let yy = z.im;
        let mut p1 = C64::ZERO;
        if yy != 0.0 {
            let mut inu = fnu as i32;
            let arg = (fnu - f64::from(inu)) * PI;
            inu += n - il;
            let ak = -arg.sin();
            let mut bk = arg.cos();
            if yy < 0.0 {
                bk = -bk;
            }
            p1 = c64(ak, bk);
            if inu % 2 == 1 {
                p1 = -p1;
            }
        }
        for k in 1..=il {
            let mut sqk = fdn - 1.0;
            let atol = s * sqk.abs();
            let mut sgn = 1.0;
            let mut cs1 = C64::ONE;
            let mut cs2 = C64::ONE;
            let mut ck = C64::ONE;
            let mut ak = 0.0;
            let mut aa = 1.0;
            let mut bb = aez;
            let mut dk = ez;
            let mut converged = false;
            for _j in 1..=jl {
                ck *= sqk / dk;
                cs2 += ck;
                sgn = -sgn;
                cs1 += ck * sgn;
                dk += ez;
                aa *= sqk.abs() / bb;
                bb += aez;
                ak += 8.0;
                sqk -= ak;
                if aa <= atol {
                    converged = true;
                    break;
                }
            }
            if !converged && aa > atol {
                return -2;
            }

            let mut s2 = cs1;
            if x + x < elim {
                s2 += p1 * cs2 * (-z - z).exp();
            }
            fdn += 8.0 * dfnu + 4.0;
            p1 = -p1;
            let m = n - il + k;
            y[(m - 1) as usize] = s2 * ak1;
        }
        if n <= 2 {
            return nz;
        }
        let nn = n;
        let mut k = nn - 2;
        let mut ak = f64::from(k);
        let rz = 2.0 / z;
        for _i in 3..=nn {
            let ku = k as usize;
            y[ku - 1] = (ak + fnu) * rz * y[ku] + y[ku + 1];
            ak -= 1.0;
            k -= 1;
        }
        if koded == 0 {
            return nz;
        }
        let ck = cz.exp();
        for item in y.iter_mut().take(nn as usize) {
            *item *= ck;
        }
        return nz;
    }
    -1
}

#[allow(clippy::too_many_arguments)]
pub(super) fn binu(
    z: C64,
    fnu: f64,
    kode: i32,
    n: i32,
    cy: &mut [C64],
    rl: f64,
    fnul: f64,
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let mut cw = [C64::ZERO; 2];
    let mut nz = 0;
    let az = z.abs();
    let mut nn = n;
    let mut dfnu = fnu + f64::from(n - 1);
    if az <= 2.0 || az * az * 0.25 <= dfnu + 1.0 {
        let nw = seri(z, fnu, kode, nn, cy, tol, elim, alim);
        let inw = nw.abs();
        nz += inw;
        nn -= inw;
        if nn == 0 || nw >= 0 {
            return nz;
        }
        dfnu = fnu + f64::from(nn - 1);
    }

    if az < rl {
        if dfnu <= 1.0 {
            let nw = mlri(z, fnu, kode, nn, cy, tol);
            if nw < 0 {
                return if nw == -2 { -2 } else { -1 };
            }
            return nz;
        }
    } else if dfnu <= 1.0 || az + az >= dfnu * dfnu {
        let nw = asyi(z, fnu, kode, nn, cy, rl, tol, elim, alim);
        if nw < 0 {
            return if nw == -2 { -2 } else { -1 };
        }
        return nz;
    }

    // Overflow and underflow test on I sequence for Miller algorithm
    let nw = uoik(z, fnu, kode, 1, nn, cy, tol, elim, alim);
    if nw < 0 {
        return if nw == -2 { -2 } else { -1 };
    }
    nz += nw;
    nn -= nw;
    if nn == 0 {
        return nz;
    }
    dfnu = fnu + f64::from(nn - 1);
    if dfnu > fnul || az > fnul {
        let mut nui = (fnul - dfnu).max(-1.0) as i32 + 1;
        nui = nui.max(0);
        let mut nlast = 0;
        let nw = buni(z, fnu, kode, nn, cy, nui, &mut nlast, fnul, tol, elim, alim);
        if nw < 0 {
            return if nw == -2 { -2 } else { -1 };
        }
        nz += nw;
        if nlast == 0 {
            return nz;
        }
        nn = nlast;
    }
    if az <= rl {
        let nw = mlri(z, fnu, kode, nn, cy, tol);
        if nw < 0 {
            return if nw == -2 { -2 } else { -1 };
        }
        return nz;
    }

    // Miller algorithm normalized by the Wronskian
    let nw = uoik(z, fnu, kode, 2, 2, &mut cw, tol, elim, alim);
    if nw < 0 {
        nz = nn;
        for item in cy.iter_mut().take(nn as usize) {
            *item = C64::ZERO;
        }
        return nz;
    }
    if nw > 0 {
        return -1;
    }
    let nw = wrsk(z, fnu, kode, nn, cy, &mut cw, tol, elim, alim);
    if nw < 0 {
        return if nw == -2 { -2 } else { -1 };
    }
    nz
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bknu(
    z: C64,
    fnu: f64,
    kode: i32,
    n: i32,
    y: &mut [C64],
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    enum State {
        L100,
        L110,
        L130,
        L140,
        L160,
        L180,
        L190,
    }

    let kmax = 30;
    let r1 = 2.0;
    let rthpi = 1.25331413731550025;
    let spi = 1.90985931710274403;
    let fpi = 1.89769999331517738;
    let tth = 2.0 / 3.0;
    let cc = [
        5.77215664901532861e-01,
        -4.20026350340952355e-02,
        -4.21977345555443367e-02,
        7.21894324666309954e-03,
        -2.15241674114950973e-04,
        -2.01348547807882387e-05,
        1.13302723198169588e-06,
        6.11609510448141582e-09,
    ];

    let xx = z.re;
    let yy = z.im;
    let caz = z.abs();
    let cscl = C64::from(1.0 / tol);
    let crsc = C64::from(tol);
    let css = [cscl, C64::ONE, crsc];
    let csr = [crsc, C64::ONE, cscl];
    let bry = [THRESHOLD_MIN / tol, tol / THRESHOLD_MIN, f64::MAX];
    let mut nz = 0;
    let mut iflag = 0;
    let koded = kode;
    let rz = 2.0 / z;
    let mut inu = (fnu + 0.5) as i32;
    let dnu = fnu - f64::from(inu);
    let mut s1;
    let mut s2;
    let mut ck = C64::ZERO;
    let mut dnu2 = 0.0;
    let mut kflag: usize;
    let mut zd = z;
    let mut cy = [C64::ZERO; 2];
    let mut inub = 1;
    let mut kk = 0;
    let mut i_l160 = 1;
    let mut j_l160 = 2;

    let mut state: State;

    'entry: {
        if dnu.abs() != 0.5 {
            if dnu.abs() > tol {
                dnu2 = dnu * dnu;
            }
            if caz <= r1 {
                // Series for |z| <= r1
                let mut fc = 1.0;
                let mut smu = rz.ln();
                let fmu = smu * dnu;
                let csh = fmu.sinh();
                let cch = fmu.cosh();
                if dnu != 0.0 {
                    fc = dnu * PI;
                    fc *= 1.0 / fc.sin();
                    smu = csh / dnu;
                }
                let a2 = 1.0 + dnu;
                let t2 = (-gamln(a2)).exp();
                let t1 = 1.0 / (t2 * fc);
                let g1 = if dnu.abs() <= 0.1 {
                    let mut ak = 1.0;
                    let mut s = cc[0];
                    for &c in &cc[1..8] {
                        ak *= dnu2;
                        let tm = c * ak;
                        s += tm;
                        if tm.abs() < tol {
                            break;
                        }
                    }
                    -s
                } else {
                    (t1 - t2) / (dnu + dnu)
                };
                let g2 = 0.5 * (t1 + t2);
                let mut f = fc * (g1 * cch + smu * g2);
                let pt = fmu.exp();
                let mut p = (0.5 / t2) * pt;
                let mut q = (0.5 / t1) / pt;
                s1 = f;
                s2 = p;
                let mut ak = 1.0;
                let mut a1 = 1.0;
                ck = C64::ONE;
                let mut bk = 1.0 - dnu2;
                if inu <= 0 && n <= 1 {
                    if caz >= tol {
                        let cz = z * z * 0.25;
                        let t1 = 0.25 * caz * caz;
                        loop {
                            f = (f * ak + p + q) / bk;
                            p /= ak - dnu;
                            q /= ak + dnu;
                            let rk = 1.0 / ak;
                            ck *= cz * rk;
                            s1 += ck * f;
                            a1 *= t1 * rk;
                            bk += ak + ak + 1.0;
                            ak += 1.0;
                            if a1 <= tol {
                                break;
                            }
                        }
                    }
                    y[0] = s1;
                    if koded == 1 {
                        return nz;
                    }
                    y[0] = s1 * z.exp();
                    return nz;
                }
                if caz >= tol {
                    let cz = z * z * 0.25;
                    let t1 = 0.25 * caz * caz;
                    loop {
                        f = (f * ak + p + q) / bk;
                        p *= 1.0 / (ak - dnu);
                        q *= 1.0 / (ak + dnu);
                        let rk = 1.0 / ak;
                        ck *= cz * rk;
                        s1 += ck * f;
                        s2 += ck * (p - f * ak);
                        a1 *= t1 * rk;
                        bk += ak + ak + 1.0;
                        ak += 1.0;
                        if a1 <= tol {
                            break;
                        }
                    }
                }
                kflag = 2;
                let bk = smu.re;
                let a1 = fnu + 1.0;
                let ak = a1 * bk.abs();
                if ak > alim {
                    kflag = 3;
                }
                let p2 = s2 * css[kflag - 1];
                s2 = p2 * rz;
                s1 *= css[kflag - 1];
                if koded != 1 {
                    let f = z.exp();
                    s1 *= f;
                    s2 *= f;
                }
                state = State::L100;
                break 'entry;
            }
        }

        let mut coef = rthpi / z.sqrt();
        kflag = 2;
        if koded != 2 {
            if xx > alim {
                iflag = 1;
                kflag = 2;
            } else {
                let a1 = (-xx).exp() * css[kflag - 1].re;
                let pt = a1 * c64(yy.cos(), -yy.sin());
                coef *= pt;
            }
        }

        if dnu.abs() == 0.5 {
            s1 = coef;
            s2 = coef;
            state = State::L100;
            break 'entry;
        }

        let mut ak = (PI * dnu).cos().abs();
        if ak == 0.0 {
            s1 = coef;
            s2 = coef;
            state = State::L100;
            break 'entry;
        }
        let mut fhs = (0.25 - dnu2).abs();
        if fhs == 0.0 {
            s1 = coef;
            s2 = coef;
            state = State::L100;
            break 'entry;
        }

        let mut t1 =
            f64::from((f64::MANTISSA_DIGITS - 1) as i32) * LOG10_2 * (10.0_f64.ln() / 2.0_f64.ln());
        t1 = t1.clamp(12.0, 60.0);
        let t2 = tth * t1 - 6.0;
        t1 = yy.atan2(xx).abs();
        let mut fk;
        if t2 <= caz {
            let etest = ak / (PI * caz * tol);
            fk = 1.0;
            if etest >= 1.0 {
                let mut fks = 2.0;
                let mut rk = caz + caz + 2.0;
                let mut a1 = 0.0;
                let mut a2 = 1.0;
                let mut found = false;
                for _i in 1..=kmax {
                    let ak_step = fhs / fks;
                    let bk = rk / (fk + 1.0);
                    let tm = a2;
                    a2 = bk * a2 - ak_step * a1;
                    a1 = tm;
                    rk += 2.0;
                    fks += fk + fk + 2.0;
                    fhs += fk + fk;
                    fk += 1.0;
                    let tm = a2.abs() * fk;
                    if etest < tm {
                        found = true;
                        break;
                    }
                }
                if !found {
                    return -2;
                }
                fk += spi * t1 * (t2 / caz).sqrt();
                fhs = (0.25 - dnu2).abs();
            }
        } else {
            let a2 = caz.sqrt();
            ak *= fpi / (tol * a2.sqrt());
            let aa = 3.0 * t1 / (1.0 + caz);
            let bb = 14.7 * t1 / (28.0 + caz);
            ak = (ak.ln() + caz * aa.cos() / (1.0 + 0.008 * caz)) / bb.cos();
            fk = 0.12125 * ak * ak / caz + 1.5;
        }

        // L80: Backward recurrence loop for Miller algorithm
        let k = fk as i32;
        fk = f64::from(k);
        let mut fks = fk * fk;
        let mut p1 = C64::ZERO;
        let mut p2 = C64::from(tol);
        let mut cs = p2;
        for _i in 1..=k {
            let a1 = fks - fk;
            let a2 = (fks + fk) / (a1 + fhs);
            let rk = 2.0 / (fk + 1.0);
            let t1 = (fk + xx) * rk;
            let t2 = yy * rk;
            let pt = p2;
            p2 = (p2 * c64(t1, t2) - p1) * a2;
            p1 = pt;
            cs += p2;
            fks = a1 - fk + 1.0;
            fk -= 1.0;
        }

        let tm = cs.abs();
        let pt = C64::from(1.0 / tm);
        s1 = pt * p2;
        cs = cs.conj() * pt;
        s1 *= coef * cs;
        if inu <= 0 && n <= 1 {
            s2 = C64::ZERO;
            zd = z;
            state = if iflag == 1 { State::L190 } else { State::L130 };
            break 'entry;
        }

        let tm = p2.abs();
        let pt = C64::from(1.0 / tm);
        p1 = pt * p1;
        p2 = p2.conj() * pt;
        let pt = p1 * p2;
        s2 = s1 * (1.0 + (dnu + 0.5 - pt) / z);
        state = State::L100;
    }

    loop {
        match state {
            State::L100 => {
                ck = (dnu + 1.0) * rz;
                if n == 1 {
                    inu -= 1;
                }
                if inu <= 0 {
                    if n <= 1 {
                        s1 = s2;
                    }
                    zd = z;
                    state = if iflag == 1 { State::L190 } else { State::L130 };
                } else {
                    inub = 1;
                    state = if iflag == 1 { State::L160 } else { State::L110 };
                }
            }
            State::L110 => {
                let mut p1 = csr[kflag - 1];
                let mut ascle = bry[kflag - 1];
                for _i in inub..=inu {
                    let st = s2;
                    s2 = ck * s2 + s1;
                    s1 = st;
                    ck += rz;
                    if kflag < 3 {
                        let p2 = s2 * p1;
                        let p2m = p2.re.abs().max(p2.im.abs());
                        if p2m > ascle {
                            kflag += 1;
                            ascle = bry[kflag - 1];
                            s1 *= p1;
                            s2 = p2;
                            s1 *= css[kflag - 1];
                            s2 *= css[kflag - 1];
                            p1 = csr[kflag - 1];
                        }
                    }
                }
                if n == 1 {
                    s1 = s2;
                }
                state = State::L130;
            }
            State::L130 => {
                y[0] = s1 * csr[kflag - 1];
                if n == 1 {
                    return nz;
                }
                y[1] = s2 * csr[kflag - 1];
                if n == 2 {
                    return nz;
                }
                kk = 2;
                state = State::L140;
            }
            State::L140 => {
                kk += 1;
                if kk > n {
                    return nz;
                }
                let mut p1 = csr[kflag - 1];
                let mut ascle = bry[kflag - 1];
                for i in kk..=n {
                    let mut p2 = s2;
                    s2 = ck * s2 + s1;
                    s1 = p2;
                    ck += rz;
                    p2 = s2 * p1;
                    y[(i - 1) as usize] = p2;
                    if kflag < 3 {
                        let p2m = p2.re.abs().max(p2.im.abs());
                        if p2m > ascle {
                            kflag += 1;
                            ascle = bry[kflag - 1];
                            s1 *= p1;
                            s2 = p2;
                            s1 *= css[kflag - 1];
                            s2 *= css[kflag - 1];
                            p1 = csr[kflag - 1];
                        }
                    }
                }
                return nz;
            }
            State::L160 => {
                let elm = (-elim).exp();
                let ascle = bry[0];
                zd = z;
                let mut xd = xx;
                let yd = yy;
                let mut ic = -1;
                j_l160 = 2;
                let mut jumped_l180 = false;
                for i in 1..=inu {
                    let st = s2;
                    s2 = ck * s2 + s1;
                    s1 = st;
                    ck += rz;
                    let as_val = s2.abs();
                    let alas = as_val.ln();
                    let p2r = alas - xd;
                    if p2r >= -elim {
                        let p2 = -zd + s2.ln();
                        let p2r = p2.re;
                        let p2i = p2.im;
                        let p2m = p2r.exp() / tol;
                        let p1 = p2m * c64(p2i.cos(), p2i.sin());
                        if uchk(p1, ascle, tol) == 0 {
                            j_l160 = 3 - j_l160;
                            cy[(j_l160 - 1) as usize] = p1;
                            if ic == i - 1 {
                                i_l160 = i;
                                jumped_l180 = true;
                                break;
                            }
                            ic = i;
                            continue;
                        }
                    }
                    if alas >= 0.5 * elim {
                        xd -= elim;
                        s1 *= elm;
                        s2 *= elm;
                        zd = c64(xd, yd);
                    }
                }
                if jumped_l180 {
                    state = State::L180;
                } else {
                    if n == 1 {
                        s1 = s2;
                    }
                    state = State::L190;
                }
            }
            State::L180 => {
                kflag = 1;
                inub = i_l160 + 1;
                s2 = cy[(j_l160 - 1) as usize];
                j_l160 = 3 - j_l160;
                s1 = cy[(j_l160 - 1) as usize];
                if inub <= inu {
                    state = State::L110;
                } else {
                    if n == 1 {
                        s1 = s2;
                    }
                    state = State::L130;
                }
            }
            State::L190 => {
                y[0] = s1;
                if n != 1 {
                    y[1] = s2;
                }
                let mut ascle = bry[0];
                nz = kscl(zd, fnu, n, y, rz, &mut ascle, tol, elim);
                inu = n - nz;
                if inu <= 0 {
                    return nz;
                }
                kk = nz + 1;
                s1 = y[(kk - 1) as usize];
                y[(kk - 1) as usize] = s1 * csr[0];
                if inu == 1 {
                    return nz;
                }
                kk = nz + 2;
                s2 = y[(kk - 1) as usize];
                y[(kk - 1) as usize] = s2 * csr[0];
                if inu == 2 {
                    return nz;
                }
                let t2 = fnu + f64::from(kk - 1);
                ck = t2 * rz;
                kflag = 1;
                state = State::L140;
            }
        }
    }
}

pub(super) fn gamln(z: f64) -> f64 {
    const CON: f64 = 1.83787706640934548; // ln(2 * pi)
    let mut nz = 0;
    if z > 0.0 {
        if z <= 101.0 {
            nz = z as i32;
            let fz = z - f64::from(nz);
            if fz <= 0.0 && nz <= 100 {
                return DGAMLN_GLN[(nz - 1) as usize];
            }
        }
        let wdtol = RTOL_MIN;
        let i1m = f64::MANTISSA_DIGITS as i32;
        let rln = LOG10_2 * f64::from(i1m);
        let fln = rln.clamp(3.0, 20.0) - 3.0;
        let zm = 1.8 + 0.3875 * fln;
        let mz = (zm as i32) + 1;
        let zmin = f64::from(mz);
        let mut zdmy = z;
        let mut zinc = 0.0;
        if z < zmin {
            zinc = zmin - f64::from(nz);
            zdmy = z + zinc;
        }
        let mut zp = 1.0 / zdmy;
        let t1 = DGAMLN_CF[0] * zp;
        let mut s = t1;
        if zp >= wdtol {
            let zsq = zp * zp;
            let tst = t1 * wdtol;
            for &cf in &DGAMLN_CF[1..22] {
                zp *= zsq;
                let trm = cf * zp;
                if trm.abs() < tst {
                    break;
                }
                s += trm;
            }
        }

        if zinc == 0.0 {
            let tlg = z.ln();
            return z * (tlg - 1.0) + 0.5 * (CON - tlg) + s;
        }
        zp = 1.0;
        nz = zinc as i32;
        for i in 0..nz {
            zp *= z + f64::from(i);
        }
        let tlg = zdmy.ln();
        return zdmy * (tlg - 1.0) - zp.ln() + 0.5 * (CON - tlg) + s;
    }
    f64::NAN
}

pub(super) fn mlri(z: C64, fnu: f64, kode: i32, n: i32, y: &mut [C64], tol: f64) -> i32 {
    let scle = f64::MIN_POSITIVE / tol;
    let nz = 0;
    let az = z.abs();
    let x = z.re;
    let iaz = az as i32;
    let ifnu = fnu as i32;
    let inu = ifnu + n - 1;
    let mut at = f64::from(iaz + 1);
    let mut ck = at / z;
    let rz = 2.0 / z;
    let mut p1 = C64::ZERO;
    let mut p2 = C64::ONE;
    let mut ack = (at + 1.0) / az;
    let mut rho = ack + (ack * ack - 1.0).sqrt();
    let rho2 = rho * rho;
    let mut tst = (rho2 + rho2) / ((rho2 - 1.0) * (rho - 1.0));
    tst /= tol;

    // Compute relative truncation error index for series
    let mut ak = at;
    let mut i_end = 0;
    for i in 1..=80 {
        let pt = p2;
        p2 = p1 - ck * p2;
        p1 = pt;
        ck += rz;
        let ap = p2.abs();
        if ap > tst * ak * ak {
            i_end = i;
            break;
        }
        ak += 1.0;
        if i == 80 {
            return -2;
        }
    }
    i_end += 1;

    let mut k_end = 0;
    if inu >= iaz {
        p1 = C64::ZERO;
        p2 = C64::ONE;
        at = f64::from(inu + 1);
        ck = at / z;
        ack = at / az;
        tst = (ack / tol).sqrt();
        let mut itime = 1;
        for k in 1..=80 {
            let pt = p2;
            p2 = p1 - ck * p2;
            p1 = pt;
            ck += rz;
            let ap = p2.abs();
            if ap >= tst {
                if itime == 2 {
                    k_end = k;
                    break;
                }
                ack = ck.abs();
                let flam = ack + (ack * ack - 1.0).sqrt();
                let fkap = ap / p1.abs();
                rho = flam.min(fkap);
                tst *= (rho / (rho * rho - 1.0)).sqrt();
                itime = 2;
            }
            if k == 80 {
                return -2;
            }
        }
    }

    // Backward recurrence and sum normalizing relation
    k_end += 1;
    let kk = (i_end + iaz).max(k_end + inu);
    let mut fkk = f64::from(kk);
    p1 = C64::ZERO;
    p2 = C64::from(scle);
    let fnf = fnu - f64::from(ifnu);
    let tfnf = fnf + fnf;
    let mut bk = gamln(fkk + tfnf + 1.0) - gamln(fkk + 1.0) - gamln(tfnf + 1.0);
    bk = bk.exp();
    let mut sum = C64::ZERO;
    let km = kk - inu;
    for _i in 1..=km {
        let pt = p2;
        p2 = p1 + (fkk + fnf) * rz * p2;
        p1 = pt;
        ak = 1.0 - tfnf / (fkk + tfnf);
        ack = bk * ak;
        sum += (ack + bk) * p1;
        bk = ack;
        fkk -= 1.0;
    }
    y[(n - 1) as usize] = p2;
    if n != 1 {
        for i in 2..=n {
            let pt = p2;
            p2 = p1 + (fkk + fnf) * rz * p2;
            p1 = pt;
            ak = 1.0 - tfnf / (fkk + tfnf);
            ack = bk * ak;
            sum += (ack + bk) * p1;
            bk = ack;
            fkk -= 1.0;
            let m = n - i + 1;
            y[(m - 1) as usize] = p2;
        }
    }
    if ifnu > 0 {
        for _i in 1..=ifnu {
            let pt = p2;
            p2 = p1 + (fkk + fnf) * rz * p2;
            p1 = pt;
            ak = 1.0 - tfnf / (fkk + tfnf);
            ack = bk * ak;
            sum += (ack + bk) * p1;
            bk = ack;
            fkk -= 1.0;
        }
    }
    let mut pt = z;
    if kode == 2 {
        pt -= x;
    }
    p1 = -fnf * rz.ln() + pt;
    let mut ap = gamln(1.0 + fnf);
    pt = p1 - ap;

    p2 += sum;
    ap = p2.abs();
    p1 = C64::from(1.0 / ap);
    ck = pt.exp() * p1;
    pt = p2.conj() * p1;
    let cnorm = ck * pt;
    for item in y.iter_mut().take(n as usize) {
        *item *= cnorm;
    }
    nz
}

#[allow(clippy::too_many_arguments)]
pub(super) fn kscl(
    zr: C64,
    fnu: f64,
    n: i32,
    y: &mut [C64],
    rz: C64,
    ascle: &mut f64,
    tol: f64,
    elim: f64,
) -> i32 {
    let mut cy = [C64::ZERO; 2];
    let mut nz = 0;
    let mut ic = 0;
    let nn = n.min(2);
    let elm = (-elim).exp();
    let mut xx = zr.re;

    for i in 1..=nn {
        let s1 = y[(i - 1) as usize];
        cy[(i - 1) as usize] = s1;
        let as_val = s1.abs();
        let acs = -zr.re + as_val.ln();
        nz += 1;
        y[(i - 1) as usize] = C64::ZERO;
        if acs < -elim {
            continue;
        }
        let mut cs = -zr + s1.ln();
        cs = (cs.re.exp() / tol) * c64(cs.im.cos(), cs.im.sin());
        if uchk(cs, *ascle, tol) == 0 {
            y[(i - 1) as usize] = cs;
            nz -= 1;
            ic = i;
        }
    }
    if n == 1 {
        return nz;
    }
    if ic <= 1 {
        y[0] = C64::ZERO;
        nz = 2;
    }
    if n == 2 {
        return nz;
    }
    if nz == 0 {
        return nz;
    }

    let fn_val = fnu + 1.0;
    let mut ck = fn_val * rz;
    let mut s1 = cy[0];
    let mut s2 = cy[1];
    let zri = zr.im;
    let mut zd = zr;
    for i in 3..=n {
        let kk = i;
        let mut cs = s2;
        s2 *= ck;
        s2 += s1;
        s1 = cs;
        ck += rz;
        let as_val = s2.abs();
        let alas = as_val.ln();
        let acs = alas - xx;
        y[(i - 1) as usize] = C64::ZERO;
        if acs >= -elim {
            cs = s2.ln();
            cs -= zd;
            cs = (cs.re.exp() / tol) * c64(cs.im.cos(), cs.im.sin());
            if uchk(cs, *ascle, tol) == 0 {
                y[(i - 1) as usize] = cs;
                if ic == kk - 1 {
                    nz = kk - 2;
                    for item in y.iter_mut().take(nz as usize) {
                        *item = C64::ZERO;
                    }
                    return nz;
                }
                ic = kk;
                continue;
            }
        }
        if alas >= 0.5 * elim {
            xx -= elim;
            zd = c64(xx, zri);
            s1 *= elm;
            s2 *= elm;
        }
    }
    nz = n;
    if ic == n {
        nz = n - 1;
    }
    for item in y.iter_mut().take(nz as usize) {
        *item = C64::ZERO;
    }
    nz
}

pub(super) fn rati(z: C64, fnu: f64, n: i32, cy: &mut [C64], tol: f64) {
    let az = z.abs();
    let inu = fnu as i32;
    let idnu = inu + n - 1;
    let fdnu = f64::from(idnu);
    let magz = az as i32;
    let amagz = f64::from(magz + 1);
    let fnup = amagz.max(fdnu);
    let mut id = idnu - magz - 1;
    let mut itime = 1;
    let mut k = 1;
    let rz = 2.0 / z;
    let mut t1 = fnup * rz;
    let mut p2 = -t1;
    let mut p1 = C64::ONE;
    t1 += rz;
    if id > 0 {
        id = 0;
    }
    let mut ap2 = p2.abs();
    let mut ap1 = p1.abs();

    let arg = (ap2 + ap2) / (ap1 * tol);
    let test1 = arg.sqrt();
    let mut test = test1;
    let rap1 = 1.0 / ap1;
    p1 *= rap1;
    p2 *= rap1;
    ap2 *= rap1;

    loop {
        k += 1;
        ap1 = ap2;
        let pt = p2;
        p2 = p1 - t1 * p2;
        p1 = pt;
        t1 += rz;
        ap2 = p2.abs();
        if ap1 > test {
            break;
        }
        if itime != 2 {
            let ak = t1.abs() * 0.5;
            let flam = ak + (ak * ak - 1.0).sqrt();
            let rho = (ap2 / ap1).min(flam);
            test = test1 * (rho / (rho * rho - 1.0)).sqrt();
            itime = 2;
        }
    }
    let kk = k + 1 - id;
    let ak = f64::from(kk);
    let dfnu = fnu + f64::from(n - 1);
    let mut cdfnu = C64::from(dfnu);
    t1 = C64::from(ak);
    p1 = C64::from(1.0 / ap2);
    p2 = C64::ZERO;

    for _i in 1..=kk {
        let pt = p1;
        p1 = rz * (cdfnu + t1) * p1 + p2;
        p2 = pt;
        t1 -= 1.0;
    }

    if p1 == C64::ZERO {
        p1 = c64(tol, tol);
    }

    cy[(n - 1) as usize] = p2 / p1;
    if n == 1 {
        return;
    }
    let mut k = n - 1;
    let ak = f64::from(k);
    t1 = C64::from(ak);
    cdfnu = fnu * rz;

    for _i in 2..=n {
        let mut pt = cdfnu + t1 * rz + cy[k as usize];
        if pt == C64::ZERO {
            pt = c64(tol, tol);
        }
        cy[(k - 1) as usize] = 1.0 / pt;
        t1 -= 1.0;
        k -= 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn seri(
    z: C64,
    fnu: f64,
    kode: i32,
    n: i32,
    y: &mut [C64],
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let mut nz = 0;
    let az = z.abs();
    // `z == 0` returns `nz = 0` (Fortran ZSERI label 160 and the pinned
    // amos.h:4325-4337 alike); only `0 < |z| < arm` reports `nz = n - (fnu == 0)`.
    if az == 0.0 {
        y[0] = if fnu == 0.0 { C64::ONE } else { C64::ZERO };
        if n == 1 {
            return nz;
        }
        for item in y.iter_mut().take(n as usize).skip(1) {
            *item = C64::ZERO;
        }
        return nz;
    }
    let x = z.re;
    let arm = THRESHOLD_MIN;
    let rtr1 = arm.sqrt();
    let mut crsc = C64::ONE;
    let mut iflag = 0;
    if az >= arm {
        let half_z = 0.5 * z;
        let cz = if az > rtr1 {
            half_z * half_z
        } else {
            C64::ZERO
        };
        let acz = cz.abs();
        let mut nn = n;
        let ck = half_z.ln();
        let mut ascle = 0.0;
        let mut ss = 0.0;
        let mut w = [C64::ZERO; 2];

        loop {
            // L10
            let mut dfnu = fnu + f64::from(nn - 1);
            let mut fnup = dfnu + 1.0;
            let mut ak1 = ck * dfnu;
            let ak_gam = gamln(fnup);
            ak1 -= ak_gam;
            if kode == 2 {
                ak1 -= x;
            }
            let rak1 = ak1.re;

            let mut underflowed = false;
            if rak1 > -elim {
                // L30
                if rak1 <= -alim {
                    iflag = 1;
                    ss = 1.0 / tol;
                    crsc = C64::from(tol);
                    ascle = arm * ss;
                }
                let ak_im = ak1.im;
                let mut aa = rak1.exp();
                if iflag == 1 {
                    aa *= ss;
                }
                let mut coef = aa * c64(ak_im.cos(), ak_im.sin());
                let atol = tol * acz / fnup;
                let il = nn.min(2);
                for i in 1..=il {
                    dfnu = fnu + f64::from(nn - i);
                    fnup = dfnu + 1.0;
                    let mut s1 = C64::ONE;
                    if acz >= tol * fnup {
                        let mut ak1_term = C64::ONE;
                        let mut ak_step = fnup + 2.0;
                        let mut s = fnup;
                        let mut aa_term = 2.0;
                        loop {
                            let rs = 1.0 / s;
                            ak1_term *= cz;
                            ak1_term *= rs;
                            s1 += ak1_term;
                            s += ak_step;
                            ak_step += 2.0;
                            aa_term *= acz;
                            aa_term *= rs;
                            if aa_term <= atol {
                                break;
                            }
                        }
                    }
                    let s2 = s1 * coef;
                    w[(i - 1) as usize] = s2;
                    if iflag != 0 && uchk(s2, ascle, tol) != 0 {
                        underflowed = true;
                        break;
                    }
                    let m = nn - i + 1;
                    y[(m - 1) as usize] = s2 * crsc;
                    if i != il {
                        coef *= dfnu / half_z;
                    }
                }
                if !underflowed {
                    break;
                }
            }

            // L20
            nz += 1;
            y[(nn - 1) as usize] = C64::ZERO;
            if acz > dfnu {
                return -nz;
            }
            nn -= 1;
            if nn == 0 {
                return nz;
            }
        }

        if nn <= 2 {
            return nz;
        }
        let mut k = nn - 2;
        let mut ak = f64::from(k);
        let rz = 2.0 / z;
        let ib;
        if iflag == 1 {
            // L80: recur backward with scaled values
            let mut s1 = w[0];
            let mut s2 = w[1];
            let mut l_break = None;
            for l in 3..=nn {
                let mut ck_step = s2;
                s2 = s1 + (ak + fnu) * rz * s2;
                s1 = ck_step;
                ck_step = s2 * crsc;
                y[(k - 1) as usize] = ck_step;
                ak -= 1.0;
                k -= 1;
                if ck_step.abs() > ascle {
                    l_break = Some(l);
                    break;
                }
            }
            match l_break {
                Some(l) => {
                    ib = l + 1;
                    if ib > nn {
                        return nz;
                    }
                }
                None => return nz,
            }
        } else {
            ib = 3;
        }
        // L60
        for _i in ib..=nn {
            let ku = k as usize;
            y[ku - 1] = (ak + fnu) * rz * y[ku] + y[ku + 1];
            ak -= 1.0;
            k -= 1;
        }
        return nz;
    }

    nz = n;
    if fnu == 0.0 {
        nz -= 1;
    }
    y[0] = if fnu == 0.0 { C64::ONE } else { C64::ZERO };
    if n == 1 {
        return nz;
    }
    for item in y.iter_mut().take(n as usize).skip(1) {
        *item = C64::ZERO;
    }
    nz
}

pub(super) fn s1s2(
    zr: C64,
    s1: &mut C64,
    s2: &mut C64,
    ascle: f64,
    alim: f64,
    iuf: &mut i32,
) -> i32 {
    let nz = 0;
    let mut as1 = s1.abs();
    let as2 = s2.abs();
    let aa = s1.re;
    let aln = s1.im;

    if (aa != 0.0 || aln != 0.0) && as1 != 0.0 {
        let xx = zr.re;
        let aln = -xx - xx + as1.ln();
        let s1d = *s1;
        *s1 = C64::ZERO;
        as1 = 0.0;
        if aln >= -alim {
            let c1 = s1d.ln() - xx - xx;
            *s1 = c1.exp() * C64::polar(1.0, -2.0 * zr.im);
            as1 = s1.abs();
            *iuf += 1;
        }
    }
    let aa = as1.max(as2);
    if aa > ascle {
        return nz;
    }
    *s1 = C64::ZERO;
    *s2 = C64::ZERO;
    *iuf = 0;
    1
}

pub(super) fn uchk(y: C64, ascle: f64, tol: f64) -> i32 {
    let yr = y.re.abs();
    let yi = y.im.abs();
    let ss = yr.max(yi);
    let mut st = yr.min(yi);
    if st > ascle {
        0
    } else {
        st /= tol;
        if ss < st {
            1
        } else {
            0
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn wrsk(
    zr: C64,
    fnu: f64,
    kode: i32,
    n: i32,
    y: &mut [C64],
    cw: &mut [C64],
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let nz = 0;
    let nw = bknu(zr, fnu, kode, 2, cw, tol, elim, alim);
    if nw != 0 {
        return if nw == -2 { -2 } else { -1 };
    }
    rati(zr, fnu, n, y, tol);

    let mut cinu = if kode != 1 {
        let yy = zr.im;
        c64(yy.cos(), yy.sin())
    } else {
        C64::ONE
    };

    let acw = cw[1].abs();
    let mut ascle = THRESHOLD_MIN / tol;
    let mut cscl = C64::ONE;
    if acw <= ascle {
        cscl = C64::from(1.0 / tol);
    } else {
        ascle = 1.0 / ascle;
        if acw >= ascle {
            cscl = C64::from(tol);
        }
    }

    let c1 = cw[0] * cscl;
    let c2 = cw[1] * cscl;
    let mut st = y[0];
    let mut ct = zr * (c2 + st * c1);
    let act = ct.abs();
    let rct = C64::from(1.0 / act);
    ct = ct.conj() * rct;
    cinu *= ct * rct;
    y[0] = cinu * cscl;
    if n == 1 {
        return nz;
    }
    for item in y.iter_mut().take(n as usize).skip(1) {
        cinu *= st;
        st = *item;
        *item = cinu * cscl;
    }
    nz
}
