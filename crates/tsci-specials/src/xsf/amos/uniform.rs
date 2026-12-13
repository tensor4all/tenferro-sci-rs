//! AMOS uniform asymptotic expansion routines (`buni`, `bunk`, `unhj`, `uni1`,
//! `uni2`, `unik`, `unk1`, `unk2`, `uoik`).
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`include/xsf/cpu/amos/amos.h`),
//! SciPy's C++ translation (Copyright (C) 2024 SciPy developers, BSD-3-Clause)
//! of Donald E. Amos's Fortran package TOMS Algorithm 644 (Sandia Laboratories,
//! approved for unlimited release). See `LICENSE-NOTICE-amos` and
//! `LICENSE-BSD-3-Clause-xsf`.
//!
//! Deviation from upstream: in `unk1` and `unk2` the pinned amos.h declares
//! `iflag = 0` once (amos.h:5459, 5846) and assigns it only on a non-jump pass
//! with `kdflg == 1`. When the first element jumps to `L110` (`|rs1| > elim`,
//! `rs1 <= 0`), `L100` evaluates `s2 *= csr[iflag - 1]` with `iflag == 0`, i.e.
//! `csr[-1]` in the C++ (undefined behaviour; a Rust index would panic). That
//! path always sets `s2 = 0`, so we guard the multiply with `if iflag > 0`:
//! values, `nz` and comparisons are unchanged (at most the sign of a zero).
//! No `iflag = 1` reset is added at loop entry because upstream has none.

use core::f64::consts::{FRAC_PI_2, PI};

use super::airy::airy;
use super::helpers::{s1s2, uchk};
use super::tables::{ZUNHJ_ALFA, ZUNHJ_AR, ZUNHJ_BETA, ZUNHJ_BR, ZUNHJ_C, ZUNHJ_GAMA, ZUNIK_C};
use super::{c64, C64, THRESHOLD_MIN};

#[allow(clippy::too_many_arguments)]
pub(super) fn buni(
    z: C64,
    fnu: f64,
    kode: i32,
    n: i32,
    y: &mut [C64],
    nui: i32,
    nlast: &mut i32,
    fnul: f64,
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let mut cy = [C64::ZERO; 2];
    let mut bry = [0.0; 3];

    let nz = 0;
    let xx = z.re;
    let yy = z.im;
    // `sqrt(3.)` here and in `uoik`, the literal `1.7321` in `bunk`: both
    // spellings are verbatim from the pinned amos.h (3639, 6354 vs 3792).
    let mut ax = xx.abs() * 3.0_f64.sqrt();
    let mut ay = yy.abs();
    let iform = if ay > ax { 2 } else { 1 };
    if nui == 0 {
        let mut nw = 0;
        if iform != 2 {
            uni1(z, fnu, kode, n, y, &mut nw, nlast, fnul, tol, elim, alim);
        } else {
            uni2(z, fnu, kode, n, y, &mut nw, nlast, fnul, tol, elim, alim);
        }
        if nw < 0 {
            return if nw == -2 { -2 } else { -1 };
        }
        return nw;
    }

    let mut fnui = f64::from(nui);
    let dfnu = fnu + f64::from(n - 1);
    let gnu = dfnu + fnui;
    let mut nw = 0;
    if iform != 2 {
        uni1(
            z, gnu, kode, 2, &mut cy, &mut nw, nlast, fnul, tol, elim, alim,
        );
    } else {
        uni2(
            z, gnu, kode, 2, &mut cy, &mut nw, nlast, fnul, tol, elim, alim,
        );
    }
    if nw >= 0 {
        if nw != 0 {
            *nlast = n;
            return nz;
        }
        ay = cy[0].abs();
        bry[0] = THRESHOLD_MIN / tol;
        bry[1] = tol / THRESHOLD_MIN;
        bry[2] = bry[1];
        let mut iflag: usize = 2;
        let mut ascle = bry[1];
        ax = 1.0;
        let mut cscl = C64::from(ax);
        if ay <= bry[0] {
            iflag = 1;
            ascle = bry[0];
            ax = 1.0 / tol;
            cscl = C64::from(ax);
        } else if ay >= bry[1] {
            iflag = 3;
            ascle = bry[2];
            ax = tol;
            cscl = C64::from(ax);
        }
        ay = 1.0 / ax;
        let mut cscr = C64::from(ay);
        let mut s1 = cy[1] * cscl;
        let mut s2 = cy[0] * cscl;
        let rz = 2.0 / z;
        for _i in 1..=nui {
            let mut st = s2;
            s2 = (dfnu + fnui) * rz * st + s1;
            s1 = st;
            fnui -= 1.0;
            if iflag < 3 {
                st = s2 * cscr;
                let str = st.re.abs();
                let sti = st.im.abs();
                let stm = str.max(sti);
                if stm > ascle {
                    iflag += 1;
                    ascle = bry[iflag - 1];
                    s1 *= cscr;
                    s2 = st;
                    ax *= tol;
                    ay = 1.0 / ax;
                    cscl = C64::from(ax);
                    cscr = C64::from(ay);
                    s1 *= cscl;
                    s2 *= cscl;
                }
            }
        }
        y[(n - 1) as usize] = s2 * cscr;
        if n == 1 {
            return nz;
        }
        let nl = n - 1;
        fnui = f64::from(nl);
        let mut k = nl;
        for _i in 0..nl {
            let mut st = s2;
            s2 = (fnu + fnui) * rz * s2 + s1;
            s1 = st;
            st = s2 * cscr;
            y[(k - 1) as usize] = st;
            fnui -= 1.0;
            k -= 1;
            if iflag < 3 {
                st = s2 * cscr;
                let str = st.re.abs();
                let sti = st.im.abs();
                let stm = str.max(sti);
                if stm > ascle {
                    iflag += 1;
                    ascle = bry[iflag - 1];
                    s1 *= cscr;
                    s2 = st;
                    ax *= tol;
                    ay = 1.0 / ax;
                    cscl = C64::from(ax);
                    cscr = C64::from(ay);
                    s1 *= cscl;
                    s2 *= cscl;
                }
            }
        }
        return nz;
    }
    if nw == -2 {
        -2
    } else {
        -1
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bunk(
    z: C64,
    fnu: f64,
    kode: i32,
    mr: i32,
    n: i32,
    y: &mut [C64],
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    // Literal `1.7321` as in the pinned amos.h:3792 (`buni`/`uoik` use
    // `sqrt(3.)` there; kept verbatim, see `buni`).
    let ax = z.re.abs() * 1.7321;
    let ay = z.im.abs();
    if ay <= ax {
        unk1(z, fnu, kode, mr, n, y, tol, elim, alim)
    } else {
        unk2(z, fnu, kode, mr, n, y, tol, elim, alim)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn unhj(
    z: C64,
    fnu: f64,
    ipmtr: i32,
    tol: f64,
    phi: &mut C64,
    arg: &mut C64,
    zeta1: &mut C64,
    zeta2: &mut C64,
    asum: &mut C64,
    bsum: &mut C64,
) {
    let ex1 = 1.0 / 3.0;
    let ex2 = 2.0 / 3.0;
    let thpi = 4.71238898038468986;

    let mut cr = [C64::ZERO; 14];
    let mut dr = [C64::ZERO; 14];
    let mut up = [C64::ZERO; 14];
    let mut p = [C64::ZERO; 30];
    let mut ap = [0.0; 30];

    let rfnu = 1.0 / fnu;

    // Overflow test (z / fnu too small)
    let ac = fnu * THRESHOLD_MIN;
    if z.re.abs() <= ac && z.im.abs() <= ac {
        *zeta1 = C64::from(2.0 * THRESHOLD_MIN.ln().abs() + fnu);
        *zeta2 = C64::from(fnu);
        *phi = C64::ONE;
        *arg = C64::ONE;
        return;
    }
    let zb = z * rfnu;
    let rfnu2 = rfnu * rfnu;

    // Compute in the fourth quadrant
    let fn13 = fnu.powf(ex1);
    let fn23 = fn13 * fn13;
    let rfn13 = 1.0 / fn13;
    let mut w2 = 1.0 - zb * zb;
    if w2.im == 0.0 {
        w2 = C64::from(w2.re);
    }
    let aw2 = w2.abs();
    if aw2 <= 0.25 {
        // Power series for |w2| <= 0.25
        let mut k = 1_usize;
        p[0] = C64::ONE;
        let mut suma = C64::from(ZUNHJ_GAMA[0]);
        ap[0] = 1.0;
        if aw2 >= tol {
            k = 31;
            for idx in 2..=30 {
                p[idx - 1] = p[idx - 2] * w2;
                suma += p[idx - 1] * ZUNHJ_GAMA[idx - 1];
                ap[idx - 1] = ap[idx - 2] * aw2;
                if ap[idx - 1] < tol {
                    k = idx;
                    break;
                }
            }
        }
        if k == 31 {
            k = 30;
        }
        let kmax = k;
        let zeta = w2 * suma;
        *arg = zeta * fn23;
        let mut za = suma.sqrt();
        *zeta2 = w2.sqrt() * fnu;
        *zeta1 = (*zeta2) * (1.0 + zeta * za * ex2);
        za = za + za;
        *phi = za.sqrt() * rfn13;
        if ipmtr == 1 {
            return;
        }

        // Sum series for asum and bsum
        let mut sumb = C64::ZERO;
        for idx in 1..=kmax {
            sumb += p[idx - 1] * ZUNHJ_BETA[idx - 1];
        }
        *asum = C64::ZERO;
        *bsum = sumb;
        let mut l1 = 0_usize;
        let mut l2 = 30_usize;
        let btol = tol * (bsum.re.abs() + bsum.im.abs());
        let mut atol = tol;
        let mut pp = 1.0;
        let mut ias = 0;
        let mut ibs = 0;
        if rfnu2 < tol {
            *asum += 1.0;
            *bsum *= rfnu * rfn13;
            return;
        }
        for _is in 2..8 {
            atol /= rfnu2;
            pp *= rfnu2;
            if ias != 1 {
                let mut suma = C64::ZERO;
                for idx in 1..=kmax {
                    let m = l1 + idx;
                    suma += p[idx - 1] * ZUNHJ_ALFA[m - 1];
                    if ap[idx - 1] < atol {
                        break;
                    }
                }
                *asum += suma * pp;
                if pp < tol {
                    ias = 1;
                }
            }
            if ibs != 1 {
                let mut sumb = C64::ZERO;
                for idx in 1..=kmax {
                    let m = l2 + idx;
                    sumb += p[idx - 1] * ZUNHJ_BETA[m - 1];
                    if ap[idx - 1] < atol {
                        break;
                    }
                }
                *bsum += sumb * pp;
                if pp < btol {
                    ibs = 1;
                }
            }
            if ias == 1 && ibs == 1 {
                break;
            }
            l1 += 30;
            l2 += 30;
        }
        *asum += 1.0;
        *bsum *= rfnu * rfn13;
    } else {
        // |w2| > 0.25
        let w = w2.sqrt();
        let mut za = (1.0 + w) / zb;
        let mut zc = za.ln();
        let zcr = zc.re.max(0.0);
        let zci = zc.im.clamp(0.0, FRAC_PI_2);
        zc = c64(zcr, zci);
        let zth = (zc - w) * 1.5;
        let cfnu = C64::from(fnu);
        *zeta1 = zc * cfnu;
        *zeta2 = w * cfnu;
        let azth = zth.abs();
        let zthr = zth.re;
        let zthi = zth.im;
        let mut ang = thpi;
        if zthr < 0.0 || zthi >= 0.0 {
            ang = FRAC_PI_2;
            if zthr != 0.0 {
                ang = (zthi / zthr).atan();
                if zthr < 0.0 {
                    ang += PI;
                }
            }
        }
        let mut pp = azth.powf(ex2);
        ang *= ex2;
        let zetar = pp * ang.cos();
        let zetai = (pp * ang.sin()).max(0.0);
        let zeta = c64(zetar, zetai);
        *arg = zeta * fn23;
        let rtzta = zth / zeta;
        za = rtzta / w;
        *phi = (za + za).sqrt() * rfn13;
        if ipmtr == 1 {
            return;
        }
        let tfn = rfnu / w;
        let rzth = rfnu / zth;
        zc = rzth * ZUNHJ_AR[1];
        let t2 = 1.0 / w2;
        up[1] = (t2 * ZUNHJ_C[1] + ZUNHJ_C[2]) * tfn;
        *bsum = up[1] + zc;
        *asum = C64::ZERO;

        if rfnu < tol {
            *asum += 1.0;
            *bsum *= -rfn13 / rtzta;
            return;
        }

        let mut przth = rzth;
        let mut ptfn = tfn;
        up[0] = C64::ONE;
        pp = 1.0;
        let mut ks = 0_usize;
        let mut kp1 = 2_usize;
        let mut l = 3_usize;
        let mut ias = 0;
        let mut ibs = 0;

        for lr in (2_usize..13).step_by(2) {
            let lrp1 = lr + 1;
            for _k in lr..=lrp1 {
                ks += 1;
                kp1 += 1;
                l += 1;
                let mut za = C64::from(ZUNHJ_C[l - 1]);
                for _j in 2..=kp1 {
                    l += 1;
                    za = za * t2 + ZUNHJ_C[l - 1];
                }
                ptfn *= tfn;
                up[kp1 - 1] = ptfn * za;
                cr[ks - 1] = przth * ZUNHJ_BR[ks];
                przth *= rzth;
                dr[ks - 1] = przth * ZUNHJ_AR[ks + 1];
            }
            pp *= rfnu2;
            if ias != 1 {
                let mut suma = up[lr];
                let mut ju = lrp1;
                for jr in 1..lrp1 {
                    ju -= 1;
                    suma += cr[jr - 1] * up[ju - 1];
                }
                *asum += suma;
                let test = asum.re.abs() + asum.im.abs();
                if pp < tol && test < tol {
                    ias = 1;
                }
            }
            if ibs != 1 {
                let mut sumb = up[lr + 1] + up[lr] * zc;
                let mut ju = lrp1;
                for jr in 1..lrp1 {
                    ju -= 1;
                    sumb += dr[jr - 1] * up[ju - 1];
                }
                *bsum += sumb;
                let test = bsum.re.abs() + bsum.im.abs();
                if pp < tol && test < tol {
                    ibs = 1;
                }
            }
            if ias == 1 && ibs == 1 {
                break;
            }
        }
        *asum += 1.0;
        *bsum *= -rfn13 / rtzta;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn uni1(
    z: C64,
    fnu: f64,
    kode: i32,
    n: i32,
    y: &mut [C64],
    nz: &mut i32,
    nlast: &mut i32,
    fnul: f64,
    tol: f64,
    elim: f64,
    alim: f64,
) {
    let mut cwrk = [C64::ZERO; 16];
    let mut cy = [C64::ZERO; 2];
    *nz = 0;
    let mut nd = n;
    *nlast = 0;

    let cscl = 1.0 / tol;
    let crsc = tol;
    let css = [cscl, 1.0, crsc];
    let csr = [crsc, 1.0, cscl];
    let bry0 = THRESHOLD_MIN / tol;
    let bry = [bry0, 1.0 / bry0, f64::MAX];

    // Check for underflow and overflow on first member
    let mut fn_val = fnu.max(1.0);
    let mut init = 0;
    let mut phi = C64::ZERO;
    let mut zeta1 = C64::ZERO;
    let mut zeta2 = C64::ZERO;
    let mut sum = C64::ZERO;
    unik(
        z, fn_val, 1, 1, tol, &mut init, &mut phi, &mut zeta1, &mut zeta2, &mut sum, &mut cwrk,
    );
    let mut s1 = if kode != 1 {
        -zeta1 + fn_val * (fn_val / (z + zeta2))
    } else {
        -zeta1 + zeta2
    };

    let mut rs1 = s1.re;
    if rs1.abs() > elim {
        if rs1 > 0.0 {
            *nz = -1;
            return;
        }
        *nz = n;
        for item in y.iter_mut().take(n as usize) {
            *item = C64::ZERO;
        }
        return;
    }

    let mut iflag: usize = 2;
    loop {
        // L30
        let nn = nd.min(2);
        let mut jumped_l110 = false;
        for i in 1..=nn {
            fn_val = fnu + f64::from(nd - i);
            init = 0;
            unik(
                z, fn_val, 1, 0, tol, &mut init, &mut phi, &mut zeta1, &mut zeta2, &mut sum,
                &mut cwrk,
            );
            s1 = if kode != 1 {
                -zeta1 + fn_val * (fn_val / (z + zeta2)) + c64(0.0, z.im)
            } else {
                -zeta1 + zeta2
            };
            rs1 = s1.re;
            if rs1.abs() > elim {
                jumped_l110 = true;
                break;
            }
            if i == 1 {
                iflag = 2;
            }
            if rs1.abs() >= alim {
                let aphi = phi.abs();
                rs1 += aphi.ln();
                if rs1.abs() > elim {
                    jumped_l110 = true;
                    break;
                }
                if i == 1 {
                    iflag = 1;
                }
                if rs1 >= 0.0 && i == 1 {
                    iflag = 3;
                }
            }
            let mut s2 = phi * sum;
            s1 = s1.re.exp() * css[iflag - 1] * c64(s1.im.cos(), s1.im.sin());
            s2 *= s1;
            if iflag == 1 && uchk(s2, bry[0], tol) != 0 {
                jumped_l110 = true;
                break;
            }
            cy[(i - 1) as usize] = s2;
            let m = nd - i + 1;
            y[(m - 1) as usize] = s2 * csr[iflag - 1];
        }

        if !jumped_l110 {
            if nd > 2 {
                let rz = 2.0 / z;
                let mut s1 = cy[0];
                let mut s2 = cy[1];
                let mut c1r = csr[iflag - 1];
                let mut ascle = bry[iflag - 1];
                let mut k = nd - 2;
                fn_val = f64::from(k);
                for _i in 3..=nd {
                    let mut c2 = s2;
                    s2 = s1 + (fnu + fn_val) * rz * c2;
                    s1 = c2;
                    c2 = s2 * c1r;
                    y[(k - 1) as usize] = c2;
                    k -= 1;
                    fn_val -= 1.0;
                    if iflag >= 3 {
                        continue;
                    }
                    if c2.re.abs().max(c2.im.abs()) <= ascle {
                        continue;
                    }
                    iflag += 1;
                    ascle = bry[iflag - 1];
                    s1 *= c1r;
                    s2 = c2;
                    s1 *= css[iflag - 1];
                    s2 *= css[iflag - 1];
                    c1r = csr[iflag - 1];
                }
            }
            return;
        }

        // L110
        if rs1 > 0.0 {
            *nz = -1;
            return;
        }
        y[(nd - 1) as usize] = C64::ZERO;
        *nz += 1;
        nd -= 1;
        if nd == 0 {
            return;
        }
        let nuf = uoik(z, fnu, kode, 1, nd, y, tol, elim, alim);
        if nuf < 0 {
            *nz = -1;
            return;
        }
        nd -= nuf;
        *nz += nuf;
        if nd == 0 {
            return;
        }
        fn_val = fnu + f64::from(nd - 1);
        if fn_val >= fnul {
            continue;
        }
        *nlast = nd;
        return;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn uni2(
    z: C64,
    fnu: f64,
    kode: i32,
    n: i32,
    y: &mut [C64],
    nz: &mut i32,
    nlast: &mut i32,
    fnul: f64,
    tol: f64,
    elim: f64,
    alim: f64,
) {
    let aic = 1.265512123484645396; // log(2 sqrt(pi))
    let cip = [C64::ONE, c64(0.0, 1.0), C64::from(-1.0), c64(0.0, -1.0)];
    let ci = c64(0.0, 1.0);

    let cscl = C64::from(1.0 / tol);
    let crsc = C64::from(tol);
    let csr = [crsc, C64::ONE, cscl];
    let css = [cscl, C64::ONE, crsc];
    let mut bry = [THRESHOLD_MIN / tol, 0.0, 0.0];
    let mut cy = [C64::ZERO; 2];

    let yy = z.im;
    *nz = 0;
    let mut nd = n;
    *nlast = 0;

    let mut zn = -z * ci;
    let mut zb = z;
    let mut cid = -ci;
    let inu = fnu as i64;
    let ang = FRAC_PI_2 * (fnu - inu as f64);
    let mut c2 = c64(ang.cos(), ang.sin());
    let zar = c2;
    let mut idx = ((inu + i64::from(n) - 1) % 4) as usize;
    c2 *= cip[idx];
    if yy <= 0.0 {
        zn = (-zn).conj();
        zb = zb.conj();
        cid = -cid;
        c2 = c2.conj();
    }

    // Check for underflow and overflow on first member
    let mut fn_val = fnu.max(1.0);
    let mut phi = C64::ZERO;
    let mut arg = C64::ZERO;
    let mut zeta1 = C64::ZERO;
    let mut zeta2 = C64::ZERO;
    let mut asum = C64::ZERO;
    let mut bsum = C64::ZERO;
    unhj(
        zn, fn_val, 0, tol, &mut phi, &mut arg, &mut zeta1, &mut zeta2, &mut asum, &mut bsum,
    );
    let mut s1 = if kode != 1 {
        let cfn = C64::from(fnu);
        -zeta1 + cfn * (cfn / (zb + zeta2))
    } else {
        -zeta1 + zeta2
    };
    let mut rs1 = s1.re;
    if rs1.abs() > elim {
        if rs1 > 0.0 {
            *nz = -1;
            return;
        }
        *nz = n;
        for item in y.iter_mut().take(n as usize) {
            *item = C64::ZERO;
        }
        return;
    }

    let mut iflag: usize = 2;
    loop {
        // L10
        let nn = nd.min(2);
        let mut jumped_l50 = false;
        for i in 1..=nn {
            fn_val = fnu + f64::from(nd - i);
            unhj(
                zn, fn_val, 0, tol, &mut phi, &mut arg, &mut zeta1, &mut zeta2, &mut asum,
                &mut bsum,
            );
            s1 = if kode != 1 {
                let cfn = C64::from(fn_val);
                let ay = yy.abs();
                -zeta1 + cfn * (cfn / (zb + zeta2)) + ay * c64(0.0, 1.0)
            } else {
                -zeta1 + zeta2
            };
            rs1 = s1.re;
            if rs1.abs() > elim {
                jumped_l50 = true;
                break;
            }
            if i == 1 {
                iflag = 2;
            }
            if rs1.abs() >= alim {
                let aphi = phi.abs();
                let aarg = arg.abs();
                rs1 += aphi.ln() - 0.25 * aarg.ln() - aic;
                if rs1.abs() > elim {
                    jumped_l50 = true;
                    break;
                }
                if i == 1 {
                    iflag = 1;
                }
                if rs1 >= 0.0 && i == 1 {
                    iflag = 3;
                }
            }
            let (ai_c, _nai, _idum1) = airy(arg.into(), 0, 2);
            let (dai_c, _ndai, idum) = airy(arg.into(), 1, 2);
            if idum == 4 {
                *nz = -2;
                return;
            }
            let ai = C64::from(ai_c);
            let dai = C64::from(dai_c);
            let mut s2 = phi * (ai * asum + dai * bsum);
            let c2r = s1.re.exp() * css[iflag - 1].re;
            let c2i = s1.im;
            s1 = c2r * c64(c2i.cos(), c2i.sin());
            s2 *= s1;
            if iflag == 1 && uchk(s2, bry[0], tol) != 0 {
                jumped_l50 = true;
                break;
            }
            if yy <= 0.0 {
                s2 = s2.conj();
            }
            let j = nd - i + 1;
            s2 *= c2;
            cy[(i - 1) as usize] = s2;
            y[(j - 1) as usize] = s2 * csr[iflag - 1];
            c2 *= cid;
        }

        if !jumped_l50 {
            if nd > 2 {
                let rz = 2.0 / z;
                bry[1] = 1.0 / bry[0];
                bry[2] = f64::MAX;
                let mut s1 = cy[0];
                let mut s2 = cy[1];
                let mut c1 = csr[iflag - 1];
                let mut ascle = bry[iflag - 1];
                let mut k = nd - 2;
                fn_val = f64::from(k);
                for _i in 3..=nd {
                    let mut c2_step = s2;
                    s2 = s1 + (fnu + fn_val) * rz * s2;
                    s1 = c2_step;
                    c2_step = s2 * c1;
                    y[(k - 1) as usize] = c2_step;
                    k -= 1;
                    fn_val -= 1.0;
                    if iflag < 3 {
                        let c2r = c2_step.re.abs();
                        let c2i = c2_step.im.abs();
                        let c2m = c2r.max(c2i);
                        if c2m > ascle {
                            iflag += 1;
                            ascle = bry[iflag - 1];
                            s1 *= c1;
                            s2 = c2_step;
                            s1 *= css[iflag - 1];
                            s2 *= css[iflag - 1];
                            c1 = csr[iflag - 1];
                        }
                    }
                }
            }
            return;
        }

        // L50
        if rs1 <= 0.0 {
            y[(nd - 1) as usize] = C64::ZERO;
            *nz += 1;
            nd -= 1;
            if nd == 0 {
                return;
            }
            let nuf = uoik(z, fnu, kode, 1, nd, y, tol, elim, alim);
            if nuf >= 0 {
                nd -= nuf;
                *nz += nuf;
                if nd == 0 {
                    return;
                }
                fn_val = fnu + f64::from(nd - 1);
                if fn_val >= fnul {
                    idx = ((inu + i64::from(nd) - 1) % 4) as usize;
                    c2 = zar * cip[idx];
                    if yy <= 0.0 {
                        c2 = c2.conj();
                    }
                    continue;
                }
                *nlast = nd;
                return;
            }
        }
        *nz = -1;
        return;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn unik(
    zr: C64,
    fnu: f64,
    ikflg: i32,
    ipmtr: i32,
    tol: f64,
    init: &mut i32,
    phi: &mut C64,
    zeta1: &mut C64,
    zeta2: &mut C64,
    total: &mut C64,
    cwrk: &mut [C64; 16],
) {
    let con = [3.98942280401432678e-01, 1.25331413731550025];

    if *init == 0 {
        let rfn = 1.0 / fnu;
        let mut crfn = C64::from(rfn);

        let tstr = zr.re;
        let tsti = zr.im;
        let mut ac = fnu * THRESHOLD_MIN;
        if tstr.abs() <= ac && tsti.abs() <= ac {
            ac = 2.0 * THRESHOLD_MIN.ln().abs() + fnu;
            *zeta1 = C64::from(ac);
            *zeta2 = C64::from(fnu);
            *phi = C64::ONE;
            return;
        }
        let mut t = zr * crfn;
        let s = 1.0 + t * t;
        let mut sr = s.sqrt();
        let cfn = C64::from(fnu);
        let zn = (1.0 + sr) / t;
        *zeta1 = cfn * zn.ln();
        *zeta2 = cfn * sr;
        t = 1.0 / sr;
        sr = t * crfn;
        cwrk[15] = sr.sqrt();
        *phi = cwrk[15] * con[(ikflg - 1) as usize];
        if ipmtr != 0 {
            return;
        }
        let t2 = 1.0 / s;
        cwrk[0] = C64::ONE;
        crfn = C64::ONE;
        ac = 1.0;
        let mut l = 1_usize;
        let mut k_end = 16_i32;
        for k in 2..16_usize {
            let mut s = C64::ZERO;
            for _j in 1..=k {
                l += 1;
                s = s * t2 + ZUNIK_C[l - 1];
            }
            crfn *= sr;
            cwrk[k - 1] = crfn * s;
            ac *= rfn;
            let test = cwrk[k - 1].re.abs() + cwrk[k - 1].im.abs();
            if ac < tol && test < tol {
                k_end = k as i32;
                break;
            }
        }
        if k_end == 16 {
            k_end -= 1;
        }
        *init = k_end;
    }

    *total = C64::ZERO;
    let mut t = C64::ONE;
    if ikflg != 2 {
        for item in cwrk.iter().take(*init as usize) {
            *total += *item;
        }
        *phi = cwrk[15] * con[0];
    } else {
        for item in cwrk.iter().take(*init as usize) {
            *total += t * *item;
            t = -t;
        }
        *phi = cwrk[15] * con[1];
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn unk1(
    z: C64,
    fnu: f64,
    kode: i32,
    mr: i32,
    n: i32,
    y: &mut [C64],
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let cscl = C64::from(1.0 / tol);
    let crsc = C64::from(tol);
    let css = [cscl, C64::ONE, crsc];
    let csr = [crsc, C64::ONE, cscl];
    let mut cwrk = [[C64::ZERO; 16]; 3];
    let mut phi = [C64::ZERO; 2];
    let mut sum = [C64::ZERO; 2];
    let mut zeta1 = [C64::ZERO; 2];
    let mut zeta2 = [C64::ZERO; 2];
    let mut cy = [C64::ZERO; 2];
    let bry = [THRESHOLD_MIN / tol, tol / THRESHOLD_MIN, f64::MAX];
    let mut init = [0_i32; 2];

    let mut kdflg = 1_usize;
    let mut kflag = 1_usize;
    let mut fn_val = fnu;
    let mut nz = 0_i32;
    let x = z.re;
    let zr = if x < 0.0 { -z } else { z };

    let mut j = 2_usize;
    let mut i_end = n + 1;
    for i in 1..=n {
        j = 3 - j;
        let jc = j - 1;
        fn_val = fnu + f64::from(i - 1);
        init[jc] = 0;
        unik(
            zr,
            fn_val,
            2,
            0,
            tol,
            &mut init[jc],
            &mut phi[jc],
            &mut zeta1[jc],
            &mut zeta2[jc],
            &mut sum[jc],
            &mut cwrk[jc],
        );
        let mut s1 = if kode != 1 {
            let cfn = C64::from(fn_val);
            zeta1[jc] - cfn * (cfn / (zr + zeta2[jc]))
        } else {
            zeta1[jc] - zeta2[jc]
        };
        let mut rs1 = s1.re;
        let mut underflow_or_overflow = true;
        if rs1.abs() <= elim {
            if kdflg == 1 {
                kflag = 2;
            }
            let mut passed_alim = true;
            if rs1.abs() >= alim {
                let aphi = phi[jc].abs();
                rs1 += aphi.ln();
                if rs1.abs() > elim {
                    passed_alim = false;
                } else {
                    if kdflg == 1 {
                        kflag = 1;
                    }
                    if rs1 >= 0.0 && kdflg == 1 {
                        kflag = 3;
                    }
                }
            }
            if passed_alim {
                let mut s2 = phi[jc] * sum[jc];
                let c2r = s1.re;
                let c2i = s1.im;
                let c2m = c2r.exp() * css[kflag - 1].re;
                s1 = c2m * c64(c2i.cos(), c2i.sin());
                s2 *= s1;
                if !(kflag == 1 && uchk(s2, bry[0], tol) != 0) {
                    cy[kdflg - 1] = s2;
                    y[(i - 1) as usize] = s2 * csr[kflag - 1];
                    if kdflg == 2 {
                        i_end = i;
                        break;
                    }
                    kdflg = 2;
                    underflow_or_overflow = false;
                }
            }
        }
        if underflow_or_overflow {
            // L10
            if rs1 > 0.0 || x < 0.0 {
                return -1;
            }
            kdflg = 1;
            y[(i - 1) as usize] = C64::ZERO;
            nz += 1;
            if i > 1 && y[(i - 2) as usize] != C64::ZERO {
                y[(i - 2) as usize] = C64::ZERO;
                nz += 1;
            }
        }
    }
    if i_end == n + 1 {
        i_end = n;
    }

    let rz = 2.0 / zr;
    let mut ck = fn_val * rz;
    let mut ib = i_end + 1;
    let mut phid = C64::ZERO;
    let mut zeta1d = C64::ZERO;
    let mut zeta2d = C64::ZERO;
    let mut sumd = C64::ZERO;
    let mut initd = 0_i32;

    if n >= ib {
        fn_val = fnu + f64::from(n - 1);
        let ipard = if mr != 0 { 0 } else { 1 };
        initd = 0;
        unik(
            zr,
            fn_val,
            2,
            ipard,
            tol,
            &mut initd,
            &mut phid,
            &mut zeta1d,
            &mut zeta2d,
            &mut sumd,
            &mut cwrk[2],
        );
        let s1 = if kode != 1 {
            let cfn = C64::from(fn_val);
            zeta1d - cfn * (cfn / (zr + zeta2d))
        } else {
            zeta1d - zeta2d
        };
        let mut rs1 = s1.re;
        let mut do_l50 = false;
        if rs1.abs() <= elim {
            if rs1.abs() < alim {
                do_l50 = true;
            } else {
                let aphi = phid.abs();
                rs1 += aphi.ln();
                if rs1.abs() < elim {
                    do_l50 = true;
                }
            }
        }
        if !do_l50 {
            if rs1 > 0.0 || x < 0.0 {
                return -1;
            }
            nz = n;
            for item in y.iter_mut().take(n as usize) {
                *item = C64::ZERO;
            }
            return nz;
        }
        // L50
        let mut s1 = cy[0];
        let mut s2 = cy[1];
        let mut c1 = csr[kflag - 1];
        let mut ascle = bry[kflag - 1];
        for i in ib..=n {
            let mut c2 = s2;
            s2 = ck * s2 + s1;
            s1 = c2;
            ck += rz;
            c2 = s2 * c1;
            y[(i - 1) as usize] = c2;
            if kflag < 3 {
                let c2m = c2.re.abs().max(c2.im.abs());
                if c2m > ascle {
                    kflag += 1;
                    ascle = bry[kflag - 1];
                    s1 *= c1;
                    s2 = c2;
                    s1 *= css[kflag - 1];
                    s2 *= css[kflag - 1];
                    c1 = csr[kflag - 1];
                }
            }
        }
    }
    if mr == 0 {
        return nz;
    }

    // Analytic continuation for Re(z) < 0.0
    nz = 0;
    let fmr = f64::from(mr);
    let sgn = if fmr < 0.0 { PI } else { -PI };
    let csgn = c64(0.0, sgn);
    let inu = fnu as i64;
    let fnf = fnu - inu as f64;
    let ifn = inu + i64::from(n) - 1;
    let ang = fnf * sgn;
    let mut cspn = c64(ang.cos(), ang.sin());
    if ifn % 2 == 1 {
        cspn = -cspn;
    }
    let asc = bry[0];
    let mut kk = n;
    let mut iuf = 0;
    kdflg = 1;
    ib -= 1;
    let ic = ib - 1;
    let mut iflag = 0_usize;
    let mut k_end = n + 1;

    for k in 1..=n {
        fn_val = fnu + f64::from(kk - 1);
        let mut m = 3_usize;
        let use_l70 = if n <= 2 {
            true
        } else if !(kk == n && ib < n) {
            if kk == ib || kk == ic {
                true
            } else {
                initd = 0;
                false
            }
        } else {
            false
        };
        if use_l70 {
            initd = init[j - 1];
            phid = phi[j - 1];
            zeta1d = zeta1[j - 1];
            zeta2d = zeta2[j - 1];
            sumd = sum[j - 1];
            m = j;
            j = 3 - j;
        }
        unik(
            zr,
            fn_val,
            1,
            0,
            tol,
            &mut initd,
            &mut phid,
            &mut zeta1d,
            &mut zeta2d,
            &mut sumd,
            &mut cwrk[m - 1],
        );
        let mut s1 = if kode != 1 {
            let cfn = C64::from(fn_val);
            -zeta1d + cfn * (cfn / (zr + zeta2d))
        } else {
            -zeta1d + zeta2d
        };
        let mut rs1 = s1.re;
        let mut s2 = C64::ZERO;
        let mut jumped_l110 = false;
        if rs1.abs() > elim {
            jumped_l110 = true;
        } else {
            if kdflg == 1 {
                iflag = 2;
            }
            if rs1.abs() >= alim {
                let aphi = phid.abs();
                rs1 += aphi.ln();
                if rs1.abs() > elim {
                    jumped_l110 = true;
                } else {
                    if kdflg == 1 {
                        iflag = 1;
                    }
                    if rs1 >= 0.0 && kdflg == 1 {
                        iflag = 3;
                    }
                }
            }
            if !jumped_l110 {
                s2 = csgn * phid * sumd;
                let c2r = s1.re;
                let c2i = s1.im;
                let c2m = c2r.exp() * css[iflag - 1].re;
                s1 = c2m * c64(c2i.cos(), c2i.sin());
                s2 *= s1;
                if iflag == 1 && uchk(s2, bry[0], tol) != 0 {
                    s2 = C64::ZERO;
                }
            }
        }
        if jumped_l110 {
            if rs1 > 0.0 {
                return -1;
            }
            s2 = C64::ZERO;
        }

        // L100
        cy[kdflg - 1] = s2;
        let c2 = s2;
        if iflag > 0 {
            s2 *= csr[iflag - 1];
        }
        let mut s1 = y[(kk - 1) as usize];
        if kode != 1 {
            let nw = s1s2(zr, &mut s1, &mut s2, asc, alim, &mut iuf);
            nz += nw;
        }
        y[(kk - 1) as usize] = s1 * cspn + s2;
        kk -= 1;
        cspn = -cspn;
        if c2 == C64::ZERO {
            kdflg = 1;
            continue;
        }
        if kdflg == 2 {
            k_end = k;
            break;
        }
        kdflg = 2;
    }
    if k_end == n + 1 {
        k_end -= 1;
    }

    // L130
    let il = n - k_end;
    if il == 0 {
        return nz;
    }
    let mut s1 = cy[0];
    let mut s2 = cy[1];
    let mut cs = csr[iflag - 1];
    let mut ascle = bry[iflag - 1];
    fn_val = (inu + i64::from(il)) as f64;
    for _i in 1..=il {
        let mut c2 = s2;
        s2 = s1 + (fn_val + fnf) * rz * s2;
        s1 = c2;
        fn_val -= 1.0;
        c2 = s2 * cs;
        let ck_val = c2;
        let mut c1 = y[(kk - 1) as usize];
        if kode != 1 {
            let nw = s1s2(zr, &mut c1, &mut c2, asc, alim, &mut iuf);
            nz += nw;
        }
        y[(kk - 1) as usize] = c1 * cspn + c2;
        kk -= 1;
        cspn = -cspn;
        if iflag < 3 {
            let c2m = c2.re.abs().max(c2.im.abs());
            if c2m > ascle {
                iflag += 1;
                ascle = bry[iflag - 1];
                s1 *= cs;
                s2 = ck_val;
                s1 *= css[iflag - 1];
                s2 *= css[iflag - 1];
                cs = csr[iflag - 1];
            }
        }
    }
    nz
}

#[allow(clippy::too_many_arguments)]
pub(super) fn unk2(
    z: C64,
    fnu: f64,
    kode: i32,
    mr: i32,
    n: i32,
    y: &mut [C64],
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let cr1 = c64(1.0, 1.73205080756887729);
    let cr2 = c64(-0.5, -8.66025403784438647e-1);
    let aic = 1.26551212348464539;
    let cip = [C64::ONE, c64(0.0, -1.0), C64::from(-1.0), c64(0.0, 1.0)];
    let cscl = C64::from(1.0 / tol);
    let crsc = C64::from(tol);
    let css = [cscl, C64::ONE, crsc];
    let csr = [crsc, C64::ONE, cscl];
    let mut phi = [C64::ZERO; 2];
    let mut arg = [C64::ZERO; 2];
    let mut zeta1 = [C64::ZERO; 2];
    let mut zeta2 = [C64::ZERO; 2];
    let mut asum = [C64::ZERO; 2];
    let mut bsum = [C64::ZERO; 2];
    let mut cy = [C64::ZERO; 2];
    let bry = [THRESHOLD_MIN / tol, tol / THRESHOLD_MIN, f64::MAX];

    let mut kdflg = 1_usize;
    let mut kflag = 1_usize;
    let mut fn_val = fnu;
    let mut nz = 0_i32;

    let x = z.re;
    let zr = if x < 0.0 { -z } else { z };
    let yy = zr.im;
    let mut zn = -zr * c64(0.0, 1.0);
    let mut zb = zr;
    let inu = fnu as i64;
    let fnf = fnu - inu as f64;
    let mut ang = -FRAC_PI_2 * fnf;
    let car = ang.cos();
    let sar = ang.sin();
    let cpn = FRAC_PI_2 * car;
    let spn = FRAC_PI_2 * sar;
    let mut c2 = c64(spn, -cpn);
    let kk_init = ((inu % 4) + 1) as usize;
    let mut cs = cr1 * c2 * cip[kk_init - 1];
    if yy <= 0.0 {
        zn = (-zn).conj();
        zb = zb.conj();
    }

    let mut j = 2_usize;
    let mut i_end = n + 1;
    for i in 1..=n {
        j = 3 - j;
        fn_val = fnu + f64::from(i - 1);
        unhj(
            zn,
            fn_val,
            0,
            tol,
            &mut phi[j - 1],
            &mut arg[j - 1],
            &mut zeta1[j - 1],
            &mut zeta2[j - 1],
            &mut asum[j - 1],
            &mut bsum[j - 1],
        );
        let mut s1 = if kode != 1 {
            let cfn = C64::from(fn_val);
            zeta1[j - 1] - cfn * (cfn / (zb + zeta2[j - 1]))
        } else {
            zeta1[j - 1] - zeta2[j - 1]
        };
        let mut rs1 = s1.re;
        let mut goto_70 = true;
        if rs1.abs() <= elim {
            if kdflg == 1 {
                kflag = 2;
            }
            let mut passed_alim = true;
            if rs1.abs() >= alim {
                let aphi = phi[j - 1].abs();
                let aarg = arg[j - 1].abs();
                rs1 += aphi.ln() - 0.25 * aarg.ln() - aic;
                if rs1.abs() > elim {
                    passed_alim = false;
                } else {
                    if kdflg == 1 {
                        kflag = 1;
                    }
                    if rs1 >= 0.0 && kdflg == 1 {
                        kflag = 3;
                    }
                }
            }
            if passed_alim {
                c2 = arg[j - 1] * cr2;
                let (ai_c, _nai, _idum1) = airy(c2.into(), 0, 2);
                let (dai_c, _ndai, idum) = airy(c2.into(), 1, 2);
                if idum == 4 {
                    return -2;
                }
                let ai = C64::from(ai_c);
                let dai = C64::from(dai_c);
                let mut s2 = cs * phi[j - 1] * (ai * asum[j - 1] + cr2 * dai * bsum[j - 1]);
                let c2r = s1.re;
                let c2i = s1.im;
                let c2m = c2r.exp() * css[kflag - 1].re;
                s1 = c2m * c64(c2i.cos(), c2i.sin());
                s2 *= s1;
                if !(kflag == 1 && uchk(s2, bry[0], tol) != 0) {
                    if yy <= 0.0 {
                        s2 = s2.conj();
                    }
                    cy[kdflg - 1] = s2;
                    y[(i - 1) as usize] = s2 * csr[kflag - 1];
                    cs *= c64(0.0, -1.0);
                    if kdflg == 2 {
                        i_end = i;
                        break;
                    }
                    kdflg = 2;
                    goto_70 = false;
                }
            }
        }
        if goto_70 {
            if rs1 > 0.0 || x < 0.0 {
                return -1;
            }
            kdflg = 1;
            y[(i - 1) as usize] = C64::ZERO;
            cs *= c64(0.0, -1.0);
            nz += 1;
            if i != 1 && y[(i - 2) as usize] != C64::ZERO {
                y[(i - 2) as usize] = C64::ZERO;
                nz += 1;
            }
        }
    }
    if i_end == n + 1 {
        i_end = n;
    }

    let rz = 2.0 / zr;
    let mut ck = fn_val * rz;
    let mut ib = i_end + 1;
    let mut phid = C64::ZERO;
    let mut argd = C64::ZERO;
    let mut zeta1d = C64::ZERO;
    let mut zeta2d = C64::ZERO;
    let mut asumd = C64::ZERO;
    let mut bsumd = C64::ZERO;

    if n >= ib {
        fn_val = fnu + f64::from(n - 1);
        let ipard = if mr != 0 { 0 } else { 1 };
        unhj(
            zn,
            fn_val,
            ipard,
            tol,
            &mut phid,
            &mut argd,
            &mut zeta1d,
            &mut zeta2d,
            &mut asumd,
            &mut bsumd,
        );
        let s1 = if kode != 1 {
            let cfn = C64::from(fn_val);
            zeta1d - cfn * (cfn / (zb + zeta2d))
        } else {
            zeta1d - zeta2d
        };
        let mut rs1 = s1.re;
        let mut do_l120 = false;
        if rs1.abs() <= elim {
            if rs1.abs() < alim {
                do_l120 = true;
            } else {
                let aphi = phid.abs();
                rs1 += aphi.ln();
                if rs1.abs() < elim {
                    do_l120 = true;
                }
            }
        }
        if !do_l120 {
            if rs1 > 0.0 || x < 0.0 {
                return -1;
            }
            nz = n;
            for item in y.iter_mut().take(n as usize) {
                *item = C64::ZERO;
            }
            return nz;
        }
        // L120
        let mut s1 = cy[0];
        let mut s2 = cy[1];
        let mut c1 = csr[kflag - 1];
        let mut ascle = bry[kflag - 1];
        for i in ib..=n {
            let mut c2 = s2;
            s2 = ck * s2 + s1;
            s1 = c2;
            ck += rz;
            c2 = s2 * c1;
            y[(i - 1) as usize] = c2;
            if kflag < 3 {
                let c2m = c2.re.abs().max(c2.im.abs());
                if c2m > ascle {
                    kflag += 1;
                    ascle = bry[kflag - 1];
                    s1 *= c1;
                    s2 = c2;
                    s1 *= css[kflag - 1];
                    s2 *= css[kflag - 1];
                    c1 = csr[kflag - 1];
                }
            }
        }
    }
    if mr == 0 {
        return nz;
    }

    // Analytic continuation for Re(z) < 0.0
    nz = 0;
    let fmr = f64::from(mr);
    let sgn = if fmr < 0.0 { PI } else { -PI };
    let mut csgn = c64(0.0, sgn);
    if yy <= 0.0 {
        csgn = -csgn;
    }
    let ifn = inu + i64::from(n) - 1;
    ang = fnf * sgn;
    let mut cspn = c64(ang.cos(), ang.sin());
    if ifn % 2 == 1 {
        cspn = -cspn;
    }
    cs = c64(car, -sar) * csgn;
    let idx = ((ifn % 4) + 1) as usize;
    c2 = cip[idx - 1];
    cs *= c2.conj();
    let asc = bry[0];
    let mut iuf = 0;
    let mut kk = n;
    kdflg = 1;
    ib -= 1;
    let ic = ib - 1;
    let mut iflag = 0_usize;
    let mut k_end = n + 1;

    for k in 1..=n {
        fn_val = fnu + f64::from(kk - 1);
        let use_l172 = if n <= 2 {
            true
        } else if !(kk == n && ib < n) {
            if kk == ib || kk == ic {
                true
            } else {
                unhj(
                    zn,
                    fn_val,
                    0,
                    tol,
                    &mut phid,
                    &mut argd,
                    &mut zeta1d,
                    &mut zeta2d,
                    &mut asumd,
                    &mut bsumd,
                );
                false
            }
        } else {
            false
        };
        if use_l172 {
            phid = phi[j - 1];
            argd = arg[j - 1];
            zeta1d = zeta1[j - 1];
            zeta2d = zeta2[j - 1];
            asumd = asum[j - 1];
            bsumd = bsum[j - 1];
            j = 3 - j;
        }
        let mut s1 = if kode != 1 {
            let cfn = C64::from(fn_val);
            -zeta1d + cfn * (cfn / (zb + zeta2d))
        } else {
            -zeta1d + zeta2d
        };
        let mut rs1 = s1.re;
        let mut s2 = C64::ZERO;
        if rs1.abs() > elim {
            if rs1 > 0.0 {
                return -1;
            }
        } else {
            let mut jumped_l250 = false;
            if kdflg == 1 {
                iflag = 2;
            }
            if rs1.abs() >= alim {
                let aphi = phid.abs();
                let aarg = argd.abs();
                rs1 += aphi.ln() - 0.25 * aarg.ln() - aic;
                if rs1.abs() > elim {
                    if rs1 > 0.0 {
                        return -1;
                    }
                    jumped_l250 = true;
                } else {
                    if kdflg == 1 {
                        iflag = 1;
                    }
                    if rs1 >= 0.0 && kdflg == 1 {
                        iflag = 3;
                    }
                }
            }
            if !jumped_l250 {
                let (ai_c, _nai, _idum1) = airy(argd.into(), 0, 2);
                let (dai_c, _ndai, idum) = airy(argd.into(), 1, 2);
                if idum == 4 {
                    return -2;
                }
                let ai = C64::from(ai_c);
                let dai = C64::from(dai_c);
                s2 = cs * phid * (ai * asumd + dai * bsumd);
                let c2r = s1.re;
                let c2i = s1.im;
                let c2m = c2r.exp() * css[iflag - 1].re;
                s1 = c2m * c64(c2i.cos(), c2i.sin());
                s2 *= s1;
                if iflag == 1 && uchk(s2, bry[0], tol) != 0 {
                    s2 = C64::ZERO;
                }
            }
        }

        // L250
        if yy <= 0.0 {
            s2 = s2.conj();
        }
        cy[kdflg - 1] = s2;
        c2 = s2;
        if iflag > 0 {
            s2 *= csr[iflag - 1];
        }
        let mut s1 = y[(kk - 1) as usize];
        if kode != 1 {
            let nw = s1s2(zr, &mut s1, &mut s2, asc, alim, &mut iuf);
            nz += nw;
        }
        y[(kk - 1) as usize] = s1 * cspn + s2;
        kk -= 1;
        cspn = -cspn;
        cs *= c64(0.0, -1.0);
        if c2 == C64::ZERO {
            kdflg = 1;
            continue;
        }
        if kdflg == 2 {
            k_end = k;
            break;
        }
        kdflg = 2;
    }
    if k_end == n + 1 {
        k_end = n;
    }

    let il = n - k_end;
    if il == 0 {
        return nz;
    }
    let mut s1 = cy[0];
    let mut s2 = cy[1];
    cs = csr[iflag - 1];
    let mut ascle = bry[iflag - 1];
    fn_val = (inu + i64::from(il)) as f64;
    for _i in 1..=il {
        let mut c2 = s2;
        s2 = s1 + (fn_val + fnf) * rz * c2;
        s1 = c2;
        fn_val -= 1.0;
        c2 = s2 * cs;
        let ck_val = c2;
        let mut c1 = y[(kk - 1) as usize];
        if kode != 1 {
            let nw = s1s2(zr, &mut c1, &mut c2, asc, alim, &mut iuf);
            nz += nw;
        }
        y[(kk - 1) as usize] = c1 * cspn + c2;
        kk -= 1;
        cspn = -cspn;
        if iflag < 3 {
            let c2m = ck_val.re.abs().max(ck_val.im.abs());
            if c2m > ascle {
                iflag += 1;
                ascle = bry[iflag - 1];
                s1 *= cs;
                s2 = ck_val;
                s1 *= css[iflag - 1];
                s2 *= css[iflag - 1];
                cs = csr[iflag - 1];
            }
        }
    }
    nz
}

#[allow(clippy::too_many_arguments)]
pub(super) fn uoik(
    z: C64,
    fnu: f64,
    kode: i32,
    ikflg: i32,
    n: i32,
    y: &mut [C64],
    tol: f64,
    elim: f64,
    alim: f64,
) -> i32 {
    let aic = 1.265512123484645396;
    let mut cwrk = [C64::ZERO; 16];

    let mut nuf = 0;
    let mut nn = n;
    let x = z.re;
    let zr = if x < 0.0 { -z } else { z };
    let zb = zr;
    let yy = zr.im;
    let mut ax = x.abs() * 3.0_f64.sqrt();
    let mut ay = yy.abs();
    let iform = if ay > ax { 2 } else { 1 };
    let mut gnu = fnu.max(1.0);
    if ikflg != 1 {
        let fnn = f64::from(nn);
        let gnn = fnu + fnn - 1.0;
        gnu = gnn.max(fnn);
    }

    let mut phi = C64::ZERO;
    let mut arg = C64::ZERO;
    let mut zeta1 = C64::ZERO;
    let mut zeta2 = C64::ZERO;
    let mut asum = C64::ZERO;
    let mut bsum = C64::ZERO;
    let mut sum = C64::ZERO;
    let mut zn = C64::ZERO;
    let mut aarg = 0.0;
    let mut cz;

    if iform != 2 {
        let mut init = 0;
        unik(
            zr, gnu, ikflg, 1, tol, &mut init, &mut phi, &mut zeta1, &mut zeta2, &mut sum,
            &mut cwrk,
        );
        cz = -zeta1 + zeta2;
    } else {
        zn = -zr * c64(0.0, 1.0);
        if yy <= 0.0 {
            zn.re = -zn.re;
        }
        unhj(
            zn, gnu, 1, tol, &mut phi, &mut arg, &mut zeta1, &mut zeta2, &mut asum, &mut bsum,
        );
        cz = zeta2 - zeta1;
        aarg = arg.abs();
    }
    if kode == 2 {
        cz -= zb;
    }
    if ikflg == 2 {
        cz = -cz;
    }
    let aphi = phi.abs();
    let mut rcz = cz.re;

    // Overflow test
    if rcz > elim {
        return -1;
    }
    if rcz >= alim {
        rcz += aphi.ln();
        if iform == 2 {
            rcz -= 0.25 * aarg.ln() + aic;
        }
        if rcz > elim {
            return -1;
        }
    } else {
        // Underflow test
        if rcz >= -elim {
            if rcz <= -alim {
                rcz += aphi.ln();
                if iform == 2 {
                    rcz -= 0.25 * aarg.ln() + aic;
                }
                if rcz > -elim {
                    let ascle = THRESHOLD_MIN / tol;
                    cz += phi.ln();
                    if iform != 1 {
                        cz -= 0.25 * arg.ln() + aic;
                    }
                    ax = rcz.exp() / tol;
                    ay = cz.im;
                    // Real-valued `ax * exp(ay)`, verbatim from the pinned amos.h:6420
                    // (Fortran ZUOIK and the loop below use the polar form). With a
                    // real `cz`, `uchk` returns 0, so this pre-test falls through to
                    // the normal computation; the `else` arm below is the refined
                    // `rcz <= -elim` whole-vector underflow (Fortran label 110), not a
                    // duplicate of this arm. See `mod.rs` ("`uoik` pre-test").
                    cz = C64::from(ax * ay.exp());
                    if uchk(cz, ascle, tol) != 0 {
                        for item in y.iter_mut().take(nn as usize) {
                            *item = C64::ZERO;
                        }
                        return nn;
                    }
                } else {
                    for item in y.iter_mut().take(nn as usize) {
                        *item = C64::ZERO;
                    }
                    return nn;
                }
            }
        } else {
            for item in y.iter_mut().take(nn as usize) {
                *item = C64::ZERO;
            }
            return nn;
        }
    }
    if ikflg == 2 || n == 1 {
        return nuf;
    }

    loop {
        gnu = fnu + f64::from(nn - 1);
        if iform != 2 {
            let mut init = 0;
            unik(
                zr, gnu, ikflg, 1, tol, &mut init, &mut phi, &mut zeta1, &mut zeta2, &mut sum,
                &mut cwrk,
            );
            cz = zeta2 - zeta1;
        } else {
            unhj(
                zn, gnu, 1, tol, &mut phi, &mut arg, &mut zeta1, &mut zeta2, &mut asum, &mut bsum,
            );
            cz = zeta2 - zeta1;
            aarg = phi.abs();
        }
        if kode == 2 {
            cz -= zb;
        }

        let aphi = phi.abs();
        rcz = cz.re;

        if rcz >= -elim {
            if rcz > -alim {
                return nuf;
            }
            rcz += aphi.ln();
            if iform == 2 {
                rcz -= 0.25 * aarg.ln() + aic;
            }
            if rcz > -elim {
                let ascle = THRESHOLD_MIN / tol;
                cz += phi.ln();
                if iform != 1 {
                    cz -= 0.25 * arg.ln() + aic;
                }
                ax = rcz.exp() / tol;
                ay = cz.im;
                cz = ax * c64(ay.cos(), ay.sin());
                if uchk(cz, ascle, tol) == 0 {
                    return nuf;
                }
            }
        }

        y[(nn - 1) as usize] = C64::ZERO;
        nn -= 1;
        nuf += 1;
        if nn == 0 {
            return nuf;
        }
    }
}
