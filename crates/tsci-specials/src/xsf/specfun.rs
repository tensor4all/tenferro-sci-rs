//! Kummer's function `M(a, b, x)`, Tricomi's function `U(a, b, x)` and the Legendre
//! function of integer order and arbitrary degree for `f64`.
//!
//! Ported from xsf (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`)
//! `include/xsf/cpu/specfun/specfun.h` (`chgm`, `cgama`, `chgu` and its helpers
//! `chgus`, `chgul`, `chgubi`, `chguit`, `gamma2`, `psi_spec`, `lpmv`, `lpmv0`) and
//! from the real wrappers `hyp1f1`, `hypu` and `pmv` of `include/xsf/cpu/specfun.h`.
//!
//! `specfun.h` is SciPy's C++ translation (Copyright (C) 2024 SciPy
//! developers, BSD-3-Clause) of the Fortran code of Shanjie Zhang and Jianming
//! Jin, "Computation of Special Functions" (Wiley, 1996), "Copyrighted but
//! permission granted to use code in programs"; see
//! `LICENSE-NOTICE-zhang-jin-specfun`.
//!
//! Deviations from upstream, in the code for `U(a, b, x)` and the `gamma2` and `psi_spec` it
//! calls: the C `(int)` casts of out-of-range values (undefined behaviour; the x86-64 result
//! is `INT_MIN`) are [`c_int`], and the loops whose length is an integer argument stop where
//! the result is already decided or are bounded (`gamma2`: when the product overflows, and its
//! limits directly from `|x| = 2^20` on; `psi_spec` beyond `2^20`: the asymptotic series;
//! `chgubi`: `|b| - 1` above [`MAX_INTEGER_B`] gives NaN; `chgul`: the terminating series stops at
//! an overflow and is limited to [`MAX_TERMINATING`] terms; `chgm`: a recurrence beyond
//! [`MAX_RECURRENCE`] steps gives NaN). Every cap also rejects the `INT_MIN` that [`c_int`] gives
//! from `2^31` on, which would otherwise pass it. See `docs/upstream-issues.md`.
//!
//! Other deviations from upstream: the integer arguments of the C code are `i32`
//! (the C signed overflow of `j * j` for orders above 46340 is computed in
//! `f64`); the complex logarithm of the gamma function is evaluated for the
//! real arguments `chgm` passes it, as `(re, im)` pairs; the `1e300` overflow
//! sentinel of `lpmv` is converted by [`pmv`], as in xsf.

use core::f64::consts::PI;

/// `static_cast<int>(x) == x`.
fn is_i32(x: f64) -> bool {
    f64::from(x as i32) == x
}

/// The C conversion `(int)x` as x86-64 evaluates it: truncation, and `INT_MIN` for NaN and for
/// a value outside the range of `int` (undefined behaviour in C).
fn c_int(x: f64) -> i32 {
    if x.is_nan() || x >= 2_147_483_648.0 || x <= -2_147_483_649.0 {
        i32::MIN
    } else {
        x as i32
    }
}

/// `(int)x == x` with [`c_int`].
pub(super) fn is_c_int(x: f64) -> bool {
    f64::from(c_int(x)) == x
}

/// Largest `|b| - 1` for which `chgubi` runs: its work is `O(150 |b|)` and the result is
/// already overflowed (infinite or NaN in xsf) for `|b| > 171`.
pub(crate) const MAX_INTEGER_B: i32 = 20_000;

/// Longest recurrence of [`chgm`] before NaN.
pub(super) const MAX_RECURRENCE: i32 = 1 << 22;

/// Largest number of terms of the terminating series of `chgul`.
pub(crate) const MAX_TERMINATING: i32 = 1 << 26;

/// Coefficients of the asymptotic series of `ln Γ` (`cgama`).
const CGAMA_A: [f64; 10] = [
    8.333333333333333e-02,
    -2.777777777777778e-03,
    7.936507936507937e-04,
    -5.952380952380952e-04,
    8.417508417508418e-04,
    -1.917526917526918e-03,
    6.410256410256410e-03,
    -2.955065359477124e-02,
    1.796443723688307e-01,
    -1.392432216905900e+00,
];

/// `ln Γ(xx + i yy)` as `(re, im)` (`cgama` with `kf = 0`). `1e300` for a
/// pole on the real axis.
pub(super) fn cgama_ln(mut xx: f64, mut yy: f64) -> (f64, f64) {
    let z1_real;
    if yy == 0.0 && xx <= 0.0 && is_i32(xx) {
        return (1e300, 0.0);
    } else if xx < 0.0 {
        z1_real = xx;
        xx = -xx;
        yy = -yy;
    } else {
        z1_real = xx;
    }
    let mut x0 = xx;
    let mut na = 0;
    if xx <= 7.0 {
        na = (7.0 - xx) as i32;
        x0 = xx + f64::from(na);
    }
    let mut az0 = x0.hypot(yy);
    let th = yy.atan2(x0);
    let mut gr = (x0 - 0.5) * az0.ln() - th * yy - x0 + 0.5 * (2.0 * PI).ln();
    let mut gi = th * (x0 - 0.5) + yy * az0.ln() - yy;
    for k in 1..11 {
        let t = az0.powf(f64::from(1 - 2 * k));
        gr += CGAMA_A[k as usize - 1] * t * ((2.0 * f64::from(k) - 1.0) * th).cos();
        gi += -CGAMA_A[k as usize - 1] * t * ((2.0 * f64::from(k) - 1.0) * th).sin();
    }
    if xx <= 7.0 {
        let mut gr1 = 0.0;
        let mut gi1 = 0.0;
        for j in 0..na {
            gr1 += 0.5 * ((xx + f64::from(j)).powf(2.0) + yy * yy).ln();
            gi1 += yy.atan2(xx + f64::from(j));
        }
        gr -= gr1;
        gi -= gi1;
    }
    if z1_real < 0.0 {
        az0 = xx.hypot(yy);
        let th1 = yy.atan2(xx);
        let sr = -(PI * xx).sin() * (PI * yy).cosh();
        let si = -(PI * xx).cos() * (PI * yy).sinh();
        let az1 = sr.hypot(si);
        let th2 = si.atan2(sr);
        gr = (PI / (az0 * az1)).ln() - gr;
        gi = -th1 - th2 - gi;
    }
    (gr, gi)
}

/// Real part of `exp(re + i im)`.
fn exp_re(re: f64, im: f64) -> f64 {
    re.exp() * im.cos()
}

/// Kummer's function `M(a, b, x)` (`chgm`); NaN for a NaN argument.
pub(crate) fn hyp1f1(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    chgm(x, a, b)
}

fn chgm(mut x: f64, mut a: f64, b: f64) -> f64 {
    let mut a0 = a;
    let x0 = x;
    let mut hg = 0.0;

    // DLMF 13.2.39
    if x < 0.0 {
        a = b - a;
        a0 = a;
        x = x.abs();
    }
    let mut nl = 0;
    let mut la = 0;
    if a >= 2.0 {
        // preparing terms for DLMF 13.3.1
        nl = 1;
        la = c_int(a);
        // Deviation: xsf runs the DLMF 13.3.1 recurrence `la` times, up to 2^31 steps (minutes); the
        // result of such a recurrence has no digits left, so NaN (docs/upstream-issues.md).
        // `la < 0`: a finite `a >= 2^31`, where `c_int` gives `INT_MIN` (it would pass the cap). An
        // infinite `a` keeps xsf's path (no recurrence steps; `M(inf, 2, 1) = inf`).
        if a.is_finite() && !(0..=MAX_RECURRENCE).contains(&la) {
            return f64::NAN;
        }
        a -= f64::from(la.wrapping_add(1));
    }
    let mut y0 = 0.0;
    let mut y1 = 0.0;
    for n in 0..(nl + 1) {
        if a0 >= 2.0 {
            a += 1.0;
        }
        if x <= 30.0 + b.abs() || a < 0.0 {
            hg = 1.0;
            let mut rg = 1.0;
            for j in 1..501 {
                let jf = f64::from(j);
                rg = rg * (a + (jf - 1.0)) / (jf * (b + (jf - 1.0))) * x;
                hg += rg;
                if hg != 0.0 && (rg / hg).abs() < 1e-15 {
                    // DLMF 13.2.39 (cf. above)
                    if x0 < 0.0 {
                        hg *= x0.exp();
                    }
                    break;
                }
            }
        } else {
            // DLMF 13.7.2 & 13.2.4, SUM2 corresponds to first sum
            let (cta_re, cta_im) = cgama_ln(a, 0.0);
            let (ctb_re, ctb_im) = cgama_ln(b, 0.0);
            let xg = b - a;
            let (ctba_re, ctba_im) = cgama_ln(xg, 0.0);
            let mut sum1 = 1.0;
            let mut sum2 = 1.0;
            let mut r1 = 1.0;
            let mut r2 = 1.0;
            for i in 1..9 {
                let i = f64::from(i);
                r1 = -r1 * (a + i - 1.0) * (a - b + i) / (x * i);
                r2 = -r2 * (b - a + i - 1.0) * (a - i) / (x * i);
                sum1 += r1;
                sum2 += r2;
            }
            let (hg1, hg2);
            if x0 >= 0.0 {
                hg1 =
                    exp_re(ctb_re - ctba_re, ctb_im - ctba_im) * x.powf(-a) * (PI * a).cos() * sum1;
                hg2 = exp_re(ctb_re - cta_re + x, ctb_im - cta_im) * x.powf(a - b) * sum2;
            } else {
                // DLMF 13.2.39 (cf. above)
                hg1 = exp_re(ctb_re - ctba_re + x0, ctb_im - ctba_im)
                    * x.powf(-a)
                    * (PI * a).cos()
                    * sum1;
                hg2 = exp_re(ctb_re - cta_re, ctb_im - cta_im) * x.powf(a - b) * sum2;
            }
            hg = hg1 + hg2;
        }
        if n == 0 {
            y0 = hg;
        }
        if n == 1 {
            y1 = hg;
        }
    }
    if a0 >= 2.0 {
        // DLMF 13.3.1
        for _ in 1..la {
            hg = ((2.0 * a - b + x) * y1 + (b - a) * y0) / a;
            y0 = y1;
            y1 = hg;
            a += 1.0;
        }
    }
    hg
}

/// Tricomi's function `U(a, b, x)` for `x > 0` (`chgu`). Returns the value, the method code
/// is not needed, and the error flag `isfer` (6: fewer than 6 significant digits, xsf then
/// returns NaN). The overflow sentinel is `1e300`.
pub(crate) fn chgu(x: f64, mut a: f64, mut b: f64) -> (f64, i32) {
    let aa = a - b + 1.0;
    let il1 = is_c_int(a) && a <= 0.0;
    let il2 = is_c_int(aa) && aa <= 0.0;
    let il3 = (a * (a - b + 1.0)).abs() / x <= 2.0;
    let bl1 = x <= 5.0 || (x <= 10.0 && a <= 2.0);
    let bl2 = x > 5.0 && x <= 12.5 && (a >= 1.0 && b >= a + 4.0);
    let bl3 = x > 12.5 && a >= 5.0 && b >= a + 5.0;
    let bn = is_c_int(b) && b != 0.0;

    let mut id = -100;
    let mut id1 = 0;
    let mut hu = 0.0;
    let mut hu1 = 0.0;
    if !is_c_int(b) {
        let (v, i) = chgus(x, a, b);
        hu = v;
        id1 = i;
        if id1 >= 9 {
            return (hu, 0);
        }
        hu1 = hu;
    }
    if il1 || il2 || il3 {
        let (v, i) = chgul(x, a, b);
        hu = v;
        id = i;
        if id >= 9 {
            return (hu, 0);
        }
        if id1 > id {
            id = id1;
            hu = hu1;
        }
    }
    if a >= 1.0 {
        if bn && (bl1 || bl2 || bl3) {
            let (v, i) = chgubi(x, a, b);
            hu = v;
            id = i;
        } else {
            let (v, i) = chguit(x, a, b);
            hu = v;
            id = i;
        }
    } else if b <= a {
        let b00 = b;
        a -= b - 1.0;
        b = 2.0 - b;
        let (v, i) = chguit(x, a, b);
        hu = v * x.powf(1.0 - b00);
        id = i;
    } else if bn {
        // xsf writes `bn && (~il1)`: the bitwise complement of 0 or 1 is non-zero, so this is `bn`.
        let (v, i) = chgubi(x, a, b);
        hu = v;
        id = i;
    }
    (hu, if id < 6 { 6 } else { 0 })
}

/// `U(a, b, x)` for integer `b` (`chgubi`) and the estimated number of significant digits.
fn chgubi(x: f64, a: f64, b: f64) -> (f64, i32) {
    const EL: f64 = 0.5772156649015329;
    let mut id = -100;
    let n = c_int((b - 1.0).abs());
    // `n < 0`: `|b - 1| >= 2^31` (`c_int` gives `INT_MIN`, and `n - 1` below would overflow).
    if !(0..=MAX_INTEGER_B).contains(&n) {
        // O(150 n) work, and the result has long overflowed (infinite or NaN in xsf).
        return (f64::NAN, id);
    }
    let mut rn1 = 1.0;
    let mut rn = 1.0;
    for j in 1..=n {
        rn *= f64::from(j);
        if j == n - 1 {
            rn1 = rn;
        }
    }
    let ps = psi_spec(a);
    let ga = gamma2(a);
    let (a0, a1, a2, ga1, ua, ub);
    if b > 0.0 {
        a0 = a;
        a1 = a - f64::from(n);
        a2 = a1;
        ga1 = gamma2(a1);
        ua = (-1.0f64).powf(f64::from(n - 1)) / (rn * ga1);
        ub = rn1 / ga * x.powf(-f64::from(n));
    } else {
        a0 = a + f64::from(n);
        a1 = a0;
        a2 = a;
        ga1 = gamma2(a1);
        ua = (-1.0f64).powf(f64::from(n - 1)) / (rn * ga) * x.powf(f64::from(n));
        ub = rn1 / ga1;
    }
    let _ = a1;
    let mut hm1 = 1.0;
    let mut r = 1.0;
    let mut hmax: f64 = 0.0;
    let mut hmin: f64 = 1e300;
    let mut h0 = 0.0;
    for k in 1..=150 {
        let kf = f64::from(k);
        r = r * (a0 + kf - 1.0) * x / (f64::from(n + k) * kf);
        hm1 += r;
        let hu1 = hm1.abs();
        if hu1 > hmax {
            hmax = hu1;
        }
        if hu1 < hmin {
            hmin = hu1;
        }
        if (hm1 - h0).abs() < hm1.abs() * 1.0e-15 {
            break;
        }
        h0 = hm1;
    }

    let da1 = hmax.log10();
    let mut da2 = 0.0;
    if hmin != 0.0 {
        da2 = hmin.log10();
    }

    id = 15_i32.wrapping_sub(c_int((da1 - da2).abs()));
    hm1 *= x.ln();
    let mut s0 = 0.0;

    for m in 1..=n {
        let mf = f64::from(m);
        if b >= 0.0 {
            s0 -= 1.0 / mf;
        }
        if b < 0.0 {
            s0 += (1.0 - a) / (mf * (a + mf - 1.0));
        }
    }

    let mut hm2 = ps + 2.0 * EL + s0;
    r = 1.0;
    hmax = 0.0;
    hmin = 1.0e+300;

    for k in 1..=150 {
        let kf = f64::from(k);
        let mut s1 = 0.0;
        let mut s2 = 0.0;

        if b > 0.0 {
            for m in 1..=k {
                let mf = f64::from(m);
                s1 -= (mf + 2.0 * a - 2.0) / (mf * (mf + a - 1.0));
            }
            for m in 1..=n {
                s2 += 1.0 / f64::from(k + m);
            }
        } else {
            for m in 1..=(k + n) {
                let mf = f64::from(m);
                s1 += (1.0 - a) / (mf * (mf + a - 1.0));
            }
            for m in 1..=k {
                s2 += 1.0 / f64::from(m);
            }
        }

        let hw = 2.0 * EL + ps + s1 - s2;
        r = r * (a0 + kf - 1.0) * x / (f64::from(n + k) * kf);
        hm2 += r * hw;
        let hu2 = hm2.abs();

        if hu2 > hmax {
            hmax = hu2;
        }

        if hu2 < hmin {
            hmin = hu2;
        }

        if ((hm2 - h0) / hm2).abs() < 1.0e-15 {
            break;
        }

        h0 = hm2;
    }

    let db1 = hmax.log10();
    let mut db2 = 0.0;
    if hmin != 0.0 {
        db2 = hmin.log10();
    }
    let mut id1 = 15_i32.wrapping_sub(c_int((db1 - db2).abs()));
    if id1 < id {
        id = id1;
    }
    let mut hm3 = 1.0;
    if n == 0 {
        hm3 = 0.0;
    }
    r = 1.0;
    for k in 1..n {
        let kf = f64::from(k);
        r = r * (a2 + kf - 1.0) / (f64::from(k - n) * kf) * x;
        hm3 += r;
    }
    let sa = ua * (hm1 + hm2);
    let sb = ub * hm3;
    let hu = sa + sb;
    let mut id2 = 0;
    if sa != 0.0 {
        id1 = c_int(sa.abs().log10());
    }
    if hu != 0.0 {
        id2 = c_int(hu.abs().log10());
    }
    if sa * sb < 0.0 {
        id = id.wrapping_sub(id1.wrapping_sub(id2).wrapping_abs());
    }
    (hu, id)
}

/// Gauss-Legendre nodes `t` and weights `w` (30 points on `(0, 1)`) of `chguit`.
const CHGUIT_T: [f64; 30] = [
    0.259597723012478e-01,
    0.778093339495366e-01,
    0.129449135396945e+00,
    0.180739964873425e+00,
    0.231543551376029e+00,
    0.281722937423262e+00,
    0.331142848268448e+00,
    0.379670056576798e+00,
    0.427173741583078e+00,
    0.473525841761707e+00,
    0.518601400058570e+00,
    0.562278900753945e+00,
    0.604440597048510e+00,
    0.644972828489477e+00,
    0.683766327381356e+00,
    0.720716513355730e+00,
    0.755723775306586e+00,
    0.788693739932264e+00,
    0.819537526162146e+00,
    0.848171984785930e+00,
    0.874519922646898e+00,
    0.898510310810046e+00,
    0.920078476177628e+00,
    0.939166276116423e+00,
    0.955722255839996e+00,
    0.969701788765053e+00,
    0.981067201752598e+00,
    0.989787895222222e+00,
    0.995840525118838e+00,
    0.999210123227436e+00,
];
const CHGUIT_W: [f64; 30] = [
    0.519078776312206e-01,
    0.517679431749102e-01,
    0.514884515009810e-01,
    0.510701560698557e-01,
    0.505141845325094e-01,
    0.498220356905502e-01,
    0.489955754557568e-01,
    0.480370318199712e-01,
    0.469489888489122e-01,
    0.457343797161145e-01,
    0.443964787957872e-01,
    0.429388928359356e-01,
    0.413655512355848e-01,
    0.396806954523808e-01,
    0.378888675692434e-01,
    0.359948980510845e-01,
    0.340038927249464e-01,
    0.319212190192963e-01,
    0.297524915007890e-01,
    0.275035567499248e-01,
    0.251804776215213e-01,
    0.227895169439978e-01,
    0.203371207294572e-01,
    0.178299010142074e-01,
    0.152746185967848e-01,
    0.126781664768159e-01,
    0.100475571822880e-01,
    0.738993116334531e-02,
    0.471272992695363e-02,
    0.202681196887362e-02,
];

/// `U(a, b, x)` for `a > 0` by Gauss-Legendre integration of DLMF 13.4.4 (`chguit`), and the
/// estimated number of significant digits.
fn chguit(x: f64, a: f64, b: f64) -> (f64, i32) {
    let id = 9;
    // DLMF 13.4.4, integration up to C=12/X
    let a1 = a - 1.0;
    let b1 = b - a - 1.0;
    let c = 12.0 / x;
    let mut hu0 = 0.0;
    let mut hu1 = 0.0;
    let mut m = 10;
    while m <= 100 {
        hu1 = 0.0;
        let g = 0.5 * c / f64::from(m);
        let mut d = g;
        for _ in 1..(m + 1) {
            let mut s = 0.0;
            for k in 1..=30 {
                let t1 = d + g * CHGUIT_T[k - 1];
                let t2 = d - g * CHGUIT_T[k - 1];
                let f1 = (-x * t1).exp() * t1.powf(a1) * (1.0 + t1).powf(b1);
                let f2 = (-x * t2).exp() * t2.powf(a1) * (1.0 + t2).powf(b1);
                s += CHGUIT_W[k - 1] * (f1 + f2);
            }
            hu1 += s * g;
            d += 2.0 * g;
        }
        if (1.0 - hu0 / hu1).abs() < 1.0e-9 {
            break;
        }
        hu0 = hu1;
        m += 5;
    }
    let mut ga = gamma2(a);
    hu1 /= ga;
    // DLMF 13.4.4 with substitution t=C/(1-u)
    // integration u from 0 to 1, i.e. t from C=12/X to infinity
    let mut hu2 = 0.0;
    let mut m = 2;
    while m <= 10 {
        hu2 = 0.0;
        let g = 0.5 / f64::from(m);
        let mut d = g;
        for _ in 1..=m {
            let mut s = 0.0;
            for k in 1..=30 {
                let t1 = d + g * CHGUIT_T[k - 1];
                let t2 = d - g * CHGUIT_T[k - 1];
                let t3 = c / (1.0 - t1);
                let t4 = c / (1.0 - t2);
                let f1 = t3 * t3 / c * (-x * t3).exp() * t3.powf(a1) * (1.0 + t3).powf(b1);
                let f2 = t4 * t4 / c * (-x * t4).exp() * t4.powf(a1) * (1.0 + t4).powf(b1);
                s += CHGUIT_W[k - 1] * (f1 + f2);
            }
            hu2 += s * g;
            d += 2.0 * g;
        }
        if (1.0 - hu0 / hu2).abs() < 1.0e-9 {
            break;
        }
        hu0 = hu2;
        m += 2;
    }
    ga = gamma2(a);
    hu2 /= ga;
    (hu1 + hu2, id)
}

/// `U(a, b, x)` for large `x` (`chgul`) and the estimated number of significant digits.
fn chgul(x: f64, a: f64, b: f64) -> (f64, i32) {
    let aa = a - b + 1.0;
    let il1 = is_c_int(a) && a <= 0.0;
    let il2 = is_c_int(aa) && aa <= 0.0;
    let mut nm = 0;
    if il1 {
        nm = c_int(a.abs());
    }
    if il2 {
        nm = c_int(aa.abs());
    }
    // IL1: DLMF 13.2.7 with k=-s-a
    // IL2: DLMF 13.2.8
    let mut hu;
    let id;
    if il1 || il2 {
        // `nm < 0`: `2^31` terms (`c_int` gives `INT_MIN`, and the loop would not run).
        if !(0..=MAX_TERMINATING).contains(&nm) {
            return (f64::NAN, -100);
        }
        hu = 1.0;
        let mut r = 1.0;
        for k in 1..=nm {
            let kf = f64::from(k);
            r = -r * (a + (kf - 1.0)) * (a - b + kf) / (kf * x);
            hu += r;
            if !r.is_finite() {
                // The terms have overflowed: the sum is infinite or NaN from here on, and
                // xsf's loop only runs on to `nm`.
                if r.is_nan() {
                    hu = f64::NAN;
                }
                break;
            }
        }
        hu *= x.powf(-a);
        id = 10;
    } else {
        // DLMF 13.7.3
        hu = 1.0;
        let mut r = 1.0;
        let mut r0 = 0.0;
        let mut ra = 0.0;
        for k in 1..=25 {
            let kf = f64::from(k);
            r = -r * (a + kf - 1.0) * (a - b + kf) / (kf * x);
            ra = r.abs();
            if (k > 5 && ra >= r0) || ra < 1e-15 {
                break;
            }
            r0 = ra;
            hu += r;
        }
        id = if ra == 0.0 {
            15
        } else {
            c_int(ra.log10().abs())
        };
        hu *= x.powf(-a);
    }
    (hu, id)
}

/// `U(a, b, x)` for small `x` and non-integer `b` (`chgus`) and the estimated number of
/// significant digits.
fn chgus(x: f64, a: f64, b: f64) -> (f64, i32) {
    // DLMF 13.2.42 with prefactors rewritten according to
    // DLMF 5.5.3, M(a, b, x) with DLMF 13.2.2
    let ga = gamma2(a);
    let gb = gamma2(b);
    let gab = gamma2(1.0 + a - b);
    let gb2 = gamma2(2.0 - b);
    let hu0 = PI / (PI * b).sin();
    let mut r1 = hu0 / (gab * gb);
    let mut r2 = hu0 * x.powf(1.0 - b) / (ga * gb2);
    let mut hu = r1 - r2;
    let mut hmax: f64 = 0.0;
    let mut hmin: f64 = 1e300;
    let mut h0 = 0.0;
    for j in 1..151 {
        let jf = f64::from(j);
        r1 = r1 * (a + (jf - 1.0)) / (jf * (b + (jf - 1.0))) * x;
        r2 = r2 * (a - b + jf) / (jf * (1.0 - b + jf)) * x;
        hu += r1 - r2;
        let hua = hu.abs();
        if hua > hmax {
            hmax = hua;
        }
        if hua < hmin {
            hmin = hua;
        }
        if (hu - h0).abs() < hu.abs() * 1e-15 {
            break;
        }
        h0 = hu;
    }
    let d1 = hmax.log10();
    let mut d2 = 0.0;
    if hmin != 0.0 {
        d2 = hmin.log10();
    }
    // C: `*id = 15 - (d1 - d2 < 0 ? d2 - d1 : d1 - d2)` assigns a double to an int.
    let diff = if d1 - d2 < 0.0 { d2 - d1 } else { d1 - d2 };
    (hu, c_int(15.0 - diff))
}

/// Tricomi's function `U(a, b, x)` as xsf's `hypu` returns it: NaN where `chgu` reports fewer
/// than 6 digits, `+inf` for the overflow sentinel.
pub(crate) fn hypu(a: f64, b: f64, x: f64) -> f64 {
    let (mut out, isfer) = chgu(x, a, b);
    if out == 1e300 {
        out = f64::INFINITY;
    }
    if isfer != 0 {
        out = f64::NAN;
    }
    out
}

/// Coefficients of the series of `1/Γ` around 0 (`gamma2`).
const GAMMA2_G: [f64; 26] = [
    1.0000000000000000e+00,
    0.5772156649015329e+00,
    -0.6558780715202538e+00,
    -0.4200263503409520e-01,
    0.1665386113822915e+00,
    -0.4219773455554430e-01,
    -0.9621971527877000e-02,
    0.7218943246663000e-02,
    -0.1165167591859100e-02,
    -0.2152416741149000e-03,
    0.1280502823882000e-03,
    -0.2013485478070000e-04,
    -0.1250493482100000e-05,
    0.1133027232000000e-05,
    -0.2056338417000000e-06,
    0.6116095000000000e-08,
    0.5002007500000000e-08,
    -0.1181274600000000e-08,
    0.1043427000000000e-09,
    0.7782300000000000e-11,
    -0.3696800000000000e-11,
    0.5100000000000000e-12,
    -0.2060000000000000e-13,
    -0.5400000000000000e-14,
    0.1400000000000000e-14,
    0.1000000000000000e-15,
];

/// `Γ(x)` for `x` not a non-positive integer (`gamma2`); `1e300` there.
pub(super) fn gamma2(x: f64) -> f64 {
    // Deviation: from `|x| = 2^20` on, the product below has overflowed long before its end (at
    // `|x| > 171.6`), and `c_int` of `|x| >= 2^31` is `INT_MIN` (the loop would not run, and
    // `m + 1` overflows at `2^31 - 1`): the limits directly. `1e300` at the poles, as below.
    if x.abs() >= 1_048_576.0 {
        if x > 0.0 {
            return f64::INFINITY;
        }
        if x == x.floor() {
            return 1e300;
        }
        // Γ(x) for x in (n - 1, n), n <= 0, has the sign (-1)^n: `floor(x)` odd is negative.
        return if x.floor() % 2.0 == 0.0 { 0.0 } else { -0.0 };
    }
    if is_c_int(x) {
        if x > 0.0 {
            let mut ga = 1.0;
            let m = c_int(x - 1.0);
            for k in 2..(m + 1) {
                ga *= f64::from(k);
                if ga.is_infinite() {
                    break; // stays infinite
                }
            }
            ga
        } else {
            1e300
        }
    } else {
        let mut r = 1.0;
        let z = if x.abs() > 1.0 {
            let za = x.abs();
            let m = c_int(za);
            for k in 1..(m + 1) {
                r *= za - f64::from(k);
                if r.is_infinite() {
                    break; // the factors are finite and non-zero: stays infinite
                }
            }
            za - f64::from(m)
        } else {
            x
        };
        let mut gr = GAMMA2_G[25];
        for k in (1..26).rev() {
            gr *= z;
            gr += GAMMA2_G[k - 1];
        }
        let mut ga = 1.0 / (gr * z);
        if x.abs() > 1.0 {
            ga *= r;
            if x < 0.0 {
                ga = -PI / (x * ga * (PI * x).sin());
            }
        }
        ga
    }
}

/// `ψ(x)` (`psi_spec`); `1e300` at the poles.
fn psi_spec(x: f64) -> f64 {
    const A: [f64; 8] = [
        -0.8333333333333e-01,
        0.83333333333333333e-02,
        -0.39682539682539683e-02,
        0.41666666666666667e-02,
        -0.75757575757575758e-02,
        0.21092796092796093e-01,
        -0.83333333333333333e-01,
        0.4432598039215686,
    ];
    const EL: f64 = 0.5772156649015329;
    let mut s = 0.0;
    let mut xa = x.abs();
    let mut ps;

    if is_c_int(x) && x <= 0.0 {
        return 1e300;
    } else if is_c_int(xa) && xa <= 1_048_576.0 {
        let n = c_int(xa);
        for k in 1..n {
            s += 1.0 / f64::from(k);
        }
        ps = -EL + s;
    } else if is_c_int(xa + 0.5) && xa <= 1_048_576.0 {
        let n = c_int(xa - 0.5);
        for k in 1..(n + 1) {
            s += 1.0 / (2.0 * f64::from(k) - 1.0);
        }
        ps = -EL + 2.0 * s - 1.386294361119891; // 2*log(2)
    } else {
        // Beyond 2^20 an integer or half-integer takes this asymptotic branch too: the loops
        // above are O(xa) and the series is exact to the last bit there.
        if xa < 10.0 {
            let n = c_int(10.0 - f64::from(c_int(xa)));
            for k in 0..n {
                s += 1.0 / (xa + f64::from(k));
            }
            xa += f64::from(n);
        }
        let x2 = 1.0 / (xa * xa);
        ps = xa.ln() - 0.5 / xa;
        ps += x2
            * (((((((A[7] * x2 + A[6]) * x2 + A[5]) * x2 + A[4]) * x2 + A[3]) * x2 + A[2]) * x2
                + A[1])
                * x2
                + A[0]);
        ps -= s;
    }
    if x < 0.0 {
        ps -= PI * (PI * x).cos() / (PI * x).sin() + 1.0 / x;
    }
    ps
}

/// `P_v^m(x)` for `-1 <= x <= 1`, order `m`, degree `v` (`lpmv`). `±1e300`
/// stands for an infinity.
fn lpmv(x: f64, m: i32, v: f64) -> f64 {
    if x == -1.0 && v != f64::from(v as i32) {
        return if m == 0 {
            let vs = (v * PI).sin() / (v * PI);
            if vs > 0.0 {
                -1e300
            } else {
                1e300
            }
        } else {
            1e300
        };
    }
    let mut vx = v;
    let mut mx = m;
    // DLMF 14.9.5
    if v < 0.0 {
        vx = -vx - 1.0;
    }
    let mut neg_m = false;
    if m < 0 {
        if (vx + f64::from(m) + 1.0) > 0.0 || vx != f64::from(vx as i32) {
            neg_m = true;
            mx = -m;
        } else {
            // We don't handle cases where DLMF 14.9.3 doesn't help
            return f64::NAN;
        }
    }
    let nv = vx as i32;
    let v0 = vx - f64::from(nv);
    let mut pmv;
    if nv > 2 && nv > mx {
        // Up-recursion on degree, AMS 8.5.3 / DLMF 14.10.3
        let mut p0 = lpmv0(v0 + f64::from(mx), mx, x);
        let mut p1 = lpmv0(v0 + f64::from(mx) + 1.0, mx, x);
        pmv = p1;
        for j in (mx + 2)..(nv + 1) {
            let jf = f64::from(j);
            pmv = ((2.0 * (v0 + jf) - 1.0) * x * p1 - (v0 + jf - 1.0 + f64::from(mx)) * p0)
                / (v0 + jf - f64::from(mx));
            p0 = p1;
            p1 = pmv;
        }
    } else {
        pmv = lpmv0(vx, mx, x);
    }
    if neg_m && pmv.abs() < 1.0e300 {
        // DLMF 14.9.3
        let g1 = gamma2(vx - f64::from(mx) + 1.0);
        let g2 = gamma2(vx + f64::from(mx) + 1.0);
        pmv = pmv * g1 / g2 * f64::powi(-1.0, mx);
    }
    pmv
}

/// `P_v^m(x)` for `-1 <= x <= 1`, order `m` and degree `v >= 0` (`lpmv0`).
fn lpmv0(v: f64, m: i32, x: f64) -> f64 {
    const PI_: f64 = 3.141592653589793;
    const EL: f64 = 0.5772156649015329;
    const EPS: f64 = 1e-14;

    let nv = v as i32;
    let v0 = v - f64::from(nv);

    if x == -1.0 && v != f64::from(nv) {
        if m == 0 {
            return -1.0e+300;
        }
        return 1.0e+300;
    }

    let mf = f64::from(m);
    let mut c0 = 1.0;
    if m != 0 {
        let mut rg = v * (v + mf);
        for j in 1..m {
            let jf = f64::from(j);
            rg *= v * v - jf * jf;
        }
        let xq = (1.0 - x * x).sqrt();
        let mut r0 = 1.0;
        for j in 1..(m + 1) {
            r0 = 0.5 * r0 * xq / f64::from(j);
        }
        c0 = r0 * rg;
        if !c0.is_finite() && rg.is_infinite() && r0 != 0.0 {
            // `rg` (a product of m factors of size v^2) overflows before the
            // equally many factors `xq / 2j` of `r0` bring it back: pair them
            // (`pmv(100, 150, 0.5)` is -8.9e212; tensor4all/tenferro-sci-rs#61).
            c0 = v * (v + mf);
            for j in 1..m {
                let jf = f64::from(j);
                c0 *= (v * v - jf * jf) * (0.5 * xq / jf);
            }
            c0 *= 0.5 * xq / mf;
        }
    }

    if v0 == 0.0 {
        // DLMF 14.3.4, 14.7.17, 15.2.4
        let mut pmv = 1.0;
        let mut r = 1.0;
        for k in 1..(nv - m + 1) {
            r = 0.5 * r * (f64::from(-nv + m + k) - 1.0) * f64::from(nv + m + k)
                / f64::from(k * (k + m))
                * (1.0 + x);
            pmv += r;
        }
        f64::powi(-1.0, nv) * c0 * pmv
    } else if x >= -0.35 {
        // DLMF 14.3.4, 15.2.1
        let mut pmv = 1.0;
        let mut r = 1.0;
        for k in 1..101 {
            let kf = f64::from(k);
            r = 0.5 * r * (-v + mf + kf - 1.0) * (v + mf + kf) / (kf * (mf + kf)) * (1.0 - x);
            pmv += r;
            if k > 12 && (r / pmv).abs() < EPS {
                break;
            }
        }
        f64::powi(-1.0, m) * c0 * pmv
    } else {
        // DLMF 14.3.5, 15.8.10
        let vs = (v * PI_).sin() / PI_;
        let mut pv0 = 0.0;
        if m != 0 {
            let qr = ((1.0 - x) / (1.0 + x)).sqrt();
            let mut r2 = 1.0;
            for j in 1..(m + 1) {
                r2 *= qr * f64::from(j);
            }
            let mut s0 = 1.0;
            let mut r1 = 1.0;
            for k in 1..m {
                let kf = f64::from(k);
                r1 = 0.5 * r1 * (-v + kf - 1.0) * (v + kf) / (kf * (kf - mf)) * (1.0 + x);
                s0 += r1;
            }
            pv0 = -vs * r2 / mf * s0;
        }

        let pa = 2.0 * (psi_spec(v) + EL) + PI_ / (PI_ * v).tan() + 1.0 / v;
        let mut s1 = 0.0;
        for j in 1..(m + 1) {
            let jf = f64::from(j);
            s1 += (jf * jf + v * v) / (jf * (jf * jf - v * v));
        }
        let mut pmv = pa + s1 - 1.0 / (mf - v) + (0.5 * (1.0 + x)).ln();
        let mut r = 1.0;
        for k in 1..101 {
            let kf = f64::from(k);
            r = 0.5 * r * (-v + mf + kf - 1.0) * (v + mf + kf) / (kf * (kf + mf)) * (1.0 + x);
            let mut s = 0.0;
            for j in 1..(m + 1) {
                let kj = f64::from(k + j);
                s += (kj * kj + v * v) / (kj * (kj * kj - v * v));
            }

            let mut s2 = 0.0;
            for j in 1..(k + 1) {
                let jf = f64::from(j);
                s2 += 1.0 / (jf * (jf * jf - v * v));
            }

            let pss = pa + s + 2.0 * v * v * s2 - 1.0 / (mf + kf - v) + (0.5 * (1.0 + x)).ln();
            let r2 = pss * r;
            pmv += r2;
            if (r2 / pmv).abs() < EPS {
                break;
            }
        }
        pv0 + pmv * vs * c0
    }
}

/// `P_v^m(x)` of integer order `m` (xsf `pmv`): NaN for a non-integer `m`,
/// and the `±1e300` sentinel of `lpmv` converted to an infinity.
pub(crate) fn pmv(m: f64, v: f64, x: f64) -> f64 {
    if m != m.floor() {
        return f64::NAN;
    }
    let int_m = m as i32;
    let out = lpmv(x, int_m, v);
    if out == 1.0e300 {
        f64::INFINITY
    } else if out == -1.0e300 {
        f64::NEG_INFINITY
    } else {
        out
    }
}
