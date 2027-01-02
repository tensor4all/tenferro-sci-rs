//! Characteristic values, angular functions and modified (radial) functions of
//! Mathieu's equation for `f64`.
//!
//! Ported from xsf (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`):
//! `include/xsf/cpu/mathieu_legacy.h` (the wrappers `cem_cva`, `sem_cva`, `cem`,
//! `sem`, `mcm1`, `mcm2`, `msm1`, `msm2`) and the routines it calls in
//! `include/xsf/cpu/specfun/specfun.h` (`cva2`, `cv0`, `cvql`, `cvqm`, `cvf`,
//! `refine`, `fcoef`, `mtu0`, `mtu12`, `jynb`, `jynbh`).
//!
//! `specfun.h` is SciPy's C++ translation (Copyright (C) 2024 SciPy developers,
//! BSD-3-Clause; `LICENSE-BSD-3-Clause-xsf`) of the Fortran code of Shanjie Zhang
//! and Jianming Jin, "Computation of Special Functions" (Wiley, 1996),
//! "Copyrighted but permission granted to use code in programs"; see
//! `LICENSE-NOTICE-zhang-jin-specfun`.

// Keep upstream decimal literals verbatim.
#![allow(clippy::excessive_precision)]

use super::specfun_msta::{msta1, msta2};

/// Number of expansion coefficients of `fcoef`.
const NCOEF: usize = 251;

/// Largest order accepted by the characteristic values.
pub(crate) const MAX_ORDER: f64 = 1_000_000.0;

/// Zhang and Jin's case code `KD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `ce_m`, `m` even (`KD = 1`).
    CeEven,
    /// `ce_m`, `m` odd (`KD = 2`).
    CeOdd,
    /// `se_m`, `m` odd (`KD = 3`).
    SeOdd,
    /// `se_m`, `m` even (`KD = 4`).
    SeEven,
}

use Kind::{CeEven, CeOdd, SeEven, SeOdd};

impl Kind {
    fn ce(m: i32) -> Self {
        if m % 2 == 0 {
            CeEven
        } else {
            CeOdd
        }
    }

    fn se(m: i32) -> Self {
        if m % 2 == 0 {
            SeEven
        } else {
            SeOdd
        }
    }
}

/// Initial characteristic value for `m <= 12`, `q <= 3 m` or `q >= m^2`.
fn cv0(kd: Kind, m: i32, q: f64) -> f64 {
    let q2 = q * q;
    match m {
        0 => {
            if q <= 1.0 {
                (((0.0036392 * q2 - 0.0125868) * q2 + 0.0546875) * q2 - 0.5) * q2
            } else if q <= 10.0 {
                ((3.999267e-3 * q - 9.638957e-2) * q - 0.88297) * q + 0.5542818
            } else {
                cvql(kd, m, q)
            }
        }
        1 => {
            if q <= 1.0 && kd == CeOdd {
                (((-6.51e-4 * q - 0.015625) * q - 0.125) * q + 1.0) * q + 1.0
            } else if q <= 1.0 && kd == SeOdd {
                (((-6.51e-4 * q + 0.015625) * q - 0.125) * q - 1.0) * q + 1.0
            } else if q <= 10.0 && kd == CeOdd {
                (((-4.94603e-4 * q + 1.92917e-2) * q - 0.3089229) * q + 1.33372) * q + 0.811752
            } else if q <= 10.0 && kd == SeOdd {
                ((1.971096e-3 * q - 5.482465e-2) * q - 1.152218) * q + 1.10427
            } else {
                cvql(kd, m, q)
            }
        }
        2 => {
            if q <= 1.0 && kd == CeEven {
                (((-0.0036391 * q2 + 0.0125888) * q2 - 0.0551939) * q2 + 0.416667) * q2 + 4.0
            } else if q <= 1.0 && kd == SeEven {
                (0.0003617 * q2 - 0.0833333) * q2 + 4.0
            } else if q <= 15.0 && kd == CeEven {
                (((3.200972e-4 * q - 8.667445e-3) * q - 1.829032e-4) * q + 0.9919999) * q
                    + 3.3290504
            } else if q <= 10.0 && kd == SeEven {
                ((2.38446e-3 * q - 0.08725329) * q - 4.732542e-3) * q + 4.00909
            } else {
                cvql(kd, m, q)
            }
        }
        3 => {
            if q <= 1.0 && kd == CeOdd {
                ((6.348e-4 * q + 0.015625) * q + 0.0625) * q2 + 9.0
            } else if q <= 1.0 && kd == SeOdd {
                ((6.348e-4 * q - 0.015625) * q + 0.0625) * q2 + 9.0
            } else if q <= 20.0 && kd == CeOdd {
                (((3.035731e-4 * q - 1.453021e-2) * q + 0.19069602) * q - 0.1039356) * q + 8.9449274
            } else if q <= 15.0 && kd == SeOdd {
                ((9.369364e-5 * q - 0.03569325) * q + 0.2689874) * q + 8.771735
            } else {
                cvql(kd, m, q)
            }
        }
        4 => {
            if q <= 1.0 && kd == CeEven {
                ((-2.1e-6 * q2 + 5.012e-4) * q2 + 0.0333333) * q2 + 16.0
            } else if q <= 1.0 && kd == SeEven {
                ((3.7e-6 * q2 - 3.669e-4) * q2 + 0.0333333) * q2 + 16.0
            } else if q <= 25.0 && kd == CeEven {
                (((1.076676e-4 * q - 7.9684875e-3) * q + 0.17344854) * q - 0.5924058) * q
                    + 16.620847
            } else if q <= 20.0 && kd == SeEven {
                ((-7.08719e-4 * q + 3.8216144e-3) * q + 0.1907493) * q + 15.744
            } else {
                cvql(kd, m, q)
            }
        }
        5 => {
            if q <= 1.0 && kd == CeOdd {
                ((6.8e-6 * q + 1.42e-5) * q2 + 0.0208333) * q2 + 25.0
            } else if q <= 1.0 && kd == SeOdd {
                ((-6.8e-6 * q + 1.42e-5) * q2 + 0.0208333) * q2 + 25.0
            } else if q <= 35.0 && kd == CeOdd {
                (((2.238231e-5 * q - 2.983416e-3) * q + 0.10706975) * q - 0.600205) * q + 25.93515
            } else if q <= 25.0 && kd == SeOdd {
                ((-7.425364e-4 * q + 2.18225e-2) * q + 4.16399e-2) * q + 24.897
            } else {
                cvql(kd, m, q)
            }
        }
        6 => {
            if q <= 1.0 {
                (4e-6 * q2 + 0.0142857) * q2 + 36.0
            } else if q <= 40.0 && kd == CeEven {
                (((-1.66846e-5 * q + 4.80263e-4) * q + 2.53998e-2) * q - 0.181233) * q + 36.423
            } else if q <= 35.0 && kd == SeEven {
                ((-4.57146e-4 * q + 2.16609e-2) * q - 2.349616e-2) * q + 35.99251
            } else {
                cvql(kd, m, q)
            }
        }
        7 => {
            if q <= 10.0 {
                cvqm(m, q)
            } else if q <= 50.0 && kd == CeOdd {
                (((-1.411114e-5 * q + 9.730514e-4) * q - 3.097887e-3) * q + 3.533597e-2) * q
                    + 49.0547
            } else if q <= 40.0 && kd == SeOdd {
                ((-3.043872e-4 * q + 2.05511e-2) * q - 9.16292e-2) * q + 49.19035
            } else {
                cvql(kd, m, q)
            }
        }
        _ => {
            let fm = f64::from(m);
            if q <= 3.0 * fm {
                cvqm(m, q)
            } else if q > fm * fm {
                cvql(kd, m, q)
            } else {
                match (m, kd) {
                    (8, CeEven) => {
                        (((8.634308e-6 * q - 2.100289e-3) * q + 0.169072) * q - 4.64336) * q
                            + 109.4211
                    }
                    (8, SeEven) => ((-6.7842e-5 * q + 2.2057e-3) * q + 0.48296) * q + 56.59,
                    (9, CeOdd) => {
                        (((2.906435e-6 * q - 1.019893e-3) * q + 0.1101965) * q - 3.821851) * q
                            + 127.6098
                    }
                    (9, SeOdd) => ((-9.577289e-5 * q + 0.01043839) * q + 0.06588934) * q + 78.0198,
                    (10, CeEven) => {
                        (((5.44927e-7 * q - 3.926119e-4) * q + 0.0612099) * q - 2.600805) * q
                            + 138.1923
                    }
                    (10, SeEven) => {
                        ((-7.660143e-5 * q + 0.01132506) * q - 0.09746023) * q + 99.29494
                    }
                    (11, CeOdd) => {
                        (((-5.67615e-7 * q + 7.152722e-6) * q + 0.01920291) * q - 1.081583) * q
                            + 140.88
                    }
                    (11, SeOdd) => ((-6.310551e-5 * q + 0.0119247) * q - 0.2681195) * q + 123.667,
                    (12, CeEven) => {
                        (((-2.38351e-7 * q - 2.90139e-5) * q + 0.02023088) * q - 1.289) * q
                            + 171.2723
                    }
                    (12, SeEven) => {
                        (((3.08902e-7 * q - 1.577869e-4) * q + 0.0247911) * q - 1.05454) * q
                            + 161.471
                    }
                    _ => 0.0,
                }
            }
        }
    }
}

/// Characteristic value of order `m` for `q >= 0` (`cva2`).
fn cva2(kd: Kind, m: i32, q: f64) -> f64 {
    let fm = f64::from(m);
    if m <= 12 || q <= 3.0 * fm || q > fm * fm {
        let a = cv0(kd, m, q);
        if (q != 0.0 && m != 2) || (q > 2.0e-3 && m == 2) {
            return refine(kd, m, q, a);
        }
        return a;
    }

    let ndiv = 10.0;
    let mut delta = (fm - 3.0) * fm / ndiv;
    let from_below = (q - 3.0 * fm) <= (fm * fm - q);
    let (nn, mut q1, mut a1, mut q2, mut a2);
    if from_below {
        nn = ((q - 3.0 * fm) / delta) as i32 + 1;
        delta = (q - 3.0 * fm) / f64::from(nn);
        q1 = 2.0 * fm;
        a1 = cvqm(m, q1);
        q2 = 3.0 * fm;
        a2 = cvqm(m, q2);
    } else {
        nn = ((fm * fm - q) / delta) as i32 + 1;
        delta = -((fm * fm - q) / f64::from(nn));
        q1 = fm * (fm - 1.0);
        a1 = cvql(kd, m, q1);
        q2 = fm * fm;
        a2 = cvql(kd, m, q2);
    }
    let mut qq = q2;
    let mut a = 0.0;
    for _ in 1..=nn {
        qq += delta;
        a = (a1 * q2 - a2 * q1 + (a2 - a1) * qq) / (q2 - q1);
        a = refine(kd, m, qq, a);
        q1 = q2;
        q2 = qq;
        a1 = a2;
        a2 = a;
    }
    a
}

/// Value of the characteristic equation at `a` (`cvf`).
fn cvf(kd: Kind, m: i32, q: f64, a: f64, mj: i32) -> f64 {
    let ic = m / 2;
    let b = a;
    let l = if matches!(kd, CeOdd | SeOdd) {
        1.0
    } else {
        0.0
    };
    let (j0, l0) = if kd == CeEven { (3, 2.0) } else { (2, 0.0) };
    let jf = if kd == SeEven { ic - 1 } else { ic };
    let sq = |v: f64| v * v;

    let mut t1 = 0.0;
    for j in (ic + 1..=mj).rev() {
        t1 = -q * q / (sq(2.0 * f64::from(j) + l) - b + t1);
    }

    let mut t2 = 0.0;
    if m <= 2 {
        match (kd, m) {
            (CeEven, 0) => t1 += t1,
            (CeEven, 2) => t1 = -2.0 * q * q / (4.0 - b + t1) - 4.0,
            (CeOdd, 1) => t1 += q,
            (SeOdd, 1) => t1 -= q,
            _ => {}
        }
    } else {
        let t0 = match kd {
            CeEven => 4.0 - b + 2.0 * q * q / b,
            CeOdd => 1.0 - b + q,
            SeOdd => 1.0 - b - q,
            SeEven => 4.0 - b,
        };
        t2 = -q * q / t0;
        for j in j0..=jf {
            t2 = -q * q / (sq(2.0 * f64::from(j) - l - l0) - b + t2);
        }
    }
    sq(2.0 * f64::from(ic) + l) + t1 + t2 - b
}

/// Large-`q` expansion of the characteristic value (`cvql`).
fn cvql(kd: Kind, m: i32, q: f64) -> f64 {
    let fm = f64::from(m);
    let w = match kd {
        CeEven | CeOdd => 2.0 * fm + 1.0,
        SeOdd | SeEven => 2.0 * fm - 1.0,
    };
    let w2 = w * w;
    let w3 = w * w2;
    let w4 = w2 * w2;
    let w6 = w2 * w4;
    let d1 = 5.0 + 34.0 / w2 + 9.0 / w4;
    let d2 = (33.0 + 410.0 / w2 + 405.0 / w4) / w;
    let d3 = (63.0 + 1260.0 / w2 + 2943.0 / w4 + 486.0 / w6) / w2;
    let d4 = (527.0 + 15617.0 / w2 + 69001.0 / w4 + 41607.0 / w6) / w3;
    let c1 = 128.0;
    let p2 = q / w4;
    let p1 = p2.sqrt();
    let cv1 = -2.0 * q + 2.0 * w * q.sqrt() - (w2 + 1.0) / 8.0;
    let cv2 = (w + 3.0 / w) + d1 / (32.0 * p1) + d2 / (8.0 * c1 * p2);
    let cv2 = cv2 + d3 / (64.0 * c1 * p1 * p2) + d4 / (16.0 * c1 * c1 * p2 * p2);
    cv1 - cv2 / (c1 * p1)
}

/// Small-`q` expansion of the characteristic value (`cvqm`).
fn cvqm(m: i32, q: f64) -> f64 {
    let m = f64::from(m);
    let hm1 = 0.5 * q / (m * m - 1.0);
    let hm3 = 0.25 * hm1.powf(3.0) / (m * m - 4.0);
    let hm5 = hm1 * hm3 * q / ((m * m - 1.0) * (m * m - 9.0));
    m * m
        + q * (hm1
            + (5.0 * m * m + 7.0) * hm3
            + (9.0 * m.powf(4.0) + 58.0 * m * m + 29.0) * hm5)
}

/// Secant iteration on the characteristic equation (`refine`).
fn refine(kd: Kind, m: i32, q: f64, a: f64) -> f64 {
    let eps = 1e-14;
    let mut mj = 10 + m;
    let mut x0 = a;
    let mut f0 = cvf(kd, m, q, x0, mj);
    let mut x1 = 1.002 * a;
    let mut f1 = cvf(kd, m, q, x1, mj);
    let mut x = x1;
    for _ in 1..=100 {
        mj += 1;
        x = x1 - (x1 - x0) / (1.0 - f0 / f1);
        let f = cvf(kd, m, q, x, mj);
        if (1.0 - x1 / x).abs() < eps || f == 0.0 {
            break;
        }
        x0 = x1;
        f0 = f1;
        x1 = x;
        f1 = f;
    }
    x
}

/// Number of coefficients used for `(m, q)` (`km` of `fcoef`, `mtu0`, `mtu12`).
fn coefficient_count(m: i32, q: f64) -> i32 {
    let sq = q.sqrt();
    let qm = if q <= 1.0 {
        7.5 + 56.1 * sq - 134.7 * q + 90.7 * sq * q
    } else {
        17.0 + 3.1 * sq - 0.126 * q + 0.0037 * sq * q
    };
    (qm + 0.5 * f64::from(m)) as i32
}

/// Expansion coefficients (`fcoef`). Two zeros follow the `NCOEF` coefficients,
/// so that `fc[km]` can be read for `km = NCOEF`.
fn fcoef(kd: Kind, m: i32, q: f64, a: f64) -> [f64; NCOEF + 2] {
    let mut fc = [0.0; NCOEF + 2];

    if q.abs() <= 1.0e-7 {
        // Expansion up to order q^1 (Abramowitz & Stegun 20.2.27-28).
        let jm = match kd {
            CeEven => m / 2 + 1,
            CeOdd | SeOdd => (m - 1) / 2 + 1,
            SeEven => m / 2,
        } as usize;
        if jm + 1 > NCOEF {
            return [f64::NAN; NCOEF + 2];
        }
        let even = matches!(kd, CeEven | CeOdd);
        match m {
            0 => {
                fc[0] = 1.0 / 2.0_f64.sqrt();
                fc[1] = -q / (2.0 * 2.0_f64.sqrt());
            }
            1 => {
                fc[0] = 1.0;
                fc[1] = -q / 8.0;
            }
            2 if even => {
                fc[0] = q / 4.0;
                fc[1] = 1.0;
                fc[2] = -q / 12.0;
            }
            2 => {
                fc[0] = 1.0;
                fc[1] = -q / 12.0;
            }
            _ => {
                fc[jm - 1] = 1.0;
                fc[jm] = -q / (4.0 * (f64::from(m) + 1.0));
                fc[jm - 2] = q / (4.0 * (f64::from(m) - 1.0));
            }
        }
        return fc;
    }

    let km = coefficient_count(m, q);
    if km > NCOEF as i32 {
        return [f64::NAN; NCOEF + 2];
    }
    let km = km as usize;

    let mut s = 0.0;
    let mut f = 1.0e-100;
    let mut u = 0.0;
    fc[km - 1] = 0.0;
    let mut f2 = 0.0;

    match kd {
        CeEven => {
            for k in (3..=km).rev() {
                let kf = k as f64;
                let v = u;
                u = f;
                f = (a - 4.0 * kf * kf) * u / q - v;
                if f.abs() < fc[k].abs() {
                    let kb = k;
                    fc[0] = 1.0e-100;
                    let mut sp = 0.0;
                    let f3 = fc[k];
                    fc[1] = a / q * fc[0];
                    fc[2] = (a - 4.0) * fc[1] / q - 2.0 * fc[0];
                    u = fc[1];
                    let mut f1 = fc[2];
                    for i in 3..=kb {
                        let g = i as f64;
                        let v = u;
                        u = f1;
                        f1 = (a - 4.0 * (g - 1.0) * (g - 1.0)) * u / q - v;
                        fc[i] = f1;
                        if i == kb {
                            f2 = f1;
                        } else {
                            sp += f1 * f1;
                        }
                    }
                    sp += 2.0 * fc[0] * fc[0] + fc[1] * fc[1] + fc[2] * fc[2];
                    let ss = s + sp * (f3 / f2) * (f3 / f2);
                    let s0 = (1.0 / ss).sqrt();
                    for (j, c) in fc.iter_mut().enumerate().take(km) {
                        if j <= kb {
                            *c = s0 * *c * f3 / f2;
                        } else {
                            *c *= s0;
                        }
                    }
                    make_first_positive(&mut fc, km);
                    return fc;
                }
                fc[k - 1] = f;
                s += f * f;
            }

            fc[1] = q * fc[2] / (a - 4.0 - 2.0 * q * q / a);
            fc[0] = q / a * fc[1];
            s += 2.0 * fc[0] * fc[0] + fc[1] * fc[1];
            let s0 = (1.0 / s).sqrt();
            fc.iter_mut().take(km).for_each(|c| *c *= s0);
        }
        CeOdd | SeOdd | SeEven => {
            // First diagonal entry of the recurrence and the diagonal of row `k`.
            let first = match kd {
                CeOdd => a - 1.0 - q,
                SeOdd => a - 1.0 + q,
                _ => a - 4.0,
            };
            let diag = |k: usize| {
                let k = k as f64;
                if kd == SeEven {
                    a - 4.0 * k * k
                } else {
                    a - (2.0 * k - 1.0) * (2.0 * k - 1.0)
                }
            };
            let mut matched = None;
            for k in (3..=km).rev() {
                let v = u;
                u = f;
                f = diag(k) * u / q - v;
                let previous = if kd == SeEven { fc[k] } else { fc[k - 1] };
                if f.abs() >= previous.abs() {
                    fc[k - 2] = f;
                    s += f * f;
                } else {
                    matched = Some((k, fc[k - 1]));
                    break;
                }
            }

            let Some((kb, f3)) = matched else {
                fc[0] = q / first * fc[1];
                s += fc[0] * fc[0];
                let s0 = (1.0 / s).sqrt();
                fc.iter_mut().take(km).for_each(|c| *c *= s0);
                make_first_positive(&mut fc, km);
                return fc;
            };

            fc[0] = 1.0e-100;
            fc[1] = first / q * fc[0];
            let mut sp = 0.0;
            u = fc[0];
            let mut f1 = fc[1];
            for i in 2..=kb - 1 {
                let v = u;
                u = f1;
                f1 = diag(i) * u / q - v;
                if i != kb - 1 {
                    fc[i] = f1;
                    sp += f1 * f1;
                } else {
                    f2 = f1;
                }
            }
            sp += fc[0] * fc[0] + fc[1] * fc[1];
            let ss = s + sp * (f3 / f2) * (f3 / f2);
            let s0 = (1.0 / ss).sqrt();
            for (j, c) in fc.iter_mut().enumerate().take(km) {
                if j + 1 < kb {
                    *c *= s0 * f3 / f2;
                } else {
                    *c *= s0;
                }
            }
        }
    }
    make_first_positive(&mut fc, km);
    fc
}

fn make_first_positive(fc: &mut [f64], km: usize) {
    if fc[0] < 0.0 {
        fc.iter_mut().take(km).for_each(|c| *c = -*c);
    }
}

const NAN2: (f64, f64) = (f64::NAN, f64::NAN);

/// `ce_m(x, q)` or `se_m(x, q)` and its derivative, `x` in degrees, `q >= 0` (`mtu0`).
fn mtu0(kd: Kind, m: i32, q: f64, x: f64) -> (f64, f64) {
    let eps = 1.0e-14;
    let rd = 1.74532925199433e-2;

    let km = coefficient_count(m, q);
    if km > NCOEF as i32 {
        return NAN2;
    }
    let km = km as usize;
    let a = cva2(kd, m, q);
    let fg = fcoef(kd, m, q, a);
    let ic = (m / 2) as usize + 1;
    let xr = x * rd;
    let harmonic = |k: usize| match kd {
        CeEven => (2 * k - 2) as f64,
        CeOdd | SeOdd => (2 * k - 1) as f64,
        SeEven => (2 * k) as f64,
    };
    let even = matches!(kd, CeEven | CeOdd);

    let mut csf = 0.0_f64;
    for k in 1..=km {
        let phase = harmonic(k) * xr;
        csf += fg[k - 1] * if even { phase.cos() } else { phase.sin() };
        if k >= ic && fg[k].abs() < csf.abs() * eps {
            break;
        }
    }

    let mut csd = 0.0_f64;
    for k in 1..=km {
        let h = harmonic(k);
        let phase = h * xr;
        if even {
            csd -= h * fg[k - 1] * phase.sin();
        } else {
            csd += h * fg[k - 1] * phase.cos();
        }
        if k >= ic && fg[k - 1].abs() < csd.abs() * eps {
            break;
        }
    }
    (csf, csd)
}

/// `J_k(x)`, `Y_k(x)` and their derivatives for `k = 0..=n` (`jynb`).
struct BesselTable {
    j: [f64; NCOEF + 1],
    dj: [f64; NCOEF + 1],
    y: [f64; NCOEF + 1],
    dy: [f64; NCOEF + 1],
}

fn jynb(n: usize, x: f64) -> BesselTable {
    let mut t = BesselTable {
        j: [0.0; NCOEF + 1],
        dj: [0.0; NCOEF + 1],
        y: [0.0; NCOEF + 1],
        dy: [0.0; NCOEF + 1],
    };
    if x < 1.0e-100 {
        t.j[0] = 1.0;
        t.y[..=n].fill(-1.0e+300);
        t.dy[..=n].fill(1.0e+300);
        t.dj[1] = 0.5;
        return t;
    }
    let nm = jynbh(n, x, &mut t.j, &mut t.y);
    t.dj[0] = -t.j[1];
    t.dy[0] = -t.y[1];
    for k in 1..=nm {
        let kf = k as f64;
        t.dj[k] = t.j[k - 1] - kf / x * t.j[k];
        t.dy[k] = t.y[k - 1] - kf * t.y[k] / x;
    }
    t
}

/// `J_k(x)` and `Y_k(x)` for `k = 0..=n`, `n >= 1`, `x >= 1e-100`; returns the highest
/// order computed (`jynbh` with `nmin = 0`).
fn jynbh(n: usize, x: f64, bj: &mut [f64], by: &mut [f64]) -> usize {
    let pi = 3.141592653589793;
    let r2p = 0.63661977236758;
    let a = [
        -0.0703125,
        0.112152099609375,
        -0.5725014209747314,
        0.6074042001273483e+01,
    ];
    let b = [
        0.0732421875,
        -0.2271080017089844,
        0.1727727502584457e+01,
        -0.2438052969955606e+02,
    ];
    let a1 = [
        0.1171875,
        -0.144195556640625,
        0.6765925884246826,
        -0.6883914268109947e+01,
    ];
    let b1 = [
        -0.1025390625,
        0.2775764465332031,
        -0.1993531733751297e+01,
        0.2724882731126854e+02,
    ];

    let mut nm = n;
    if x <= 300.0 || n as f64 > 0.9 * x {
        // Backward recurrence for J_k.
        let mut m = msta1(x, 200);
        if m < nm as i32 {
            nm = m.max(0) as usize;
        } else {
            m = msta2(x, nm as i32, 15);
        }
        let (mut bs, mut su, mut sv) = (0.0, 0.0, 0.0);
        let (mut f2, mut f1, mut f) = (0.0, 1.0e-100, 0.0);
        for k in (0..=m).rev() {
            let kf = f64::from(k);
            f = 2.0 * (kf + 1.0) / x * f1 - f2;
            if k as usize <= nm {
                bj[k as usize] = f;
            }
            let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
            if k % 2 == 0 && k != 0 {
                bs += 2.0 * f;
                su += sign * f / kf;
            } else if k > 1 {
                sv += sign * kf / (kf * kf - 1.0) * f;
            }
            f2 = f1;
            f1 = f;
        }
        let s0 = bs + f;
        bj.iter_mut().take(nm + 1).for_each(|v| *v /= s0);
        // Y_0 and Y_1 start the forward recurrence.
        let bj0 = f1 / s0;
        let bj1 = f2 / s0;
        let ec = (x / 2.0).ln() + 0.5772156649015329;
        by[0] = r2p * (ec * bj0 - 4.0 * su / s0);
        by[1] = r2p * ((ec - 1.0) * bj1 - bj0 / x - 4.0 * sv / s0);
    } else {
        // Hankel expansion.
        let t1 = x - 0.25 * pi;
        let mut p0 = 1.0;
        let mut q0 = -0.125 / x;
        let t2 = x - 0.75 * pi;
        let mut p1 = 1.0;
        let mut q1 = 0.375 / x;
        for k in 0..4 {
            let e = -2.0 * (k as f64 + 1.0);
            let even = x.powf(e);
            let odd = x.powf(e - 1.0);
            p0 += a[k] * even;
            q0 += b[k] * odd;
            p1 += a1[k] * even;
            q1 += b1[k] * odd;
        }
        let cu = (r2p / x).sqrt();
        bj[0] = cu * (p0 * t1.cos() - q0 * t1.sin());
        by[0] = cu * (p0 * t1.sin() + q0 * t1.cos());
        bj[1] = cu * (p1 * t2.cos() - q1 * t2.sin());
        by[1] = cu * (p1 * t2.sin() + q1 * t2.cos());
        for k in 2..=nm {
            bj[k] = 2.0 * (k as f64 - 1.0) / x * bj[k - 1] - bj[k - 2];
        }
    }
    // Forward recurrence for Y_k.
    for k in 2..=nm {
        by[k] = 2.0 * (k as f64 - 1.0) * by[k - 1] / x - by[k - 2];
    }
    nm
}

/// Kind of a modified Mathieu function (`KC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Radial {
    First,
    Second,
}

/// `Mc_m^(1,2)(x, q)` or `Ms_m^(1,2)(x, q)` and its derivative, `q >= 0` (`mtu12`).
fn mtu12(kd: Kind, kc: Radial, m: i32, q: f64, x: f64) -> (f64, f64) {
    let eps = 1.0e-14;

    let km = coefficient_count(m, q);
    if km >= NCOEF as i32 {
        return NAN2;
    }
    let km = km as usize;
    let a = cva2(kd, m, q);
    let fg = fcoef(kd, m, q, a);
    let ic = if kd == SeEven { m / 2 } else { m / 2 + 1 } as usize;

    let c1 = (-x).exp();
    let c2 = x.exp();
    let t1 = jynb(km + 1, q.sqrt() * c1);
    let t2 = jynb(km + 1, q.sqrt() * c2);
    let (z2, dz2) = match kc {
        Radial::First => (&t2.j, &t2.dj),
        Radial::Second => (&t2.y, &t2.dy),
    };
    let sign = |k: usize| if (ic + k).is_multiple_of(2) { 1.0 } else { -1.0 };
    // The bilinear form of term `k` in a Bessel table of u1 and one of u2.
    let pair = |f: &[f64], g: &[f64], k: usize| match kd {
        CeEven => f[k - 1] * g[k - 1],
        CeOdd => f[k - 1] * g[k] + f[k] * g[k - 1],
        SeOdd => f[k - 1] * g[k] - f[k] * g[k - 1],
        SeEven => f[k - 1] * g[k + 1] - f[k + 1] * g[k - 1],
    };

    let mut value = 0.0_f64;
    let mut last = 0.0;
    for k in 1..=km {
        let c = sign(k) * fg[k - 1];
        value += if kd == CeEven {
            c * t1.j[k - 1] * z2[k - 1]
        } else {
            c * pair(&t1.j, z2, k)
        };
        if k >= 5 && (value - last).abs() < value.abs() * eps {
            break;
        }
        last = value;
    }
    value /= fg[0];

    let mut derivative = 0.0_f64;
    last = 0.0;
    for k in 1..=km {
        let c = sign(k) * fg[k - 1];
        derivative += if kd == CeEven {
            c * (c2 * t1.j[k - 1] * dz2[k - 1] - c1 * t1.dj[k - 1] * z2[k - 1])
        } else {
            c * (c2 * pair(&t1.j, dz2, k) - c1 * pair(&t1.dj, z2, k))
        };
        if k >= 5 && (derivative - last).abs() < derivative.abs() * eps {
            break;
        }
        last = derivative;
    }
    derivative = match kc {
        Radial::First => derivative * (q.sqrt() / fg[0]),
        Radial::Second => derivative * q.sqrt() / fg[0],
    };
    (value, derivative)
}

/// The order as an integer, if it is one in `min..=MAX_ORDER`.
fn order(m: f64, min: f64) -> Option<i32> {
    (m >= min && m <= MAX_ORDER && m == m.floor()).then_some(m as i32)
}

/// `a_m(q)` (`cem_cva`).
pub(crate) fn cem_cva(m: f64, q: f64) -> f64 {
    let Some(n) = order(m, 0.0) else {
        return f64::NAN;
    };
    if !q.is_finite() {
        return f64::NAN;
    }
    // DLMF 28.2.26 for q < 0.
    let kd = if q < 0.0 && n % 2 != 0 {
        Kind::se(n)
    } else {
        Kind::ce(n)
    };
    cva2(kd, n, q.abs())
}

/// `b_m(q)` (`sem_cva`).
pub(crate) fn sem_cva(m: f64, q: f64) -> f64 {
    let Some(n) = order(m, 1.0) else {
        return f64::NAN;
    };
    if !q.is_finite() {
        return f64::NAN;
    }
    // DLMF 28.2.26 for q < 0.
    let kd = if q < 0.0 && n % 2 != 0 {
        Kind::ce(n)
    } else {
        Kind::se(n)
    };
    cva2(kd, n, q.abs())
}

/// `ce_m(x, q)` and its derivative, `x` in degrees (`cem`).
pub(crate) fn cem(m: f64, q: f64, x: f64) -> (f64, f64) {
    let Some(n) = order(m, 0.0) else {
        return NAN2;
    };
    if !q.is_finite() {
        return NAN2;
    }
    if q >= 0.0 {
        return mtu0(Kind::ce(n), n, q, x);
    }
    // DLMF 28.2.34.
    let kd = if n % 2 == 0 {
        Kind::ce(n)
    } else {
        Kind::se(n)
    };
    let (f, d) = mtu0(kd, n, -q, 90.0 - x);
    let sgn = if (n / 2) % 2 == 0 { 1.0 } else { -1.0 };
    (sgn * f, -sgn * d)
}

/// `se_m(x, q)` and its derivative, `x` in degrees; zero for `m = 0` (`sem`).
pub(crate) fn sem(m: f64, q: f64, x: f64) -> (f64, f64) {
    let Some(n) = order(m, 0.0) else {
        return NAN2;
    };
    if n == 0 {
        return (0.0, 0.0);
    }
    if !q.is_finite() {
        return NAN2;
    }
    if q >= 0.0 {
        return mtu0(Kind::se(n), n, q, x);
    }
    // DLMF 28.2.34.
    let half_even = (n / 2) % 2 == 0;
    let (kd, sgn) = if n % 2 == 0 {
        (Kind::se(n), if half_even { -1.0 } else { 1.0 })
    } else {
        (Kind::ce(n), if half_even { 1.0 } else { -1.0 })
    };
    let (f, d) = mtu0(kd, n, -q, 90.0 - x);
    (sgn * f, -sgn * d)
}

/// `Mc_m^(1)(x, q)` or `Mc_m^(2)(x, q)` and its derivative (`mcm1`, `mcm2`).
pub(crate) fn mcm(kc: Radial, m: f64, q: f64, x: f64) -> (f64, f64) {
    match order(m, 0.0) {
        Some(n) if q >= 0.0 && q.is_finite() => mtu12(Kind::ce(n), kc, n, q, x),
        _ => NAN2,
    }
}

/// `Ms_m^(1)(x, q)` or `Ms_m^(2)(x, q)` and its derivative (`msm1`, `msm2`).
pub(crate) fn msm(kc: Radial, m: f64, q: f64, x: f64) -> (f64, f64) {
    match order(m, 1.0) {
        Some(n) if q >= 0.0 && q.is_finite() => mtu12(Kind::se(n), kc, n, q, x),
        _ => NAN2,
    }
}
