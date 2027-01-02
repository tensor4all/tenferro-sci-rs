//! Parabolic cylinder functions `D_v(x)`, `V_v(x)` and `W(a, x)` and their
//! derivatives for `f64`.
//!
//! Ported from xsf (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`)
//! `include/xsf/cpu/par_cyl.h` (`dvsa`, `dvla`, `vvla`, `vvsa`, `pbdv`,
//! `pbvv`, `pbwa`, `pbwa_ode` and their public wrappers `pbdv`, `pbvv`,
//! `pbwa`).
//!
//! `par_cyl.h` is SciPy's C++ translation and extension (Copyright (C) 2024
//! SciPy developers, BSD-3-Clause; `LICENSE-BSD-3-Clause-xsf`) of the Fortran
//! routines of Shanjie Zhang and Jianming Jin, "Computation of Special
//! Functions" (Wiley, 1996), "Copyrighted but permission granted to use code
//! in programs"; see `LICENSE-NOTICE-zhang-jin-specfun`.
//!
//! Deviations from upstream:
//! - Domain, loss-of-precision and allocation failures return `(NaN, NaN)`
//!   without calling the process-global `sf_error`.
//! - `pbdv` and `pbvv` reject non-finite `v` or `|v| + 1` above [`MAX_ORDER`]
//!   and allocate their recurrence workspace fallibly (`Vec::try_reserve_exact`),
//!   avoiding C's `(int)v` undefined behaviour and allocation crashes while
//!   returning the same `(NaN, NaN)` as xsf's `SF_ERROR_MEMORY` path.
//! - For non-negative integer `v` with `x < -7.5`, xsf's `vvla(x, va)`
//!   reflection multiplies `O(eps^2)` `sin(pi * va)^2` by `gamma2(-va) = 1e300`
//!   (yielding `~1e257..1e262` blow-ups in `pbvv(0, x)` derivative and
//!   `pbvv(n, x)` for integer `n >= 1`, such as `(1, -10)` and `(10, -10)`),
//!   and its `x < 0` upward recurrence loses digits at larger integer orders.
//!   Here `vvla` drops the mathematically zero reflection term for non-negative
//!   integer `va`, and `pbvv` applies the exact parity identity
//!   `V_n(-x) = (-1)^(n + 1) V_n(x)`, `V_n'(-x) = (-1)^n V_n'(x)` via the
//!   `x > 7.5` downward recurrence.
//! - `pbwa` checks `!((-5.0..=5.0).contains(&a) && (-5.0..=5.0).contains(&x))`
//!   so NaN arguments return `(NaN, NaN)` directly as well as out-of-range
//!   arguments.

// Keep upstream decimal literals verbatim.
#![allow(clippy::approx_constant, clippy::excessive_precision)]

use num_complex::Complex64;

use super::specfun::{cgama_ln, gamma2, is_c_int};

const PI: f64 = 3.141592653589793;

/// Largest shifted integer order `|n|` accepted by [`pbdv`] and [`pbvv`].
const MAX_ORDER: usize = 10_000_000;

/// Compute `|cgama(Complex64::new(xx, yy), 1)|` as in xsf's `specfun::cgama`.
fn cgama_abs(xx: f64, yy: f64) -> f64 {
    let (gr, gi) = cgama_ln(xx, yy);
    let e = gr.exp();
    Complex64::new(e * gi.cos(), e * gi.sin()).norm()
}

/// Allocate a zeroed `Vec<f64>` of length `len`, returning `None` on OOM.
fn try_alloc_zeros(len: usize) -> Option<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).ok()?;
    v.resize(len, 0.0);
    Some(v)
}

/// Compute parabolic cylinder function `D_v(x)` for small `|x|` (`dvsa`).
fn dvsa(x: f64, va: f64) -> f64 {
    let eps = 1.0e-15;
    let sq2 = 2.0_f64.sqrt();

    let ep = (-0.25 * x * x).exp();
    let va0 = 0.5 * (1.0 - va);
    if va == 0.0 {
        ep
    } else if x == 0.0 {
        if va0 <= 0.0 && is_c_int(va0) {
            0.0
        } else {
            let ga0 = gamma2(va0);
            PI.sqrt() / (2.0_f64.powf(-0.5 * va) * ga0)
        }
    } else {
        let g1 = gamma2(-va);
        let a0 = 2.0_f64.powf(-0.5 * va - 1.0) * ep / g1;
        let vt = -0.5 * va;
        let g0 = gamma2(vt);
        let mut pd = g0;
        let mut r = 1.0;
        for m in 1..=250 {
            let mf = f64::from(m);
            let vm = 0.5 * (mf - va);
            let gm = gamma2(vm);
            r = -r * sq2 * x / mf;
            let r1 = gm * r;
            pd += r1;
            if r1.abs() < pd.abs() * eps {
                break;
            }
        }
        pd * a0
    }
}

/// Compute parabolic cylinder function `D_v(x)` for large `|x|` (`dvla`).
fn dvla(x: f64, va: f64) -> f64 {
    let eps = 1.0e-12;
    let ep = (-0.25 * x * x).exp();
    let a0 = x.abs().powf(va) * ep;
    let mut r = 1.0;
    let mut pd = 1.0;
    for k in 1..=16 {
        let kf = f64::from(k);
        r = -0.5 * r * (2.0 * kf - va - 1.0) * (2.0 * kf - va - 2.0) / (kf * x * x);
        pd += r;
        if (r / pd).abs() < eps {
            break;
        }
    }
    pd *= a0;
    if x < 0.0 {
        let x1 = -x;
        let vl = vvla(x1, va);
        let gl = gamma2(-va);
        pd = PI * vl / gl + (PI * va).cos() * pd;
    }
    pd
}

/// Compute parabolic cylinder function `V_v(x)` for large `|x|` (`vvla`).
fn vvla(x: f64, va: f64) -> f64 {
    let eps = 1e-12;

    let qe = (0.25 * x * x).exp();
    let a0 = x.abs().powf(-va - 1.0) * (2.0 / PI).sqrt() * qe;
    let mut r = 1.0;
    let mut pv = 1.0;
    for k in 1..=18 {
        let kf = f64::from(k);
        r = 0.5 * r * (2.0 * kf + va - 1.0) * (2.0 * kf + va) / (kf * x * x);
        pv += r;
        if (r / pv).abs() < eps {
            break;
        }
    }
    pv *= a0;
    if x < 0.0 {
        if va >= 0.0 && is_c_int(va) {
            // Exact limit: sin(pi * n)^2 * Gamma(-n) / pi = 0 and -cos(pi * n) = (-1)^(n + 1).
            pv = if (va % 2.0) == 0.0 { -pv } else { pv };
        } else {
            let x1 = -x;
            let pdl = dvla(x1, va);
            let gl = gamma2(-va);
            let dsl = (PI * va).sin() * (PI * va).sin();
            pv = dsl * gl / PI * pdl - (PI * va).cos() * pv;
        }
    }
    pv
}

/// Compute parabolic cylinder function `V_v(x)` for small `|x|` (`vvsa`).
fn vvsa(x: f64, va: f64) -> f64 {
    let eps = 1.0e-15;
    let ep = (-0.25 * x * x).exp();
    let va0 = 1.0 + 0.5 * va;

    if x == 0.0 {
        if (va0 <= 0.0 && is_c_int(va0)) || va == 0.0 {
            0.0
        } else {
            let vb0 = -0.5 * va;
            let sv0 = (va0 * PI).sin();
            let ga0 = gamma2(va0);
            2.0_f64.powf(vb0) * sv0 / ga0
        }
    } else {
        let sq2 = 2.0_f64.sqrt();
        let a0 = 2.0_f64.powf(-0.5 * va) * ep / (2.0 * PI);
        let sv = (-(va + 0.5) * PI).sin();
        let v1 = -0.5 * va;
        let g1 = gamma2(v1);
        let mut pv = (sv + 1.0) * g1;
        let mut r = 1.0;
        let mut fac = 1.0;

        for m in 1..=250 {
            let mf = f64::from(m);
            let vm = 0.5 * (mf - va);
            let gm = gamma2(vm);
            r = r * sq2 * x / mf;
            fac = -fac;
            let gw = fac * sv + 1.0;
            let r1 = gw * r * gm;
            pv += r1;
            if (r1 / pv).abs() < eps && gw != 0.0 {
                break;
            }
        }
        pv * a0
    }
}

/// Parabolic cylinder function `D_v(x)` and its derivative `D_v'(x)`.
pub(crate) fn pbdv(v: f64, x: f64) -> (f64, f64) {
    if v.is_nan() || x.is_nan() || !v.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    // Shift order outward by 1 so the recurrence builds through `v ± 1`,
    // which the derivative formula `dp[na - 1]` needs alongside `dv[na - 1]`.
    // `v0 = v_shifted - nv` keeps the fractional part (`0 <= v0 < 1` for
    // `v >= 0`, `-1 < v0 <= 0` for `v < 0`), so `dv[k]` stores `D_{v0 + k}`
    // (`v >= 0`) or `D_{v0 - k}` (`v < 0`), and at `k = na - 1 = |nv| - 1`
    // we have `v0 ± (na - 1) = v_shifted ∓ 1 = v`.
    let xa = x.abs();
    let v_shifted = v + if v < 0.0 { -1.0 } else { 1.0 };
    if v_shifted.abs() > MAX_ORDER as f64 {
        return (f64::NAN, f64::NAN);
    }
    let nv = v_shifted as i32;
    let v0 = v_shifted - f64::from(nv);
    let na = nv.unsigned_abs() as usize;

    let Some(mut dv) = try_alloc_zeros(na + 3) else {
        return (f64::NAN, f64::NAN);
    };
    let Some(mut dp) = try_alloc_zeros(na + 3) else {
        return (f64::NAN, f64::NAN);
    };

    let ep = (-0.25 * x * x).exp();
    let ja = usize::from(na >= 1);

    if v_shifted >= 0.0 {
        let mut pd0 = 0.0;
        let mut pd1 = 0.0;
        if v0 == 0.0 {
            pd0 = ep;
            pd1 = x * ep;
        } else {
            for l in 0..=ja {
                let v1 = v0 + l as f64;
                pd1 = if xa <= 5.8 { dvsa(x, v1) } else { dvla(x, v1) };
                if l == 0 {
                    pd0 = pd1;
                }
            }
        }
        dv[0] = pd0;
        dv[1] = pd1;
        for (k, slot) in dv.iter_mut().enumerate().take(na + 1).skip(2) {
            let pdf = x * pd1 - (k as f64 + v0 - 1.0) * pd0;
            *slot = pdf;
            pd0 = pd1;
            pd1 = pdf;
        }
    } else if x <= 0.0 {
        let (mut pd0, mut pd1) = if xa <= 5.8 {
            (dvsa(x, v0), dvsa(x, v0 - 1.0))
        } else {
            (dvla(x, v0), dvla(x, v0 - 1.0))
        };
        dv[0] = pd0;
        dv[1] = pd1;
        for (k, slot) in dv.iter_mut().enumerate().take(na + 1).skip(2) {
            let pd = (-x * pd1 + pd0) / (k as f64 - 1.0 - v0);
            *slot = pd;
            pd0 = pd1;
            pd1 = pd;
        }
    } else if x <= 2.0 {
        let mut v2 = f64::from(nv) + v0;
        if nv == 0 {
            v2 -= 1.0;
        }
        let nk = (-v2) as usize;
        let mut f1 = dvsa(x, v2);
        let v1 = v2 + 1.0;
        let mut f0 = dvsa(x, v1);
        dv[nk] = f1;
        dv[nk - 1] = f0;
        if nk >= 2 {
            for k in (0..=nk - 2).rev() {
                let f = x * f0 + (k as f64 - v0 + 1.0) * f1;
                dv[k] = f;
                f1 = f0;
                f0 = f;
            }
        }
    } else {
        let pd0 = if xa <= 5.8 { dvsa(x, v0) } else { dvla(x, v0) };
        dv[0] = pd0;
        let m = 100 + na;
        let mut f1 = 0.0;
        let mut f0 = 1e-30;
        let mut f = 0.0;
        for k in (0..=m).rev() {
            f = x * f0 + (k as f64 - v0 + 1.0) * f1;
            if k <= na {
                dv[k] = f;
            }
            f1 = f0;
            f0 = f;
        }
        let s0 = pd0 / f;
        for slot in dv.iter_mut().take(na + 1) {
            *slot *= s0;
        }
    }

    for k in 0..na {
        let v1 = v0.abs() + k as f64;
        if v_shifted >= 0.0 {
            dp[k] = 0.5 * x * dv[k] - dv[k + 1];
        } else {
            dp[k] = -0.5 * x * dv[k] - v1 * dv[k + 1];
        }
    }

    (dv[na - 1], dp[na - 1])
}

/// Parabolic cylinder function `V_v(x)` and its derivative `V_v'(x)`.
pub(crate) fn pbvv(v: f64, x: f64) -> (f64, f64) {
    if v.is_nan() || x.is_nan() || !v.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    // Shift order outward by 1 so the recurrence builds through `v ± 1`,
    // needed for `vp[na - 1]`: `vv[k]` stores `V_{v0 + k}` (`v >= 0`) or
    // `V_{v0 - k}` (`v < 0`), so `vv[na - 1]` is `V_v(x)` and `vv[na]` is
    // `V_{v ± 1}(x)`.
    let xa = x.abs();
    let v_shifted = v + if v < 0.0 { -1.0 } else { 1.0 };
    if v_shifted.abs() > MAX_ORDER as f64 {
        return (f64::NAN, f64::NAN);
    }
    let nv = v_shifted as i32;
    let v0 = v_shifted - f64::from(nv);
    let na = nv.unsigned_abs() as usize;

    // Deviation from xsf: for integer v >= 0 with x < -7.5, xsf's vvla
    // reflection blows up (~1e257..1e262) via sin(pi * n)^2 * gamma2(-n) and
    // its x < 0 upward recurrence loses digits at larger integer orders.
    // Use exact parity V_n(-x) = (-1)^(n + 1) V_n(x), V_n'(-x) = (-1)^n V_n'(x)
    // via the x > 7.5 downward recurrence.
    if v >= 0.0 && v.fract() == 0.0 && x < -7.5 {
        let (val, der) = pbvv(v, -x);
        let sign = if (na - 1).is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        return (sign * val, -sign * der);
    }

    let Some(mut vv) = try_alloc_zeros(na + 3) else {
        return (f64::NAN, f64::NAN);
    };
    let Some(mut vp) = try_alloc_zeros(na + 3) else {
        return (f64::NAN, f64::NAN);
    };

    let qe = (0.25 * x * x).exp();
    let q2p = (2.0 / PI).sqrt();
    let ja = usize::from(na >= 1);

    if v_shifted <= 0.0 {
        let mut f0 = 0.0;
        let mut f1 = 0.0;
        if v0 == 0.0 {
            let pv0 = if xa <= 7.5 { vvsa(x, v0) } else { vvla(x, v0) };
            f0 = q2p * qe;
            f1 = x * f0;
            vv[0] = pv0;
            vv[1] = f0;
            vv[2] = f1;
        } else {
            for l in 0..=ja {
                let v1 = v0 - l as f64;
                f1 = if xa <= 7.5 { vvsa(x, v1) } else { vvla(x, v1) };
                if l == 0 {
                    f0 = f1;
                }
            }
            vv[0] = f0;
            vv[1] = f1;
        }
        let kv = if v0 == 0.0 { 3 } else { 2 };
        for (k, slot) in vv.iter_mut().enumerate().take(na + 1).skip(kv) {
            let f = x * f1 + (k as f64 - v0 - 2.0) * f0;
            *slot = f;
            f0 = f1;
            f1 = f;
        }
    } else if (0.0..=7.5).contains(&x) {
        let mut v2 = v_shifted;
        if v2 < 1.0 {
            v2 += 1.0;
        }
        let mut f1 = vvsa(x, v2);
        let v1 = v2 - 1.0;
        let kv = v2 as usize;
        let mut f0 = vvsa(x, v1);
        vv[kv] = f1;
        vv[kv - 1] = f0;
        if kv >= 2 {
            for k in (0..=kv - 2).rev() {
                let f = x * f0 - (k as f64 + v0 + 2.0) * f1;
                if k <= na {
                    vv[k] = f;
                }
                f1 = f0;
                f0 = f;
            }
        }
    } else if x > 7.5 {
        let pv0 = vvla(x, v0);
        let m = 100 + na;
        vv[1] = pv0;
        let mut f1 = 0.0;
        let mut f0 = 1.0e-40;
        let mut f = 0.0;
        for k in (0..=m).rev() {
            f = x * f0 - (k as f64 + v0 + 2.0) * f1;
            if k <= na {
                vv[k] = f;
            }
            f1 = f0;
            f0 = f;
        }
        let s0 = pv0 / f;
        for slot in vv.iter_mut().take(na + 1) {
            *slot *= s0;
        }
    } else {
        let (mut f0, mut f1) = if xa <= 7.5 {
            (vvsa(x, v0), vvsa(x, v0 + 1.0))
        } else {
            (vvla(x, v0), vvla(x, v0 + 1.0))
        };
        vv[0] = f0;
        vv[1] = f1;
        for (k, slot) in vv.iter_mut().enumerate().take(na + 1).skip(2) {
            let f = (x * f1 - f0) / (k as f64 + v0);
            *slot = f;
            f0 = f1;
            f1 = f;
        }
    }

    for k in 0..na {
        let v1 = v0 + k as f64;
        if v_shifted >= 0.0 {
            vp[k] = 0.5 * x * vv[k] - (v1 + 1.0) * vv[k + 1];
        } else {
            vp[k] = -0.5 * x * vv[k] + vv[k + 1];
        }
    }

    (vv[na - 1], vp[na - 1])
}

/// Parabolic cylinder functions `W(a, ±x)` and their derivatives for small
/// `|x|` (`detail::pbwa`).
fn pbwa_series(a: f64, x: f64) -> (f64, f64, f64, f64) {
    let eps = 1e-15;
    let p0 = 0.59460355750136;

    let (g1, g2) = if a == 0.0 {
        (3.6256099082219083, 1.2254167024651776)
    } else {
        (cgama_abs(0.25, 0.5 * a), cgama_abs(0.75, 0.5 * a))
    };
    let f1 = (g1 / g2).sqrt();
    let f2 = (2.0 * g2 / g1).sqrt();

    let mut h = [0.0; 100];
    let mut h0 = 1.0;
    let mut h1 = a;
    h[0] = a;
    for l1 in 2..=100_i32 {
        let lf = f64::from(l1);
        let hl = a * h1 - 0.25 * (2.0 * lf - 2.0) * (2.0 * lf - 3.0) * h0;
        h[l1 as usize - 1] = hl;
        h0 = h1;
        h1 = hl;
    }

    let mut y1f = 1.0;
    let mut r = 1.0;
    for k in 1..=100_i32 {
        let kf = f64::from(k);
        r = 0.5 * r * x * x / (kf * (2.0 * kf - 1.0));
        let r1 = h[k as usize - 1] * r;
        y1f += r1;
        if r1.abs() <= eps * y1f.abs() && k > 30 {
            break;
        }
    }

    let mut y1d = a;
    r = 1.0;
    for k in 1..100_i32 {
        let kf = f64::from(k);
        r = 0.5 * r * x * x / (kf * (2.0 * kf + 1.0));
        let r1 = h[k as usize] * r;
        y1d += r1;
        if r1.abs() <= eps * y1d.abs() && k > 30 {
            break;
        }
    }
    y1d *= x;

    let mut d = [0.0; 80];
    let mut d1 = 1.0;
    let mut d2 = a;
    d[0] = 1.0;
    d[1] = a;
    for l2 in 3..=80_i32 {
        let t = f64::from(2 * l2 - 1);
        let dl = a * d2 - 0.25 * (t - 2.0) * (t - 3.0) * d1;
        d[l2 as usize - 1] = dl;
        d1 = d2;
        d2 = dl;
    }

    let mut y2f = 1.0;
    r = 1.0;
    for k in 1..80_i32 {
        let kf = f64::from(k);
        r = 0.5 * r * x * x / (kf * (2.0 * kf + 1.0));
        let r1 = d[k as usize] * r;
        y2f += r1;
        if r1.abs() <= eps * y2f.abs() && k > 30 {
            break;
        }
    }
    y2f *= x;

    let mut y2d = 1.0;
    r = 1.0;
    for k in 1..80_i32 {
        let kf = f64::from(k);
        r = 0.5 * r * x * x / (kf * (2.0 * kf - 1.0));
        let r1 = d[k as usize] * r;
        y2d += r1;
        if r1.abs() <= eps * y2d.abs() && k > 30 {
            break;
        }
    }

    let w1f = p0 * (f1 * y1f - f2 * y2f);
    let w2f = p0 * (f1 * y1f + f2 * y2f);
    let w1d = p0 * (f1 * y1d - f2 * y2d);
    let w2d = p0 * (f1 * y1d + f2 * y2d);
    (w1f, w1d, w2f, w2d)
}

/// `W(a, x)` and `W'(a, x)` from DLMF 12.14.17 and 12.14.23 at `x = 10`,
/// followed by Taylor steps of `w'' = (a - x^2 / 4) w` (DLMF 12.2.3) down to
/// `x`, a direction in which `W` does not decay (`detail::pbwa_ode`).
fn pbwa_ode(a: f64, x: f64) -> (f64, f64) {
    let x0 = 10.0;
    let z = Complex64::new(0.5, a);
    let mut t = Complex64::new(1.0, 0.0);
    let mut s = Complex64::new(1.0, 0.0);
    let mut ds = Complex64::new(0.0, 0.0);
    for r in 1..=50_i32 {
        if t.norm() < f64::EPSILON {
            break;
        }
        let rf = f64::from(r);
        t *= Complex64::new(0.0, -1.0) * (z + f64::from(2 * r - 2)) * (z + f64::from(2 * r - 1))
            / (2.0 * rf * x0 * x0);
        s += t;
        ds -= t * (2.0 * rf / x0);
    }

    let e = (core::f64::consts::PI * a).exp();
    let k = 1.0 / ((1.0 + e * e).sqrt() + e);
    let om =
        0.25 * x0 * x0 - a * x0.ln() + 0.25 * core::f64::consts::PI + 0.5 * cgama_ln(z.re, z.im).1;
    let f = Complex64::from_polar((2.0 * k / x0).sqrt(), om);
    let u = s * f;
    let du = u * Complex64::new(-0.5 / x0, 0.5 * x0 - a / x0) + ds * f;
    let mut wf = u.re;
    let mut wd = du.re;

    let n = (2.0 * (x0 - x)).ceil() as i32;
    let h = (x - x0) / f64::from(n);
    for i in 0..n {
        let xi = x0 + f64::from(i) * h;
        let q = a - 0.25 * xi * xi;
        let mut b = [0.0; 34];
        b[2] = wf;
        b[3] = h * wd;
        wf += b[3];
        wd = b[3];
        for m in 0..30_usize {
            let mf = m as f64;
            let c = q * b[m + 2] - 0.5 * h * xi * b[m + 1] - 0.25 * h * h * b[m];
            b[m + 4] = h * h * c / ((mf + 2.0) * (mf + 1.0));
            wf += b[m + 4];
            wd += (mf + 2.0) * b[m + 4];
        }
        wd /= h;
    }

    (wf, wd)
}

/// Parabolic cylinder function `W(a, x)` and its derivative `W'(a, x)`.
pub(crate) fn pbwa(a: f64, x: f64) -> (f64, f64) {
    if !((-5.0..=5.0).contains(&a) && (-5.0..=5.0).contains(&x)) {
        (f64::NAN, f64::NAN)
    } else if x.abs() > 0.5 {
        pbwa_ode(a, x)
    } else {
        let flag = x < 0.0;
        let ax = if flag { -x } else { x };
        let (w1f, w1d, w2f, w2d) = pbwa_series(a, ax);
        if flag {
            (w2f, -w2d)
        } else {
            (w1f, w1d)
        }
    }
}
