//! Starting orders for Miller's backward recurrence of `J_n(x)`.
//!
//! Ported from xsf (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`)
//! `include/xsf/cpu/specfun/specfun.h` (`msta1`, `msta2`), SciPy's C++
//! translation (Copyright (C) 2024 SciPy developers, BSD-3-Clause) of the
//! Fortran code of Shanjie Zhang and Jianming Jin, "Computation of Special
//! Functions" (Wiley, 1996), "Copyrighted but permission granted to use code in
//! programs"; see `LICENSE-NOTICE-zhang-jin-specfun`.
//!
//! Both estimate `log10 |J_n(x)| ≈ log10(e x / 2n)^n / sqrt(2π n)`, written
//! `0.5 log10(6.28 n) - n log10(1.36 |x| / n)`, and solve for `n` by the secant
//! method from `n0 = 1.1 |x| + 1` (at most 20 steps). The secant step and the
//! starting point keep the C conversions: `(int)` of a `double`, which
//! truncates towards zero; in Rust `as i32` also truncates, and saturates
//! where C is undefined.
//!
//! Shared by the ports that start a backward recurrence of `J`
//! (`besselpoly`); kept crate-private and separate from them so that later
//! ports reuse one copy.

/// `log10` of the estimate of `|J_n(x)|` for `a0 = |x|`, minus `obj`.
fn envj_minus(n: i32, a0: f64, obj: f64) -> f64 {
    let n = f64::from(n);
    0.5 * (6.28 * n).log10() - n * (1.36 * a0 / n).log10() - obj
}

/// Secant iteration of `msta1`/`msta2` from `n0` and `n0 + 5`.
fn secant(mut n0: i32, a0: f64, obj: f64) -> i32 {
    let mut f0 = envj_minus(n0, a0, obj);
    let mut n1 = n0.saturating_add(5);
    let mut f1 = envj_minus(n1, a0, obj);
    // The C code leaves `nn` uninitialized if the loop body never runs; it
    // always runs at least once (20 iterations at most).
    let mut nn = n1;
    for _ in 0..20 {
        nn = (f64::from(n1) - f64::from(n1 - n0) / (1.0 - f0 / f1)) as i32;
        let f = envj_minus(nn, a0, obj);
        if (nn - n1).abs() < 1 {
            break;
        }
        n0 = n1;
        f0 = f1;
        n1 = nn;
        f1 = f;
    }
    nn
}

/// The order at which `|J_n(x)|` is about `10^-mp` (Zhang and Jin's MSTA1).
#[allow(dead_code)] // Ported with msta2 for later ports of the J backward recurrence.
pub(crate) fn msta1(x: f64, mp: i32) -> i32 {
    let a0 = x.abs();
    secant((1.1 * a0) as i32 + 1, a0, f64::from(mp))
}

/// A starting order for the backward recurrence such that every `J_k(x)`,
/// `k <= n`, has `mp` significant digits (Zhang and Jin's MSTA2).
pub(crate) fn msta2(x: f64, n: i32, mp: i32) -> i32 {
    let a0 = x.abs();
    let hmp = 0.5 * f64::from(mp);
    let ejn = envj_minus(n, a0, 0.0);
    let (obj, n0) = if ejn <= hmp {
        (f64::from(mp), (1.1 * a0) as i32 + 1)
    } else {
        (hmp + ejn, n)
    };
    secant(n0, a0, obj).saturating_add(10)
}

#[cfg(test)]
mod tests;
