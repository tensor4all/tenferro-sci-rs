//! The real Kelvin functions `ber`, `bei`, `ker`, `kei` and their derivatives
//! `berp`, `beip`, `kerp`, `keip` for `f64`.
//!
//! Ported from xsf (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`)
//! `include/xsf/cpu/kelvin.h`: the kernel `detail::klvna` and the eight real
//! wrappers, with the `SPECFUN_ZCONVINF` sentinel conversion of
//! `include/xsf/cpu/specfun.h`. `klvna` is SciPy's C++ translation
//! (Copyright (C) 2024 SciPy developers, BSD-3-Clause) of `KLVNA` in the Fortran
//! code of Shanjie Zhang and Jianming Jin, "Computation of Special Functions"
//! (Wiley, 1996), "Copyrighted but permission granted to use code in programs";
//! see `LICENSE-NOTICE-zhang-jin-specfun`. The operations keep upstream's order
//! (Rust does not contract them into FMA), so the results are those of xsf
//! built without FMA contraction.
//!
//! Deviations from upstream preserve finite values, subnormal accuracy, or the
//! correct overflow/limit classification (`docs/upstream-issues.md`):
//!
//! * `log(x / 2)` is `ln x - ln 2` when `x / 2` rounds (a subnormal `x / 2` of
//!   an odd mantissa; 0 at the smallest subnormal, where xsf gives `ker = inf`
//!   and NaN for `kei`, `kerp`, `keip`). For `x < 2^-1021` `kei'` is its
//!   leading terms `x (1/4 - (ln(x/2) + γ)/2)`, rounded once: xsf multiplies
//!   `log(x/2)` by `x/2` rounded to the subnormal grid (an error of up to 372
//!   units).
//! * `kei'` uses `bei x / x = x/4` once `x²/4` is subnormal (`x < 2.98e-154`):
//!   xsf divides the subnormal or zero `bei x`, which loses the term `x/4` (up
//!   to 1.4e-3 relative; 7.2e-4 at `x = 1e-300`).
//! * For `x > f64::MAX / (2π)` the factor `1/√(2πx)` is `1/√(2π) / √x`: xsf
//!   rounds it to 0 and returns `0 · ∞ = NaN` for `ber`, `bei`, `berp`, `beip`,
//!   which overflow.
//! * Above `x ≈ 1003.78` the factor `e^{x/√2}` of `ber`, `bei`, `berp` and
//!   `beip` overflows while the functions are finite up to `x ≈ 1010`: there
//!   the factor is applied as two halves. Results that were finite in xsf are
//!   unchanged.
//! * `ker`, `kei`, `kerp`, `keip` at `x = +∞` are `+0` (their limit); xsf
//!   computes `0 · ∞ = NaN`.

use core::f64::consts::{LN_2, PI};

/// The eight outputs of `klvna`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Klvna {
    pub ber: f64,
    pub bei: f64,
    pub ger: f64,
    pub gei: f64,
    pub der: f64,
    pub dei: f64,
    pub her: f64,
    pub hei: f64,
}

/// `log(x / 2)`, also where `x / 2` is subnormal and rounds (deviation, see the module).
fn ln_half(x: f64) -> f64 {
    let h = x / 2.0;
    if h * 2.0 == x {
        h.ln()
    } else {
        x.ln() - LN_2
    }
}

/// `a * e * b` evaluated as xsf does, `(a * e) * b`, unless `e = e^{xd}` overflowed
/// (deviation, see the module): then `((a * √e) * b) * √e`.
fn scaled(a: f64, e: f64, half: f64, b: f64) -> f64 {
    if e.is_infinite() {
        a * half * b * half
    } else {
        a * e * b
    }
}

/// `detail::klvna`: Kelvin functions and their derivatives for `x >= 0`.
pub(crate) fn klvna(x: f64) -> Klvna {
    let el = 0.5772156649015329;
    let eps = 1.0e-15;

    if x == 0.0 {
        return Klvna {
            ber: 1.0,
            bei: 0.0,
            ger: 1.0e+300,
            gei: -0.25 * PI,
            der: 0.0,
            dei: 0.0,
            her: -1.0e+300,
            hei: 0.0,
        };
    }

    let x2 = 0.25 * x * x;
    let x4 = x2 * x2;

    if x.abs() < 10.0 {
        let mut ber = 1.0;
        let mut r = 1.0;
        for m in 1..=60 {
            let m = f64::from(m);
            r = -0.25 * r / (m * m) / (2.0 * m - 1.0).powi(2) * x4;
            ber += r;
            if r.abs() < ber.abs() * eps {
                break;
            }
        }

        let mut bei = x2;
        r = x2;
        for m in 1..=60 {
            let m = f64::from(m);
            r = -0.25 * r / (m * m) / (2.0 * m + 1.0).powi(2) * x4;
            bei += r;
            if r.abs() < bei.abs() * eps {
                break;
            }
        }

        let lx = ln_half(x);
        let mut ger = -(lx + el) * ber + 0.25 * PI * bei;

        r = 1.0;
        let mut gs = 0.0;
        for m in 1..=60 {
            let m = f64::from(m);
            r = -0.25 * r / (m * m) / (2.0 * m - 1.0).powi(2) * x4;
            gs = gs + 1.0 / (2.0 * m - 1.0) + 1.0 / (2.0 * m);
            ger += r * gs;
            if (r * gs).abs() < ger.abs() * eps {
                break;
            }
        }

        let mut gei = x2 - (lx + el) * bei - 0.25 * PI * ber;

        r = x2;
        gs = 1.0;
        for m in 1..=60 {
            let m = f64::from(m);
            r = -0.25 * r / (m * m) / (2.0 * m + 1.0).powi(2) * x4;
            gs = gs + 1.0 / (2.0 * m) + 1.0 / (2.0 * m + 1.0);
            gei += r * gs;
            if (r * gs).abs() < gei.abs() * eps {
                break;
            }
        }

        let mut der = -0.25 * x * x2;
        r = der;
        for m in 1..=60 {
            let m = f64::from(m);
            r = -0.25 * r / m / (m + 1.0) / (2.0 * m + 1.0).powi(2) * x4;
            der += r;
            if r.abs() < der.abs() * eps {
                break;
            }
        }

        let mut dei = 0.5 * x;
        r = dei;
        for m in 1..=60 {
            let m = f64::from(m);
            r = -0.25 * r / (m * m) / (2.0 * m - 1.0) / (2.0 * m + 1.0) * x4;
            dei += r;
            if r.abs() < dei.abs() * eps {
                break;
            }
        }

        r = -0.25 * x * x2;
        gs = 1.5;
        let mut her = 1.5 * r - ber / x - (lx + el) * der + 0.25 * PI * dei;
        for m in 1..=60 {
            let m = f64::from(m);
            r = -0.25 * r / m / (m + 1.0) / (2.0 * m + 1.0).powi(2) * x4;
            gs = gs + 1.0 / (2.0 * m + 1.0) + 1.0 / (2.0 * m + 2.0);
            her += r * gs;
            if (r * gs).abs() < her.abs() * eps {
                break;
            }
        }

        r = 0.5 * x;
        gs = 1.0;
        // `bei / x = x/4 (1 + O(x^4))`; once `x2 = x²/4` is subnormal it has lost
        // bits or underflowed to 0 (deviation, see the module).
        let bei_x = if x2 < f64::MIN_POSITIVE {
            0.25 * x
        } else {
            bei / x
        };
        let mut hei = 0.5 * x - bei_x - (lx + el) * dei - 0.25 * PI * der;
        for m in 1..=60 {
            let m = f64::from(m);
            r = -0.25 * r / (m * m) / (2.0 * m - 1.0) / (2.0 * m + 1.0) * x4;
            gs = gs + 1.0 / (2.0 * m) + 1.0 / (2.0 * m + 1.0);
            hei += r * gs;
            if (r * gs).abs() < hei.abs() * eps {
                break;
            }
        }
        if x < 2.0 * f64::MIN_POSITIVE {
            // `dei = x/2` rounds on the subnormal grid and is multiplied by
            // `log(x/2) ≈ -744` (deviation, see the module): the leading terms
            // `x/2 - x/4 - (log(x/2) + γ) x/2` with a single rounding.
            hei = x * (0.25 - 0.5 * (lx + el));
        }
        Klvna {
            ber,
            bei,
            ger,
            gei,
            der,
            dei,
            her,
            hei,
        }
    } else {
        let mut pp0 = 1.0;
        let mut pn0 = 1.0;
        let mut qp0 = 0.0;
        let mut qn0 = 0.0;
        let mut r0 = 1.0;
        let km = if x.abs() >= 40.0 { 10 } else { 18 };
        let mut fac = 1.0;
        for k in 1..=km {
            let k = f64::from(k);
            fac = -fac;
            let xt = 0.25 * k * PI - (0.125 * k).trunc() * 2.0 * PI;
            let cs = xt.cos();
            let ss = xt.sin();
            r0 = 0.125 * r0 * (2.0 * k - 1.0).powi(2) / k / x;
            let rc = r0 * cs;
            let rs = r0 * ss;
            pp0 += rc;
            pn0 += fac * rc;
            qp0 += rs;
            qn0 += fac * rs;
        }

        let xd = x / 2.0_f64.sqrt();
        let xe1 = xd.exp();
        let xe2 = (-xd).exp();
        let xh = (0.5 * xd).exp();
        let xc1 = if (2.0 * PI * x).is_finite() {
            1.0 / (2.0 * PI * x).sqrt()
        } else {
            // Deviation (see the module): xsf's 1/√(2πx) rounds to 0 here.
            1.0 / (2.0 * PI).sqrt() / x.sqrt()
        };
        let xc2 = (0.5 * PI / x).sqrt();
        let cp0 = (xd + 0.125 * PI).cos();
        let cn0 = (xd - 0.125 * PI).cos();
        let sp0 = (xd + 0.125 * PI).sin();
        let sn0 = (xd - 0.125 * PI).sin();

        let ger = xc2 * xe2 * (pn0 * cp0 - qn0 * sp0);
        let gei = xc2 * xe2 * (-pn0 * sp0 - qn0 * cp0);
        let ber = scaled(xc1, xe1, xh, pp0 * cn0 + qp0 * sn0) - gei / PI;
        let bei = scaled(xc1, xe1, xh, pp0 * sn0 - qp0 * cn0) + ger / PI;

        let mut pp1 = 1.0;
        let mut pn1 = 1.0;
        let mut qp1 = 0.0;
        let mut qn1 = 0.0;
        let mut r1 = 1.0;
        fac = 1.0;
        for k in 1..=km {
            let k = f64::from(k);
            fac = -fac;
            let xt = 0.25 * k * PI - (0.125 * k).trunc() * 2.0 * PI;
            let cs = xt.cos();
            let ss = xt.sin();
            r1 = 0.125 * r1 * (4.0 - (2.0 * k - 1.0).powi(2)) / (k * x);
            let rc = r1 * cs;
            let rs = r1 * ss;
            pp1 += fac * rc;
            pn1 += rc;
            qp1 += fac * rs;
            qn1 += rs;
        }
        let her = xc2 * xe2 * (-pn1 * cn0 + qn1 * sn0);
        let hei = xc2 * xe2 * (pn1 * sn0 + qn1 * cn0);
        let der = scaled(xc1, xe1, xh, pp1 * cp0 + qp1 * sp0) - hei / PI;
        let dei = scaled(xc1, xe1, xh, pp1 * sp0 - qp1 * cp0) + her / PI;
        Klvna {
            ber,
            bei,
            ger,
            gei,
            der,
            dei,
            her,
            hei,
        }
    }
}

/// `SPECFUN_ZCONVINF` on the real part: the sentinel `±1e300` becomes `±∞`.
fn zconvinf(re: f64) -> f64 {
    if re == 1.0e300 {
        f64::INFINITY
    } else if re == -1.0e300 {
        f64::NEG_INFINITY
    } else {
        re
    }
}

/// `ber x`; even in `x`.
pub(crate) fn ber(x: f64) -> f64 {
    zconvinf(klvna(flip(x)).ber)
}

/// `bei x`; even in `x`.
pub(crate) fn bei(x: f64) -> f64 {
    klvna(flip(x)).bei
}

/// `ker x`; NaN for `x < 0`.
pub(crate) fn ker(x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    zconvinf(klvna(x).ger)
}

/// `kei x`; NaN for `x < 0`.
pub(crate) fn kei(x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    klvna(x).gei
}

/// `ber' x`; odd in `x` (`+0` at `-0`, as xsf).
pub(crate) fn berp(x: f64) -> f64 {
    let v = zconvinf(klvna(flip(x)).der);
    if x < 0.0 {
        -v
    } else {
        v
    }
}

/// `bei' x`; odd in `x` (`+0` at `-0`, as xsf).
pub(crate) fn beip(x: f64) -> f64 {
    let v = klvna(flip(x)).dei;
    if x < 0.0 {
        -v
    } else {
        v
    }
}

/// `ker' x`; NaN for `x < 0`.
pub(crate) fn kerp(x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    zconvinf(klvna(x).her)
}

/// `kei' x`; NaN for `x < 0`.
pub(crate) fn keip(x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    klvna(x).hei
}

/// xsf's `if (x < 0) x = -x;`: `-0` stays `-0`, which `klvna` treats as 0.
fn flip(x: f64) -> f64 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}
