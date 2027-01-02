//! `f64` kernels ported from SciPy's xsf (Cephes) and Boost.Math.
//!
//! Most files are ported from <https://github.com/scipy/xsf> at commit
//! `31177fd9a458539cf05c04d215341245d0245e53` (2026-11-21). Each file names its
//! upstream header. These are close translations and remain under xsf's and
//! Cephes' BSD-3-Clause licenses (`LICENSE-BSD-3-Clause-xsf`,
//! `LICENSE-BSD-3-Clause-cephes`); `trigamma` is the MIT-licensed code of
//! JuliaMath/SpecialFunctions.jl that xsf took (`LICENSE-MIT-julia-specialfunctions`);
//! `boost_erfinv` is ported directly from Boost.Math 1.92.0 `erf_inv.hpp`
//! (`LICENSE-BSL-1.0-boost`).
//!
//! `specfun.rs`, `par_cyl.rs`, `mathieu.rs` and the `lqn` and `lqmn` routines of
//! `legendre.rs` derive from the Fortran code of Zhang and Jin, through xsf's
//! `specfun.h`, `cpu/par_cyl.h` and `cpu/mathieu_legacy.h`
//! (`LICENSE-NOTICE-zhang-jin-specfun`).
//!
//! `amos` derives from Donald E. Amos's TOMS Algorithm 644 Fortran package,
//! through xsf's `include/xsf/cpu/amos/amos.h` at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`LICENSE-NOTICE-amos`,
//! `LICENSE-BSD-3-Clause-xsf`).
//!
//! `airy.rs` ports the real Airy wrappers and `cephes/airy.h` at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d`.
//!
//! `dd_real.rs` is the part of the qd double-double package (Yozo Hida, Lawrence
//! Berkeley National Laboratory) that xsf's `cephes/dd_real.h` carries and
//! `kolmogorov.rs` and `airy.rs` use (BSD-3-Clause-LBNL, `LICENSE-BSD-3-Clause-LBNL-qd`).
//!
//! `faddeeva.rs` is Steven G. Johnson's Faddeeva package as xsf carries it
//! (MIT, `LICENSE-MIT-faddeeva`), and `owens_t.rs` Benjamin Sobotta's Owen's T
//! code (Boost Software License 1.0, `LICENSE-BSL-1.0-boost`).
//!
//! `incomplete_beta.rs` is not from xsf: it takes two formulas from Boost.Math (Boost
//! Software License 1.0, `LICENSE-BSL-1.0-boost`) and is otherwise original.
//!
//! The Carlson code (`include/xsf/ellint_carlson/`) has no license header or
//! file of its own in xsf; it is part of xsf and covered by xsf's license.
//!
//! `cdflib.rs` is `gdtrib` from `include/xsf/cdflib.h` and its two root-finding
//! helpers from `include/xsf/tools.h`, at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`LICENSE-BSD-3-Clause-xsf`).
//!
//! Deviation from upstream: xsf reports domain and overflow errors through the
//! process-global `sf_error`; this port returns the same values (NaN, ±inf)
//! without a global flag.

pub(crate) mod agm;
pub(crate) mod airy;
pub(crate) mod amos;
pub(crate) mod bessel_complex;
pub(crate) mod bessel_real_ik;
pub(crate) mod besselpoly;
pub(crate) mod beta;
pub(crate) mod binom;
pub(crate) mod boost_erfinv;
pub(crate) mod boxcox;
pub(crate) mod carlson;
pub(crate) mod cdflib;
pub(crate) mod complex_expint;
pub(crate) mod complex_gamma;
pub(crate) mod complex_hypergeom;
pub(crate) mod complex_misc;
pub(crate) mod dd_real;
pub(crate) mod digammainv;
pub(crate) mod ellip;
pub(crate) mod erfinv;
pub(crate) mod expint;
pub(crate) mod expn;
pub(crate) mod faddeeva;
pub(crate) mod fresnl;
pub(crate) mod gamma;
pub(crate) mod gen_harmonic;
pub(crate) mod hyp0f1;
pub(crate) mod hyp2f1;
pub(crate) mod hyp_f64;
pub(crate) mod hyperu;
pub(crate) mod i0;
pub(crate) mod i1;
pub(crate) mod j0;
pub(crate) mod j1;
pub(crate) mod k0;
pub(crate) mod k1;
pub(crate) mod kelvin;
pub(crate) mod kn;
pub(crate) mod kolmogorov;
pub(crate) mod lambertw;
pub(crate) mod lanczos;
pub(crate) mod legendre;
pub(crate) mod log;
pub(crate) mod log_exp;
pub(crate) mod mathieu;
pub(crate) mod ndtr;
pub(crate) mod ndtri;
pub(crate) mod orthogonal_eval;
pub(crate) mod owens_t;
pub(crate) mod par_cyl;
pub(crate) mod poch;
pub(crate) mod polevl;
pub(crate) mod psi;
pub(crate) mod scipy_iv;
pub(crate) mod shichi;
pub(crate) mod sici;
pub(crate) mod sindg;
pub(crate) mod specfun;
pub(crate) mod specfun_msta;
pub(crate) mod spence;
pub(crate) mod stirling2;
pub(crate) mod tandg;
pub(crate) mod trigamma;
pub(crate) mod two_word;
pub(crate) mod unity;
pub(crate) mod wright_bessel;
pub(crate) mod yn;
pub(crate) mod zeta;
pub(crate) mod zetac;

/// Constants from `xsf/cephes/const.h`.
pub(crate) mod consts {
    pub(crate) const MACHEP: f64 = 1.1102230246251565404236316680908203125E-16;
    pub(crate) const MAXLOG: f64 = 7.097827128933839730962063185871E2;
    pub(crate) const MINLOG: f64 = -7.451332191019412076235E2;
    pub(crate) const SQRT2PI: f64 = 2.506628274631000502415765284811045253007;
    pub(crate) const SQRT2OPI: f64 = 7.978845608028653558798921198687637369517E-1;
    pub(crate) const SQRT1OPI: f64 = 5.641895835477562869480794515607725858441E-1;
    pub(crate) const LOGPI: f64 = 1.144729885849400174143427351353058711647;
    pub(crate) const MAXGAM: f64 = 171.624376956302725;
    pub(crate) const SCIPY_EULER: f64 = 0.577215664901532860606512090082402431;
}

/// `sin(πx)`, from `xsf/cephes/trig.h`.
pub(crate) fn sinpi(mut x: f64) -> f64 {
    let mut s = 1.0;
    if x.is_sign_negative() {
        x = -x;
        s = -1.0;
    }
    let r = x % 2.0;
    if r < 0.5 {
        s * (core::f64::consts::PI * r).sin()
    } else if r > 1.5 {
        s * (core::f64::consts::PI * (r - 2.0)).sin()
    } else {
        -s * (core::f64::consts::PI * (r - 1.0)).sin()
    }
}

/// `cos(πx)`, from `xsf/cephes/trig.h`.
pub(crate) fn cospi(mut x: f64) -> f64 {
    if x < 0.0 {
        x = -x;
    }
    let r = x % 2.0;
    if r == 0.5 {
        // We don't want to return -0.0
        return 0.0;
    }
    if r < 1.0 {
        -(core::f64::consts::PI * (r - 0.5)).sin()
    } else {
        (core::f64::consts::PI * (r - 1.5)).sin()
    }
}

pub(crate) mod incomplete_beta;
pub(crate) mod incomplete_gamma;
#[rustfmt::skip]
pub(crate) mod incomplete_gamma_coefficients;
pub(crate) mod incomplete_gamma_inverse;
#[rustfmt::skip]
pub(crate) mod lgam1p_coefficients;
#[rustfmt::skip]
pub(crate) mod psi_negroot_coefficients;
