//! AMOS complex Bessel and Airy routines for `f64` (internal only).
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`include/xsf/cpu/amos/amos.h`),
//! SciPy's C++ translation (Copyright (C) 2024 SciPy developers, BSD-3-Clause)
//! of Donald E. Amos's Fortran package TOMS Algorithm 644 (Sandia Laboratories,
//! approved for unlimited release). See `LICENSE-NOTICE-amos` and
//! `LICENSE-BSD-3-Clause-xsf`.
//!
//! Deviation from upstream: this port returns `(nz, ierr)` status values
//! directly and never sets any process-global `sf_error`.
//!
//! Status codes (`ierr`) are AMOS's: 0 normal, 1 invalid input, 2 overflow,
//! 3 partial loss of significance, 4 complete loss of significance, 5
//! algorithm did not converge. One port-only code: `besy` returns `ierr = 6`
//! when its `n > 2` work buffer cannot be allocated (`try_reserve_exact`
//! failed); AMOS has no such code and never allocates (`n <= 2` uses a stack
//! buffer here).
//!
//! Transcription notes, places where the pinned C++ differs from Fortran
//! TOMS 644 and this port follows the pinned C++ (the fixture in
//! `tests/data/amos_reference.csv`, generated from the pinned header by
//! `scripts/gen_amos_reference.py`, pins each one):
//!
//! - Range gates. Fortran builds `AA = MIN(0.5/TOL, 0.5*I1MACH(9))` and
//!   returns `ierr = 4` for `|z| > AA` (Airy: `AA**(2/3)`). xsf commit
//!   102de34 (scipy/xsf#509, "fix `0` and `nan` for large `abs(z)`") changed
//!   the gates of `besi`, `besk`, `airy` and `biry` to compare against the
//!   unclamped `0.5/tol`, and `besh`/`besj` build `bb` from `f64::MAX * 0.5`,
//!   so `ierr = 4` starts at about `2.25e15` (Airy `1.7e10`); the clamped `aa`
//!   still drives the `ierr = 3` test. Restoring the Fortran clamp would undo
//!   that upstream fix.
//! - `uoik` pre-test. The pinned C++ forms `cz = ax * exp(ay)` (real) where
//!   Fortran uses `ax * (cos(ay) + i sin(ay))`. With a real `cz` the `uchk`
//!   pre-test never reports underflow, so arguments in the
//!   `-elim < rcz <= -alim` band fall through to the normal computation.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use num_complex::Complex;

mod airy;
mod bessel;
mod helpers;
#[rustfmt::skip]
mod tables;
mod uniform;

#[cfg(test)]
mod tests;

pub(crate) use self::airy::{airy, biry};
pub(crate) use self::bessel::{besh, besi, besj, besk, besy};

// Constants from `include/xsf/cpu/amos/amos.h`.
pub(super) const LOG10_2: f64 = 0.3010299956639812; // log10(2)
pub(super) const THRESHOLD_MIN: f64 = 1e3 * f64::MIN_POSITIVE;
pub(super) const RTOL_MIN: f64 = if f64::EPSILON > 1e-18 {
    f64::EPSILON
} else {
    1e-18
};

/// Internal complex `f64` type matching C99 / libstdc++ `std::complex<double>`
/// semantics (notably overflow/underflow-safe complex division, `abs`, `sqrt`,
/// `ln`, and `exp`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(super) struct C64 {
    pub(super) re: f64,
    pub(super) im: f64,
}

#[inline]
pub(super) const fn c64(re: f64, im: f64) -> C64 {
    C64 { re, im }
}

impl From<Complex<f64>> for C64 {
    #[inline]
    fn from(z: Complex<f64>) -> Self {
        Self { re: z.re, im: z.im }
    }
}

impl From<C64> for Complex<f64> {
    #[inline]
    fn from(z: C64) -> Self {
        Complex::new(z.re, z.im)
    }
}

impl From<f64> for C64 {
    #[inline]
    fn from(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
}

impl C64 {
    pub(super) const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub(super) const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub(super) const I: Self = Self { re: 0.0, im: 1.0 };

    #[inline]
    pub(super) const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(super) fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub(super) fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub(super) fn polar(r: f64, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self {
            re: r * c,
            im: r * s,
        }
    }

    /// Complex exponential matching C99/libstdc++ `std::exp`.
    #[inline]
    pub(super) fn exp(self) -> Self {
        if self.re.is_nan() || self.im.is_nan() {
            return Self::new(f64::NAN, f64::NAN);
        }
        if self.im == 0.0 {
            return Self::new(self.re.exp(), 0.0_f64.copysign(self.im));
        }
        if !self.im.is_finite() {
            if self.re == f64::NEG_INFINITY {
                return Self::ZERO;
            }
            return Self::new(f64::NAN, f64::NAN);
        }
        let (s, c) = self.im.sin_cos();
        if self.re == f64::INFINITY {
            return Self::new(f64::INFINITY * c, f64::INFINITY * s);
        }
        if self.re == f64::NEG_INFINITY {
            return Self::new(0.0_f64.copysign(c), 0.0_f64.copysign(s));
        }
        if (self.re > 709.0 && self.re < 1450.0) || (self.re < -709.0 && self.re > -1450.0) {
            let eh = (0.5 * self.re).exp();
            return Self::new((c * eh) * eh, (s * eh) * eh);
        }
        let r = self.re.exp();
        Self::new(r * c, r * s)
    }

    /// Principal complex logarithm matching C99/glibc `clog` (used by GCC
    /// `libstdc++` `std::log(std::complex<double>)`).
    ///
    /// For `hi = max(|re|, |im|)` in `[0.5, 1.0)`, `(hi - 1)(hi + 1) < 0` can
    /// cancel against `+lo^2` near the unit circle (`|z| = 1`, e.g., AMOS
    /// `unhj` on the oscillatory real axis), so `d2m1 = hi^2 + lo^2 - 1` is
    /// evaluated with error-free products and sums before `0.5 * ln_1p(d2m1)`.
    /// For `hi` in `[1.0, 2.0)`, both `(hi - 1)(hi + 1)` and `lo^2` are
    /// non-negative (no cancellation), and `0.5 * ln_1p((hi - 1)(hi + 1) + lo^2)`
    /// is used. Outside `[0.5, 2.0)` (including `(2, 2)` where `|z|^2 = 8`),
    /// `hypot(re, im).ln()` is used.
    #[inline]
    pub(super) fn ln(self) -> Self {
        let im = self.im.atan2(self.re);
        let a = self.re.abs();
        let b = self.im.abs();
        let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
        let re = if (0.5..1.0).contains(&hi) {
            let p1 = hi * hi;
            let e1 = hi.mul_add(hi, -p1);
            let p2 = lo * lo;
            let e2 = lo.mul_add(lo, -p2);
            // Two-sum of p1 - 1.0
            let s = p1 - 1.0;
            let v = s - p1;
            let es = (p1 - (s - v)) - (1.0 + v);
            // Two-sum of s + p2
            let t = s + p2;
            let w = t - s;
            let et = (s - (t - w)) + (p2 - w);
            let d2m1 = t + (es + et + e1 + e2);
            0.5 * d2m1.ln_1p()
        } else if (1.0..2.0).contains(&hi) {
            0.5 * ((hi - 1.0) * (hi + 1.0) + lo * lo).ln_1p()
        } else {
            self.re.hypot(self.im).ln()
        };
        Self::new(re, im)
    }

    /// Principal complex square root matching C99/libstdc++ `std::sqrt`.
    #[inline]
    pub(super) fn sqrt(self) -> Self {
        let x = self.re;
        let y = self.im;
        if x == 0.0 {
            let t = (0.5 * y.abs()).sqrt();
            return Self::new(t, t.copysign(y));
        }
        let ax = x.abs();
        let ay = y.abs();
        let scale = ax.max(ay) > 1e300;
        let (sx, sy) = if scale {
            (ax * 0.25, ay * 0.25)
        } else {
            (ax, ay)
        };
        let mut t = (2.0 * (sx.hypot(sy) + sx)).sqrt();
        let mut u = 0.5 * t;
        if scale {
            t *= 2.0;
            u *= 2.0;
        }
        if x > 0.0 {
            Self::new(u, y / t)
        } else {
            Self::new(ay / t, u.copysign(y))
        }
    }

    /// Complex hyperbolic sine matching C99/libstdc++ `std::sinh`.
    #[inline]
    pub(super) fn sinh(self) -> Self {
        let (sy, cy) = self.im.sin_cos();
        Self::new(self.re.sinh() * cy, self.re.cosh() * sy)
    }

    /// Complex hyperbolic cosine matching C99/libstdc++ `std::cosh`.
    #[inline]
    pub(super) fn cosh(self) -> Self {
        let (sy, cy) = self.im.sin_cos();
        Self::new(self.re.cosh() * cy, self.re.sinh() * sy)
    }
}

impl Neg for C64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Add for C64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Add<f64> for C64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self {
            re: self.re + rhs,
            im: self.im,
        }
    }
}

impl Add<C64> for f64 {
    type Output = C64;
    #[inline]
    fn add(self, rhs: C64) -> C64 {
        C64 {
            re: self + rhs.re,
            im: rhs.im,
        }
    }
}

impl AddAssign for C64 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl AddAssign<f64> for C64 {
    #[inline]
    fn add_assign(&mut self, rhs: f64) {
        self.re += rhs;
    }
}

impl Sub for C64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Sub<f64> for C64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self {
            re: self.re - rhs,
            im: self.im,
        }
    }
}

impl Sub<C64> for f64 {
    type Output = C64;
    #[inline]
    fn sub(self, rhs: C64) -> C64 {
        C64 {
            re: self - rhs.re,
            im: -rhs.im,
        }
    }
}

impl SubAssign for C64 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl SubAssign<f64> for C64 {
    #[inline]
    fn sub_assign(&mut self, rhs: f64) {
        self.re -= rhs;
    }
}

impl Mul for C64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Mul<f64> for C64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

impl Mul<C64> for f64 {
    type Output = C64;
    #[inline]
    fn mul(self, rhs: C64) -> C64 {
        C64 {
            re: self * rhs.re,
            im: self * rhs.im,
        }
    }
}

impl MulAssign for C64 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl MulAssign<f64> for C64 {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.re *= rhs;
        self.im *= rhs;
    }
}

/// Overflow- and underflow-safe complex division matching C99/libstdc++
/// `std::complex<double>` division (Smith's algorithm with exact power-of-two
/// rescaling).
impl Div for C64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let mut a = self;
        let mut b = rhs;
        let br = b.re.abs();
        let bi = b.im.abs();
        let bmax = br.max(bi);
        if bmax == 0.0 || !bmax.is_finite() {
            return Self::new(a.re / b.re, a.im / b.re);
        }
        // Exact power-of-two rescaling for extreme magnitudes.
        const SCALE_DOWN: f64 = 2.409919865102884e-181; // 2^-600
        const SCALE_UP: f64 = 4.149515568880993e+180; // 2^600
        const HI_BOUND: f64 = 3.273390607896142e+150; // 2^500
        const LO_BOUND: f64 = 3.054936363499605e-151; // 2^-500
        if bmax > HI_BOUND {
            a *= SCALE_DOWN;
            b *= SCALE_DOWN;
        } else if bmax < LO_BOUND {
            a *= SCALE_UP;
            b *= SCALE_UP;
        }
        if b.re.abs() >= b.im.abs() {
            let r = b.im / b.re;
            let denom = b.re + b.im * r;
            Self::new((a.re + a.im * r) / denom, (a.im - a.re * r) / denom)
        } else {
            let r = b.re / b.im;
            let denom = b.im + b.re * r;
            Self::new((a.re * r + a.im) / denom, (a.im * r - a.re) / denom)
        }
    }
}

impl Div<f64> for C64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            re: self.re / rhs,
            im: self.im / rhs,
        }
    }
}

impl Div<C64> for f64 {
    type Output = C64;
    #[inline]
    fn div(self, rhs: C64) -> C64 {
        C64::new(self, 0.0) / rhs
    }
}

impl DivAssign for C64 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl DivAssign<f64> for C64 {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.re /= rhs;
        self.im /= rhs;
    }
}
