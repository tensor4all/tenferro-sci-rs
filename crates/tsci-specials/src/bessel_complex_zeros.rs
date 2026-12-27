//! Complex zeros of `Y_0`, `Y_1` and `Y_1'` (#99).
//!
//! The API and conventions follow SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/special/_basic.py`, with `complex=True`.
//! The implementation is written from the NIST DLMF; the `specfun` routine `cyzo` behind SciPy's
//! functions is not translated.
//!
//! These zeros lie above the negative real axis (the first one of `Y_1'` is above the positive
//! axis). With `z = -ζ` and DLMF 10.11.2, 10.4.4,
//! `Y_n(z) = (-1)^n (i/2) (H1_n(ζ) + 3 H2_n(ζ))`, so zero number `j` is near
//! `-(j - q) π + i ln(3)/2`, with `q` = 1/4, 3/4 and 5/4 for `Y_0`, `Y_1` and `Y_1'`.
//!
//! - **`(j - q) π < 20`.** Newton's iteration from that point on [`complex::yv`](crate::complex::yv).
//! - **Beyond.** With Hankel's expansion (DLMF 10.17.5, 10.17.6),
//!   `H1_n = s e^(iχ) A_n`, `H2_n = s e^(-iχ) B_n`, `s = sqrt(2/(π ζ))`,
//!   `χ = ζ - nπ/2 - π/4`, the equation is `ζ = (j - q) π + c`, `c = (i/2) ln(R/3)`,
//!   `R = A/B` for `Y_0` and `Y_1` and the corresponding quotient for `Y_1'`, which the
//!   fixed-point iteration solves. The phase `e^(iχ)` is then `±sqrt(3/R)` or `±i sqrt(3/R)`,
//!   so no function of the large argument is evaluated.

use core::f64::consts::PI;

use num_complex::Complex;

use crate::bessel_zeros::BesselZerosError;
use crate::complex::yv;
use crate::xsf::two_word::two_prod;

/// `π` minus its binary64 value.
const PI_LO: f64 = 1.224_646_799_147_353_2e-16;
/// The smallest `(j - q) π` at which Hankel's expansion is used.
const ASYMPTOTIC: f64 = 20.0;
const I: Complex<f64> = Complex::new(0.0, 1.0);

#[derive(Clone, Copy)]
enum Kind {
    Y0,
    Y1,
    Y1p,
}

impl Kind {
    fn offset(self) -> f64 {
        match self {
            Kind::Y0 => 0.25,
            Kind::Y1 => 0.75,
            Kind::Y1p => 1.25,
        }
    }
}

/// Newton's iteration on the AMOS values: the zero and the number of steps.
fn newton(kind: Kind, start: Complex<f64>) -> (Complex<f64>, usize) {
    let mut z = start;
    let mut steps = 0;
    // At most six steps are needed; the limit is a safeguard.
    while steps < 10 {
        let (y0, y1) = (yv(0.0, z), yv(1.0, z));
        let d = y0 - y1 / z;
        let step = match kind {
            Kind::Y0 => -y0 / y1,
            Kind::Y1 => y1 / d,
            // Y_1'' from Bessel's equation.
            Kind::Y1p => d / (-d / z - (1.0 - (z * z).inv()) * y1),
        };
        z -= step;
        steps += 1;
        // The error after a step is about `abs(step)^2`.
        if step.norm() <= 1e-9 {
            break;
        }
    }
    (z, steps)
}

/// The zero next to `-(j - q) π` by Newton's iteration, and the companion value.
fn near(kind: Kind, base: f64) -> (Complex<f64>, Complex<f64>) {
    let (z, _) = newton(kind, start(base));
    let value = match kind {
        Kind::Y0 => -yv(1.0, z),
        Kind::Y1 => yv(0.0, z),
        Kind::Y1p => yv(1.0, z),
    };
    (z, value)
}

/// The leading term of zero number `j`, with `base = (j - q) π`.
fn start(base: f64) -> Complex<f64> {
    Complex::new(-base, 3.0_f64.ln() / 2.0)
}

/// `(A_n, B_n)` of Hankel's expansion at `ζ`, with `mu = 4 n²`, for `abs(ζ) >= 20`.
fn hankel(mu: f64, zeta: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    let inv = zeta.inv();
    let mut term = Complex::new(1.0, 0.0);
    // The even terms (P) and the odd ones (Q), with alternating signs.
    let mut sums = [term, Complex::new(0.0, 0.0)];
    // For `abs(ζ) >= 20` the terms are below `1e-17` by `k = 27`, long before they grow again
    // (at `k ≈ 2 abs(ζ)`).
    for k in 1..=30_u8 {
        let k_ = f64::from(k);
        let odd = 2.0 * k_ - 1.0;
        term *= inv * ((mu - odd * odd) / (8.0 * k_));
        let sign = if k % 4 >= 2 { -1.0 } else { 1.0 };
        sums[usize::from(k % 2)] += term * sign;
        if term.norm() <= 1e-18 {
            break;
        }
    }
    let [p, q] = sums;
    (p + I * q, p - I * q)
}

/// `R` of the equation `e^(2iχ) R = ∓3`.
fn ratio(kind: Kind, zeta: Complex<f64>) -> Complex<f64> {
    match kind {
        Kind::Y0 => {
            let (a, b) = hankel(0.0, zeta);
            a / b
        }
        Kind::Y1 => {
            let (a, b) = hankel(4.0, zeta);
            a / b
        }
        Kind::Y1p => {
            // H1_1' = H1_0 - H1_1/ζ.
            let (a0, b0) = hankel(0.0, zeta);
            let (a1, b1) = hankel(4.0, zeta);
            (a0 + I * a1 / zeta) / (b0 - I * b1 / zeta)
        }
    }
}

/// `c` of `ζ = (j - q) π + c`, by a fixed number of fixed-point steps.
fn correction(kind: Kind, base: f64, steps: usize) -> Complex<f64> {
    let mut c = Complex::new(0.0, -3.0_f64.ln() / 2.0);
    for _ in 0..steps {
        c = I * (ratio(kind, base + c) / 3.0).ln() / 2.0;
    }
    c
}

/// Each step gains more than two digits.
const FIXED_POINT_STEPS: usize = 7;

/// Zero number `j` and the companion value from Hankel's expansion, `m = j - q`.
fn far(kind: Kind, j: usize) -> (Complex<f64>, Complex<f64>) {
    let m = j as f64 - kind.offset();
    let base = PI * m;
    let c = correction(kind, base, FIXED_POINT_STEPS);
    let zeta = base + c;
    let (hi, lo) = two_prod(PI, m);
    let z = Complex::new(-(hi + (lo + PI_LO * m + c.re)), -c.im);

    // e^(iχ) of the order of the equation; the sign is (-1)^k with k = j - 1 for Y_0 and
    // j - 2 for the others.
    let sign = if j % 2 == 1 { 1.0 } else { -1.0 };
    let phase = (3.0 / ratio(kind, zeta)).sqrt()
        * match kind {
            Kind::Y0 => I * sign,
            Kind::Y1 => -I * sign,
            Kind::Y1p => -sign * Complex::new(1.0, 0.0),
        };
    // The companion of a zero of Y_0 or Y_1 is of the other order n', and e^(iχ_n')
    // follows from e^(iχ_n) by χ_1 = χ_0 - π/2. For a zero of Y_1' it is Y_1: the
    // equation H1_1' + 3 H2_1' = 0 fixes e^(2iχ_0) = -3/R, but `phase` above is
    // already e^(iχ_1) = -i e^(iχ_0), the real ±sqrt(3/R), so it is used as it is.
    let (mu, phase, factor) = match kind {
        Kind::Y0 => (4.0, -I * phase, I / 2.0),
        Kind::Y1 => (0.0, I * phase, I / 2.0),
        Kind::Y1p => (4.0, phase, -I / 2.0),
    };
    let (a, b) = hankel(mu, zeta);
    let s = (2.0 / (PI * zeta)).sqrt();
    (z, factor * s * (phase * a + 3.0 * b / phase))
}

fn zero(kind: Kind, j: usize) -> (Complex<f64>, Complex<f64>) {
    let base = PI * (j as f64 - kind.offset());
    if base < ASYMPTOTIC {
        near(kind, base)
    } else {
        far(kind, j)
    }
}

type ZerosAndValues = (Vec<Complex<f64>>, Vec<Complex<f64>>);

fn zeros(kind: Kind, nt: usize) -> Result<ZerosAndValues, BesselZerosError> {
    let error = BesselZerosError::InvalidCount(nt);
    if nt == 0 {
        return Err(error);
    }
    let (mut z, mut v) = (Vec::new(), Vec::new());
    // Both arrays are reserved before any zero is computed.
    z.try_reserve_exact(nt).map_err(|_| error.clone())?;
    v.try_reserve_exact(nt).map_err(|_| error)?;
    for j in 1..=nt {
        let (zj, vj) = zero(kind, j);
        z.push(zj);
        v.push(vj);
    }
    Ok((z, v))
}

/// The first `nt` zeros `z` of `Y_0` above the negative real axis, and `Y_0'(z)`
/// (`scipy.special.y0_zeros(nt, complex=True)`).
///
/// The zeros have `Re z < 0` and `Im z > 0`, in increasing modulus; their imaginary part tends
/// to `ln(3)/2`. The values are those of the principal branch (`arg z < π`), and the complex
/// conjugates are zeros too. The real zeros are [`y0_zeros`](crate::y0_zeros). `f64` only.
///
/// SciPy 1.16.3 returns `Y_1(z) = -Y_0'(z)` as the second array, against its documentation; this
/// function returns `Y_0'(z)`. Some of its zeros and values with `12 < abs(z) < 22` are also off
/// by up to `6e-9` relative (`docs/upstream-issues.md`).
///
/// **Accuracy** (`ε = 2^-52`): `abs(Δ Re z) <= 32 ε + 2 ε abs(Re z)`, `abs(Δ Im z) <= 32 ε`, and
/// the values within `64 ε` relative, checked against mpmath up to `n = 100000`.
///
/// **Work:** at most six Newton steps with AMOS values for each of the first six or seven zeros,
/// and a bounded number of terms of Hankel's expansion for each of the others.
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
///
/// let (z, d) = tsci_specials::y0_complex_zeros(1)?;
/// assert!((z[0] - Complex::new(-2.403016631993776, 0.5398823130426641)).norm() < 1e-14);
/// assert!((d[0] - Complex::new(-0.10074768928855733, 0.8819677100994491)).norm() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn y0_complex_zeros(nt: usize) -> Result<ZerosAndValues, BesselZerosError> {
    zeros(Kind::Y0, nt)
}

/// The first `nt` zeros `z` of `Y_1` above the negative real axis, and `Y_1'(z)`
/// (`scipy.special.y1_zeros(nt, complex=True)`).
///
/// Conventions, accuracy and work as for [`y0_complex_zeros`].
///
/// # Errors
///
/// Those of [`y0_complex_zeros`].
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
///
/// let (z, _) = tsci_specials::y1_complex_zeros(1)?;
/// assert!((z[0] - Complex::new(-0.5027432729527219, 0.7862437144774966)).norm() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn y1_complex_zeros(nt: usize) -> Result<ZerosAndValues, BesselZerosError> {
    zeros(Kind::Y1, nt)
}

/// The first `nt` zeros `z` of `Y_1'` in the upper half plane, and `Y_1(z)`
/// (`scipy.special.y1p_zeros(nt, complex=True)`).
///
/// The first zero is `0.5768 + 0.9040 i`, with a **positive** real part, although SciPy's
/// documentation speaks of negative real parts (SciPy returns the same point); the others have
/// `Re z < 0`. Otherwise conventions, accuracy and work as for [`y0_complex_zeros`].
///
/// # Errors
///
/// Those of [`y0_complex_zeros`].
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
///
/// let (z, _) = tsci_specials::y1p_complex_zeros(1)?;
/// assert!((z[0] - Complex::new(0.5767851286068446, 0.9039847921664107)).norm() < 1e-14);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
pub fn y1p_complex_zeros(nt: usize) -> Result<ZerosAndValues, BesselZerosError> {
    zeros(Kind::Y1p, nt)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The documented work: at most six Newton steps, and fixed-point steps that have converged.
    #[test]
    fn iterations_converge() {
        for kind in [Kind::Y0, Kind::Y1, Kind::Y1p] {
            for j in 1..=1000 {
                let base = PI * (j as f64 - kind.offset());
                if base < ASYMPTOTIC {
                    let (_, steps) = newton(kind, start(base));
                    assert!(steps <= 6, "{j}: {steps}");
                } else {
                    let c = correction(kind, base, FIXED_POINT_STEPS);
                    let next = correction(kind, base, FIXED_POINT_STEPS + 1);
                    assert!((next - c).norm() <= 2.0 * f64::EPSILON, "{j}: {c} {next}");
                }
            }
        }
    }
}
