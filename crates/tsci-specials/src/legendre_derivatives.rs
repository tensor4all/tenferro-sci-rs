// Ported from SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34),
// scipy/special/_multiufuncs.py and scipy/special/_gufuncs.cpp, and xsf
// (scipy/xsf@33768a09), legendre.h and sph_harm.h. BSD-3-Clause; see
// LICENSE-BSD-3-Clause-scipy and LICENSE-BSD-3-Clause-xsf.

//! Integer-degree Legendre functions and spherical harmonics with derivatives.

use core::f64::consts::PI;

use num_complex::Complex64;
use thiserror::Error;

use crate::LegendreType;

/// Error returned when a derivative order, index, or output allocation is not supported.
///
/// The supported derivative order is zero, one, or two, matching SciPy 1.16.3.
///
/// # Examples
///
/// ```
/// use tsci_specials::legendre_p_all;
///
/// assert!(legendre_p_all(1, 0.25, 3).is_err());
/// ```
#[derive(Debug, Error)]
#[error("{message}")]
pub struct LegendreAllError {
    message: &'static str,
}

fn error(message: &'static str) -> LegendreAllError {
    LegendreAllError { message }
}

fn check_diff_n(diff_n: usize) -> Result<(), LegendreAllError> {
    if diff_n > 2 {
        return Err(error("diff_n must be 0, 1, or 2"));
    }
    Ok(())
}

fn check_indices(n: usize, m: usize) -> Result<(), LegendreAllError> {
    if n > i32::MAX as usize || m > i32::MAX as usize {
        return Err(error("degree and order must fit in i32"));
    }
    Ok(())
}

fn reserve<T>(len: usize) -> Result<Vec<T>, LegendreAllError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| error("could not reserve the requested output"))?;
    Ok(values)
}

fn checked_output_len(
    n: usize,
    m: usize,
    planes: usize,
) -> Result<(usize, usize, usize), LegendreAllError> {
    check_indices(n, m)?;
    let degree_count = n
        .checked_add(1)
        .ok_or_else(|| error("degree axis length overflowed"))?;
    let order_count = m
        .checked_mul(2)
        .and_then(|width| width.checked_add(1))
        .ok_or_else(|| error("order axis length overflowed"))?;
    let plane = degree_count
        .checked_mul(order_count)
        .ok_or_else(|| error("output plane length overflowed"))?;
    let total = plane
        .checked_mul(planes)
        .ok_or_else(|| error("output length overflowed"))?;
    Ok((degree_count, order_count, total))
}

fn derivative_slot_count(diff_n: usize) -> Result<usize, LegendreAllError> {
    check_diff_n(diff_n)?;
    Ok((1usize << (diff_n + 1)) - 1)
}

/// A value and its first two derivatives with respect to the recurrence variable.
#[derive(Clone, Copy)]
struct Jet2 {
    value: f64,
    first: f64,
    second: f64,
}

impl Jet2 {
    const ZERO: Self = Self::constant(0.0);

    const fn constant(value: f64) -> Self {
        Self {
            value,
            first: 0.0,
            second: 0.0,
        }
    }

    const fn variable(value: f64) -> Self {
        Self {
            value,
            first: 1.0,
            second: 0.0,
        }
    }

    fn nan() -> Self {
        Self {
            value: f64::NAN,
            first: f64::NAN,
            second: f64::NAN,
        }
    }

    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            first: self.first + rhs.first,
            second: self.second + rhs.second,
        }
    }

    fn multiply(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            first: self.first * rhs.value + self.value * rhs.first,
            second: self.second * rhs.value
                + 2.0 * self.first * rhs.first
                + self.value * rhs.second,
        }
    }

    fn scale(self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            first: self.first * factor,
            second: self.second * factor,
        }
    }

    fn power(self, exponent: f64) -> Self {
        if exponent == 0.0 {
            return Self::constant(1.0);
        }
        if exponent == 1.0 {
            return self;
        }
        let first_factor = exponent * self.value.powf(exponent - 1.0);
        let second_factor = exponent * (exponent - 1.0) * self.value.powf(exponent - 2.0);
        Self {
            value: self.value.powf(exponent),
            first: first_factor * self.first,
            second: second_factor * self.first * self.first + first_factor * self.second,
        }
    }
}

/// `P_n(z)`, its first derivative and its second derivative for all degrees `0..=n`.
///
/// The flat output uses row-major `[derivative][degree]` layout: element
/// `d * (n + 1) + degree` is the `d`th derivative of `P_degree(z)`. `diff_n`
/// is zero by default in SciPy; Rust callers pass it explicitly. This API
/// accepts and returns `f64` only, including when the crate's `xprec` feature is on.
///
/// # Errors
///
/// Returns [`LegendreAllError`] when `diff_n > 2`, `n` does not fit the
/// scalar degree type, or the output length cannot be represented or reserved.
///
/// # Examples
///
/// ```
/// use tsci_specials::legendre_p_all;
///
/// let p = match legendre_p_all(2, 0.5, 2) {
///     Ok(values) => values,
///     Err(error) => panic!("{error}"),
/// };
/// assert!((p[2 * 3 + 2] - 3.0).abs() < 1e-14);
/// ```
pub fn legendre_p_all(n: usize, z: f64, diff_n: usize) -> Result<Vec<f64>, LegendreAllError> {
    check_diff_n(diff_n)?;
    check_indices(n, 0)?;
    let degree_count = n
        .checked_add(1)
        .ok_or_else(|| error("degree axis length overflowed"))?;
    let len = degree_count
        .checked_mul(diff_n + 1)
        .ok_or_else(|| error("output length overflowed"))?;
    let mut output = reserve(len)?;
    output.resize(len, 0.0);

    let zjet = Jet2::variable(z);
    let mut previous = Jet2::constant(1.0);
    let mut current = zjet;
    for degree in 0..=n {
        output[degree] = if degree == 0 {
            previous.value
        } else {
            current.value
        };
        if diff_n >= 1 {
            output[degree_count + degree] = if degree == 0 { 0.0 } else { current.first };
        }
        if diff_n >= 2 {
            output[2 * degree_count + degree] = if degree == 0 { 0.0 } else { current.second };
        }
        if degree >= 1 && degree < n {
            let k = degree as f64;
            let next = zjet
                .multiply(current)
                .scale(2.0 * k + 1.0)
                .add(previous.scale(-k))
                .scale(1.0 / (k + 1.0));
            previous = current;
            current = next;
        }
    }
    Ok(output)
}

fn associated_diagonal(
    order: usize,
    signed_order: i64,
    z: Jet2,
    kind: LegendreType,
    norm: bool,
) -> Jet2 {
    let negative_order = signed_order < 0;
    let c0 = if norm {
        core::f64::consts::FRAC_1_SQRT_2
    } else {
        1.0
    };
    if order == 0 {
        return Jet2::constant(c0);
    }
    let mut coefficient_previous = c0;
    let mut coefficient_current = match kind {
        LegendreType::Ferrers if !negative_order => -1.0,
        _ => 1.0,
    };
    if norm {
        coefficient_current *= 3.0_f64.sqrt() / 2.0;
    } else if negative_order {
        coefficient_current *= 0.5;
    }
    for k in 2..=order {
        let kf = k as f64;
        let factor = if norm {
            (((2.0 * kf + 1.0) * (2.0 * kf - 1.0)) / (4.0 * kf * (kf - 1.0))).sqrt()
        } else if negative_order {
            1.0 / (4.0 * kf * (kf - 1.0))
        } else {
            (2.0 * kf - 1.0) * (2.0 * kf - 3.0)
        };
        let next = factor * coefficient_previous;
        coefficient_previous = coefficient_current;
        coefficient_current = next;
    }

    // Taking the integer/half-integer power directly avoids `0 * inf` at the
    // Ferrers endpoints for even orders while retaining the genuine singular
    // z-derivative of odd orders.
    let base = Jet2::constant(1.0).add(z.multiply(z).scale(-1.0));
    let factor = match kind {
        LegendreType::Ferrers => base.power(order as f64 / 2.0),
        LegendreType::Outside => base.scale(-1.0).power(order as f64 / 2.0),
    };
    factor.scale(coefficient_current)
}

fn for_each_associated_jet(
    n: usize,
    order: i64,
    z: f64,
    kind: LegendreType,
    norm: bool,
    mut visit: impl FnMut(usize, Jet2),
) {
    let abs_order = order.unsigned_abs() as usize;
    if abs_order > n {
        for degree in 0..=n {
            visit(degree, Jet2::ZERO);
        }
        return;
    }
    let invalid_branch = match kind {
        LegendreType::Ferrers => z.abs() > 1.0,
        LegendreType::Outside => z.abs() < 1.0 || (z < -1.0 && order != 0),
    };
    if invalid_branch {
        for degree in 0..=n {
            visit(degree, Jet2::nan());
        }
        return;
    }

    for degree in 0..abs_order {
        visit(degree, Jet2::ZERO);
    }
    let zjet = Jet2::variable(z);
    let mut previous = associated_diagonal(abs_order, order, zjet, kind, norm);
    visit(abs_order, previous);
    if abs_order == n {
        return;
    }
    let mf = order as f64;
    let m_abs = abs_order as f64;
    let first_factor = if norm {
        (2.0 * m_abs + 3.0).sqrt()
    } else {
        (2.0 * m_abs + 1.0) / (m_abs + 1.0 - mf)
    };
    let mut current = zjet.multiply(previous).scale(first_factor);
    visit(abs_order + 1, current);
    for degree in abs_order + 2..=n {
        let j = degree as f64;
        let (factor0, factor1) = if norm {
            (
                -(((2.0 * j + 1.0) * ((j - 1.0) * (j - 1.0) - mf * mf))
                    / ((2.0 * j - 3.0) * (j * j - mf * mf)))
                    .sqrt(),
                (((2.0 * j + 1.0) * (4.0 * (j - 1.0) * (j - 1.0) - 1.0))
                    / ((2.0 * j - 3.0) * (j * j - mf * mf)))
                    .sqrt(),
            )
        } else {
            (-(j + mf - 1.0) / (j - mf), (2.0 * j - 1.0) / (j - mf))
        };
        let next = previous
            .scale(factor0)
            .add(zjet.multiply(current).scale(factor1));
        previous = current;
        current = next;
        visit(degree, current);
    }
}

/// `P_n^m(z)` for all degrees `0..=n` and signed orders `-m..=m`.
///
/// The flat output uses row-major `[derivative][degree][order]` layout. The
/// order axis is ascending, so its index is `order + m`; for derivative `d`,
/// degree `j`, and order `k`, the flat index is
/// `d * (n + 1) * (2m + 1) + j * (2m + 1) + (k + m)`. `kind` selects the
/// Ferrers or outside branch, and `norm` uses the normalization of
/// [`crate::assoc_legendre_p_norm`]. This API accepts and returns `f64` only.
///
/// # Errors
///
/// Returns [`LegendreAllError`] when `diff_n > 2`, an index does not fit the
/// scalar degree or order type, or the output length cannot be represented or reserved.
///
/// # Examples
///
/// ```
/// use tsci_specials::{assoc_legendre_p_all, LegendreType};
///
/// let values = match assoc_legendre_p_all(2, 1, 0.5, LegendreType::Ferrers, false, 0) {
///     Ok(values) => values,
///     Err(error) => panic!("{error}"),
/// };
/// // The degree-2, order-1 value is at degree row 2 and order column 2.
/// assert!((values[2 * 3 + 2] + 1.5 * 3.0_f64.sqrt() / 2.0).abs() < 1e-14);
/// ```
pub fn assoc_legendre_p_all(
    n: usize,
    m: usize,
    z: f64,
    kind: LegendreType,
    norm: bool,
    diff_n: usize,
) -> Result<Vec<f64>, LegendreAllError> {
    check_diff_n(diff_n)?;
    let (degree_count, order_count, len) = checked_output_len(n, m, diff_n + 1)?;
    let mut output = reserve(len)?;
    output.resize(len, 0.0);
    let plane = degree_count * order_count;
    let m_signed = m as i64;
    for order in -m_signed..=m_signed {
        let order_index = (order + m_signed) as usize;
        for_each_associated_jet(n, order, z, kind, norm, |degree, jet| {
            let offset = degree * order_count + order_index;
            output[offset] = jet.value;
            if diff_n >= 1 {
                output[plane + offset] = jet.first;
            }
            if diff_n >= 2 {
                output[2 * plane + offset] = jet.second;
            }
        });
    }
    Ok(output)
}

/// `P_n^m(cos(theta))` with spherical normalization for all degrees and orders.
///
/// The flat output uses row-major `[derivative][degree][order]` layout, with
/// the order axis ascending from `-m` to `m`. Its index is the same as for
/// [`assoc_legendre_p_all`]. Derivatives are with respect to `theta`. The
/// normalization is `sqrt((2n+1)(n-m)!/(4π(n+m)!))`; the Condon–Shortley phase
/// and negative-order convention match [`crate::sph_legendre_p`]. This API
/// accepts and returns `f64` only.
///
/// # Errors
///
/// Returns [`LegendreAllError`] when `diff_n > 2`, an index does not fit the
/// scalar degree or order type, or the output length cannot be represented or reserved.
///
/// # Examples
///
/// ```
/// use tsci_specials::sph_legendre_p_all;
///
/// let values = match sph_legendre_p_all(1, 0, 0.0, 0) {
///     Ok(values) => values,
///     Err(error) => panic!("{error}"),
/// };
/// let expected = (3.0 / (4.0 * core::f64::consts::PI)).sqrt();
/// assert!((values[1] - expected).abs() < 1e-15);
/// ```
pub fn sph_legendre_p_all(
    n: usize,
    m: usize,
    theta: f64,
    diff_n: usize,
) -> Result<Vec<f64>, LegendreAllError> {
    check_diff_n(diff_n)?;
    let (degree_count, order_count, len) = checked_output_len(n, m, diff_n + 1)?;
    let mut output = reserve(len)?;
    output.resize(len, 0.0);
    let plane = degree_count * order_count;
    let m_signed = m as i64;
    for order in -m_signed..=m_signed {
        let order_index = (order + m_signed) as usize;
        for_each_spherical_jet(n, order, theta, |degree, jet| {
            let offset = degree * order_count + order_index;
            output[offset] = jet.value;
            if diff_n >= 1 {
                output[plane + offset] = jet.first;
            }
            if diff_n >= 2 {
                output[2 * plane + offset] = jet.second;
            }
        });
    }
    Ok(output)
}

fn for_each_spherical_jet(n: usize, order: i64, theta: f64, mut visit: impl FnMut(usize, Jet2)) {
    let abs_order = order.unsigned_abs() as usize;
    if abs_order > n {
        for degree in 0..=n {
            visit(degree, Jet2::ZERO);
        }
        return;
    }

    for degree in 0..abs_order {
        visit(degree, Jet2::ZERO);
    }

    let sine_value = theta.sin();
    let cosine_value = theta.cos();
    let sine = Jet2 {
        value: sine_value,
        first: cosine_value,
        second: -sine_value,
    };
    let cosine = Jet2 {
        value: cosine_value,
        first: -sine_value,
        second: -cosine_value,
    };
    let absolute_sine = sine.scale(if sine_value.is_sign_negative() {
        -1.0
    } else {
        1.0
    });

    let mut previous = Jet2::constant(1.0 / (2.0 * PI.sqrt()));
    let mut current = absolute_sine.scale(-3.0_f64.sqrt() / (2.0 * (2.0 * PI).sqrt()));
    if order < 0 {
        current = current.scale(-1.0);
    }
    let diagonal = if abs_order == 0 {
        previous
    } else {
        let sin_squared = sine.multiply(sine);
        for k in 2..=abs_order {
            let kf = k as f64;
            let factor = (((2.0 * kf + 1.0) * (2.0 * kf - 1.0)) / (4.0 * kf * (kf - 1.0))).sqrt();
            let next = sin_squared.multiply(previous).scale(factor);
            previous = current;
            current = next;
        }
        current
    };
    visit(abs_order, diagonal);
    if abs_order == n {
        return;
    }

    let mf = order as f64;
    previous = diagonal;
    current = cosine
        .multiply(diagonal)
        .scale((2.0 * abs_order as f64 + 3.0).sqrt());
    visit(abs_order + 1, current);
    for degree in abs_order + 2..=n {
        let j = degree as f64;
        let (factor0, factor1) = (
            -(((2.0 * j + 1.0) * ((j - 1.0) * (j - 1.0) - mf * mf))
                / ((2.0 * j - 3.0) * (j * j - mf * mf)))
                .sqrt(),
            (((2.0 * j + 1.0) * (4.0 * (j - 1.0) * (j - 1.0) - 1.0))
                / ((2.0 * j - 3.0) * (j * j - mf * mf)))
                .sqrt(),
        );
        let next = previous
            .scale(factor0)
            .add(cosine.multiply(current).scale(factor1));
        previous = current;
        current = next;
        visit(degree, current);
    }
}

fn polar_jet(n: i32, m: i32, theta: f64) -> Jet2 {
    if n < 0 {
        return Jet2::nan();
    }
    if m.unsigned_abs() > n as u32 {
        return Jet2::ZERO;
    }
    let mut result = Jet2::nan();
    for_each_spherical_jet(n as usize, i64::from(m), theta, |degree, jet| {
        if degree == n as usize {
            result = jet;
        }
    });
    result
}

fn harmonic_component(
    m: i32,
    phi: f64,
    jet: Jet2,
    derivative: usize,
    component: usize,
) -> Complex64 {
    let phi_derivatives = component.count_ones() as usize;
    let theta_derivatives = derivative - phi_derivatives;
    let polar = match theta_derivatives {
        0 => jet.value,
        1 => jet.first,
        2 => jet.second,
        _ => f64::NAN,
    };
    let m_f64 = m as f64;
    let phi_factor = match phi_derivatives {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, m_f64),
        2 => Complex64::new(-m_f64 * m_f64, 0.0),
        _ => Complex64::new(f64::NAN, f64::NAN),
    };
    Complex64::from_polar(1.0, m_f64 * phi) * phi_factor * polar
}

/// A spherical harmonic `Y_n^m(theta, phi)` and all partial derivatives up to `diff_n`.
///
/// The returned [`Complex64`](num_complex::Complex64) values are ordered by
/// total derivative order and then by the row-major multi-index over `(theta,
/// phi)`: for `diff_n = 2`, the vector is `[value, ∂θ, ∂φ, ∂θθ, ∂θφ, ∂φθ,
/// ∂φφ]`. This matches SciPy 1.16.3's value, gradient, and Hessian outputs.
/// `theta` is the polar angle and `phi` the azimuth. This API accepts and
/// returns `f64` only, including with the crate's `xprec` feature enabled.
///
/// # Errors
///
/// Returns [`LegendreAllError`] when `diff_n > 2`.
///
/// # Examples
///
/// ```
/// use tsci_specials::sph_harm_y;
///
/// let y = match sph_harm_y(1, 0, 0.5, 0.2, 2) {
///     Ok(values) => values,
///     Err(error) => panic!("{error}"),
/// };
/// let expected = (3.0 / (4.0 * core::f64::consts::PI)).sqrt() * 0.5_f64.cos();
/// assert!((y[0].re - expected).abs() < 1e-15);
/// assert!(y[0].im.abs() < 1e-15);
/// assert_eq!(y.len(), 7);
/// ```
pub fn sph_harm_y(
    n: i32,
    m: i32,
    theta: f64,
    phi: f64,
    diff_n: usize,
) -> Result<Vec<Complex64>, LegendreAllError> {
    let slot_count = derivative_slot_count(diff_n)?;
    let polar = polar_jet(n, m, theta);
    let mut output = reserve(slot_count)?;
    for derivative in 0..=diff_n {
        for component in 0..(1usize << derivative) {
            output.push(harmonic_component(m, phi, polar, derivative, component));
        }
    }
    Ok(output)
}

/// Spherical harmonics for all degrees `0..=n` and signed orders `-m..=m`.
///
/// The flat output is row-major with derivative planes outermost, then degree,
/// then the ascending signed-order axis. For `diff_n = 2`, its derivative
/// planes are ordered `[value, ∂theta, ∂phi, ∂theta-theta,
/// ∂theta-phi, ∂phi-theta, ∂phi-phi]`, each plane containing
/// `(n + 1) * (2m + 1)` values. For degree `j`, order `k`, and derivative
/// plane `s`, the flat index is
/// `s * (n + 1) * (2m + 1) + j * (2m + 1) + (k + m)`. This is the
/// repository's row-major layout with signed orders sorted from `-m` through
/// `m`; `theta` is polar and `phi` azimuth. This API accepts and returns `f64`
/// inputs and [`Complex64`](num_complex::Complex64) outputs only.
///
/// # Errors
///
/// Returns [`LegendreAllError`] when `diff_n > 2`, an index does not fit the
/// scalar degree or order type, or the output length cannot be represented or reserved.
///
/// # Examples
///
/// ```
/// use tsci_specials::sph_harm_y_all;
///
/// let values = match sph_harm_y_all(1, 0, 0.5, 0.2, 1) {
///     Ok(values) => values,
///     Err(error) => panic!("{error}"),
/// };
/// let expected = (3.0 / (4.0 * core::f64::consts::PI)).sqrt() * 0.5_f64.cos();
/// assert!((values[1].re - expected).abs() < 1e-15);
/// assert_eq!(values.len(), 6);
/// ```
pub fn sph_harm_y_all(
    n: usize,
    m: usize,
    theta: f64,
    phi: f64,
    diff_n: usize,
) -> Result<Vec<Complex64>, LegendreAllError> {
    let slot_count = derivative_slot_count(diff_n)?;
    let (degree_count, order_count, plane) = checked_output_len(n, m, 1)?;
    let len = plane
        .checked_mul(slot_count)
        .ok_or_else(|| error("output length overflowed"))?;
    let polar = sph_legendre_p_all(n, m, theta, diff_n)?;
    let mut output = reserve(len)?;
    output.resize(len, Complex64::new(0.0, 0.0));
    let m_signed = m as i64;
    for derivative in 0..=diff_n {
        for component in 0..(1usize << derivative) {
            let slot = (1usize << derivative) - 1 + component;
            let phi_derivatives = component.count_ones() as usize;
            let m_orders = match phi_derivatives {
                0 => Complex64::new(1.0, 0.0),
                1 => Complex64::new(0.0, 1.0),
                2 => Complex64::new(-1.0, 0.0),
                _ => Complex64::new(f64::NAN, f64::NAN),
            };
            for degree in 0..degree_count {
                for order in -m_signed..=m_signed {
                    let order_index = (order + m_signed) as usize;
                    let index = degree * order_count + order_index;
                    let theta_derivatives = derivative - phi_derivatives;
                    let polar_index = theta_derivatives * plane + index;
                    let phase = Complex64::from_polar(1.0, order as f64 * phi);
                    let power = match phi_derivatives {
                        0 => Complex64::new(1.0, 0.0),
                        1 => Complex64::new(order as f64, 0.0),
                        2 => Complex64::new(order as f64 * order as f64, 0.0),
                        _ => Complex64::new(f64::NAN, f64::NAN),
                    };
                    output[slot * plane + index] = phase * m_orders * power * polar[polar_index];
                }
            }
        }
    }
    Ok(output)
}

/// The generalized Laguerre polynomial `L_n^k(x)` (SciPy's `assoc_laguerre`).
///
/// This is the integer-degree form of [`crate::eval_genlaguerre`]. It is
/// `f64` only, including when the crate's `xprec` feature is enabled.
///
/// # Examples
///
/// ```
/// use tsci_specials::assoc_laguerre;
///
/// // L_2^1(1/2) = 13/8.
/// assert!((assoc_laguerre(0.5, 2, 1.0) - 13.0 / 8.0).abs() < 1e-14);
/// ```
pub fn assoc_laguerre(x: f64, n: i32, k: f64) -> f64 {
    crate::eval_genlaguerre_int(i64::from(n), k, x)
}
