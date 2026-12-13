//! `fixed_quad`: fixed-order Gauss-Legendre quadrature.
//!
//! Ports `fixed_quad` from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/integrate/_quadrature.py`. SciPy takes the rule from `scipy.special.roots_legendre`
//! (Golub-Welsch eigensolve); the nodes and weights here are computed independently, by Newton's
//! iteration on the Legendre recurrence (DLMF 18.9.1) with Tricomi's starting values (DLMF 18.16.9
//! gives the asymptotic zeros) and the weights `2 / ((1 - x^2) P_n'(x)^2)` (DLMF 18.9.16). No
//! SciPy code is translated here.

use crate::{Integrand, QuadratureError};

/// Largest supported Gauss-Legendre order.
///
/// ```
/// assert_eq!(tsci_integrate::MAX_GAUSS_ORDER, 1000);
/// ```
pub const MAX_GAUSS_ORDER: usize = 1000;

/// Legendre polynomial `P_n(x)` and its derivative.
fn legendre_with_derivative(n: usize, x: f64) -> (f64, f64) {
    let mut p_prev = 1.0;
    let mut p = x;
    for j in 1..n {
        let jf = j as f64;
        let next = ((2.0 * jf + 1.0) * x * p - jf * p_prev) / (jf + 1.0);
        p_prev = p;
        p = next;
    }
    if n == 0 {
        return (1.0, 0.0);
    }
    let dp = n as f64 * (x * p - p_prev) / (x * x - 1.0);
    (p, dp)
}

/// Gauss-Legendre nodes (increasing) and weights on `[-1, 1]`.
pub(crate) fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let nf = n as f64;
    for k in 0..n / 2 {
        // k-th largest zero, Tricomi's starting value.
        let mut x = (std::f64::consts::PI * (k as f64 + 0.75) / (nf + 0.5)).cos();
        for _ in 0..100 {
            let (p, dp) = legendre_with_derivative(n, x);
            let dx = p / dp;
            x -= dx;
            if dx.abs() <= 4.0 * f64::EPSILON * x.abs() {
                break;
            }
        }
        let (_, dp) = legendre_with_derivative(n, x);
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes[n - 1 - k] = x;
        weights[n - 1 - k] = w;
        nodes[k] = -x;
        weights[k] = w;
    }
    if n % 2 == 1 {
        let (_, dp) = legendre_with_derivative(n, 0.0);
        nodes[n / 2] = 0.0;
        weights[n / 2] = 2.0 / (dp * dp);
    }
    (nodes, weights)
}

/// Integrate `f` from `a` to `b` with `n`-point Gauss-Legendre quadrature, as
/// `scipy.integrate.fixed_quad(f, a, b, n=n)`.
///
/// The integrand is called once with all `n` nodes. `n` is limited to
/// [`MAX_GAUSS_ORDER`].
///
/// # Errors
///
/// Returns [`QuadratureError::InfiniteLimits`] if `a` or `b` is infinite and
/// [`QuadratureError::InvalidOrder`] if `n` is outside `1..=MAX_GAUSS_ORDER`.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{fixed_quad, pointwise};
///
/// // Five points integrate polynomials up to degree 9 exactly.
/// let v = fixed_quad(&mut pointwise(|x| x.powi(8)), 0.0, 1.0, 5).unwrap();
/// assert!((v - 1.0 / 9.0).abs() < 1e-15);
/// ```
pub fn fixed_quad<F: Integrand + ?Sized>(
    f: &mut F,
    a: f64,
    b: f64,
    n: usize,
) -> Result<f64, QuadratureError> {
    if !(1..=MAX_GAUSS_ORDER).contains(&n) {
        return Err(QuadratureError::InvalidOrder {
            n,
            max: MAX_GAUSS_ORDER,
        });
    }
    if a.is_infinite() || b.is_infinite() {
        return Err(QuadratureError::InfiniteLimits);
    }
    let (x, w) = gauss_legendre(n);
    let y: Vec<f64> = x.iter().map(|&xi| (b - a) * (xi + 1.0) / 2.0 + a).collect();
    let mut fy = vec![0.0; n];
    f.eval(&y, &mut fy);
    // contraction-kernel-ok: n-term weighted sum of f over the nodes; a dot product of two length-n vectors, no matrix structure.
    let sum: f64 = w.iter().zip(&fy).map(|(wi, fi)| wi * fi).sum();
    Ok((b - a) / 2.0 * sum)
}
