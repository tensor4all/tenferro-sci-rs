//! `fixed_quad`: fixed-order Gauss-Legendre quadrature.
//!
//! Ports `fixed_quad` from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/integrate/_quadrature.py`. SciPy takes the rule from `scipy.special.roots_legendre`
//! (Golub-Welsch eigensolve); the nodes and weights here are computed independently, by Newton's
//! iteration on the Legendre recurrence (DLMF 18.9.1) with Tricomi's starting values (DLMF 18.16.9
//! gives the asymptotic zeros) and the weights `2 / ((1 - x^2) P_n'(x)^2)` (DLMF 18.9.16). No
//! SciPy code is translated here.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock, RwLock};

use crate::{Integrand, QuadratureError};

/// Largest supported Gauss-Legendre order.
///
/// ```
/// assert_eq!(tsci_integrate::MAX_GAUSS_ORDER, 1000);
/// ```
pub const MAX_GAUSS_ORDER: usize = 1000;

/// Small orders (`1..=SMALL_CACHE_LIMIT`) live in a lock-free `OnceLock` table (~33 KiB max).
const SMALL_CACHE_LIMIT: usize = 64;

/// Bounded FIFO capacity for orders above `SMALL_CACHE_LIMIT` (~1 MiB max at `n = 1000`).
const LARGE_CACHE_CAPACITY: usize = 64;

#[derive(Clone)]
struct GaussLegendreRule {
    order: usize,
    nodes_and_weights: Arc<[f64]>,
}

impl GaussLegendreRule {
    fn nodes_weights(&self) -> (&[f64], &[f64]) {
        self.nodes_and_weights.split_at(self.order)
    }
}

static SMALL_RULES: [OnceLock<GaussLegendreRule>; SMALL_CACHE_LIMIT] =
    [const { OnceLock::new() }; SMALL_CACHE_LIMIT];

static LARGE_RULES: OnceLock<RwLock<VecDeque<(usize, GaussLegendreRule)>>> = OnceLock::new();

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

/// Compute Gauss-Legendre nodes (increasing) and weights on `[-1, 1]` from scratch.
fn compute_gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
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

fn build_rule(n: usize) -> GaussLegendreRule {
    let (nodes, weights) = compute_gauss_legendre(n);
    let mut combined = Vec::with_capacity(2 * n);
    combined.extend_from_slice(&nodes);
    combined.extend_from_slice(&weights);
    GaussLegendreRule {
        order: n,
        nodes_and_weights: Arc::from(combined),
    }
}

/// Return cached Gauss-Legendre `(nodes, weights)` for `n >= 1`, computing on first miss.
fn cached_rule(n: usize) -> GaussLegendreRule {
    if (1..=SMALL_CACHE_LIMIT).contains(&n) {
        return SMALL_RULES[n - 1].get_or_init(|| build_rule(n)).clone();
    }
    let cache =
        LARGE_RULES.get_or_init(|| RwLock::new(VecDeque::with_capacity(LARGE_CACHE_CAPACITY)));
    {
        let guard = cache.read().unwrap_or_else(|e| e.into_inner());
        if let Some((_, rule)) = guard.iter().find(|&&(order, _)| order == n) {
            return rule.clone();
        }
    }
    let rule = build_rule(n);
    let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
    if let Some((_, existing)) = guard.iter().find(|&&(order, _)| order == n) {
        return existing.clone();
    }
    if guard.len() == LARGE_CACHE_CAPACITY {
        guard.pop_front();
    }
    guard.push_back((n, rule.clone()));
    rule
}

/// Gauss-Legendre nodes (increasing) and weights on `[-1, 1]`.
pub(crate) fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let rule = cached_rule(n);
    let (nodes, weights) = rule.nodes_weights();
    (nodes.to_vec(), weights.to_vec())
}

fn eval_fixed_quad<F: Integrand + ?Sized>(
    f: &mut F,
    a: f64,
    b: f64,
    x: &[f64],
    w: &[f64],
    y: &mut [f64],
    fy: &mut [f64],
) -> f64 {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = (b - a) * (xi + 1.0) / 2.0 + a;
    }
    f.eval(y, fy);
    // contraction-kernel-ok: n-term weighted sum of f over the nodes; a dot product of two length-n vectors, no matrix structure.
    let sum: f64 = w.iter().zip(fy.iter()).map(|(wi, fi)| wi * fi).sum();
    (b - a) / 2.0 * sum
}

/// Integrate `f` from `a` to `b` with `n`-point Gauss-Legendre quadrature, as
/// `scipy.integrate.fixed_quad(f, a, b, n=n)`.
///
/// The integrand is called once with all `n` nodes. `n` is limited to
/// [`MAX_GAUSS_ORDER`].
///
/// # Caching
///
/// Computed Gauss-Legendre `(nodes, weights)` rules depend solely on `n` and are
/// cached in process-wide tables owned by `tsci-integrate` (`SMALL_RULES` for
/// `1..=64` and `LARGE_RULES` for `65..=MAX_GAUSS_ORDER`). Cached rules live for
/// the lifetime of the process and cannot be cleared or reconfigured through
/// this stateless SciPy-compatible signature. Memory is bounded by design: up to
/// ~33 KiB for orders `1..=64`, and a FIFO cache of at most 64 entries (~1 MiB
/// worst case) for orders above 64.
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
    if n <= SMALL_CACHE_LIMIT {
        let rule = SMALL_RULES[n - 1].get_or_init(|| build_rule(n));
        let (nodes, weights) = rule.nodes_weights();
        let mut y = [0.0; SMALL_CACHE_LIMIT];
        let mut fy = [0.0; SMALL_CACHE_LIMIT];
        return Ok(eval_fixed_quad(
            f,
            a,
            b,
            nodes,
            weights,
            &mut y[..n],
            &mut fy[..n],
        ));
    }
    let rule = cached_rule(n);
    let (nodes, weights) = rule.nodes_weights();
    let mut y = vec![0.0; n];
    let mut fy = vec![0.0; n];
    Ok(eval_fixed_quad(f, a, b, nodes, weights, &mut y, &mut fy))
}

#[cfg(test)]
mod tests;
