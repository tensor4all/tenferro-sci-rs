//! Static dispatch over the optimizers of this crate: [`Optimizer`] and the top-level [`minimize`].
//!
//! Decision 5 on tensor4all/tenferro-sci-rs#40: no runtime `Method` enum; the configuration type selects the
//! algorithm at compile time, through an associated report type. `tsci_optimize::minimize(f, x0, &cfg, ctx)` therefore
//! returns an [`lbfgs::Report`](crate::lbfgs::Report) for an [`LbfgsConfig`], a
//! [`bfgs::Report`](crate::bfgs::Report) for a [`BfgsConfig`], a [`cg::Report`] for a [`CgConfig`],
//! a [`cg_descent::CgDescentReport`](crate::cg_descent::CgDescentReport) for a
//! [`CgDescentConfig`](crate::cg_descent::CgDescentConfig), and a
//! `Result<lbfgsb::Report, lbfgsb::BoundsError>` for an [`LbfgsbConfig`].
//! Each algorithm also has a module driver.

use crate::bfgs::{self, BfgsConfig};
use crate::cg::{self, CgConfig};
use crate::cg_descent::{self, CgDescentConfig};
use crate::lbfgs::{self, LbfgsConfig};
use crate::lbfgsb::{self, LbfgsbConfig};
use crate::Vector;

/// A configuration that knows how to run its algorithm: the closure driver of the algorithm it configures.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgs::{LbfgsConfig, Termination};
/// use tsci_optimize::Optimizer;
///
/// // f(x) = |x - c|^2 / 2
/// let c = [1.0, -2.0];
/// let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     let mut v = 0.0;
///     for i in 0..2 {
///         g[i] = x[i] - c[i];
///         v += 0.5 * g[i] * g[i];
///     }
///     v
/// };
/// let rep = LbfgsConfig::scipy_default().minimize(f, vec![0.0, 0.0], &mut ());
/// assert!(matches!(rep.termination, Termination::GradTol | Termination::FTol));
/// ```
pub trait Optimizer<V: Vector> {
    /// What the driver returns.
    type Report;

    /// Runs the algorithm this configuration belongs to, evaluating `f(ctx, x, &mut grad) -> value`.
    fn minimize<F>(&self, f: F, x0: V, ctx: &mut V::Ctx) -> Self::Report
    where
        F: FnMut(&mut V::Ctx, &V, &mut V) -> f64;
}

impl<V: Vector> Optimizer<V> for LbfgsConfig {
    type Report = lbfgs::Report<V>;

    fn minimize<F>(&self, f: F, x0: V, ctx: &mut V::Ctx) -> Self::Report
    where
        F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
    {
        lbfgs::minimize(f, x0, self, ctx)
    }
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> Optimizer<V> for BfgsConfig {
    type Report = bfgs::Report<V>;

    fn minimize<F>(&self, f: F, x0: V, ctx: &mut V::Ctx) -> Self::Report
    where
        F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
    {
        bfgs::minimize(f, x0, self, ctx)
    }
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> Optimizer<V> for LbfgsbConfig {
    type Report = Result<lbfgsb::Report<V>, lbfgsb::BoundsError>;

    fn minimize<F>(&self, f: F, x0: V, ctx: &mut V::Ctx) -> Self::Report
    where
        F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
    {
        lbfgsb::minimize(f, x0, self, ctx)
    }
}

impl<V: Vector> Optimizer<V> for CgConfig {
    type Report = cg::Report<V>;

    fn minimize<F>(&self, f: F, x0: V, ctx: &mut V::Ctx) -> Self::Report
    where
        F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
    {
        cg::minimize(f, x0, self, ctx)
    }
}

impl<V: Vector> Optimizer<V> for CgDescentConfig {
    type Report = cg_descent::CgDescentReport<V>;

    fn minimize<F>(&self, f: F, x0: V, ctx: &mut V::Ctx) -> Self::Report
    where
        F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
    {
        cg_descent::minimize(f, x0, self, ctx)
    }
}

/// Minimizes with the algorithm selected by the configuration type.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgs::{LbfgsConfig, Termination};
///
/// let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     g[0] = x[0] - 3.0;
///     0.5 * (x[0] - 3.0) * (x[0] - 3.0)
/// };
/// let rep = tsci_optimize::minimize(f, vec![0.0], &LbfgsConfig::scipy_default(), &mut ());
/// assert!(matches!(rep.termination, Termination::GradTol | Termination::FTol));
/// assert!((rep.x[0] - 3.0).abs() < 1e-4);
/// ```
pub fn minimize<V, F, C>(f: F, x0: V, cfg: &C, ctx: &mut V::Ctx) -> C::Report
where
    V: Vector,
    C: Optimizer<V>,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
{
    cfg.minimize(f, x0, ctx)
}
