//! Truncated Hager–Zhang direction update, independent of the line-search driver.

use super::DirectionFailure;
use crate::Vector;

pub(super) fn update_into<V: Vector>(
    ctx: &mut V::Ctx,
    old_gradient: &V,
    new_gradient: &V,
    old_direction: &V,
    y: &mut V,
    new_direction: &mut V,
    eta: f64,
) -> Result<f64, DirectionFailure> {
    y.clone_from(new_gradient);
    y.axpy(ctx, -1.0, old_gradient);
    let s = old_direction.dot(ctx, y);
    if !s.is_finite() {
        return Err(DirectionFailure::NonFiniteArithmetic);
    }
    if s <= 0.0 {
        return Err(DirectionFailure::NonPositiveCurvature);
    }

    let yy = y.dot(ctx, y);
    let yg = y.dot(ctx, new_gradient);
    let dg = old_direction.dot(ctx, new_gradient);
    let y_norm = y.norm(ctx);
    let d_norm = old_direction.norm(ctx);
    let g_norm = old_gradient.norm(ctx);
    if !(yy.is_finite()
        && yg.is_finite()
        && dg.is_finite()
        && y_norm.is_finite()
        && d_norm.is_finite()
        && g_norm.is_finite())
    {
        return Err(DirectionFailure::NonFiniteArithmetic);
    }
    if d_norm == 0.0 || g_norm == 0.0 {
        return Err(DirectionFailure::NonPositiveCurvature);
    }

    let correction = 2.0 * (yy / s) * dg;
    let beta_n = (yg - correction) / s;
    let eta_denominator = d_norm * eta.min(g_norm);
    if !(correction.is_finite() && beta_n.is_finite() && eta_denominator.is_finite()) {
        return Err(DirectionFailure::NonFiniteArithmetic);
    }
    if eta_denominator <= 0.0 {
        return Err(DirectionFailure::NonFiniteArithmetic);
    }
    let eta_k = -1.0 / eta_denominator;
    let beta = beta_n.max(eta_k);
    if !(eta_k.is_finite() && beta.is_finite()) {
        return Err(DirectionFailure::NonFiniteArithmetic);
    }

    new_direction.clone_from(new_gradient);
    new_direction.scale(ctx, -1.0);
    new_direction.axpy(ctx, beta, old_direction);
    let direction_norm = new_direction.norm_inf(ctx);
    if !direction_norm.is_finite() {
        return Err(DirectionFailure::NonFiniteArithmetic);
    }
    verify_descent(ctx, new_gradient, new_direction)?;
    Ok(beta)
}

fn verify_descent<V: Vector>(
    ctx: &mut V::Ctx,
    gradient: &V,
    direction: &V,
) -> Result<(), DirectionFailure> {
    let slope = gradient.dot(ctx, direction);
    if !slope.is_finite() {
        return Err(DirectionFailure::NonFiniteArithmetic);
    }
    if slope >= 0.0 {
        return Err(DirectionFailure::NonDescent);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
