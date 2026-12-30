use super::*;

fn compensated_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        let product = x * y;
        let product_error = x.mul_add(y, -product);
        let next = sum + product;
        let virtual_product = next - sum;
        let sum_error = (sum - (next - virtual_product)) + (product - virtual_product);
        sum = next;
        correction += product_error + sum_error;
    }
    sum + correction
}

#[test]
fn exact_spd_line_minimizers_converge_within_the_dimension() {
    for dimension in 2..=20 {
        let diagonal = (0..dimension)
            .map(|index| 1.0 + 9.0 * index as f64 / (dimension - 1) as f64)
            .collect::<Vec<_>>();
        let mut gradient = (0..dimension)
            .map(|index| {
                let magnitude = ((index * 13 % 17) + 1) as f64 / 17.0;
                if index % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect::<Vec<_>>();
        let mut direction = gradient.iter().map(|value| -value).collect::<Vec<_>>();
        let mut y = vec![0.0; dimension];
        let mut next = vec![0.0; dimension];
        let mut ctx = ();

        for _ in 0..dimension {
            let gradient_norm = gradient.norm_inf(&mut ctx);
            if gradient_norm <= 1e-10 {
                break;
            }
            let slope = compensated_dot(&gradient, &direction);
            let curvature = direction
                .iter()
                .zip(&diagonal)
                .map(|(d, lambda)| lambda * d * d)
                .sum::<f64>();
            let alpha = -slope / curvature;
            let mut next_gradient = gradient.clone();
            for ((value, d), lambda) in next_gradient.iter_mut().zip(&direction).zip(&diagonal) {
                *value += alpha * lambda * d;
            }

            update_into(
                &mut ctx,
                &gradient,
                &next_gradient,
                &direction,
                &mut y,
                &mut next,
                0.01,
            )
            .unwrap();

            let curvature = compensated_dot(&direction, &y);
            let y_squared = compensated_dot(&y, &y);
            let y_gradient = compensated_dot(&y, &next_gradient);
            let direction_gradient = compensated_dot(&direction, &next_gradient);
            let beta_hz =
                (y_gradient - 2.0 * (y_squared / curvature) * direction_gradient) / curvature;
            let eta_k = -1.0
                / (compensated_dot(&direction, &direction).sqrt()
                    * 0.01_f64.min(compensated_dot(&gradient, &gradient).sqrt()));
            let tau = beta_hz.max(eta_k);
            let tau_slack = 64.0 * f64::EPSILON * tau.abs().max(1.0);
            assert!(tau + tau_slack >= beta_hz);
            assert!(tau <= beta_hz.max(0.0) + tau_slack);
            for ((actual, g), d) in next.iter().zip(&next_gradient).zip(&direction) {
                let expected = -g + tau * d;
                let slack = 64.0 * f64::EPSILON * expected.abs().max(1.0);
                assert!((actual - expected).abs() <= slack);
            }

            let descent = compensated_dot(&next_gradient, &next);
            let norm_sq = compensated_dot(&next_gradient, &next_gradient);
            let allowance = 64.0 * f64::EPSILON * norm_sq.max(f64::MIN_POSITIVE);
            assert!(descent <= -0.875 * norm_sq + allowance);

            gradient = next_gradient;
            std::mem::swap(&mut direction, &mut next);
        }

        assert!(
            gradient.norm_inf(&mut ctx) <= 1e-10,
            "dimension {dimension} left residual {}",
            gradient.norm_inf(&mut ctx)
        );
    }
}

#[test]
fn steepest_descent_baseline_needs_more_than_dimension_steps() {
    // Replacing beta_HZ by zero leaves steepest descent, which cannot satisfy the finite-step
    // criterion above for this non-scalar Hessian.
    let mut gradient = vec![1.0, -0.4];
    let diagonal = [1.0, 10.0];
    let mut direction = gradient.iter().map(|value| -value).collect::<Vec<_>>();
    for _ in 0..2 {
        let slope = compensated_dot(&gradient, &direction);
        let curvature = direction
            .iter()
            .zip(diagonal)
            .map(|(d, lambda)| lambda * d * d)
            .sum::<f64>();
        let alpha = -slope / curvature;
        for (value, (d, lambda)) in gradient.iter_mut().zip(direction.iter().zip(diagonal)) {
            *value += alpha * lambda * d;
        }
        direction = gradient.iter().map(|value| -value).collect();
    }
    assert!(gradient.norm_inf(&mut ()) > 1e-3);
}

#[test]
fn the_update_rejects_nonpositive_curvature_and_an_injected_ascent() {
    let mut ctx = ();
    let old_gradient = vec![1.0];
    let new_gradient = vec![1.0];
    let old_direction = vec![-1.0];
    let mut y = vec![0.0];
    let mut next = vec![0.0];
    assert_eq!(
        update_into(
            &mut ctx,
            &old_gradient,
            &new_gradient,
            &old_direction,
            &mut y,
            &mut next,
            0.01,
        ),
        Err(DirectionFailure::NonPositiveCurvature)
    );

    assert_eq!(
        verify_descent(&mut ctx, &vec![1.0], &vec![1.0]),
        Err(DirectionFailure::NonDescent)
    );
}
