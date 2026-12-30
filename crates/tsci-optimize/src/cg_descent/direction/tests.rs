use super::*;

#[derive(Clone, Copy, Debug)]
struct Enclosure {
    lo: f64,
    hi: f64,
}

impl Enclosure {
    fn point(value: f64) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }

    fn sub(self, rhs: Self) -> Self {
        Self {
            lo: down(self.lo - rhs.hi),
            hi: up(self.hi - rhs.lo),
        }
    }

    fn mul(self, rhs: Self) -> Self {
        let products = [
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ];
        let lo = products.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = products.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self {
            lo: down(lo),
            hi: up(hi),
        }
    }

    fn div(self, rhs: Self) -> Option<Self> {
        if rhs.lo <= 0.0 && rhs.hi >= 0.0 {
            return None;
        }
        let quotients = [
            self.lo / rhs.lo,
            self.lo / rhs.hi,
            self.hi / rhs.lo,
            self.hi / rhs.hi,
        ];
        let lo = quotients.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = quotients.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Some(Self {
            lo: down(lo),
            hi: up(hi),
        })
    }

    fn sqrt(self) -> Option<Self> {
        if self.lo < 0.0 || self.hi < 0.0 {
            return None;
        }
        let lo = self.lo.sqrt();
        let hi = self.hi.sqrt();
        Some(Self {
            lo: if lo == 0.0 { 0.0 } else { down(lo) },
            hi: up(hi),
        })
    }

    fn min(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.min(rhs.lo),
            hi: self.hi.min(rhs.hi),
        }
    }

    fn max(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.max(rhs.lo),
            hi: self.hi.max(rhs.hi),
        }
    }

    fn width_upper(self) -> f64 {
        if self.lo == self.hi {
            0.0
        } else {
            up(self.hi - self.lo)
        }
    }

    fn abs_upper(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

fn down(value: f64) -> f64 {
    if value.is_finite() {
        value.next_down()
    } else {
        value
    }
}

fn up(value: f64) -> f64 {
    if value.is_finite() {
        value.next_up()
    } else {
        value
    }
}

fn add_up(lhs: f64, rhs: f64) -> f64 {
    up(lhs + rhs)
}

fn dot_enclosure(left: &[Enclosure], right: &[Enclosure]) -> Enclosure {
    assert_eq!(left.len(), right.len());
    let mut rounded_center = 0.0;
    let mut center_abs_sum = 0.0;
    let mut input_uncertainty = 0.0;
    for (lhs, rhs) in left.iter().zip(right) {
        let lhs_center = lhs.lo;
        let rhs_center = rhs.lo;
        let product = lhs_center * rhs_center;
        rounded_center += product;
        center_abs_sum = add_up(center_abs_sum, up(product.abs()));

        let lhs_width = lhs.width_upper();
        let rhs_width = rhs.width_upper();
        let lhs_error = up(lhs_center.abs() * rhs_width);
        let rhs_error = up(rhs_center.abs() * lhs_width);
        let cross_error = up(lhs_width * rhs_width);
        input_uncertainty = add_up(
            input_uncertainty,
            add_up(add_up(lhs_error, rhs_error), cross_error),
        );
    }

    // The usual gamma_n bound covers the sequential length-n dot of the lower endpoints;
    // input_uncertainty carries the interval widths from rounded component differences.
    let unit_roundoff = f64::EPSILON / 2.0;
    let n = left.len() as f64;
    let gamma_n = up((n * unit_roundoff) / (1.0 - n * unit_roundoff));
    let dot_rounding = up(gamma_n * center_abs_sum);
    let radius = add_up(input_uncertainty, dot_rounding);
    Enclosure {
        lo: down(rounded_center - radius),
        hi: up(rounded_center + radius),
    }
}

fn exact_beta_enclosure(
    old_gradient: &[f64],
    new_gradient: &[f64],
    old_direction: &[f64],
    eta: f64,
) -> Enclosure {
    let y = new_gradient
        .iter()
        .zip(old_gradient)
        .map(|(&new, &old)| Enclosure::point(new).sub(Enclosure::point(old)))
        .collect::<Vec<_>>();
    let gradient = new_gradient
        .iter()
        .copied()
        .map(Enclosure::point)
        .collect::<Vec<_>>();
    let direction = old_direction
        .iter()
        .copied()
        .map(Enclosure::point)
        .collect::<Vec<_>>();
    let curvature = dot_enclosure(&direction, &y);
    assert!(curvature.lo > 0.0, "curvature enclosure must exclude zero");
    let yy = dot_enclosure(&y, &y);
    let yg = dot_enclosure(&y, &gradient);
    let dg = dot_enclosure(&direction, &gradient);
    let correction = Enclosure::point(2.0)
        .mul(yy.div(curvature).unwrap())
        .mul(dg);
    let beta_n = yg.sub(correction).div(curvature).unwrap();
    let direction_norm = dot_enclosure(&direction, &direction).sqrt().unwrap();
    let old_grad = old_gradient
        .iter()
        .copied()
        .map(Enclosure::point)
        .collect::<Vec<_>>();
    let gradient_norm = dot_enclosure(&old_grad, &old_grad).sqrt().unwrap();
    let eta_denominator = direction_norm.mul(Enclosure::point(eta).min(gradient_norm));
    let eta_k = Enclosure::point(-1.0).div(eta_denominator).unwrap();
    beta_n.max(eta_k)
}

fn theorem_tau(beta_hat: f64, beta_star: Enclosure, gradient: &[f64], direction: &[f64]) -> f64 {
    let e_beta = up((beta_hat - beta_star.lo)
        .abs()
        .max((beta_hat - beta_star.hi).abs()));
    let beta_abs_bound = add_up(beta_star.abs_upper(), e_beta);
    let mut sum_gd = 0.0;
    let mut component_sum = 0.0;
    for (&g, &d) in gradient.iter().zip(direction) {
        sum_gd = add_up(sum_gd, up(g.abs() * d.abs()));
        let component = up(g.abs() + up(beta_abs_bound * d.abs()));
        component_sum = add_up(component_sum, up(g.abs() * component));
    }
    let unit_roundoff = f64::EPSILON / 2.0;
    let gamma_2 = up((2.0 * unit_roundoff) / (1.0 - 2.0 * unit_roundoff));
    add_up(up(e_beta * sum_gd), up(gamma_2 * component_sum))
}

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
    let mut random_state = 0x278_2006_u64;
    for dimension in 2..=20 {
        let diagonal = (0..dimension)
            .map(|index| 1.0 + 9.0 * index as f64 / (dimension - 1) as f64)
            .collect::<Vec<_>>();
        let mut gradient = (0..dimension)
            .map(|_| {
                random_state = random_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let unit = (random_state >> 11) as f64 / (1_u64 << 53) as f64;
                2.0 * unit - 1.0
            })
            .collect::<Vec<_>>();
        let mut direction = gradient.iter().map(|value| -value).collect::<Vec<_>>();
        let mut y = vec![0.0; dimension];
        let mut next = vec![0.0; dimension];
        let mut ctx = ();
        let initial_norm = compensated_dot(&gradient, &gradient).sqrt();
        let gradient_intervals = gradient
            .iter()
            .copied()
            .map(Enclosure::point)
            .collect::<Vec<_>>();
        let initial_direction_intervals = direction
            .iter()
            .copied()
            .map(Enclosure::point)
            .collect::<Vec<_>>();
        let initial_descent = dot_enclosure(&gradient_intervals, &initial_direction_intervals);
        let initial_norm_sq = dot_enclosure(&gradient_intervals, &gradient_intervals);
        assert!(initial_descent.hi <= up(-0.875 * initial_norm_sq.lo));

        for iteration in 0..dimension {
            let gradient_norm = compensated_dot(&gradient, &gradient).sqrt();
            if gradient_norm <= 1e-9 * initial_norm {
                break;
            }
            let slope = compensated_dot(&gradient, &direction);
            let hessian_direction = direction
                .iter()
                .zip(&diagonal)
                .map(|(d, lambda)| lambda * d)
                .collect::<Vec<_>>();
            let curvature = compensated_dot(&direction, &hessian_direction);
            let alpha = -slope / curvature;
            let mut next_gradient = gradient.clone();
            for ((value, d), lambda) in next_gradient.iter_mut().zip(&direction).zip(&diagonal) {
                *value += alpha * lambda * d;
            }

            if compensated_dot(&next_gradient, &next_gradient).sqrt() <= 1e-9 * initial_norm {
                gradient = next_gradient;
                break;
            }

            let beta_hat = update_into(
                &mut ctx,
                &gradient,
                &next_gradient,
                &direction,
                &mut y,
                &mut next,
                0.01,
            )
            .unwrap_or_else(|reason| {
                panic!(
                    "dimension {dimension}, iteration {iteration}, ||g||2={gradient_norm}: {reason:?}"
                )
            });
            let beta_star = exact_beta_enclosure(&gradient, &next_gradient, &direction, 0.01);
            let tau = theorem_tau(beta_hat, beta_star, &next_gradient, &direction);
            let gradient_intervals = next_gradient
                .iter()
                .copied()
                .map(Enclosure::point)
                .collect::<Vec<_>>();
            let direction_intervals = next
                .iter()
                .copied()
                .map(Enclosure::point)
                .collect::<Vec<_>>();
            let descent = dot_enclosure(&gradient_intervals, &direction_intervals);
            let norm_sq = dot_enclosure(&gradient_intervals, &gradient_intervals);
            let rhs_upper = up(up(-0.875 * norm_sq.lo) + tau);
            assert!(
                descent.hi <= rhs_upper,
                "dimension {dimension}: g.d <= -(7/8)||g||^2 + tau failed: lhs={} rhs={} tau={} beta_hat={} beta*=[{}, {}]",
                descent.hi,
                rhs_upper,
                tau,
                beta_hat,
                beta_star.lo,
                beta_star.hi,
            );
            let compensated_descent = compensated_dot(&next_gradient, &next);
            let compensated_norm_sq = compensated_dot(&next_gradient, &next_gradient);
            let compensated_rhs = up(up(-0.875 * compensated_norm_sq) + tau);
            assert!(
                compensated_descent <= compensated_rhs,
                "dimension {dimension}: compensated g.d <= -(7/8)||g||^2 + tau failed: lhs={compensated_descent} rhs={compensated_rhs} tau={tau} beta_hat={beta_hat} beta*=[{}, {}]",
                beta_star.lo,
                beta_star.hi,
            );

            gradient = next_gradient;
            std::mem::swap(&mut direction, &mut next);
        }

        assert!(
            compensated_dot(&gradient, &gradient).sqrt() <= 1e-9 * initial_norm,
            "dimension {dimension} left relative residual {}",
            compensated_dot(&gradient, &gradient).sqrt() / initial_norm,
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
