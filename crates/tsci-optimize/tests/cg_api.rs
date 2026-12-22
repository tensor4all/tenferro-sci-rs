use std::cell::Cell;

use tsci_optimize::cg::{self, CgConfig, ConfigError, Termination};
use tsci_optimize::Vector;

#[test]
fn top_level_optimizer_dispatch_replays_the_scipy_quadratic() {
    let cfg = CgConfig::scipy_default(2);
    let objective = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
        g[0] = 3.0 * x[0] + x[1] - 1.0;
        g[1] = x[0] + 2.0 * x[1] + 2.0;
        0.5 * (3.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + 2.0 * x[1] * x[1]) - x[0] + 2.0 * x[1]
    };

    let report = tsci_optimize::minimize(objective, vec![2.0, -1.0], &cfg, &mut ());
    assert_eq!(report.termination, Termination::GradTol);
    assert_eq!(
        (
            report.iterations,
            report.evaluations,
            report.gradient_requests
        ),
        (3, 6, 6)
    );
    assert_eq!(
        (
            report.wolfe2_calls,
            report.extra_condition_checks,
            report.extra_condition_rejections
        ),
        (0, 3, 0)
    );
    assert!((report.x[0] - 0.8).abs() < 1e-12);
    assert!((report.x[1] + 1.4).abs() < 1e-12);
}

#[test]
fn numerical_driver_counts_every_actual_objective_call() {
    let calls = Cell::new(0usize);
    let report = cg::fmin_cg(
        |x: &[f64]| {
            calls.set(calls.get() + 1);
            (x[0] - 0.5).powi(2)
        },
        vec![2.5],
    );
    assert_eq!(report.termination, Termination::GradTol);
    assert!((report.x[0] - 0.5).abs() < 1e-5);
    assert_eq!(calls.get(), report.evaluations);
}

#[test]
fn configuration_validation_reports_each_invalid_parameter() {
    assert_eq!(
        CgConfig::new(f64::NAN, 1e-4, 0.4, 20),
        Err(ConfigError::NonFinite)
    );
    assert_eq!(
        CgConfig::new(-1.0, 1e-4, 0.4, 20),
        Err(ConfigError::NegativeGtol)
    );
    assert_eq!(
        CgConfig::new(1e-5, 0.4, 0.4, 20),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        CgConfig::new(1e-5, 1e-4, 0.4, 0),
        Err(ConfigError::ZeroMaxIter)
    );
}

#[test]
fn maxiter_takes_precedence_over_gradient_tolerance_on_last_step() {
    let cfg = CgConfig::new(0.0, 1e-4, 0.4, 1).unwrap();
    let report = cg::minimize(
        |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
            g[0] = x[0];
            0.5 * x[0] * x[0]
        },
        vec![1.0],
        &cfg,
        &mut (),
    );
    assert_eq!(report.iterations, 1);
    assert_eq!(report.termination, Termination::MaxIter);
}

#[test]
fn nonfinite_initial_point_stops_without_calling_the_objective() {
    let calls = Cell::new(0usize);
    let report = cg::minimize(
        |_: &mut (), _: &Vec<f64>, _: &mut Vec<f64>| {
            calls.set(calls.get() + 1);
            0.0
        },
        vec![f64::NAN],
        &CgConfig::scipy_default(1),
        &mut (),
    );
    assert_eq!(report.termination, Termination::NonFiniteValue);
    assert_eq!(calls.get(), 0);
    assert_eq!(report.evaluations, 0);
}

#[derive(Clone, Debug)]
struct OverflowAxpy(Vec<f64>);

impl Vector for OverflowAxpy {
    type Ctx = ();

    fn axpy(&mut self, _ctx: &mut (), a: f64, x: &Self) {
        if a >= 1.0 {
            self.0.fill(f64::INFINITY);
        } else {
            for (y, x) in self.0.iter_mut().zip(&x.0) {
                *y += a * x;
            }
        }
    }

    fn scale(&mut self, _ctx: &mut (), a: f64) {
        for value in &mut self.0 {
            *value *= a;
        }
    }

    fn dot(&self, _ctx: &mut (), other: &Self) -> f64 {
        self.0.iter().zip(&other.0).map(|(a, b)| a * b).sum()
    }

    fn norm(&self, _ctx: &mut ()) -> f64 {
        self.0.iter().map(|value| value * value).sum::<f64>().sqrt()
    }

    fn norm_inf(&self, _ctx: &mut ()) -> f64 {
        self.0.iter().map(|value| value.abs()).fold(0.0, f64::max)
    }

    fn norm_l1(&self, _ctx: &mut ()) -> f64 {
        self.0.iter().map(|value| value.abs()).sum()
    }

    fn dim(&self) -> usize {
        self.0.len()
    }
}

#[test]
fn nonfinite_trial_coordinate_terminates_instead_of_waiting_for_a_tell() {
    let report = cg::minimize(
        |_: &mut (), _x: &OverflowAxpy, grad: &mut OverflowAxpy| {
            grad.0[0] = 1.0;
            0.5
        },
        OverflowAxpy(vec![2.0]),
        &CgConfig::scipy_default(1),
        &mut (),
    );
    assert_eq!(report.termination, Termination::NonFiniteValue);
    assert_eq!(report.evaluations, 1);
    assert_eq!(report.iterations, 0);
}
