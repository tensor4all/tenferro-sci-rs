//! Finite-difference derivatives and analytic-gradient checks.
//!
//! The API follows SciPy 1.16.3's `approx_fprime`, `approx_derivative`, and `check_grad` step
//! conventions. It supports scalar and vector objectives, signed absolute and relative steps,
//! bounded two- and three-point differences, and complex-step differences for complex-aware
//! callbacks. [`Jacobian`] stores its values column-major (`row + column * rows`), matching
//! `colmat` and the dense layout used by optimizer callbacks.
//!
//! Finite-difference calls evaluate the objective once at the base point, then once or twice per
//! input coordinate according to the selected method. The replay tests compare both call order
//! and values against recorded SciPy 1.16.3 runs.
//!
//! # Examples
//!
//! ```
//! use tsci_optimize::finite_diff::{approx_derivative, Bounds, DiffOptions, DifferenceMethod};
//!
//! let bounds = Bounds::new(vec![0.0], vec![1.0])?;
//! let jac = approx_derivative(
//!     &[0.0],
//!     |x: &[f64]| x[0] * x[0],
//!     &DiffOptions::new(DifferenceMethod::ThreePoint).with_bounds(&bounds),
//! )?;
//! assert!(jac.get(0, 0).unwrap().abs() < 1e-6);
//! # Ok::<(), tsci_optimize::finite_diff::FiniteDifferenceError>(())
//! ```

mod check_grad;
mod config;
mod derivative;

pub use check_grad::{check_grad, CheckGradDirection};
pub use config::{
    Bounds, DiffOptions, DifferenceMethod, FiniteDifferenceError, FunctionValue, InputScalar,
    Jacobian, StepSize,
};
pub(crate) use derivative::approx_derivative_with_f0;
pub use derivative::{approx_derivative, approx_fprime};
