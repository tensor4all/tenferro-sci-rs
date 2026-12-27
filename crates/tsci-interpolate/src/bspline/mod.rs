//! B-splines: `BSpline` evaluation, calculus and design matrices, `make_interp_spline`, `make_lsq_spline` and
//! `make_smoothing_spline`.
//!
//! Translated from SciPy 1.16.3, commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`, BSD-3-Clause (the license text ships
//! with the crate as `LICENSE-BSD-3-Clause-scipy`):
//!
//! - `scipy/interpolate/_bsplines.py`: `BSpline` (`__init__`, `basis_element`, `design_matrix`, `__call__`, `derivative`,
//!   `antiderivative`, `integrate`), `make_interp_spline`, `_not_a_knot`, `_augknt`, `_periodic_knots`,
//!   `_make_periodic_spline`, `_make_interp_per_full_matr`, `_woodbury_algorithm`, `_handle_lhs_derivatives`;
//! - `scipy/interpolate/_bsplines.py` also: `make_lsq_spline`, `_lsq_solve_qr`, `make_smoothing_spline`,
//!   `_compute_optimal_gcv_parameter`, `_coeff_of_divided_diff` (in `lsq.rs` and `smoothing.rs`, which name their own sources);
//! - `scipy/interpolate/src/__fitpack.cc`: `_deBoor_D`, `_find_interval`, `_evaluate_spline`, `_coloc_matrix`, `data_matrix`,
//!   `norm_eq_lsq`;
//! - `scipy/interpolate/_fitpack_impl.py`: `splder`, `splantider`.
//!
//! The translation differs from SciPy in these ways (each is also in the crate-level list of deliberate differences):
//!
//! - every linear solve goes through colmat (banded LU for the collocation system and the Woodbury base, dense LU for the
//!   small corrections and the short periodic case) instead of LAPACK, and a zero pivot is an error;
//! - the interval search is a binary search over the interior knots, which finds the same interval as SciPy's linear walk
//!   from the previous query;
//! - there is no `axis` argument and no `check_finite` switch (finiteness is always checked), and inputs are flattened
//!   `[sample, batch...]` row-major slices;
//! - SciPy's undefined behaviours (derivative orders above `k + 1` in the compiled evaluation, a last abscissa beyond
//!   the base interval, collocation rows outside the band) are errors or zeros as documented on the functions.

mod design;
mod error;
mod interp;
pub(crate) mod kernel;
mod lsq;
mod periodic;
mod smoothing;
mod spline;

pub use design::DesignMatrix;
pub use error::BSplineError;
pub use interp::{make_interp_spline, InterpBc, SplineEnd};
pub use lsq::{make_lsq_spline, LsqMethod};
pub use smoothing::{make_smoothing_spline, smoothing_spline_gcv_lambda};
pub use spline::BSpline;
