//! Pure Rust adaptive and fixed-order quadrature: `quad` (QUADPACK QAGS, QAGI, QAGP),
//! `fixed_quad` and `newton_cotes`.
//!
//! The crate has no tenferro dependency and no native build dependency.

mod error;
mod fixed;
mod newton_cotes;
mod quad;

pub use error::QuadratureError;
pub use fixed::{fixed_quad, MAX_GAUSS_ORDER};
pub use newton_cotes::{newton_cotes, NewtonCotes, NewtonCotesNodes};
pub use quad::{pointwise, quad, Integrand, QuadIer, QuadOptions, QuadResult};
