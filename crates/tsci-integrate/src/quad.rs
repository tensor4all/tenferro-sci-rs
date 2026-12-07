//! Types and entry point of `quad`.

use crate::QuadratureError;

/// Batch integrand.
pub trait Integrand {
    /// Fill `out[i] = f(x[i])`.
    fn eval(&mut self, x: &[f64], out: &mut [f64]);
}

impl<F: FnMut(&[f64], &mut [f64])> Integrand for F {
    fn eval(&mut self, x: &[f64], out: &mut [f64]) {
        self(x, out)
    }
}

/// Adapter from `f64 -> f64` to [`Integrand`].
pub fn pointwise<F: FnMut(f64) -> f64>(mut f: F) -> impl Integrand {
    move |x: &[f64], out: &mut [f64]| {
        for (o, &xi) in out.iter_mut().zip(x) {
            *o = f(xi);
        }
    }
}

/// QUADPACK `ier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuadIer {
    /// 0
    Success,
    /// 1
    MaxSubdivisions,
    /// 2
    Roundoff,
    /// 3
    BadIntegrand,
    /// 4
    NoConvergence,
    /// 5
    Divergent,
    /// 6
    InvalidInput,
    /// 7
    Abnormal,
}

/// Options of [`quad`].
#[derive(Clone, Debug, PartialEq)]
pub struct QuadOptions {
    /// Absolute tolerance.
    pub epsabs: f64,
    /// Relative tolerance.
    pub epsrel: f64,
    /// Maximum number of subintervals.
    pub limit: usize,
    /// Break points.
    pub points: Vec<f64>,
}

/// Result of [`quad`].
#[derive(Clone, Debug, PartialEq)]
pub struct QuadResult {
    /// Integral.
    pub value: f64,
    /// Error estimate.
    pub abserr: f64,
    /// Number of evaluations.
    pub neval: usize,
    /// Number of subintervals.
    pub last: usize,
    /// Status.
    pub ier: QuadIer,
    /// Left end points of the first `last` subintervals.
    pub alist: Vec<f64>,
    /// Right end points of the first `last` subintervals.
    pub blist: Vec<f64>,
    /// Integral estimates on the subintervals.
    pub rlist: Vec<f64>,
    /// Error estimates on the subintervals.
    pub elist: Vec<f64>,
    /// Pointers to the error estimates in decreasing order (first `last` entries of QUADPACK's `iord`).
    pub iord: Vec<usize>,
}

impl Default for QuadOptions {
    fn default() -> Self {
        Self {
            epsabs: 1.49e-8,
            epsrel: 1.49e-8,
            limit: 50,
            points: Vec::new(),
        }
    }
}

impl QuadIer {
    /// QUADPACK's integer code.
    pub fn code(self) -> i32 {
        match self {
            QuadIer::Success => 0,
            QuadIer::MaxSubdivisions => 1,
            QuadIer::Roundoff => 2,
            QuadIer::BadIntegrand => 3,
            QuadIer::NoConvergence => 4,
            QuadIer::Divergent => 5,
            QuadIer::InvalidInput => 6,
            QuadIer::Abnormal => 7,
        }
    }

    /// Inverse of [`QuadIer::code`].
    pub fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => QuadIer::Success,
            1 => QuadIer::MaxSubdivisions,
            2 => QuadIer::Roundoff,
            3 => QuadIer::BadIntegrand,
            4 => QuadIer::NoConvergence,
            5 => QuadIer::Divergent,
            6 => QuadIer::InvalidInput,
            7 => QuadIer::Abnormal,
            _ => return None,
        })
    }
}

/// Adaptive quadrature (not implemented yet).
///
/// # Errors
///
/// Returns [`QuadratureError`] for invalid arguments.
pub fn quad<F: Integrand + ?Sized>(
    _f: &mut F,
    _a: f64,
    _b: f64,
    _options: &QuadOptions,
) -> Result<QuadResult, QuadratureError> {
    Err(QuadratureError::NotImplemented)
}
