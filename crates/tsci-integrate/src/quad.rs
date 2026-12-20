//! `quad`: the QUADPACK adaptive integrators QAGS, QAGI and QAGP behind SciPy's `quad` selection
//! logic (`scipy/integrate/_quadpack_py.py`, SciPy v1.16.3, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`). The routines themselves are in `quadpack.rs`.

use crate::quadpack;
use crate::QuadratureError;

/// An integrand that evaluates a whole batch of nodes at once.
///
/// [`quad`] and [`fixed_quad`](crate::fixed_quad) hand over the nodes of one rule application as a
/// slice, so the caller can evaluate them as one vectorized call (for example one tensor
/// operation). Any `FnMut(&[f64], &mut [f64])` is an `Integrand`; [`pointwise`] adapts a scalar
/// function. `out` has the same length as `x`.
///
/// ```
/// use tsci_integrate::{fixed_quad, Integrand};
///
/// struct Square;
/// impl Integrand for Square {
///     fn eval(&mut self, x: &[f64], out: &mut [f64]) {
///         for (o, v) in out.iter_mut().zip(x) {
///             *o = v * v;
///         }
///     }
/// }
/// let v = fixed_quad(&mut Square, 0.0, 3.0, 3).unwrap();
/// assert!((v - 9.0).abs() < 1e-14);
/// ```
pub trait Integrand {
    /// Fill `out[i] = f(x[i])` for every node.
    fn eval(&mut self, x: &[f64], out: &mut [f64]);
}

impl<F: FnMut(&[f64], &mut [f64])> Integrand for F {
    fn eval(&mut self, x: &[f64], out: &mut [f64]) {
        self(x, out)
    }
}

/// Adapt a scalar function `f64 -> f64` to the batch [`Integrand`] interface.
///
/// ```
/// use tsci_integrate::{pointwise, Integrand};
///
/// let mut f = pointwise(|x| 2.0 * x);
/// let mut out = [0.0; 2];
/// f.eval(&[1.0, 3.0], &mut out);
/// assert_eq!(out, [2.0, 6.0]);
/// ```
pub fn pointwise<F: FnMut(f64) -> f64>(mut f: F) -> impl Integrand {
    move |x: &[f64], out: &mut [f64]| {
        for (o, &xi) in out.iter_mut().zip(x) {
            *o = f(xi);
        }
    }
}

/// QUADPACK's error flag `ier`, with SciPy's meanings.
///
/// [`quad`] returns the flag in [`QuadResult::ier`]; SciPy turns the nonzero values 1 to 5 into an
/// `IntegrationWarning`, and 6 into a `ValueError` (here a [`QuadratureError`] raised before any
/// evaluation). Code 7 is raised by the weighted routines, which this crate does not provide yet.
///
/// ```
/// use tsci_integrate::QuadIer;
///
/// assert_eq!(QuadIer::Divergent.code(), 5);
/// assert_eq!(QuadIer::from_code(1), Some(QuadIer::MaxSubdivisions));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuadIer {
    /// 0: normal and reliable termination; the requested accuracy is assumed to be achieved.
    Success,
    /// 1: the maximum number of subdivisions (`limit`) was reached.
    MaxSubdivisions,
    /// 2: roundoff error was detected that prevents the requested tolerance from being achieved;
    /// the error may be underestimated.
    Roundoff,
    /// 3: extremely bad integrand behavior at some points of the integration interval.
    BadIntegrand,
    /// 4: the algorithm does not converge; roundoff error in the extrapolation table.
    NoConvergence,
    /// 5: the integral is probably divergent, or slowly convergent.
    Divergent,
    /// 6: the input is invalid.
    InvalidInput,
    /// 7: abnormal termination of the routine (weighted routines only).
    Abnormal,
}

/// Options of [`quad`]; the defaults are SciPy's (`epsabs = epsrel = 1.49e-8`, `limit = 50`).
///
/// ```
/// use tsci_integrate::QuadOptions;
///
/// let o = QuadOptions { epsrel: 1e-10, ..QuadOptions::default() };
/// assert_eq!(o.limit, 50);
/// assert!(o.points.is_empty());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct QuadOptions {
    /// Absolute tolerance.
    pub epsabs: f64,
    /// Relative tolerance.
    pub epsrel: f64,
    /// Maximum number of subintervals.
    pub limit: usize,
    /// Break points (singularities, discontinuities) inside `(a, b)`; empty selects QAGS or QAGI,
    /// non-empty selects QAGP. Points outside `(a, b)` are dropped and duplicates merged, as
    /// SciPy does (a non-empty list that is dropped entirely still runs QAGP).
    pub points: Vec<f64>,
}

/// Result of [`quad`]: SciPy's `(value, abserr)` and the `full_output` dictionary.
///
/// ```
/// use tsci_integrate::{pointwise, quad, QuadOptions};
///
/// let r = quad(&mut pointwise(|x| x), 0.0, 2.0, &QuadOptions::default()).unwrap();
/// assert_eq!(r.last, 1);
/// assert_eq!(r.alist, [0.0]);
/// assert_eq!(r.blist, [2.0]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct QuadResult {
    /// The integral (negated if `a > b`).
    pub value: f64,
    /// Estimate of the absolute error.
    pub abserr: f64,
    /// Number of integrand evaluations.
    pub neval: usize,
    /// Number of subintervals produced.
    pub last: usize,
    /// QUADPACK's status code.
    pub ier: QuadIer,
    /// Left end points of the `last` subintervals.
    pub alist: Vec<f64>,
    /// Right end points of the `last` subintervals.
    pub blist: Vec<f64>,
    /// Integral estimates on the subintervals.
    pub rlist: Vec<f64>,
    /// Error estimates on the subintervals.
    pub elist: Vec<f64>,
    /// QUADPACK's `iord`: pointers to the error estimates in decreasing order (the first `last`
    /// entries; only the first `k` are meaningful, `k = last` if `last <= limit / 2 + 2` and
    /// `limit + 1 - last` otherwise).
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

/// Adaptive quadrature of `f` over `(a, b)`: QUADPACK QAGS (finite interval), QAGI (an infinite limit)
/// or QAGP (`options.points` non-empty), as `scipy.integrate.quad` selects them.
///
/// The integrand receives the nodes of one rule application as a single batch: 21 for QAGS and
/// QAGP, 15 for QAGI (30 when both limits are infinite).
///
/// # Errors
///
/// Returns [`QuadratureError`] for invalid arguments: `limit == 0`, `epsabs <= 0` with
/// `epsrel < max(50 * epsilon, 5e-29)`, NaN limits or break points, both limits the same infinity,
/// break points with an infinite limit, or `limit <= number of break points inside (a, b)`.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{pointwise, quad, QuadIer, QuadOptions};
///
/// let r = quad(&mut pointwise(|x| x.sin()), 0.0, std::f64::consts::PI, &QuadOptions::default()).unwrap();
/// assert!((r.value - 2.0).abs() < 1e-12);
/// assert_eq!(r.ier, QuadIer::Success);
/// assert_eq!(r.neval, 21);
/// ```
pub fn quad<F: Integrand + ?Sized>(
    f: &mut F,
    a: f64,
    b: f64,
    options: &QuadOptions,
) -> Result<QuadResult, QuadratureError> {
    let points = (!options.points.is_empty()).then_some(options.points.as_slice());
    quad_with_points(
        f,
        a,
        b,
        options.epsabs,
        options.epsrel,
        options.limit,
        points,
    )
}

/// [`quad`] with SciPy's `points` argument as given: `None` selects QAGS or QAGI, `Some` selects
/// QAGP even when the list is empty (SciPy's `points=[]`). `nquad` passes the break points it has
/// clipped to the level's range this way.
pub(crate) fn quad_with_points<F: Integrand + ?Sized>(
    f: &mut F,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
    points: Option<&[f64]>,
) -> Result<QuadResult, QuadratureError> {
    if limit < 1 {
        return Err(QuadratureError::InvalidLimit { limit });
    }
    if epsabs <= 0.0 && epsrel < f64::max(50.0 * f64::EPSILON, 5e-29) {
        return Err(QuadratureError::InvalidTolerance { epsabs, epsrel });
    }
    if a.is_nan() || b.is_nan() {
        return Err(QuadratureError::InvalidLimits { a, b });
    }
    if points.is_some_and(|p| p.iter().any(|p| p.is_nan())) {
        return Err(QuadratureError::NanPoint);
    }
    // SciPy: flip, a, b = b < a, min(a, b), max(a, b)
    let flip = b < a;
    let (lo, hi) = if flip { (b, a) } else { (a, b) };
    let (finite_lo, finite_hi) = (lo != f64::NEG_INFINITY, hi != f64::INFINITY);
    if (!finite_lo && !finite_hi && lo == hi)
        || (finite_lo && !lo.is_finite())
        || (finite_hi && !hi.is_finite())
    {
        return Err(QuadratureError::InvalidLimits { a, b });
    }
    let raw = if !finite_lo || !finite_hi {
        if points.is_some() {
            return Err(QuadratureError::PointsWithInfiniteLimit);
        }
        match (finite_lo, finite_hi) {
            (true, false) => quadpack::qagie(f, lo, 1, epsabs, epsrel, limit),
            (false, true) => quadpack::qagie(f, hi, -1, epsabs, epsrel, limit),
            _ => quadpack::qagie(f, 0.0, 2, epsabs, epsrel, limit),
        }
    } else if let Some(points) = points {
        // np.unique, then keep lo < p < hi.
        let mut inner: Vec<f64> = points
            .iter()
            .copied()
            .filter(|&p| lo < p && p < hi)
            .collect();
        inner.sort_by(f64::total_cmp);
        inner.dedup();
        if limit <= inner.len() {
            return Err(QuadratureError::TooManyPoints {
                points: inner.len(),
                limit,
            });
        }
        quadpack::qagpe(f, lo, hi, &inner, epsabs, epsrel, limit)
    } else {
        quadpack::qagse(f, lo, hi, epsabs, epsrel, limit)
    };
    let last = raw.last;
    let mut alist = raw.alist;
    let mut blist = raw.blist;
    let mut rlist = raw.rlist;
    let mut elist = raw.elist;
    let mut iord = raw.iord;
    alist.truncate(last);
    blist.truncate(last);
    rlist.truncate(last);
    elist.truncate(last);
    iord.truncate(last);
    Ok(QuadResult {
        value: if flip { -raw.result } else { raw.result },
        abserr: raw.abserr,
        neval: raw.neval,
        last,
        ier: QuadIer::from_code(raw.ier).unwrap_or(QuadIer::Abnormal),
        alist,
        blist,
        rlist,
        elist,
        iord,
    })
}
