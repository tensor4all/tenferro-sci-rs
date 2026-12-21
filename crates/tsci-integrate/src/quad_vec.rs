//! Adaptive quadrature of vector-valued integrands (`quad_vec`).
//!
//! Ported from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/integrate/_quad_vec.py` (`quad_vec`, `_subdivide_interval`, `_quadrature_gk`,
//! `_quadrature_gk21`, `_quadrature_gk15`, `_quadrature_trapezoid`, `SemiInfiniteFunc`,
//! `DoubleInfiniteFunc`).
//! Upstream license: `LICENSE-BSD-3-Clause-scipy`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::error::{QuadratureError, TellError};

const PARALLEL_COUNT: usize = 128;
const MIN_INTERVALS: usize = 2;

// 21-point Gauss-Kronrod nodes and weights (SciPy `_quad_vec.py::_quadrature_gk21`).
#[allow(clippy::excessive_precision)]
const GK21_X: [f64; 21] = [
    0.995657163025808080735527280689003,
    0.973906528517171720077964012084452,
    0.930157491355708226001207180059508,
    0.865063366688984510732096688423493,
    0.780817726586416897063717578345042,
    0.679409568299024406234327365114874,
    0.562757134668604683339000099272694,
    0.433395394129247190799265943165784,
    0.294392862701460198131126603103866,
    0.148874338981631210884826001129720,
    0.0,
    -0.148874338981631210884826001129720,
    -0.294392862701460198131126603103866,
    -0.433395394129247190799265943165784,
    -0.562757134668604683339000099272694,
    -0.679409568299024406234327365114874,
    -0.780817726586416897063717578345042,
    -0.865063366688984510732096688423493,
    -0.930157491355708226001207180059508,
    -0.973906528517171720077964012084452,
    -0.995657163025808080735527280689003,
];

#[allow(clippy::excessive_precision)]
const GK21_W: [f64; 10] = [
    0.066671344308688137593568809893332,
    0.149451349150580593145776339657697,
    0.219086362515982043995534934228163,
    0.269266719309996355091226921569469,
    0.295524224714752870173892994651338,
    0.295524224714752870173892994651338,
    0.269266719309996355091226921569469,
    0.219086362515982043995534934228163,
    0.149451349150580593145776339657697,
    0.066671344308688137593568809893332,
];

#[allow(clippy::excessive_precision)]
const GK21_V: [f64; 21] = [
    0.011694638867371874278064396062192,
    0.032558162307964727478818972459390,
    0.054755896574351996031381300244580,
    0.075039674810919952767043140916190,
    0.093125454583697605535065465083366,
    0.109387158802297641899210590325805,
    0.123491976262065851077958109831074,
    0.134709217311473325928054001771707,
    0.142775938577060080797094273138717,
    0.147739104901338491374841515972068,
    0.149445554002916905664936468389821,
    0.147739104901338491374841515972068,
    0.142775938577060080797094273138717,
    0.134709217311473325928054001771707,
    0.123491976262065851077958109831074,
    0.109387158802297641899210590325805,
    0.093125454583697605535065465083366,
    0.075039674810919952767043140916190,
    0.054755896574351996031381300244580,
    0.032558162307964727478818972459390,
    0.011694638867371874278064396062192,
];

// 15-point Gauss-Kronrod nodes and weights (SciPy `_quad_vec.py::_quadrature_gk15`).
#[allow(clippy::excessive_precision)]
const GK15_X: [f64; 15] = [
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144838258730,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
    0.000000000000000000000000000000000,
    -0.207784955007898467600689403773245,
    -0.405845151377397166906606412076961,
    -0.586087235467691130294144838258730,
    -0.741531185599394439863864773280788,
    -0.864864423359769072789712788640926,
    -0.949107912342758524526189684047851,
    -0.991455371120812639206854697526329,
];

#[allow(clippy::excessive_precision)]
const GK15_W: [f64; 7] = [
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
    0.381830050505118944950369775488975,
    0.279705391489276667901467771423780,
    0.129484966168869693270611432679082,
];

#[allow(clippy::excessive_precision)]
const GK15_V: [f64; 15] = [
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
    0.204432940075298892414161999234649,
    0.190350578064785409913256402421014,
    0.169004726639267902826583426598550,
    0.140653259715525918745189590510238,
    0.104790010322250183839876322541518,
    0.063092092629978553290700663189204,
    0.022935322010529224963732008058970,
];

/// Vector norm used by [`QuadVecState`] for error estimation.
///
/// Matches SciPy's `norm` parameter (`"2"` and `"max"`).
///
/// # Examples
///
/// ```
/// use tsci_integrate::{QuadVecNorm, QuadVecOptions};
///
/// let opts = QuadVecOptions {
///     norm: QuadVecNorm::Max,
///     ..QuadVecOptions::default()
/// };
/// assert_eq!(opts.norm, QuadVecNorm::Max);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadVecNorm {
    /// Euclidean 2-norm (`norm="2"` in SciPy).
    Two,
    /// Infinity / maximum absolute value norm (`norm="max"` in SciPy).
    Max,
}

/// Quadrature rule applied to each subinterval by [`QuadVecState`].
///
/// Matches SciPy's `quadrature` parameter (`"gk21"`, `"gk15"`, `"trapezoid"`).
///
/// # Examples
///
/// ```
/// use tsci_integrate::{QuadVecOptions, QuadVecQuadrature};
///
/// let opts = QuadVecOptions {
///     quadrature: Some(QuadVecQuadrature::Gk15),
///     ..QuadVecOptions::default()
/// };
/// assert_eq!(opts.quadrature, Some(QuadVecQuadrature::Gk15));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadVecQuadrature {
    /// 21-point Gauss-Kronrod rule (SciPy default for finite intervals).
    Gk21,
    /// 15-point Gauss-Kronrod rule (SciPy default for infinite intervals).
    Gk15,
    /// 3-point composite trapezoid rule with midpoint reuse on subdivision.
    Trapezoid,
}

/// Termination status of [`QuadVecState`], matching SciPy's `info.status`.
///
/// # Examples
///
/// ```
/// use tsci_integrate::QuadVecStatus;
///
/// assert_eq!(QuadVecStatus::Converged.code(), 0);
/// assert_eq!(QuadVecStatus::NotConverged.code(), 1);
/// assert_eq!(QuadVecStatus::RoundingError.code(), 2);
/// assert_eq!(QuadVecStatus::NonFinite.code(), 3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadVecStatus {
    /// `0`: Target precision reached.
    Converged,
    /// `1`: Target precision not reached (subinterval limit reached).
    NotConverged,
    /// `2`: Target precision could not be reached due to rounding error.
    RoundingError,
    /// `3`: Non-finite values (`NaN` or `inf`) encountered.
    NonFinite,
}

impl QuadVecStatus {
    /// SciPy integer status code (`0`, `1`, `2`, or `3`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::QuadVecStatus;
    ///
    /// assert_eq!(QuadVecStatus::Converged.code(), 0);
    /// ```
    pub const fn code(self) -> i32 {
        match self {
            Self::Converged => 0,
            Self::NotConverged => 1,
            Self::RoundingError => 2,
            Self::NonFinite => 3,
        }
    }
}

/// Options for [`QuadVecState`], defaulting to SciPy 1.16.3 `quad_vec` defaults.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{QuadVecNorm, QuadVecOptions};
///
/// let opts = QuadVecOptions::default();
/// assert_eq!(opts.epsabs, 1e-200);
/// assert_eq!(opts.epsrel, 1e-8);
/// assert_eq!(opts.norm, QuadVecNorm::Two);
/// assert_eq!(opts.limit, 10_000);
/// assert!(opts.points.is_empty());
/// assert_eq!(opts.quadrature, None);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct QuadVecOptions {
    /// Absolute error tolerance (default `1e-200`).
    pub epsabs: f64,
    /// Relative error tolerance (default `1e-8`).
    pub epsrel: f64,
    /// Vector norm used for error estimation (default [`QuadVecNorm::Two`]).
    pub norm: QuadVecNorm,
    /// Upper bound on the number of subintervals (default `10_000`).
    pub limit: usize,
    /// Additional interior breakpoints to split the initial integration domain.
    pub points: Vec<f64>,
    /// Quadrature rule per subinterval (`None` picks `Gk21` for finite intervals
    /// and `Gk15` for semi-infinite or doubly infinite intervals).
    pub quadrature: Option<QuadVecQuadrature>,
}

impl Default for QuadVecOptions {
    fn default() -> Self {
        Self {
            epsabs: 1e-200,
            epsrel: 1e-8,
            norm: QuadVecNorm::Two,
            limit: 10_000,
            points: Vec::new(),
            quadrature: None,
        }
    }
}

/// Terminal integral estimate, error estimate, and per-interval diagnostics returned
/// by [`QuadVecState::report`].
///
/// Mirrors SciPy's `(res, err, info)` with `full_output=True`. For infinite integration
/// bounds, `intervals`, `integrals`, and `errors` are reported in the transformed
/// coordinate `t` (`(0, 1)` for semi-infinite, `(-1, 1)` for doubly infinite), matching
/// SciPy 1.16.3.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{QuadVecOptions, QuadVecState, QuadVecStatus};
///
/// let mut state = QuadVecState::new(0.0, 1.0, 2, &QuadVecOptions::default())?;
/// while let Some((nodes, width)) = state.ask() {
///     let mut values = Vec::with_capacity(nodes.len() * width);
///     for &x in nodes {
///         values.push(x);
///         values.push(x * x);
///     }
///     state.tell(&values)?;
/// }
/// let report = state.report().expect("terminated");
/// assert!(report.success);
/// assert_eq!(report.status, QuadVecStatus::Converged);
/// assert!((report.integral[0] - 0.5).abs() < 1e-12);
/// assert!((report.integral[1] - 1.0 / 3.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct QuadVecReport {
    /// Estimated vector-valued integral (length equals `width`).
    pub integral: Vec<f64>,
    /// Global error estimate (`global_error + rounding_error`) in the chosen norm.
    pub error: f64,
    /// `true` iff `status == QuadVecStatus::Converged`.
    pub success: bool,
    /// Termination status.
    pub status: QuadVecStatus,
    /// Number of evaluations of the (possibly transformed) integrand.
    pub neval: usize,
    /// Active subinterval endpoints `[a, b]` (in transformed coordinates for infinite ranges).
    pub intervals: Vec<[f64; 2]>,
    /// Integral estimate on each active subinterval (matching `intervals` order).
    pub integrals: Vec<Vec<f64>>,
    /// Error estimate on each active subinterval (matching `intervals` order).
    pub errors: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
enum DomainTransform {
    Finite,
    SemiInfinite { start: f64, sgn: f64, tmin: f64 },
    DoubleInfinite { tmin: f64 },
}

impl DomainTransform {
    #[inline]
    fn get_t(self, x: f64) -> f64 {
        match self {
            Self::Finite => x,
            Self::SemiInfinite { start, sgn, .. } => {
                let z = sgn * (x - start) + 1.0;
                if z == 0.0 {
                    f64::INFINITY
                } else {
                    1.0 / z
                }
            }
            Self::DoubleInfinite { .. } => {
                let s = if x < 0.0 { -1.0 } else { 1.0 };
                s / (x.abs() + 1.0)
            }
        }
    }

    #[inline]
    fn map_t_to_x(self, t: f64) -> Option<(f64, f64)> {
        match self {
            Self::Finite => Some((t, 1.0)),
            Self::SemiInfinite { start, sgn, tmin } => {
                if t < tmin {
                    None
                } else {
                    let x = start + sgn * (1.0 - t) / t;
                    Some((x, sgn))
                }
            }
            Self::DoubleInfinite { tmin } => {
                if t.abs() < tmin {
                    None
                } else {
                    let x = (1.0 - t.abs()) / t;
                    Some((x, 1.0))
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum EvalSite {
    Zero,
    User { node_idx: usize, t: f64, sgn: f64 },
}

#[derive(Clone, Debug)]
struct RuleEvalPlan {
    a: f64,
    b: f64,
    sites: Vec<EvalSite>,
}

#[derive(Clone, Debug)]
struct SubdivideTaskPlan {
    old_err: f64,
    old_int: Vec<f64>,
    left: RuleEvalPlan,
    right: RuleEvalPlan,
    dneval: usize,
}

#[derive(Clone, Debug)]
enum PendingRound {
    Initial {
        plans: Vec<RuleEvalPlan>,
        dneval_per_plan: usize,
    },
    Subdivide {
        tasks: Vec<SubdivideTaskPlan>,
    },
}

#[derive(Clone, Debug)]
struct HeapEntry {
    err: f64,
    a: f64,
    b: f64,
    integral: Vec<f64>,
}

#[inline]
fn norm_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap on `err`; on ties, smaller `a` pops first, then smaller `b`.
        // Matches Python heapq min-heap on `(-err, a, b)`.
        norm_zero(self.err)
            .total_cmp(&norm_zero(other.err))
            .then_with(|| norm_zero(other.a).total_cmp(&norm_zero(self.a)))
            .then_with(|| norm_zero(other.b).total_cmp(&norm_zero(self.b)))
    }
}

/// Ask/tell state machine for adaptive quadrature of vector-valued integrands.
///
/// Implements the global adaptive subdivision algorithm of SciPy 1.16.3's
/// `scipy.integrate.quad_vec`. Each round of [`ask`](Self::ask) returns a slice of
/// abscissae in user coordinates together with the fixed vector `width`; the caller
/// evaluates the integrand at every node and passes the node-major flat buffer
/// (`values[i * width .. (i + 1) * width] = f(nodes[i])`) to [`tell`](Self::tell).
/// When [`ask`](Self::ask) returns `None`, call [`report`](Self::report) to retrieve
/// the terminal integral, error estimate, and per-interval diagnostics.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{QuadVecOptions, QuadVecState, QuadVecStatus};
///
/// let mut state = QuadVecState::new(0.0, f64::INFINITY, 2, &QuadVecOptions::default())?;
/// while let Some((nodes, width)) = state.ask() {
///     let mut values = Vec::with_capacity(nodes.len() * width);
///     for &x in nodes {
///         let e = (-x).exp();
///         values.push(e);
///         values.push(x * e);
///     }
///     state.tell(&values)?;
/// }
/// let report = state.report().expect("terminated");
/// assert_eq!(report.status, QuadVecStatus::Converged);
/// assert!((report.integral[0] - 1.0).abs() < 1e-9);
/// assert!((report.integral[1] - 1.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct QuadVecState {
    width: usize,
    epsabs: f64,
    epsrel: f64,
    norm: QuadVecNorm,
    limit: usize,
    rule: QuadVecQuadrature,
    transform: DomainTransform,
    result_sign: f64,

    global_integral: Vec<f64>,
    global_error: f64,
    rounding_error: f64,
    neval: usize,
    intervals: BinaryHeap<HeapEntry>,

    pending_nodes: Vec<f64>,
    pending_round: Option<PendingRound>,
    status: Option<QuadVecStatus>,
}

impl QuadVecState {
    /// Creates a new `quad_vec` ask/tell state for integrating a `width`-component
    /// real function over `[a, b]`.
    ///
    /// # Errors
    ///
    /// Returns [`QuadratureError::InvalidLimits`] if `a` or `b` is `NaN`,
    /// [`QuadratureError::InvalidWidth`] if `width == 0`,
    /// [`QuadratureError::InvalidQuadVecTolerance`] if `epsabs` or `epsrel` is negative
    /// or `NaN`, or [`QuadratureError::NanPoint`] if any entry in `options.points` is `NaN`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{QuadVecOptions, QuadVecState, QuadratureError};
    ///
    /// let err = QuadVecState::new(f64::NAN, 1.0, 2, &QuadVecOptions::default()).unwrap_err();
    /// assert!(matches!(err, QuadratureError::InvalidLimits { .. }));
    /// ```
    pub fn new(
        a: f64,
        b: f64,
        width: usize,
        options: &QuadVecOptions,
    ) -> Result<Self, QuadratureError> {
        if a.is_nan() || b.is_nan() {
            return Err(QuadratureError::InvalidLimits { a, b });
        }
        if width == 0 {
            return Err(QuadratureError::InvalidWidth { width });
        }
        if options.epsabs.is_nan() || options.epsabs < 0.0 {
            return Err(QuadratureError::InvalidQuadVecTolerance {
                name: "epsabs",
                value: options.epsabs,
            });
        }
        if options.epsrel.is_nan() || options.epsrel < 0.0 {
            return Err(QuadratureError::InvalidQuadVecTolerance {
                name: "epsrel",
                value: options.epsrel,
            });
        }
        if options.points.iter().any(|p| p.is_nan()) {
            return Err(QuadratureError::NanPoint);
        }

        let tmin = f64::MIN_POSITIVE.sqrt();
        let (transform, t_a, t_b, result_sign, rule, mut t_points) =
            if a.is_finite() && b.is_infinite() {
                let tr = DomainTransform::SemiInfinite {
                    start: a,
                    sgn: if b < 0.0 { -1.0 } else { 1.0 },
                    tmin,
                };
                let pts: Vec<f64> = options.points.iter().map(|&xp| tr.get_t(xp)).collect();
                (
                    tr,
                    0.0,
                    1.0,
                    1.0,
                    options.quadrature.unwrap_or(QuadVecQuadrature::Gk15),
                    pts,
                )
            } else if b.is_finite() && a.is_infinite() {
                let tr = DomainTransform::SemiInfinite {
                    start: b,
                    sgn: if a < 0.0 { -1.0 } else { 1.0 },
                    tmin,
                };
                let pts: Vec<f64> = options.points.iter().map(|&xp| tr.get_t(xp)).collect();
                (
                    tr,
                    0.0,
                    1.0,
                    -1.0,
                    options.quadrature.unwrap_or(QuadVecQuadrature::Gk15),
                    pts,
                )
            } else if a.is_infinite() && b.is_infinite() {
                let tr = DomainTransform::DoubleInfinite { tmin };
                let sgn = if b < a { -1.0 } else { 1.0 };
                let mut pts = Vec::with_capacity(options.points.len() + 1);
                pts.push(0.0);
                pts.extend(options.points.iter().map(|&xp| tr.get_t(xp)));
                let (ta, tb) = if a != b { (-1.0, 1.0) } else { (1.0, 1.0) };
                (
                    tr,
                    ta,
                    tb,
                    sgn,
                    options.quadrature.unwrap_or(QuadVecQuadrature::Gk15),
                    pts,
                )
            } else {
                (
                    DomainTransform::Finite,
                    a,
                    b,
                    1.0,
                    options.quadrature.unwrap_or(QuadVecQuadrature::Gk21),
                    options.points.clone(),
                )
            };

        let initial_intervals = if t_points.is_empty() {
            vec![(t_a, t_b)]
        } else {
            t_points.sort_by(|x, y| norm_zero(*x).total_cmp(&norm_zero(*y)));
            let mut prev = t_a;
            let mut ivs = Vec::with_capacity(t_points.len() + 1);
            for p in t_points {
                if !(t_a < p && p < t_b) || p == prev {
                    continue;
                }
                ivs.push((prev, p));
                prev = p;
            }
            ivs.push((prev, t_b));
            ivs
        };

        let mut state = Self {
            width,
            epsabs: options.epsabs,
            epsrel: options.epsrel,
            norm: options.norm,
            limit: options.limit,
            rule,
            transform,
            result_sign,
            global_integral: vec![0.0; width],
            global_error: 0.0,
            rounding_error: 0.0,
            neval: 0,
            intervals: BinaryHeap::new(),
            pending_nodes: Vec::new(),
            pending_round: None,
            status: None,
        };

        state.schedule_initial_round(&initial_intervals);
        state.advance_zero_node_rounds();
        Ok(state)
    }

    /// Returns the next round's evaluation nodes and the fixed output `width` per node,
    /// or `None` once the integration has terminated.
    ///
    /// Calling `ask` repeatedly without an intervening [`tell`](Self::tell) returns the
    /// same pending round.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{QuadVecOptions, QuadVecState};
    ///
    /// let mut state = QuadVecState::new(0.0, 1.0, 3, &QuadVecOptions::default())?;
    /// let (nodes, width) = state.ask().expect("first round");
    /// assert_eq!(nodes.len(), 21);
    /// assert_eq!(width, 3);
    /// # Ok::<(), tsci_integrate::QuadratureError>(())
    /// ```
    pub fn ask(&mut self) -> Option<(&[f64], usize)> {
        if self.status.is_some() {
            None
        } else {
            Some((&self.pending_nodes, self.width))
        }
    }

    /// Supplies the integrand values for the active round returned by [`ask`](Self::ask).
    ///
    /// `values` is a flat node-major slice of length `nodes.len() * width`, where
    /// `values[i * width .. (i + 1) * width]` holds `f(nodes[i])`.
    ///
    /// # Errors
    ///
    /// Returns [`TellError::AlreadyFinished`] if the state has already terminated, or
    /// [`TellError::LengthMismatch`] if `values.len() != nodes.len() * width`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{QuadVecOptions, QuadVecState, TellError};
    ///
    /// let mut state = QuadVecState::new(0.0, 1.0, 2, &QuadVecOptions::default())?;
    /// let err = state.tell(&[]).unwrap_err();
    /// assert_eq!(err, TellError::LengthMismatch { expected: 42, actual: 0 });
    /// # Ok::<(), tsci_integrate::QuadratureError>(())
    /// ```
    pub fn tell(&mut self, values: &[f64]) -> Result<(), TellError> {
        if self.status.is_some() {
            return Err(TellError::AlreadyFinished);
        }
        let expected = self.pending_nodes.len() * self.width;
        if values.len() != expected {
            return Err(TellError::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }

        self.consume_round(values);
        self.advance_zero_node_rounds();
        Ok(())
    }

    /// Returns the terminal integral, error estimate, and per-interval diagnostics once
    /// integration has finished, or `None` while more [`ask`](Self::ask)/[`tell`](Self::tell)
    /// rounds remain.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{QuadVecOptions, QuadVecState};
    ///
    /// let mut state = QuadVecState::new(0.0, 1.0, 1, &QuadVecOptions::default())?;
    /// assert!(state.report().is_none());
    /// while let Some((nodes, _)) = state.ask() {
    ///     let values: Vec<f64> = nodes.iter().map(|&x| x * x).collect();
    ///     state.tell(&values)?;
    /// }
    /// let report = state.report().expect("done");
    /// assert!(report.success);
    /// assert!((report.integral[0] - 1.0 / 3.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn report(&mut self) -> Option<QuadVecReport> {
        let status = self.status?;
        let integral: Vec<f64> = if self.result_sign == 1.0 {
            self.global_integral.clone()
        } else {
            self.global_integral
                .iter()
                .map(|&v| v * self.result_sign)
                .collect()
        };
        let error = self.global_error + self.rounding_error;

        let n = self.intervals.len();
        let mut intervals = Vec::with_capacity(n);
        let mut integrals = Vec::with_capacity(n);
        let mut errors = Vec::with_capacity(n);
        for entry in self.intervals.iter() {
            intervals.push([entry.a, entry.b]);
            integrals.push(entry.integral.clone());
            errors.push(entry.err);
        }

        Some(QuadVecReport {
            integral,
            error,
            success: status == QuadVecStatus::Converged,
            status,
            neval: self.neval,
            intervals,
            integrals,
            errors,
        })
    }

    fn advance_zero_node_rounds(&mut self) {
        while self.status.is_none() && self.pending_nodes.is_empty() {
            self.consume_round(&[]);
        }
    }

    fn make_site(&mut self, t: f64) -> EvalSite {
        match self.transform.map_t_to_x(t) {
            None => EvalSite::Zero,
            Some((x, sgn)) => {
                let node_idx = self.pending_nodes.len();
                self.pending_nodes.push(x);
                EvalSite::User { node_idx, t, sgn }
            }
        }
    }

    fn make_site_cached(&mut self, t: f64, cache: &mut Vec<(u64, EvalSite)>) -> (EvalSite, bool) {
        let key = norm_zero(t).to_bits();
        for &(k, site) in cache.iter() {
            if k == key {
                return (site, false);
            }
        }
        let site = self.make_site(t);
        cache.push((key, site));
        (site, true)
    }

    fn build_rule_plan(
        &mut self,
        a: f64,
        b: f64,
        mut cache: Option<&mut Vec<(u64, EvalSite)>>,
    ) -> (RuleEvalPlan, usize) {
        let mut misses = 0usize;
        let sites = match self.rule {
            QuadVecQuadrature::Gk21 => {
                let c = 0.5 * (a + b);
                let h = 0.5 * (b - a);
                let mut sites = Vec::with_capacity(GK21_X.len());
                for &xi in &GK21_X {
                    sites.push(self.make_site(c + h * xi));
                    misses += 1;
                }
                sites
            }
            QuadVecQuadrature::Gk15 => {
                let c = 0.5 * (a + b);
                let h = 0.5 * (b - a);
                let mut sites = Vec::with_capacity(GK15_X.len());
                for &xi in &GK15_X {
                    sites.push(self.make_site(c + h * xi));
                    misses += 1;
                }
                sites
            }
            QuadVecQuadrature::Trapezoid => {
                let x3 = 0.5 * (a + b);
                let mut sites = Vec::with_capacity(3);
                for t in [a, b, x3] {
                    if let Some(ref mut c) = cache {
                        let (site, missed) = self.make_site_cached(t, c);
                        sites.push(site);
                        if missed {
                            misses += 1;
                        }
                    } else {
                        sites.push(self.make_site(t));
                        misses += 1;
                    }
                }
                sites
            }
        };
        (RuleEvalPlan { a, b, sites }, misses)
    }

    fn schedule_initial_round(&mut self, initial_intervals: &[(f64, f64)]) {
        self.pending_nodes.clear();
        let dneval_per_plan = match self.rule {
            QuadVecQuadrature::Gk21 => GK21_X.len(),
            QuadVecQuadrature::Gk15 => GK15_X.len(),
            QuadVecQuadrature::Trapezoid => 3,
        };
        let mut plans = Vec::with_capacity(initial_intervals.len());
        for &(x1, x2) in initial_intervals {
            let (plan, _) = self.build_rule_plan(x1, x2, None);
            plans.push(plan);
        }
        self.pending_round = Some(PendingRound::Initial {
            plans,
            dneval_per_plan,
        });
    }

    fn schedule_next_subdivision_round(&mut self) {
        if self.intervals.is_empty() || self.intervals.len() >= self.limit {
            self.pending_nodes.clear();
            self.pending_round = None;
            self.status = Some(QuadVecStatus::NotConverged);
            return;
        }

        let tol = py_max(
            self.epsabs,
            self.epsrel * vector_norm(&self.global_integral, self.norm),
        );

        let mut popped = Vec::new();
        let mut err_sum = 0.0;
        for j in 0..PARALLEL_COUNT {
            if j > 0 && err_sum > self.global_error - tol / 8.0 {
                break;
            }
            let Some(entry) = self.intervals.pop() else {
                break;
            };
            err_sum += entry.err;
            popped.push(entry);
        }

        self.pending_nodes.clear();
        let mut tasks = Vec::with_capacity(popped.len());
        for entry in popped {
            let c = 0.5 * (entry.a + entry.b);
            let mut local_cache = if self.rule == QuadVecQuadrature::Trapezoid {
                Some(Vec::with_capacity(6))
            } else {
                None
            };
            let (left, m1) = self.build_rule_plan(entry.a, c, local_cache.as_mut());
            let (right, m2) = self.build_rule_plan(c, entry.b, local_cache.as_mut());
            tasks.push(SubdivideTaskPlan {
                old_err: entry.err,
                old_int: entry.integral,
                left,
                right,
                dneval: m1 + m2,
            });
        }
        self.pending_round = Some(PendingRound::Subdivide { tasks });
    }

    fn consume_round(&mut self, values: &[f64]) {
        let Some(round) = self.pending_round.take() else {
            // Every non-terminal state has a scheduled round; if none is present,
            // terminate instead of panicking so `advance_zero_node_rounds` cannot spin.
            self.pending_nodes.clear();
            self.status = Some(QuadVecStatus::NotConverged);
            return;
        };

        match round {
            PendingRound::Initial {
                plans,
                dneval_per_plan,
            } => {
                let mut first = true;
                for plan in &plans {
                    let (ig, err, rnd) = self.eval_rule(plan, values);
                    self.neval += dneval_per_plan;
                    if first {
                        self.global_integral.copy_from_slice(&ig);
                        self.global_error = err;
                        self.rounding_error = rnd;
                        first = false;
                    } else {
                        for (g, &v) in self.global_integral.iter_mut().zip(&ig) {
                            *g += v;
                        }
                        self.global_error += err;
                        self.rounding_error += rnd;
                    }
                    self.intervals.push(HeapEntry {
                        err,
                        a: plan.a,
                        b: plan.b,
                        integral: ig,
                    });
                }

                // SciPy's loop condition: `while intervals and len(intervals) < limit:`
                self.schedule_next_subdivision_round();
            }
            PendingRound::Subdivide { tasks } => {
                for task in &tasks {
                    let (s1, err1, round1) = self.eval_rule(&task.left, values);
                    let (s2, err2, round2) = self.eval_rule(&task.right, values);

                    self.neval += task.dneval;
                    for ((g, (&v1, &v2)), &old) in self
                        .global_integral
                        .iter_mut()
                        .zip(s1.iter().zip(&s2))
                        .zip(&task.old_int)
                    {
                        let dint = v1 + v2 - old;
                        *g += dint;
                    }
                    let derr = err1 + err2 - task.old_err;
                    let dround_err = round1 + round2;
                    self.global_error += derr;
                    self.rounding_error += dround_err;

                    self.intervals.push(HeapEntry {
                        err: err1,
                        a: task.left.a,
                        b: task.left.b,
                        integral: s1,
                    });
                    self.intervals.push(HeapEntry {
                        err: err2,
                        a: task.right.a,
                        b: task.right.b,
                        integral: s2,
                    });
                }

                if self.intervals.len() >= MIN_INTERVALS {
                    let tol = py_max(
                        self.epsabs,
                        self.epsrel * vector_norm(&self.global_integral, self.norm),
                    );
                    if self.global_error < tol / 8.0 {
                        self.pending_nodes.clear();
                        self.status = Some(QuadVecStatus::Converged);
                        return;
                    }
                    if self.global_error < self.rounding_error {
                        self.pending_nodes.clear();
                        self.status = Some(QuadVecStatus::RoundingError);
                        return;
                    }
                }

                if !(self.global_error.is_finite() && self.rounding_error.is_finite()) {
                    self.pending_nodes.clear();
                    self.status = Some(QuadVecStatus::NonFinite);
                    return;
                }

                self.schedule_next_subdivision_round();
            }
        }
    }

    fn eval_site_into(&self, site: EvalSite, values: &[f64], out: &mut [f64]) {
        match site {
            EvalSite::Zero => {
                out.fill(0.0);
            }
            EvalSite::User { node_idx, t, sgn } => {
                let start = node_idx * self.width;
                let src = &values[start..start + self.width];
                match self.transform {
                    DomainTransform::Finite => {
                        out.copy_from_slice(src);
                    }
                    DomainTransform::SemiInfinite { .. } => {
                        for (dst, &v) in out.iter_mut().zip(src) {
                            *dst = sgn * (v / t) / t;
                        }
                    }
                    DomainTransform::DoubleInfinite { .. } => {
                        for (dst, &v) in out.iter_mut().zip(src) {
                            *dst = (v / t) / t;
                        }
                    }
                }
            }
        }
    }

    fn eval_rule(&self, plan: &RuleEvalPlan, values: &[f64]) -> (Vec<f64>, f64, f64) {
        match self.rule {
            QuadVecQuadrature::Gk21 => {
                self.eval_gk(plan.a, plan.b, &plan.sites, values, &GK21_W, &GK21_V)
            }
            QuadVecQuadrature::Gk15 => {
                self.eval_gk(plan.a, plan.b, &plan.sites, values, &GK15_W, &GK15_V)
            }
            QuadVecQuadrature::Trapezoid => {
                self.eval_trapezoid(plan.a, plan.b, &plan.sites, values)
            }
        }
    }

    fn eval_trapezoid(
        &self,
        x1: f64,
        x2: f64,
        sites: &[EvalSite],
        values: &[f64],
    ) -> (Vec<f64>, f64, f64) {
        let w = self.width;
        let mut f1 = vec![0.0; w];
        let mut f2 = vec![0.0; w];
        let mut f3 = vec![0.0; w];
        self.eval_site_into(sites[0], values, &mut f1);
        self.eval_site_into(sites[1], values, &mut f2);
        self.eval_site_into(sites[2], values, &mut f3);

        let dx = x2 - x1;
        let mut s2 = vec![0.0; w];
        let mut diff = vec![0.0; w];
        for k in 0..w {
            let v_s2 = 0.25 * dx * (f1[k] + 2.0 * f3[k] + f2[k]);
            let v_s1 = 0.5 * dx * (f1[k] + f2[k]);
            s2[k] = v_s2;
            diff[k] = v_s1 - v_s2;
        }

        let round_err = 0.25
            * dx.abs()
            * (vector_norm(&f1, self.norm)
                + 2.0 * vector_norm(&f3, self.norm)
                + vector_norm(&f2, self.norm))
            * 2e-16;
        let err = (1.0 / 3.0) * vector_norm(&diff, self.norm);
        (s2, err, round_err)
    }

    fn eval_gk(
        &self,
        a: f64,
        b: f64,
        sites: &[EvalSite],
        values: &[f64],
        w_gauss: &[f64],
        v_kronrod: &[f64],
    ) -> (Vec<f64>, f64, f64) {
        let dim = self.width;
        let n = sites.len();
        let h = 0.5 * (b - a);

        let mut fv = vec![0.0; n * dim];
        let mut s_k = vec![0.0; dim];
        let mut s_k_abs = vec![0.0; dim];

        for i in 0..n {
            let row = &mut fv[i * dim..(i + 1) * dim];
            self.eval_site_into(sites[i], values, row);
            let vv = v_kronrod[i];
            for k in 0..dim {
                let ff = row[k];
                s_k[k] += vv * ff;
                s_k_abs[k] += vv * ff.abs();
            }
        }

        let mut s_g = vec![0.0; dim];
        for (i, &wi) in w_gauss.iter().enumerate() {
            let row = &fv[(2 * i + 1) * dim..(2 * i + 2) * dim];
            for k in 0..dim {
                s_g[k] += wi * row[k];
            }
        }

        let mut s_k_dabs = vec![0.0; dim];
        let y0: Vec<f64> = s_k.iter().map(|&v| v / 2.0).collect();
        for i in 0..n {
            let row = &fv[i * dim..(i + 1) * dim];
            let vv = v_kronrod[i];
            for k in 0..dim {
                s_k_dabs[k] += vv * (row[k] - y0[k]).abs();
            }
        }

        let mut diff_h = vec![0.0; dim];
        let mut dabs_h = vec![0.0; dim];
        let mut round_vec = vec![0.0; dim];
        let mut integral = vec![0.0; dim];
        let eps = f64::EPSILON;
        for k in 0..dim {
            diff_h[k] = (s_k[k] - s_g[k]) * h;
            dabs_h[k] = s_k_dabs[k] * h;
            round_vec[k] = 50.0 * eps * h * s_k_abs[k];
            integral[k] = h * s_k[k];
        }

        let mut err = vector_norm(&diff_h, self.norm);
        let dabs = vector_norm(&dabs_h, self.norm);
        if dabs != 0.0 && err != 0.0 {
            let ratio = (200.0 * err / dabs).powf(1.5);
            let factor = if ratio < 1.0 { ratio } else { 1.0 };
            err = dabs * factor;
        }

        let round_err = vector_norm(&round_vec, self.norm);
        if round_err > f64::MIN_POSITIVE && round_err > err {
            err = round_err;
        }

        (integral, err, round_err)
    }
}

#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

fn vector_norm(v: &[f64], norm: QuadVecNorm) -> f64 {
    match norm {
        QuadVecNorm::Max => {
            let mut max_abs = 0.0_f64;
            for &x in v {
                if x.is_nan() {
                    return f64::NAN;
                }
                let ax = x.abs();
                if ax > max_abs {
                    max_abs = ax;
                }
            }
            max_abs
        }
        QuadVecNorm::Two => {
            if v.len() == 1 {
                return v[0].abs();
            }
            let mut scale = 0.0_f64;
            let mut has_inf = false;
            for &x in v {
                if x.is_nan() {
                    return f64::NAN;
                }
                let ax = x.abs();
                if ax.is_infinite() {
                    has_inf = true;
                } else if ax > scale {
                    scale = ax;
                }
            }
            if has_inf {
                return f64::INFINITY;
            }
            if scale == 0.0 {
                return 0.0;
            }
            let mut sum_sq = 0.0_f64;
            for &x in v {
                let r = x / scale;
                sum_sq += r * r;
            }
            scale * sum_sq.sqrt()
        }
    }
}
