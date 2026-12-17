//! `nquad`, `dblquad` and `tplquad`: iterated adaptive quadrature built by nesting [`quad`], as
//! `scipy.integrate` builds them (`scipy/integrate/_quadpack_py.py`: `nquad`, `_NQuad`,
//! `_RangeFunc`, `_OptFunc`, `dblquad`, `tplquad`; SciPy v1.16.3, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`). SciPy's BSD-3-Clause license ships with the crate
//! (`LICENSE-BSD-3-Clause-scipy`).
//!
//! The nesting is SciPy's: the outermost level runs one [`quad`]; each of its nodes fixes the
//! outermost coordinate and runs one [`quad`] of the next level, down to the innermost level, whose
//! [`quad`] hands its nodes to the integrand. The ranges and options of a level are evaluated once
//! per [`quad`] call, from the coordinates fixed by the levels outside it. The reported `abserr` is
//! the largest `abserr` of any [`quad`] call at any level, and `neval` counts the innermost
//! evaluations only, both as in SciPy.
//!
//! [`quad`]: crate::quad

use crate::quad::quad_with_points;
use crate::{QuadIer, QuadOptions, QuadratureError};

/// The integrand of [`nquad`], [`dblquad`] and [`tplquad`]: a batch of innermost coordinates at
/// fixed outer coordinates.
///
/// `x0` holds the nodes of one rule application of the innermost [`quad`](crate::quad) (21, 15 or
/// 30 of them, see [`quad`](crate::quad)); `outer` holds the outer coordinates `[x1, ..., xn]`,
/// innermost first, which are the same for the whole batch. Fill `out[i] = f(x0[i], x1, ..., xn)`;
/// `out` has the length of `x0`. This is SciPy's `func(x0, x1, ..., xn)` argument order: `dblquad`
/// passes `(y, x)` and `tplquad` `(z, y, x)`.
///
/// Any `FnMut(&[f64], &[f64], &mut [f64])` is an `NQuadIntegrand`.
///
/// ```
/// use tsci_integrate::{nquad, NQuadIntegrand, NQuadLevel};
///
/// // f(y, x) = x * y over [0, 1] x [0, 2].
/// struct Product;
/// impl NQuadIntegrand for Product {
///     fn eval(&mut self, y: &[f64], outer: &[f64], out: &mut [f64]) {
///         let x = outer[0];
///         for (o, &yi) in out.iter_mut().zip(y) {
///             *o = x * yi;
///         }
///     }
/// }
/// let mut levels = [NQuadLevel::new(0.0, 1.0), NQuadLevel::new(0.0, 2.0)];
/// let r = nquad(&mut Product, &mut levels).unwrap();
/// assert!((r.value - 1.0).abs() < 1e-14);
/// ```
pub trait NQuadIntegrand {
    /// Fill `out[i] = f(x0[i], outer[0], outer[1], ...)` for every node `x0[i]`.
    fn eval(&mut self, x0: &[f64], outer: &[f64], out: &mut [f64]);
}

impl<F: FnMut(&[f64], &[f64], &mut [f64])> NQuadIntegrand for F {
    fn eval(&mut self, x0: &[f64], outer: &[f64], out: &mut [f64]) {
        self(x0, outer, out)
    }
}

type RangeFn<'a> = Box<dyn FnMut(&[f64]) -> (f64, f64) + 'a>;
type OptionsFn<'a> = Box<dyn FnMut(&[f64]) -> QuadOptions + 'a>;

enum LevelRange<'a> {
    Fixed(f64, f64),
    Dependent(RangeFn<'a>),
}

enum LevelOptions<'a> {
    Fixed(QuadOptions),
    Dependent(OptionsFn<'a>),
}

/// One integration variable of [`nquad`]: its range and the [`QuadOptions`] of its [`quad`] calls,
/// each fixed or computed from the outer coordinates (SciPy's `ranges[i]` and `opts[i]`, a sequence
/// or a callable).
///
/// A dependent range or options function receives the outer coordinates `[x(i+1), ..., xn]`,
/// innermost first, as SciPy's callables do. The default options are [`QuadOptions::default`].
/// Break points (`points`) are clipped to the closed range `[low, high]` returned for the call, as
/// SciPy's `nquad` does, before [`quad`] clips them to the open interval.
///
/// ```
/// use tsci_integrate::{NQuadLevel, QuadOptions};
///
/// // y in [x, 2x], with a break point at y = 1.5 and a tighter tolerance; x in [1, 2].
/// let inner = NQuadLevel::dependent(|outer: &[f64]| (outer[0], 2.0 * outer[0]))
///     .options(QuadOptions { epsrel: 1e-10, points: vec![1.5], ..QuadOptions::default() });
/// let outer = NQuadLevel::new(1.0, 2.0);
/// # let _ = (inner, outer);
/// ```
///
/// [`quad`]: crate::quad
pub struct NQuadLevel<'a> {
    range: LevelRange<'a>,
    options: LevelOptions<'a>,
}

impl<'a> NQuadLevel<'a> {
    /// A variable integrated over the fixed range from `a` to `b`.
    pub fn new(a: f64, b: f64) -> Self {
        Self {
            range: LevelRange::Fixed(a, b),
            options: LevelOptions::Fixed(QuadOptions::default()),
        }
    }

    /// A variable whose range `(low, high)` depends on the outer coordinates.
    pub fn dependent(range: impl FnMut(&[f64]) -> (f64, f64) + 'a) -> Self {
        Self {
            range: LevelRange::Dependent(Box::new(range)),
            options: LevelOptions::Fixed(QuadOptions::default()),
        }
    }

    /// Use `options` for every [`quad`](crate::quad) call of this level.
    pub fn options(mut self, options: QuadOptions) -> Self {
        self.options = LevelOptions::Fixed(options);
        self
    }

    /// Compute the options of each [`quad`](crate::quad) call of this level from the outer
    /// coordinates (SciPy's callable `opts[i]`).
    pub fn dependent_options(mut self, options: impl FnMut(&[f64]) -> QuadOptions + 'a) -> Self {
        self.options = LevelOptions::Dependent(Box::new(options));
        self
    }

    fn range_at(&mut self, outer: &[f64]) -> (f64, f64) {
        match &mut self.range {
            LevelRange::Fixed(a, b) => (*a, *b),
            LevelRange::Dependent(f) => f(outer),
        }
    }

    fn options_at(&mut self, outer: &[f64]) -> QuadOptions {
        match &mut self.options {
            LevelOptions::Fixed(o) => o.clone(),
            LevelOptions::Dependent(f) => f(outer),
        }
    }
}

/// What the [`quad`](crate::quad) calls of one level of [`nquad`] did: how many there were, how
/// many integrand (or inner-level) evaluations they made, and their QUADPACK status codes.
///
/// SciPy's `nquad` only reports the innermost evaluation count and turns a nonzero `ier` of any
/// call into an `IntegrationWarning`; this report keeps both per level.
///
/// ```
/// use tsci_integrate::{dblquad, NQuadTolerance, QuadIer};
///
/// let mut one = |_: &[f64], _: &[f64], out: &mut [f64]| out.fill(1.0);
/// let r = dblquad(&mut one, 0.0, 1.0, 0.0, 1.0, &NQuadTolerance::default()).unwrap();
/// let outer = &r.levels[1];
/// assert_eq!(outer.calls, 1);
/// assert_eq!(outer.neval, 21);
/// assert_eq!(r.levels[0].calls, 21);
/// assert_eq!(r.levels[0].count(QuadIer::Success), 21);
/// assert!(r.success());
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NQuadLevelReport {
    /// Number of [`quad`](crate::quad) calls made at this level.
    pub calls: usize,
    /// Total `neval` of those calls: integrand nodes at the innermost level, inner integrals at the
    /// others.
    pub neval: usize,
    /// `ier_counts[c]` is the number of calls that returned the QUADPACK code `c` (see
    /// [`QuadIer::code`]).
    pub ier_counts: [usize; 8],
}

impl NQuadLevelReport {
    /// Number of calls of this level that returned `ier`.
    pub fn count(&self, ier: QuadIer) -> usize {
        self.ier_counts[ier.code() as usize]
    }

    /// `true` if every call of this level returned [`QuadIer::Success`].
    pub fn all_success(&self) -> bool {
        self.count(QuadIer::Success) == self.calls
    }
}

/// Result of [`nquad`], [`dblquad`] and [`tplquad`]: SciPy's `(value, abserr)` and its
/// `full_output` dictionary (`neval`), with a status report per level.
///
/// ```
/// use tsci_integrate::{nquad, NQuadLevel};
///
/// let mut levels = [NQuadLevel::new(-1.0, 1.0), NQuadLevel::new(-1.0, 1.0)];
/// let r = nquad(&mut |_: &[f64], _: &[f64], out: &mut [f64]| out.fill(1.0), &mut levels).unwrap();
/// assert!((r.value - 4.0).abs() < 1e-14);
/// assert_eq!(r.neval, 21 * 21);
/// assert_eq!(r.levels.len(), 2);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct NQuadResult {
    /// The integral.
    pub value: f64,
    /// The largest `abserr` of any [`quad`](crate::quad) call at any level (SciPy's `abserr`).
    pub abserr: f64,
    /// Number of integrand evaluations (SciPy's `full_output` `neval`; equal to `levels[0].neval`).
    pub neval: usize,
    /// One report per level, innermost first (the order of the `levels` argument of [`nquad`]).
    pub levels: Vec<NQuadLevelReport>,
}

impl NQuadResult {
    /// `true` if every [`quad`](crate::quad) call at every level returned [`QuadIer::Success`]
    /// (SciPy issues no `IntegrationWarning`).
    pub fn success(&self) -> bool {
        self.levels.iter().all(NQuadLevelReport::all_success)
    }
}

/// Tolerances of [`dblquad`] and [`tplquad`], applied at every level; the defaults are SciPy's
/// (`epsabs = epsrel = 1.49e-8`). The subinterval limit is SciPy's 50; use [`nquad`] for per-level
/// options.
///
/// ```
/// use tsci_integrate::NQuadTolerance;
///
/// let t = NQuadTolerance { epsrel: 1e-12, ..NQuadTolerance::default() };
/// assert_eq!(t.epsabs, 1.49e-8);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NQuadTolerance {
    /// Absolute tolerance.
    pub epsabs: f64,
    /// Relative tolerance.
    pub epsrel: f64,
}

impl Default for NQuadTolerance {
    fn default() -> Self {
        Self {
            epsabs: 1.49e-8,
            epsrel: 1.49e-8,
        }
    }
}

impl NQuadTolerance {
    fn quad_options(self) -> QuadOptions {
        QuadOptions {
            epsabs: self.epsabs,
            epsrel: self.epsrel,
            ..QuadOptions::default()
        }
    }
}

/// A limit of the inner variable of [`dblquad`] (and of the middle variable of [`tplquad`]): a
/// constant `f64` or a function of the outer variable `x` (SciPy's `gfun` and `hfun`, a float or a
/// callable).
///
/// ```
/// use tsci_integrate::LimitOfX;
///
/// let mut c = 2.0;
/// let mut g = |x: f64| x * x;
/// assert_eq!(c.at(5.0), 2.0);
/// assert_eq!(g.at(3.0), 9.0);
/// ```
pub trait LimitOfX {
    /// The limit at outer coordinate `x`.
    fn at(&mut self, x: f64) -> f64;
}

impl LimitOfX for f64 {
    fn at(&mut self, _x: f64) -> f64 {
        *self
    }
}

impl<F: FnMut(f64) -> f64> LimitOfX for F {
    fn at(&mut self, x: f64) -> f64 {
        self(x)
    }
}

/// A limit of the innermost variable of [`tplquad`]: a constant `f64` or a function of the outer
/// variables `(x, y)` (SciPy's `qfun` and `rfun`, called as `qfun(x, y)`).
///
/// ```
/// use tsci_integrate::LimitOfXY;
///
/// let mut q = |x: f64, y: f64| x - y;
/// assert_eq!(q.at(3.0, 1.0), 2.0);
/// assert_eq!(LimitOfXY::at(&mut 0.5, 3.0, 1.0), 0.5);
/// ```
pub trait LimitOfXY {
    /// The limit at outer coordinates `(x, y)`.
    fn at(&mut self, x: f64, y: f64) -> f64;
}

impl LimitOfXY for f64 {
    fn at(&mut self, _x: f64, _y: f64) -> f64 {
        *self
    }
}

impl<F: FnMut(f64, f64) -> f64> LimitOfXY for F {
    fn at(&mut self, x: f64, y: f64) -> f64 {
        self(x, y)
    }
}

/// Iterated adaptive quadrature over `levels.len()` variables (`scipy.integrate.nquad`).
///
/// `levels[0]` is the innermost variable `x0` and the last entry the outermost, as in SciPy's
/// `ranges`. Each level runs [`quad`](crate::quad) (QAGS, QAGI or QAGP by its range and break
/// points) with its own options; every node of an outer level runs one [`quad`](crate::quad) of the
/// level inside it, with the outer coordinates fixed. The innermost [`quad`](crate::quad) hands
/// its nodes to `f` in one batch per rule application, with the outer coordinates.
///
/// # Errors
///
/// [`QuadratureError::NoLevels`] if `levels` is empty. Otherwise the first [`QuadratureError`] of
/// any [`quad`](crate::quad) call (an invalid range or options computed for some outer
/// coordinates, SciPy's `ValueError`); the integration stops there.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{nquad, NQuadLevel, QuadOptions};
///
/// // The integral of x0 + x1 + x2 over x0 in [0, x1], x1 in [0, x2], x2 in [0, 1] is 1/4.
/// let mut levels = [
///     NQuadLevel::dependent(|o: &[f64]| (0.0, o[0])),
///     NQuadLevel::dependent(|o: &[f64]| (0.0, o[0])),
///     NQuadLevel::new(0.0, 1.0).options(QuadOptions { epsrel: 1e-12, ..QuadOptions::default() }),
/// ];
/// let mut f = |x0: &[f64], outer: &[f64], out: &mut [f64]| {
///     for (o, &x) in out.iter_mut().zip(x0) {
///         *o = x + outer[0] + outer[1];
///     }
/// };
/// let r = nquad(&mut f, &mut levels).unwrap();
/// assert!((r.value - 0.25).abs() < 1e-14);
/// assert!(r.success());
/// ```
pub fn nquad<F: NQuadIntegrand + ?Sized>(
    f: &mut F,
    levels: &mut [NQuadLevel<'_>],
) -> Result<NQuadResult, QuadratureError> {
    let n = levels.len();
    if n == 0 {
        return Err(QuadratureError::NoLevels);
    }
    let mut driver = Driver {
        f,
        levels,
        coords: vec![0.0; n],
        reports: vec![NQuadLevelReport::default(); n],
        abserr: 0.0,
        error: None,
    };
    let value = driver.integrate(n - 1)?;
    Ok(NQuadResult {
        value,
        abserr: driver.abserr,
        neval: driver.reports[0].neval,
        levels: driver.reports,
    })
}

/// Double integral of `f(y, x)` over `x` from `a` to `b` and `y` from `gfun(x)` to `hfun(x)`
/// (`scipy.integrate.dblquad`).
///
/// `f` receives a batch of `y` nodes and `outer = [x]`. The limits are constants or functions of
/// `x` ([`LimitOfX`]). As in SciPy this is [`nquad`] with the tolerances `tol` and the default
/// subinterval limit at both levels.
///
/// # Errors
///
/// The first [`QuadratureError`] of any [`quad`](crate::quad) call: invalid limits (NaN, or the
/// same infinity at both ends, possibly only for some `x`) or invalid tolerances.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{dblquad, NQuadTolerance};
///
/// // SciPy's docstring example: the area between sin and cos on [0, pi/4] is sqrt(2) - 1.
/// let mut one = |_: &[f64], _: &[f64], out: &mut [f64]| out.fill(1.0);
/// let r = dblquad(&mut one, 0.0, std::f64::consts::FRAC_PI_4, f64::sin, f64::cos,
///     &NQuadTolerance::default()).unwrap();
/// assert!((r.value - (2f64.sqrt() - 1.0)).abs() < 1e-14);
/// ```
pub fn dblquad<F, G, H>(
    f: &mut F,
    a: f64,
    b: f64,
    mut gfun: G,
    mut hfun: H,
    tol: &NQuadTolerance,
) -> Result<NQuadResult, QuadratureError>
where
    F: NQuadIntegrand + ?Sized,
    G: LimitOfX,
    H: LimitOfX,
{
    let options = tol.quad_options();
    let mut levels = [
        NQuadLevel::dependent(|o: &[f64]| (gfun.at(o[0]), hfun.at(o[0]))).options(options.clone()),
        NQuadLevel::new(a, b).options(options),
    ];
    nquad(f, &mut levels)
}

/// Triple integral of `f(z, y, x)` over `x` from `a` to `b`, `y` from `gfun(x)` to `hfun(x)` and
/// `z` from `qfun(x, y)` to `rfun(x, y)` (`scipy.integrate.tplquad`).
///
/// `f` receives a batch of `z` nodes and `outer = [y, x]`. The limits are constants or functions of
/// the outer variables ([`LimitOfX`], [`LimitOfXY`]; note SciPy's `qfun(x, y)` order). As in SciPy
/// this is [`nquad`] with the tolerances `tol` and the default subinterval limit at all levels.
///
/// # Errors
///
/// The first [`QuadratureError`] of any [`quad`](crate::quad) call: invalid limits (NaN, or the
/// same infinity at both ends, possibly only for some outer coordinates) or invalid tolerances.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{tplquad, NQuadTolerance};
///
/// // The volume of the unit simplex x, y, z >= 0, x + y + z <= 1 is 1/6.
/// let mut one = |_: &[f64], _: &[f64], out: &mut [f64]| out.fill(1.0);
/// let r = tplquad(&mut one, 0.0, 1.0, 0.0, |x: f64| 1.0 - x, 0.0, |x: f64, y: f64| 1.0 - x - y,
///     &NQuadTolerance::default()).unwrap();
/// assert!((r.value - 1.0 / 6.0).abs() < 1e-14);
/// ```
#[allow(clippy::too_many_arguments)] // SciPy's positional signature.
pub fn tplquad<F, G, H, Q, R>(
    f: &mut F,
    a: f64,
    b: f64,
    mut gfun: G,
    mut hfun: H,
    mut qfun: Q,
    mut rfun: R,
    tol: &NQuadTolerance,
) -> Result<NQuadResult, QuadratureError>
where
    F: NQuadIntegrand + ?Sized,
    G: LimitOfX,
    H: LimitOfX,
    Q: LimitOfXY,
    R: LimitOfXY,
{
    let options = tol.quad_options();
    let mut levels = [
        // outer = [y, x]
        NQuadLevel::dependent(|o: &[f64]| (qfun.at(o[1], o[0]), rfun.at(o[1], o[0])))
            .options(options.clone()),
        // outer = [x]
        NQuadLevel::dependent(|o: &[f64]| (gfun.at(o[0]), hfun.at(o[0]))).options(options.clone()),
        NQuadLevel::new(a, b).options(options),
    ];
    nquad(f, &mut levels)
}

struct Driver<'d, 'a, F: ?Sized> {
    f: &'d mut F,
    levels: &'d mut [NQuadLevel<'a>],
    /// `coords[k]` is the coordinate fixed by level `k` (`k >= 1`) for the calls inside it.
    coords: Vec<f64>,
    reports: Vec<NQuadLevelReport>,
    abserr: f64,
    /// The first error of an inner call; the outer [`quad`] calls finish without evaluating more.
    error: Option<QuadratureError>,
}

impl<F: NQuadIntegrand + ?Sized> Driver<'_, '_, F> {
    /// One `quad` call of level `k` at the outer coordinates `coords[k + 1..]` (SciPy's
    /// `_NQuad.integrate` at depth `n - 1 - k`).
    fn integrate(&mut self, k: usize) -> Result<f64, QuadratureError> {
        let outer = &self.coords[k + 1..];
        let (low, high) = self.levels[k].range_at(outer);
        let options = self.levels[k].options_at(outer);
        // SciPy passes `points` whenever the level's options give them (even if none survive this
        // clipping); `quad_with_points` then runs QAGP.
        let points: Option<Vec<f64>> = (!options.points.is_empty()).then(|| {
            options
                .points
                .iter()
                .copied()
                .filter(|&p| low <= p && p <= high)
                .collect()
        });
        let (epsabs, epsrel, limit) = (options.epsabs, options.epsrel, options.limit);
        let r = if k == 0 {
            let f = &mut *self.f;
            let outer = &self.coords[1..];
            let mut inner = |x: &[f64], out: &mut [f64]| f.eval(x, outer, out);
            quad_with_points(
                &mut inner,
                low,
                high,
                epsabs,
                epsrel,
                limit,
                points.as_deref(),
            )?
        } else {
            let mut inner = |x: &[f64], out: &mut [f64]| {
                for (o, &xi) in out.iter_mut().zip(x) {
                    if self.error.is_some() {
                        *o = 0.0;
                        continue;
                    }
                    self.coords[k] = xi;
                    *o = match self.integrate(k - 1) {
                        Ok(v) => v,
                        Err(e) => {
                            self.error = Some(e);
                            0.0
                        }
                    };
                }
            };
            let r = quad_with_points(
                &mut inner,
                low,
                high,
                epsabs,
                epsrel,
                limit,
                points.as_deref(),
            )?;
            if let Some(e) = self.error.take() {
                return Err(e);
            }
            r
        };
        let report = &mut self.reports[k];
        report.calls += 1;
        report.neval += r.neval;
        report.ier_counts[r.ier.code() as usize] += 1;
        self.abserr = self.abserr.max(r.abserr);
        Ok(r.value)
    }
}
