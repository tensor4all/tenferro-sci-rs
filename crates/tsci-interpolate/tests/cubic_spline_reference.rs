//! `CubicSpline` against the committed SciPy 1.16.3 fixtures.
//!
//! The fixtures are written by `scripts/gen_interpolate_cubic_spline_reference.py` (SciPy commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`, `scipy/interpolate/_cubic.py`). Every case is compared
//! with a bound that follows from the problem, not from the row (see [`Bounds`]).
//!
//! # Where the bound comes from
//!
//! With `h_i = x[i+1] - x[i]` and `Sigma = max(max|y| / h_min, max|bc1|, max|bc2| * h_max)` the scale of the
//! slopes at the knots, the slopes solve a tridiagonal system that is diagonally dominant except for the
//! not-a-knot end rows and the periodic condensed system. Both SciPy (`dgtsv`) and colmat solve it with
//! partial pivoting, so the slopes agree to `K * eps * Sigma`. The coefficients of the cubic on interval `i`
//! are `c3 = y[i]` (exact), `c2 = s[i]`, `c1 = (delta - s[i]) / h_i - t` and `c0 = t / h_i`, so the error of
//! `c_k` is at most `K * eps * Sigma * h_i^-(2-k)`; the values, derivatives and integrals follow by summing
//! those errors against `|t|^p`, plus the rounding of evaluating the polynomial (`K * eps * |c_k| |t|^p`).
//! `K` is a single constant: `K = 16`. It is not derived a priori (partial pivoting growth and the
//! condition number of the end rows are not bounded in closed form here); it is set from the measured worst
//! ratio over all fixtures, which is printed by `scipy_reference_worst_ratios` (run with `--nocapture`),
//! with at least a factor of 4 headroom (the worst measured error was about 2 `K`-free units, so `K = 16` leaves a factor of about 8).

use std::collections::HashMap;
use std::path::PathBuf;

use num_complex::Complex;
use tsci_interpolate::{
    BcType, BoundaryCondition, CubicSpline, Extrapolate, PiecewiseError, Scalar,
};

type C64 = Complex<f64>;

const EPS: f64 = f64::EPSILON;
/// The single constant of every bound in this file; see the module documentation.
const K: f64 = 16.0;

struct Row(HashMap<String, String>);

impl Row {
    fn get(&self, key: &str) -> &str {
        &self.0[key]
    }

    fn values(&self, key: &str) -> Vec<f64> {
        self.get(key)
            .split(';')
            .filter(|value| !value.is_empty())
            .map(|value| {
                value
                    .parse()
                    .unwrap_or_else(|_| panic!("{}: {key}: {value}", self.get("id")))
            })
            .collect()
    }

    /// `<key>_re` and `<key>_im`; an empty imaginary cell means all zeros.
    fn complex_values(&self, key: &str) -> Vec<C64> {
        let re = self.values(&format!("{key}_re"));
        let im = self.values(&format!("{key}_im"));
        assert!(
            im.is_empty() || im.len() == re.len(),
            "{}: {key} lengths",
            self.get("id")
        );
        re.iter()
            .enumerate()
            .map(|(i, &r)| C64::new(r, im.get(i).copied().unwrap_or(0.0)))
            .collect()
    }

    fn batch_shape(&self) -> Vec<usize> {
        self.get("batch_shape")
            .split(';')
            .filter(|value| !value.is_empty())
            .map(|value| value.parse().unwrap())
            .collect()
    }
}

fn rows() -> Vec<Row> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/cubic_spline/cases.csv");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    let header: Vec<&str> = lines.next().expect("fixture header").split(',').collect();
    lines
        .map(|line| {
            let cells: Vec<&str> = line.split(',').collect();
            assert_eq!(
                cells.len(),
                header.len(),
                "ragged row: {}",
                &line[..line.len().min(60)]
            );
            Row(header
                .iter()
                .zip(cells)
                .map(|(h, c)| (h.to_string(), c.to_string()))
                .collect())
        })
        .collect()
}

/// Builds a scalar from the fixture's real and imaginary parts.
trait Conv: Scalar {
    fn make(value: C64) -> Self;
}

impl Conv for f64 {
    fn make(value: C64) -> Self {
        assert_eq!(value.im, 0.0, "complex data in a real case");
        value.re
    }
}

impl Conv for C64 {
    fn make(value: C64) -> Self {
        value
    }
}

fn boundary<T: Conv>(kind: &str, values: &[C64]) -> BoundaryCondition<T> {
    let values = || values.iter().map(|&v| T::make(v)).collect::<Vec<_>>();
    match kind {
        "not-a-knot" => BoundaryCondition::NotAKnot,
        "clamped" => BoundaryCondition::Clamped,
        "natural" => BoundaryCondition::Natural,
        "d1" => BoundaryCondition::FirstDerivative(values()),
        "d2" => BoundaryCondition::SecondDerivative(values()),
        other => panic!("unknown boundary kind {other}"),
    }
}

fn bc_type<T: Conv>(r: &Row) -> BcType<T> {
    if r.get("bc_start") == "periodic" {
        return BcType::Periodic;
    }
    BcType::Ends {
        start: boundary(r.get("bc_start"), &r.complex_values("bcs")),
        end: boundary(r.get("bc_end"), &r.complex_values("bce")),
    }
}

fn extrapolate(r: &Row) -> Option<Extrapolate> {
    match r.get("extrapolate") {
        "default" => None,
        "true" => Some(Extrapolate::Enabled),
        "false" => Some(Extrapolate::Disabled),
        "periodic" => Some(Extrapolate::Periodic),
        other => panic!("unknown extrapolation {other}"),
    }
}

/// The problem-derived error bounds of one case (module documentation).
struct Bounds {
    x: Vec<f64>,
    h: Vec<f64>,
    /// `Sigma`, the scale of the slopes.
    sigma: f64,
    /// `|c_k|` of the SciPy coefficients, `[k][interval * batch + entry]`.
    c_abs: [Vec<f64>; 4],
    batch: usize,
    periodic: bool,
    extrapolate: bool,
}

fn falling(power: i32, order: i32) -> f64 {
    (0..order).map(|j| f64::from(power - j)).product()
}

impl Bounds {
    fn new(r: &Row, y: &[C64], c: &[C64]) -> Self {
        let x = r.values("x");
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let h_min = h.iter().copied().fold(f64::INFINITY, f64::min);
        let h_max = h.iter().copied().fold(0.0, f64::max);
        let max_abs = |v: &[C64]| v.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let (bc1, bc2) = {
            let (s, e) = (r.get("bc_start"), r.get("bc_end"));
            let mut bc1 = 0.0f64;
            let mut bc2 = 0.0f64;
            for (kind, key) in [(s, "bcs"), (e, "bce")] {
                let m = max_abs(&r.complex_values(key));
                match kind {
                    "d1" => bc1 = bc1.max(m),
                    "d2" => bc2 = bc2.max(m),
                    _ => {}
                }
            }
            (bc1, bc2)
        };
        let sigma = (max_abs(y) / h_min).max(bc1).max(bc2 * h_max);
        let batch: usize = r.batch_shape().iter().product();
        let stride = h.len() * batch;
        let c_abs = std::array::from_fn(|k| {
            c[k * stride..(k + 1) * stride]
                .iter()
                .map(|z| z.norm())
                .collect()
        });
        let ex = match r.get("extrapolate") {
            "default" => r.get("bc_start") != "periodic",
            "true" => true,
            _ => false,
        };
        Self {
            x,
            h,
            sigma,
            c_abs,
            batch,
            periodic: r.get("extrapolate") == "periodic"
                || (r.get("extrapolate") == "default" && r.get("bc_start") == "periodic"),
            extrapolate: ex,
        }
    }

    /// Weight of the term `|t|^(3-k)`: the coefficient error plus the coefficient itself (Horner rounding).
    fn weight(&self, k: usize, interval: usize, entry: usize) -> f64 {
        let c = self.c_abs[k][interval * self.batch + entry];
        if k == 3 {
            c
        } else {
            self.sigma / self.h[interval].powi(2 - k as i32) + c
        }
    }

    /// The interval and offset `t` that evaluation uses for query `q` (clamped, or wrapped).
    fn locate(&self, q: f64) -> (usize, f64, f64) {
        let (x0, xn) = (self.x[0], *self.x.last().unwrap());
        let mut q = q;
        let mut wrap = 0.0;
        if self.periodic {
            let period = xn - x0;
            let reduced = x0 + (q - x0).rem_euclid(period);
            wrap = 4.0 * EPS * (q.abs() + x0.abs() + period);
            q = reduced;
        }
        let i = self.x[..self.x.len() - 1]
            .iter()
            .rposition(|&xi| xi <= q)
            .unwrap_or(0);
        (i, q - self.x[i], wrap)
    }

    /// Bound of the `order`-th derivative at `q` for batch entry `entry`.
    fn value(&self, q: f64, order: i32, entry: usize) -> f64 {
        let (i, t, wrap) = self.locate(q);
        let term = |k: usize, order: i32, t: f64| {
            let p = 3 - k as i32 - order;
            if p < 0 {
                0.0
            } else {
                falling(3 - k as i32, order) * self.weight(k, i, entry) * t.abs().powi(p)
            }
        };
        let sum: f64 = (0..4).map(|k| term(k, order, t)).sum();
        // Position rounding when a periodic query is wrapped: the next derivative, at its largest in the interval.
        let slope: f64 = (0..4).map(|k| term(k, order + 1, self.h[i])).sum();
        K * EPS * sum + wrap * slope
    }

    /// `Integral |t|^p` over the signed offsets `[u, v]`.
    fn abs_pow_integral(u: f64, v: f64, p: i32) -> f64 {
        let anti = |t: f64| t.abs().powi(p + 1) / f64::from(p + 1);
        if u < 0.0 && v > 0.0 {
            anti(u) + anti(v)
        } else {
            (anti(v) - anti(u)).abs()
        }
    }

    /// Bound of the integral over `[a, b]` (`a <= b`) for batch entry `entry`.
    fn integral(&self, a: f64, b: f64, entry: usize) -> f64 {
        let (x0, xn) = (self.x[0], *self.x.last().unwrap());
        let n = self.h.len();
        let once = |u: f64, v: f64| -> f64 {
            let mut total = 0.0;
            for i in 0..n {
                let lo = if i == 0 && self.extrapolate_below() {
                    f64::NEG_INFINITY
                } else {
                    self.x[i]
                };
                let hi = if i == n - 1 && self.extrapolate_above() {
                    f64::INFINITY
                } else {
                    self.x[i + 1]
                };
                let (s, e) = (u.max(lo), v.min(hi));
                if s >= e {
                    continue;
                }
                for k in 0..4 {
                    let p = 3 - k as i32;
                    total += self.weight(k, i, entry)
                        * Self::abs_pow_integral(s - self.x[i], e - self.x[i], p);
                }
            }
            total
        };
        if self.periodic {
            let period = xn - x0;
            let pieces = ((b - a) / period).floor() + 2.0;
            return K * EPS * pieces * once(x0, xn);
        }
        K * EPS * once(a, b)
    }

    fn extrapolate_below(&self) -> bool {
        self.extrapolate
    }

    fn extrapolate_above(&self) -> bool {
        self.extrapolate
    }
}

/// Worst `error / bound` over a quantity; `ratio > 1` fails.
#[derive(Default)]
struct Worst(HashMap<&'static str, (f64, String)>);

impl Worst {
    fn record(&mut self, name: &'static str, id: &str, error: f64, bound: f64) {
        if error == 0.0 {
            return;
        }
        assert!(bound > 0.0, "{id}: {name}: empty bound for error {error:e}");
        let ratio = error / bound;
        assert!(
            ratio <= 1.0,
            "{id}: {name}: error {error:e} exceeds the bound {bound:e}"
        );
        let slot = self.0.entry(name).or_insert((0.0, String::new()));
        if ratio >= slot.0 {
            *slot = (ratio, id.to_string());
        }
    }
}

/// Compares `got` with `want`, entry `e` of every `batch` entries against `bound(index)`.
fn compare<T: Scalar>(
    worst: &mut Worst,
    name: &'static str,
    id: &str,
    got: &[T],
    want: &[C64],
    bound: impl Fn(usize) -> f64,
) {
    assert_eq!(got.len(), want.len(), "{id}: {name} length");
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        let g = g.to_c64();
        let nonfinite =
            !g.re.is_finite() || !g.im.is_finite() || !w.re.is_finite() || !w.im.is_finite();
        if nonfinite {
            // Disabled extrapolation: both are NaN; anything else non-finite must agree exactly.
            assert!(
                (g.re.is_nan() && w.re.is_nan() && g.im.is_nan() == w.im.is_nan())
                    || (g.re == w.re && g.im == w.im),
                "{id}: {name}[{index}] = {g:?}, reference {w:?}"
            );
            continue;
        }
        worst.record(name, id, (g - w).norm(), bound(index));
    }
}

fn check_case<T: Conv>(r: &Row, worst: &mut Worst) {
    let id = r.get("id");
    let x = r.values("x");
    let y: Vec<C64> = r.complex_values("y");
    let y_t: Vec<T> = y.iter().map(|&v| T::make(v)).collect();
    let batch_shape = r.batch_shape();
    let spline =
        CubicSpline::with_options(&x, &y_t, &batch_shape, &bc_type::<T>(r), extrapolate(r))
            .unwrap_or_else(|error| panic!("{id}: {error}"));
    let c_ref = r.complex_values("c");
    let bounds = Bounds::new(r, &y, &c_ref);
    let batch = bounds.batch;
    let query = r.values("query");
    let n_int = x.len() - 1;

    // Coefficients: c3 is y[i] itself, c2..c0 follow the slope bound.
    assert_eq!(spline.degree(), 3, "{id}");
    assert_eq!(
        spline.coefficients().len(),
        c_ref.len(),
        "{id}: coefficient count"
    );
    compare(
        worst,
        "coefficients",
        id,
        spline.coefficients(),
        &c_ref,
        |index| {
            let k = index / (n_int * batch);
            let interval = (index / batch) % n_int;
            if k == 3 {
                // Exactly y[interval]: the same bits, so any bound will do; use rounding of one ulp.
                return EPS * bounds.c_abs[3][interval * batch + index % batch];
            }
            K * EPS
                * (bounds.sigma / bounds.h[interval].powi(2 - k as i32)
                    + bounds.c_abs[k][interval * batch + index % batch])
        },
    );
    let entry_of = |index: usize| index % batch;
    let q_of = |index: usize| query[index / batch];
    for (name, order, key) in [
        ("value", 0, "eval"),
        ("first derivative", 1, "d1"),
        ("second derivative", 2, "d2"),
        ("third derivative", 3, "d3"),
    ] {
        let got = if order == 0 {
            spline.eval(&query)
        } else {
            spline.derivative(order as usize).eval(&query)
        };
        compare(worst, name, id, &got, &r.complex_values(key), |index| {
            bounds.value(q_of(index), order, entry_of(index))
        });
    }
    let anti = spline
        .antiderivative()
        .unwrap_or_else(|error| panic!("{id}: {error}"));
    let x0 = x[0];
    compare(
        worst,
        "antiderivative",
        id,
        &anti.eval(&query),
        &r.complex_values("anti"),
        |index| {
            // The integral from the first knot to the query (either side of it).
            let q = q_of(index);
            bounds.integral(x0.min(q), x0.max(q), entry_of(index))
        },
    );
    if !r.get("a").is_empty() {
        let (a, b): (f64, f64) = (r.get("a").parse().unwrap(), r.get("b").parse().unwrap());
        compare(
            worst,
            "integral",
            id,
            &spline.integrate(a, b),
            &r.complex_values("integral"),
            |entry| bounds.integral(a, b, entry),
        );
    }
}

#[test]
fn scipy_reference_worst_ratios() {
    let mut worst = Worst::default();
    let mut cases = 0;
    for r in rows().iter().filter(|r| r.get("status") == "ok") {
        match r.get("dtype") {
            "real" => check_case::<f64>(r, &mut worst),
            "complex" => check_case::<C64>(r, &mut worst),
            other => panic!("unknown dtype {other}"),
        }
        cases += 1;
    }
    assert!(cases >= 80, "expected the full fixture, got {cases} cases");
    let mut names: Vec<_> = worst.0.iter().collect();
    names.sort_by(|a, b| a.0.cmp(b.0));
    for (name, (ratio, id)) in names {
        eprintln!("worst error / bound ({K} eps units) for {name}: {ratio:.3e} at {id}");
    }
}

fn expected_error(kind: &str, error: &PiecewiseError) -> bool {
    match kind {
        "NotStrictlyIncreasing" => matches!(error, PiecewiseError::NotStrictlyIncreasing { .. }),
        "TooFewKnots" => matches!(error, PiecewiseError::TooFewKnots { .. }),
        "NonFiniteKnot" => matches!(error, PiecewiseError::NonFiniteKnot { .. }),
        "NonFiniteValue" => matches!(error, PiecewiseError::NonFiniteValue { .. }),
        "SampleLength" => matches!(error, PiecewiseError::SampleLength { .. }),
        "PeriodicEndpointMismatch" => {
            matches!(error, PiecewiseError::PeriodicEndpointMismatch { .. })
        }
        other => panic!("unknown expected error {other}"),
    }
}

#[test]
fn scipy_error_cases_are_errors_here_too() {
    let mut seen = 0;
    for r in rows().iter().filter(|r| r.get("status") == "error") {
        let id = r.get("id");
        let x = r.values("x");
        let y = r.complex_values("y");
        let y: Vec<f64> = y.iter().map(|z| z.re).collect();
        let result =
            CubicSpline::with_options(&x, &y, &r.batch_shape(), &bc_type::<f64>(r), extrapolate(r));
        let error = result.err().unwrap_or_else(|| {
            panic!(
                "{id}: SciPy raises {:?} but this succeeded",
                r.get("scipy_error")
            )
        });
        assert!(
            expected_error(r.get("rust_error"), &error),
            "{id}: got {error:?}, expected {}",
            r.get("rust_error")
        );
        // The message is for people: it must be nonempty and name the problem.
        assert!(!error.to_string().is_empty(), "{id}");
        seen += 1;
    }
    assert!(seen >= 8, "{seen} error cases");
}
