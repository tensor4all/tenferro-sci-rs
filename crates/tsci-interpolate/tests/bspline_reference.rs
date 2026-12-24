//! `BSpline` and `make_interp_spline` against the committed SciPy 1.16.3 fixtures.
//!
//! The fixtures are written by `scripts/gen_interpolate_bspline_reference.py` (SciPy commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`, `scipy/interpolate/_bsplines.py` and the compiled helpers
//! it calls). Every row is compared with a bound that follows from the problem, never from the row.
//!
//! # Where the bounds come from
//!
//! One constant, `K = 16`, multiplies `eps` times a *magnitude* in every assertion.
//!
//! * Values and derivatives of a spline with given coefficients: the magnitude is
//!   `sum_j |c_j| * M_j(x, nu)`, where `M_j` is the same de Boor / derivative recursion run on absolute values
//!   (every term of the recursion added in magnitude, see [`abs_basis`]). It is the running-error scale of the
//!   evaluation: both SciPy's C++ and this crate form the same sums, so they agree to a small multiple of
//!   `eps` times it. The recursion is the test's own code, not the crate's.
//! * Coefficients of `derivative(nu)` and `antiderivative(nu)`: the magnitude is the same recurrence on
//!   `|c|` (`(|c[i+1]| + |c[i]|) * k / dt` per level for the derivative, `(i + 1) * sum_{j <= i} |c_j| dt_j / (k + 1)`
//!   per level for the antiderivative, whose cumulative sum has `i + 1` terms).
//! * Integrals: the antiderivative magnitude at the endpoints that the algorithm evaluates, times the number of
//!   periods plus three for periodic integration.
//! * `make_interp_spline` coefficients: two backward-stable banded solves of one system differ by
//!   `|dc| <= eps * K * cond_1(A) * ||c||_1` (norm-wise; the 1-norm condition number of the collocation system
//!   is recorded by the generator from SciPy's own basis evaluation and `numpy.linalg.cond`). The values and
//!   derivatives of the result add the sum of the absolute basis derivatives.
//!
//! * `make_lsq_spline` (normal equations): the matrix `N = A^T W^2 A` and the right-hand side `A^T W^2 y` are assembled
//!   in a different summation order than SciPy's loop (colmat's products per knot interval), so two backward-stable
//!   solves differ by `K eps (cond_1(N) ||c||_1 + ||N^-1||_1 ||A^T W^2 |y| ||_1)`: the first term is the solve, the
//!   second the rounding of the right-hand side. (`A` has nonnegative entries, so the rounding of `N` itself is
//!   covered by `cond_1(N) ||c||_1` as well.) The generator records `cond_1(N)`, `||N^-1||_1` and `||A^T W^2 |y| ||_1`
//!   from SciPy's own basis evaluation and `numpy.linalg`.
//! * `make_lsq_spline` (QR): least-squares perturbation theory (Higham, Accuracy and Stability of Numerical Algorithms,
//!   2nd ed., Theorems 19.10 and 20.1). Givens QR is backward stable column by column, so the computed `c` solves a
//!   problem with `||dA|| <= K eps ||A||` and `||db|| <= K eps ||b||`, `A = W B` (`B` the collocation matrix), `b = W y`; to first order
//!   `||dc||_2 <= K eps (cond_2(A) ||c||_2 + (||b||_2 + cond_2(A) ||r||_2) / sigma_min(A))`, `r = b - A c`, for each
//!   batch entry. The crate is compared with this bound against the mpmath solution, and with twice this bound against
//!   SciPy, whose own QR has the same error. The generator records `cond_2`, `sigma_min`, `||b||` and `||r||`.
//! * `make_smoothing_spline`: for a fixed `lam` SciPy solves a pentadiagonal system `M = X + lam wE` for natural-spline
//!   coefficients `c` by a backward-stable banded LU, so its rounding error is at most `K eps cond_1(M) ||c||_1`. The crate
//!   solves another, better conditioned system (its own error is bounded in `bspline_smoothing_exact.rs`), so the difference
//!   is bounded by SciPy's error. The B-spline coefficients are a fixed linear
//!   map of them with absolute row sums at most `tamp`. With the GCV choice, `lam` is compared within the stopping
//!   tolerance of Brent's bounded method and the coefficients additionally through the sensitivity `||dc/dlam||_1` of the
//!   solution to `lam`, times the observed `|lam - lam_scipy|`.
//!
//! `K` is not derived a priori; it is set from the measured worst ratio over all fixtures, printed by
//! the two tests (run with `--nocapture` to print them), keeping at least a factor 4 of headroom.

use std::collections::HashMap;
use std::path::PathBuf;

use num_complex::Complex;
use tsci_interpolate::{
    make_interp_spline, make_lsq_spline, make_smoothing_spline, smoothing_spline_gcv_lambda,
    BSpline, BSplineError, DesignMatrix, Extrapolate, InterpBc, LsqMethod, Scalar, SplineEnd,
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

    fn ints(&self, key: &str) -> Vec<usize> {
        self.get(key)
            .split(';')
            .filter(|value| !value.is_empty())
            .map(|value| value.parse().unwrap())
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
        self.ints("batch_shape")
    }

    fn is_complex(&self) -> bool {
        ["c_im", "y_im"]
            .iter()
            .any(|key| self.0.get(*key).is_some_and(|cell| !cell.is_empty()))
    }
}

fn read_rows(file: &str) -> Vec<Row> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/bspline")
        .join(file);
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

fn extrapolation(name: &str) -> Option<Extrapolate> {
    match name {
        "default" | "" => None,
        "true" => Some(Extrapolate::Enabled),
        "false" => Some(Extrapolate::Disabled),
        "periodic" => Some(Extrapolate::Periodic),
        other => panic!("unknown extrapolation {other}"),
    }
}

/// The name of a [`BSplineError`] variant (the text before the first field).
fn variant(error: &BSplineError) -> String {
    let debug = format!("{error:?}");
    debug
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap()
        .to_string()
}

// ----------------------------------------------------------------------------------------------
// The test's own error-scale model.

/// The interval `ell` (`k <= ell <= n - 1`, `t[ell] <= x`) and the effective query for `x`, or `None` where
/// the spline is NaN (NaN query, or outside the base interval without extrapolation).
fn locate(t: &[f64], k: usize, x: f64, mode: Extrapolate) -> Option<(f64, usize)> {
    let n = t.len() - k - 1;
    if x.is_nan() {
        return None;
    }
    let (mut x, mut mode) = (x, mode);
    if mode == Extrapolate::Periodic {
        let period = t[n] - t[k];
        let mut m = (x - t[k]) % period;
        if m != 0.0 && m < 0.0 {
            m += period;
        }
        if m.is_nan() {
            return None;
        }
        x = t[k] + m;
        mode = Extrapolate::Disabled;
    }
    if mode == Extrapolate::Disabled && (x < t[k] || x > t[n]) {
        return None;
    }
    let ell = (k..n).rev().find(|&i| t[i] <= x).unwrap_or(k);
    Some((x, ell))
}

/// `M_j(x, nu)` for `j = ell - k ..= ell`: the de Boor recursion (derivative form of the order `nu`) with
/// every term taken in magnitude. Returns `k + 1` values; all zero for `nu > k`.
fn abs_basis(t: &[f64], k: usize, x: f64, ell: usize, nu: usize) -> Vec<f64> {
    if nu > k {
        return vec![0.0; k + 1];
    }
    let mut h: Vec<f64> = vec![0.0; k + 2];
    h[0] = 1.0;
    for j in 1..=(k - nu) {
        let hh = h.clone();
        h[0] = 0.0;
        for n in 1..=j {
            let (xb, xa) = (t[ell + n], t[ell + n - j]);
            if xb == xa {
                h[n] = 0.0;
                continue;
            }
            let w = hh[n - 1].abs() / (xb - xa).abs();
            h[n - 1] += w * (xb - x).abs();
            h[n] = w * (x - xa).abs();
        }
    }
    for j in (k - nu + 1)..=k {
        let hh = h.clone();
        h[0] = 0.0;
        for n in 1..=j {
            let (xb, xa) = (t[ell + n], t[ell + n - j]);
            if xb == xa {
                h[n] = 0.0;
                continue;
            }
            let w = j as f64 * hh[n - 1].abs() / (xb - xa).abs();
            h[n - 1] += w;
            h[n] = w;
        }
    }
    h.truncate(k + 1);
    h
}

/// `sum_j |c_j[entry]| * M_j(x, nu)`: the magnitude of the evaluation of coefficients `scale`
/// (`[row * batch + entry]`) at `x` (the crate's effective query is passed in).
fn magnitude(
    t: &[f64],
    k: usize,
    scale: (&[f64], usize),
    entry: usize,
    x: f64,
    mode: Extrapolate,
    nu: usize,
) -> Option<f64> {
    let (scale, batch) = scale;
    let (xe, ell) = locate(t, k, x, mode)?;
    let m = abs_basis(t, k, xe, ell, nu);
    Some(
        m.iter()
            .enumerate()
            .map(|(a, w)| scale[(ell - k + a) * batch + entry] * w)
            .sum(),
    )
}

/// `sum_j M_j(x, nu)` (the same with all coefficients one).
fn basis_sum(t: &[f64], k: usize, x: f64, mode: Extrapolate, nu: usize) -> Option<f64> {
    let (xe, ell) = locate(t, k, x, mode)?;
    Some(abs_basis(t, k, xe, ell, nu).iter().sum())
}

/// The magnitude recurrence of `derivative(nu)`'s coefficients.
fn derivative_scale(t: &[f64], k: usize, scale: &[f64], batch: usize, nu: usize) -> Vec<f64> {
    let (mut t, mut k, mut s) = (t.to_vec(), k, scale.to_vec());
    for _ in 0..nu {
        let n = t.len() - k - 1;
        let mut next = vec![0.0; (n - 1) * batch];
        for i in 0..n - 1 {
            let dt = t[k + 1 + i] - t[1 + i];
            for e in 0..batch {
                next[i * batch + e] = (s[(i + 1) * batch + e] + s[i * batch + e]) * k as f64 / dt;
            }
        }
        t = t[1..t.len() - 1].to_vec();
        k -= 1;
        s = next;
    }
    s
}

/// The magnitude recurrence of `antiderivative(nu)`'s coefficients.
fn antiderivative_scale(t: &[f64], k: usize, scale: &[f64], batch: usize, nu: usize) -> Vec<f64> {
    let (mut t, mut k, mut s) = (t.to_vec(), k, scale.to_vec());
    for _ in 0..nu {
        let n = t.len() - k - 1;
        let mut next = vec![0.0; (n + 1) * batch];
        for e in 0..batch {
            let mut acc = 0.0;
            for i in 0..n {
                acc += s[i * batch + e] * (t[k + 1 + i] - t[i]);
                next[(i + 1) * batch + e] = (i + 1) as f64 * acc / (k + 1) as f64;
            }
        }
        let mut nt = vec![t[0]];
        nt.extend_from_slice(&t);
        nt.push(*t.last().unwrap());
        t = nt;
        k += 1;
        s = next;
    }
    s
}

/// Worst `error / bound` per quantity class; `ratio > 1` fails.
#[derive(Default)]
struct Worst(HashMap<&'static str, (f64, String)>);

impl Worst {
    fn record(&mut self, name: &'static str, id: &str, error: f64, bound: f64) {
        if error == 0.0 {
            self.0.entry(name).or_insert((0.0, id.to_string()));
            return;
        }
        assert!(bound > 0.0, "{id}: {name}: empty bound for error {error:e}");
        let ratio = error / bound;
        assert!(
            ratio <= 1.0,
            "{id}: {name}: error {error:e} exceeds the bound {bound:e}"
        );
        let entry = self.0.entry(name).or_insert((0.0, id.to_string()));
        if ratio > entry.0 {
            *entry = (ratio, id.to_string());
        }
    }

    fn print(&self, title: &str) {
        let mut names: Vec<_> = self.0.iter().collect();
        names.sort_by_key(|(name, _)| **name);
        eprintln!("worst error / bound ({title}); the bound is K * eps * magnitude with K = {K}:");
        for (name, (ratio, id)) in names {
            eprintln!(
                "  {name:<28} {ratio:.4}  ({id}); in units of eps * magnitude: {:.3}",
                ratio * K
            );
        }
    }
}

/// Compares `got` with SciPy's `want` entry by entry; NaN must sit at the same positions.
fn compare<T: Conv>(
    worst: &mut Worst,
    name: &'static str,
    id: &str,
    got: &[T],
    want: &[T],
    bound: impl Fn(usize) -> Option<f64>,
) {
    assert_eq!(got.len(), want.len(), "{id}: {name}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let (gn, wn) = (g.is_nan(), w.is_nan());
        assert_eq!(gn, wn, "{id}: {name}[{i}]: NaN pattern {g:?} vs {w:?}");
        if gn {
            continue;
        }
        let Some(b) = bound(i) else {
            panic!("{id}: {name}[{i}]: no bound for finite SciPy value {w:?}")
        };
        // equal infinities are equal
        if g == w {
            worst.record(name, id, 0.0, b);
            continue;
        }
        worst.record(name, id, (g - w).abs(), K * EPS * b);
    }
}

fn convert<T: Conv>(values: &[C64]) -> Vec<T> {
    values.iter().map(|&v| T::make(v)).collect()
}

fn abs_vec<T: Conv>(values: &[T]) -> Vec<f64> {
    values.iter().map(|v| v.abs()).collect()
}

// ----------------------------------------------------------------------------------------------
// spline.csv

fn check_spline_row<T: Conv>(worst: &mut Worst, r: &Row) {
    let id = r.get("id").to_string();
    let op = r.get("op");
    let k: usize = r.get("k").parse().unwrap();
    let t = r.values("t");
    let batch_shape = r.batch_shape();
    let batch: usize = batch_shape.iter().product();
    let own_mode = extrapolation(r.get("extrapolate")).unwrap();
    let status_ok = r.get("status") == "ok";

    if op == "basis_element" {
        let want_c: Vec<f64> = r.values("out_c_re");
        let b = BSpline::<T>::basis_element(&t, own_mode).unwrap();
        assert_eq!(b.degree(), k, "{id}");
        assert_eq!(b.knots(), r.values("out_t").as_slice(), "{id}: knots");
        let n = b.knots().len() - k - 1;
        let got: Vec<f64> = b.coefficients().iter().map(|c| c.re()).collect();
        assert_eq!(&got[..], &want_c[..n], "{id}: coefficients");
        assert!(want_c[n..].iter().all(|&v| v == 0.0), "{id}: padding");
        let q = r.values("query");
        let want: Vec<T> = convert(&r.complex_values("out"));
        let out = b.eval(&q);
        let scale = vec![1.0; n];
        compare(worst, "basis_element value", &id, &out, &want, |i| {
            magnitude(b.knots(), k, (&scale, 1), 0, q[i], own_mode, 0)
        });
        return;
    }
    if op == "design_matrix" {
        let q = r.values("query");
        let mode = extrapolation(r.get("call_extrapolate")).unwrap();
        let result = DesignMatrix::new(&q, &t, k, mode);
        if !status_ok {
            let error = result.expect_err(&id);
            assert_eq!(variant(&error), r.get("rust_error"), "{id}: {error}");
            return;
        }
        let dm = result.unwrap_or_else(|e| panic!("{id}: {e}"));
        let want = r.values("out_re");
        let (data, indices, indptr) = dm.to_csr();
        let (want_idx, want_ptr) = r.get("out_idx").split_once('|').unwrap();
        let parse = |s: &str| -> Vec<usize> { s.split(';').map(|v| v.parse().unwrap()).collect() };
        assert_eq!(indices, parse(want_idx), "{id}: indices");
        assert_eq!(indptr, parse(want_ptr), "{id}: indptr");
        assert_eq!(dm.ncols(), t.len() - k - 1, "{id}");
        assert_eq!(dm.nrows(), q.len(), "{id}");
        let sums: Vec<f64> = q
            .iter()
            .map(|&x| {
                let eff = if mode == Extrapolate::Periodic {
                    Extrapolate::Periodic
                } else {
                    Extrapolate::Enabled
                };
                basis_sum(&t, k, x, eff, 0).unwrap()
            })
            .collect();
        compare(worst, "design_matrix", &id, &data, &want, |i| {
            Some(sums[i / (k + 1)])
        });
        return;
    }

    let c: Vec<T> = convert(&r.complex_values("c"));
    let n_rows = c.len() / batch.max(1);
    let spline = BSpline::<T>::new(&t, &c, &batch_shape, k, own_mode);
    if op == "new" {
        let error = spline.expect_err(&id);
        assert!(!status_ok, "{id}");
        assert_eq!(variant(&error), r.get("rust_error"), "{id}: {error}");
        return;
    }
    let spline = spline.unwrap_or_else(|e| panic!("{id}: {e}"));
    assert_eq!(spline.degree(), k);
    assert_eq!(spline.extrapolate(), own_mode);
    let n = t.len() - k - 1;
    assert!(n_rows >= n, "{id}");
    // SciPy keeps extra coefficient rows; only the first `n` are data
    let c_abs = abs_vec(&c[..n * batch]);
    let nu: usize = r.get("nu").parse().unwrap_or(0);
    let q = r.values("query");
    let call = extrapolation(r.get("call_extrapolate"));

    match op {
        "eval" => {
            let mode = call.unwrap_or(own_mode);
            let want: Vec<T> = convert(&r.complex_values("out"));
            let got = spline.eval_with(&q, nu, call);
            compare(worst, "eval", &id, &got, &want, |i| {
                magnitude(&t, k, (&c_abs, batch), i % batch, q[i / batch], mode, nu)
            });
        }
        "derivative" => {
            let result = spline.derivative(nu);
            if !status_ok {
                let error = result.expect_err(&id);
                assert_eq!(variant(&error), r.get("rust_error"), "{id}: {error}");
                return;
            }
            let d = result.unwrap_or_else(|e| panic!("{id}: {e}"));
            assert_eq!(d.knots(), r.values("out_t").as_slice(), "{id}: knots");
            assert_eq!(d.degree(), k - nu, "{id}");
            assert_eq!(d.extrapolate(), own_mode, "{id}");
            let want_c: Vec<T> = convert(&r.complex_values("out_c"));
            let scale = derivative_scale(&t, k, &c_abs, batch, nu);
            compare(
                worst,
                "derivative coefficients",
                &id,
                d.coefficients(),
                &want_c,
                |i| Some(scale[i]),
            );
            let want: Vec<T> = convert(&r.complex_values("out"));
            let got = d.eval(&q);
            compare(worst, "derivative value", &id, &got, &want, |i| {
                magnitude(
                    d.knots(),
                    d.degree(),
                    (&scale, batch),
                    i % batch,
                    q[i / batch],
                    own_mode,
                    0,
                )
            });
        }
        "antiderivative" => {
            let a = spline.antiderivative(nu);
            assert_eq!(a.knots(), r.values("out_t").as_slice(), "{id}: knots");
            assert_eq!(a.degree(), k + nu, "{id}");
            let expect_mode = if own_mode == Extrapolate::Periodic {
                Extrapolate::Disabled
            } else {
                own_mode
            };
            assert_eq!(a.extrapolate(), expect_mode, "{id}");
            let want_c: Vec<T> = convert(&r.complex_values("out_c"));
            let scale = antiderivative_scale(&t, k, &c_abs, batch, nu);
            compare(
                worst,
                "antiderivative coefficients",
                &id,
                a.coefficients(),
                &want_c,
                |i| Some(scale[i]),
            );
            let want: Vec<T> = convert(&r.complex_values("out"));
            let got = a.eval(&q);
            compare(worst, "antiderivative value", &id, &got, &want, |i| {
                magnitude(
                    a.knots(),
                    a.degree(),
                    (&scale, batch),
                    i % batch,
                    q[i / batch],
                    expect_mode,
                    0,
                )
            });
        }
        "integrate" => {
            let (lo, hi): (f64, f64) = (r.get("a").parse().unwrap(), r.get("b").parse().unwrap());
            let mode = call.unwrap_or(own_mode);
            let want: Vec<T> = convert(&r.complex_values("out"));
            let got = spline.integrate(lo, hi, call);
            let scale = antiderivative_scale(&t, k, &c_abs, batch, 1);
            let (ts, te) = (t[k], t[n]);
            let (a, b) = if hi < lo { (hi, lo) } else { (lo, hi) };
            // the points whose antiderivative values the algorithm differences
            let mut points: Vec<(f64, Extrapolate)> = match mode {
                Extrapolate::Enabled => vec![(a, Extrapolate::Enabled), (b, Extrapolate::Enabled)],
                Extrapolate::Disabled => {
                    vec![
                        (a.max(ts), Extrapolate::Disabled),
                        (b.min(te), Extrapolate::Disabled),
                    ]
                }
                Extrapolate::Periodic => vec![
                    (a, Extrapolate::Periodic),
                    (b, Extrapolate::Periodic),
                    (ts, Extrapolate::Disabled),
                    (te, Extrapolate::Disabled),
                ],
                _ => unreachable!(),
            };
            points.retain(|(x, _)| x.is_finite());
            let periods = if mode == Extrapolate::Periodic {
                ((b - a) / (te - ts)).floor() + 3.0
            } else {
                1.0
            };
            let anti_t: Vec<f64> = {
                let mut nt = vec![t[0]];
                nt.extend_from_slice(&t);
                nt.push(*t.last().unwrap());
                nt
            };
            compare(worst, "integral", &id, &got, &want, |i| {
                let mut sum = 0.0;
                for &(x, m) in &points {
                    let x_in = if m == Extrapolate::Disabled {
                        x.clamp(ts, te)
                    } else {
                        x
                    };
                    sum += magnitude(&anti_t, k + 1, (&scale, batch), i, x_in, m, 0).unwrap_or(0.0);
                }
                Some(periods * sum)
            });
        }
        other => panic!("{id}: unknown op {other}"),
    }
}

#[test]
fn spline_rows_match_scipy() {
    let rows = read_rows("spline.csv");
    let mut worst = Worst::default();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for r in &rows {
        *counts.entry(r.get("op").to_string()).or_default() += 1;
        if r.is_complex() {
            check_spline_row::<C64>(&mut worst, r);
        } else {
            check_spline_row::<f64>(&mut worst, r);
        }
    }
    let mut counts: Vec<_> = counts.into_iter().collect();
    counts.sort();
    eprintln!("spline.csv: {} rows checked: {counts:?}", rows.len());
    worst.print("spline.csv");
}

// ----------------------------------------------------------------------------------------------
// interp.csv

fn side<T: Conv>(r: &Row, tag: &str) -> SplineEnd<T> {
    match r.get(&format!("bc{tag}_kind")) {
        "none" => SplineEnd::Free,
        "clamped" => SplineEnd::Clamped,
        "natural" => SplineEnd::Natural,
        "derivs" => {
            let ords = r.ints(&format!("bc{tag}_ord"));
            let vals: Vec<T> = convert(&r.complex_values(&format!("bc{tag}")));
            let per = vals.len() / ords.len();
            SplineEnd::Derivatives(
                ords.iter()
                    .enumerate()
                    .map(|(i, &o)| (o, vals[i * per..(i + 1) * per].to_vec()))
                    .collect(),
            )
        }
        other => panic!("unknown end kind {other}"),
    }
}

fn check_interp_row<T: Conv>(worst: &mut Worst, r: &Row) {
    let id = r.get("id").to_string();
    let k: usize = r.get("k").parse().unwrap();
    let x = r.values("x");
    let batch_shape = r.batch_shape();
    let batch: usize = batch_shape.iter().product();
    let y: Vec<T> = convert(&r.complex_values("y"));
    let t_in = r.values("t_in");
    let bc = match r.get("bc_kind") {
        "default" => InterpBc::NotAKnot,
        "periodic" => InterpBc::Periodic,
        "ends" => InterpBc::Ends {
            left: side::<T>(r, "l"),
            right: side::<T>(r, "r"),
        },
        other => panic!("unknown bc {other}"),
    };
    let t = if t_in.is_empty() {
        None
    } else {
        Some(t_in.as_slice())
    };
    let result = make_interp_spline(&x, &y, &batch_shape, k, t, &bc);
    if r.get("status") == "error" {
        if r.get("rust_error") == "none" {
            // only SciPy fails here; `smoothing_exact.csv` has such fits with high-precision references
            let spl = result.unwrap_or_else(|e| panic!("{id}: {e}"));
            assert!(spl.coefficients().iter().all(|c| c.is_finite()), "{id}");
            return;
        }
        let error = result.expect_err(&id);
        assert_eq!(variant(&error), r.get("rust_error"), "{id}: {error}");
        return;
    }
    let spl = result.unwrap_or_else(|e| panic!("{id}: {e}"));
    let want_t = r.values("out_t");
    assert_eq!(spl.knots().len(), want_t.len(), "{id}: knot count");
    let t_scale = want_t.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (&g, &w)) in spl.knots().iter().zip(&want_t).enumerate() {
        worst.record("interp knots", &id, (g - w).abs(), K * EPS * t_scale);
        let _ = i;
    }
    let want_c: Vec<T> = convert(&r.complex_values("out_c"));
    let nt = want_t.len() - k - 1;
    assert_eq!(
        spl.coefficients().len(),
        nt * batch,
        "{id}: coefficient count"
    );
    assert_eq!(want_c.len(), nt * batch, "{id}: fixture coefficient count");
    let cond: f64 = r.get("cond1").parse().unwrap();
    // ||c||_1 per batch entry
    let c1: Vec<f64> = (0..batch)
        .map(|e| (0..nt).map(|i| want_c[i * batch + e].abs()).sum())
        .collect();
    compare(
        worst,
        "interp coefficients",
        &id,
        spl.coefficients(),
        &want_c,
        |i| Some(cond * c1[i % batch]),
    );
    let q = r.values("query");
    let nu_max: usize = r.get("nu_max").parse().unwrap();
    let want: Vec<T> = convert(&r.complex_values("eval"));
    let mode = spl.extrapolate();
    let block = q.len() * batch;
    assert_eq!(want.len(), (nu_max + 1) * block, "{id}");
    for nu in 0..=nu_max {
        let got = spl.eval_with(&q, nu, None);
        compare(
            worst,
            "interp values",
            &id,
            &got,
            &want[nu * block..(nu + 1) * block],
            |i| {
                // |dc| <= K eps cond ||c||_1 each, summed against the absolute basis (the `K` is applied by `compare`)
                basis_sum(spl.knots(), k, q[i / batch], mode, nu).map(|s| s * cond * c1[i % batch])
            },
        );
    }
}

#[test]
fn interp_rows_match_scipy() {
    let rows = read_rows("interp.csv");
    let mut worst = Worst::default();
    let (mut ok, mut errors) = (0, 0);
    for r in &rows {
        if r.get("status") == "error" {
            errors += 1;
        } else {
            ok += 1;
        }
        if r.is_complex() {
            check_interp_row::<C64>(&mut worst, r);
        } else {
            check_interp_row::<f64>(&mut worst, r);
        }
    }
    eprintln!(
        "interp.csv: {} rows checked ({ok} results, {errors} errors)",
        rows.len()
    );
    worst.print("interp.csv");
}

// ----------------------------------------------------------------------------------------------
// lsq.csv and smoothing.csv

fn check_lsq_row<T: Conv>(worst: &mut Worst, r: &Row) {
    let id = r.get("id").to_string();
    assert_eq!(r.get("method"), "norm-eq", "{id}");
    let k: usize = r.get("k").parse().unwrap();
    let x = r.values("x");
    let t = r.values("t");
    let w = r.values("w");
    let batch_shape = r.batch_shape();
    let batch: usize = batch_shape.iter().product();
    let y: Vec<T> = convert(&r.complex_values("y"));
    let result = make_lsq_spline(
        &x,
        &y,
        &batch_shape,
        &t,
        k,
        if w.is_empty() { None } else { Some(&w) },
        LsqMethod::NormalEquations,
    );
    if r.get("status") == "error" {
        let error = result.expect_err(&id);
        assert_eq!(variant(&error), r.get("rust_error"), "{id}: {error}");
        return;
    }
    let spl = result.unwrap_or_else(|e| panic!("{id}: {e}"));
    assert_eq!(spl.knots(), t.as_slice(), "{id}: the knots are the input");
    assert_eq!(spl.degree(), k, "{id}");
    let nt = t.len() - k - 1;
    let want_c: Vec<T> = convert(&r.complex_values("out_c"));
    assert_eq!(
        spl.coefficients().len(),
        nt * batch,
        "{id}: coefficient count"
    );
    assert_eq!(want_c.len(), nt * batch, "{id}: fixture coefficient count");
    let (cond, ninv) = (
        r.get("cond1").parse::<f64>().unwrap(),
        r.get("ninv1").parse::<f64>().unwrap(),
    );
    let rhs_abs = r.values("rhs_abs1");
    assert_eq!(rhs_abs.len(), batch, "{id}");
    let c1: Vec<f64> = (0..batch)
        .map(|e| (0..nt).map(|i| want_c[i * batch + e].abs()).sum())
        .collect();
    let scale: Vec<f64> = (0..batch)
        .map(|e| cond * c1[e] + ninv * rhs_abs[e])
        .collect();
    compare(
        worst,
        "lsq coefficients",
        &id,
        spl.coefficients(),
        &want_c,
        |i| Some(scale[i % batch]),
    );
    let q = r.values("query");
    let nu_max: usize = r.get("nu_max").parse().unwrap();
    let want: Vec<T> = convert(&r.complex_values("eval"));
    let mode = spl.extrapolate();
    let block = q.len() * batch;
    assert_eq!(want.len(), (nu_max + 1) * block, "{id}");
    for nu in 0..=nu_max {
        let got = spl.eval_with(&q, nu, None);
        compare(
            worst,
            "lsq values",
            &id,
            &got,
            &want[nu * block..(nu + 1) * block],
            |i| basis_sum(spl.knots(), k, q[i / batch], mode, nu).map(|s| s * scale[i % batch]),
        );
    }
}

#[test]
fn lsq_rows_match_scipy() {
    let rows = read_rows("lsq.csv");
    let mut worst = Worst::default();
    let (mut ok, mut errors) = (0, 0);
    for r in &rows {
        if r.get("status") == "error" {
            errors += 1;
        } else {
            ok += 1;
        }
        if r.is_complex() {
            check_lsq_row::<C64>(&mut worst, r);
        } else {
            check_lsq_row::<f64>(&mut worst, r);
        }
    }
    eprintln!(
        "lsq.csv: {} rows checked ({ok} results, {errors} errors)",
        rows.len()
    );
    worst.print("lsq.csv");
}

fn check_qr_row<T: Conv>(worst: &mut Worst, r: &Row) {
    let id = r.get("id").to_string();
    assert_eq!(r.get("method"), "qr", "{id}");
    let k: usize = r.get("k").parse().unwrap();
    let x = r.values("x");
    let t = r.values("t");
    let w = r.values("w");
    let batch_shape = r.batch_shape();
    let batch: usize = batch_shape.iter().product();
    let y: Vec<T> = convert(&r.complex_values("y"));
    let weights = if w.is_empty() { None } else { Some(&w[..]) };
    let result = make_lsq_spline(&x, &y, &batch_shape, &t, k, weights, LsqMethod::Qr);
    if r.get("status") == "error" {
        let error = result.expect_err(&id);
        assert_eq!(variant(&error), r.get("rust_error"), "{id}: {error}");
        return;
    }
    let spl = result.unwrap_or_else(|e| panic!("{id}: {e}"));
    assert_eq!(spl.knots(), t.as_slice(), "{id}: the knots are the input");
    assert_eq!(spl.degree(), k, "{id}");
    let nt = t.len() - k - 1;
    let exact: Vec<T> = convert(&r.complex_values("exact_c"));
    let scipy: Vec<T> = convert(&r.complex_values("out_c"));
    assert_eq!(spl.coefficients().len(), nt * batch, "{id}");
    assert_eq!(exact.len(), nt * batch, "{id}");
    let cond: f64 = r.get("cond2").parse().unwrap();
    let smin: f64 = r.get("smin").parse().unwrap();
    let (bnorm, rnorm) = (r.values("bnorm"), r.values("rnorm"));
    assert_eq!((bnorm.len(), rnorm.len()), (batch, batch), "{id}");
    // the bound is first order in `K eps cond`
    assert!(K * EPS * cond < 1e-2, "{id}: cond {cond:e}");
    let scale: Vec<f64> = (0..batch)
        .map(|e| {
            let cnorm = (0..nt)
                .map(|i| exact[i * batch + e].abs().powi(2))
                .sum::<f64>()
                .sqrt();
            cond * cnorm + (bnorm[e] + cond * rnorm[e]) / smin
        })
        .collect();
    compare(
        worst,
        "qr coefficients vs mpmath",
        &id,
        spl.coefficients(),
        &exact,
        |i| Some(scale[i % batch]),
    );
    compare(
        worst,
        "qr coefficients vs SciPy",
        &id,
        spl.coefficients(),
        &scipy,
        |i| Some(2.0 * scale[i % batch]),
    );
    let q = r.values("query");
    let nu_max: usize = r.get("nu_max").parse().unwrap();
    let want: Vec<T> = convert(&r.complex_values("eval"));
    let mode = spl.extrapolate();
    let block = q.len() * batch;
    assert_eq!(want.len(), (nu_max + 1) * block, "{id}");
    for nu in 0..=nu_max {
        let got = spl.eval_with(&q, nu, None);
        compare(
            worst,
            "qr values vs SciPy",
            &id,
            &got,
            &want[nu * block..(nu + 1) * block],
            |i| {
                basis_sum(spl.knots(), k, q[i / batch], mode, nu)
                    .map(|s| 2.0 * s * scale[i % batch])
            },
        );
    }
}

#[test]
fn lsq_qr_rows_match_scipy_and_mpmath() {
    let rows = read_rows("lsq_qr.csv");
    let mut worst = Worst::default();
    let (mut ok, mut errors) = (0, 0);
    for r in &rows {
        if r.get("status") == "error" {
            errors += 1;
        } else {
            ok += 1;
        }
        if r.is_complex() {
            check_qr_row::<C64>(&mut worst, r);
        } else {
            check_qr_row::<f64>(&mut worst, r);
        }
    }
    eprintln!(
        "lsq_qr.csv: {} rows checked ({ok} results, {errors} errors)",
        rows.len()
    );
    worst.print("lsq_qr.csv");
}

/// The largest coefficient error of `method` against the mpmath solution of an `lsq_qr.csv` row.
fn coefficient_error<T: Conv>(r: &Row, method: LsqMethod) -> f64 {
    let w = r.values("w");
    let y: Vec<T> = convert(&r.complex_values("y"));
    let spl = make_lsq_spline(
        &r.values("x"),
        &y,
        &r.batch_shape(),
        &r.values("t"),
        r.get("k").parse().unwrap(),
        if w.is_empty() { None } else { Some(&w) },
        method,
    )
    .unwrap_or_else(|e| panic!("{}: {method:?}: {e}", r.get("id")));
    let exact: Vec<T> = convert(&r.complex_values("exact_c"));
    spl.coefficients()
        .iter()
        .zip(&exact)
        .map(|(&got, &want)| (got - want).abs())
        .fold(0.0, f64::max)
}

#[test]
fn lsq_qr_is_more_accurate_than_the_normal_equations_on_ill_conditioned_fits() {
    let rows = read_rows("lsq_qr.csv");
    let mut checked = 0;
    for r in rows.iter().filter(|r| r.get("gain") == "1") {
        let (qr, normal) = if r.is_complex() {
            (
                coefficient_error::<C64>(r, LsqMethod::Qr),
                coefficient_error::<C64>(r, LsqMethod::NormalEquations),
            )
        } else {
            (
                coefficient_error::<f64>(r, LsqMethod::Qr),
                coefficient_error::<f64>(r, LsqMethod::NormalEquations),
            )
        };
        eprintln!(
            "{}: cond_2 {}, error qr {qr:e}, normal equations {normal:e}",
            r.get("id"),
            r.get("cond2")
        );
        // the expected ratio is of the order of cond_2, at least 2e5 on these fits
        assert!(
            100.0 * qr <= normal,
            "{}: {qr:e} vs {normal:e}",
            r.get("id")
        );
        checked += 1;
    }
    assert_eq!(checked, 7, "gain rows");
}

#[test]
fn lsq_qr_rank_deficiency_names_the_coefficient_and_an_empty_batch_solves_nothing() {
    let fit = |x: &[f64], t: &[f64], k: usize| {
        let y = vec![1.0; x.len()];
        make_lsq_spline(x, &y, &[], t, k, None, LsqMethod::Qr)
    };
    // no point in the first knot interval
    assert_eq!(
        fit(&[2.5, 3.0], &[0.0, 0.0, 1.0, 2.0, 3.0, 3.0], 1).unwrap_err(),
        BSplineError::RankDeficient { column: 0 }
    );
    assert_eq!(
        fit(&[0.5, 0.5, 0.5], &[0.0, 0.0, 1.0, 1.0], 1).unwrap_err(),
        BSplineError::RankDeficient { column: 1 }
    );
    let t = [0.0, 0.0, 1.0, 2.0, 3.0, 3.0];
    assert_eq!(
        fit(&[0.1, 0.2, 0.3, 0.4, 2.5], &t, 1).unwrap_err(),
        BSplineError::RankDeficient { column: 3 }
    );
    // the Schoenberg-Whitney condition holds, but the second coefficient is 1 / 1e-320
    assert_eq!(
        make_lsq_spline(
            &[0.0, 1e-320],
            &[0.0, 1.0],
            &[],
            &[0.0, 0.0, 1.0, 1.0],
            1,
            None,
            LsqMethod::Qr
        )
        .unwrap_err(),
        BSplineError::RankDeficient { column: 1 }
    );
    let empty = make_lsq_spline::<f64>(
        &[0.5, 0.5],
        &[],
        &[0],
        &[0.0, 0.0, 1.0, 1.0],
        1,
        None,
        LsqMethod::Qr,
    )
    .unwrap();
    assert!(empty.coefficients().is_empty());
}

/// The tolerance on a GCV `lam`: Brent's stopping rule plus the flatness of the criterion.
///
/// Brent's bounded method stops with a bracket whose half-width is at most `2 tol1`, `tol1 = sqrt(2.2e-16) lam + xatol / 3`
/// (`xatol = 1e-5`), around its estimate; two runs that follow the same path stop at points within four times `tol1`.
/// The runs can leave the common path, though: the criterion is evaluated with rounding noise `nu = K eps kappa f`
/// (`kappa` the larger condition number of the two banded systems it solves, `f` its value at the minimum), and
/// evaluations that differ by less than `nu` cannot be ordered. Any `lam` with `f(lam) - f(lam*) <= nu` can then be
/// returned, which is `|lam - lam*| <= sqrt(nu / curv)` for the curvature `curv = f''(lam*) / 2` that the generator
/// measures on SciPy's own criterion.
fn lambda_tolerance(lam_scipy: f64, f: f64, curvature: f64, kappa: f64) -> f64 {
    let brent = 4.0 * (1.483_239_697_419_132_6e-8 * lam_scipy.abs() + 1e-5 / 3.0);
    brent + (K * EPS * kappa * f / curvature).sqrt()
}

fn check_smoothing_row(worst: &mut Worst, r: &Row) {
    let id = r.get("id").to_string();
    let x = r.values("x");
    let y = r.values("y");
    let w = r.values("w");
    let lam_in = r.values("lam_in");
    let batch_shape = r.batch_shape();
    let batch: usize = batch_shape.iter().product();
    let w_opt = if w.is_empty() {
        None
    } else {
        Some(w.as_slice())
    };
    let lam = lam_in.first().copied();
    let result = make_smoothing_spline(&x, &y, &batch_shape, w_opt, lam);
    if r.get("status") == "error" {
        if r.get("rust_error") == "none" {
            // only SciPy fails here; `smoothing_exact.csv` has such fits with high-precision references
            let spl = result.unwrap_or_else(|e| panic!("{id}: {e}"));
            assert!(spl.coefficients().iter().all(|c| c.is_finite()), "{id}");
            return;
        }
        let error = result.expect_err(&id);
        assert_eq!(variant(&error), r.get("rust_error"), "{id}: {error}");
        return;
    }
    let spl = result.unwrap_or_else(|e| panic!("{id}: {e}"));
    let want_t = r.values("out_t");
    assert_eq!(spl.knots(), want_t.as_slice(), "{id}: knots");
    assert_eq!(spl.degree(), 3, "{id}");
    let n = x.len();
    let want_c = r.values("out_c");
    assert_eq!(spl.coefficients().len(), (n + 2) * batch, "{id}");
    assert_eq!(want_c.len(), (n + 2) * batch, "{id}");
    // the observed difference of the GCV lam, per batch entry
    let lam_scipy = r.values("lam_out");
    let (gcv_f, gcv_curv, gcv_kappa) = (
        r.values("gcv_f"),
        r.values("gcv_curv"),
        r.values("gcv_kappa"),
    );
    let mut dlam = vec![0.0; batch];
    if lam.is_none() {
        let got = smoothing_spline_gcv_lambda(&x, &y, &batch_shape, w_opt)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(got.len(), batch, "{id}");
        assert_eq!(lam_scipy.len(), batch, "{id}");
        for e in 0..batch {
            dlam[e] = (got[e] - lam_scipy[e]).abs();
            let tolerance = lambda_tolerance(lam_scipy[e], gcv_f[e], gcv_curv[e], gcv_kappa[e]);
            worst.record("gcv lambda", &id, dlam[e], tolerance);
        }
    }
    let (cond, c1, dc1) = (r.values("cond1"), r.values("c1"), r.values("dc_dlam1"));
    let tamp: f64 = r.get("tamp").parse().unwrap();
    // |dc| <= tamp (K eps cond ||c||_1 + ||dc/dlam||_1 |dlam|), per batch entry; `compare` multiplies by K eps
    let scale: Vec<f64> = (0..batch)
        .map(|e| tamp * (cond[e] * c1[e] + dc1[e] * dlam[e] / (K * EPS)))
        .collect();
    compare(
        worst,
        "smoothing coefficients",
        &id,
        spl.coefficients(),
        &want_c,
        |i| Some(scale[i % batch]),
    );
    let q = r.values("query");
    let want = r.values("eval");
    let block = q.len() * batch;
    assert_eq!(want.len(), 4 * block, "{id}");
    let mode = spl.extrapolate();
    for nu in 0..4 {
        let got = spl.eval_with(&q, nu, None);
        compare(
            worst,
            "smoothing values",
            &id,
            &got,
            &want[nu * block..(nu + 1) * block],
            |i| basis_sum(spl.knots(), 3, q[i / batch], mode, nu).map(|s| s * scale[i % batch]),
        );
    }
}

#[test]
fn smoothing_rows_match_scipy() {
    let rows = read_rows("smoothing.csv");
    let mut worst = Worst::default();
    let (mut ok, mut errors, mut gcv) = (0, 0, 0);
    for r in &rows {
        if r.get("status") == "error" {
            errors += 1;
        } else {
            ok += 1;
            if r.get("lam_in").is_empty() {
                gcv += 1;
            }
        }
        check_smoothing_row(&mut worst, r);
    }
    eprintln!(
        "smoothing.csv: {} rows checked ({ok} results, {gcv} of them with the GCV lam, {errors} errors)",
        rows.len()
    );
    worst.print("smoothing.csv");
}
