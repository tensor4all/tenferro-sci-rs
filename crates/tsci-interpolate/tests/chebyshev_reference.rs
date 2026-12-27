//! `ChebyshevSeries` against the reference data in `tests/data/chebyshev` (mpmath and NumPy, written by
//! `scripts/gen_interpolate_chebyshev_reference.py`). The tolerances are derived in that directory's README.

use std::collections::HashMap;

use tsci_interpolate::{
    c64, chebyshev_lobatto_points, ChebyshevConfig, ChebyshevError, ChebyshevSeries, Scalar,
};

const EPS: f64 = f64::EPSILON;

struct Row(HashMap<String, String>);

impl Row {
    fn s(&self, key: &str) -> &str {
        &self.0[key]
    }
    fn vec(&self, key: &str) -> Vec<f64> {
        self.s(key).split(';').map(|v| v.parse().unwrap()).collect()
    }
    fn num(&self, key: &str) -> f64 {
        self.s(key).parse().unwrap()
    }
    fn complex(&self, key: &str) -> Vec<c64> {
        let (re, im) = (
            self.vec(&format!("{key}_re")),
            self.vec(&format!("{key}_im")),
        );
        assert_eq!(re.len(), im.len());
        re.into_iter()
            .zip(im)
            .map(|(r, i)| c64::new(r, i))
            .collect()
    }
}

fn rows(file: &str) -> Vec<Row> {
    let path = format!("{}/tests/data/chebyshev/{file}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    lines
        .map(|l| {
            let cells: Vec<&str> = l.split(',').collect();
            assert_eq!(cells.len(), header.len());
            Row(header
                .iter()
                .zip(cells)
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect())
        })
        .collect()
}

/// The functions of the generator, as complex numbers.
fn function(id: &str) -> fn(f64) -> c64 {
    match id {
        "exp" | "exp_shifted" => |x| c64::new(x.exp(), 0.0),
        "runge" => |x| c64::new(1.0 / (1.0 + 25.0 * x * x), 0.0),
        "sin50" => |x| c64::new((50.0 * x).sin(), 0.0),
        "pole" => |x| c64::new(1.0 / (x - 1.01), 0.0),
        "cis10" => |x| c64::new((10.0 * x).cos(), (10.0 * x).sin()),
        "sin_far" => |x| c64::new(x.sin(), 0.0),
        "cos_long" => |x| c64::new((3.0 * (x / 1e300)).cos(), 0.0),
        "exp_short" => |x| c64::new((x * 2f64.powi(1000)).exp(), 0.0),
        "exp_short_shifted" => |x| c64::new(((x - 1.0) * 2f64.powi(30)).exp(), 0.0),
        _ => panic!("unknown function {id}"),
    }
}

fn largest(v: &[c64]) -> f64 {
    v.iter().map(|v| v.norm()).fold(0.0, f64::max)
}

/// One reference function and the error model of the README.
struct Case {
    id: String,
    a: f64,
    b: f64,
    grid_degree: usize,
    grid_coef: Vec<c64>,
    coef: Vec<c64>,
    x: Vec<f64>,
    f: Vec<c64>,
    df: Vec<c64>,
    int: Vec<c64>,
    integral: c64,
}

impl Case {
    fn new(row: &Row) -> Self {
        Self {
            id: row.s("id").into(),
            a: row.num("a"),
            b: row.num("b"),
            grid_degree: row.s("grid_degree").parse().unwrap(),
            grid_coef: row.complex("grid_coef"),
            coef: row.complex("coef"),
            x: row.vec("x"),
            f: row.complex("f"),
            df: row.complex("df"),
            int: row.complex("int"),
            integral: row.complex("integral")[0],
        }
    }

    fn half(&self) -> f64 {
        self.b / 2.0 - self.a / 2.0
    }
    fn far(&self) -> f64 {
        self.a.abs().max(self.b.abs())
    }
    fn t(&self, x: f64) -> f64 {
        ((x / 2.0 - self.a / 2.0) - (self.b / 2.0 - x / 2.0)) / self.half()
    }

    /// Error of one coefficient from the samples and the transform on a grid of degree `n`.
    fn coefficient_error(&self, n: usize) -> f64 {
        let (v, d) = (largest(&self.f), largest(&self.df));
        let sample = EPS * (2.0 * v + 5.0 * d * self.far());
        (2.0 * ((n + 1) as f64).sqrt() + 2.0) * EPS * v + 2.0 * sample
    }

    /// `sum |c_k| w(k)` over the coefficients above `degree`.
    fn tail(&self, degree: usize, w: impl Fn(f64) -> f64) -> f64 {
        self.coef
            .iter()
            .enumerate()
            .skip(degree + 1)
            .map(|(k, c)| c.norm() * w(k as f64))
            .sum()
    }

    fn sum(&self, w: impl Fn(f64) -> f64) -> f64 {
        self.coef[0].norm() * w(0.0) + self.tail(0, w)
    }

    /// Checks values, derivative, antiderivative and integral of a series that should have the given degree and come from a grid
    /// of degree `n`. Returns the largest error as a fraction of its bound.
    fn check<T: Scalar>(
        &self,
        s: &ChebyshevSeries<T>,
        degree: usize,
        n: usize,
    ) -> Result<f64, String> {
        let per_coefficient = self.coefficient_error(n);
        let root = 2.0 * ((degree + 1) as f64).sqrt();
        let half = self.half();
        let move_t = 4.0 * EPS * (self.far() / half).max(1.0);
        let derivative = s.derivative(1).unwrap();
        let antiderivative = s.antiderivative().unwrap();
        let (f, df, int) = (
            s.eval(&self.x).unwrap(),
            derivative.eval(&self.x).unwrap(),
            antiderivative.eval(&self.x).unwrap(),
        );
        let mut worst: f64 = 0.0;
        let mut check = |what: &str, x: f64, got: T, want: c64, bound: f64| {
            let error = (got.to_c64() - want).norm();
            worst = worst.max(error / bound);
            if error <= bound {
                Ok(())
            } else {
                Err(format!(
                    "{} {what} at {x}: {got:?} vs {want}, error {error:e} > {bound:e}",
                    self.id
                ))
            }
        };
        for (i, &x) in self.x.iter().enumerate() {
            let t = self.t(x);
            let s2 = (1.0 - t * t).max(0.0);
            let first = |k: f64| (k * k).min(k / s2.sqrt()); // |T_k'|
            let second = |k: f64| (k.powi(4) / 3.0).min(k * k / s2 + k / s2.powf(1.5)); // |T_k''|
            let clenshaw = 4.0 * EPS * self.sum(|k| (k + 1.0).min(1.0 / s2.sqrt()));
            let bound = 2.0 * self.tail(degree, |_| 1.0)
                + root * per_coefficient
                + clenshaw
                + move_t * self.sum(first);
            check("value", x, f[i], self.f[i], bound)?;

            let weights: f64 = (1..=degree).map(|k| first(k as f64).powi(2)).sum();
            let bound = 2.0 * self.tail(degree, first)
                + 2.0 * weights.sqrt() * per_coefficient
                + 4.0 * EPS * self.sum(|k| first(k) * (k + 1.0).min(1.0 / s2.sqrt()))
                + move_t * self.sum(second);
            check("derivative", x, df[i], self.df[i], bound / half)?;

            let bound = 2.0
                * (2.0 * self.tail(degree, |_| 1.0)
                    + root * per_coefficient
                    + 4.0 * EPS * self.sum(|_| 1.0))
                + move_t * largest(&self.f);
            check("antiderivative", x, int[i], self.int[i], bound * half)?;
            if i == 0 {
                check(
                    "integral",
                    x,
                    s.integral().unwrap()[0],
                    self.integral,
                    bound * half,
                )?;
            }
        }
        Ok(worst)
    }

    /// Checks the coefficients on the coarse grid, aliasing included.
    fn check_grid<T: Scalar>(&self, coefficients: &[T]) -> Result<f64, String> {
        assert_eq!(coefficients.len(), self.grid_coef.len());
        let bound = self.coefficient_error(self.grid_degree);
        let mut worst: f64 = 0.0;
        for (k, (got, want)) in coefficients.iter().zip(&self.grid_coef).enumerate() {
            let error = (got.to_c64() - want).norm();
            worst = worst.max(error / bound);
            if error > bound {
                return Err(format!(
                    "{} c_{k}: {got:?} vs {want}, {error:e} > {bound:e}",
                    self.id
                ));
            }
        }
        Ok(worst)
    }
}

fn cases() -> Vec<Case> {
    rows("functions.csv").iter().map(Case::new).collect()
}

fn case(id: &str) -> Case {
    cases().into_iter().find(|c| c.id == id).unwrap()
}

/// The tolerance of the adaptive fit. The samples of `exp_short_shifted` carry an error of about 1e-7, because the spacing of
/// `f64` near 1 is 2^-22 of that interval.
fn config(id: &str) -> ChebyshevConfig {
    let tolerance = if id == "exp_short_shifted" { 1e-8 } else { EPS };
    ChebyshevConfig {
        tolerance,
        ..Default::default()
    }
}

fn check_case<T: Scalar>(c: &Case, f: impl Fn(f64) -> T) {
    let grid = ChebyshevSeries::interpolate(&f, c.a, c.b, c.grid_degree).unwrap();
    let coefficients = c
        .check_grid(grid.coefficients())
        .unwrap_or_else(|e| panic!("{e}"));

    let fit = ChebyshevSeries::fit(&f, c.a, c.b, &config(&c.id)).unwrap();
    let n = fit.report().unwrap().grid_degree;
    let values = c
        .check(&fit, fit.degree(), n)
        .unwrap_or_else(|e| panic!("{e}"));

    // at a fixed degree the truncation error is part of the bound
    let coarse = c
        .check(&grid, c.grid_degree, c.grid_degree)
        .unwrap_or_else(|e| panic!("{e}"));
    println!(
        "{:18} degree {:3} grid {n:3}: coefficients {coefficients:.3}, adaptive {values:.3}, fixed {coarse:.3} of the bound",
        c.id,
        fit.degree(),
    );
}

#[test]
fn functions_agree_with_mpmath() {
    let cases = cases();
    assert_eq!(cases.len(), 10);
    for c in &cases {
        let f = function(&c.id);
        if c.id != "cis10" {
            check_case(c, |x| f(x).re);
        }
        check_case(c, f);
    }
}

/// Each component of a batch meets the bound of its own function; the smaller one inherits the degree of the larger.
#[test]
fn a_batch_agrees_with_mpmath() {
    let ids = ["exp", "sin50", "runge"];
    let f = |x: f64, out: &mut [f64]| {
        for (id, out) in ids.iter().zip(out) {
            *out = function(id)(x).re;
        }
    };
    let fit = ChebyshevSeries::fit_batch(f, -1.0, 1.0, &[3], &ChebyshevConfig::default()).unwrap();
    let n = fit.report().unwrap().grid_degree;
    assert_eq!(fit.batch_shape(), [3]);
    for (i, id) in ids.iter().enumerate() {
        let one = fit.component(i).unwrap();
        case(id)
            .check(&one, fit.degree(), n)
            .unwrap_or_else(|e| panic!("{e}"));
        // the batched operations are those of the components
        let x = [-0.9, 0.2, 1.0];
        let all = fit.eval(&x).unwrap();
        assert_eq!(
            one.eval(&x).unwrap(),
            [all[i], all[3 + i], all[6 + i]],
            "{id}"
        );
        assert_eq!(fit.derivative(2).unwrap().component(i), one.derivative(2));
        assert_eq!(
            fit.antiderivative().unwrap().component(i),
            one.antiderivative()
        );
        let (sum, own) = (fit.integral().unwrap()[i], one.integral().unwrap()[0]);
        assert!((sum - own).abs() <= 1e-14, "{id}: {sum} vs {own}");
    }
}

/// The checks above reject the mistakes they are meant to find.
#[test]
fn wrong_results_are_rejected() {
    let c = case("exp");
    let nodes = chebyshev_lobatto_points(c.a, c.b, c.grid_degree).unwrap();
    let values: Vec<f64> = nodes.iter().map(|x| x.exp()).collect();
    let coefficients = |v: &[f64]| {
        ChebyshevSeries::from_values(c.a, c.b, v, &[])
            .unwrap()
            .coefficients()
            .to_vec()
    };
    let good = coefficients(&values);
    assert!(c.check_grid(&good).is_ok());

    // weight 1 instead of 1/2 at one end is a doubled value there
    let mut v = values.clone();
    v[0] *= 2.0;
    assert!(c.check_grid(&coefficients(&v)).is_err());
    // one node off by 1e-13
    let mut v = values.clone();
    v[3] = (nodes[3] + 1e-13).exp();
    assert!(c.check_grid(&coefficients(&v)).is_err());
    // two coefficients exchanged
    let mut swapped = good.clone();
    swapped.swap(2, 3);
    assert!(c.check_grid(&swapped).is_err());

    // a tail cut three coefficients too early
    let fit = ChebyshevSeries::fit(f64::exp, c.a, c.b, &config("exp")).unwrap();
    let (degree, n) = (fit.degree(), fit.report().unwrap().grid_degree);
    assert!(c.check(&fit, degree, n).is_ok());
    let short = &fit.coefficients()[..degree - 2];
    let short = ChebyshevSeries::from_coefficients(c.a, c.b, short, &[]).unwrap();
    assert!(c.check(&short, degree, n).is_err());
}

/// The default tolerance is out of reach when the abscissae themselves are too coarse, and that is an error.
#[test]
fn a_short_interval_far_from_zero_does_not_converge_at_the_default_tolerance() {
    let c = case("exp_short_shifted");
    let f = |x| function(&c.id)(x).re;
    let error = ChebyshevSeries::fit(f, c.a, c.b, &ChebyshevConfig::default()).unwrap_err();
    assert!(
        matches!(
            error,
            ChebyshevError::NotConverged {
                grid_degree: 1024,
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn roots_agree_with_mpmath() {
    // J_0(x) = mean of cos(x sin theta) over a period; 256 points are exact to rounding for x <= 100
    let bessel = |x: f64| {
        let term = |j: usize| (x * (std::f64::consts::TAU * j as f64 / 256.0).sin()).cos();
        (0..256).map(term).sum::<f64>() / 256.0
    };
    type Real = Box<dyn Fn(f64) -> f64>;
    let functions: [(&str, Real); 3] = [
        ("cos20_line", Box::new(|x| (20.0 * x).cos() - 0.3 * x)),
        ("exp_minus_2", Box::new(|x| x.exp() - 2.0)),
        ("bessel_j0", Box::new(bessel)),
    ];
    let rows = rows("roots.csv");
    assert_eq!(rows.len(), functions.len());
    for (row, (id, f)) in rows.iter().zip(functions) {
        assert_eq!(row.s("id"), id);
        let (a, b, want) = (row.num("a"), row.num("b"), row.vec("roots"));
        let fit = ChebyshevSeries::fit(f, a, b, &ChebyshevConfig::default()).unwrap();
        let slope = fit.derivative(1).unwrap();
        let got = fit.real_roots().unwrap();
        assert_eq!(got.len(), want.len(), "{id}: {got:?}");
        // a value error of a few eps per coefficient, divided by the slope; and the rounding of x
        let value = 2.0 * ((fit.degree() + 1) as f64).sqrt() * 8.0 * EPS;
        let value = value * fit.report().unwrap().scale;
        for (g, w) in got.iter().zip(&want) {
            let bound = value / slope.eval(&[*w]).unwrap()[0].abs() + 4.0 * EPS * b.abs();
            assert!(
                (g - w).abs() <= bound,
                "{id}: {g} vs {w}, {:e} > {bound:e}",
                (g - w).abs()
            );
        }
    }
}

fn assert_close(what: &str, got: &[f64], want: &[f64], bound: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= bound,
            "{what}[{k}]: {g} vs {w}, {:e} > {bound:e}",
            (g - w).abs()
        );
    }
}

/// `chebval`, `chebder` and `chebint` compute the same quantities; `chebinterpolate` uses the points of the first kind, so its
/// coefficients agree up to the aliasing of both grids.
#[test]
fn numpy_parity() {
    let rows = rows("numpy.csv");
    assert_eq!(rows.len(), 3);
    for row in &rows {
        let (id, c, x) = (row.s("id"), row.vec("coef"), row.vec("x"));
        let s = ChebyshevSeries::from_coefficients(-1.0, 1.0, &c, &[]).unwrap();
        let sum = |p: i32| -> f64 {
            c.iter()
                .enumerate()
                .map(|(k, c)| c.abs() * ((k + 1) as f64).powi(p))
                .sum()
        };
        // both sides round, so twice the Clenshaw bound; the rounded t of the ends is exact on [-1, 1]
        assert_close(
            id,
            &s.eval(&x).unwrap(),
            &row.vec("chebval"),
            8.0 * EPS * sum(1),
        );
        let d = |order| s.derivative(order).unwrap().coefficients().to_vec();
        assert_close(id, &d(1), &row.vec("chebder1"), 8.0 * EPS * 2.0 * sum(1));
        assert_close(id, &d(2), &row.vec("chebder2"), 8.0 * EPS * 4.0 * sum(3));
        let integral = s.antiderivative().unwrap();
        assert_close(
            id,
            integral.coefficients(),
            &row.vec("chebint"),
            8.0 * EPS * sum(0),
        );

        let degree = row.s("interp_degree").parse().unwrap();
        let (f, aliasing): (fn(f64) -> f64, f64) = match id {
            "decaying" => (f64::exp, 2.0 * case("exp").tail(degree, |_| 1.0)),
            "flat" => (
                |x| 1.0 / (1.0 + 25.0 * x * x),
                2.0 * case("runge").tail(degree, |_| 1.0),
            ),
            _ => (|x| x * x * x - x, 0.0),
        };
        let s = ChebyshevSeries::interpolate(f, -1.0, 1.0, degree).unwrap();
        let bound = aliasing + 4.0 * ((degree + 1) as f64).sqrt() * EPS * 3.0;
        assert_close(id, s.coefficients(), &row.vec("chebinterpolate"), bound);
    }
}
