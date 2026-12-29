//! The spline methods of the regular-grid interpolator and their derivatives.
//!
//! The reference cases are in `tests/data/regular_grid/spline.csv` (see the README there). The other tests are ported from
//! SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/interpolate/tests/test_rgi.py`, BSD-3-Clause.
//!
//! The bounds of the reference cases are recorded per output in the CSV and are derived from the problem: see the README.
//! `cargo test ... -- --nocapture` prints the largest fraction of each bound that is used.

use std::collections::HashMap;
use std::path::PathBuf;

use tsci_interpolate::{
    c64, interpn, GridInterpolationError as Error, GridInterpolationMethod as Method,
    GridInterpolationOptions, RegularGridInterpolator, Scalar,
};

const SPLINE_METHODS: [Method; 5] = [
    Method::Cubic,
    Method::Quintic,
    Method::Pchip,
    Method::CubicLegacy,
    Method::QuinticLegacy,
];

#[derive(Clone)]
struct Row(HashMap<String, String>);

impl Row {
    fn get(&self, name: &str) -> &str {
        &self.0[name]
    }

    fn floats(&self, name: &str) -> Vec<f64> {
        parse_floats(self.get(name))
    }

    fn lists(&self, name: &str) -> Vec<Vec<f64>> {
        self.get(name).split('|').map(parse_floats).collect()
    }

    fn method(&self) -> Method {
        match self.get("method") {
            "slinear" => Method::Slinear,
            "cubic" => Method::Cubic,
            "quintic" => Method::Quintic,
            "pchip" => Method::Pchip,
            "cubic_legacy" => Method::CubicLegacy,
            "quintic_legacy" => Method::QuinticLegacy,
            other => panic!("unknown method {other}"),
        }
    }

    fn options<T: Scalar>(&self) -> GridInterpolationOptions<T> {
        GridInterpolationOptions {
            method: self.method(),
            bounds_error: self.get("bounds_error") == "true",
            fill_value: match self.get("fill_value") {
                "none" => None,
                value => Some(T::from_real(value.parse().expect("fill value"))),
            },
        }
    }

    fn orders(&self) -> Vec<usize> {
        self.get("nu")
            .split(';')
            .filter(|order| !order.is_empty())
            .map(|order| order.parse().expect("derivative order"))
            .collect()
    }
}

fn parse_floats(value: &str) -> Vec<f64> {
    value
        .split(';')
        .filter(|value| !value.is_empty())
        .map(|value| value.parse().unwrap_or_else(|_| panic!("float {value:?}")))
        .collect()
}

fn rows() -> Vec<Row> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/regular_grid/spline.csv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    let header: Vec<&str> = lines.next().expect("header").split(',').collect();
    lines
        .map(|line| {
            let cells: Vec<&str> = line.split(',').collect();
            assert_eq!(cells.len(), header.len(), "ragged row");
            Row(header
                .iter()
                .zip(cells)
                .map(|(key, value)| ((*key).to_owned(), value.to_owned()))
                .collect())
        })
        .collect()
}

fn run_as<T: Scalar>(row: &Row, values: Vec<T>) -> Result<Vec<T>, Error> {
    let axes = row.lists("axes");
    let points: Vec<&[f64]> = axes.iter().map(Vec::as_slice).collect();
    let shape: Vec<usize> = row
        .floats("values_shape")
        .into_iter()
        .map(|n| n as usize)
        .collect();
    let queries = row.lists("xi");
    let xi: Vec<&[f64]> = queries.iter().map(Vec::as_slice).collect();
    let orders = row.orders();
    if row.get("api") == "interpn" {
        return interpn(&points, &values, &shape, &xi, row.options());
    }
    let interp = RegularGridInterpolator::new(&points, &values, &shape, row.options())?;
    if orders.is_empty() {
        interp.evaluate(&xi)
    } else {
        interp.evaluate_derivative(&xi, &orders)
    }
}

/// The result of a row, complex values as interleaved real and imaginary parts.
fn run(row: &Row) -> Vec<f64> {
    let real = row.floats("values");
    let imaginary = row.floats("values_im");
    if imaginary.is_empty() {
        return run_as(row, real).unwrap_or_else(|e| panic!("{}: {e}", row.get("id")));
    }
    let values: Vec<c64> = real
        .iter()
        .zip(&imaginary)
        .map(|(&re, &im)| c64::new(re, im))
        .collect();
    run_as(row, values)
        .unwrap_or_else(|e| panic!("{}: {e}", row.get("id")))
        .into_iter()
        .flat_map(|value| [value.re, value.im])
        .collect()
}

/// Compare with absolute per-output bounds; returns the largest fraction of a bound used.
fn compare(got: &[f64], want: &[f64], bound: &[f64], factor: f64) -> Result<f64, String> {
    if got.len() != want.len() || got.len() != bound.len() {
        return Err(format!("length {} vs {}", got.len(), want.len()));
    }
    let mut worst = 0.0_f64;
    for (index, ((&got, &want), &bound)) in got.iter().zip(want).zip(bound).enumerate() {
        if want.is_nan() && got.is_nan() {
            continue;
        }
        let error = (got - want).abs();
        let limit = factor * bound;
        // also fails for a NaN on one side only
        if error.is_nan() || error > limit {
            return Err(format!(
                "output {index}: {got} vs {want}, error {error:e} > {limit:e}"
            ));
        }
        if limit > 0.0 {
            worst = worst.max(error / limit);
        }
    }
    Ok(worst)
}

#[test]
fn spline_results_match_mpmath_and_scipy() {
    let mut worst = HashMap::<(&str, String), f64>::new();
    let mut failures = Vec::new();
    for row in rows() {
        let got = run(&row);
        let bound = row.floats("rounding");
        // SciPy's direct solve (and its recursive methods) has the same kind of rounding error as ours: twice the bound.
        let mut checks = vec![
            ("mpmath", "mpmath", &bound, 1.0),
            ("scipy", "scipy", &bound, 2.0),
        ];
        let default_bound = row.floats("default_bound");
        if !row.get("scipy_default").is_empty() {
            checks.push(("gcrotmk", "scipy_default", &default_bound, 1.0));
        }
        for (name, column, bound, factor) in checks {
            match compare(&got, &row.floats(column), bound, factor) {
                Ok(fraction) => {
                    let entry = worst
                        .entry((name, row.get("method").to_owned()))
                        .or_default();
                    *entry = entry.max(fraction);
                }
                Err(message) => failures.push(format!("{} {name}: {message}", row.get("id"))),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let mut worst: Vec<_> = worst.into_iter().collect();
    worst.sort_by(|a, b| a.0.cmp(&b.0));
    for ((name, method), fraction) in worst {
        println!("{method} vs {name}: {fraction:.3} of the bound");
    }
}

/// `cubic` and `cubic_legacy` (and the quintic pair) are the same not-a-knot interpolant.
#[test]
fn tensor_and_legacy_methods_agree() {
    let rows = rows();
    let mut compared = 0;
    let mut worst = 0.0_f64;
    for row in &rows {
        if !matches!(row.method(), Method::Cubic | Method::Quintic) || !row.orders().is_empty() {
            continue;
        }
        let mut legacy = row.clone();
        let method = format!("{}_legacy", row.get("method"));
        legacy.0.insert("method".to_owned(), method);
        let fraction = compare(&run(row), &run(&legacy), &row.floats("rounding"), 2.0)
            .unwrap_or_else(|e| panic!("{}: {e}", row.get("id")));
        worst = worst.max(fraction);
        compared += 1;
    }
    assert!(compared >= 20, "only {compared} cases");
    println!("tensor vs legacy on {compared} cases: {worst:.3} of the bound");
}

/// Negative control: a small wrong change of one datum or one knot must not pass the comparison of the reference test.
#[test]
fn a_small_perturbation_fails_the_reference_comparison() {
    for method in [
        "cubic",
        "quintic",
        "pchip",
        "cubic_legacy",
        "quintic_legacy",
    ] {
        let row = rows()
            .into_iter()
            .find(|row| row.get("id") == format!("{method}_1d_uneven"))
            .expect("reference case");
        for (column, index) in [("values", 3), ("axes", 3)] {
            let mut list = row.floats(column);
            list[index] += 1e-7;
            let text: Vec<String> = list.iter().map(f64::to_string).collect();
            let mut wrong = row.clone();
            wrong.0.insert(column.to_owned(), text.join(";"));
            let verdict = compare(
                &run(&wrong),
                &row.floats("mpmath"),
                &row.floats("rounding"),
                1.0,
            );
            assert!(
                verdict.is_err(),
                "{method}: a wrong entry in {column} passed"
            );
        }
    }
}

fn options<T: Scalar>(method: Method) -> GridInterpolationOptions<T> {
    GridInterpolationOptions {
        method,
        ..GridInterpolationOptions::default()
    }
}

fn build<T: Scalar>(
    axes: &[Vec<f64>],
    values: &[T],
    components: &[usize],
    options: GridInterpolationOptions<T>,
) -> Result<RegularGridInterpolator<T>, Error> {
    let points: Vec<&[f64]> = axes.iter().map(Vec::as_slice).collect();
    let mut shape: Vec<usize> = axes.iter().map(Vec::len).collect();
    shape.extend_from_slice(components);
    RegularGridInterpolator::new(&points, values, &shape, options)
}

fn at<T: Scalar>(interp: &RegularGridInterpolator<T>, queries: &[&[f64]]) -> Vec<T> {
    interp.evaluate(queries).expect("valid queries")
}

/// Irregular but deterministic data.
fn rough(count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| ((i * i * 37 + i * 11) % 101) as f64 / 16.0 - 3.0)
        .collect()
}

fn uneven(count: usize) -> Vec<f64> {
    (0..count).map(|i| (i * i + 3 * i) as f64 / 8.0).collect()
}

/// `test_spline_dim_error`: every spline method needs `k + 1` points on every axis, in the constructor.
#[test]
fn too_few_points_is_a_typed_error() {
    for method in SPLINE_METHODS {
        let needed = if matches!(method, Method::Quintic | Method::QuinticLegacy) {
            6
        } else {
            4
        };
        let axes = [uneven(needed), uneven(needed - 1)];
        let error = build(&axes, &rough(needed * (needed - 1)), &[], options(method)).unwrap_err();
        assert_eq!(
            error,
            Error::SplineAxisTooShort {
                method,
                axis: 1,
                length: needed - 1,
                needed,
            }
        );
        assert!(error.to_string().contains("points on axis 1"), "{error}");
        let axes = [uneven(needed), uneven(needed)];
        build(&axes, &rough(needed * needed), &[], options(method)).expect("exactly enough points");
    }
}

#[test]
fn non_finite_data_and_complex_pchip_are_typed_errors() {
    for method in SPLINE_METHODS {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut values = rough(7);
            values[2] = bad;
            assert_eq!(
                build(&[uneven(7)], &values, &[], options(method)).unwrap_err(),
                Error::SplineNonFiniteValue { method, index: 2 }
            );
        }
        let mut axis = uneven(7);
        axis[6] = f64::INFINITY;
        assert_eq!(
            build(&[axis], &rough(7), &[], options(method)).unwrap_err(),
            Error::SplineNonFiniteAxis {
                method,
                axis: 0,
                index: 6
            }
        );
    }
    // test_complex_pchip
    let values = vec![c64::new(1.0, -2.0); 6];
    assert_eq!(
        build(&[uneven(6)], &values, &[], options(Method::Pchip)).unwrap_err(),
        Error::PchipComplexValues
    );
}

/// `test_descending_points_nd`: SciPy asserts exact equality.
#[test]
fn descending_axes_give_the_same_bits() {
    for method in SPLINE_METHODS {
        for rank in [2, 3] {
            let n = 7;
            let axes: Vec<Vec<f64>> = (0..rank).map(|_| uneven(n)).collect();
            let total = n.pow(rank as u32);
            let values = rough(total);
            let descending: Vec<Vec<f64>> = axes
                .iter()
                .map(|a| a.iter().rev().copied().collect())
                .collect();
            // reversing every axis of a row-major array reverses the flat array
            let reversed: Vec<f64> = values.iter().rev().copied().collect();
            let query = vec![2.3; rank];
            let other = vec![5.9; rank];
            let queries = [query.as_slice(), other.as_slice()];
            let a = at(
                &build(&axes, &values, &[], options(method)).unwrap(),
                &queries,
            );
            let b = at(
                &build(&descending, &reversed, &[], options(method)).unwrap(),
                &queries,
            );
            assert_eq!(a, b, "{method:?}, rank {rank}");
        }
    }
}

/// `test_fill_value`, `bounds_error`, and NaN and infinite coordinates.
#[test]
fn boundary_handling() {
    for method in SPLINE_METHODS {
        for rank in [1, 2] {
            let axes: Vec<Vec<f64>> = (0..rank).map(|_| uneven(6)).collect();
            let values = vec![1.0; 6_usize.pow(rank as u32)];
            let unbounded = GridInterpolationOptions {
                bounds_error: false,
                ..options(method)
            };
            let filled = build(&axes, &values, &[], unbounded).unwrap();
            let extrapolating = build(
                &axes,
                &values,
                &[],
                GridInterpolationOptions {
                    fill_value: None,
                    ..unbounded
                },
            )
            .unwrap();
            let bounded = build(&axes, &values, &[], options(method)).unwrap();
            // the coordinate under test goes first, then last
            for position in [0, rank - 1] {
                for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 7.0] {
                    let mut query = vec![1.0; rank];
                    query[position] = bad;
                    let query = [query.as_slice()];
                    assert!(at(&filled, &query)[0].is_nan(), "{method:?} {bad}");
                    let value = at(&extrapolating, &query)[0];
                    if bad == 7.0 {
                        assert!((value - 1.0).abs() < 1e-9, "{method:?}: {value}");
                    } else {
                        assert!(value.is_nan(), "{method:?} {bad}: {value}");
                    }
                    assert!(matches!(
                        bounded.evaluate(&query),
                        Err(Error::OutOfBounds { .. })
                    ));
                }
            }
        }
    }
}

/// `test_nonscalar_values` and `test_nonscalar_values_2` (also with every axis descending): a batch of components gives
/// what each component gives alone.
#[test]
fn trailing_components_are_independent() {
    for method in SPLINE_METHODS {
        for flip in [false, true] {
            let mut axes = vec![uneven(6), uneven(7), uneven(8)];
            if flip {
                axes.iter_mut().for_each(|axis| axis.reverse());
            }
            let count = 6 * 7 * 8;
            let all = rough(count * 6);
            let queries: [&[f64]; 2] = [&[0.3, 2.0, 5.5], &[4.0, 6.5, 0.1]];
            let batched = build(&axes, &all, &[3, 2], options(method)).unwrap();
            assert_eq!(batched.component_shape(), &[3, 2]);
            let got = at(&batched, &queries);
            for component in 0..6 {
                let one: Vec<f64> = all.iter().skip(component).step_by(6).copied().collect();
                let alone = at(&build(&axes, &one, &[], options(method)).unwrap(), &queries);
                for (query, value) in alone.iter().enumerate() {
                    let other = got[query * 6 + component];
                    assert!((other - value).abs() <= 1e-14 * value.abs().max(1.0));
                }
            }
        }
    }
}

/// `test_complex`: a complex interpolant is the interpolant of the real part plus `i` times that of the imaginary part.
#[test]
fn complex_values_are_two_real_problems() {
    for method in [
        Method::Cubic,
        Method::Quintic,
        Method::CubicLegacy,
        Method::QuinticLegacy,
    ] {
        let axes = [uneven(6), uneven(7)];
        let (re, im) = (rough(42), rough(43)[1..].to_vec());
        let values: Vec<c64> = re.iter().zip(&im).map(|(&a, &b)| c64::new(a, b)).collect();
        let queries: [&[f64]; 2] = [&[0.3, 2.0], &[4.0, 6.5]];
        let got = at(
            &build(&axes, &values, &[], options(method)).unwrap(),
            &queries,
        );
        let re = at(&build(&axes, &re, &[], options(method)).unwrap(), &queries);
        let im = at(&build(&axes, &im, &[], options(method)).unwrap(), &queries);
        for (z, (re, im)) in got.iter().zip(re.into_iter().zip(im)) {
            assert!((z - c64::new(re, im)).norm() <= 1e-12 * z.norm().max(1.0));
        }
    }
}

/// `test_derivatives`: the slinear gradient of a linear function is exact and its second derivatives vanish.
#[test]
fn derivative_orders_and_errors() {
    let axes = [vec![0.0, 0.5, 1.0], vec![0.0, 0.5, 1.0]];
    let values: Vec<f64> = axes[0]
        .iter()
        .flat_map(|x| axes[1].iter().map(move |y| x + 10.0 * y))
        .collect();
    let interp = build(&axes, &values, &[], options(Method::Slinear)).unwrap();
    let queries: [&[f64]; 2] = [&[0.1, 0.9], &[0.5, 1.0]];
    for (orders, want) in [
        ([1, 0], 1.0),
        ([0, 1], 10.0),
        ([1, 1], 0.0),
        ([0, 2], 0.0),
        ([0, 9], 0.0),
    ] {
        let got = interp.evaluate_derivative(&queries, &orders).unwrap();
        for value in got {
            assert!((value - want).abs() <= 1e-14, "{orders:?}: {value}");
        }
    }
    // descending axes differentiate with respect to the coordinate, not the index
    let descending = build(
        &[vec![1.0, 0.5, 0.0], vec![0.0, 0.5, 1.0]],
        &values,
        &[],
        options(Method::Slinear),
    )
    .unwrap();
    assert_eq!(
        descending.evaluate_derivative(&queries, &[1, 0]).unwrap(),
        [-1.0, -1.0]
    );
    assert_eq!(
        interp.evaluate_derivative(&queries, &[0, 0]).unwrap(),
        at(&interp, &queries)
    );
    assert_eq!(
        interp.evaluate_derivative(&queries, &[1]).unwrap_err(),
        Error::DerivativeRankMismatch {
            expected: 2,
            actual: 1
        }
    );
    for method in [
        Method::Linear,
        Method::Nearest,
        Method::Pchip,
        Method::CubicLegacy,
        Method::QuinticLegacy,
    ] {
        let axes = [uneven(6)];
        let interp = build(&axes, &rough(6), &[], options(method)).unwrap();
        assert_eq!(
            interp.evaluate_derivative(&[&[1.0]], &[1]).unwrap_err(),
            Error::DerivativeNotSupported { method }
        );
    }
}

/// `test_cubic_vs_pchip`.
#[test]
fn cubic_and_pchip_differ() {
    let axes = [vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 2.0, 3.0, 4.0]];
    let values: Vec<f64> = axes[0]
        .iter()
        .flat_map(|&x: &f64| axes[1].iter().map(move |&y: &f64| x.powi(4) * y.powi(4)))
        .collect();
    let query: [&[f64]; 1] = [&[1.5, 2.0]];
    let cubic = at(
        &build(&axes, &values, &[], options(Method::Cubic)).unwrap(),
        &query,
    );
    let pchip = at(
        &build(&axes, &values, &[], options(Method::Pchip)).unwrap(),
        &query,
    );
    assert!((cubic[0] - pchip[0]).abs() > 1.0, "{cubic:?} {pchip:?}");
}

#[test]
fn empty_batches_and_overflowing_extrapolation() {
    for method in SPLINE_METHODS {
        let axes = [uneven(6), uneven(6)];
        let empty = build(&axes, &[] as &[f64], &[0], options(method)).unwrap();
        assert!(at(&empty, &[&[1.0, 1.0]]).is_empty());
        let interp = build(&axes, &rough(36), &[], options(method)).unwrap();
        assert!(at(&interp, &[]).is_empty());
    }
    // The first fold overflows far outside the grid; SciPy raises ValueError for the infinite data of the next fit.
    for method in [Method::Pchip, Method::CubicLegacy, Method::QuinticLegacy] {
        let axes = [uneven(6), uneven(6)];
        let interp = build(
            &axes,
            &rough(36),
            &[],
            GridInterpolationOptions {
                bounds_error: false,
                fill_value: None,
                ..options(method)
            },
        )
        .unwrap();
        assert_eq!(
            interp.evaluate(&[&[1.0, 1e200]]).unwrap_err(),
            Error::NonFiniteIntermediate { point: 0, axis: 1 }
        );
    }
}

#[test]
fn tensor_spline_batch_matches_single_point_across_sorted_and_unsorted_queries() {
    let axes = [uneven(8), uneven(7), uneven(6)];
    let mut values = Vec::with_capacity(8 * 7 * 6 * 2);
    for &x in &axes[0] {
        for &y in &axes[1] {
            for &z in &axes[2] {
                values.push((0.7 * x).sin() + 0.2 * y * z);
                values.push((0.5 * y).cos() - 0.1 * x * z);
            }
        }
    }
    for method in [Method::Cubic, Method::Quintic] {
        let interp = build(&axes, &values, &[2], options(method)).unwrap();
        let mut sorted = Vec::with_capacity(64);
        for i in 0..64 {
            let t = i as f64 / 63.0;
            sorted.push([
                axes[0][0] + t * (axes[0][7] - axes[0][0]),
                axes[1][0] + (0.2 + 0.7 * t) * (axes[1][6] - axes[1][0]),
                axes[2][0] + (0.9 - 0.8 * t) * (axes[2][5] - axes[2][0]),
            ]);
        }
        let sorted_refs: Vec<&[f64]> = sorted.iter().map(|p| p.as_slice()).collect();
        let batch_sorted = at(&interp, &sorted_refs);
        for (i, q) in sorted.iter().enumerate() {
            let single = at(&interp, &[q.as_slice()]);
            assert_eq!(
                &batch_sorted[2 * i..2 * (i + 1)],
                single.as_slice(),
                "{method:?} sorted point {i}"
            );
        }

        // Unsorted order: interleave front, back, and repeated points.
        let mut unsorted = Vec::with_capacity(64);
        for i in 0..32 {
            unsorted.push(sorted[(i * 19) % 64]);
            unsorted.push(sorted[63 - ((i * 7) % 64)]);
        }
        let unsorted_refs: Vec<&[f64]> = unsorted.iter().map(|p| p.as_slice()).collect();
        let batch_unsorted = at(&interp, &unsorted_refs);
        for (i, q) in unsorted.iter().enumerate() {
            let single = at(&interp, &[q.as_slice()]);
            assert_eq!(
                &batch_unsorted[2 * i..2 * (i + 1)],
                single.as_slice(),
                "{method:?} unsorted point {i}"
            );
        }

        let deriv_batch = interp
            .evaluate_derivative(&unsorted_refs, &[1, 0, 1])
            .unwrap();
        for (i, q) in unsorted.iter().enumerate() {
            let single = interp
                .evaluate_derivative(&[q.as_slice()], &[1, 0, 1])
                .unwrap();
            assert_eq!(
                &deriv_batch[2 * i..2 * (i + 1)],
                single.as_slice(),
                "{method:?} deriv point {i}"
            );
        }
    }
}
