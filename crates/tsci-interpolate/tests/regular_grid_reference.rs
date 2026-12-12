//! SciPy and mpmath references for rectilinear grid interpolation.
//!
//! Source: SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34),
//! `scipy/interpolate/_rgi.py` and `_rgi_cython.pyx`. Mathematical references
//! are generated independently with mpmath 1.3.0 at 192 and 384 bits.

use std::collections::HashMap;
use std::path::PathBuf;

use tsci_interpolate::{
    interpn, GridInterpolationMethod, GridInterpolationOptions, RegularGridInterpolator,
};

struct Row(HashMap<String, String>);

impl Row {
    fn get(&self, name: &str) -> &str {
        &self.0[name]
    }

    fn floats(&self, name: &str) -> Vec<f64> {
        parse_floats(self.get(name))
    }

    fn axes(&self) -> Vec<Vec<f64>> {
        self.get("axes").split('|').map(parse_floats).collect()
    }

    fn points(&self, name: &str) -> Vec<Vec<f64>> {
        self.get(name).split('|').map(parse_floats).collect()
    }

    fn method(&self) -> GridInterpolationMethod {
        match self.get("method") {
            "linear" => GridInterpolationMethod::Linear,
            "nearest" => GridInterpolationMethod::Nearest,
            "slinear" => GridInterpolationMethod::Slinear,
            other => panic!("unknown method {other}"),
        }
    }

    fn options(&self) -> GridInterpolationOptions<f64> {
        let fill_value = match self.get("fill_value") {
            "none" => None,
            value => Some(parse_float(value)),
        };
        GridInterpolationOptions {
            method: self.method(),
            bounds_error: self.get("bounds_error") == "true",
            fill_value,
        }
    }
}

fn parse_float(value: &str) -> f64 {
    match value {
        "nan" => f64::NAN,
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        value => value
            .parse()
            .unwrap_or_else(|_| panic!("invalid float {value:?}")),
    }
}

fn parse_floats(value: &str) -> Vec<f64> {
    if value.is_empty() {
        Vec::new()
    } else {
        value.split(';').map(parse_float).collect()
    }
}

fn rows() -> Vec<Row> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/regular_grid/cases.csv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    let header: Vec<&str> = lines.next().expect("header").split(',').collect();
    lines
        .map(|line| {
            let cells: Vec<&str> = line.split(',').collect();
            assert_eq!(cells.len(), header.len(), "ragged row: {line}");
            Row(header
                .iter()
                .zip(cells)
                .map(|(key, value)| ((*key).to_owned(), value.to_owned()))
                .collect())
        })
        .collect()
}

fn close(got: f64, expected: f64, tolerance: f64, label: &str) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got}");
    } else if expected.is_infinite() {
        assert_eq!(got, expected, "{label}");
    } else {
        let error = (got - expected).abs() / expected.abs().max(1.0);
        assert!(
            error <= tolerance,
            "{label}: {got} vs {expected}; relative error {error:e} > {tolerance:e}"
        );
    }
}

#[test]
fn regular_grid_results_match_scipy_and_independent_mpmath() {
    const SCIPY_REL_TOL: f64 = 2e-13;
    const MPMATH_REL_TOL: f64 = 2e-13;

    for row in rows() {
        let axes = row.axes();
        let points: Vec<&[f64]> = axes.iter().map(Vec::as_slice).collect();
        let shape = row
            .floats("values_shape")
            .into_iter()
            .map(|n| n as usize)
            .collect::<Vec<_>>();
        let values = row.floats("values");
        let queries = row.points("xi");
        let query_refs: Vec<&[f64]> = queries.iter().map(Vec::as_slice).collect();
        let options = row.options();
        let got = match row.get("api") {
            "rgi" => RegularGridInterpolator::new(&points, &values, &shape, options)
                .expect("valid fixture")
                .evaluate(&query_refs)
                .expect("valid query batch"),
            "interpn" => interpn(&points, &values, &shape, &query_refs, options)
                .expect("valid fixture and query batch"),
            other => panic!("unknown API {other}"),
        };
        let scipy = row.floats("scipy");
        let mpmath = row.floats("mpmath");
        assert_eq!(got.len(), scipy.len(), "{}: SciPy length", row.get("id"));
        assert_eq!(got.len(), mpmath.len(), "{}: mpmath length", row.get("id"));
        for (index, ((got, scipy), mpmath)) in got.iter().zip(scipy).zip(mpmath).enumerate() {
            close(
                *got,
                scipy,
                SCIPY_REL_TOL,
                &format!("{} SciPy output {index}", row.get("id")),
            );
            close(
                *got,
                mpmath,
                MPMATH_REL_TOL,
                &format!("{} mpmath output {index}", row.get("id")),
            );
        }
    }
}

#[test]
fn complex_values_keep_both_components() {
    use tsci_interpolate::c64;

    let x = [0.0, 2.0];
    let points = [&x[..]];
    let values = [c64::new(1.0, -2.0), c64::new(5.0, 6.0)];
    let shape = [2];
    let queries = [[0.5], [1.0], [1.5]];
    let query_refs: Vec<&[f64]> = queries.iter().map(|point| point.as_slice()).collect();
    let interp = RegularGridInterpolator::new(
        &points,
        &values,
        &shape,
        GridInterpolationOptions::default(),
    )
    .expect("valid complex grid");
    let got = interp.evaluate(&query_refs).expect("valid queries");
    assert_eq!(
        got,
        [c64::new(2.0, 0.0), c64::new(3.0, 2.0), c64::new(4.0, 4.0)]
    );
}

#[test]
fn complex_grid_nearest_fill_and_linear_extrapolation_in_two_dimensions() {
    use tsci_interpolate::c64;

    let points = [&[0.0, 2.0][..], &[3.0, 1.0][..]];
    let f = |x, y| c64::new(x + y, x - 2.0 * y);
    let values = [f(0.0, 3.0), f(0.0, 1.0), f(2.0, 3.0), f(2.0, 1.0)];
    let fill = c64::new(9.0, -10.0);
    let nearest = GridInterpolationOptions {
        method: GridInterpolationMethod::Nearest,
        bounds_error: false,
        fill_value: Some(fill),
    };
    let grid = RegularGridInterpolator::new(&points, &values, &[2, 2], nearest).unwrap();
    assert_eq!(
        grid.evaluate(&[&[1.0, 2.0], &[3.0, 2.0]]).unwrap(),
        [f(0.0, 1.0), fill]
    );
    let extrapolating = GridInterpolationOptions {
        method: GridInterpolationMethod::Linear,
        fill_value: None,
        ..nearest
    };
    let grid = RegularGridInterpolator::new(&points, &values, &[2, 2], extrapolating).unwrap();
    assert_eq!(
        grid.evaluate(&[&[1.0, 2.0], &[3.0, 0.0]]).unwrap(),
        [f(1.0, 2.0), f(3.0, 0.0)]
    );
}

#[test]
fn validation_errors_cover_shapes_axes_bounds_and_slinear_minimum() {
    use tsci_interpolate::GridInterpolationError;

    let x = [0.0, 1.0];
    let points = [&x[..]];
    let opts = GridInterpolationOptions::<f64>::default();
    assert!(matches!(
        RegularGridInterpolator::new(&[], &[], &[], opts),
        Err(GridInterpolationError::EmptyGrid)
    ));
    assert!(matches!(
        RegularGridInterpolator::new(&[&[]], &[], &[0], opts),
        Err(GridInterpolationError::EmptyAxis { axis: 0 })
    ));
    for axis in [[0.0, 1.0, f64::NAN], [0.0, 2.0, 1.0]] {
        assert!(matches!(
            RegularGridInterpolator::new(&[&axis], &[0.0, 1.0, 2.0], &[3], opts),
            Err(GridInterpolationError::NonMonotoneAxis { axis: 0, .. })
        ));
    }
    assert!(matches!(
        RegularGridInterpolator::new(&points, &[0.0, 1.0], &[], opts),
        Err(GridInterpolationError::ValuesRankMismatch { .. })
    ));
    assert!(matches!(
        RegularGridInterpolator::new(&points, &[0.0, 1.0], &[1], opts),
        Err(GridInterpolationError::GridShapeMismatch { axis: 0, .. })
    ));
    assert!(matches!(
        RegularGridInterpolator::new(&points, &[0.0], &[2], opts),
        Err(GridInterpolationError::ValuesLengthMismatch { .. })
    ));

    let duplicate = [0.0, 1.0, 1.0];
    let duplicate_points = [&duplicate[..]];
    assert!(matches!(
        RegularGridInterpolator::new(&duplicate_points, &[0.0, 1.0, 2.0], &[3], opts),
        Err(GridInterpolationError::NonMonotoneAxis { axis: 0, .. })
    ));

    let one = [3.0];
    let one_point = [&one[..]];
    let slinear = GridInterpolationOptions {
        method: GridInterpolationMethod::Slinear,
        ..opts
    };
    assert!(matches!(
        RegularGridInterpolator::new(&one_point, &[7.0], &[1], slinear),
        Err(GridInterpolationError::SlinearAxisTooShort { axis: 0, .. })
    ));
    let infinite = [0.0, f64::INFINITY];
    let infinite_points = [&infinite[..]];
    assert!(matches!(
        RegularGridInterpolator::new(&infinite_points, &[0.0, 1.0], &[2], slinear),
        Err(GridInterpolationError::SlinearNonFiniteAxis { axis: 0, index: 1 })
    ));

    let bounded =
        RegularGridInterpolator::new(&points, &[0.0, 1.0], &[2], opts).expect("valid grid");
    assert!(matches!(
        bounded.evaluate(&[&[-0.1]]),
        Err(GridInterpolationError::OutOfBounds {
            point: 0,
            axis: 0,
            ..
        })
    ));
    assert!(matches!(
        bounded.evaluate(&[&[f64::NAN]]),
        Err(GridInterpolationError::OutOfBounds {
            point: 0,
            axis: 0,
            ..
        })
    ));
    assert!(matches!(
        bounded.evaluate(&[&[0.0, 1.0]]),
        Err(GridInterpolationError::QueryRankMismatch { point: 0, .. })
    ));

    let bounds_error_over_fill = GridInterpolationOptions {
        fill_value: Some(f64::NAN),
        ..opts
    };
    let bounded = RegularGridInterpolator::new(&points, &[0.0, 1.0], &[2], bounds_error_over_fill)
        .expect("valid grid");
    assert!(matches!(
        bounded.evaluate(&[&[-0.1]]),
        Err(GridInterpolationError::OutOfBounds {
            point: 0,
            axis: 0,
            ..
        })
    ));
}

#[test]
fn corner_mask_overflow_is_reported_before_the_value_shape_product() {
    use tsci_interpolate::GridInterpolationError;
    let axis = [0.0, 1.0];
    let n = usize::BITS as usize;
    let points = vec![axis.as_slice(); n];
    let dimensions = vec![2; n];
    assert!(matches!(
        RegularGridInterpolator::<f64>::new(&points, &[], &dimensions, GridInterpolationOptions::default()),
        Err(GridInterpolationError::TooManyInterpolationCorners { active_axes }) if active_axes == n
    ));
}

#[test]
fn shape_products_are_checked_before_buffer_length_validation() {
    use tsci_interpolate::GridInterpolationError;

    let x = [0.0, 1.0];
    let points = [&x[..]];
    let shape = [2, usize::MAX, 2];
    assert!(matches!(
        RegularGridInterpolator::new(
            &points,
            &[] as &[f64],
            &shape,
            GridInterpolationOptions::default()
        ),
        Err(GridInterpolationError::ShapeProductOverflow { .. })
    ));
}

#[test]
fn finite_extreme_axis_span_keeps_interior_fraction() {
    let x = [-f64::MAX, f64::MAX];
    let points = [&x[..]];
    let interp = RegularGridInterpolator::new(
        &points,
        &[0.0, 1.0],
        &[2],
        GridInterpolationOptions::default(),
    )
    .expect("finite monotone axis");
    let queries = [[-1.0], [0.0], [1.0]];
    let query_refs: Vec<&[f64]> = queries.iter().map(|point| point.as_slice()).collect();
    let got = interp.evaluate(&query_refs).expect("interior queries");
    assert_eq!(got, [0.5, 0.5, 0.5]);
}

#[test]
fn extrapolation_fraction_scales_an_overflowing_numerator() {
    let x = [-1.0e308, -9.0e307];
    let points = [&x[..]];
    let options = GridInterpolationOptions {
        bounds_error: false,
        fill_value: None,
        ..GridInterpolationOptions::default()
    };
    let interp = RegularGridInterpolator::new(&points, &[0.0, 1.0], &[2], options)
        .expect("finite monotone axis");
    let got = interp.evaluate(&[&[1.0e308]]).expect("extrapolated query");
    assert!((got[0] - 20.0).abs() <= 2.0e-14);
}

#[test]
fn linear_infinite_queries_on_singleton_axes_keep_constant_axis_value() {
    let singleton = [3.0];
    let active = [0.0, 2.0];
    let points = [&singleton[..], &active[..]];
    let options = GridInterpolationOptions {
        bounds_error: false,
        fill_value: None,
        ..GridInterpolationOptions::default()
    };
    let interp = RegularGridInterpolator::new(&points, &[1.0, 5.0], &[1, 2], options)
        .expect("valid mixed singleton grid");
    let queries = [
        [f64::INFINITY, 1.0],
        [f64::NEG_INFINITY, 1.0],
        [3.0, f64::INFINITY],
    ];
    let query_refs: Vec<&[f64]> = queries.iter().map(|point| point.as_slice()).collect();
    let got = interp.evaluate(&query_refs).expect("unbounded queries");
    assert_eq!(got[0], 3.0);
    assert_eq!(got[1], 3.0);
    assert!(got[2].is_nan());
}

#[test]
fn descending_nearest_keeps_values_adjacent_to_the_midpoint() {
    let x = [1.0, 0.0];
    let points = [&x[..]];
    let options = GridInterpolationOptions {
        method: GridInterpolationMethod::Nearest,
        ..GridInterpolationOptions::default()
    };
    let interp = RegularGridInterpolator::new(&points, &[10.0, 20.0], &[2], options)
        .expect("valid descending grid");
    let below = f64::from_bits(0.5_f64.to_bits() - 1);
    let above = f64::from_bits(0.5_f64.to_bits() + 1);
    let queries = [[below], [above]];
    let query_refs: Vec<&[f64]> = queries.iter().map(|point| point.as_slice()).collect();
    assert_eq!(
        interp.evaluate(&query_refs).expect("nearest values"),
        [20.0, 10.0]
    );
}
