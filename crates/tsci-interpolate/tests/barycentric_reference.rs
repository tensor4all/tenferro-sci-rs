use std::collections::HashMap;

use num_complex::Complex;
use tsci_interpolate::{
    barycentric_interpolate, c64, BarycentricInterpolator, FloaterHormannInterpolator, Scalar,
};

const REL_TOL: f64 = 2e-13;
const ABS_TOL: f64 = 2e-14;

type C = Complex<f64>;

fn rows() -> Vec<HashMap<String, String>> {
    let text = include_str!("data/barycentric/cases.csv");
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    let header: Vec<&str> = lines.next().expect("CSV header").split(',').collect();
    lines
        .map(|line| {
            let cells: Vec<&str> = line.split(',').collect();
            assert_eq!(cells.len(), header.len(), "ragged reference row: {line}");
            header
                .iter()
                .zip(cells)
                .map(|(key, value)| ((*key).to_owned(), value.to_owned()))
                .collect()
        })
        .collect()
}

fn vector(row: &HashMap<String, String>, key: &str) -> Vec<f64> {
    let text = &row[key];
    if text.is_empty() {
        return Vec::new();
    }
    text.split(';')
        .map(|value| {
            value
                .parse()
                .unwrap_or_else(|_| panic!("{key}: invalid float {value:?}"))
        })
        .collect()
}

fn complex_vector(row: &HashMap<String, String>, stem: &str) -> Vec<C> {
    let real = vector(row, &format!("{stem}_re"));
    let imag = vector(row, &format!("{stem}_im"));
    assert_eq!(
        real.len(),
        imag.len(),
        "{stem} real and imaginary lengths differ"
    );
    real.into_iter()
        .zip(imag)
        .map(|(re, im)| C::new(re, im))
        .collect()
}

fn assert_near(got: &[C], want: &[C], name: &str) {
    assert_eq!(got.len(), want.len(), "{name}: output length");
    for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
        let error = (got - want).norm();
        let bound = ABS_TOL + REL_TOL * want.norm();
        assert!(
            error <= bound,
            "{name}[{index}] = {got:?}, expected {want:?}; abs error {error:e} > {bound:e}"
        );
    }
}

fn assert_weights_up_to_scale<T: Scalar>(got: &[T], want: &[C], name: &str) {
    assert_eq!(got.len(), want.len(), "{name}: weight length");
    let got: Vec<C> = got.iter().map(|value| value.to_c64()).collect();
    assert!(
        got.iter().chain(want).all(|value| value.is_finite()),
        "{name}: non-finite weight"
    );
    let numerator: C = want.iter().zip(&got).map(|(&w, &g)| w.conj() * g).sum();
    let denominator: f64 = want.iter().map(|w| w.norm_sqr()).sum();
    let factor = numerator / denominator;
    let scale = got.iter().map(|value| value.norm()).fold(0.0, f64::max);
    assert!(
        scale > 0.0 && scale.is_finite() && factor.is_finite() && factor != C::new(0.0, 0.0),
        "{name}: the weights have no nonzero finite scale"
    );
    let deviation = got
        .iter()
        .zip(want)
        .map(|(&value, &reference)| (value - factor * reference).norm())
        .fold(0.0, f64::max)
        / scale;
    assert!(
        deviation <= REL_TOL,
        "{name}: weight deviation {deviation:e}"
    );
}

fn batch_shape(batch_len: usize) -> Vec<usize> {
    if batch_len == 1 {
        Vec::new()
    } else {
        vec![batch_len]
    }
}

#[test]
#[should_panic(expected = "weight")]
fn scale_comparison_rejects_all_zero_weights() {
    assert_weights_up_to_scale(
        &[0.0, 0.0],
        &[C::new(1.0, 0.0), C::new(-1.0, 0.0)],
        "zero weights",
    );
}

#[test]
#[should_panic(expected = "weight")]
fn scale_comparison_rejects_nan_weights() {
    assert_weights_up_to_scale(
        &[f64::NAN, -1.0],
        &[C::new(1.0, 0.0), C::new(-1.0, 0.0)],
        "NaN weights",
    );
}

#[test]
fn scipy_reference_cases_replay() {
    for row in rows() {
        let id = row["id"].as_str();
        let kind = row["kind"].as_str();
        let shape = batch_shape(row["batch_len"].parse().unwrap());
        let queries = complex_vector(&row, "queries");
        let expected = complex_vector(&row, "values_at");
        let expected_derivative1 = complex_vector(&row, "derivative1");
        let expected_derivative2 = complex_vector(&row, "derivative2");
        let oracle = complex_vector(&row, "oracle");
        let oracle_derivative1 = complex_vector(&row, "oracle_derivative1");
        let oracle_derivative2 = complex_vector(&row, "oracle_derivative2");
        let support = complex_vector(&row, "support");
        let support_values = complex_vector(&row, "support_values");
        let reference_weights = complex_vector(&row, "weights");

        match kind {
            "floater_hormann" => {
                let points = vector(&row, "points_re");
                let values = vector(&row, "values_re");
                let degree: usize = row["degree"].parse().unwrap();
                let interpolator = if id == "fh_default_degree_batch" {
                    FloaterHormannInterpolator::new(points, values, &shape).unwrap()
                } else {
                    FloaterHormannInterpolator::with_degree(points, values, degree, &shape).unwrap()
                };
                assert_eq!(interpolator.degree(), degree, "{id}");
                assert_near(
                    &interpolator
                        .points()
                        .iter()
                        .map(|&x| C::new(x, 0.0))
                        .collect::<Vec<_>>(),
                    &support,
                    id,
                );
                assert_near(
                    &interpolator
                        .values()
                        .iter()
                        .map(|&x| C::new(x, 0.0))
                        .collect::<Vec<_>>(),
                    &support_values,
                    id,
                );
                assert_weights_up_to_scale(interpolator.weights(), &reference_weights, id);
                assert_near(
                    &interpolator
                        .eval(&queries.iter().map(|x| x.re).collect::<Vec<_>>())
                        .unwrap()
                        .iter()
                        .map(|&x| C::new(x, 0.0))
                        .collect::<Vec<_>>(),
                    &expected,
                    id,
                );
            }
            "barycentric" => {
                let points = vector(&row, "points_re");
                let values = complex_vector(&row, "values");
                let interpolator = BarycentricInterpolator::new(
                    points.iter().map(|&x| C::new(x, 0.0)).collect(),
                    Some(values),
                    &shape,
                )
                .unwrap();
                assert_near(&interpolator.eval(&queries).unwrap(), &expected, id);
                assert_near(
                    &interpolator.derivative(&queries, 1).unwrap(),
                    &expected_derivative1,
                    &format!("{id} first derivative"),
                );
                assert_near(
                    &interpolator.derivative(&queries, 2).unwrap(),
                    &expected_derivative2,
                    &format!("{id} second derivative"),
                );
                assert_near(
                    &interpolator.eval(&queries).unwrap(),
                    &oracle,
                    &format!("{id} closed form"),
                );
                assert_near(
                    &interpolator.derivative(&queries, 1).unwrap(),
                    &oracle_derivative1,
                    &format!("{id} first derivative closed form"),
                );
                assert_near(
                    &interpolator.derivative(&queries, 2).unwrap(),
                    &oracle_derivative2,
                    &format!("{id} second derivative closed form"),
                );
                assert_weights_up_to_scale(interpolator.weights(), &reference_weights, id);
            }
            "add_xi_scipy_bug" => {
                // This frozen SciPy output is deliberately wrong; the expected Rust result is the independent x^2 oracle.
                assert_near(
                    &expected,
                    &[C::new(1.0, 0.0)],
                    "SciPy add_xi output captured in fixture",
                );
                assert_near(
                    &expected_derivative1,
                    &[C::new(0.2, 0.0)],
                    "SciPy add_xi derivative captured in fixture",
                );
                assert_near(&oracle, &[C::new(0.25, 0.0)], "x^2 value oracle");
                assert_near(
                    &oracle_derivative1,
                    &[C::new(1.0, 0.0)],
                    "x^2 derivative oracle",
                );

                let points = vector(&row, "points_re");
                let values = vector(&row, "values_re");
                let mut interpolator = BarycentricInterpolator::<f64>::new(
                    points[..2].to_vec(),
                    Some(values[..2].to_vec()),
                    &[],
                )
                .unwrap();
                interpolator
                    .add_xi(&points[2..], Some(&values[2..]))
                    .unwrap();
                assert_near(
                    &interpolator
                        .eval(&queries.iter().map(|x| x.re).collect::<Vec<_>>())
                        .unwrap()
                        .iter()
                        .map(|&x| C::new(x, 0.0))
                        .collect::<Vec<_>>(),
                    &oracle,
                    "add_xi polynomial value",
                );
                assert_near(
                    &interpolator
                        .derivative(&queries.iter().map(|x| x.re).collect::<Vec<_>>(), 1)
                        .unwrap()
                        .iter()
                        .map(|&x| C::new(x, 0.0))
                        .collect::<Vec<_>>(),
                    &oracle_derivative1,
                    "add_xi polynomial derivative",
                );
                assert_near(
                    &interpolator
                        .derivative(&queries.iter().map(|x| x.re).collect::<Vec<_>>(), 2)
                        .unwrap()
                        .iter()
                        .map(|&x| C::new(x, 0.0))
                        .collect::<Vec<_>>(),
                    &oracle_derivative2,
                    "add_xi second derivative",
                );
            }
            other => panic!("unknown barycentric reference case {other}"),
        }
    }
}

#[test]
fn floater_hormann_weights_match_the_closed_form_for_small_nodes() {
    // Floater–Hormann's 2007 formula gives (-1, 2, -1) for nodes 0, 1, 2 at d=1.
    let interpolator =
        FloaterHormannInterpolator::with_degree(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], 1, &[])
            .unwrap();
    assert_weights_up_to_scale(
        interpolator.weights(),
        &[C::new(-1.0, 0.0), C::new(2.0, 0.0), C::new(-1.0, 0.0)],
        "Floater–Hormann d=1 closed form",
    );
}

#[test]
fn floater_hormann_validates_degree_after_filtering_and_deduplication() {
    let error = FloaterHormannInterpolator::with_degree(
        vec![0.0, 1.0, 1.0, 2.0],
        vec![0.0, 1.0, 9.0, 4.0],
        3,
        &[],
    )
    .unwrap_err();
    assert!(matches!(
        error,
        tsci_interpolate::InterpolationError::InvalidDegree {
            degree: 3,
            nodes: 3
        }
    ));
}

#[test]
fn floater_hormann_interpolates_complex_values() {
    let points = [0.0, 1.0, 2.0].map(|x| C::new(x, 0.0));
    let values = [0.0, 1.0, 2.0].map(|x| C::new(x, x));
    let interpolator =
        FloaterHormannInterpolator::with_degree(points.to_vec(), values.to_vec(), 1, &[]).unwrap();
    assert_near(
        &interpolator
            .eval(&[C::new(0.5, 0.25), C::new(1.5, -0.5)])
            .unwrap(),
        &[C::new(0.25, 0.75), C::new(2.0, 1.0)],
        "complex Floater-Hormann interpolation of (1+i)x",
    );
}

#[test]
fn floater_hormann_reports_empty_filtered_data_and_nonfinite_nodes() {
    let error = FloaterHormannInterpolator::with_degree(
        vec![0.0, 1.0],
        vec![f64::NAN, f64::INFINITY],
        0,
        &[],
    )
    .unwrap_err();
    assert!(matches!(
        error,
        tsci_interpolate::InterpolationError::EmptyNodes
    ));

    let error =
        FloaterHormannInterpolator::with_degree(vec![0.0, f64::NAN], vec![0.0, 1.0], 0, &[])
            .unwrap_err();
    assert!(matches!(
        error,
        tsci_interpolate::InterpolationError::NonFiniteNode { index: 1 }
    ));
}

#[test]
fn polynomial_interpolator_reuses_weights_and_mutations_are_atomic() {
    let mut interpolator =
        BarycentricInterpolator::<f64>::new(vec![0.0, 1.0, 2.0], None, &[]).unwrap();
    assert!(matches!(
        interpolator.eval(&[0.5]),
        Err(tsci_interpolate::InterpolationError::ValuesUnset)
    ));
    interpolator.set_yi(Some(&[0.0, 1.0, 4.0])).unwrap();
    let original_weights = interpolator.weights().to_vec();
    assert_near(
        &interpolator
            .eval(&[0.5])
            .unwrap()
            .iter()
            .map(|&x| C::new(x, 0.0))
            .collect::<Vec<_>>(),
        &[C::new(0.25, 0.0)],
        "x^2 at 0.5",
    );
    interpolator.set_yi(Some(&[1.0, 2.0, 5.0])).unwrap();
    assert_eq!(interpolator.weights(), original_weights);
    let before_points = interpolator.points().to_vec();
    let before_values = interpolator.values().unwrap().to_vec();
    let before_eval = interpolator.eval(&[0.5]).unwrap();
    assert!(interpolator.set_yi(Some(&[1.0])).is_err());
    assert_eq!(interpolator.points(), before_points);
    assert_eq!(interpolator.values(), Some(before_values.as_slice()));
    assert_eq!(interpolator.eval(&[0.5]).unwrap(), before_eval);
    assert!(interpolator.add_xi(&[1.0], Some(&[9.0])).is_err());
    assert_eq!(interpolator.points(), before_points);
    assert_eq!(interpolator.values(), Some(before_values.as_slice()));
    assert_eq!(interpolator.eval(&[0.5]).unwrap(), before_eval);
}

#[test]
fn polynomial_derivatives_at_nodes_off_nodes_and_above_degree() {
    let interpolator =
        BarycentricInterpolator::new(vec![0.0, 1.0, 2.0], Some(vec![0.0, 1.0, 4.0]), &[]).unwrap();
    assert_near(
        &interpolator
            .derivative(&[0.0, 0.5, 2.0], 1)
            .unwrap()
            .iter()
            .map(|&x| C::new(x, 0.0))
            .collect::<Vec<_>>(),
        &[C::new(0.0, 0.0), C::new(1.0, 0.0), C::new(4.0, 0.0)],
        "x^2 first derivative on and off nodes",
    );
    assert_near(
        &interpolator
            .derivative(&[0.0, 0.5, 2.0], 2)
            .unwrap()
            .iter()
            .map(|&x| C::new(x, 0.0))
            .collect::<Vec<_>>(),
        &[C::new(2.0, 0.0); 3],
        "x^2 second derivative on and off nodes",
    );
    assert_eq!(
        interpolator.derivative(&[-1.0, 0.5], 3).unwrap(),
        vec![0.0, 0.0]
    );
    assert_eq!(
        interpolator.derivative(&[-1.0, 0.5], 8).unwrap(),
        vec![0.0, 0.0]
    );
    let derivatives = interpolator.derivatives(&[0.5], 4).unwrap();
    assert_near(
        &derivatives
            .iter()
            .map(|&x| C::new(x, 0.0))
            .collect::<Vec<_>>(),
        &[
            C::new(0.25, 0.0),
            C::new(1.0, 0.0),
            C::new(2.0, 0.0),
            C::new(0.0, 0.0),
        ],
        "all derivatives including the high-order zero",
    );
}

#[test]
fn barycentric_function_evaluates_requested_derivative_order() {
    let points = [0.0, 1.0, 2.0];
    let values = [0.0, 1.0, 4.0];
    assert_eq!(
        barycentric_interpolate(&points, &values, &[0.5], 0, &[]).unwrap(),
        vec![0.25],
    );
    assert_eq!(
        barycentric_interpolate(&points, &values, &[0.5], 1, &[]).unwrap(),
        vec![1.0],
    );
    let _complex_type_check: c64 = C::new(0.0, 0.0);
}

#[test]
fn complex_polynomial_weights_keep_subnormal_real_scaling_representable() {
    let unit = f64::from_bits(1);
    let interpolator = BarycentricInterpolator::new(
        vec![C::new(0.0, 0.0), C::new(unit, 0.0), C::new(2.0 * unit, 0.0)],
        Some(vec![C::new(0.0, 0.0), C::new(1.0, 0.0), C::new(4.0, 0.0)]),
        &[],
    )
    .unwrap();
    assert_weights_up_to_scale(
        interpolator.weights(),
        &[C::new(1.0, 0.0), C::new(-2.0, 0.0), C::new(1.0, 0.0)],
        "complex nodes with subnormal real spacing",
    );
}
