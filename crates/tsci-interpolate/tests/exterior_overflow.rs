//! Far-exterior polynomial derivatives whose exact value exceeds the binary64
//! range must return infinity with the sign of the exact derivative.
//!
//! `data/exterior_overflow_samples.txt` pins the exact binary64 nodes
//! `-cos(pi j / 199)` and samples (hexadecimal bit patterns) of four functions,
//! because low-bit changes in the samples can change far-exterior results. The
//! reference signs come from exact rational arithmetic on those stored samples.

use tsci_interpolate::BarycentricInterpolator;

const INF: f64 = f64::INFINITY;
const SAMPLES: &str = include_str!("data/exterior_overflow_samples.txt");

struct Case {
    name: &'static str,
    query: f64,
    nodes: Vec<f64>,
    values: Vec<f64>,
}

fn case(name: &'static str) -> Case {
    let mut lines = SAMPLES.lines();
    while let Some(header) = lines.next() {
        let mut fields = header.split_whitespace();
        let (label, query) = (fields.next().unwrap(), fields.next().unwrap());
        let rows: Vec<(f64, f64)> = lines
            .by_ref()
            .take(200)
            .map(|line| {
                let mut bits = line
                    .split_whitespace()
                    .map(|hex| f64::from_bits(u64::from_str_radix(hex, 16).unwrap()));
                (bits.next().unwrap(), bits.next().unwrap())
            })
            .collect();
        if label == name {
            return Case {
                name,
                query: query.parse().unwrap(),
                nodes: rows.iter().map(|row| row.0).collect(),
                values: rows.iter().map(|row| row.1).collect(),
            };
        }
    }
    panic!("missing case {name}");
}

fn interpolator(case: &Case) -> BarycentricInterpolator<f64> {
    BarycentricInterpolator::new(case.nodes.clone(), Some(case.values.clone()), &[]).unwrap()
}

/// (case, signs of the derivatives of order 0, 1 and 2 at the query)
const ROWS: [(&str, [f64; 3]); 4] = [
    ("cubic", [-INF, INF, -INF]),
    ("cos3", [INF, -INF, INF]),
    ("exp", [-INF, INF, -INF]),
    ("runge", [-INF, -INF, -INF]),
];

#[test]
fn single_order_derivative_keeps_the_sign_of_an_overflow() {
    for (name, expected) in ROWS {
        let case = case(name);
        let p = interpolator(&case);
        assert_eq!(
            p.derivative(&[case.query], 1).unwrap(),
            [expected[1]],
            "{}",
            case.name
        );
        assert_eq!(
            p.derivative(&[case.query], 2).unwrap(),
            [expected[2]],
            "{}",
            case.name
        );
        assert_eq!(
            p.derivative(&[case.query], 0).unwrap(),
            [expected[0]],
            "{}",
            case.name
        );
    }
}

#[test]
fn multi_order_derivatives_keep_the_sign_of_an_overflow() {
    for (name, expected) in ROWS {
        let case = case(name);
        let p = interpolator(&case);
        assert_eq!(
            p.derivatives(&[case.query], 3).unwrap(),
            expected,
            "{}",
            case.name
        );
    }
}

#[test]
fn batch_mixes_finite_and_overflowing_outputs() {
    let exp = case("exp");
    let (q, nodes) = (exp.query, exp.nodes.clone());
    let p = interpolator(&exp);

    // Queries: overflowing, interior, overflowing on the other side.
    let queries = [q, 0.25, -q];
    let batch = p.derivatives(&queries, 3).unwrap();
    // Derivative-major layout: order, then query.
    for order in 0..3 {
        for (i, &x) in queries.iter().enumerate() {
            let expected = p.derivatives(&[x], 3).unwrap()[order];
            let actual = batch[order * 3 + i];
            if expected.is_infinite() {
                assert_eq!(actual, expected, "order {order} query {x}");
            } else {
                assert!((actual - expected).abs() <= 1e-12 * expected.abs().max(1.0));
            }
        }
    }
    assert_eq!(batch[3], p.derivative(&[q], 1).unwrap()[0]);
    assert_eq!(batch[3], INF);
    assert!(batch[4].is_finite() && (batch[4] - 0.25_f64.exp()).abs() < 1e-8);

    // Trailing batch dimension: an overflowing column next to a constant one.
    let mut values = Vec::new();
    for &y in &exp.values {
        values.extend([y, 1.0]);
    }
    let p = BarycentricInterpolator::new(nodes, Some(values), &[2]).unwrap();
    assert_eq!(p.derivative(&[q], 1).unwrap(), [INF, 0.0]);
    assert_eq!(
        p.derivatives(&[q], 3).unwrap(),
        [-INF, 1.0, INF, 0.0, -INF, 0.0]
    );
}
