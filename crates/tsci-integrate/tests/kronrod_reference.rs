use tsci_integrate::{kronrod, KronrodError};
use tsci_specials::roots_legendre;

const REFERENCE: &str = include_str!("data/kronrod/cases.csv");
const HIGH_REFERENCE: &str = include_str!("data/kronrod/high_order_cases.csv");
const STATIC_REFERENCE: &str = include_str!("data/kronrod/static_rules.csv");
const NODE_ATOL: f64 = 1e-13;
const WEIGHT_RTOL: f64 = 2e-12;
const STATIC_NODE_ATOL: f64 = 5e-14;
const STATIC_WEIGHT_RTOL: f64 = 2e-12;

fn rows() -> Vec<(usize, String, usize, f64, f64)> {
    REFERENCE
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with("n,"))
        .map(|line| {
            let mut columns = line.split(',');
            let n = columns.next().expect("n").parse().expect("valid n");
            let kind = columns.next().expect("rule").to_owned();
            let index = columns.next().expect("index").parse().expect("valid index");
            let node = columns.next().expect("node").parse().expect("valid node");
            let weight = columns
                .next()
                .expect("weight")
                .parse()
                .expect("valid weight");
            assert!(columns.next().is_none(), "unexpected extra CSV column");
            (n, kind, index, node, weight)
        })
        .collect()
}

fn static_rows() -> Vec<(String, usize, usize, f64, f64)> {
    STATIC_REFERENCE
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with("source,"))
        .map(|line| {
            let mut columns = line.split(',');
            let source = columns.next().expect("source").to_owned();
            let n = columns.next().expect("n").parse().expect("valid n");
            let index = columns.next().expect("index").parse().expect("valid index");
            let node = columns.next().expect("node").parse().expect("valid node");
            let weight = columns
                .next()
                .expect("weight")
                .parse()
                .expect("valid weight");
            assert!(columns.next().is_none(), "unexpected extra CSV column");
            (source, n, index, node, weight)
        })
        .collect()
}

fn high_rows() -> Vec<(usize, usize, f64, f64)> {
    HIGH_REFERENCE
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with("n,"))
        .map(|line| {
            let mut columns = line.split(',');
            let n = columns.next().expect("n").parse().expect("valid n");
            let index = columns.next().expect("index").parse().expect("valid index");
            let node = columns.next().expect("node").parse().expect("valid node");
            let weight = columns
                .next()
                .expect("weight")
                .parse()
                .expect("valid weight");
            assert!(columns.next().is_none(), "unexpected extra CSV column");
            (n, index, node, weight)
        })
        .collect()
}

#[test]
fn rules_match_fifty_digit_mpmath_reference() {
    let rows = rows();
    for n in 1..=20 {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("n={n}: {error}"));
        let expected_kronrod: Vec<_> = rows
            .iter()
            .filter(|(order, kind, _, _, _)| *order == n && kind == "kronrod")
            .collect();
        let expected_gauss: Vec<_> = rows
            .iter()
            .filter(|(order, kind, _, _, _)| *order == n && kind == "gauss")
            .collect();

        assert_eq!(rule.kronrod_nodes().len(), n + 1, "n={n}");
        assert_eq!(rule.kronrod_weights().len(), n + 1, "n={n}");
        assert_eq!(rule.gauss_nodes().len(), n.div_ceil(2), "n={n}");
        assert_eq!(rule.gauss_weights().len(), n.div_ceil(2), "n={n}");
        assert_eq!(expected_kronrod.len(), n + 1, "n={n}");
        assert_eq!(expected_gauss.len(), n.div_ceil(2), "n={n}");

        for (index, row) in expected_kronrod.iter().enumerate() {
            let node_error = (rule.kronrod_nodes()[index] - row.3).abs();
            let weight_error = (rule.kronrod_weights()[index] - row.4).abs();
            assert!(
                node_error <= NODE_ATOL,
                "n={n}, Kronrod node {index}: error={node_error:e}"
            );
            assert!(
                weight_error <= WEIGHT_RTOL * row.4.abs(),
                "n={n}, Kronrod weight {index}: error={weight_error:e}"
            );
        }
        for (index, row) in expected_gauss.iter().enumerate() {
            let node_error = (rule.gauss_nodes()[index] - row.3).abs();
            let weight_error = (rule.gauss_weights()[index] - row.4).abs();
            assert!(
                node_error <= NODE_ATOL,
                "n={n}, Gauss node {index}: error={node_error:e}"
            );
            assert!(
                weight_error <= WEIGHT_RTOL * row.4.abs(),
                "n={n}, Gauss weight {index}: error={weight_error:e}"
            );
        }

        let gauss = roots_legendre(n).unwrap_or_else(|error| panic!("Gauss n={n}: {error}"));
        for i in 0..rule.gauss_nodes().len() {
            assert_eq!(
                rule.gauss_nodes()[i],
                gauss.nodes()[i],
                "n={n}, Gauss node {i}"
            );
            assert_eq!(
                rule.gauss_weights()[i],
                gauss.weights()[i],
                "n={n}, Gauss weight {i}"
            );
            assert_eq!(
                rule.kronrod_nodes()[2 * i + 1],
                rule.gauss_nodes()[i],
                "n={n}, embedded node {i}"
            );
        }
    }
}

#[test]
fn high_order_rules_match_eighty_digit_mpmath_reference() {
    let rows = high_rows();
    for n in [31, 64, 128, 256, 512] {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("n={n}: {error}"));
        let expected: Vec<_> = rows.iter().filter(|(order, _, _, _)| *order == n).collect();
        assert_eq!(expected.len(), n + 1, "n={n}");

        let order = n as f64;
        let weight_rtol = (2e-12_f64).max(order * order * f64::EPSILON);
        for row in expected {
            let index = row.1;
            let node_error = (rule.kronrod_nodes()[index] - row.2).abs();
            let weight_error = (rule.kronrod_weights()[index] - row.3).abs();
            assert!(
                node_error <= 5e-14,
                "n={n}, Kronrod node {index}: error={node_error:e}"
            );
            assert!(
                weight_error <= weight_rtol * row.3.abs(),
                "n={n}, Kronrod weight {index}: relative error={:e}, tolerance={weight_rtol:e}",
                weight_error / row.3.abs()
            );
        }
    }
}

#[test]
fn rules_are_exact_through_degree_three_n_plus_one() {
    for n in 1..=30 {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("n={n}: {error}"));
        for degree in 0..=3 * n + 1 {
            let mut got = 0.0;
            for i in 0..n {
                let x = rule.kronrod_nodes()[i];
                let pair = x.powi(degree as i32) + (-x).powi(degree as i32);
                got += rule.kronrod_weights()[i] * pair;
            }
            got += rule.kronrod_weights()[n] * 0.0f64.powi(degree as i32);
            let expected = if degree % 2 == 0 {
                2.0 / (degree as f64 + 1.0)
            } else {
                0.0
            };
            let error = (got - expected).abs();
            assert!(
                error <= 2e-13,
                "n={n}, degree={degree}: got={got:.17e}, expected={expected:.17e}, error={error:.3e}"
            );
        }
    }
}

#[test]
fn rules_match_quadpack_and_tensor4all_static_tables() {
    let rows = static_rows();
    for (source, n) in [
        ("quadpack", 7),
        ("quadpack", 10),
        ("quadpack", 15),
        ("quadpack", 20),
        ("quadpack", 25),
        ("quadpack", 30),
        ("tensor4all-rs", 7),
        ("tensor4all-rs", 15),
        ("tensor4all-rs", 20),
        ("tensor4all-rs", 25),
        ("tensor4all-rs", 30),
    ] {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("{source} n={n}: {error}"));
        let expected: Vec<_> = rows
            .iter()
            .filter(|(row_source, order, _, _, _)| row_source == source && *order == n)
            .collect();
        assert_eq!(expected.len(), n + 1, "{source} n={n}");

        for (index, row) in expected.iter().enumerate() {
            let node_error = (rule.kronrod_nodes()[index] - row.3).abs();
            let weight_error = (rule.kronrod_weights()[index] - row.4).abs();
            assert!(
                node_error <= STATIC_NODE_ATOL,
                "{source} n={n}, Kronrod node {index}: error={node_error:e}"
            );
            assert!(
                weight_error <= STATIC_WEIGHT_RTOL * row.4.abs(),
                "{source} n={n}, Kronrod weight {index}: error={weight_error:e}"
            );
        }
    }
}

#[test]
fn rules_are_generated_for_non_tabulated_orders() {
    for n in [31, 64, 128, 256, 512] {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("n={n}: {error}"));
        assert_eq!(rule.kronrod_nodes().len(), n + 1);
        assert_eq!(rule.kronrod_weights().len(), n + 1);
        assert_eq!(rule.gauss_nodes().len(), n.div_ceil(2));
        assert_eq!(rule.gauss_weights().len(), n.div_ceil(2));
        assert_eq!(rule.kronrod_nodes()[n], 0.0);
        assert!(rule
            .kronrod_nodes()
            .windows(2)
            .all(|pair| pair[0] < pair[1]));
        assert!(rule
            .kronrod_weights()
            .iter()
            .all(|weight| weight.is_finite() && *weight > 0.0));

        let total_weight =
            2.0 * rule.kronrod_weights()[..n].iter().sum::<f64>() + rule.kronrod_weights()[n];
        assert!(
            (total_weight - 2.0).abs() < 5e-14,
            "n={n}: {total_weight:.17e}"
        );
        for (i, &node) in rule.gauss_nodes().iter().enumerate() {
            assert_eq!(
                rule.kronrod_nodes()[2 * i + 1],
                node,
                "n={n}, embedded node {i}"
            );
        }
    }
}

#[test]
fn invalid_orders_return_typed_errors() {
    assert!(matches!(kronrod(0), Err(KronrodError::GaussRule(_))));
    assert!(matches!(
        kronrod(513),
        Err(KronrodError::UnsupportedOrder { n: 513, max: 512 })
    ));
    assert!(matches!(
        kronrod(usize::MAX),
        Err(KronrodError::OrderOverflow { n: usize::MAX })
    ));
}
