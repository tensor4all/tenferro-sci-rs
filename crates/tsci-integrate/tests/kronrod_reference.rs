use tsci_integrate::{kronrod, KronrodError, MAX_KRONROD_ORDER};

const REFERENCE: &str = include_str!("data/kronrod/cases.csv");
const HIGH_REFERENCE: &str = include_str!("data/kronrod/high_order_cases.csv");
const STATIC_REFERENCE: &str = include_str!("data/kronrod/static_rules.csv");
/// Orders of `cases.csv` (50-digit mpmath).
const ORDERS: [usize; 22] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 25, 30,
];
/// Orders of `high_order_cases.csv` (80-digit mpmath).
const HIGH_ORDERS: [usize; 5] = [31, 64, 128, 256, 512];
const NODE_ATOL: f64 = 1e-13;
const WEIGHT_RTOL: f64 = 2e-12;
const HIGH_NODE_ATOL: f64 = 5e-14;
const STATIC_NODE_ATOL: f64 = 5e-14;
const STATIC_WEIGHT_RTOL: f64 = 2e-12;

fn rows(table: &str) -> Vec<(usize, String, usize, f64, f64)> {
    table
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

fn static_rows() -> Vec<(String, usize, String, usize, f64, f64)> {
    STATIC_REFERENCE
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with("source,"))
        .map(|line| {
            let mut columns = line.split(',');
            let source = columns.next().expect("source").to_owned();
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
            (source, n, kind, index, node, weight)
        })
        .collect()
}

/// The rows of one rule (`"kronrod"` or `"gauss"`) of order `n`, in index order.
fn rule_rows<'a>(
    rows: &'a [(usize, String, usize, f64, f64)],
    n: usize,
    kind: &str,
) -> Vec<&'a (usize, String, usize, f64, f64)> {
    let selected: Vec<_> = rows
        .iter()
        .filter(|(order, rule, _, _, _)| *order == n && rule == kind)
        .collect();
    for (index, row) in selected.iter().enumerate() {
        assert_eq!(row.2, index, "n={n} {kind}: rows out of order");
    }
    selected
}

/// Compare one half rule with reference rows: nodes absolute, weights relative.
fn assert_rule_matches(
    nodes: &[f64],
    weights: &[f64],
    expected: &[&(usize, String, usize, f64, f64)],
    node_atol: f64,
    weight_rtol: f64,
    what: &str,
) {
    assert_eq!(nodes.len(), expected.len(), "{what}: length");
    assert_eq!(weights.len(), expected.len(), "{what}: length");
    for (index, row) in expected.iter().enumerate() {
        let node_error = (nodes[index] - row.3).abs();
        let weight_error = (weights[index] - row.4).abs() / row.4.abs();
        assert!(
            node_error <= node_atol,
            "{what}, node {index}: error={node_error:e}, tolerance={node_atol:e}"
        );
        assert!(
            weight_error <= weight_rtol,
            "{what}, weight {index}: relative error={weight_error:e}, tolerance={weight_rtol:e}"
        );
    }
}

#[test]
fn rules_match_fifty_digit_mpmath_reference() {
    let rows = rows(REFERENCE);
    for n in ORDERS {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("n={n}: {error}"));
        assert_rule_matches(
            rule.kronrod_nodes(),
            rule.kronrod_weights(),
            &rule_rows(&rows, n, "kronrod"),
            NODE_ATOL,
            WEIGHT_RTOL,
            &format!("n={n} Kronrod"),
        );
        assert_rule_matches(
            rule.gauss_nodes(),
            rule.gauss_weights(),
            &rule_rows(&rows, n, "gauss"),
            NODE_ATOL,
            WEIGHT_RTOL,
            &format!("n={n} Gauss"),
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
fn high_order_rules_match_eighty_digit_mpmath_reference() {
    let rows = rows(HIGH_REFERENCE);
    for n in HIGH_ORDERS {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("n={n}: {error}"));
        // Measured against this table: Kronrod weights within 2.4e-12 through
        // n = 256 and 2.3e-11 at n = 512 (QuadGK.jl's binary64 `kronrod`:
        // 2.4e-11), Gauss weights within 6.9e-13; nodes within 1.2e-16.
        let order = n as f64;
        let weight_rtol = WEIGHT_RTOL.max(order * order * f64::EPSILON);
        assert_rule_matches(
            rule.kronrod_nodes(),
            rule.kronrod_weights(),
            &rule_rows(&rows, n, "kronrod"),
            HIGH_NODE_ATOL,
            weight_rtol,
            &format!("n={n} Kronrod"),
        );
        assert_rule_matches(
            rule.gauss_nodes(),
            rule.gauss_weights(),
            &rule_rows(&rows, n, "gauss"),
            HIGH_NODE_ATOL,
            weight_rtol,
            &format!("n={n} Gauss"),
        );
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

/// `sum_i w_i P_k(x_i)` over the full symmetric rule for even `k <= degree`;
/// odd degrees vanish by symmetry. The last node of `nodes` is the center.
fn even_legendre_sums(nodes: &[f64], weights: &[f64], degree: usize) -> Vec<f64> {
    let mut sums = vec![0.0; degree + 1];
    for (index, (&x, &w)) in nodes.iter().zip(weights).enumerate() {
        let weight = if index + 1 == nodes.len() { w } else { 2.0 * w };
        let (mut previous, mut current) = (1.0, x);
        sums[0] += weight;
        for j in 1..degree {
            let jf = j as f64;
            let next = ((2.0 * jf + 1.0) * x * current - jf * previous) / (jf + 1.0);
            previous = current;
            current = next;
            if (j + 1) % 2 == 0 {
                sums[j + 1] += weight * current;
            }
        }
    }
    sums
}

#[test]
fn high_order_rules_are_exact_for_legendre_polynomials() {
    // Independent of the reference tables: the rule integrates P_0 .. P_{3n+1}
    // (int P_k = 2 [k == 0]); P_k is evaluated by its three-term recurrence.
    // Measured: at most 2.2e-15 for every order through 512.
    for n in HIGH_ORDERS {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("n={n}: {error}"));
        let sums = even_legendre_sums(rule.kronrod_nodes(), rule.kronrod_weights(), 3 * n + 1);
        for (k, &total) in sums.iter().enumerate() {
            let expected = if k == 0 { 2.0 } else { 0.0 };
            let error = (total - expected).abs();
            assert!(error <= 4e-15, "n={n}, P_{k}: error={error:e}");
        }
    }
}

#[test]
fn rules_match_quadpack_and_tensor4all_static_tables() {
    let rows = static_rows();
    for (source, kind, n) in [
        ("quadpack", "kronrod", 7),
        ("quadpack", "kronrod", 10),
        ("quadpack", "kronrod", 15),
        ("quadpack", "kronrod", 20),
        ("quadpack", "kronrod", 25),
        ("quadpack", "kronrod", 30),
        ("quadpack", "gauss", 7),
        ("quadpack", "gauss", 10),
        ("quadpack", "gauss", 15),
        ("quadpack", "gauss", 20),
        ("quadpack", "gauss", 25),
        ("quadpack", "gauss", 30),
        ("tensor4all-rs", "kronrod", 7),
        ("tensor4all-rs", "kronrod", 15),
        ("tensor4all-rs", "kronrod", 20),
        ("tensor4all-rs", "kronrod", 25),
        ("tensor4all-rs", "kronrod", 30),
    ] {
        let rule = kronrod(n).unwrap_or_else(|error| panic!("{source} n={n}: {error}"));
        let expected: Vec<_> = rows
            .iter()
            .filter(|(row_source, order, rule, _, _, _)| {
                row_source == source && *order == n && rule == kind
            })
            .map(|(_, order, rule, index, node, weight)| {
                (*order, rule.clone(), *index, *node, *weight)
            })
            .collect();
        let expected: Vec<_> = expected.iter().collect();
        let (nodes, weights) = if kind == "kronrod" {
            (rule.kronrod_nodes(), rule.kronrod_weights())
        } else {
            (rule.gauss_nodes(), rule.gauss_weights())
        };
        assert_rule_matches(
            nodes,
            weights,
            &expected,
            STATIC_NODE_ATOL,
            STATIC_WEIGHT_RTOL,
            &format!("{source} n={n} {kind}"),
        );
    }
}

#[test]
fn rules_are_generated_for_non_tabulated_orders() {
    for n in [31, 64, 128, 256, 400, 511, 512] {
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
    for n in [0, MAX_KRONROD_ORDER + 1, usize::MAX] {
        assert!(
            matches!(
                kronrod(n),
                Err(KronrodError::InvalidOrder { n: got, max: 512 }) if got == n
            ),
            "n={n}"
        );
    }
}
