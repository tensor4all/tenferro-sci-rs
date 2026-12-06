use tsci_specials::{
    roots_chebyc, roots_chebys, roots_chebyt, roots_chebyu, roots_gegenbauer, roots_genlaguerre,
    roots_hermite, roots_hermitenorm, roots_jacobi, roots_laguerre, roots_legendre,
    roots_sh_chebyt, roots_sh_chebyu, roots_sh_jacobi, roots_sh_legendre, GaussRule,
    GaussRuleErrorKind,
};

const REFERENCE: &str = include_str!("data/gauss_roots.csv");
const NODE_MPMATH_RTOL: f64 = 8e-14;
const WEIGHT_MPMATH_RTOL: f64 = 2e-12;
const MU_MPMATH_RTOL: f64 = 5e-14;
const NODE_SCIPY_RTOL: f64 = 8e-14;
const WEIGHT_SCIPY_RTOL: f64 = 3e-12;
const MU_SCIPY_RTOL: f64 = 5e-14;
const EXACTNESS_RTOL: f64 = 5e-12;

#[derive(Debug)]
struct Fixture {
    id: String,
    family: String,
    n: usize,
    alpha: f64,
    beta: f64,
    nodes_mpmath: Vec<f64>,
    weights_mpmath: Vec<f64>,
    mu_mpmath: f64,
    moments_mpmath: Vec<f64>,
    nodes_scipy: Vec<f64>,
    weights_scipy: Vec<f64>,
    mu_scipy: f64,
}

fn vector(cell: &str) -> Vec<f64> {
    if cell.is_empty() {
        Vec::new()
    } else {
        cell.split(';')
            .map(|value| value.parse::<f64>().expect("valid numeric reference cell"))
            .collect()
    }
}

fn fixtures() -> Vec<Fixture> {
    REFERENCE
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with("id,"))
        .map(|line| {
            let fields = line.split(',').collect::<Vec<_>>();
            assert_eq!(fields.len(), 12, "reference CSV row shape");
            Fixture {
                id: fields[0].to_owned(),
                family: fields[1].to_owned(),
                n: fields[2].parse().expect("valid quadrature order"),
                alpha: fields[3].parse().expect("valid first parameter"),
                beta: fields[4].parse().expect("valid second parameter"),
                nodes_mpmath: vector(fields[5]),
                weights_mpmath: vector(fields[6]),
                mu_mpmath: fields[7].parse().expect("valid mathematical mass"),
                moments_mpmath: vector(fields[8]),
                nodes_scipy: vector(fields[9]),
                weights_scipy: vector(fields[10]),
                mu_scipy: fields[11].parse().expect("valid SciPy mass"),
            }
        })
        .collect()
}

fn rule(fixture: &Fixture) -> GaussRule {
    let result = match fixture.family.as_str() {
        "roots_legendre" => roots_legendre(fixture.n),
        "roots_jacobi" => roots_jacobi(fixture.n, fixture.alpha, fixture.beta),
        "roots_laguerre" => roots_laguerre(fixture.n),
        "roots_genlaguerre" => roots_genlaguerre(fixture.n, fixture.alpha),
        "roots_hermite" => roots_hermite(fixture.n),
        "roots_hermitenorm" => roots_hermitenorm(fixture.n),
        "roots_gegenbauer" => roots_gegenbauer(fixture.n, fixture.alpha),
        "roots_chebyt" => roots_chebyt(fixture.n),
        "roots_chebyu" => roots_chebyu(fixture.n),
        "roots_chebyc" => roots_chebyc(fixture.n),
        "roots_chebys" => roots_chebys(fixture.n),
        "roots_sh_legendre" => roots_sh_legendre(fixture.n),
        "roots_sh_jacobi" => roots_sh_jacobi(fixture.n, fixture.alpha, fixture.beta),
        "roots_sh_chebyt" => roots_sh_chebyt(fixture.n),
        "roots_sh_chebyu" => roots_sh_chebyu(fixture.n),
        other => panic!("unknown reference family {other}"),
    };
    result.unwrap_or_else(|error| panic!("{} returned an error: {error}", fixture.id))
}

fn assert_nodes(actual: &[f64], expected: &[f64], relative_tolerance: f64, id: &str, source: &str) {
    assert_eq!(actual.len(), expected.len(), "{id}: {source} node count");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let bound = relative_tolerance * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= bound,
            "{id}: node[{index}]={got:.17e}, {source}={want:.17e}, abs error={:.3e}, tolerance={bound:.3e}",
            (got - want).abs(),
        );
    }
}

fn assert_weights(
    actual: &[f64],
    expected: &[f64],
    relative_tolerance: f64,
    id: &str,
    source: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{id}: {source} weight count");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let bound = relative_tolerance * want.abs();
        assert!(
            (got - want).abs() <= bound,
            "{id}: weight[{index}]={got:.17e}, {source}={want:.17e}, abs error={:.3e}, tolerance={bound:.3e}",
            (got - want).abs(),
        );
    }
}

fn assert_mass(actual: f64, expected: f64, relative_tolerance: f64, id: &str, source: &str) {
    let bound = relative_tolerance * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= bound,
        "{id}: mu={actual:.17e}, {source}={expected:.17e}, abs error={:.3e}, tolerance={bound:.3e}",
        (actual - expected).abs(),
    );
}

#[test]
fn nodes_weights_and_mu_match_mpmath() {
    for fixture in fixtures() {
        let actual = rule(&fixture);
        assert!(
            actual.nodes().windows(2).all(|pair| pair[0] < pair[1]),
            "{}: nodes must be strictly increasing",
            fixture.id,
        );
        assert_nodes(
            actual.nodes(),
            &fixture.nodes_mpmath,
            NODE_MPMATH_RTOL,
            &fixture.id,
            "mpmath",
        );
        assert_weights(
            actual.weights(),
            &fixture.weights_mpmath,
            WEIGHT_MPMATH_RTOL,
            &fixture.id,
            "mpmath",
        );
        assert_mass(
            actual.mu(),
            fixture.mu_mpmath,
            MU_MPMATH_RTOL,
            &fixture.id,
            "mpmath",
        );
    }
}

#[test]
fn nodes_weights_and_mu_match_scipy_1163_separately() {
    for fixture in fixtures() {
        let actual = rule(&fixture);
        assert_nodes(
            actual.nodes(),
            &fixture.nodes_scipy,
            NODE_SCIPY_RTOL,
            &fixture.id,
            "SciPy 1.16.3",
        );
        assert_weights(
            actual.weights(),
            &fixture.weights_scipy,
            WEIGHT_SCIPY_RTOL,
            &fixture.id,
            "SciPy 1.16.3",
        );
        assert_mass(
            actual.mu(),
            fixture.mu_scipy,
            MU_SCIPY_RTOL,
            &fixture.id,
            "SciPy 1.16.3",
        );
    }
}

#[test]
fn rules_integrate_every_monomial_through_degree_two_n_minus_one() {
    for fixture in fixtures()
        .into_iter()
        .filter(|fixture| !fixture.moments_mpmath.is_empty())
    {
        let actual = rule(&fixture);
        assert_eq!(fixture.moments_mpmath.len(), 2 * fixture.n);
        for (degree, &expected) in fixture.moments_mpmath.iter().enumerate() {
            let mut observed = 0.0;
            let mut scale = expected.abs().max(1.0);
            for (&node, &weight) in actual.nodes().iter().zip(actual.weights()) {
                let term = weight * node.powi(degree as i32);
                observed += term;
                scale = scale.max(term.abs());
            }
            let bound = EXACTNESS_RTOL * scale * fixture.n as f64;
            assert!(
                (observed - expected).abs() <= bound,
                "{}: degree {degree}, observed={observed:.17e}, mpmath={expected:.17e}, abs error={:.3e}, tolerance={bound:.3e}",
                fixture.id,
                (observed - expected).abs(),
            );
        }
    }
}

#[test]
fn hermite_asymptotic_switch_is_checked_at_150_151_and_257() {
    for family in ["roots_hermite", "roots_hermitenorm"] {
        for n in [150, 151, 257] {
            let fixture = fixtures()
                .into_iter()
                .find(|fixture| fixture.family == family && fixture.n == n)
                .unwrap_or_else(|| panic!("missing switch fixture {family}:{n}"));
            let actual = rule(&fixture);
            assert_nodes(
                actual.nodes(),
                &fixture.nodes_mpmath,
                NODE_MPMATH_RTOL,
                &fixture.id,
                "mpmath at the Hermite switch",
            );
            assert_weights(
                actual.weights(),
                &fixture.weights_mpmath,
                WEIGHT_MPMATH_RTOL,
                &fixture.id,
                "mpmath at the Hermite switch",
            );
        }
    }
}

#[test]
fn invalid_orders_and_parameters_return_typed_errors() {
    assert_eq!(
        roots_legendre(0).expect_err("zero order is invalid").kind(),
        GaussRuleErrorKind::InvalidOrder,
    );
    assert_eq!(
        roots_legendre(4097)
            .expect_err("orders above the supported bound are invalid")
            .kind(),
        GaussRuleErrorKind::InvalidOrder,
    );
    assert_eq!(
        roots_jacobi(4, -1.0, 0.0)
            .expect_err("alpha must exceed -1")
            .kind(),
        GaussRuleErrorKind::InvalidParameter,
    );
    assert_eq!(
        roots_genlaguerre(4, f64::NAN)
            .expect_err("alpha must be finite")
            .kind(),
        GaussRuleErrorKind::InvalidParameter,
    );
    assert_eq!(
        roots_gegenbauer(4, -0.5)
            .expect_err("alpha must exceed -1/2")
            .kind(),
        GaussRuleErrorKind::InvalidParameter,
    );
    assert_eq!(
        roots_sh_jacobi(4, 1.0, 0.0)
            .expect_err("q must be positive")
            .kind(),
        GaussRuleErrorKind::InvalidParameter,
    );
}

#[test]
fn direct_chebyshev_rules_preserve_symmetry_and_analytic_moments() {
    use std::f64::consts::PI;
    type Constructor = fn(usize) -> Result<GaussRule, tsci_specials::GaussRuleError>;
    // In the normalized coordinate t in [-1, 1], the even moments of
    // arcsine and semicircle probability measures come from beta integrals.
    let first = [1.0, 0.0, 0.5, 0.0, 3.0 / 8.0, 0.0, 5.0 / 16.0, 0.0];
    let second = [1.0, 0.0, 0.25, 0.0, 1.0 / 8.0, 0.0, 5.0 / 64.0, 0.0];
    let rules: [(Constructor, f64, f64, f64, [f64; 8]); 6] = [
        (roots_chebyt, 0.0, 1.0, PI, first),
        (roots_chebyu, 0.0, 1.0, PI / 2.0, second),
        (roots_chebyc, 0.0, 2.0, 2.0 * PI, first),
        (roots_chebys, 0.0, 2.0, PI, second),
        (roots_sh_chebyt, 0.5, 0.5, PI, first),
        (roots_sh_chebyu, 0.5, 0.5, PI / 8.0, second),
    ];
    for (construct, center, radius, mass, moments) in rules {
        for invalid in [0, usize::MAX] {
            assert_eq!(
                construct(invalid).unwrap_err().kind(),
                GaussRuleErrorKind::InvalidOrder
            );
        }
        for n in [31, 32, 160, 4096] {
            let rule = construct(n).unwrap();
            let nodes = rule.nodes();
            let weights = rule.weights();
            assert_eq!(nodes.len(), n);
            assert_eq!(weights.len(), n);
            assert!(nodes.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(nodes.iter().all(|&x| (x - center).abs() < radius));
            assert!(weights.iter().all(|&w| w.is_finite() && w > 0.0));
            for i in 0..n / 2 {
                let j = n - 1 - i;
                assert_eq!(nodes[i] + nodes[j], 2.0 * center);
                assert_eq!(weights[i], weights[j]);
            }
            if n % 2 == 1 {
                assert_eq!(nodes[n / 2], center);
            }
            assert_mass(
                rule.mu(),
                mass,
                MU_MPMATH_RTOL,
                "Chebyshev",
                "analytic mass",
            );
            for (degree, expected) in moments.into_iter().enumerate() {
                let observed: f64 = nodes
                    .iter()
                    .zip(weights)
                    .map(|(&x, &w)| w * ((x - center) / radius).powi(degree as i32))
                    .sum();
                assert!(
                    (observed - mass * expected).abs() <= 2e-13 * mass,
                    "n={n}, degree={degree}: {observed:e} vs {:e}",
                    mass * expected
                );
            }
        }
    }
}

#[test]
fn direct_shifted_chebyshev_resolves_the_leftmost_node_at_max_order() {
    // mpmath 1.3.0 at 256 and 640 bits, evaluated as (1-cos(theta))/2.
    for (rule, expected) in [
        (roots_sh_chebyt(4096).unwrap(), 3.6767141074427637e-08_f64),
        (roots_sh_chebyu(4096).unwrap(), 1.4699677436351626e-07_f64),
    ] {
        let actual = rule.nodes()[0];
        assert!(
            (actual - expected).abs() <= 5e-15 * expected,
            "left node: {actual:e} vs {expected:e}"
        );
    }
}

const EIGENSOLVE_LIMIT: usize = 4096;

fn assert_over_limit(name: &str, over: Result<GaussRule, tsci_specials::GaussRuleError>) {
    let error = over
        .err()
        .unwrap_or_else(|| panic!("{name}({}) must be rejected", EIGENSOLVE_LIMIT + 1));
    assert_eq!(error.kind(), GaussRuleErrorKind::InvalidOrder, "{name}");
    let message = error.to_string();
    assert!(
        message.contains("4096") && message.contains("4097"),
        "{name}: {message}"
    );
}

fn assert_accepted_at_limit(name: &str, rule: Result<GaussRule, tsci_specials::GaussRuleError>) {
    let rule = rule.unwrap_or_else(|e| panic!("{name}({EIGENSOLVE_LIMIT}) must be accepted: {e}"));
    assert_eq!(rule.nodes().len(), EIGENSOLVE_LIMIT, "{name}");
    assert_eq!(rule.weights().len(), EIGENSOLVE_LIMIT, "{name}");
}

// Every eigensolve-backed constructor validates the order with the same
// check, so each one rejects 4097 with InvalidOrder (instant).
#[test]
fn eigensolve_families_reject_4097() {
    let over = EIGENSOLVE_LIMIT + 1;
    assert_over_limit("roots_legendre", roots_legendre(over));
    assert_over_limit("roots_sh_legendre", roots_sh_legendre(over));
    assert_over_limit("roots_laguerre", roots_laguerre(over));
    assert_over_limit("roots_hermite", roots_hermite(over));
    assert_over_limit("roots_hermitenorm", roots_hermitenorm(over));
    assert_over_limit("roots_jacobi", roots_jacobi(over, 0.5, -0.25));
    assert_over_limit("roots_genlaguerre", roots_genlaguerre(over, 0.5));
    assert_over_limit("roots_gegenbauer", roots_gegenbauer(over, 0.75));
    assert_over_limit("roots_sh_jacobi", roots_sh_jacobi(over, 2.0, 1.5));
}

// The Hermite families switch to the asymptotic path above 150 and accept
// 4096 in about a second.
#[test]
fn hermite_families_accept_4096() {
    assert_accepted_at_limit("roots_hermite", roots_hermite(EIGENSOLVE_LIMIT));
    assert_accepted_at_limit("roots_hermitenorm", roots_hermitenorm(EIGENSOLVE_LIMIT));
}

// Golub-Welsch at the limit: the Legendre family stands for the other
// Golub-Welsch constructors that share `_gen_roots_and_weights`; the 4096
// eigensolve takes about ten seconds, so only one family runs it.
#[test]
fn legendre_accepts_4096() {
    assert_accepted_at_limit("roots_legendre", roots_legendre(EIGENSOLVE_LIMIT));
}

// Passing the order check does not guarantee a rule: Laguerre polishing
// overflows well below 4096. The failure is NumericalFailure, never
// InvalidOrder. 256 is the last order checked to succeed.
#[test]
fn laguerre_accepts_256_and_fails_numerically_at_512() {
    assert_accepted_at_limit_n("roots_laguerre", roots_laguerre(256), 256);
    assert_accepted_at_limit_n("roots_genlaguerre", roots_genlaguerre(256, 0.5), 256);
    for result in [roots_laguerre(512), roots_genlaguerre(512, 0.5)] {
        assert_eq!(
            result.expect_err("512 overflows the polishing step").kind(),
            GaussRuleErrorKind::NumericalFailure
        );
    }
}

fn assert_accepted_at_limit_n(
    name: &str,
    rule: Result<GaussRule, tsci_specials::GaussRuleError>,
    n: usize,
) {
    let rule = rule.unwrap_or_else(|e| panic!("{name}({n}) must be accepted: {e}"));
    assert_eq!(rule.nodes().len(), n, "{name}");
}

#[test]
fn chebyshev_families_are_uncapped_and_reject_only_zero_and_unallocatable_orders() {
    type Ctor = fn(usize) -> Result<GaussRule, tsci_specials::GaussRuleError>;
    let families: [(&str, Ctor, f64); 6] = [
        ("roots_chebyt", roots_chebyt, std::f64::consts::PI),
        ("roots_chebyu", roots_chebyu, std::f64::consts::FRAC_PI_2),
        ("roots_chebyc", roots_chebyc, 2.0 * std::f64::consts::PI),
        ("roots_chebys", roots_chebys, std::f64::consts::PI),
        ("roots_sh_chebyt", roots_sh_chebyt, std::f64::consts::PI),
        (
            "roots_sh_chebyu",
            roots_sh_chebyu,
            std::f64::consts::FRAC_PI_8,
        ),
    ];
    for (name, ctor, mu) in families {
        // Accept at and just above the eigensolve limit, and far above it.
        for n in [EIGENSOLVE_LIMIT, EIGENSOLVE_LIMIT + 1, 10_000, 100_001] {
            let rule = ctor(n).unwrap_or_else(|e| panic!("{name}({n}) must be accepted: {e}"));
            assert_eq!(rule.nodes().len(), n, "{name}({n})");
            assert_eq!(rule.weights().len(), n, "{name}({n})");
            assert!((rule.mu() - mu).abs() <= 1e-15 * mu, "{name}({n}) mu");
            let total: f64 = rule.weights().iter().sum();
            assert!(
                (total - mu).abs() <= 1e-10 * mu,
                "{name}({n}) weight sum {total}"
            );
            assert!(
                rule.nodes().windows(2).all(|w| w[0] < w[1]),
                "{name}({n}) order"
            );
        }
        // Reject exactly zero and an order whose vectors cannot be allocated.
        for n in [0, usize::MAX] {
            let kind = ctor(n)
                .err()
                .unwrap_or_else(|| panic!("{name}({n}) must be rejected"))
                .kind();
            assert_eq!(kind, GaussRuleErrorKind::InvalidOrder, "{name}({n})");
        }
    }
}

#[test]
fn chebyshev_t_large_order_matches_closed_form_nodes() {
    // x_k = cos((2k+1) pi / (2n)), weights pi/n (DLMF 3.5.23): checked at n = 10000.
    let n = 10_000_usize;
    let rule = roots_chebyt(n).expect("n = 10000 is supported");
    for k in [0, 1, 4999, 5000, 9999] {
        let expected = -((2 * k + 1) as f64 * std::f64::consts::PI / (2.0 * n as f64)).cos();
        assert!((rule.nodes()[k] - expected).abs() <= 1e-15, "node {k}");
        assert!((rule.weights()[k] - std::f64::consts::PI / n as f64).abs() <= 1e-18);
    }
}
