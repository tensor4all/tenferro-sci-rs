//! Fixed-input regressions for tensor4all/tenferro-sci-rs#123-#128 and #171.
//!
//! The expected constants are printed by `scripts/gen_specials_defects_reference.py`
//! (`uv run scripts/gen_specials_defects_reference.py`): mpmath 1.3.0 evaluated
//! from the exact binary64 inputs at 300 and 500 bits, which must agree to
//! 1e-60 relative. Closed forms are stated next to each test. Nothing here is
//! random or downloaded.

use tsci_specials::{
    diric, kl_div, logsumexp_with_sign, polygamma, pseudo_huber, roots_gegenbauer,
};

fn assert_rel(label: &str, got: f64, want: f64, rtol: f64) {
    let error = (got - want).abs();
    assert!(
        error <= rtol * want.abs(),
        "{label}: got {got:e}, want {want:e}, relative error {:e}",
        error / want.abs()
    );
}

#[test]
fn issue_123_diric_near_multiples_of_two_pi_and_huge_phase() {
    assert_rel("near 2π", diric(6.283185307279586, 20.0), -1.0, 2e-10);
    assert_rel("huge x", diric(1e308, 8.0), 0.12235581891988938, 2e-10);
    assert_rel(
        "control",
        diric(6.284185307179587, 20.0),
        -0.9999833750826399,
        2e-10,
    );
    // Removable-singularity limit signs are preserved: (-1)^(k(n-1)).
    assert_eq!(diric(2.0 * core::f64::consts::PI, 2.0), -1.0);
    assert_eq!(diric(2.0 * core::f64::consts::PI, 3.0), 1.0);
}

// n x/2 = p + e with a rounding residual e that is not small (0.25 rad at
// 2^53, about 1.5e230 rad for the third input), and a product that overflows.
// The tolerance covers the conditioning of sin(n x/2) near its zeros; the
// values here are not near a zero.
#[test]
fn issue_171_diric_large_residual_and_overflowing_phase() {
    assert_rel(
        "residual 0.25 rad",
        diric(1.5, 9_007_199_254_740_991.0),
        1.1395918843057072e-16,
        1e-13,
    );
    assert_rel(
        "residual far above 1 rad",
        diric(8.342843216738219e246, 12_244_583.0),
        1.1159860162227035e-07,
        1e-13,
    );
    assert_rel(
        "overflowing product",
        diric(1e308, 1e20),
        1.0153341071401494e-20,
        1e-13,
    );
    assert_rel(
        "overflowing product, large n",
        diric(6.337205552524944e184, 1.5593242118512062e263),
        1.9532786943488205e-264,
        1e-13,
    );
}

// |x| < 2 * MIN_POSITIVE, where x/2 is subnormal or rounds to zero, and the
// first input above that switch, each next to a zero of sin(n x/2).
#[test]
fn issue_171_diric_tiny_x() {
    // n x/2 <= 2.5e-16 here, so 1 - (n x/2)^2/6 rounds to 1.
    assert_eq!(diric(f64::from_bits(1), 2.0), 1.0);
    assert_eq!(diric(-f64::from_bits(1), 1e308), 1.0);
    assert_rel(
        "x/2 subnormal",
        diric(4.4501477170144023e-308, 1.4119048864730644e308),
        8.646034944886458e-18,
        1e-13,
    );
    assert_rel(
        "x = 2 * MIN_POSITIVE",
        diric(4.450147717014403e-308, 1.4119048864730642e308),
        3.8981718325193755e-17,
        1e-13,
    );
}

#[test]
fn issue_124_kl_div_finite_result_near_overflow() {
    assert_rel(
        "overflow",
        kl_div(1e308, 1e307),
        1.4025850929940457e308,
        2e-10,
    );
    assert_rel(
        "range control",
        kl_div(1e70, 1e-260),
        7.588530806880352e72,
        2e-10,
    );
    // x ln(x/y) - x + y for (2, 1): 2 ln 2 - 1.
    assert_rel("ordinary", kl_div(2.0, 1.0), 0.38629436111989063, 2e-15);
}

#[test]
fn issue_125_pseudo_huber_ratio_below_subnormal() {
    assert_rel(
        "ratio underflow",
        pseudo_huber(1e308, 1e-100),
        5e-201,
        2e-10,
    );
    assert_rel("large residual", pseudo_huber(1e200, 1e-100), 5e-201, 2e-10);
    assert_rel("tiny delta", pseudo_huber(1e-200, 1e200), 1.0, 2e-10);
    // |r| <= delta with r² ~ 1e-306 and a subnormal r²/2 = 5e-321: still
    // representable, so it must not flush to zero (0.5% for the subnormal).
    assert_rel("r² normal", pseudo_huber(1e-100, 1e-153), 5e-307, 2e-10);
    assert_rel("r² subnormal", pseudo_huber(1e-100, 1e-160), 5e-321, 5e-3);
}

#[test]
fn issue_126_signed_logsumexp_scaling_and_cancellation() {
    // 1e16 + ln 2 rounds to 1e16, so the weights must not be folded in:
    // e^a (1 - 2) = -e^a.
    let (log, sign) = logsumexp_with_sign(&[1e16, 1e16], Some(&[1.0, -2.0])).unwrap();
    assert_eq!((log, sign), (1e16, -1.0));
    // e^1000 + 1 - e^1000 = 1 exactly.
    let (log, sign) = logsumexp_with_sign(&[1000.0, 0.0, 1000.0], Some(&[1.0, 1.0, -1.0])).unwrap();
    assert!(log.abs() <= 1e-12, "log = {log:e}");
    assert_eq!(sign, 1.0);
    // A tiny weight on the largest value: 1e-300 + e^-40 = e^-40 (+1), finite.
    let (log, sign) = logsumexp_with_sign(&[0.0, -40.0], Some(&[1e-300, 1.0])).unwrap();
    assert!((log + 40.0).abs() <= 1e-14, "log = {log:e}");
    assert_eq!(sign, 1.0);
    // Control: e^5 (1 - 2) = -e^5.
    let (log, sign) = logsumexp_with_sign(&[5.0, 5.0], Some(&[1.0, -2.0])).unwrap();
    assert!((log - 5.0).abs() <= 1e-15);
    assert_eq!(sign, -1.0);
}

#[test]
fn issue_127_polygamma_around_negative_half_integer() {
    let half = -0.5_f64;
    assert_rel("half", polygamma(20, half), -487772949462609.9, 5e-13);
    assert_rel(
        "above",
        polygamma(20, half.next_up()),
        -487749158388708.06,
        5e-13,
    );
    assert_rel(
        "below",
        polygamma(20, half.next_down()),
        -487820531610413.5,
        5e-13,
    );
}

#[test]
fn issue_128_gegenbauer_small_nonzero_alpha() {
    // Two-point rule: nodes ±1/sqrt(2 (1 + alpha)), weights B(alpha + 1/2, 1/2) / 2.
    let weight = core::f64::consts::FRAC_PI_2;
    for alpha in [1e-20, -1e-20, 0.0, 1e-8] {
        let rule = roots_gegenbauer(2, alpha).unwrap();
        let (nodes, weights) = (rule.nodes(), rule.weights());
        assert!(nodes[0] < nodes[1], "alpha = {alpha:e}");
        assert!(weights.iter().all(|&w| w > 0.0));
        let node = 1.0 / (2.0 * (1.0 + alpha)).sqrt();
        assert_rel("node", nodes[1], node, 2e-12);
        assert_rel("node", -nodes[0], node, 2e-12);
        // Both weights are half the total mass, which is pi to first order.
        assert_rel("weight", weights[0], weights[1], 2e-12);
        assert_rel("mu", rule.mu(), weights[0] + weights[1], 2e-12);
        if alpha.abs() < 1e-10 {
            assert_rel("weight", weights[1], weight, 2e-12);
            assert_rel("mu", rule.mu(), core::f64::consts::PI, 2e-12);
        }
    }
}

// alpha -> 0 limit is Gauss-Chebyshev (first kind). For k >= 2 the alpha
// dependence is O(alpha), far below one ulp at alpha = 1e-20, so the nodes
// must equal roots_chebyt(6) (constants from the generator script) to rounding.
#[test]
fn issue_128_gegenbauer_tiny_alpha_matches_chebyshev_n6() {
    let expected = [
        -0.9659258262890683,
        -core::f64::consts::FRAC_1_SQRT_2,
        -0.25881904510252074,
        0.25881904510252074,
        core::f64::consts::FRAC_1_SQRT_2,
        0.9659258262890683,
    ];
    let nodes = roots_gegenbauer(6, 1e-20).unwrap();
    let chebyshev = tsci_specials::roots_chebyt(6).unwrap();
    for ((got, cheb), want) in nodes.nodes().iter().zip(chebyshev.nodes()).zip(expected) {
        assert_rel("vs closed form", *got, want, 4e-15);
        assert_rel("vs roots_chebyt", *got, *cheb, 4e-15);
    }
}
