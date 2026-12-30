//! The families re-exported from `few_special_functions`, with one mpmath
//! value each plus regressions for fixes in 0.2.4. The table values come from
//! `few_special_functions` 0.2.4 at
//! <https://github.com/MartinMikkelsen/few_special_functions/tree/6c1af68c67d01e1a915014a47d0aba5017baa6da/tests/reference>:
//! mpmath 1.3.0 at 50 digits, rounded to the nearest `f64`. Each family is
//! validated in full upstream; the regression cases below also pin examples
//! that failed with 0.2.3.

use num_complex::Complex64;
use std::num::NonZeroU32;
use tsci_specials::{
    bose_einstein, clausen, coulomb, dawson, debye, fermi_dirac, fresnel, jahnke_emden, marcum_q,
    mathieu, parabolic_cylinder, struve, voigt, whittaker,
};

/// Relative tolerance. Every family's measured maximum over its full table
/// is below 5e-13 except Coulomb `psi` and parabolic-cylinder `w`, and both
/// are well below this at the points used here.
const TOLERANCE: f64 = 1e-13;

fn check(name: &str, actual: f64, expected: f64) {
    let error = ((actual - expected) / expected).abs();
    assert!(
        error <= TOLERANCE,
        "{name}: expected {expected:e}, got {actual:e} (relative error {error:.1e})"
    );
}

fn f64_group_failures(checks: &[(&str, f64, f64)]) -> Vec<String> {
    checks
        .iter()
        .filter_map(|(name, actual, expected)| {
            let error = ((*actual - *expected) / *expected).abs();
            (!error.is_finite() || error > TOLERANCE).then(|| {
                format!(
                    "{name}: expected {expected:e}, got {actual:e} (relative error {error:.1e})"
                )
            })
        })
        .collect()
}

fn check_f64_group(checks: &[(&str, f64, f64)]) {
    let failures = f64_group_failures(checks);
    assert!(
        failures.is_empty(),
        "{} reference failures: {}",
        failures.len(),
        failures.join("; ")
    );
}

fn complex_group_failures(checks: &[(&str, Complex64, Complex64)]) -> Vec<String> {
    checks
        .iter()
        .filter_map(|(name, actual, expected)| {
            let error = (*actual - *expected).norm() / expected.norm();
            (!error.is_finite() || error > TOLERANCE).then(|| {
                format!(
                    "{name}: expected {expected:?}, got {actual:?} (relative error {error:.1e})"
                )
            })
        })
        .collect()
}

fn check_complex_group(checks: &[(&str, Complex64, Complex64)]) {
    let failures = complex_group_failures(checks);
    assert!(
        failures.is_empty(),
        "{} reference failures: {}",
        failures.len(),
        failures.join("; ")
    );
}

#[test]
fn reference_comparators_reject_wrong_results() {
    for actual in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0 + 2e-13] {
        assert!(
            !f64_group_failures(&[("deliberately wrong", actual, 1.0)]).is_empty(),
            "f64 comparator accepted {actual}"
        );
    }

    for actual in [
        Complex64::new(f64::NAN, 0.0),
        Complex64::new(f64::INFINITY, 0.0),
        Complex64::new(f64::NEG_INFINITY, 0.0),
        Complex64::new(1.0 + 2e-13, 0.0),
    ] {
        assert!(
            !complex_group_failures(&[("deliberately wrong", actual, Complex64::new(1.0, 0.0))])
                .is_empty(),
            "complex comparator accepted {actual:?}"
        );
    }
}

#[test]
fn re_exported_families_match_mpmath() {
    check(
        "fermi_dirac_integral(0.5, 1)",
        fermi_dirac::fermi_dirac_integral(0.5, 1.0),
        1.3963752806665641,
    );
    check(
        "bose_einstein_integral(0.5, -1)",
        bose_einstein::bose_einstein_integral(0.5, -1.0),
        0.37969571496313553,
    );
    check(
        "Cl_2(1)",
        clausen::clausen(clausen::ClausenOrder::Two, 1.0),
        1.0139591323607684,
    );
    check(
        "debye_function(1, 1, 1)",
        debye::debye_function(1.0, 1.0, 1.0),
        0.7775046341122482,
    );
    check(
        "coulomb::f(1, 0.5, 2)",
        coulomb::f(1.0, 0.5, 2.0),
        0.6185123212891975,
    );
    check(
        "coulomb::g(1, 0.5, 2)",
        coulomb::g(1.0, 0.5, 2.0),
        1.1982980556731446,
    );
    check(
        "coulomb::psi(1, 0.5, 2)",
        coulomb::psi(1.0, 0.5, 2.0, None).re,
        -3.265366139066061,
    );
    check(
        "whittaker_m(0.5, 0.25, 2)",
        whittaker::whittaker_m(0.5, 0.25, 2.0),
        0.9948565892668343,
    );
    check(
        "whittaker_w(0.5, 0.25, 2)",
        whittaker::whittaker_w(0.5, 0.25, 2.0),
        0.534013946067451,
    );
    check(
        "marcum_q(1, 1, 2)",
        marcum_q::marcum_q(1.0, 1.0, 2.0),
        0.26901206003591,
    );
    check("dawson(1)", dawson::dawson(1.0), 0.5380795069127684);
    check("fresnel_c(2)", fresnel::fresnel_c(2.0), 0.48825340607534073);
    check("fresnel_s(2)", fresnel::fresnel_s(2.0), 0.34341567836369824);
    check("voigt(1, 0.5)", voigt::voigt(1.0, 0.5), 0.3549003328675779);
    check(
        "parabolic_cylinder::u(0.5, 1)",
        parabolic_cylinder::u(0.5, 1.0),
        0.5106437410796607,
    );
    check(
        "parabolic_cylinder::v(0.5, 1)",
        parabolic_cylinder::v(0.5, 1.0),
        1.0245040556536147,
    );
    check(
        "struve_h(0, 2)",
        struve::struve_h(0.0, 2.0),
        0.7908588495080959,
    );
    check(
        "struve_l(0, 2)",
        struve::struve_l(0.0, 2.0),
        1.9374337579914456,
    );
    check(
        "lambda(1, 2.4)",
        jahnke_emden::lambda(1.0, 2.4),
        0.4334877234849426,
    );
    check(
        "lambda'(1, 2.4)",
        jahnke_emden::lambda_derivative(1.0, 2.4),
        -0.35915003348974894,
    );
    check(
        "mathieu_a(2, 10)",
        mathieu::mathieu_a(2, 10.0),
        7.717369849779622,
    );
    check(
        "ce_2(1.2, 10)",
        mathieu::mathieu_ce(2, 10.0, 1.2),
        0.3281135139294197,
    );
    check(
        "ce_2'(1.2, 10)",
        mathieu::mathieu_ce_derivative(2, 10.0, 1.2),
        -4.518459232727815,
    );
    let three = std::num::NonZeroU32::new(3).unwrap();
    check(
        "mathieu_b(3, 2.5)",
        mathieu::mathieu_b(three, 2.5),
        9.185709970139655,
    );
    check(
        "se_3(0.37, 2.5)",
        mathieu::mathieu_se(three, 2.5, 0.37),
        0.8006002549014232,
    );
    check(
        "se_3'(0.37, 2.5)",
        mathieu::mathieu_se_derivative(three, 2.5, 0.37),
        1.6502645120618165,
    );
}

#[test]
fn special_error_is_re_exported() {
    let error: Result<f64, tsci_specials::SpecialError> =
        fermi_dirac::fermi_dirac_integral_checked(0.5, 1.0);
    assert_eq!(error, Ok(fermi_dirac::fermi_dirac_integral(0.5, 1.0)));
}

// Regressions correspond to the fixes in upstream issues #14, #15, #17, #18,
// #20, #22, #26 and #27. Values are from the upstream 0.2.4 mpmath reference
// tables cited above (50 decimal digits, rounded here to binary64).
#[test]
fn fresnel_regression_from_0_2_4() {
    check_f64_group(&[
        (
            "fresnel_c(3.2)",
            fresnel::fresnel_c(3.2),
            0.4663203469520373,
        ),
        (
            "fresnel_s(3.2)",
            fresnel::fresnel_s(3.2),
            0.5933494646186034,
        ),
    ]);
}

#[test]
fn complex_coulomb_regressions_from_0_2_4() {
    let ell = Complex64::new(0.0, 0.0);
    let eta = Complex64::new(0.5, 0.1);
    let rho = Complex64::new(2.0, 0.3);
    let ell_integer = Complex64::new(1.0, 0.0);
    let eta_integer = Complex64::new(-1.2, 0.0);
    let rho_integer = Complex64::new(5.0, -0.4);
    check_complex_group(&[
        (
            "coulomb::f_complex",
            coulomb::f_complex(ell, eta, rho),
            Complex64::new(1.0268151002346104, 0.05118860943206114),
        ),
        (
            "coulomb::g_complex",
            coulomb::g_complex(ell, eta, rho),
            Complex64::new(0.530570170232057, -0.0653235279069781),
        ),
        (
            "coulomb::h_plus_complex",
            coulomb::h_plus_complex(ell, eta, rho),
            Complex64::new(0.47938156079999583, 0.9614915723276324),
        ),
        (
            "coulomb::h_minus_complex",
            coulomb::h_minus_complex(ell, eta, rho),
            Complex64::new(0.5817587796641182, -1.0921386281415886),
        ),
        (
            "coulomb::f_imag_complex",
            coulomb::f_imag_complex(ell, eta, rho),
            Complex64::new(1.0268151002346104, 0.05118860943206114),
        ),
        (
            "coulomb::g_complex(integer ell)",
            coulomb::g_complex(ell_integer, eta_integer, rho_integer),
            Complex64::new(0.9501882271998509, -0.1724069089151608),
        ),
        (
            "coulomb::h_plus_complex(integer ell)",
            coulomb::h_plus_complex(ell_integer, eta_integer, rho_integer),
            Complex64::new(1.3672770171045234, -0.556033284794856),
        ),
        (
            "coulomb::h_minus_complex(integer ell)",
            coulomb::h_minus_complex(ell_integer, eta_integer, rho_integer),
            Complex64::new(0.5330994372951782, 0.211_219_466_964_534_4),
        ),
        (
            "coulomb::f_imag_complex(integer ell)",
            coulomb::f_imag_complex(ell_integer, eta_integer, rho_integer),
            Complex64::new(-0.38362637587969517, -0.41708878990467263),
        ),
    ]);
}

#[test]
fn marcum_q_and_derivative_regressions_from_0_2_4() {
    check_f64_group(&[
        (
            "marcum_q(9.5, 8, 10)",
            marcum_q::marcum_q(9.5, 8.0, 10.0),
            0.15978517388812877,
        ),
        (
            "marcum_q(0.5, 8, next_down(8))",
            marcum_q::marcum_q(0.5, 8.0, f64::from_bits(8.0_f64.to_bits() - 1)),
            0.5000000000000003,
        ),
        (
            "dq_db(100, 0.01, 20)",
            marcum_q::dq_db(NonZeroU32::new(100).unwrap(), 0.01, 20.0),
            -1.879841555125038e-14,
        ),
        (
            "dq_db(130, 30, 30)",
            marcum_q::dq_db(NonZeroU32::new(130).unwrap(), 30.0, 30.0),
            -3.8952852880644495e-5,
        ),
    ]);
}

#[test]
fn special_function_edge_regressions_from_0_2_4() {
    check_f64_group(&[
        (
            "struve_h(0.75, 20)",
            struve::struve_h(0.75, 20.0),
            0.2218009298893288,
        ),
        (
            "debye_function(2, 1.98, 1)",
            debye::debye_function(2.0, 1.98, 1.0),
            1.2125381621424713,
        ),
        (
            "debye_function(2, 2.9999, 1)",
            debye::debye_function(2.0, 2.9999, 1.0),
            19997.787112795304,
        ),
        (
            "parabolic_cylinder_d(0.996, 1.5)",
            parabolic_cylinder::parabolic_cylinder_d(0.996, 1.5),
            0.8539420145339839,
        ),
        (
            "whittaker_w(0.495, 0, 0.1)",
            whittaker::whittaker_w(0.495, 0.0, 0.1),
            0.3042613312923499,
        ),
        (
            "Cl_2(-1e-8)",
            clausen::clausen(clausen::ClausenOrder::Two, -1e-8),
            -1.9420680743952365e-7,
        ),
        (
            "Cl_1(1e-15)",
            clausen::clausen(clausen::ClausenOrder::One, 1e-15),
            34.538776394910684,
        ),
        (
            "struve_h(-2.49999999, 2)",
            struve::struve_h(-2.49999999, 2.0),
            0.22392451468171828,
        ),
        (
            "struve_l(-2.49999999, 2)",
            struve::struve_l(-2.49999999, 2.0),
            0.397027077655734,
        ),
        (
            "coulomb::f(-0.99999999, 0.5, 2)",
            coulomb::f(-0.99999999, 0.5, 2.0),
            1.0211202283468943,
        ),
        (
            "coulomb::g(-0.99999999, 0.5, 2)",
            coulomb::g(-0.99999999, 0.5, 2.0),
            0.5322111963836332,
        ),
        (
            "coulomb::f(-0.5, 0.5, 0.2)",
            coulomb::f(-0.5, 0.5, 0.2),
            0.19345099312043293,
        ),
        (
            "coulomb::g(-0.5, 0.5, 0.2)",
            coulomb::g(-0.5, 0.5, 0.2),
            1.4546478654875734,
        ),
    ]);
}

#[test]
fn complex_cosine_integral_regression_from_0_2_4() {
    check_complex_group(&[(
        "ci_complex(-i)",
        clausen::ci_complex(Complex64::new(0.0, -1.0)),
        Complex64::new(0.8378669409802082, -std::f64::consts::FRAC_PI_2),
    )]);
}
