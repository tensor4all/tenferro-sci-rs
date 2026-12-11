//! The families re-exported from `few_special_functions`, one mpmath value
//! per function. The values come from the reference tables of
//! `few_special_functions` 0.2.2 (`tests/reference/*.tsv`, mpmath 1.3.0 at 50
//! digits), rounded to the nearest `f64`. Each family is validated in full
//! there; these cases check that every re-export resolves to the pinned
//! implementation.

use std::num::NonZeroU32;

use tsci_specials::{
    bose_einstein, clausen, coulomb, dawson, debye, fermi_dirac, fresnel, jahnke_emden, marcum_q,
    mathieu, parabolic_cylinder, struve, voigt, whittaker,
};

/// Tolerance at the points used. The full-table errors are in the crate
/// docs; a relative tolerance is not meaningful for the Mathieu functions
/// next to their zeros, but these points are not close to one.
const TOLERANCE: f64 = 1e-13;

fn check(name: &str, actual: f64, expected: f64) {
    let error = ((actual - expected) / expected).abs();
    assert!(
        error <= TOLERANCE,
        "{name}: expected {expected:e}, got {actual:e} (relative error {error:.1e})"
    );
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
}

/// The Struve values are `mpmath.struveh(0.5, 2)` and
/// `mpmath.struvel(0.5, 2)`; the Jahnke-Emden values are
/// `mpmath.hyp0f1(1.5, -2.4**2/4)` and
/// `-2.4/(2*1.5) * mpmath.hyp0f1(2.5, -2.4**2/4)`.
#[test]
fn re_exported_struve_and_jahnke_emden_match_mpmath() {
    check(
        "struve_h(0.5, 2)",
        struve::struve_h(0.5, 2.0),
        7.989752939540048e-1,
    );
    check(
        "struve_l(0.5, 2)",
        struve::struve_l(0.5, 2.0),
        1.558402036629881,
    );
    check(
        "lambda(0.5, 2.4)",
        jahnke_emden::lambda(0.5, 2.4),
        2.8144299189631294e-1,
    );
    check(
        "lambda_derivative(0.5, 2.4)",
        jahnke_emden::lambda_derivative(0.5, 2.4),
        -4.245152947656493e-1,
    );
}

/// The characteristic values and functions are computed in the generator by
/// the Mathieu tridiagonal recurrence with mpmath (DLMF 28.4), at
/// `m = 3, q = 2.5` for `a_3` and at `m = 2, q = 2.5, x = 1.2` for the rest.
#[test]
fn re_exported_mathieu_matches_mpmath() {
    check(
        "mathieu_a(3, 2.5)",
        mathieu::mathieu_a(3, 2.5),
        9.612147757658542,
    );
    let two = NonZeroU32::new(2).expect("2 is nonzero");
    check(
        "mathieu_b(2, 2.5)",
        mathieu::mathieu_b(two, 2.5),
        3.492474366738956,
    );
    check(
        "mathieu_ce(2, 2.5, 1.2)",
        mathieu::mathieu_ce(2, 2.5, 1.2),
        -2.4872951847567687e-1,
    );
    check(
        "mathieu_ce_derivative(2, 2.5, 1.2)",
        mathieu::mathieu_ce_derivative(2, 2.5, 1.2),
        -2.010394558126025,
    );
    check(
        "mathieu_se(2, 2.5, 1.2)",
        mathieu::mathieu_se(two, 2.5, 1.2),
        8.723298896366086e-1,
    );
    check(
        "mathieu_se_derivative(2, 2.5, 1.2)",
        mathieu::mathieu_se_derivative(two, 2.5, 1.2),
        -1.4535987476116008,
    );
}

#[test]
fn special_error_is_re_exported() {
    let error: Result<f64, tsci_specials::SpecialError> =
        fermi_dirac::fermi_dirac_integral_checked(0.5, 1.0);
    assert_eq!(error, Ok(fermi_dirac::fermi_dirac_integral(0.5, 1.0)));
}
