use num_complex::Complex64;
use tsci_specials::{
    assoc_laguerre, assoc_legendre_p, assoc_legendre_p_all, assoc_legendre_p_norm,
    eval_genlaguerre_int, legendre_p, legendre_p_all, sph_harm_y, sph_harm_y_all, sph_legendre_p,
    sph_legendre_p_all, LegendreType,
};

const REFERENCE: &str = include_str!("data/legendre_spherical.csv");
const MP_ABS_TOL: f64 = 8.0e-13;
const MP_REL_TOL: f64 = 8.0e-13;
const SCIPY_PARITY_TOL: f64 = 8.0e-13;
const SINGLE_VALUE_TOL: f64 = 2.0e-14;
const POLE_ABS_TOL: f64 = 2.0e-14;
const POLE_REL_TOL: f64 = 2.0e-14;

fn close_real(label: &str, actual: f64, expected: f64, abs_tol: f64, rel_tol: f64) {
    let error = (actual - expected).abs();
    let tolerance = abs_tol + rel_tol * actual.abs().max(expected.abs());
    assert!(
        error <= tolerance,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, \
         error={error:.3e} > stated abs={abs_tol:.1e} + rel={rel_tol:.1e}*scale={tolerance:.3e}"
    );
}

fn close_complex(label: &str, actual: Complex64, expected: Complex64, abs_tol: f64, rel_tol: f64) {
    let error = (actual - expected).norm();
    let tolerance = abs_tol + rel_tol * actual.norm().max(expected.norm());
    assert!(
        error <= tolerance,
        "{label}: actual={actual:?}, expected={expected:?}, \
         error={error:.3e} > stated abs={abs_tol:.1e} + rel={rel_tol:.1e}*scale={tolerance:.3e}"
    );
}

fn parse<T: std::str::FromStr>(field: &str, line_number: usize) -> T
where
    T::Err: std::fmt::Debug,
{
    field
        .parse()
        .unwrap_or_else(|error| panic!("invalid reference at line {line_number}: {error:?}"))
}

fn records() -> Vec<(usize, Vec<&'static str>)> {
    REFERENCE
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.starts_with('#') && !line.starts_with("api,"))
        .map(|(line_number, line)| (line_number + 1, line.split(',').collect()))
        .collect()
}

fn legendre_kind(branch_cut: i32) -> LegendreType {
    match branch_cut {
        2 => LegendreType::Ferrers,
        3 => LegendreType::Outside,
        other => panic!("unexpected branch_cut={other}"),
    }
}

#[test]
fn legendre_and_spherical_values_match_mpmath_and_scipy() {
    for (line_number, columns) in records() {
        assert_eq!(columns.len(), 18, "reference CSV line {line_number}");
        let api = columns[0];
        let n_max: usize = parse(columns[1], line_number);
        let m_max: usize = parse(columns[2], line_number);
        let degree: usize = parse(columns[3], line_number);
        let order: i32 = parse(columns[4], line_number);
        let branch_cut: i32 = parse(columns[5], line_number);
        let norm = columns[6] == "true";
        let x: f64 = parse(columns[7], line_number);
        let theta: f64 = parse(columns[8], line_number);
        let phi: f64 = parse(columns[9], line_number);
        let derivative: usize = parse(columns[10], line_number);
        let derivative_component: usize = parse(columns[11], line_number);
        let reference = Complex64::new(
            parse(columns[12], line_number),
            parse(columns[13], line_number),
        );
        let scipy_all = Complex64::new(
            parse(columns[14], line_number),
            parse(columns[15], line_number),
        );
        let scipy_single = Complex64::new(
            parse(columns[16], line_number),
            parse(columns[17], line_number),
        );
        let label = format!(
            "line {line_number}: {api} n={degree} m={order} d={derivative} component={derivative_component}"
        );

        let actual = match api {
            "legendre_p_all" => {
                let values = legendre_p_all(n_max, x, 2).expect("valid derivative order");
                let value = values[derivative * (n_max + 1) + degree];
                if derivative == 0 {
                    close_real(
                        &format!("{label} agrees with legendre_p"),
                        value,
                        legendre_p(degree as i32, x),
                        SINGLE_VALUE_TOL,
                        SINGLE_VALUE_TOL,
                    );
                }
                Complex64::new(value, 0.0)
            }
            "assoc_legendre_p_all" => {
                let values =
                    assoc_legendre_p_all(n_max, m_max, x, legendre_kind(branch_cut), norm, 2)
                        .expect("valid derivative order");
                let width = 2 * m_max + 1;
                let value = values
                    [(derivative * (n_max + 1) + degree) * width + (order + m_max as i32) as usize];
                if derivative == 0 {
                    let single = if norm {
                        assoc_legendre_p_norm(degree as i32, order, x, legendre_kind(branch_cut))
                    } else {
                        assoc_legendre_p(degree as i32, order, x, legendre_kind(branch_cut))
                    };
                    close_real(
                        &format!("{label} agrees with scalar associated Legendre"),
                        value,
                        single,
                        SINGLE_VALUE_TOL,
                        SINGLE_VALUE_TOL,
                    );
                }
                Complex64::new(value, 0.0)
            }
            "sph_legendre_p_all" => {
                let values =
                    sph_legendre_p_all(n_max, m_max, theta, 2).expect("valid derivative order");
                let width = 2 * m_max + 1;
                let value = values
                    [(derivative * (n_max + 1) + degree) * width + (order + m_max as i32) as usize];
                if derivative == 0 {
                    close_real(
                        &format!("{label} agrees with sph_legendre_p"),
                        value,
                        sph_legendre_p(degree as i32, order, theta),
                        SINGLE_VALUE_TOL,
                        SINGLE_VALUE_TOL,
                    );
                }
                Complex64::new(value, 0.0)
            }
            "sph_harm_y_all" => {
                let values =
                    sph_harm_y_all(n_max, m_max, theta, phi, 2).expect("valid derivative order");
                let slot = (1usize << derivative) - 1 + derivative_component;
                let plane = (n_max + 1) * (2 * m_max + 1);
                let value = values
                    [slot * plane + degree * (2 * m_max + 1) + (order + m_max as i32) as usize];
                let single = sph_harm_y(degree as i32, order, theta, phi, 2)
                    .expect("valid derivative order");
                close_complex(
                    &format!("{label} agrees with sph_harm_y scalar"),
                    value,
                    single[slot],
                    SINGLE_VALUE_TOL,
                    SINGLE_VALUE_TOL,
                );
                value
            }
            "assoc_laguerre" => {
                let value = assoc_laguerre(x, degree as i32, theta);
                close_real(
                    &format!("{label} agrees with eval_genlaguerre_int"),
                    value,
                    eval_genlaguerre_int(degree as i64, theta, x),
                    SINGLE_VALUE_TOL,
                    SINGLE_VALUE_TOL,
                );
                Complex64::new(value, 0.0)
            }
            other => panic!("unknown API {other:?} at reference CSV line {line_number}"),
        };

        close_complex(
            &format!(
                "{label} mpmath 128/256-bit reference (abs {MP_ABS_TOL:.1e}, rel {MP_REL_TOL:.1e})"
            ),
            actual,
            reference,
            MP_ABS_TOL,
            MP_REL_TOL,
        );
        // SciPy 1.16.3 omits `norm` from associated-Legendre derivatives at
        // Ferrers endpoints. Keep those raw parity values in the fixture, but
        // qualify parity only for this known upstream discrepancy.
        let scipy_normalized_endpoint_derivative = api == "assoc_legendre_p_all"
            && branch_cut == 2
            && norm
            && x.abs() == 1.0
            && derivative > 0;
        if !scipy_normalized_endpoint_derivative {
            close_complex(
                &format!("{label} SciPy all parity (abs/rel {SCIPY_PARITY_TOL:.1e})"),
                actual,
                scipy_all,
                SCIPY_PARITY_TOL,
                SCIPY_PARITY_TOL,
            );
            close_complex(
                &format!("{label} SciPy single parity (abs/rel {SCIPY_PARITY_TOL:.1e})"),
                actual,
                scipy_single,
                SCIPY_PARITY_TOL,
                SCIPY_PARITY_TOL,
            );
        }
    }
}

#[test]
fn derivative_order_above_scipy_limit_is_a_typed_error() {
    assert!(legendre_p_all(2, 0.25, 3).is_err());
    assert!(assoc_legendre_p_all(2, 1, 0.25, LegendreType::Ferrers, false, 3).is_err());
    assert!(sph_legendre_p_all(2, 1, 0.25, 3).is_err());
    assert!(sph_harm_y(2, 1, 0.25, 0.5, 3).is_err());
    assert!(sph_harm_y_all(2, 1, 0.25, 0.5, 3).is_err());
}

#[test]
fn endpoint_values_and_derivatives_match_pole_limits() {
    let degree_count = 3;
    for z in [-1.0, 1.0] {
        let legendre = legendre_p_all(2, z, 2).expect("valid derivative order");
        for degree in 0..=2 {
            let n = degree as f64;
            let first = n * (n + 1.0) / 2.0;
            let second = (n - 1.0) * n * (n + 1.0) * (n + 2.0) / 8.0;
            let sign = if z < 0.0 && degree % 2 == 1 {
                -1.0
            } else {
                1.0
            };
            close_real(
                "Legendre endpoint value",
                legendre[degree],
                if z > 0.0 {
                    1.0
                } else {
                    (-1.0_f64).powi(degree as i32)
                },
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
            close_real(
                "Legendre endpoint first derivative",
                legendre[degree_count + degree],
                if z > 0.0 { first } else { -sign * first },
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
            close_real(
                "Legendre endpoint second derivative",
                legendre[2 * degree_count + degree],
                if z > 0.0 { second } else { sign * second },
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
        }

        let associated = assoc_legendre_p_all(2, 2, z, LegendreType::Ferrers, false, 2)
            .expect("valid derivative order");
        let plane = degree_count * 5;
        for order in [-2, 2] {
            let index = 2 * 5 + (order + 2) as usize;
            let factor = if order < 0 { 1.0 / 8.0 } else { 3.0 };
            close_real(
                "associated Legendre endpoint value",
                associated[index],
                0.0,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
            close_real(
                "associated Legendre endpoint first derivative",
                associated[plane + index],
                -2.0 * z * factor,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
            close_real(
                "associated Legendre endpoint second derivative",
                associated[2 * plane + index],
                -2.0 * factor,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
        }
    }

    let coefficient_m1 = (3.0 / (8.0 * core::f64::consts::PI)).sqrt();
    let coefficient_m2 = (15.0 / (8.0 * core::f64::consts::PI)).sqrt();
    for theta in [0.0, core::f64::consts::PI] {
        let at_north_pole = theta == 0.0;
        let spherical = sph_legendre_p_all(2, 2, theta, 2).expect("valid derivative order");
        let plane = degree_count * 5;
        for order in [-1, 1] {
            let index = 5 + (order + 2) as usize;
            let derivative_sign = if (order > 0) == at_north_pole {
                -1.0
            } else {
                1.0
            };
            close_real(
                "spherical Legendre first-order pole value",
                spherical[index],
                0.0,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
            close_real(
                "spherical Legendre first-order pole derivative",
                spherical[plane + index],
                derivative_sign * coefficient_m1,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
            close_real(
                "spherical Legendre first-order pole second derivative",
                spherical[2 * plane + index],
                0.0,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
        }
        for order in [-2, 2] {
            let index = 2 * 5 + (order + 2) as usize;
            close_real(
                "spherical Legendre second-order pole value",
                spherical[index],
                0.0,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
            close_real(
                "spherical Legendre second-order pole first derivative",
                spherical[plane + index],
                0.0,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
            close_real(
                "spherical Legendre second-order pole second derivative",
                spherical[2 * plane + index],
                coefficient_m2,
                POLE_ABS_TOL,
                POLE_REL_TOL,
            );
        }

        let phi = 0.37;
        let harmonics = sph_harm_y_all(2, 2, theta, phi, 2).expect("valid derivative order");
        for (degree, order) in [(1_i32, -1_i32), (1, 1), (2, -2), (2, 2)] {
            let single = sph_harm_y(degree, order, theta, phi, 2).expect("valid derivative order");
            let index = degree as usize * 5 + (order + 2) as usize;
            for slot in 0..7 {
                close_complex(
                    "spherical harmonic all/single at a pole",
                    harmonics[slot * plane + index],
                    single[slot],
                    POLE_ABS_TOL,
                    POLE_REL_TOL,
                );
            }
        }

        let signed_pole_derivative = if at_north_pole { -1.0 } else { 1.0 };
        let positive_m1 = sph_harm_y(1, 1, theta, phi, 2).expect("valid derivative order");
        close_complex(
            "spherical harmonic m=1 theta derivative at a pole",
            positive_m1[1],
            Complex64::from_polar(signed_pole_derivative * coefficient_m1, phi),
            POLE_ABS_TOL,
            POLE_REL_TOL,
        );
        let positive_m2 = sph_harm_y(2, 2, theta, phi, 2).expect("valid derivative order");
        close_complex(
            "spherical harmonic m=2 theta-theta derivative at a pole",
            positive_m2[3],
            Complex64::from_polar(coefficient_m2, 2.0 * phi),
            POLE_ABS_TOL,
            POLE_REL_TOL,
        );
    }
}
