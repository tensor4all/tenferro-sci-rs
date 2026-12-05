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

#[test]
fn derivative_order_above_scipy_limit_is_a_typed_error() {
    assert!(legendre_p_all(2, 0.25, 3).is_err());
    assert!(assoc_legendre_p_all(2, 1, 0.25, LegendreType::Ferrers, false, 3).is_err());
    assert!(sph_legendre_p_all(2, 1, 0.25, 3).is_err());
    assert!(sph_harm_y(2, 1, 0.25, 0.5, 3).is_err());
    assert!(sph_harm_y_all(2, 1, 0.25, 0.5, 3).is_err());
}
