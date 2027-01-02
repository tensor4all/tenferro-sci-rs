//! Tests of the Mathieu functions in SciPy's form (#179).
//!
//! - every row of the eight xsref tables, against xsref's value at the crate's
//!   `gcc-linux-x86_64` tolerance column (`cem` and `sem` on macOS: [`tolerance`]) and,
//!   separately, against mpmath;
//! - mpmath references outside the tables (`tests/data/mathieu.csv`): both sides of each
//!   switch, and the regions where xsf's kernels fail;
//! - identities, special values, `few_special_functions` and the `Df64` fallback.
//!
//! The mpmath values are those of `scripts/gen_mathieu_reference.py`.

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{adjust_tolerance, extended_relative_error, xsref_rows, XsrefRow};
use tsci_specials::{
    mathieu, mathieu_a, mathieu_b, mathieu_cem, mathieu_modcem1, mathieu_modcem2, mathieu_modsem1,
    mathieu_modsem2, mathieu_sem, Real,
};

/// The documented accuracies: absolute errors relative to [`size`].
const VALUE_BOUND: f64 = 1e-13;
const ANGULAR_BOUND: f64 = 1e-8;
const RADIAL_BOUND: f64 = 1e-6;

const PAIRS: [&str; 6] = ["cem", "sem", "mcm1", "mcm2", "msm1", "msm2"];

fn pair<T: Real>(name: &str, m: T, q: T, x: T) -> (T, T) {
    match name {
        "cem" => mathieu_cem(m, q, x),
        "sem" => mathieu_sem(m, q, x),
        "mcm1" => mathieu_modcem1(m, q, x),
        "mcm2" => mathieu_modcem2(m, q, x),
        "msm1" => mathieu_modsem1(m, q, x),
        "msm2" => mathieu_modsem2(m, q, x),
        _ => unreachable!("{name}"),
    }
}

fn characteristic<T: Real>(name: &str, m: T, q: T) -> T {
    if name == "cem_cva" {
        mathieu_a(m, q)
    } else {
        mathieu_b(m, q)
    }
}

/// The size that the documented bounds refer to, for the value and the derivative.
fn size(name: &str, args: &[f64], value: f64, derivative: f64) -> (f64, f64) {
    let (m, q) = (args[0], args[1].abs());
    match name {
        "cem_cva" | "sem_cva" => (q.max(m * m).max(1.0), 0.0),
        "cem" | "sem" => (1.0, m.max(1.0)),
        _ => {
            let wave = 1.0 + q.sqrt() * (args[2].exp() + (-args[2]).exp());
            (
                value.abs() + derivative.abs() / wave,
                derivative.abs() + value.abs() * wave,
            )
        }
    }
}

fn bound(name: &str) -> f64 {
    match name {
        "cem_cva" | "sem_cva" => VALUE_BOUND,
        "cem" | "sem" => ANGULAR_BOUND,
        _ => RADIAL_BOUND,
    }
}

/// Error of `got` relative to `size`; infinities and NaN must match exactly.
fn error(got: f64, want: f64, size: f64) -> f64 {
    if got == want {
        0.0
    } else if got.is_finite() && want.is_finite() {
        // A result below the normal range is good to the smallest subnormal.
        ((got - want).abs() - f64::from_bits(4)).max(0.0) / size
    } else {
        f64::INFINITY
    }
}

/// The rows at `x = -10` of the second kind, where xsref holds the values of an older
/// SciPy that are wrong by factors of 1e57 to 1e104 (`docs/upstream-issues.md`).
fn xsref_is_wrong(name: &str, args: &[f64], desired: f64) -> bool {
    (name.starts_with("mcm2") || name.starts_with("msm2"))
        && args[2] == -10.0
        && desired.is_finite()
}

/// Rows of `cem` and `sem` that exceed the `gcc-linux-x86_64` bound `4 eps = 8.9e-16` on macOS:
/// table, line and relative error seen there (Apple M5 Max, macOS 26.7.2, rustc 1.100.0). The
/// largest is 3.25e-15. All other rows of the eight tables are within that bound there too, except
/// the 16 values that xsref has wrong, which are checked against mpmath ([`xsref_is_wrong`]).
///
/// The cause is the rounding of `sin` and `cos`. Measured on that Mac: in each row at least one
/// call of the Fourier sum returns the neighbour of the correctly rounded value (error 0.50 to
/// 0.65 ulp), and with correctly rounded values in these calls all rows but `cem_d` line 352
/// equal xsref bit for bit. Measured on Linux (x86-64, glibc 2.39): glibc rounds these calls
/// correctly. Line 352 has a second call, `cos(7.7123889803846915)`, close to a midpoint, where
/// Apple's result is the correctly rounded one (0.498 ulp) and glibc's, which xsref matches, is
/// its neighbour (0.502 ulp). With Apple's results put into the kernel on Linux, all nine errors
/// below come out to their four digits. The arguments and bits are in `docs/upstream-issues.md`.
const MACOS_ROWS: [(&str, usize, f64); 9] = [
    ("cem_d", 352, 3.246e-15),
    ("cem_d", 1448, 1.862e-15),
    ("cem_d", 1698, 1.528e-15),
    ("cem_d", 2939, 1.711e-15),
    ("sem_v", 3838, 1.092e-15),
    ("sem_d", 1247, 2.516e-15),
    ("sem_d", 1721, 1.949e-15),
    ("sem_d", 3273, 2.516e-15),
    ("sem_d", 3572, 1.949e-15),
];

/// The bound of a row against xsref. On macOS, `cem` and `sem` take xsref's
/// `clang-darwin-aarch64` column (at most 1.95e-14) with the same factor, in every row, value and
/// derivative. [`MACOS_ROWS`] are the reason for this policy, not its scope.
///
/// The other tables keep `gcc-linux-x86_64`, which they pass on macOS. Their Darwin column is
/// 0.25 or more, up to infinity, in 188 rows, where xsref's value is 0 or rounding noise: with
/// it and the factor 4 these rows would not be checked.
fn tolerance(name: &str, row: &XsrefRow) -> f64 {
    adjust_tolerance(match name {
        "cem_v" | "cem_d" | "sem_v" | "sem_d" => row.platform_tol(),
        _ => row.tol,
    })
}

/// On every platform: the macOS errors need the Darwin column, and are within it.
#[test]
fn macos_rows_are_within_the_darwin_column() {
    for (name, line, seen) in MACOS_ROWS {
        let rows = xsref_rows(name);
        let row = rows.iter().find(|r| r.line == line).expect("row");
        assert!(seen > adjust_tolerance(row.tol), "{name} line {line}");
        assert!(
            seen <= adjust_tolerance(row.tol_darwin),
            "{name} line {line}"
        );
    }
    for name in ["cem_v", "cem_d", "sem_v", "sem_d"] {
        assert!(xsref_rows(name).iter().all(|r| r.tol_darwin < 2e-14));
    }
}

#[test]
fn f64_matches_xsref() {
    let mut exceptions = 0;
    let mut check = |name: &str, count: usize, eval: &dyn Fn(&[f64]) -> f64| {
        let rows = xsref_rows(name);
        assert_eq!(rows.len(), count, "{name} row count");
        for r in &rows {
            let got = eval(&r.args);
            if xsref_is_wrong(name, &r.args, r.desired) {
                exceptions += 1;
                let (want, _) = r.dd.expect("mpmath value");
                assert!((r.desired / want).abs() > 1e50, "{name}({:?})", r.args);
                assert!(
                    extended_relative_error(got, want) <= 1e-9,
                    "{name}({:?})",
                    r.args
                );
                continue;
            }
            let error = extended_relative_error(got, r.desired);
            assert!(
                error <= tolerance(name, r),
                "{name} line {} {:?}: got {got:e}, xsref {:e}, error {error:e}",
                r.line,
                r.args,
                r.desired
            );
        }
    };
    check("cem_cva", 316, &|a| mathieu_a(a[0], a[1]));
    check("sem_cva", 315, &|a| mathieu_b(a[0], a[1]));
    for (name, count) in PAIRS.into_iter().zip([4318, 4307, 1138, 1377, 1068, 1247]) {
        check(&format!("{name}_v"), count, &|a| {
            pair(name, a[0], a[1], a[2]).0
        });
        check(&format!("{name}_d"), count, &|a| {
            pair(name, a[0], a[1], a[2]).1
        });
    }
    assert_eq!(exceptions, 16, "4 rows of 2 tables with 2 outputs");
}

/// Worst error over `rows` of (arguments, value, derivative); panics above the bound.
fn check_mpmath(name: &str, rows: &[(Vec<f64>, f64, f64)]) -> (f64, f64) {
    let mut worst = (0.0_f64, 0.0_f64);
    for (args, value, derivative) in rows {
        let (got, slope) = match args.len() {
            2 => (characteristic(name, args[0], args[1]), 0.0),
            _ => pair(name, args[0], args[1], args[2]),
        };
        let (s, d) = size(name, args, *value, *derivative);
        let (e, ed) = (
            error(got, *value, s),
            if args.len() == 2 {
                0.0
            } else {
                error(slope, *derivative, d)
            },
        );
        assert!(
            e <= bound(name) && ed <= bound(name),
            "{name}({args:?}) = ({got:e}, {slope:e}), mpmath ({value:e}, {derivative:e}): {e:e}, {ed:e}"
        );
        worst = (worst.0.max(e), worst.1.max(ed));
    }
    worst
}

#[test]
fn f64_matches_mpmath_on_xsref_inputs() {
    // Rows with an mpmath value where xsf and the port return NaN: order 10000, above 251
    // coefficients.
    let mut out_of_range = 0;
    for (name, count) in [("cem_cva", 308), ("sem_cva", 289)] {
        let rows: Vec<_> = xsref_rows(name)
            .into_iter()
            .filter_map(|r| r.dd.map(|dd| (r.args, dd.0, 0.0)))
            .collect();
        assert_eq!(rows.len(), count, "{name}");
        eprintln!("{name}: worst error {:.2e}", check_mpmath(name, &rows).0);
    }
    for (name, count) in PAIRS.into_iter().zip([4286, 4275, 692, 932, 582, 762]) {
        let values = xsref_rows(&format!("{name}_v"));
        let slopes = xsref_rows(&format!("{name}_d"));
        let mut rows = Vec::new();
        for (v, d) in values.into_iter().zip(slopes) {
            assert_eq!(v.args, d.args);
            let (Some(value), Some(slope)) = (v.dd, d.dd) else {
                continue;
            };
            if v.args[0] == 10000.0 {
                assert!(pair(name, v.args[0], v.args[1], v.args[2]).0.is_nan());
                out_of_range += 1;
            } else {
                rows.push((v.args, value.0, slope.0));
            }
        }
        assert!(
            rows.len() + 2 >= count && rows.len() <= count,
            "{name}: {}",
            rows.len()
        );
        let (e, d) = check_mpmath(name, &rows);
        eprintln!("{name}: worst errors {e:.2e}, {d:.2e}");
    }
    assert_eq!(out_of_range, 4, "two rows each of cem and sem");
}

#[test]
fn f64_matches_mpmath_outside_the_tables() {
    let text = include_str!("data/mathieu.csv");
    let number = |s: &str| s.parse::<f64>().unwrap_or_else(|e| panic!("{s:?}: {e}"));
    let mut total = 0;
    for name in ["cem_cva", "sem_cva"].into_iter().chain(PAIRS) {
        let rows: Vec<_> = text
            .lines()
            .map(|l| l.split(',').collect::<Vec<_>>())
            .filter(|f| f[0] == name)
            .map(|f| {
                let args = f[1..4].iter().filter(|s| !s.is_empty()).map(|s| number(s));
                let slope = if f[6].is_empty() { 0.0 } else { number(f[6]) };
                (args.collect::<Vec<_>>(), number(f[4]), slope)
            })
            .collect();
        total += rows.len();
        let (e, d) = check_mpmath(name, &rows);
        eprintln!("{name}: {} rows, worst errors {e:.2e}, {d:.2e}", rows.len());
    }
    assert_eq!(total, text.lines().filter(|l| !l.starts_with('#')).count());
}

#[test]
fn identities_and_symmetries() {
    for (m, q) in [(1.0, 0.3), (4.0, 20.0), (9.0, 2.0), (30.0, 150.0)] {
        // DLMF 28.2.26.
        let odd = m % 2.0 == 1.0;
        assert_eq!(
            mathieu_a(m, -q),
            if odd {
                mathieu_b(m, q)
            } else {
                mathieu_a(m, q)
            }
        );
        assert_eq!(
            mathieu_b(m, -q),
            if odd {
                mathieu_a(m, q)
            } else {
                mathieu_b(m, q)
            }
        );
        for x in [0.0, 0.4, 2.0, -0.6] {
            // DLMF 28.20.21: the Wronskian of the two kinds is 2 / pi.
            for (first, second) in [("mcm1", "mcm2"), ("msm1", "msm2")] {
                let (f, fd) = pair(first, m, q, x);
                let (g, gd) = pair(second, m, q, x);
                let w = f * gd - fd * g - core::f64::consts::FRAC_2_PI;
                // For x < 0 the two products are much larger than their difference.
                let size = (f * gd).abs() + (fd * g).abs();
                assert!(
                    w.abs() <= 4.0 * RADIAL_BOUND * size,
                    "{first} m={m} q={q} x={x}: {w:e}"
                );
            }
        }
    }
    // q = 0: cos(m x), sin(m x) and ce_0 = 1 / sqrt(2).
    assert_eq!(mathieu_a(7.0, 0.0), 49.0);
    let (c, cd) = mathieu_cem(0.0, 0.0, 33.0);
    assert!((c - core::f64::consts::FRAC_1_SQRT_2).abs() <= 1e-15 && cd == 0.0);
    let (s, sd) = mathieu_sem(3.0, 0.0, 30.0);
    assert!((s - 1.0).abs() <= 1e-14 && sd.abs() <= 1e-13);
}

/// `x` of many turns: a multiple of 360 degrees must not change the result, also where `q < 0`
/// is reflected about 45 degrees.
#[test]
fn angular_functions_are_periodic_at_large_angles() {
    let turns = 360.0 * 2.0_f64.powi(55);
    let odd = 2.0_f64.powi(60);
    assert_eq!((turns % 360.0, odd % 360.0), (0.0, 136.0));
    for name in ["cem", "sem"] {
        for m in [1.0, 2.0, 3.0, 4.0, 15.0] {
            for q in [-1e-20, -1.0, -30.0, 1.0] {
                for (x, reduced) in [(turns, 0.0), (-turns, 0.0), (odd, 136.0), (-odd, -136.0)] {
                    let (f, d) = pair(name, m, q, x);
                    let (g, e) = pair(name, m, q, reduced);
                    assert!(
                        (f - g).abs() <= ANGULAR_BOUND && (d - e).abs() <= ANGULAR_BOUND * m,
                        "{name}({m}, {q}, {x}) = ({f:e}, {d:e}), at {reduced}: ({g:e}, {e:e})"
                    );
                }
            }
        }
    }
}

/// The Bessel functions of the series overflow here; the results do not. The values are rows
/// of `tests/data/mathieu.csv`.
#[test]
fn second_kind_is_finite_where_its_series_overflows() {
    for (m, q, value, derivative) in [
        (4.0, 1e-150, -3.0557749073643905e301, 1.2223099629457562e302),
        (2.0, 1e-300, -1.2732395447351627e300, 2.5464790894703253e300),
    ] {
        for name in ["mcm2", "msm2"] {
            let (f, d) = pair(name, m, q, 0.0);
            assert!(
                extended_relative_error(f, value) <= 1e-13
                    && extended_relative_error(d, derivative) <= 1e-13,
                "{name}({m}, {q:e}, 0) = ({f:e}, {d:e})"
            );
        }
    }
    // A result out of range is infinite, negative and rising for x >= 0, like Y_4.
    for name in ["mcm2", "msm2"] {
        for x in [0.0, 1.0, -1.0] {
            let got = pair(name, 4.0, 1e-160, x);
            assert_eq!(got, (f64::NEG_INFINITY, f64::INFINITY), "{name} x={x}");
        }
    }
}

/// `exp(x)` overflows but `u = sqrt(q) exp(x)` does not. The phase `u` is lost to rounding, the
/// amplitude is not: DLMF 28.20.11 and 28.20.12 give `f^2 + (f'/u)^2 = 2 / (pi u)`, and the
/// Wronskian is `2 / pi`.
#[test]
fn modified_functions_reach_the_overflow_of_the_scaled_argument() {
    for (m, q, x) in [
        (0.0, 1e-20, 710.0),
        (3.0, 1e-20, 720.0),
        (2.0, 1e-300, 1000.0),
    ] {
        let u = (x + 0.5 * f64::ln(q)).exp();
        for (first, second) in [("mcm1", "mcm2"), ("msm1", "msm2")] {
            if m == 0.0 && first == "msm1" {
                continue;
            }
            let (f, fd) = pair(first, m, q, x);
            let (g, gd) = pair(second, m, q, x);
            for (v, d) in [(f, fd), (g, gd)] {
                // Scaled by sqrt(u), since the squares underflow.
                let (v, d) = (v * u.sqrt(), d / u.sqrt());
                let amplitude = v * v + d * d;
                assert!(
                    (amplitude / core::f64::consts::FRAC_2_PI - 1.0).abs() <= 1e-11,
                    "m={m} q={q:e} x={x}: {amplitude:e}"
                );
            }
            let w = f * gd - fd * g;
            assert!(
                (w / core::f64::consts::FRAC_2_PI - 1.0).abs() <= 1e-12,
                "m={m} q={q:e} x={x}: {w:e}"
            );
            // The first kind has a parity.
            let sign = if first == "mcm1" { 1.0 } else { -1.0 };
            assert_eq!(pair(first, m, q, -x), (sign * f, -sign * fd));
        }
    }
    for name in ["mcm1", "mcm2"] {
        for x in [760.0, -760.0] {
            let (f, d) = pair(name, 0.0, 1e-20, x);
            assert!(f.is_nan() && d.is_nan(), "{name} x={x}: u overflows");
        }
    }
}

#[test]
fn angular_functions_match_few_special_functions() {
    use core::num::NonZeroU32;
    for (m, q) in [
        (1, 0.5),
        (12, 56.23413251903491),
        (25, 316.0),
        (70, 1700.0),
        (150, 3.0),
    ] {
        for q in [q, -q] {
            for degrees in [0.0, 17.0, 90.0, 251.0] {
                let x = f64::to_radians(degrees);
                let n = NonZeroU32::new(m).unwrap();
                let (c, cd) = mathieu_cem(f64::from(m), q, degrees);
                let (s, sd) = mathieu_sem(f64::from(m), q, degrees);
                for (got, want, scale) in [
                    (c, mathieu::mathieu_ce(m, q, x), 1.0),
                    (cd, mathieu::mathieu_ce_derivative(m, q, x), f64::from(m)),
                    (s, mathieu::mathieu_se(n, q, x), 1.0),
                    (sd, mathieu::mathieu_se_derivative(n, q, x), f64::from(m)),
                ] {
                    assert!(
                        (got - want).abs() <= ANGULAR_BOUND * scale,
                        "m={m} q={q} x={degrees}: {got:e}, {want:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn special_values_and_domain() {
    assert_eq!(mathieu_sem(0.0, 2.0, 30.0), (0.0, 0.0));
    let both_nan = |(f, d): (f64, f64)| f.is_nan() && d.is_nan();
    for m in [-1.0, 0.5, f64::NAN, f64::INFINITY, 100_001.0] {
        assert!(
            mathieu_a(m, 1.0).is_nan() && mathieu_b(m, 1.0).is_nan(),
            "m={m}"
        );
        for name in PAIRS {
            assert!(both_nan(pair(name, m, 1.0, 0.5)), "{name} m={m}");
        }
    }
    assert!(mathieu_b(0.0, 1.0).is_nan());
    for q in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(mathieu_a(2.0, q).is_nan() && mathieu_b(2.0, q).is_nan());
        for name in PAIRS {
            assert!(both_nan(pair(name, 2.0, q, 0.5)), "{name} q={q}");
        }
    }
    for name in PAIRS {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(both_nan(pair(name, 2.0, 1.5, x)), "{name} x={x}");
        }
        // More than 251 coefficients.
        assert!(both_nan(pair(name, 300.0, 1400.0, 0.5)), "{name}");
        // The modified functions need q >= 0.
        assert_eq!(
            both_nan(pair(name, 2.0, -1.5, 0.5)),
            name.len() == 4,
            "{name}"
        );
    }
    // The modified functions are not defined for Ms_0.
    assert!(both_nan(mathieu_modsem1(0.0, 1.0, 0.5)) && both_nan(mathieu_modsem2(0.0, 1.0, 0.5)));
    // a_m(q) ~ -2 |q|; the matrix is not used there.
    assert!((mathieu_a(0.0, 1e300) / -2e300 - 1.0).abs() <= 1e-15);
    assert!(mathieu_a(100_000.0, 1e11).is_nan());
}

#[test]
fn extreme_arguments_terminate_without_panic() {
    for name in PAIRS {
        for m in [0.0, 1.0, 2.0, 41.0, 480.0] {
            for q in [
                f64::from_bits(1),
                1e-300,
                1e-20,
                1e-7,
                2.5,
                1900.0,
                1e6,
                f64::MAX,
            ] {
                for x in [0.0, 1e-300, 1.0, 30.0, 400.0, 709.0, 800.0, f64::MAX] {
                    for x in [x, -x] {
                        let (f, _) = pair(name, m, q, x);
                        // |ce|, |se| stay below 2 q^(1/4) here.
                        assert!(
                            name.len() == 4 || f.is_nan() || f.abs() < 20.0,
                            "{name}({m}, {q}, {x})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn comparison_rejects_wrong_results() {
    assert!(error(1.0 + 2e-6, 1.0, 1.0) > RADIAL_BOUND);
    assert_eq!(error(f64::NAN, 1.0, 1.0), f64::INFINITY);
    assert_eq!(error(f64::INFINITY, f64::NEG_INFINITY, 1.0), f64::INFINITY);
    assert_eq!(error(1e300, f64::INFINITY, 1.0), f64::INFINITY);
    assert!(error(0.0, 1e-300, 1e-300) > RADIAL_BOUND);
    assert!(extended_relative_error(1.0 + 1e-15, 1.0) > adjust_tolerance(0.0));
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_f64_fallback_bit_for_bit() {
    use xprec::Df64;
    let same = |got: Df64, want: f64| {
        (want.is_nan() && got.is_nan()) || (got.hi().to_bits() == want.to_bits() && got.lo() == 0.0)
    };
    // A nonzero low word is rounded away.
    let wide = |v: f64| Df64::new_full(v, v * 1e-20);
    for (m, q, x) in [
        (2.0, 1.5, 0.75),
        (12.0, 56.25, -0.5),
        (20.0, 1.0, 1.25),
        (300.0, 1400.0, 1.0),
    ] {
        let dm = Df64::from(m);
        for name in ["cem_cva", "sem_cva"] {
            assert!(
                same(
                    characteristic(name, dm, wide(q)),
                    characteristic(name, m, q)
                ),
                "{name}"
            );
        }
        for name in PAIRS {
            let (f, d) = pair(name, m, q, x);
            let (g, e) = pair(name, dm, wide(q), wide(x));
            assert!(
                same(g, f) && same(e, d),
                "{name}({m}, {q}, {x}): {g:?} {e:?}"
            );
        }
    }
}
