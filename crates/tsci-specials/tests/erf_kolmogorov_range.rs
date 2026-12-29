//! The complex error functions and the Kolmogorov-Smirnov distributions at the ends of the `f64`
//! range (#355), against `tests/data/erf_kolmogorov_range.csv`
//! (`scripts/gen_erf_kolmogorov_range.py`: Arb, and mpmath with two methods).

use std::collections::BTreeMap;

use num_complex::Complex;
use tsci_specials::{complex, kolmogc, kolmogorov, kolmogp, smirnov, smirnovp, Real};

/// The error of one component. An infinite, subnormal or zero reference needs a result that is
/// infinite, or within `units` units of `2^-1074`, with the same sign unless the reference is 0
/// (on the axes the symmetry of the function sets the sign of a zero); other references give
/// the relative error.
fn error<T: Real>(got: T, reference: (f64, f64), units: u64) -> f64 {
    let (g, r) = (got.approx_f64(), reference.0);
    if r.is_normal() {
        if !g.is_finite() {
            return f64::INFINITY;
        }
        let want = T::from_dd(reference.0, reference.1);
        // the low word cannot be finer than 2^-1074
        let diff = (got - want).abs();
        if diff.approx_f64() <= 4.0 * f64::from_bits(1) {
            return 0.0;
        }
        return (diff / want.abs()).approx_f64();
    }
    let distance = g.abs().to_bits().abs_diff(r.abs().to_bits());
    let allowed = if r.is_infinite() { 0 } else { units };
    let same_sign = r == 0.0 || g.is_sign_negative() == r.is_sign_negative();
    if same_sign && distance <= allowed {
        0.0
    } else {
        f64::INFINITY
    }
}

/// Checks every row and returns the number of rows per kind.
fn check<T: Real>(erf_tol: f64, density_tol: f64) -> BTreeMap<&'static str, usize> {
    let mut failures = Vec::new();
    let mut kinds = BTreeMap::new();
    for l in include_str!("data/erf_kolmogorov_range.csv").lines() {
        if l.starts_with('#') {
            continue;
        }
        let f: Vec<&'static str> = l.split(',').collect();
        assert_eq!(f.len(), 8, "{l}");
        let v: Vec<f64> = f[1..7].iter().map(|s| s.parse().expect("number")).collect();
        let (n, x) = (v[0] as i64, T::from_dd(v[1], 0.0));
        let z = Complex::new(T::from_dd(v[0], 0.0), x);
        let real = |r: T| (Complex::new(r, T::zero()), density_tol);
        let (got, tol) = match f[0] {
            "erf" => (complex::erf(z), erf_tol),
            "erfc" => (complex::erfc(z), erf_tol),
            "erfi" => (complex::erfi(z), erf_tol),
            "erfcx" => (complex::erfcx(z), erf_tol),
            "wofz" => (complex::wofz(z), erf_tol),
            "dawsn" => (complex::dawsn(z), erf_tol),
            "kolmogp" => real(kolmogp(x)),
            "kolmogc" => real(kolmogc(x)),
            "kolmogorov" => real(kolmogorov(x)),
            "smirnovp" => real(smirnovp(n, x)),
            "smirnov" => real(smirnov(n, x)),
            other => panic!("{other}"),
        };
        *kinds.entry(f[7]).or_insert(0) += 1;
        let mut e = error(got.re, (v[2], v[3]), 2);
        if tol == erf_tol && f[6] != "0" {
            e = e.max(error(got.im, (v[4], v[5]), 2));
        }
        if e.is_nan() || e > tol {
            failures.push(format!(
                "{l}: got {:e} {:e}, error {e:e} > {tol:e}",
                got.re.approx_f64(),
                got.im.approx_f64()
            ));
        }
    }
    let total: usize = kinds.values().sum();
    assert!(
        failures.is_empty(),
        "{} of {total} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
    kinds
}

fn expected_kinds() -> BTreeMap<&'static str, usize> {
    BTreeMap::from([
        ("axis", 72),
        ("edge", 300),
        ("issue", 9),
        ("phase", 240),
        ("small", 300),
        ("subnormal", 672),
        ("switch", 72),
        ("tail", 255),
        ("zero", 591),
    ])
}

/// Below `y^2 - x^2 = 700` the `f64` error functions use xsf's `exp(y^2)` of a rounded `y^2`, whose
/// error is up to `y^2 ε = 2e-13`, more next to a zero of a component.
#[test]
fn f64_at_the_ends_of_the_range() {
    assert_eq!(check::<f64>(1e-12, 4.0 * f64::EPSILON), expected_kinds());
}

#[cfg(feature = "xprec")]
#[test]
fn df64_at_the_ends_of_the_range() {
    assert_eq!(check::<xprec::Df64>(5e-29, 1e-28), expected_kinds());
}

/// Far out next to the imaginary axis both components are infinite, not NaN: the exponential
/// outweighs every nonzero `x`.
#[test]
fn infinite_next_to_the_imaginary_axis() {
    fn check<T: Real>() {
        for x in [5e-324, 1e-310, f64::MIN_POSITIVE, 1e-200] {
            for y in [39.0, 60.0, 1e3, 1e8, 1e90, 1e91, 1e154, 1e155, f64::MAX] {
                if x * y > 1e-3 {
                    continue; // the sine of 2 x y sets the sign
                }
                for (x, y) in [(x, y), (-x, y), (x, -y), (-x, -y)] {
                    let (z, i) = (
                        |a, b| Complex::new(T::from_dd(a, 0.0), T::from_dd(b, 0.0)),
                        f64::INFINITY,
                    );
                    let (sx, sy) = (x.signum(), y.signum());
                    for (name, got, re, im) in [
                        ("erf", complex::erf(z(x, y)), sx, sy),
                        ("erfc", complex::erfc(z(x, y)), -sx, -sy),
                        ("erfi", complex::erfi(z(y, x)), sy, sx),
                        ("erfcx", complex::erfcx(z(-y.abs(), x)), 1.0, -sx),
                        ("wofz", complex::wofz(z(x, -y.abs())), 1.0, sx),
                        ("dawsn", complex::dawsn(z(x, y)), sx, sy),
                    ] {
                        assert_eq!(
                            (got.re.approx_f64(), got.im.approx_f64()),
                            (re * i, im * i),
                            "{name} at x = {x:e}, y = {y:e}"
                        );
                    }
                }
            }
        }
    }
    check::<f64>();
    #[cfg(feature = "xprec")]
    check::<xprec::Df64>();
    // on the axis itself the real part stays the zero of the input
    let d = complex::dawsn(Complex::new(-0.0, f64::NEG_INFINITY));
    assert!(d.re == 0.0 && d.re.is_sign_negative() && d.im == f64::NEG_INFINITY);
}
