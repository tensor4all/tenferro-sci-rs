//! Zeros of `erf`, `C` and `S` (#99), against the references of
//! `scripts/gen_erf_fresnel_zeros_reference.py`: mpmath with indices from argument-principle
//! counts, and SciPy 1.16.3 parity separately.
//!
//! The bounds are fixed by the method, not by measured errors. Write `e = 1e-13` for the relative
//! error of the Faddeeva function `w` (13 significant digits) and `ε = 2^-52`. A zero solves
//! `g(z) = 0`, where `g` is the logarithm of the equation, so an error `δg` moves it by
//! `δg / g'`.
//!
//! - `erf`: `g = z² - ln w(iz) - 2πin`, `δg = e`, `abs(g') = 2 abs(z)` up to a few percent:
//!   `abs(Δz) <= e / (2 abs(z)) + 4 ε abs(z)`, the last term for rounding.
//! - `C`, `S`: `g` holds the logarithms of two values of `w`, `δg = 2e`, `abs(g') = π abs(z)`.
//!   Each component: `abs(Δx) <= 2e / (π abs(z)) + 4 ε x`, and the same for `y`.

use num_complex::Complex;
use tsci_specials::complex::erf;
use tsci_specials::{erf_zeros, fresnel_zeros, fresnelc_zeros, fresnels_zeros, ErfZerosError};

type Zeros = fn(usize) -> Result<Vec<Complex<f64>>, ErfZerosError>;
const FUNCTIONS: [(&str, Zeros); 3] = [
    ("erf", erf_zeros),
    ("fresnelc", fresnelc_zeros),
    ("fresnels", fresnels_zeros),
];
const W_ERROR: f64 = 1e-13;

/// `(n, zero)` of one function.
fn rows(text: &str, function: &str) -> Vec<(usize, Complex<f64>)> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| l.split(',').collect::<Vec<_>>())
        .filter(|f| f[0] == function)
        .map(|f| {
            let z = Complex::new(f[2].parse().unwrap(), f[3].parse().unwrap());
            (f[1].parse().unwrap(), z)
        })
        .collect()
}

/// The error over the bound of the module documentation (at most 1 passes).
fn excess(function: &str, got: Complex<f64>, want: Complex<f64>) -> f64 {
    // `f64::max` would drop a NaN component.
    if !(got.re.is_finite() && got.im.is_finite()) {
        return f64::INFINITY;
    }
    let r = want.norm();
    if function == "erf" {
        (got - want).norm() / (W_ERROR / (2.0 * r) + 4.0 * f64::EPSILON * r)
    } else {
        let part = |g: f64, w: f64| {
            (g - w).abs() / (2.0 * W_ERROR / (core::f64::consts::PI * r) + 4.0 * f64::EPSILON * w)
        };
        part(got.re, want.re).max(part(got.im, want.im))
    }
}

#[test]
fn zeros_match_mpmath() {
    let text = include_str!("data/erf_fresnel_zeros.csv");
    for (name, zeros) in FUNCTIONS {
        let rows = rows(text, name);
        assert!(rows.len() >= 104, "{name}: {}", rows.len());
        assert!((1..=100).eq(rows.iter().take(100).map(|r| r.0)));
        let got = zeros(rows.iter().map(|r| r.0).max().unwrap()).unwrap();
        let mut worst = (0.0, 0);
        for (n, want) in rows {
            let e = excess(name, got[n - 1], want);
            assert!(e <= 1.0, "{name}({n}): {}, want {want}: {e}", got[n - 1]);
            if e > worst.0 {
                worst = (e, n);
            }
        }
        println!(
            "{name}: worst error / bound = {:.3} at n = {}",
            worst.0, worst.1
        );
    }
}

/// The comparison fails on a value moved by `1e-12` relative, on either component, and on NaN.
#[test]
fn comparison_rejects_wrong_values() {
    let text = include_str!("data/erf_fresnel_zeros.csv");
    for (name, _) in FUNCTIONS {
        for (_, z) in rows(text, name).into_iter().take(10) {
            assert!(excess(name, z, z) == 0.0);
            let d = 1e-12 * z.norm();
            for bad in [
                Complex::new(z.re + d, z.im),
                Complex::new(z.re, z.im + d),
                Complex::new(z.re, f64::NAN),
                z.conj(),
            ] {
                assert!(excess(name, bad, z) > 1.0, "{name}: {bad} passes for {z}");
            }
        }
    }
}

/// SciPy's `cerzo` and `fcszo` stop at a relative change of `abs(z)` of `1e-11` and `1e-12`, and
/// evaluate `erf` to about `1e-8` (the comment in `specfun.h`): parity is `1e-8` relative.
#[test]
fn zeros_match_scipy() {
    let text = include_str!("data/erf_fresnel_zeros_scipy.csv");
    for (name, zeros) in FUNCTIONS {
        let rows = rows(text, name);
        assert_eq!(rows.len(), 100);
        let got = zeros(100).unwrap();
        for (n, want) in rows {
            let z = got[n - 1];
            // SciPy's `erf_zeros` returns NaN from the 77th zero (`docs/upstream-issues.md`).
            if name == "erf" && n >= 77 {
                assert!(want.re.is_nan() && want.im.is_nan(), "{name}({n}): {want}");
                continue;
            }
            assert!(
                (z - want).norm() <= 1e-8 * want.norm(),
                "{name}({n}): {z}, SciPy {want}"
            );
        }
    }
}

/// `erf`, `C` and `S` vanish at the returned points, to the error of their evaluation there:
/// `2e + 16 ε abs(z)²` for `erf`, and `π abs(z) (e + 4 ε abs(z)²)` for `C` and `S`, whose terms
/// are of the order `π abs(z)`.
#[test]
fn residuals_vanish() {
    let i = Complex::new(0.0, 1.0);
    let half = core::f64::consts::PI.sqrt() / 2.0;
    for (n, z) in erf_zeros(1000).unwrap().into_iter().enumerate() {
        let bound = 2.0 * W_ERROR + 16.0 * f64::EPSILON * z.norm_sqr();
        assert!(erf(z).norm() <= bound, "erf {}: {}", n + 1, erf(z));
    }
    // DLMF 7.5.8: `C ± iS = (1 ± i)/2 erf(√π (1 ∓ i) z / 2)`.
    let (s, c) = fresnel_zeros(1000).unwrap();
    for (name, zeros) in [("C", c), ("S", s)] {
        for (n, z) in zeros.into_iter().enumerate() {
            let plus = (1.0 + i) * erf(half * (1.0 - i) * z) / 2.0;
            let minus = (1.0 - i) * erf(half * (1.0 + i) * z) / 2.0;
            let f: Complex<f64> = if name == "C" {
                (plus + minus) / 2.0
            } else {
                (plus - minus) / (2.0 * i)
            };
            let r = z.norm();
            let bound = core::f64::consts::PI * r * (W_ERROR + 4.0 * f64::EPSILON * r * r);
            assert!(f.norm() <= bound, "{name} {}: {f}, bound {bound:e}", n + 1);
        }
    }
}

/// In order of increasing modulus, with no zero missing or repeated: from one zero to the next,
/// `Im z²` of `erf` grows by about `2π`, and `Re z²` of `C` and `S` by about 4.
#[test]
fn zeros_are_ordered_and_evenly_spaced() {
    for (name, zeros) in FUNCTIONS {
        let z = zeros(100_000).unwrap();
        assert_eq!(z.len(), 100_000);
        assert!(z.iter().all(|z| z.re > 0.0 && z.im > 0.0), "{name}");
        for (n, w) in z.windows(2).enumerate() {
            assert!(w[1].norm() > w[0].norm(), "{name} {n}");
            let d = w[1] * w[1] - w[0] * w[0];
            let (step, want) = if name == "erf" {
                (d.im, core::f64::consts::TAU)
            } else {
                (d.re, 4.0)
            };
            assert!((step - want).abs() < 0.5, "{name} {n}: {step}");
        }
        // A shorter list is a prefix of a longer one.
        assert_eq!(zeros(7).unwrap(), z[..7]);
    }
}

#[test]
fn conventions_and_errors() {
    for (_, zeros) in FUNCTIONS {
        assert_eq!(zeros(0), Err(ErfZerosError::InvalidCount(0)));
        assert_eq!(
            zeros(usize::MAX),
            Err(ErfZerosError::InvalidCount(usize::MAX))
        );
        assert_eq!(zeros(1).unwrap().len(), 1);
    }
    assert_eq!(fresnel_zeros(0), Err(ErfZerosError::InvalidCount(0)));
    // SciPy's order: the zeros of `S` first.
    assert_eq!(
        fresnel_zeros(9).unwrap(),
        (fresnels_zeros(9).unwrap(), fresnelc_zeros(9).unwrap())
    );
}
