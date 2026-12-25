//! Complex zeros of `Y_0`, `Y_1` and `Y_1'` (#99), against the references of
//! `scripts/gen_complex_y_zeros_reference.py`: mpmath with indices from argument-principle
//! counts, and SciPy 1.16.3 parity separately.
//!
//! The bounds are fixed by the method (`ε = 2^-52`). A zero `z = x + iy` of one of the functions
//! is found either by Newton's iteration on the AMOS values, whose error relative to the size of
//! the function is taken as `32 ε` and moves the zero by about as much, or, for `abs(z) >= 20`,
//! from Hankel's expansion, where the real part is one rounding of a two-word sum:
//!
//! - `abs(Δx) <= 32 ε + 2 ε abs(x)` and `abs(Δy) <= 32 ε`;
//! - the function values: `abs(Δv) <= 64 ε abs(v)`.

use num_complex::Complex;
use tsci_specials::complex::yv;
use tsci_specials::{y0_complex_zeros, y1_complex_zeros, y1p_complex_zeros, BesselZerosError};

type Zeros = fn(usize) -> Result<(Vec<Complex<f64>>, Vec<Complex<f64>>), BesselZerosError>;
const FUNCTIONS: [(&str, Zeros); 3] = [
    ("y0", y0_complex_zeros),
    ("y1", y1_complex_zeros),
    ("y1p", y1p_complex_zeros),
];

/// `(n, zero, value)` of one function.
fn rows(text: &str, function: &str) -> Vec<(usize, Complex<f64>, Complex<f64>)> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| l.split(',').collect::<Vec<_>>())
        .filter(|f| f[0] == function)
        .map(|f| {
            let x: Vec<f64> = f[2..6].iter().map(|s| s.parse().unwrap()).collect();
            (
                f[1].parse().unwrap(),
                Complex::new(x[0], x[1]),
                Complex::new(x[2], x[3]),
            )
        })
        .collect()
}

/// The error of a zero over its bound (at most 1 passes).
fn zero_excess(got: Complex<f64>, want: Complex<f64>) -> f64 {
    // `f64::max` would drop a NaN component.
    if !(got.re.is_finite() && got.im.is_finite()) {
        return f64::INFINITY;
    }
    let x = (got.re - want.re).abs() / (f64::EPSILON * (32.0 + 2.0 * want.re.abs()));
    x.max((got.im - want.im).abs() / (32.0 * f64::EPSILON))
}

/// The error of a function value over its bound.
fn value_excess(got: Complex<f64>, want: Complex<f64>) -> f64 {
    if !(got.re.is_finite() && got.im.is_finite()) {
        return f64::INFINITY;
    }
    (got - want).norm() / (64.0 * f64::EPSILON * want.norm())
}

#[test]
fn zeros_and_values_match_mpmath() {
    let text = include_str!("data/complex_y_zeros.csv");
    for (name, zeros) in FUNCTIONS {
        let rows = rows(text, name);
        assert_eq!(rows.len(), 104, "{name}");
        assert!((1..=100).eq(rows.iter().take(100).map(|r| r.0)));
        let (z, v) = zeros(rows.iter().map(|r| r.0).max().unwrap()).unwrap();
        let mut worst = [(0.0, 0); 2];
        for (n, want_z, want_v) in rows {
            let e = [
                zero_excess(z[n - 1], want_z),
                value_excess(v[n - 1], want_v),
            ];
            assert!(
                e[0] <= 1.0,
                "{name}({n}): {}, want {want_z}: {e:?}",
                z[n - 1]
            );
            assert!(
                e[1] <= 1.0,
                "{name}({n}): {}, want {want_v}: {e:?}",
                v[n - 1]
            );
            for (w, e) in worst.iter_mut().zip(e) {
                if e > w.0 {
                    *w = (e, n);
                }
            }
        }
        println!(
            "{name}: worst error / bound: zero {:.3} at n = {}, value {:.3} at n = {}",
            worst[0].0, worst[0].1, worst[1].0, worst[1].1
        );
    }
}

/// The comparisons fail on a zero or value moved past its bound, on either component, on NaN and
/// on a conjugate.
#[test]
fn comparison_rejects_wrong_values() {
    let text = include_str!("data/complex_y_zeros.csv");
    for (name, _) in FUNCTIONS {
        for (_, z, v) in rows(text, name).into_iter().take(10) {
            assert!(zero_excess(z, z) == 0.0 && value_excess(v, v) == 0.0);
            let d = 100.0 * f64::EPSILON * (1.0 + z.re.abs());
            for bad in [
                Complex::new(z.re + d, z.im),
                Complex::new(z.re, z.im + d),
                Complex::new(z.re, f64::NAN),
                z.conj(),
            ] {
                assert!(zero_excess(bad, z) > 1.0, "{name}: {bad} passes for {z}");
            }
            for bad in [v * (1.0 + 1e-13), -v, Complex::new(f64::NAN, v.im)] {
                assert!(value_excess(bad, v) > 1.0, "{name}: {bad} passes for {v}");
            }
        }
    }
}

/// SciPy 1.16.3 is off by more than the parity bound at these `(function, n)`, all with
/// `12 < abs(z) < 22`: the coefficient tables of its `cy01` for `abs(z) > 12` lack their
/// exponents (`docs/upstream-issues.md`).
const SCIPY_EXCEPTIONS: [(&str, [usize; 3]); 3] =
    [("y0", [5, 6, 7]), ("y1", [5, 6, 7]), ("y1p", [6, 7, 8])];

/// SciPy's `cyzo` stops at a relative change of `abs(z)` of `1e-12`; its `cy01` sums the power
/// series up to `abs(z) = 12`, which cancels about five digits there: parity is `1e-10` relative.
/// SciPy's `y0_zeros` gives `Y_1 = -Y_0'` (`docs/upstream-issues.md`).
#[test]
fn zeros_match_scipy() {
    let text = include_str!("data/complex_y_zeros_scipy.csv");
    for ((name, zeros), (excepted, exceptions)) in FUNCTIONS.into_iter().zip(SCIPY_EXCEPTIONS) {
        assert_eq!(name, excepted);
        let rows = rows(text, name);
        assert_eq!(rows.len(), 100);
        let (z, v) = zeros(100).unwrap();
        for (n, want_z, mut want_v) in rows {
            if name == "y0" {
                want_v = -want_v;
            }
            let (z, v) = (z[n - 1], v[n - 1]);
            let error =
                ((z - want_z).norm() / want_z.norm()).max((v - want_v).norm() / want_v.norm());
            if exceptions.contains(&n) {
                // SciPy's values there are still wrong, by less than `1e-8`.
                assert!(error > 1e-10 && error < 1e-8, "{name}({n}): {error:e}");
            } else {
                assert!(
                    error <= 1e-10,
                    "{name}({n}): {z}, {v}; SciPy {want_z}, {want_v}"
                );
            }
        }
    }
}

/// The functions vanish at the returned points, to the error of their evaluation there: the zeros
/// are within `32 ε + 2 ε abs(z)`, the derivative has the size of the returned value, and the AMOS
/// value itself is taken as within `32 ε (1 + abs(z))` of that size. The second array is the
/// function it says.
#[test]
fn residuals_vanish() {
    for (name, zeros) in FUNCTIONS {
        let (z, v) = zeros(200).unwrap();
        for (n, (z, v)) in z.into_iter().zip(v).enumerate() {
            let (y0, y1) = (yv(0.0, z), yv(1.0, z));
            let (f, companion) = match name {
                "y0" => (y0, -y1),
                "y1" => (y1, y0),
                _ => (y0 - y1 / z, y1),
            };
            let tol = 64.0 * f64::EPSILON * (1.0 + z.norm()) * v.norm();
            assert!(f.norm() <= tol, "{name}({}): {f}, bound {tol:e}", n + 1);
            assert!((v - companion).norm() <= tol, "{name}({}): {v}", n + 1);
        }
    }
}

/// In order of decreasing real part, with no zero missing or repeated: from one zero to the next
/// the real part falls by about `π`, and the imaginary part tends to `ln(3)/2`.
#[test]
fn zeros_are_ordered_and_evenly_spaced() {
    for (name, zeros) in FUNCTIONS {
        let (z, v) = zeros(100_000).unwrap();
        assert_eq!((z.len(), v.len()), (100_000, 100_000));
        assert!(z.iter().all(|z| z.im > 0.5 && z.im < 1.0), "{name}");
        for (n, w) in z.windows(2).enumerate() {
            let step = w[0].re - w[1].re;
            assert!((step - core::f64::consts::PI).abs() < 0.7, "{name} {n}");
        }
        assert!((z[99_999].im - 3.0_f64.ln() / 2.0).abs() < 1e-10);
        // A shorter list is a prefix of a longer one.
        assert_eq!(zeros(9).unwrap(), (z[..9].to_vec(), v[..9].to_vec()));
    }
}

#[test]
fn conventions_and_errors() {
    for (_, zeros) in FUNCTIONS {
        assert_eq!(zeros(0), Err(BesselZerosError::InvalidCount(0)));
        assert_eq!(
            zeros(usize::MAX),
            Err(BesselZerosError::InvalidCount(usize::MAX))
        );
        assert_eq!(zeros(1).unwrap().0.len(), 1);
    }
    // The first zero of Y_1' has a positive real part, against SciPy's docstring.
    assert!(y1p_complex_zeros(1).unwrap().0[0].re > 0.5);
}
