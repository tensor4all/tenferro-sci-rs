//! `itj0y0`, `it2j0y0`, `iti0k0`, `it2i0k0`, `itairy`: integrals of the Bessel functions of
//! order 0 and of the Airy functions (#13).
//!
//! * `f64` and `Df64` against the references of `scripts/gen_bessel_integrals_reference.py`,
//!   with the tolerances fixed in its docstring.
//! * xsf's reference tables (scipy/xsref `c5fde949`, imported by `scripts/import_xsref.py`):
//!   `f64` with xsf's criterion and the `gcc-linux-x86_64` tolerances, both types against
//!   mpmath at those points.
//! * SciPy 1.16.3 parity, and xsf's regression cases (`tests/xsf_tests/test_itj0y0.cpp`,
//!   `test_it2i0k0.cpp`, `test_itairy.cpp` at `d3b3d44`, BSD-3-Clause, see
//!   `LICENSE-BSD-3-Clause-xsf`).
//! * The derivatives of the integrals against the integrands.
//!
//! Only the `Df64` items are gated on `xprec`.

#[path = "../src/refdata.rs"]
mod refdata;

use num_complex::Complex;
use refdata::{adjust_tolerance, extended_relative_error, xsref_rows};
use tsci_specials::{it2i0k0, it2j0y0, itairy, iti0k0, itj0y0, Real, Strategy};

const OUTPUTS: [&str; 12] = [
    "itj0y0_j",
    "itj0y0_y",
    "it2j0y0_j",
    "it2j0y0_y",
    "iti0k0_i",
    "iti0k0_k",
    "it2i0k0_i",
    "it2i0k0_k",
    "itairy_apt",
    "itairy_bpt",
    "itairy_ant",
    "itairy_bnt",
];
const XSREF: [&str; 12] = [
    "it1j0y0_j",
    "it1j0y0_y",
    "it2j0y0_j",
    "it2j0y0_y",
    "it1i0k0_i",
    "it1i0k0_k",
    "it2i0k0_i",
    "it2i0k0_k",
    "itairy_apt",
    "itairy_bpt",
    "itairy_ant",
    "itairy_bnt",
];
const REGIONS: [f64; 8] = [1.0, 1.5, 2.0, 15.5, 24.5, 40.0, 80.0, f64::INFINITY];

fn outputs<T: Real>(x: T) -> [T; 12] {
    let (a, b) = itj0y0(x);
    let (c, d) = it2j0y0(x);
    let (e, f) = iti0k0(x);
    let (g, h) = it2i0k0(x);
    let (i, j, k, l) = itairy(x);
    [a, b, c, d, e, f, g, h, i, j, k, l]
}

/// The amplitude of the oscillation for the outputs that have zeros, at most 1; 0 elsewhere
/// (scripts/gen_bessel_integrals_reference.py).
fn envelope(output: usize, x: f64) -> f64 {
    let a = x.abs();
    if a < 0.25 {
        return 0.0;
    }
    let bessel = (2.0 / (core::f64::consts::PI * a)).sqrt();
    let airy = a.powf(-0.75) / core::f64::consts::PI.sqrt();
    match (output, x > 0.0) {
        (1, _) => bessel.min(1.0),
        (3, _) => (bessel / a).min(1.0),
        (9, false) | (11, true) => airy.min(1.0),
        _ => 0.0,
    }
}

/// The error over the bound `16 ε scale + 4 · 2^-1074`; infinite for a wrong class.
fn error<T: Real>(output: usize, x: f64, got: T, want: (f64, f64)) -> f64 {
    let eps = match T::STRATEGY {
        Strategy::F64Kernels => f64::EPSILON,
        _ => f64::EPSILON * f64::EPSILON,
    };
    let g = got.approx_f64();
    if want.0.is_nan() {
        return if g.is_nan() { 0.0 } else { f64::INFINITY };
    }
    if want.0.is_infinite() {
        return if g == want.0 { 0.0 } else { f64::INFINITY };
    }
    if !g.is_finite() {
        return f64::INFINITY;
    }
    let d = (got - T::from_dd(want.0, want.1)).abs().approx_f64();
    if d == 0.0 {
        return 0.0;
    }
    let scale = want.0.abs().max(envelope(output, x));
    d / (16.0 * eps * scale + 4.0 * f64::from_bits(1))
}

/// `(x_hi, x_lo, [(hi, lo); 12])`.
type ReferenceRow = (f64, f64, [(f64, f64); 12]);

fn reference_rows() -> Vec<ReferenceRow> {
    include_str!("data/bessel_integrals.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| {
            let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
            assert_eq!(v.len(), 26);
            (
                v[0],
                v[1],
                core::array::from_fn(|i| (v[2 + 2 * i], v[3 + 2 * i])),
            )
        })
        .collect()
}

/// Compares every row, and returns the worst fraction of the bound per output. With
/// `perturb = 0` any fraction above 1 fails, after all rows have been looked at.
fn compare<T: Real>(perturb: f64) -> [f64; 12] {
    let single = T::STRATEGY == Strategy::F64Kernels;
    let mut worst = [[(0.0_f64, 0.0_f64); REGIONS.len()]; 12];
    let mut failures = Vec::new();
    let mut rows = 0;
    for (xh, xl, want) in reference_rows() {
        if single && xl != 0.0 {
            continue;
        }
        rows += 1;
        let got = outputs(T::from_dd(xh, xl));
        let region = REGIONS.iter().position(|&r| xh.abs() <= r).unwrap();
        for (i, (&got, &want)) in got.iter().zip(&want).enumerate() {
            let got = if perturb != 0.0 {
                got + got * T::from_dd(perturb, 0.0)
            } else {
                got
            };
            let e = error(i, xh, got, want);
            if e > 1.0 {
                failures.push(format!(
                    "{}({xh:e}, {xl:e}): {got:?}, want {:e}: {e} of the bound",
                    OUTPUTS[i], want.0
                ));
            }
            if e > worst[i][region].0 {
                worst[i][region] = (e, xh);
            }
        }
    }
    assert!(rows > 300);
    if perturb == 0.0 {
        println!(
            "{rows} rows; worst fraction of the bound by abs(x) up to {REGIONS:?}, (fraction, x):"
        );
        for (name, w) in OUTPUTS.iter().zip(&worst) {
            let w: Vec<String> = w.iter().map(|(e, x)| format!("{e:.3} ({x:e})")).collect();
            println!("{name}: {}", w.join(", "));
        }
        assert!(
            failures.is_empty(),
            "{} failures:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
    worst.map(|w| w.iter().fold(0.0_f64, |m, v| m.max(v.0)))
}

#[test]
fn f64_matches_reference() {
    compare::<f64>(0.0);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_reference() {
    compare::<xprec::Df64>(0.0);
}

#[test]
fn comparison_rejects_wrong_results() {
    for (name, e) in OUTPUTS.iter().zip(compare::<f64>(1e-14)) {
        assert!(e > 1.0, "{name}: {e}");
    }
    assert!(error(0, 1.0, 0.0_f64, (5e-322, 0.0)) > 1.0);
    assert!(error(0, 1.0, f64::INFINITY, (1.0, 0.0)) > 1.0);
    assert!(error(0, 1.0, 1.0_f64, (f64::INFINITY, 0.0)) > 1.0);
    assert!(error(0, 1.0, 1.0_f64, (f64::NAN, 0.0)) > 1.0);
    assert!(error(0, 1.0, f64::NAN, (1.0, 0.0)) > 1.0);
}

fn special_values<T: Real>() {
    let zero = T::zero();
    let one = T::one();
    let inf = T::infinity();
    let third = one / T::from_dd(3.0, 0.0);
    for v in outputs(T::nan()) {
        assert!(v.is_nan());
    }
    for x in [zero, -zero] {
        let got = outputs(x);
        let want = [x, zero, zero, -inf, x, zero, zero, inf, x, x, x, x];
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            assert_eq!(*got, want, "{}({x:?})", OUTPUTS[i]);
            // The odd outputs keep the sign of the zero.
            if [0, 4, 8, 9, 10, 11].contains(&i) {
                assert_eq!(
                    got.approx_f64().is_sign_negative(),
                    x.approx_f64().is_sign_negative(),
                    "{}({x:?})",
                    OUTPUTS[i]
                );
            }
        }
    }
    assert_eq!(itj0y0(inf), (one, zero));
    let (j, y) = itj0y0(-inf);
    assert!(j == -one && y.is_nan());
    assert_eq!(it2j0y0(inf), (inf, zero));
    let (j, y) = it2j0y0(-inf);
    assert!(j == inf && y.is_nan());
    assert_eq!(iti0k0(inf), (inf, T::FRAC_PI_2()));
    let (i, k) = iti0k0(-inf);
    assert!(i == -inf && k.is_nan());
    assert_eq!(it2i0k0(inf), (inf, zero));
    let (i, k) = it2i0k0(-inf);
    assert!(i == inf && k.is_nan());
    let two_thirds = T::from_dd(2.0, 0.0) / T::from_dd(3.0, 0.0);
    assert_eq!(itairy(inf), (third, inf, two_thirds, zero));
    assert_eq!(itairy(-inf), (-two_thirds, zero, -third, -inf));
}

#[test]
fn special_values_of_both_types() {
    special_values::<f64>();
    #[cfg(feature = "xprec")]
    special_values::<xprec::Df64>();
}

/// The xsref rows whose own value is off by more than the row's tolerance, against mpmath
/// (`docs/upstream-issues.md`); found from the tables alone, before the library ran.
const XSREF_WRONG: [(&str, f64); 3] = [
    ("it2i0k0_i", -10.0),
    ("it2i0k0_i", 10.0),
    ("it2i0k0_k", 10.0),
];

#[test]
fn xsref_tables() {
    let mut wrong = Vec::new();
    for (i, name) in XSREF.iter().enumerate() {
        let rows = xsref_rows(name);
        assert!(rows.len() >= 4);
        let mut worst: f64 = 0.0;
        for r in &rows {
            let x = r.args[0];
            let got = outputs(x)[i];
            let Some(reference) = r.dd else {
                // Outside the domain: NaN in xsref too.
                assert!(
                    r.desired.is_nan() && got.is_nan(),
                    "{name}({x:e}) = {got:e}"
                );
                continue;
            };
            let bound = adjust_tolerance(r.tol);
            if extended_relative_error(reference.0, r.desired) <= bound {
                let ratio = extended_relative_error(got, r.desired) / bound;
                assert!(
                    ratio <= 1.0,
                    "{name}({x:e}) = {got:e}, xsref {:e}: {ratio}",
                    r.desired
                );
                worst = worst.max(ratio);
            } else {
                wrong.push((*name, x));
            }
            let e = error(i, x, got, reference);
            assert!(
                e <= 1.0,
                "{name}({x:e}) = {got:e}, mpmath {reference:?}: {e}"
            );
            #[cfg(feature = "xprec")]
            {
                let got = outputs(xprec::Df64::new(x))[i];
                let e = error(i, x, got, reference);
                assert!(
                    e <= 1.0,
                    "{name}({x:e}) = {got:?}, mpmath {reference:?}: {e}"
                );
            }
        }
        println!(
            "{name}: {} xsref rows, worst {worst:.3} of xsf's criterion",
            rows.len()
        );
    }
    assert_eq!(wrong, XSREF_WRONG);
}

#[test]
fn xsf_regression_cases() {
    // test_itj0y0.cpp, with its tolerances.
    for (x, j, y, tol) in [
        (10.0, 1.0670113039567368, 0.24129031832266684, 1e-11),
        (20.0, 1.0583788214211278, -0.1682159767721503, 1e-7),
        (30.0, 0.8842490888254749, 0.08822971194803665, 1e-11),
        (40.0, 1.1257761503599915, -0.008932466273627416, 1e-11),
        (50.0, 0.9014121225818346, -0.05481407100006349, 1e-11),
    ] {
        let got = itj0y0::<f64>(x);
        assert!(extended_relative_error(got.0, j) <= tol, "{x}: {got:?}");
        assert!(extended_relative_error(got.1, y) <= tol, "{x}: {got:?}");
    }
    // test_it2i0k0.cpp.
    for (x, i, k, tol) in [
        (30.0, 27486628817.36698, 6.780268362546424e-16, 1e-6),
        (40.0, 387326525512364.4, 2.0242046145399133e-20, 1e-7),
        (100.0, 1.090289679929662e+40, 4.588521432774676e-47, 1e-7),
        (
            300.0,
            1.4994738835332027e+126,
            1.2350782737918484e-134,
            1e-7,
        ),
    ] {
        let got = it2i0k0::<f64>(x);
        assert!(extended_relative_error(got.0, i) <= tol, "{x}: {got:?}");
        assert!(extended_relative_error(got.1, k) <= tol, "{x}: {got:?}");
    }
    // test_itairy.cpp, both cases.
    let inf = f64::INFINITY;
    for (x, want, tol) in [
        (
            0.001,
            [
                0.00035489864420070935,
                0.0006151507716503071,
                0.0003551574635749165,
                0.0006147024832417094,
            ],
            5e-16,
        ),
        (
            1.0,
            [
                0.2363173419171098,
                0.8727691167380082,
                0.4656739834670686,
                0.37300500963429495,
            ],
            5e-16,
        ),
        (
            4.0,
            [
                0.3328926453861221,
                48.21947526380343,
                0.47800749642926166,
                -0.05076005849528754,
            ],
            1e-12,
        ),
        (
            6.0,
            [
                0.33332945170523853,
                2838.369692679631,
                0.7326752562674856,
                -0.1303810644524539,
            ],
            1e-11,
        ),
        (
            8.5,
            [
                0.33333332966571266,
                1760815.3976228302,
                0.6673920742577031,
                -0.11303861602723536,
            ],
            1e-7,
        ),
        (
            9.0,
            [
                0.33333333253066366,
                7377921.170522001,
                0.5588197489447188,
                -0.010330373551680197,
            ],
            1e-7,
        ),
        (
            104.5,
            [
                0.3333333333333333,
                3.3773949845225984e+307,
                0.683625159831577,
                0.0032219271426297096,
            ],
            1e-12,
        ),
        (
            -104.5,
            [
                -0.683625159831577,
                -0.0032219271426297096,
                -0.3333333333333333,
                -3.3773949845225984e+307,
            ],
            1e-12,
        ),
        (1e205, [1.0 / 3.0, inf, 2.0 / 3.0, 0.0], 1e-12),
        (-1e205, [-2.0 / 3.0, 0.0, -1.0 / 3.0, -inf], 1e-12),
    ] {
        let (a, b, c, d) = itairy::<f64>(x);
        for (got, want) in [a, b, c, d].into_iter().zip(want) {
            // At 1e205 the values that tend to 0 are still about 1e-154.
            let ok = if want == 0.0 {
                got.abs() < 1e-150
            } else {
                extended_relative_error(got, want) <= tol
            };
            assert!(ok, "itairy({x:e}): {got:e}, want {want:e}");
        }
    }
}

/// The relative tolerance of the parity with SciPy 1.16.3, relative to
/// `max(|SciPy|, envelope)`; `None`: SciPy is not compared. Fixed before the first run of the
/// library from SciPy's own errors against the references (`--scipy-errors` of the generator):
/// about ten times the largest of each range, and nothing where SciPy is off by more than
/// `1e-3` (`docs/upstream-issues.md`).
fn scipy_tolerance(output: usize, x: f64) -> Option<f64> {
    let a = x.abs();
    // Below the normal range SciPy returns NaN, -inf or 0 for several outputs, and at 0 the
    // divergent integrals are +-1e300.
    if (a > 0.0 && a < 1e-300) || (a == 0.0 && (output == 3 || output == 7)) {
        return None;
    }
    // For x < 0 the Airy integrals change places: take the output at |x|.
    let output = if x < 0.0 && output >= 8 {
        8 + (output - 8 + 2) % 4
    } else {
        output
    };
    match output {
        // itj0y0: wrong above 20.
        0 if a <= 10.0 => Some(1e-13),
        0 if a <= 19.0 => Some(1e-8),
        1 if a <= 10.0 => Some(1e-11),
        1 if a <= 19.0 => Some(1e-8),
        0 | 1 => None,
        2 => Some(1e-10),
        3 if a <= 19.0 => Some(1e-9),
        3 => Some(1e-6),
        4 if a <= 19.0 => Some(1e-12),
        4 => Some(1e-6),
        5 => Some(1e-10),
        6 if a <= 30.0 => Some(1e-12),
        6 => Some(1e-3),
        // The integral of K0(t)/t: wrong above 12.
        7 if a <= 8.0 => Some(1e-8),
        7 if a <= 12.0 => Some(1e-5),
        7 => None,
        // The integral of Ai: specfun's two expansions meet badly between 4 and 9.25.
        8 if a <= 0.2 => Some(1e-10),
        8 if a <= 2.5 => Some(1e-5),
        8 if a <= 4.0 => Some(1e-4),
        8 if a <= 9.25 => None,
        8 => Some(1e-14),
        9 if a <= 9.25 => Some(1e-4),
        9 => Some(1e-7),
        10 => Some(1e-5),
        _ => Some(1e-3),
    }
}

#[test]
fn f64_agrees_with_scipy() {
    let mut checked = 0;
    for l in include_str!("data/bessel_integrals_scipy.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
    {
        let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
        assert_eq!(v.len(), 13);
        let x = v[0];
        for (i, got) in outputs::<f64>(x).into_iter().enumerate() {
            let scipy = v[1 + i];
            let Some(tol) = scipy_tolerance(i, x) else {
                continue;
            };
            checked += 1;
            if scipy.is_nan() {
                assert!(got.is_nan(), "{}({x}) = {got:e}, SciPy NaN", OUTPUTS[i]);
            } else {
                assert!(
                    got == scipy || (got - scipy).abs() <= tol * scipy.abs().max(envelope(i, x)),
                    "{}({x}) = {got:e}, SciPy {scipy:e}",
                    OUTPUTS[i]
                );
            }
        }
    }
    assert!(checked > 300);
}

/// The central difference of each output against its integrand.
fn derivatives<T: Real>(step: f64, tol: f64) {
    let airy = |t: f64| {
        let (ai, _, bi, _) = tsci_specials::complex::airy(Complex::new(t, 0.0));
        (ai.re, bi.re)
    };
    for x in [
        0.3, 0.9, 1.2, 1.7, 3.0, 7.0, 15.0, 17.0, 23.0, 27.0, 39.0, 41.0, 79.0, 81.0,
    ] {
        let h = step * f64::max(x, 1.0);
        let (plus, minus) = (
            outputs(T::from_dd(x + h, 0.0)),
            outputs(T::from_dd(x - h, 0.0)),
        );
        let width = T::from_dd(x + h, 0.0) - T::from_dd(x - h, 0.0);
        let j0 = tsci_specials::j0(x);
        let y0 = tsci_specials::y0(x);
        let i0 = tsci_specials::i0(x);
        let k0 = tsci_specials::k0(x);
        let (ai, bi) = airy(x);
        let (am, bm) = airy(-x);
        // The integrands, and the size that the error is compared with.
        let want = [
            (j0, x.sqrt().recip()),
            (y0, x.sqrt().recip()),
            ((1.0 - j0) / x, x.sqrt().recip() / x),
            (-y0 / x, x.sqrt().recip() / x),
            (i0, 0.0),
            (k0, 0.0),
            ((i0 - 1.0) / x, 0.0),
            (-k0 / x, 0.0),
            (ai, 0.0),
            (bi, 0.0),
            (am, x.powf(-0.25)),
            (bm, x.powf(-0.25)),
        ];
        for (i, (want, size)) in want.into_iter().enumerate() {
            let got = ((plus[i] - minus[i]) / width).approx_f64();
            // Where the integrand is small against the integral itself (K0, Ai, Ai'
            // exponentially), the difference quotient has its rounding error.
            let noise = 4.0 * T::epsilon().approx_f64() * plus[i].approx_f64().abs() / h;
            assert!(
                (got - want).abs() <= tol * want.abs().max(size) + noise,
                "d {}({x}) = {got:e}, integrand {want:e}",
                OUTPUTS[i]
            );
        }
    }
}

#[test]
fn derivatives_are_the_integrands() {
    // Truncation (h sqrt(x))²/6 for the functions that grow like exp(2/3 x^(3/2)), at most
    // 9e-9 relative at x = 81 with this step; rounding ε/h.
    derivatives::<f64>(3e-7, 1e-8);
    #[cfg(feature = "xprec")]
    derivatives::<xprec::Df64>(1e-9, 1e-9);
}
