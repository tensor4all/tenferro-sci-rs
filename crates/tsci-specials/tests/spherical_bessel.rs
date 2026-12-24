//! Spherical Bessel functions `j_n`, `y_n`, `i_n`, `k_n` and derivatives (#13).
//!
//! * `f64` and `Df64` against the references of
//!   `scripts/gen_spherical_bessel_reference.py` ([`tolerance`], fixed by the
//!   documented contract, not by the measured errors).
//! * Orders far beyond the references by the cross products (DLMF 10.50.1-2).
//! * SciPy 1.16.3 parity on ordinary arguments of both signs.
//! * xsf's real-valued regression cases (`tests/xsf_tests/test_sph_bessel.cpp`
//!   at `31177fd9a458539cf05c04d215341245d0245e53`, BSD-3-Clause, see
//!   `LICENSE-BSD-3-Clause-xsf`) with their tolerances.
//!
//! Only the `Df64` items are gated on `xprec`. The reference tests print their
//! worst errors (`cargo test --test spherical_bessel -- --nocapture`).

use tsci_specials::{
    spherical_in, spherical_in_derivative, spherical_jn, spherical_jn_derivative, spherical_kn,
    spherical_kn_derivative, spherical_yn, spherical_yn_derivative, Real,
};

type Function<T> = fn(i64, T) -> T;

const NAMES: [&str; 8] = ["j", "j'", "y", "y'", "i", "i'", "k", "k'"];

fn functions<T: Real>() -> [Function<T>; 8] {
    [
        spherical_jn,
        spherical_jn_derivative,
        spherical_yn,
        spherical_yn_derivative,
        spherical_in,
        spherical_in_derivative,
        spherical_kn,
        spherical_kn_derivative,
    ]
}

/// The documented bound of function `f` in units of `ε`: relative for `i`, `k`,
/// relative to the modulus for `j`, `y`.
fn tolerance(f: usize, n: i64) -> f64 {
    if f < 4 {
        8.0 + n.min(16_384) as f64
    } else if n <= 1000 {
        8.0 + n as f64
    } else {
        8.0
    }
}

/// `|got - want|` over `tol scale` plus `4 + n/x` smallest subnormals; infinite
/// where one of the two is not finite and they differ.
fn error<T: Real>(got: T, want: T, scale: f64, tol: f64, n: i64, x: f64) -> f64 {
    let (g, w) = (got.approx_f64(), want.approx_f64());
    if !g.is_finite() || !w.is_finite() {
        return if g == w { 0.0 } else { f64::INFINITY };
    }
    let units = 4.0 + n as f64 / x;
    let floor = units * f64::from_bits(1);
    let d = (got - want).abs().approx_f64();
    if d <= floor {
        0.0
    } else {
        (d - floor) / scale / tol
    }
}

struct Row {
    n: i64,
    x: (f64, f64),
    /// Value (two words) and scale per function.
    refs: [((f64, f64), f64); 8],
}

fn reference() -> Vec<Row> {
    include_str!("data/spherical_bessel.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| {
            let (n, rest) = l.split_once(',').unwrap();
            let mut v = rest.split(',').map(|s| s.parse::<f64>().unwrap());
            let mut next = || v.next().unwrap();
            let x = (next(), next());
            let refs = core::array::from_fn(|f| {
                let r = (next(), next());
                (r, if f < 4 { next() } else { r.0.abs() })
            });
            assert!(v.next().is_none(), "{l}");
            Row {
                n: n.parse().unwrap(),
                x,
                refs,
            }
        })
        .collect()
}

/// Every reference row that `T` represents, through the public functions with a
/// relative perturbation `perturb` of the result. Returns the failures.
fn compare<T: Real>(what: &str, eps: f64, words: usize, perturb: f64) -> Vec<String> {
    let mut fails = vec![];
    let mut worst = [(0.0, 0, 0.0); 8];
    let mut rows = 0;
    for r in reference() {
        if words == 1 && r.x.1 != 0.0 {
            continue;
        }
        rows += 1;
        let x = T::from_dd(r.x.0, r.x.1);
        for (f, function) in functions::<T>().iter().enumerate() {
            let ((hi, lo), scale) = r.refs[f];
            let got = function(r.n, x);
            let got = if perturb == 0.0 {
                got
            } else {
                got + got * T::from_dd(perturb, 0.0)
            };
            let e = error(
                got,
                T::from_dd(hi, lo),
                scale,
                eps * tolerance(f, r.n),
                r.n,
                r.x.0,
            );
            if e > worst[f].0 {
                worst[f] = (e, r.n, r.x.0);
            }
            if e.is_nan() || e > 1.0 {
                fails.push(format!(
                    "{} n = {}, x = {:e}: got {got:?}, want {hi:e}: {e:e} of the tolerance",
                    NAMES[f], r.n, r.x.0
                ));
            }
        }
    }
    assert!(rows > 1000, "{what}: only {rows} rows");
    println!("{what}: {rows} rows; worst (fraction of the tolerance, n, x):");
    for (name, w) in NAMES.iter().zip(worst) {
        println!("  {name:2} {w:?}");
    }
    fails
}

const EPS_F64: f64 = f64::EPSILON;
#[cfg(feature = "xprec")]
const EPS_DF64: f64 = EPS_F64 * EPS_F64;

#[test]
fn f64_matches_reference() {
    let fails = compare::<f64>("f64", EPS_F64, 1, 0.0);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_reference() {
    let fails = compare::<xprec::Df64>("Df64", EPS_DF64, 2, 0.0);
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn comparison_rejects_wrong_results() {
    // Every function at every small order is caught by an error of 1e-14 somewhere.
    let fails = compare::<f64>("f64 with an error of 1e-14", EPS_F64, 1, 1e-14);
    for name in NAMES {
        assert!(
            fails.iter().any(|f| f.starts_with(&format!("{name} "))),
            "{name}"
        );
    }
    let tiny = f64::from_bits(100);
    assert!(error(0.0, tiny, tiny, 1e-14, 1, 1.0) > 1.0);
    assert!(error(f64::INFINITY, 1e308, 1e308, 1e-14, 1, 1.0) > 1.0);
    assert!(error(f64::NAN, 1.0, 1.0, 1e-14, 1, 1.0) > 1.0);
    assert!(error(1.0, f64::INFINITY, 1.0, 1e-14, 1, 1.0) > 1.0);
}

/// `j_(n+1) y_n - j_n y_(n+1) = 1/x²` and `i_n k_(n+1) + i_(n+1) k_n = π/(2x²)`, relative to `eps`.
fn cross_products<T: Real>(eps: f64) {
    for n in [
        1_000_000_i64,
        1_000_000_000,
        1_000_000_000_000,
        (1 << 52) - 2,
    ] {
        let nf = n as f64;
        for r in [0.999_999, 1.0, 1.5, 7.0] {
            let x = T::from_dd(nf * r, 0.0);
            let (j, j1) = (spherical_jn(n, x), spherical_jn(n + 1, x));
            let (y, y1) = (spherical_yn(n, x), spherical_yn(n + 1, x));
            if j == T::zero() {
                assert!(
                    r < 1.0 && y == T::neg_infinity(),
                    "n = {n}, x = {x:?}: {y:?}"
                );
                continue;
            }
            let w = ((j1 * y - j * y1) * x * x - T::one()).abs().approx_f64();
            // The bound of each factor, and the size of the products over their difference.
            let size = ((j1 * y).abs() + (j * y1).abs()) * x * x;
            let tol = 4.0 * 16_392.0 * eps * size.approx_f64().max(1.0);
            assert!(w <= tol, "j, y at n = {n}, x = {x:?}: {w:e} > {tol:e}");
        }
        // In range only next to `x = 0.6627 n`, where the exponents cancel.
        let x = T::from_dd(nf * 0.662_743_419_349_181_6, 0.0);
        let (i, i1) = (spherical_in(n, x), spherical_in(n + 1, x));
        let (k, k1) = (spherical_kn(n, x), spherical_kn(n + 1, x));
        let p = (i * k1 + i1 * k) * x * x / T::FRAC_PI_2();
        let e = (p - T::one()).abs().approx_f64();
        assert!(e <= 32.0 * eps, "i, k at n = {n}: {e:e}");
    }
}

#[test]
fn cross_products_at_huge_orders() {
    cross_products::<f64>(EPS_F64);
    #[cfg(feature = "xprec")]
    cross_products::<xprec::Df64>(EPS_DF64);
}

fn special_values<T: Real>() {
    let v = |x: f64| T::from_dd(x, 0.0);
    let inf = T::infinity();
    let zero = T::zero();
    for f in functions::<T>() {
        assert!(f(-1, v(1.0)).is_nan());
        assert!(f(i64::MIN, zero).is_nan());
        for n in [0, 1, 5, 2000, 20_000] {
            assert!(f(n, T::nan()).is_nan());
        }
    }
    for n in [0, 1, 2, 3, 2000, 20_000, i64::MAX] {
        let odd = n % 2 == 1;
        for z in [zero, -zero] {
            let at_0 = |m: i64, value: T| if n == m { value } else { zero };
            let third = T::one() / v(3.0);
            assert_eq!(spherical_jn(n, z), at_0(0, T::one()));
            assert_eq!(spherical_in(n, z), at_0(0, T::one()));
            assert_eq!(spherical_jn_derivative(n, z), at_0(1, third));
            assert_eq!(spherical_in_derivative(n, z), at_0(1, third));
            assert_eq!(spherical_yn(n, z), -inf);
            assert_eq!(spherical_yn_derivative(n, z), inf);
            assert_eq!(spherical_kn(n, z), inf);
            assert_eq!(spherical_kn_derivative(n, z), -inf);
        }
        for x in [inf, -inf] {
            assert_eq!(spherical_jn(n, x), zero);
            assert_eq!(spherical_jn_derivative(n, x), zero);
            assert_eq!(spherical_yn(n, x), zero);
            assert_eq!(spherical_yn_derivative(n, x), zero);
        }
        assert_eq!(spherical_in(n, inf), inf);
        assert_eq!(spherical_in(n, -inf), if odd { -inf } else { inf });
        assert_eq!(spherical_in_derivative(n, inf), inf);
        assert_eq!(
            spherical_in_derivative(n, -inf),
            if odd { inf } else { -inf }
        );
        assert_eq!(spherical_kn(n, inf), zero);
        assert_eq!(spherical_kn(n, -inf), -inf);
        assert_eq!(spherical_kn_derivative(n, inf), zero);
        assert_eq!(spherical_kn_derivative(n, -inf), inf);
    }
    // The order limit of j and y; i and k have none, and the work does not grow with n.
    for n in [1 << 52, i64::MAX] {
        assert_eq!(spherical_jn(n, v(1.0)), zero);
        assert_eq!(spherical_jn_derivative(n, v(1.0)), zero);
        assert_eq!(spherical_yn(n, v(1.0)), -inf);
        assert_eq!(spherical_yn_derivative(n, v(1.0)), inf);
        for x in [1e18, 1e300] {
            assert!(spherical_jn(n, v(x)).is_nan());
            assert!(spherical_jn_derivative(n, v(x)).is_nan());
            assert!(spherical_yn(n, v(x)).is_nan());
            assert!(spherical_yn_derivative(n, v(x)).is_nan());
        }
        assert_eq!(spherical_in(n, v(1.0)), zero);
        assert_eq!(spherical_in(n, v(1e300)), inf);
        assert_eq!(spherical_in_derivative(n, v(1e300)), inf);
        assert_eq!(spherical_kn(n, v(1.0)), inf);
        assert_eq!(spherical_kn(n, v(1e300)), zero);
    }
}

#[test]
fn special_values_and_domain() {
    special_values::<f64>();
    #[cfg(feature = "xprec")]
    special_values::<xprec::Df64>();
}

/// Large orders at tiny `x`, where `n/x` overflows and `j_n`, `i_n` underflow.
fn large_orders_at_tiny_arguments<T: Real>() {
    let inf = T::infinity();
    for n in [1000, 1001, 16_384, 16_385, 1 << 52, i64::MAX] {
        for x in [5e-324, 1e-306, 1e-290] {
            let x = T::from_dd(x, 0.0);
            for x in [x, -x] {
                assert_eq!(spherical_jn_derivative(n, x), T::zero(), "j' {n} {x:?}");
                assert_eq!(spherical_in_derivative(n, x), T::zero(), "i' {n} {x:?}");
            }
            assert_eq!(spherical_yn_derivative(n, x), inf, "y' {n} {x:?}");
            assert_eq!(spherical_kn_derivative(n, x), -inf, "k' {n} {x:?}");
            let odd = n % 2 == 1;
            let want = if odd { inf } else { -inf };
            assert_eq!(spherical_kn_derivative(n, -x), want, "k' {n} {:?}", -x);
        }
    }
}

#[test]
fn derivatives_of_large_orders_at_tiny_arguments() {
    large_orders_at_tiny_arguments::<f64>();
    #[cfg(feature = "xprec")]
    large_orders_at_tiny_arguments::<xprec::Df64>();
}

fn reflection<T: Real>() {
    for n in [0, 1, 2, 7, 1000, 1001, 16_384] {
        for r in [0.3, 0.66, 1.0, 2.5] {
            let x = T::from_dd((n as f64 + 0.5) * r, 0.0);
            let even = n % 2 == 0;
            // `v` or `-v` (a double-double product with an infinity is NaN).
            let keep = |keep: bool, v: T| if keep { v } else { -v };
            assert_eq!(spherical_jn(n, -x), keep(even, spherical_jn(n, x)));
            assert_eq!(spherical_yn(n, -x), keep(!even, spherical_yn(n, x)));
            assert_eq!(spherical_in(n, -x), keep(even, spherical_in(n, x)));
            assert_eq!(
                spherical_jn_derivative(n, -x),
                keep(!even, spherical_jn_derivative(n, x))
            );
            assert_eq!(
                spherical_yn_derivative(n, -x),
                keep(even, spherical_yn_derivative(n, x))
            );
            assert_eq!(
                spherical_in_derivative(n, -x),
                keep(!even, spherical_in_derivative(n, x))
            );
            // k_n(-x) = -π i_n(x) - (-1)^n k_n(x).
            let (i, k) = (spherical_in(n, x), spherical_kn(n, x));
            // (Where `π i_n'` does not overflow either.)
            if i < T::from_dd(1e300, 0.0) && k < T::from_dd(1e300, 0.0) {
                assert_eq!(spherical_kn(n, -x), -(T::PI() * i + keep(even, k)));
                let (i, k) = (spherical_in_derivative(n, x), spherical_kn_derivative(n, x));
                assert_eq!(spherical_kn_derivative(n, -x), T::PI() * i + keep(even, k));
            }
        }
    }
}

#[test]
fn negative_arguments() {
    reflection::<f64>();
    #[cfg(feature = "xprec")]
    reflection::<xprec::Df64>();
}

#[test]
fn f64_agrees_with_scipy() {
    let mut worst = (0.0, String::new());
    let mut checked = 0;
    for l in include_str!("data/spherical_bessel_scipy.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
    {
        let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
        let (n, x) = (v[0] as i64, v[1]);
        for (f, function) in functions::<f64>().iter().enumerate() {
            let (got, scipy) = (function(n, x), v[2 + f]);
            checked += 1;
            // SciPy 1.16.3 forms inf - inf or inf/inf for some derivatives at 0 (fixed in xsf since,
            // gh-373) and at infinity; `special_values_and_domain` checks these.
            // At -0 it divides an infinity by -0, whose sign is not the one-sided limit for every
            // order; here a zero of either sign is +0.
            let negative_zero = x == 0.0 && x.is_sign_negative() && scipy.is_infinite();
            let undefined = scipy.is_nan() && (x == 0.0 || x.is_infinite());
            if f % 2 == 1 && (undefined || negative_zero) {
                continue;
            }
            if got == scipy {
                continue;
            }
            // j and y oscillate with the amplitude 1/x for x > n; the terms of k at x < 0 cancel.
            let amplitude = if f < 4 && x.abs() > n as f64 {
                1.0 / x.abs()
            } else if f >= 6 && x < 0.0 {
                functions::<f64>()[f](n, -x).abs()
            } else {
                0.0
            };
            let e = (got - scipy).abs() / scipy.abs().max(amplitude);
            assert!(
                e <= 1e-12,
                "{} n = {n}, x = {x}: {got:e}, SciPy {scipy:e}: {e:e}",
                NAMES[f]
            );
            if e > worst.0 {
                worst = (e, format!("{} n = {n}, x = {x}", NAMES[f]));
            }
        }
    }
    assert!(checked > 1000);
    println!("SciPy: {checked} values, worst relative difference {worst:?}");
}

/// xsf's error metric (`extended_relative_error`) for a finite nonzero reference.
fn assert_close(what: &str, got: f64, want: f64, rtol: f64) {
    let e = (got / want - 1.0).abs();
    assert!(
        e <= rtol,
        "{what}: {got:e}, xsf's reference {want:e}: {e:e}"
    );
}

#[test]
#[allow(clippy::excessive_precision)] // xsf's digits
fn xsf_reflection_cases() {
    // (function, n, value at 5, value at -5)
    for (f, n, at_5, at_minus_5) in [
        (0, 10, 0.00040734424424946041, 0.00040734424424946041),
        (0, 7, 0.017902778177989527, -0.017902778177989527),
        (1, 10, 0.00072194237812414795, -0.00072194237812414795),
        (1, 7, 0.01932245477463754818, 0.01932245477463754818),
        (2, 10, -26.656114405718699, 26.656114405718699),
        (2, 7, -1.0273946388125984, -1.0273946388125984),
        (3, 10, 50.954006758163679, 50.954006758163679),
        (3, 7, 1.1254238507300277, -1.1254238507300277),
        (4, 10, 0.0012094137020295749, 0.0012094137020295749),
        (4, 7, 0.078331543637981051, -0.078331543637981051),
        (5, 10, 0.0026711531494343957, -0.0026711531494343957),
        (5, 7, 0.13113465531202099, 0.13113465531202099),
        (6, 10, 11.162178171949055, -11.165977657150502),
        (6, 7, 0.22221361309239493, -0.023872188945034639),
        (7, 10, -27.299149693641313, -27.290758018530437),
        (7, 7, -0.43011979527682201, 0.84209146503609691),
    ] {
        let function = functions::<f64>()[f];
        assert_close(NAMES[f], function(n, 5.0), at_5, 1e-14);
        assert_close(NAMES[f], function(n, -5.0), at_minus_5, 1e-14);
    }
}

#[test]
fn xsf_range_cases() {
    for (n, x, want) in [
        (1, 1.166e-222, 3.886666666666666e-223),
        (2, 1e-150, 6.666666666666666e-302),
        (1, 1e-300, 3.3333333333333334e-301),
    ] {
        assert_close("j", spherical_jn(n, x), want, 1e-15);
    }
    for (n, x, want) in [(2, 7.5e-179, 1e-179), (3, -1e-110, 2.857142857142857e-222)] {
        assert_close("j'", spherical_jn_derivative(n, x), want, 1e-15);
        assert_close("i'", spherical_in_derivative(n, x), want, 1e-15);
    }
    for (n, x, want, rtol) in [
        (1, 1e-50, 3.333333333333333e-51, 1e-14),
        (100, 0.1, 7.463271153267418e-290, 1e-10),
        (10, 5.2250558491838786e-27, 1.10313444760931e-273, 1e-14),
        (3, 1e-50, 9.523809523809524e-153, 1e-14),
        (10, 1e-29, 7.273091945557419e-301, 1e-8),
        (20, 1e-14, 7.625979004892142e-306, 1e-8),
        (200, 5.0, 3.168106195219311e-297, 1e-10),
        (1, 1e-300, 3.3333333333333334e-301, 1e-14),
        (1, -1e-300, -3.3333333333333334e-301, 1e-14),
        (2, 1e-150, 6.666666666666667e-302, 1e-14),
    ] {
        assert_close("i", spherical_in(n, x), want, rtol);
    }
    let inf = f64::INFINITY;
    assert_eq!(spherical_yn_derivative(8, 7e-46), inf);
    assert_eq!(spherical_yn_derivative(7, -7e-46), -inf);
    assert_eq!(spherical_yn_derivative(1, 0.0), inf);
    assert_eq!(spherical_yn(2, 5e-324), -inf);
    assert_eq!(spherical_yn(2, -5e-324), inf);
    assert_eq!(spherical_yn(3, 1e-310), -inf);
    assert_eq!(spherical_yn_derivative(2, 5e-324), inf);
    assert_eq!(spherical_yn_derivative(i64::MAX, 1.0), inf);
    assert_eq!(spherical_yn_derivative(i64::MAX, -1.0), -inf);
    let k = spherical_kn_derivative(i64::MAX, inf);
    assert!(k == 0.0 && k.is_sign_negative());
}
