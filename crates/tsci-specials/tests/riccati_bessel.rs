//! Riccati–Bessel functions `u_i = x j_i(x)`, `v_i = x y_i(x)` and derivatives (#102).
//!
//! * `f64` and `Df64` against the references of `scripts/gen_riccati_bessel_reference.py`, with
//!   the documented bound `(8 + i) ε M`; every order both as the last and as an inner element.
//! * The Wronskian `u v' - u' v = 1` at orders beyond the references.
//! * SciPy 1.16.3 parity where SciPy is defined.
//!
//! Only the `Df64` items are gated on `xprec`.

use tsci_specials::{riccati_jn, riccati_yn, Real};

const NAMES: [&str; 4] = ["u", "u'", "v", "v'"];
const EPS_F64: f64 = f64::EPSILON;
#[cfg(feature = "xprec")]
const EPS_DF64: f64 = EPS_F64 * EPS_F64;

/// `u_i, u_i', v_i, v_i'` from the arrays up to `n`.
fn at<T: Real>(i: usize, n: usize, x: T) -> [T; 4] {
    let ((u, du), (v, dv)) = (riccati_jn(n, x), riccati_yn(n, x));
    for a in [&u, &du, &v, &dv] {
        assert_eq!(a.len(), n + 1);
    }
    [u[i], du[i], v[i], dv[i]]
}

/// `|got - want|` over `tol scale` beyond `4 + n/x` smallest subnormals; infinite where one of the
/// two is not finite and they differ.
fn error<T: Real>(got: T, want: T, scale: f64, tol: f64, n: usize, x: f64) -> f64 {
    let (g, w) = (got.approx_f64(), want.approx_f64());
    if !g.is_finite() || !w.is_finite() {
        return if g == w { 0.0 } else { f64::INFINITY };
    }
    let floor = (4.0 + n as f64 / x) * f64::from_bits(1);
    let d = (got - want).abs().approx_f64();
    if d <= floor {
        0.0
    } else {
        (d - floor) / scale / tol
    }
}

fn compare<T: Real>(what: &str, eps: f64, words: usize, perturb: f64) -> Vec<String> {
    let mut fails = vec![];
    let mut worst = [(0.0, 0, 0.0); 4];
    let mut rows = 0;
    for l in include_str!("data/riccati_bessel.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
    {
        let r: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
        assert_eq!(r.len(), 15);
        let n = r[0] as usize;
        if words == 1 && r[2] != 0.0 {
            continue;
        }
        rows += 1;
        let x = T::from_dd(r[1], r[2]);
        for size in [n, n + 1, 2 * n + 40] {
            for (f, got) in at(n, size, x).into_iter().enumerate() {
                let (want, scale) = ((r[3 + 3 * f], r[4 + 3 * f]), r[5 + 3 * f]);
                let got = if perturb == 0.0 {
                    got
                } else {
                    got + got * T::from_dd(perturb, 0.0)
                };
                let tol = eps * (8.0 + n as f64);
                let e = error(got, T::from_dd(want.0, want.1), scale, tol, n, r[1]);
                if e > worst[f].0 {
                    worst[f] = (e, n, r[1]);
                }
                if e.is_nan() || e > 1.0 {
                    fails.push(format!(
                        "{} n = {n} of {size}, x = {:e}: got {got:?}, want {:e}: {e:e} of the tolerance",
                        NAMES[f], r[1], want.0
                    ));
                }
            }
        }
    }
    assert!(rows > 900, "{what}: only {rows} rows");
    println!("{what}: {rows} rows; worst (fraction of the tolerance, n, x): {worst:?}");
    fails
}

#[test]
fn f64_matches_reference() {
    let fails = compare::<f64>("f64", EPS_F64, 1, 0.0);
    assert!(fails.is_empty(), "{} {}", fails.len(), fails.join("\n"));
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_reference() {
    let fails = compare::<xprec::Df64>("Df64", EPS_DF64, 2, 0.0);
    assert!(fails.is_empty(), "{} {}", fails.len(), fails.join("\n"));
}

#[test]
fn comparison_rejects_wrong_results() {
    let fails = compare::<f64>("f64 with an error of 1e-14", EPS_F64, 1, 1e-14);
    for name in NAMES {
        assert!(fails.iter().any(|f| f.starts_with(&format!("{name} "))));
    }
    assert!(error(0.0, 1e-300, 1e-300, 1e-14, 1, 1.0) > 1.0);
    assert!(error(f64::INFINITY, 1e308, 1e308, 1e-14, 1, 1.0) > 1.0);
    assert!(error(f64::NAN, 1.0, 1.0, 1e-14, 1, 1.0) > 1.0);
}

/// `u v' - u' v = 1` for every order of one array, relative to the size of the products.
fn wronskian<T: Real>(eps: f64) {
    for (n, x) in [
        (20_000, 9_000.3),
        (20_000, 25_000.7),
        (300, 0.01),
        (50, 1e15),
    ] {
        let x = T::from_dd(x, 0.0);
        let ((u, du), (v, dv)) = (riccati_jn(n, x), riccati_yn(n, x));
        let mut checked = 0;
        for i in 0..=n {
            if v[i].is_infinite() || dv[i].is_infinite() || u[i].abs() < T::from_dd(1e-250, 0.0) {
                continue;
            }
            checked += 1;
            let (p, q) = (u[i] * dv[i], du[i] * v[i]);
            let w = (p - q - T::one()).abs().approx_f64();
            // The errors of the function and of its derivative, in units of the moduli.
            let size = ((u[i].abs() + du[i].abs()) * (v[i].abs() + dv[i].abs())).approx_f64();
            let tol = 4.0 * (8.0 + i as f64) * eps * size.max(1.0);
            assert!(w <= tol, "i = {i}, x = {x:?}: {w:e} > {tol:e}");
        }
        assert!(checked > 40);
    }
}

#[test]
fn wronskian_of_long_arrays() {
    wronskian::<f64>(EPS_F64);
    #[cfg(feature = "xprec")]
    wronskian::<xprec::Df64>(EPS_DF64);
}

fn special_values<T: Real>() {
    let (zero, one, inf) = (T::zero(), T::one(), T::infinity());
    for x in [zero, -zero] {
        assert_eq!(
            riccati_jn(3, x),
            (vec![zero; 4], vec![one, zero, zero, zero])
        );
        assert_eq!(
            riccati_yn(3, x),
            (vec![-one, -inf, -inf, -inf], vec![zero, inf, inf, inf])
        );
    }
    for x in [inf, -inf, T::nan()] {
        for (values, derivatives) in [riccati_jn(2, x), riccati_yn(2, x)] {
            assert_eq!((values.len(), derivatives.len()), (3, 3));
            assert!(values.iter().chain(&derivatives).all(|v| v.is_nan()));
        }
    }
    // u_i(-x) = (-1)^(i+1) u_i(x), v_i(-x) = (-1)^i v_i(x).
    let signed = |keep: bool, v: T| if keep { v } else { -v };
    for x in [1e-200, 0.3, 7.5, 60.0] {
        let x = T::from_dd(x, 0.0);
        for i in 0..=30 {
            let (p, m) = (at(i, 30, x), at(i, 30, -x));
            let odd = i % 2 == 1;
            for (f, keep) in [odd, !odd, !odd, odd].into_iter().enumerate() {
                assert_eq!(m[f], signed(keep, p[f]), "{} i = {i}, x = {x:?}", NAMES[f]);
            }
        }
    }
    // Overflow stays infinite in the higher orders; no NaN from the recurrence.
    let (u, du) = riccati_jn(400, T::from_dd(5e-324, 0.0));
    assert!(u[2..].iter().chain(&du[2..]).all(|&v| v == zero));
    let (v, dv) = riccati_yn(400, T::from_dd(0.1, 0.0));
    assert!(v[250..].iter().all(|&v| v == -inf) && dv[250..].iter().all(|&v| v == inf));
}

#[test]
fn special_values_and_reflection() {
    special_values::<f64>();
    #[cfg(feature = "xprec")]
    special_values::<xprec::Df64>();
}

#[test]
fn f64_agrees_with_scipy() {
    let (mut worst, mut checked) = (0.0, 0);
    for l in include_str!("data/riccati_bessel_scipy.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
    {
        let r: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
        let (n, x) = (r[0] as usize, r[1]);
        for (f, got) in at(n, 12, x).into_iter().enumerate() {
            // For x < 0 SciPy's riccati_yn returns the stand-ins for x = 0 (docs/upstream-issues.md).
            if f >= 2 && x < 0.0 {
                assert!([-1.0, 0.0, 1e300].contains(&r[2 + f]) || r[2 + f] == -1e300);
                continue;
            }
            checked += 1;
            // The functions oscillate with amplitude about 1 for x > n.
            let amplitude = if x.abs() > n as f64 { 1.0 } else { 0.0 };
            let e = (got - r[2 + f]).abs() / r[2 + f].abs().max(amplitude);
            assert!(
                e <= 1e-12,
                "{} n = {n}, x = {x}: {got:e}, SciPy {:e}: {e:e}",
                NAMES[f],
                r[2 + f]
            );
            worst = f64::max(worst, e);
        }
    }
    assert_eq!(checked, 13 * 8 * 6);
    println!("SciPy: {checked} values, worst relative difference {worst:e}");
}
