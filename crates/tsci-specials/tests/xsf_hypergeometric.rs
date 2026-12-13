//! Regression tests for the real hypergeometric functions, ported from SciPy's xsf
//! (`tests/xsf_tests/test_hyp2f1.cpp`, `test_hyperu.cpp`, `test_hyp0f1.cpp`, the real cases of
//! `test_hypergeometric.cpp`, and `tests/scipy_special_tests/test_hyp2f1.cpp`,
//! `test_hyp1f1.cpp` at commit `31177fd9a458539cf05c04d215341245d0245e53`).
//!
//! `hyp0f1` is provided for `x <= 0` (the real-order Bessel `J`); xsf's cases with `x > 0` need
//! the real-order `I_v` (issue #13) and are in separate `#[ignore]`d tests. The complex cases of
//! `test_hyp0f1.cpp` and its `float` overloads are not ported.
//!
//! The xsf sources are BSD-3-Clause licensed; see `LICENSE-BSD-3-Clause-xsf` in this crate.
//! Reference values, tolerances and regression-issue comments are kept as in xsf. Every case
//! runs for `f64` and, with the `xprec` feature (opt-in, off by default), for `xprec::Df64`
//! with the same tolerance (the `Df64` result rounded to its high word). Complex cases and
//! the table tests (`tests/xsref.rs` has the real tables) are not ported; the grid of the
//! gh-15650 sanity test is 40 x 40 instead of 500 x 500 (the same `linspace` ranges) to keep
//! the suite fast.

// Reference values keep the digits xsf's tests give them.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

use tsci_specials::Real;
#[cfg(feature = "xprec")]
use xprec::Df64;

/// Test-only bridge between `f64` references and the generic `Real` types.
trait Num: Real {
    const NAME: &'static str;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Num for f64 {
    const NAME: &'static str = "f64";
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
}

#[cfg(feature = "xprec")]
impl Num for Df64 {
    const NAME: &'static str = "Df64";
    fn from_f64(x: f64) -> Self {
        Df64::from(x)
    }
    fn to_f64(self) -> f64 {
        self.hi()
    }
}

/// xsf's `extended_absolute_error` for real `T = f64`.
fn extended_absolute_error(actual: f64, desired: f64) -> f64 {
    if actual == desired || (actual.is_nan() && desired.is_nan()) {
        return 0.0;
    }
    if desired.is_nan() || actual.is_nan() {
        // Expected NaN but got non-NaN (or vice versa): infinite error.
        return f64::INFINITY;
    }
    // max_float * 2**-digits = ulp(max_float)
    let ulp = 2.0_f64.powf(-(f64::MANTISSA_DIGITS as f64)) * f64::MAX;
    if actual.is_infinite() {
        // Do not penalize early overflow too harshly: compare with the
        // mythical value nextafter(max_float).
        let sgn = 1.0_f64.copysign(actual);
        return ((sgn * f64::MAX - desired) + sgn * ulp).abs();
    }
    if desired.is_infinite() {
        let sgn = 1.0_f64.copysign(desired);
        return ((sgn * f64::MAX - actual) + sgn * ulp).abs();
    }
    (actual - desired).abs()
}

/// xsf's `extended_relative_error` for real `T = f64`.
fn extended_relative_error(actual: f64, desired: f64) -> f64 {
    let abs_error = extended_absolute_error(actual, desired);
    let abs_desired = if desired == 0.0 {
        // Normalize by the smallest subnormal instead of zero.
        f64::from_bits(1)
    } else if desired.is_infinite() {
        f64::MAX
    } else if desired.is_nan() {
        // extended_relative_error(nan, nan) = 0, infinite if only one is NaN.
        1.0
    } else {
        desired.abs()
    };
    abs_error / abs_desired
}

/// `numpy.linspace(start, end, n)` as in xsf's `linspace`.
fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    match n {
        0 => Vec::new(),
        1 => vec![start],
        _ => {
            let step = (end - start) / (n - 1) as f64;
            let mut xs: Vec<f64> = (0..n).map(|i| start + i as f64 * step).collect();
            xs[n - 1] = end;
            xs
        }
    }
}

/// Runs a case for `f64` and, with `xprec`, for `Df64`.
macro_rules! for_both {
    ($f:ident) => {{
        $f::<f64>();
        #[cfg(feature = "xprec")]
        $f::<Df64>();
    }};
}

fn check<T: Num>(what: &str, out: T, desired: f64, rtol: f64) {
    let out = out.to_f64();
    let error = extended_relative_error(out, desired);
    assert!(
        error <= rtol,
        "[{}] {what}: out={out:e}, desired={desired:e}, error={error:e}, rtol={rtol:e}",
        T::NAME
    );
}

// ------------------------------------------------------------------ hyp2f1

fn hyp2f1_b_minus_a<T: Num>() {
    // Regression test for gh-460 (xsf): hyp2f1(n, -n, c, x) lost all digits because `a` and
    // `b` were not swapped. Values: float(mpmath.hyp2f1(a, -a, c, x)) with mpmath.mp.dps = 50.
    let cases = [
        (195.0, -195.0, 1.0, 0.9, -0.019154323187421253),
        (13.0, -13.0, 0.5, 0.9, 0.4895143985151992),
        (195.0, -195.0, -200.5, 0.01, 6.722964015601578),
    ];
    for (a, b, c, x, desired) in cases {
        let out = tsci_specials::hyp2f1(
            T::from_f64(a),
            T::from_f64(b),
            T::from_f64(c),
            T::from_f64(x),
        );
        // xsf's tolerance for these three cases.
        check(&format!("hyp2f1({a}, {b}, {c}, {x})"), out, desired, 1e-12);
    }
}

#[test]
fn hyp2f1_b_minus_a_test() {
    for_both!(hyp2f1_b_minus_a);
}

fn hyp2f1_minus_one<T: Num>() {
    // hyp2f1(-1, b, c, z) = 1 - (b/c) z (gh-4446): the 41^3 grid of xsf's test.
    let rtol = 1e-14;
    let atol = 1e-14;
    let values = linspace(-10.0, 10.0, 41);
    for &b in &values {
        for &c in &values {
            if c == 0.0 {
                continue;
            }
            for &z in &values {
                let expected = 1.0 - (b / c) * z;
                let result = tsci_specials::hyp2f1(
                    T::from_f64(-1.0),
                    T::from_f64(b),
                    T::from_f64(c),
                    T::from_f64(z),
                )
                .to_f64();
                // Absolute below `atol`, relative above it (xsf's test: `rtol` and `atol` apply to
                // the error of their own kind).
                let (error, tol) = if expected.abs() < atol {
                    ((result - expected).abs(), atol)
                } else {
                    (extended_relative_error(result, expected), rtol)
                };
                assert!(
                    error <= tol,
                    "[{}] hyp2f1(-1, {b}, {c}, {z}) = {result:e}, expected {expected:e}, error {error:e}",
                    T::NAME
                );
            }
        }
    }
}

#[test]
fn hyp2f1_minus_one_test() {
    for_both!(hyp2f1_minus_one);
}

fn hyp2f1_nan<T: Num>() {
    // gh-94 (real part): nan arguments give nan.
    let nan = T::from_f64(f64::NAN);
    assert!(tsci_specials::hyp2f1(nan, nan, nan, nan).to_f64().is_nan());
    assert!(tsci_specials::hyp1f1(nan, nan, nan).to_f64().is_nan());
}

#[test]
fn hyp2f1_nan_test() {
    for_both!(hyp2f1_nan);
}

// ------------------------------------------------------------------ hyp1f1

fn hyp1f1_tiny_a_and_b<T: Num>() {
    // Regression test for gh-454 (real cases): the series rounded `a + j - 1.0` and `b + j - 1.0`.
    // Values: float(mpmath.hyp1f1(a, b, x)) with mpmath.mp.dps = 50.
    let cases = [
        (1e-17, 2e-17, 1.0, 1.8591409142295225),
        (0.5, 1e-10, 2.0, 49777855912.16767),
    ];
    for (a, b, x, desired) in cases {
        let out = tsci_specials::hyp1f1(T::from_f64(a), T::from_f64(b), T::from_f64(x));
        check(&format!("hyp1f1({a:e}, {b:e}, {x})"), out, desired, 1e-14);
    }
}

#[test]
fn hyp1f1_tiny_a_and_b_test() {
    for_both!(hyp1f1_tiny_a_and_b);
}

// ------------------------------------------------------------------ hyperu

fn hyperu_negative_x<T: Num>() {
    for a in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        for b in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            for x in linspace(-100.0, -1.0, 10) {
                let r = tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(x));
                assert!(
                    r.to_f64().is_nan(),
                    "[{}] hyperu({a}, {b}, {x}) = {r:?}",
                    T::NAME
                );
            }
        }
    }
    let r = tsci_specials::hyperu(T::from_f64(f64::NAN), T::from_f64(1.0), T::from_f64(-1.0));
    assert!(r.to_f64().is_nan());
}

#[test]
fn hyperu_negative_x_test() {
    for_both!(hyperu_negative_x);
}

fn hyperu_special_cases_and_nan<T: Num>() {
    assert_eq!(
        tsci_specials::hyperu(T::from_f64(0.0), T::from_f64(1.0), T::from_f64(1.0)).to_f64(),
        1.0
    );
    let nan = f64::NAN;
    for a in [0.5, 1.0, nan] {
        for b in [1.0, 2.0, nan] {
            for x in [0.25, 3.0, nan] {
                let expected = a.is_nan() || b.is_nan() || x.is_nan();
                let r = tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(x));
                assert_eq!(
                    r.to_f64().is_nan(),
                    expected,
                    "[{}] hyperu({a}, {b}, {x})",
                    T::NAME
                );
            }
        }
    }
}

#[test]
fn hyperu_special_cases_and_nan_test() {
    for_both!(hyperu_special_cases_and_nan);
}

fn hyperu_gh_15650<T: Num>() {
    // mpmath reference values (xsf's test): b = 1, small x, a near 0 (DLMF 13.3.7 in xsf).
    let cases: [(f64, f64, f64, f64); 24] = [
        (0.21581740448533887, 1.0, 1e-05, 3.6030558839391325),
        (
            0.21581740448533887,
            1.0,
            0.00021544346900318823,
            2.8783254988948976,
        ),
        (
            0.21581740448533887,
            1.0,
            0.004641588833612777,
            2.154928216691109,
        ),
        (0.21581740448533887, 1.0, 0.1, 1.446546638718792),
        (0.0030949064301273865, 1.0, 1e-05, 1.0356696454116199),
        (
            0.0030949064301273865,
            1.0,
            0.00021544346900318823,
            1.0261510362481985,
        ),
        (
            0.0030949064301273865,
            1.0,
            0.004641588833612777,
            1.0166326903402296,
        ),
        (0.0030949064301273865, 1.0, 0.1, 1.0071174207698674),
        (0.1509924314279033, 1.0, 1e-05, 2.806173846998948),
        (
            0.1509924314279033,
            1.0,
            0.00021544346900318823,
            2.3092158526816124,
        ),
        (
            0.1509924314279033,
            1.0,
            0.004641588833612777,
            1.812905980588048,
        ),
        (0.1509924314279033, 1.0, 0.1, 1.3239738117634872),
        (-0.010678995342969011, 1.0, 1e-05, 0.8775194903781114),
        (
            -0.010678995342969011,
            1.0,
            0.00021544346900318823,
            0.9101008998540128,
        ),
        (
            -0.010678995342969011,
            1.0,
            0.004641588833612777,
            0.9426854294058609,
        ),
        (-0.010678995342969011, 1.0, 0.1, 0.9753065150174902),
        (-0.06556622211831487, 1.0, 1e-05, 0.26435429752668904),
        (
            -0.06556622211831487,
            1.0,
            0.00021544346900318823,
            0.4574756033875781,
        ),
        (
            -0.06556622211831487,
            1.0,
            0.004641588833612777,
            0.6507121093358457,
        ),
        (-0.06556622211831487, 1.0, 0.1, 0.8453129788602187),
        (-0.21628242470175185, 1.0, 1e-05, -1.2318314201114489),
        (
            -0.21628242470175185,
            1.0,
            0.00021544346900318823,
            -0.6704694233529538,
        ),
        (
            -0.21628242470175185,
            1.0,
            0.004641588833612777,
            -0.10795098653682857,
        ),
        (-0.21628242470175185, 1.0, 0.1, 0.4687227684115524),
    ];
    for (a, b, x, desired) in cases {
        let out = tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(x));
        check(&format!("hyperu({a}, {b}, {x:e})"), out, desired, 1e-13);
    }
    // Sanity: the result stays below 1e3 on the gh-15650 grid (xsf: 500 x 500).
    for a in linspace(-0.5, 0.5, 40) {
        for x in linspace(1e-6, 1e-1, 40) {
            let r =
                tsci_specials::hyperu(T::from_f64(a), T::from_f64(1.0), T::from_f64(x)).to_f64();
            assert!(r.abs() < 1e3, "[{}] hyperu({a}, 1, {x}) = {r}", T::NAME);
        }
    }
}

#[test]
fn hyperu_gh_15650_test() {
    for_both!(hyperu_gh_15650);
}

fn hyperu_regressions<T: Num>() {
    // gh-350: tiny a. Values: float(mpmath.hyperu(a, b, x)) with mpmath.mp.dps = 30.
    for (a, b, x, desired) in [
        (1e-17, 0.5, 100.0, 1.0),
        (-1e-17, 0.5, 100.0, 1.0),
        (-0.9999999999999999, 0.5, 200.0, 199.4999999999999),
    ] {
        let out = tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(x));
        // The `f64` kernel is the adaptive algorithm (a non-integer `b`): the a priori bound
        // 64 * 2^-52 = 1.4e-14 of `tests/hypergeometric.rs`; here 1e-15 (xsf's own is 5e-16).
        check(&format!("hyperu({a:e}, {b}, {x})"), out, desired, 1e-15);
    }
    // gh-436: small a, the two series cancel, so xsf allows 1e-11.
    for (a, b, x, desired) in [
        (1e-15, 0.5, 50.0, 0.9999999999999961),
        (1e-10, 0.5, 30.0, 0.9999999996582531),
        (-1e-12, 2.5, 25.0, 1.0000000000031584),
    ] {
        let out = tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(x));
        check(&format!("hyperu({a:e}, {b}, {x})"), out, desired, 1e-11);
    }
    // gh-459: tiny a and integer b.
    for (a, b, x, desired) in [
        (1e-20, 10.0, 0.01, 408.76202110315756),
        (-1e-20, 15.0, 0.1, -6934.305358080271),
        (1e-40, 20.0, 0.002, 1.223736600747381e+27),
    ] {
        let out = tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(x));
        check(&format!("hyperu({a:e}, {b}, {x})"), out, desired, 1e-14);
    }
    // gh-533: b near 0, the two series cancel (xsf allows 1e-7).
    for (a, b, x, desired) in [
        (2.5, -1e-12, 15.0, 0.0007070198793433216),
        (0.75, -1e-13, 3.0, 0.3241572028349371),
        (2.5, 1e-12, 15.0, 0.0007070198793435019),
    ] {
        let out = tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(x));
        check(&format!("hyperu({a}, {b:e}, {x})"), out, desired, 1e-7);
    }
}

#[test]
fn hyperu_regressions_test() {
    for_both!(hyperu_regressions);
}

fn hyperu_x_zero_b_above_one<T: Num>() {
    // gh-542: (-1)^m (b)_m for a = -m (DLMF 13.2.7), otherwise inf with the sign of 1 / Gamma(a).
    for (a, b, desired) in [(-3.0, 2.5, -39.375), (0.0, 2.0, 1.0), (-2.0, 1.5, 3.75)] {
        let out = tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(0.0));
        check(&format!("hyperu({a}, {b}, 0)"), out, desired, 5e-16);
    }
    let h = |a: f64, b: f64| {
        tsci_specials::hyperu(T::from_f64(a), T::from_f64(b), T::from_f64(0.0)).to_f64()
    };
    assert_eq!(h(-0.5, 2.0), f64::NEG_INFINITY);
    assert_eq!(h(-1.5, 2.0), f64::INFINITY);
    assert_eq!(h(0.5, 2.0), f64::INFINITY);
    assert_eq!(h(-4.0, 1e306), f64::INFINITY);
    assert_eq!(h(-3.0, 1e306), f64::NEG_INFINITY);
    assert_eq!(h(-2147483648.5, 2.0), f64::NEG_INFINITY);
}

#[test]
fn hyperu_x_zero_b_above_one_test() {
    for_both!(hyperu_x_zero_b_above_one);
}

// ------------------------------------------------------------------ hyp0f1

/// `test_hyp0f1.cpp` "hyp0f1 basic real values", the cases with `z <= 0` (relative error 1e-12).
fn hyp0f1_basic_real_values<T: Num>() {
    let cases = [
        (3.0, -1.5, 0.58493659229143),
        (3.0, -1.0, 0.70566805723127),
        (3.0, 0.0, 1.0),
        (2.5, 0.0, 1.0),
        (0.5, 0.0, 1.0),
    ];
    for (v, z, expected) in cases {
        let out = tsci_specials::hyp0f1(T::from_f64(v), T::from_f64(z));
        check(&format!("hyp0f1({v}, {z})"), out, expected, 1e-12);
    }
}

#[test]
fn hyp0f1_basic_real_values_test() {
    for_both!(hyp0f1_basic_real_values);
}

/// The same test's cases with `z > 0` (they need `cyl_bessel_i`).
fn hyp0f1_basic_real_values_positive<T: Num>() {
    let cases = [
        (2.5, 0.5, 1.21482702689997),
        (3.0, 1.0, 1.37789689539747),
        (3.0, 1.5, 1.60373685288480),
        (1.5, 1.0, 1.8134302039235093),
        (2.5, 0.5, 1.21482702689997),
    ];
    for (v, z, expected) in cases {
        let out = tsci_specials::hyp0f1(T::from_f64(v), T::from_f64(z));
        check(&format!("hyp0f1({v}, {z})"), out, expected, 1e-12);
    }
}

/// The `z > 0` cases of "hyp0f1 basic real values" and of "hyp0f1 poles" (xsf's `z = 1`: the pole
/// check precedes the `z > 0` path, so the second part already holds; the first needs `cyl_bessel_i`).
#[test]
#[ignore = "hyp0f1 x > 0 needs real-order I_v (#13)"]
fn hyp0f1_positive_x_basic_real_values_and_poles_test() {
    for_both!(hyp0f1_basic_real_values_positive);
    for_both!(hyp0f1_poles_positive);
}

/// "hyp0f1 poles": a non-positive integer `v` is NaN. xsf's `z = 1`; `z = -1` is added here (the
/// `z > 0` cases are in the ignored test below).
fn hyp0f1_poles<T: Num>() {
    for v in [-3.0, -2.0, -1.0, 0.0] {
        let out = tsci_specials::hyp0f1(T::from_f64(v), T::from_f64(-1.0));
        assert!(out.is_nan(), "[{}] hyp0f1({v}, -1) = {out:?}", T::NAME);
    }
}

#[test]
fn hyp0f1_poles_test() {
    for_both!(hyp0f1_poles);
}

fn hyp0f1_poles_positive<T: Num>() {
    for v in [-3.0, -2.0, -1.0, 0.0] {
        let out = tsci_specials::hyp0f1(T::from_f64(v), T::from_f64(1.0));
        assert!(out.is_nan(), "[{}] hyp0f1({v}, 1) = {out:?}", T::NAME);
    }
}

/// "hyp0f1 zeros": `x = 0` is exactly 1 for every `v` that is not a pole.
fn hyp0f1_zeros<T: Num>() {
    for v in [-2.5, -0.5, 0.5, 2.5] {
        let out = tsci_specials::hyp0f1(T::from_f64(v), T::from_f64(0.0));
        assert!(out == T::one(), "[{}] hyp0f1({v}, 0) = {out:?}", T::NAME);
    }
}

#[test]
fn hyp0f1_zeros_test() {
    for_both!(hyp0f1_zeros);
}

/// "hyp0f1 gh-1609 large v": `hyp0f1(v, 0.5)` for `v` from 150 to 180 (relative error 1e-12).
fn hyp0f1_gh_1609_large_v<T: Num>() {
    let cases = [
        (150.0, 1.00333885815335333e+00),
        (151.5, 1.00330574628932179e+00),
        (153.0, 1.00327328471761179e+00),
        (154.5, 1.00324145446783253e+00),
        (156.0, 1.00321023730035375e+00),
        (157.5, 1.00317961567145564e+00),
        (159.0, 1.00314957270045180e+00),
        (160.5, 1.00312009213866116e+00),
        (162.0, 1.00309115834010498e+00),
        (163.5, 1.00306275623381880e+00),
        (165.0, 1.00303487129767710e+00),
        (166.5, 1.00300748953363605e+00),
        (168.0, 1.00298059744430312e+00),
        (169.5, 1.00295418201075237e+00),
        (171.0, 1.00292823067150993e+00),
        (172.5, 1.00290273130263752e+00),
        (174.0, 1.00287767219884572e+00),
        (175.5, 1.00285304205557990e+00),
        (177.0, 1.00282882995201561e+00),
        (178.5, 1.00280502533491456e+00),
        (180.0, 1.00278161800328713e+00),
    ];
    for (v, expected) in cases {
        let out = tsci_specials::hyp0f1(T::from_f64(v), T::from_f64(0.5));
        check(&format!("hyp0f1({v}, 0.5)"), out, expected, 1e-12);
    }
}

#[test]
#[ignore = "hyp0f1 x > 0 needs real-order I_v (#13)"]
fn hyp0f1_positive_x_gh_1609_large_v_test() {
    for_both!(hyp0f1_gh_1609_large_v);
}

/// The same `v` range with `z = -0.5` (gh-1609 is the overflow of `Gamma(v)` for `v > 171.6`;
/// values from mpmath 1.3.0 at 50 digits, `float(mpmath.hyp0f1(v, -0.5))`): the `z < 0` path had the
/// same overflow, and xsf returns NaN or infinity for `v > 171.6`.
fn hyp0f1_gh_1609_large_v_negative<T: Num>() {
    let cases = [
        (150.0, 0.9966721793841281),
        (171.0, 0.9970802692663733),
        (172.5, 0.997105621875162),
        (180.0, 0.9972260554207882),
    ];
    for (v, expected) in cases {
        let out = tsci_specials::hyp0f1(T::from_f64(v), T::from_f64(-0.5));
        check(&format!("hyp0f1({v}, -0.5)"), out, expected, 1e-12);
    }
}

#[test]
fn hyp0f1_gh_1609_large_v_negative_test() {
    for_both!(hyp0f1_gh_1609_large_v_negative);
}

/// The `f64` kernels return the correct value where xsf returns infinity, NaN, a wrong sign or a
/// grossly wrong value (the "Here:" entries of `docs/upstream-issues.md`). Each row: the function,
/// its arguments, the mpmath value (60 digits, `tests/data`), the relative tolerance, and what the
/// unmodified xsf kernel (the bare port) returned, which is the failure this test pins down: SciPy
/// 1.16.3 returns the same (the `scipy` column of the data files).
#[test]
fn f64_returns_the_correct_value_where_xsf_is_wrong() {
    let rows: [(&str, &[f64], f64, f64, &str); 22] = [
        (
            "hyp2f1",
            &[-30.5, -5.5, 40.5, -1.25],
            0.002604744493004963,
            1e-8,
            "3.85e-3 (48% off)",
        ),
        (
            "hyp1f1",
            &[100000.5, 1.5, -3.0],
            0.0001684180653598764,
            1e-10,
            "NaN",
        ),
        (
            "hyp1f1",
            &[50.5, 10.25, -20.0],
            5.724642013954987e-14,
            1e-10,
            "-2.12e-13 (wrong sign)",
        ),
        (
            "hyp1f1",
            &[-60.0, 1.5, 50.0],
            -327344701.4054357,
            1e-10,
            "-2.0e19",
        ),
        ("hyp1f1", &[-2.0, -5.0, -2.0], 0.4, 1e-14, "0.3969835"),
        (
            "hyp2f1",
            &[2.0, 2.0, 3.5, -1e100],
            8.574180137269666e-198,
            1e-12,
            "inf",
        ),
        (
            "hyp2f1",
            &[0.3125, 0.4375, 0.75, 1.0 - 1.0 / 9007199254740992.0],
            8.709627853202422,
            1e-6,
            "inf",
        ),
        (
            "hyp2f1",
            &[0.3125, 0.4375, 0.751, 1.0 - 1.0 / 9007199254740992.0],
            8.564817989554435,
            1e-6,
            "212.0",
        ),
        (
            "hyp2f1",
            &[0.7, 1.3, -1e-300, 0.3],
            -5.492404115934111e299,
            1e-12,
            "inf",
        ),
        (
            "hyp2f1",
            &[10.0, -1.0, -10.0, -1.0],
            0.0,
            0.0,
            "NaN (a polynomial that ends before the pole of c)",
        ),
        (
            "hyperu",
            &[-0.5, 0.0, 0.01],
            0.5823256624887174,
            1e-12,
            "NaN",
        ),
        (
            "hyperu",
            &[1.5, 12.0, 0.01],
            4.133745880082068e28,
            1e-12,
            "NaN",
        ),
        (
            "hyperu",
            &[-60.0, 1.5, 50.0],
            -2.3955773821347884e91,
            1e-12,
            "4.9e101 (wrong sign)",
        ),
        (
            "hyperu",
            &[1.5, 0.0, 0.01],
            0.7092776453693893,
            1e-9,
            "0.7092996 (3e-5 off)",
        ),
        (
            "hyp0f1",
            &[200.0, -1.0],
            0.9950124173117564,
            1e-13,
            "NaN (Gamma(v) overflows for v > 171.6)",
        ),
        ("hyp0f1", &[171.7, -5.0], 0.9712969732061368, 1e-13, "inf"),
        (
            "hyp0f1",
            &[171.5, -1e4],
            -6.323264157019015e-35,
            1e-10,
            "-0.0 (the power underflows before the product)",
        ),
        (
            "hyp0f1",
            &[172.5, -1e4],
            -1.2788620468764994e-34,
            1e-10,
            "NaN",
        ),
        (
            "hyp0f1",
            &[-200.5, -3.0],
            1.0150756631323303,
            1e-12,
            "NaN (Gamma(v) underflows, J_{v-1} overflows)",
        ),
        (
            "hyp0f1",
            &[-200.5, -1e4],
            4.6208286635416896e26,
            1e-10,
            "NaN",
        ),
        (
            "hyp0f1",
            &[500.0, -1e5],
            1.4323581226092828e-118,
            1e-10,
            "NaN",
        ),
        (
            "hyp0f1",
            &[-1.9999999999999996, -2.969999999999999e-06],
            0.9950854206606919,
            1e-14,
            "1.0000014850022052 (the two-term Taylor cut next to the pole v = -2: 0.5% off)",
        ),
    ];
    for (name, a, expected, rtol, old) in rows {
        let got = match (name, a.len()) {
            ("hyp1f1", 3) => tsci_specials::hyp1f1(a[0], a[1], a[2]),
            ("hyperu", 3) => tsci_specials::hyperu(a[0], a[1], a[2]),
            ("hyp0f1", 2) => tsci_specials::hyp0f1(a[0], a[1]),
            _ => tsci_specials::hyp2f1(a[0], a[1], a[2], a[3]),
        };
        assert!(got.is_finite(), "{name}{a:?}: {got} (xsf: {old})");
        let tol = rtol * expected.abs();
        assert!(
            (got - expected).abs() <= tol,
            "{name}{a:?}: {got:e} vs {expected:e} (xsf: {old})"
        );
    }
}

fn polynomial_at_a_pole_of_c_is_symmetric<T: Num>() {
    // #158: with `c` a negative integer and a polynomial that ends at or before its pole, the value
    // is the terminated sum, which is symmetric in `a` and `b`; xsf's Cephes value is not
    // (`hyp2f1(-10, 10, -10, -1)` is `2^-10` there, `hyp2f1(10, -10, -10, -1)` is 60172). The grid
    // of the issue, compared bit for bit; the mpmath values of some of its points are the
    // `pole-poly` rows of `tests/data/hyp2f1.csv`.
    let mut bs: Vec<f64> = (-12..=12).map(f64::from).collect();
    bs.extend([2.5, -3.5, 0.25, 7.75, -11.5]);
    let xs = [-10.0, -3.0, -1.0, -0.5, 0.3, 0.7, 0.95, 1.0, 1.5, 10.0];
    for c in (-12..=-1).map(f64::from) {
        for &b in &bs {
            for x in xs {
                let f = |p: f64, q: f64| {
                    tsci_specials::hyp2f1(
                        T::from_f64(p),
                        T::from_f64(q),
                        T::from_f64(c),
                        T::from_f64(x),
                    )
                    .to_f64()
                };
                let (l, r) = (f(c, b), f(b, c));
                assert!(
                    l.to_bits() == r.to_bits() && l.is_finite(),
                    "[{}] hyp2f1({c}, {b}, {c}, {x}) = {l:e}, with a and b swapped {r:e}",
                    T::NAME
                );
            }
        }
    }
}

#[test]
fn polynomial_at_a_pole_of_c_is_symmetric_test() {
    for_both!(polynomial_at_a_pole_of_c_is_symmetric);
}
