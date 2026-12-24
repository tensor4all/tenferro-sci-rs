//! xsf's hand-written regression cases of the distribution functions (#14), with xsf's
//! values and tolerances, `f64`: `tests/xsf_tests/test_{gammainc,bdtri,chdtr,kolmogorov,smirnovp}.cpp`
//! at scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d (BSD-3-Clause, `LICENSE-BSD-3-Clause-xsf`).
//! Cases of `test_gammainc.cpp` that `incomplete_gamma.rs` already has are not repeated.

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::extended_relative_error;
use tsci_specials::{
    bdtri, chdtr, chdtrc, gammainc, gammaincc, kolmogorov, kolmogp, smirnov, smirnovp, Real,
};

fn check(name: &str, got: f64, want: f64, rtol: f64) {
    let error = extended_relative_error(got, want);
    assert!(
        error <= rtol,
        "{name}: got {got:e}, want {want:e}, error {error:e}"
    );
}

/// scipy/xsf#456: above 1 by 2e-14, or 0 for a subnormal shape.
#[test]
fn gammainc_tiny_shape() {
    for a in [1e-300, 1e-310] {
        check("gammainc", gammainc(a, 0.5), 1.0, 2e-15);
    }
}

/// The continued fraction lost the 1 in `1 - a` for `a > 2^53`.
#[test]
fn gammaincc_huge_shape_continued_fraction() {
    for (a, x, want) in [
        (1e16, 1.00000006e16, 9.8658835389092e-10),
        (1e18, 1.000000005e18, 2.8665158377295024e-07),
    ] {
        check("gammaincc", gammaincc(a, x), want, 1e-13);
    }
}

/// scipy/xsf#353: `1 - y` lost the low digits of a small `y`.
#[test]
fn bdtri_small_probability() {
    for (y, want) in [(2.1e-22, 0.8144065639961107), (1e-12, 0.7429714216811626)] {
        check("bdtri", bdtri(96.0, 191, y), want, 5e-16);
    }
}

/// scipy/xsf#541: `x/2` is subnormal or 0 for `x < 2^-1021`.
#[test]
fn chdtr_subnormal_argument() {
    let tiny = f64::from_bits(1);
    for (v, x, want) in [
        (1.0, 5e-324, 1.7735048886036274e-162),
        (1.0, 1.5e-323, 3.0718005745332645e-162),
        (1.0, 1e-310, 7.978845608028641e-156),
        (0.5, 1e-310, 2.933738615886127e-78),
        (2.002, 3.0 * tiny, tiny),
    ] {
        check("chdtr", chdtr(v, x), want, 1e-15);
    }
    // The degrees of freedom halve to 0; the distribution function at 0 is 0 (DLMF 8.2.4).
    assert_eq!(chdtr(tiny, 0.0), 0.0);
    assert_eq!(chdtrc(tiny, 0.0), 1.0);
}

/// scipy/xsf#451: the series dropped terms just above the cutover at 0.82.
#[test]
fn kolmogorov_above_the_cutover() {
    for (x, sf, derivative) in [
        (0.8205, 0.5111775653643441, -1.5877555646537649),
        (0.83, 0.4961909953505058, -1.5670710147480162),
        (1.0, 0.2699996716773545, -1.0719485583569417),
    ] {
        check("kolmogorov", kolmogorov(x), sf, 5e-16);
        check("kolmogp", kolmogp(x), derivative, 5e-16);
    }
}

/// `smirnovp` returned `-0.0` once `n (v - 1)` overflowed an `int`; against the central
/// difference of `smirnov`.
#[test]
fn smirnovp_large_n() {
    let (x, h) = (0.002, 1e-8);
    for n in [46_000, 50_000, 100_000, 1_000_000] {
        let difference = (smirnov(n, x + h) - smirnov(n, x - h)) / (2.0 * h);
        let got = smirnovp(n, x);
        assert!(got < 0.0, "n = {n}: {got:e}");
        check("smirnovp", got, difference, 1e-6);
    }
}
