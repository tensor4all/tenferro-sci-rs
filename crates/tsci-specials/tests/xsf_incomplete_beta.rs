//! Real regression cases translated from SciPy 1.16.3
//! scipy/special/tests/test_basic.py::TestBetaInc, b9105ccc2237f57acb1060202cd77f6dd264fb34.
//! SciPy BSD-3-Clause (LICENSE-BSD-3-Clause-scipy shipped by this crate).
use tsci_specials::{betainc, betaincc, betainccinv, betaincinv, Real};
fn regressions<T: Real>() {
    // SciPy gh-3761, gh-4244, gh-12796 and Boost.Math issue 961.
    for (a, b, x, p) in [
        (0.0342, 171., 8.42313169354797e-21, 0.25),
        (
            0.0002742794749792665,
            289206.03125,
            1.639984034231756e-56,
            0.9688708782196045,
        ),
        (4., 99997., 0.0001947841578892121, 0.999995),
    ] {
        let (a, b, x, p) = (
            T::from_dd(a, 0.),
            T::from_dd(b, 0.),
            T::from_dd(x, 0.),
            T::from_dd(p, 0.),
        );
        assert!(
            (betainc(a, b, x) - p).abs().approx_f64() < 5e-15,
            "{a:?},{b:?},{x:?}"
        );
        assert!(
            ((betaincinv(a, b, p) - x) / x).abs().approx_f64() < 5e-13,
            "inverse {a:?},{b:?},{p:?}"
        );
    }
    let (a, b, x, q) = (
        T::from_dd(0.125, 0.),
        T::from_dd(18., 0.),
        T::from_dd(0.996, 0.),
        T::from_dd(7.274587553838015e-46, 0.),
    );
    assert!(((betaincc(a, b, x) - q) / q).abs().approx_f64() < 1e-13);
    assert!((betainccinv(a, b, q) - x).abs().approx_f64() < 1e-14);
    for (a, b, p, x) in [
        (14., 14.5, 1e-280, 2.9343915006642424e-21),
        (3.5, 15., 4e-95, 1.3290751429289227e-28),
        (10., 1.25, 2e-234, 3.982659092143654e-24),
        (4., 99997., 5e-88, 3.309800566862242e-27),
    ] {
        let x = T::from_dd(x, 0.);
        let got = betaincinv(T::from_dd(a, 0.), T::from_dd(b, 0.), T::from_dd(p, 0.));
        assert!(
            ((got - x) / x).abs().approx_f64() < 5e-13,
            "tiny inverse {a},{b},{p}: {got:?}"
        );
    }
}
#[test]
fn scipy_f64_regressions() {
    regressions::<f64>();
}
#[cfg(feature = "xprec")]
#[test]
fn scipy_df64_regressions() {
    regressions::<xprec::Df64>();
}

#[test]
fn huge_mean_rounding() {
    // b=4a exactly, while binary64 0.2 is strictly above 1/5 by
    // 1/(5*2^54). DLMF 8.17.5's binomial tail and Chernoff bound put Q
    // below exp(-1e260); these are 1 and 0 after rounding, not 1/2.
    let (a, b, x) = (1e300_f64, 4e300_f64, 0.2_f64);
    assert_eq!(betainc(a, b, x), 1.);
    assert_eq!(betaincc(a, b, x), 0.);
    #[cfg(feature = "xprec")]
    {
        use xprec::Df64;
        assert_eq!(
            betainc(Df64::new(a), Df64::new(b), Df64::new(x)),
            Df64::new(1.)
        );
        assert_eq!(
            betaincc(Df64::new(a), Df64::new(b), Df64::new(x)),
            Df64::new(0.)
        );
    }
}

#[cfg(feature = "xprec")]
#[test]
fn subnormal_shape_and_probability_have_a_normal_inverse() {
    use xprec::Df64;
    // For b=2, Q(a,2,x)/a -> -ln(x)-1+x. At q=a the root solves
    // x-ln(x)=2; the O(a) correction is far below the DD budget.
    // mpmath 1.3.0 at 256/640 bits, findroot(x-ln(x)-2, 0.16).
    let a = Df64::new(1e-310);
    let got = betainccinv(a, Df64::new(2.), a);
    let expected = Df64::new_full(0.15859433956303937, -3.8167031734029044e-18);
    assert!(
        (got - expected).abs().approx_f64() < 3e-29,
        "{got:?} / {expected:?}"
    );
}

#[cfg(feature = "xprec")]
#[test]
fn huge_shapes_keep_a_sparse_low_word_at_the_mean() {
    use xprec::Df64;
    // DLMF 8.18: the standardized beta density tends to a Gaussian. The
    // corrections here are O(1e-150), far below the asserted DD tolerance.
    // Normal-tail references use the exact binary a and offset at 256/640 bits.
    for (b, mean, reference) in [
        (1e300, 0.5, (0.0023388674905236322, 7.269143649037154e-22)),
        (3e300, 0.25, (1.929808218464223e-6, 1.2595573856628942e-22)),
    ] {
        let want = Df64::new_full(reference.0, reference.1);
        let got = betaincc(Df64::new(1e300), Df64::new(b), Df64::new_full(mean, 1e-150));
        let error = ((got - want) / want).abs().approx_f64();
        let bound = 3e-29 + 64. * 2_f64.powi(-106) * reference.0.ln().abs();
        assert!(
            error <= bound,
            "{b}: {got:?} / {want:?}; relative error {error:e}"
        );
    }
}
