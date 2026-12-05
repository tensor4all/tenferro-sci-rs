//! Large-order double-double `K_n` and `Y_n` against direct mpmath values and independent
//! 600-bit evaluations of the DLMF Debye/Airy expansions. Rows include the `n=1000` dispatch,
//! the `n=16384` Airy switch, a subnormal K result, `Y_n` up to `f64::MAX`, and orders through
//! `i64::MIN`. The K
//! allowance is `(3.5 |n| + 40) 2^-106 |K_n| + 2^-1074`, accounting for the low word's subnormal
//! spacing; the Y allowance is `(4 |n| + 128) 2^-106 M_n`, with `M_n = sqrt(J_n^2 + Y_n^2)`.

#[cfg(feature = "xprec")]
use tsci_specials::kn;
use tsci_specials::yn;
#[cfg(feature = "xprec")]
use xprec::Df64;

#[cfg(feature = "xprec")]
fn field_bits(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

#[test]
#[cfg(feature = "xprec")]
fn large_order_kn_yn_match_reference() {
    let mut count = 0;
    let mut worst = 0.0_f64;
    for line in include_str!("data/bessel_large_order_df64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let fields: Vec<_> = line.split(',').collect();
        let kind = fields[0];
        let n: i64 = fields[1].parse().unwrap();
        let x = Df64::new_full(field_bits(fields[2]), field_bits(fields[3]));
        let want = Df64::new_full(field_bits(fields[4]), field_bits(fields[5]));
        let scale = field_bits(fields[6]);
        let got = match kind {
            "K" => kn(n, x),
            "Y" => yn(n, x),
            _ => panic!("unknown Bessel kind {kind}"),
        };
        let error = (got - want).abs().hi();
        let relative = match kind {
            "K" => (3.5 * n.unsigned_abs() as f64 + 40.0) * 2.0_f64.powi(-106) * scale,
            "Y" => (4.0 * n.unsigned_abs() as f64 + 128.0) * 2.0_f64.powi(-106) * scale,
            _ => panic!("unknown Bessel kind {kind}"),
        };
        let allowance = relative + if kind == "K" { f64::from_bits(1) } else { 0.0 };
        worst = worst.max(error / allowance);
        assert!(
            got.is_finite() && error <= allowance,
            "{kind}_{n}({x:?}) = {got:?}, want {want:?}; error {error:e}, allowance {allowance:e}"
        );
        count += 1;
    }
    assert!(count >= 60, "only checked {count} rows");
    assert!(worst <= 1.0, "worst normalized error: {worst:e}");
}

#[test]
#[cfg(feature = "xprec")]
fn extreme_orders_finish_with_the_expected_range_class() {
    let one = Df64::from(1.0);
    assert!(kn(i64::MAX, one).is_infinite());
    assert!(kn(i64::MIN, one).is_infinite());
    assert!(yn(i64::MAX, one).is_infinite() && yn(i64::MAX, one).hi().is_sign_negative());
    assert!(yn(i64::MIN, one).is_infinite() && yn(i64::MIN, one).hi().is_sign_negative());

    let huge = Df64::from(1.0e300);
    assert_eq!(kn(i64::MAX, huge), Df64::from(0.0));
    assert_eq!(kn(i64::MIN, huge), Df64::from(0.0));

    // K_n(x) overflows for n >= 1000 and x below 1 (K_1000(1) is about 1e2563).
    for n in [1000, 5000, i64::MAX] {
        for x in [
            f64::from_bits(1),
            f64::from_bits(3),
            f64::MIN_POSITIVE,
            1e-300,
        ] {
            let got = kn(n, Df64::from(x));
            assert!(got.hi() == f64::INFINITY, "kn({n}, {x:e}) = {got:?}");
        }
    }
}

#[cfg(not(feature = "xprec"))]
#[test]
fn f64_large_order_yn_remains_available_without_xprec() {
    // The fixture's mpmath reference for Y_1000(1000); this keeps the suite active in the
    // no-default-features gate while the Df64 cases above require `xprec`.
    let got = yn(1000, 1000.0_f64);
    assert!(
        (got + 0.07747600152072075).abs() <= 2e-15,
        "yn(1000, 1000) = {got}"
    );
}
