//! f64 `Y_3` at the nearest binary64 value to its first zero, from Arb.

#[test]
fn yn3_keeps_the_sign_at_its_first_zero() {
    let x = f64::from_bits(0x4020_31f2_911a_2cd3);
    let reference = f64::from_bits(0xbc76_feb2_d490_4324);
    let amplitude = f64::from_bits(0x3fd2_9486_e29b_869f);
    let got = tsci_specials::yn(3, x);
    let amplitude_ulp = f64::from_bits(amplitude.to_bits() + 1) - amplitude;
    let error = (got - reference).abs() / amplitude_ulp;
    assert!(
        got != 0.0 && got.is_sign_negative(),
        "yn(3, {x:?}) = {got:?}"
    );
    assert!(
        error <= 2.0,
        "yn(3, {x:?}) = {got:?}, {error:.3} amplitude-ULP from {reference:?}"
    );
}

#[test]
fn yn_large_finite_arguments_near_zeros_remain_finite() {
    // Arb references (rounded to binary64), independently checked with mpmath at 1400 bits.
    let cases = [
        (2, 0x7e37_e43c_8800_7659, 0xa037_537f_dd1f_98db),
        (3, 0x7e37_e43c_8800_75a9, 0xa039_c3ea_0147_70a7),
        (64, 0x7e37_e43c_8800_7659, 0x2037_537f_dd1f_98db),
        (2, 0x7fe1_ccf3_85eb_c987, 0x1f63_b451_8cf8_8eeb),
    ];
    for (n, x_bits, expected_bits) in cases {
        let x = f64::from_bits(x_bits);
        let expected = f64::from_bits(expected_bits);
        let got = tsci_specials::yn(n, x);
        assert!(got.is_finite(), "yn({n}, {x:?}) = {got:?}");
        let amplitude = (2.0 / std::f64::consts::PI).sqrt() / x.sqrt();
        assert!(
            (got - expected).abs() <= 16.0 * f64::EPSILON * amplitude,
            "yn({n}, {x:?}) = {got:?}, expected {expected:?}"
        );
    }
}
