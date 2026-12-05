//! Check Y1 around its first two zeros (the second is 5.4296...), against mpmath.

#[test]
fn y1_keeps_sign_and_accuracy_around_its_second_zero() {
    let mut failures = Vec::new();
    for row in include_str!("data/y1_zero_f64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let mut fields = row.split(',');
        let mut next = || f64::from_bits(u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
        let (x, reference) = (next(), next());
        let got = tsci_specials::y1(x);
        let ulps = got.to_bits().abs_diff(reference.to_bits());
        // Inside [2.5, 5.5] the error is relative; the neighbours outside are on
        // the Cephes kernels, which are accurate in absolute terms.
        let accurate = if (2.5..=5.5).contains(&x) {
            ulps <= 4
        } else {
            (got - reference).abs() <= 8e-16
        };
        let same_sign = got != 0.0 && got.is_sign_negative() == reference.is_sign_negative();
        if !(got.is_finite() && same_sign && accurate) {
            failures.push(format!(
                "Y1({x:?}) = {got:?}, want {reference:?} ({ulps} ULP)"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
