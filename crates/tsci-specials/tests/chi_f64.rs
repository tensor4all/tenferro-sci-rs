//! Check Chi around its positive zero, 0.5238..., for both signs of the argument.

#[test]
fn chi_keeps_sign_and_accuracy_around_its_zero() {
    let mut failures = Vec::new();
    for row in include_str!("data/chi_zero_f64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let mut fields = row.split(',');
        let mut next = || f64::from_bits(u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
        let (x, shi_reference, chi_reference) = (next(), next(), next());
        for sign in [1.0, -1.0] {
            // For x < 0 the second value is the real part Chi(|x|).
            let (shi, chi) = tsci_specials::shichi(sign * x);
            let ulps = chi.to_bits().abs_diff(chi_reference.to_bits());
            // Inside [0.4375, 0.625] the error is relative; the adjacent inputs
            // outside it are on xsf's power series, accurate in absolute terms.
            let accurate = if (0.4375..=0.625).contains(&x) {
                ulps <= 4
            } else {
                (chi - chi_reference).abs() <= 8e-16
            };
            let same_sign =
                chi != 0.0 && chi.is_sign_negative() == chi_reference.is_sign_negative();
            if !(chi.is_finite() && same_sign && accurate) {
                failures.push(format!(
                    "Chi({:?}) = {chi:?}, want {chi_reference:?} ({ulps} ULP)",
                    sign * x
                ));
            }
            // Shi must not change.
            if shi.to_bits().abs_diff((sign * shi_reference).to_bits()) > 8 {
                failures.push(format!(
                    "Shi({:?}) = {shi:?}, want {:?}",
                    sign * x,
                    sign * shi_reference
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
