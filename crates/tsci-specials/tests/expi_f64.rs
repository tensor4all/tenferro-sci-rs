//! Binary64 Ei checks at the zero, approximation switches and overflow boundary.

fn reference_rows(csv: &str) -> impl Iterator<Item = (f64, f64)> + '_ {
    csv.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|row| {
            let (x, reference) = row.split_once(',').unwrap();
            (
                f64::from_bits(u64::from_str_radix(x, 16).unwrap()),
                f64::from_bits(u64::from_str_radix(reference, 16).unwrap()),
            )
        })
}

#[test]
fn ei_preserves_sign_and_accuracy_around_its_real_zero() {
    for (x, reference) in reference_rows(include_str!("data/expi_zero_f64.csv")) {
        let got = tsci_specials::expi(x);
        assert!(
            got.is_finite() && got != 0.0 && got.is_sign_negative() == reference.is_sign_negative(),
            "x={x:?}, got {got:?}, want {reference:?}"
        );
        let error = got.to_bits().abs_diff(reference.to_bits());
        // Check the adjacent inputs outside the local polynomial too.
        let limit = if (0.3125..=0.4375).contains(&x) {
            4
        } else {
            16
        };
        assert!(
            error <= limit,
            "x={x:?}, got {got:?}, want {reference:?} ({error} ULP)"
        );
    }
}

#[test]
fn positive_ei_matches_mpmath_at_switch_and_overflow() {
    for (x, reference) in reference_rows(include_str!("data/expi_f64.csv")) {
        let got = tsci_specials::expi(x);
        if reference.is_infinite() {
            assert_eq!(got, reference, "x={x:?}");
            continue;
        }
        assert!(got.is_finite(), "x={x:?}, got {got:?}, want {reference:?}");
        let error = got.to_bits().abs_diff(reference.to_bits());
        let limit = if x < 40.0 { 2 } else { 4 };
        assert!(
            error <= limit,
            "x={x:?}, got {got:?}, want {reference:?} ({error} ULP)"
        );
    }
}

#[test]
fn positive_ei_below_40_within_2_ulp() {
    // (0, 40]: every row edge of the kernel's tables, the switches, tiny and subnormal x and
    // random points. xsf's power series up to 40 lost up to 17 ULP here.
    let mut failures = Vec::new();
    for (x, reference) in reference_rows(include_str!("data/expi_low_f64.csv")) {
        let got = tsci_specials::expi(x);
        let error = got.to_bits().abs_diff(reference.to_bits());
        if !got.is_finite() || got.is_sign_negative() != reference.is_sign_negative() || error > 2 {
            failures.push(format!(
                "x={x:?}, got {got:?}, want {reference:?} ({error} ULP)"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
