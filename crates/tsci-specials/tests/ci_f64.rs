//! Check Ci around its first two positive zeros, 0.6165... and 3.3841..., and above 4
//! around its zeros next to k pi, for both signs of the argument.

#[test]
fn ci_keeps_sign_and_accuracy_around_its_first_two_positive_zeros() {
    let mut failures = Vec::new();
    for row in include_str!("data/ci_zero_f64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let mut fields = row.split(',');
        let mut next = || f64::from_bits(u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
        let (x, si_reference, ci_reference) = (next(), next(), next());
        for sign in [1.0, -1.0] {
            // For x < 0 the second value is the real part Ci(|x|).
            let (si, ci) = tsci_specials::sici(sign * x);
            let ulps = ci.to_bits().abs_diff(ci_reference.to_bits());
            // Inside the intervals the error is relative; the adjacent inputs
            // outside them are on xsf's paths, accurate in absolute terms.
            let accurate = if (0.5..=0.75).contains(&x) || (2.0..=4.0).contains(&x) {
                ulps <= 4
            } else {
                (ci - ci_reference).abs() <= 8e-16
            };
            let same_sign = ci != 0.0 && ci.is_sign_negative() == ci_reference.is_sign_negative();
            if !(ci.is_finite() && same_sign && accurate) {
                failures.push(format!(
                    "Ci({:?}) = {ci:?}, want {ci_reference:?} ({ulps} ULP)",
                    sign * x
                ));
            }
            // Si must not change.
            if si.to_bits().abs_diff((sign * si_reference).to_bits()) > 8 {
                failures.push(format!(
                    "Si({:?}) = {si:?}, want {:?}",
                    sign * x,
                    sign * si_reference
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

#[test]
fn ci_keeps_sign_and_accuracy_around_its_zeros_above_4() {
    let mut failures = Vec::new();
    for row in include_str!("data/ci_large_f64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let mut fields = row.split(',');
        let mut next = || f64::from_bits(u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
        let (x, si_reference, ci_reference) = (next(), next(), next());
        // (4, 128): the half-pieces; above: xsf's f and g, with the phase form next to a
        // zero below 2^53.
        let (ci_bound, si_bound) = if x < 128.0 { (3, 1) } else { (4, 2) };
        for sign in [1.0, -1.0] {
            // For x < 0 the second value is the real part Ci(|x|).
            let (si, ci) = tsci_specials::sici(sign * x);
            let ulps = ci.to_bits().abs_diff(ci_reference.to_bits());
            let si_ulps = si.to_bits().abs_diff((sign * si_reference).to_bits());
            let same_sign = ci != 0.0 && ci.is_sign_negative() == ci_reference.is_sign_negative();
            if !(ci.is_finite() && same_sign && ulps <= ci_bound) {
                failures.push(format!(
                    "Ci({:?}) = {ci:?}, want {ci_reference:?} ({ulps} ULP)",
                    sign * x
                ));
            }
            if si_ulps > si_bound {
                failures.push(format!(
                    "Si({:?}) = {si:?}, want {:?} ({si_ulps} ULP)",
                    sign * x,
                    sign * si_reference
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
