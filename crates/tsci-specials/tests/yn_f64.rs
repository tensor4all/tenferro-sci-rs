//! f64 `Y_n` near its zeros and at the large-order algorithm boundaries.

fn ulp(x: f64) -> f64 {
    let x = x.abs();
    f64::from_bits(x.to_bits() + 1) - x
}

fn read_f64(bits: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(bits, 16).unwrap())
}

#[test]
fn yn_matches_arb_near_zeros_and_switches() {
    let mut failures = Vec::new();
    let mut rows = 0;
    let mut worst = (0.0_f64, 0_i64, 0.0_f64);
    let mut worst_zero = 0.0_f64;
    for row in include_str!("data/yn_f64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let mut fields = row.split(',');
        let n: i64 = fields.next().unwrap().parse().unwrap();
        let x = read_f64(fields.next().unwrap());
        let reference = read_f64(fields.next().unwrap());
        let amplitude = read_f64(fields.next().unwrap());
        let near_zero = fields.next().unwrap() == "1";
        let got = tsci_specials::yn(n, x);
        let scaled_error = (got - reference).abs() / ulp(amplitude);
        // Next to zeros the result comes from the local Taylor series about a tabulated zero
        // (x < 40), Debye's expansion, or the double-word recurrence; the fixture measures at
        // most 9.0 amplitude-ULP, so allow 16 to leave rounding headroom.
        let allowed = if near_zero { 16.0 } else { 64.0 };
        let recurrence_regression_limit = match (n, x.to_bits()) {
            (31, 0x40120d386ace5b08) => Some(9.0),
            (150, 0x405fc0872e6da71b) => Some(7.0),
            (500, 0x407cbfaa3a410ca2) => Some(14.0),
            // xsf's worst points below the transition (49 to 83 amplitude-ULP); the
            // recurrence with compensated steps keeps them within 10.
            (500, 0x407aeff3e06ab53b)
            | (500, 0x407ce1ae73d556c8)
            | (999, 0x408d5e97a381e274)
            | (999, 0x408e63e7a9ccef57) => Some(10.0),
            _ => None,
        };
        let sign_ok = reference == 0.0 || got.is_sign_negative() == reference.is_sign_negative();
        let nonzero_ok = reference == 0.0 || got != 0.0;
        if scaled_error > worst.0 {
            worst = (scaled_error, n, x);
        }
        if near_zero {
            worst_zero = worst_zero.max(scaled_error);
        }
        if !(got.is_finite() && scaled_error <= allowed && sign_ok && nonzero_ok) {
            failures.push(format!(
                "yn({n}, {x:?}) = {got:?}, want {reference:?}, amplitude {amplitude:?}, {scaled_error:.3} amplitude-ULP (allowed {allowed:.1})"
            ));
        }
        if let Some(limit) = recurrence_regression_limit
            && scaled_error > limit
        {
            failures.push(format!(
                "yn({n}, {x:?}) regressed to {scaled_error:.3} amplitude-ULP (baseline limit {limit:.1})"
            ));
        }
        if n > 0 && n & 1 == 1 {
            let negative = tsci_specials::yn(-n, x);
            if negative.to_bits() != (-got).to_bits() {
                failures.push(format!(
                    "yn({}, {x:?}) = {negative:?}, want exact odd-order sign flip of {got:?}",
                    -n
                ));
            }
        }
        rows += 1;
    }
    assert!(rows > 1_500, "only {rows} rows");
    assert!(
        failures.is_empty(),
        "{} of {rows} rows failed; worst overall was {:.3} amplitude-ULP at yn({}, {:?}); worst near a zero was {:.3}:\n{}",
        failures.len(),
        worst.0,
        worst.1,
        worst.2,
        worst_zero,
        failures.join("\n")
    );
}

#[test]
fn yn_tables_stay_compact() {
    // The zeros of Y_n are tabulated only below x = 41; above, yn computes the value next to a
    // zero at run time. Keep the generated source small.
    let size = include_str!("../src/xsf/yn/tables.rs").len();
    assert!(size < 100_000, "yn/tables.rs is {size} bytes");
}

#[test]
fn yn_large_order_is_bounded_and_classified() {
    assert_eq!(tsci_specials::yn(i64::MAX, 1.0), f64::NEG_INFINITY);
    assert_eq!(tsci_specials::yn(i64::MIN, 1.0), f64::NEG_INFINITY);
}
