//! Check the `f64` J0, Y0, J1 and Y1 against mpmath (`scripts/gen_jy_f64.py`): relatively next to
//! their zeros below `11 pi` (the first 10 or 11 of each, from the second for Y0 and Y1), and in
//! units of the modulus `sqrt(J^2 + Y^2)` at the switch points and random points up to `2e6`.

/// Relative tolerance next to the zeros, in ULP of the value.
const NEAR_ZERO_ULP: f64 = 3.0;
/// Tolerance elsewhere, in ULP of `max(|value|, modulus)`.
const SCALED_ULP: f64 = 3.0;

fn ulp(v: f64) -> f64 {
    let a = v.abs();
    if a < f64::MIN_POSITIVE {
        return f64::from_bits(1);
    }
    f64::from_bits(a.to_bits() + 1) - a
}

#[test]
fn j0_y0_j1_y1_relatively_accurate_next_to_zeros_and_scaled_elsewhere() {
    let mut failures = Vec::new();
    let mut rows = 0;
    for row in include_str!("data/jy_f64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let fields: Vec<&str> = row.split(',').collect();
        let word = |i: usize| f64::from_bits(u64::from_str_radix(fields[i], 16).unwrap());
        let (fun, x, reference, modulus, kind) = (fields[0], word(1), word(2), word(3), fields[4]);
        let got = match fun {
            "j0" => tsci_specials::j0(x),
            "y0" => tsci_specials::y0(x),
            "j1" => tsci_specials::j1(x),
            "y1" => tsci_specials::y1(x),
            _ => panic!("unknown function {fun}"),
        };
        let error = (got - reference).abs();
        let (ulps, limit) = if kind == "z" {
            (error / ulp(reference), NEAR_ZERO_ULP)
        } else {
            (error / ulp(reference.abs().max(modulus)), SCALED_ULP)
        };
        let same_sign = got.is_sign_negative() == reference.is_sign_negative();
        if !(got.is_finite() && same_sign && ulps <= limit) {
            failures.push(format!(
                "{fun}({x:?}) = {got:?}, want {reference:?} ({ulps:.3e} ULP, {kind})"
            ));
        }
        rows += 1;
    }
    assert!(rows > 1500, "{rows} rows");
    assert!(
        failures.is_empty(),
        "{} of {rows} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
