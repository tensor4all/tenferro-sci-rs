//! f64 `lambertw` (both real branches) and `spence` against mpmath, in ULPs of the correctly
//! rounded value (`scripts/gen_lambertw_spence_f64.py`): the switches of the kernels, the
//! branch point of W, the zero of spence at 1, and random points over the whole range.

fn rows(text: &str) -> impl Iterator<Item = Vec<&str>> {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split(',').collect())
}

fn float(hex: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
}

fn ulps(got: f64, want: f64) -> u64 {
    if got.is_sign_negative() != want.is_sign_negative() {
        return u64::MAX;
    }
    got.to_bits().abs_diff(want.to_bits())
}

#[test]
fn lambertw_f64_is_within_2_ulp() {
    let mut failures = Vec::new();
    let mut count = 0;
    for row in rows(include_str!("data/lambertw_f64.csv")) {
        let (x, k, want) = (float(row[0]), row[1].parse::<i64>().unwrap(), float(row[2]));
        let got = tsci_specials::lambertw(x, k);
        let d = ulps(got, want);
        count += 1;
        if !(got.is_finite() && d <= 2) {
            failures.push(format!("W_{k}({x:?}) = {got:?}, want {want:?} ({d} ULP)"));
        }
    }
    assert!(count > 1500, "{count} rows");
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn spence_f64_is_within_3_ulp() {
    let mut failures = Vec::new();
    let mut count = 0;
    for row in rows(include_str!("data/spence_f64.csv")) {
        let (x, want) = (float(row[0]), float(row[1]));
        let got = tsci_specials::spence(x);
        let d = ulps(got, want);
        count += 1;
        if !(got.is_finite() && d <= 3) {
            failures.push(format!("spence({x:?}) = {got:?}, want {want:?} ({d} ULP)"));
        }
    }
    assert!(count > 700, "{count} rows");
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn lambertw_and_spence_special_values() {
    // The f64 nearest -1/e is xsf's branch point; both branches return -1 there.
    let z0 = -0.36787944117144233_f64;
    assert_eq!(tsci_specials::lambertw(z0, 0), -1.0);
    assert_eq!(tsci_specials::lambertw(z0, -1), -1.0);
    assert!(tsci_specials::lambertw(f64::from_bits(z0.to_bits() + 1), 0).is_nan());
    assert_eq!(tsci_specials::lambertw(0.0, 0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        tsci_specials::lambertw(-0.0, 0).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(tsci_specials::lambertw(0.0, -1), f64::NEG_INFINITY);
    assert_eq!(tsci_specials::lambertw(f64::INFINITY, 0), f64::INFINITY);
    assert!(tsci_specials::lambertw(f64::NEG_INFINITY, 0).is_nan());
    assert!(tsci_specials::lambertw(0.5, -1).is_nan());
    assert!(tsci_specials::lambertw(f64::NAN, 0).is_nan());
    assert!(tsci_specials::lambertw(0.5, 1).is_nan());
    assert_eq!(tsci_specials::spence(1.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        tsci_specials::spence(0.0),
        core::f64::consts::PI.powi(2) / 6.0
    );
    assert!(tsci_specials::spence(f64::INFINITY).is_nan());
    assert!(tsci_specials::spence(-1e-300).is_nan());
    assert!(tsci_specials::spence(f64::NAN).is_nan());
}

#[test]
fn lambertw_f64_w0_switch_is_within_2_ulp() {
    // Correctly rounded Arb reference for this binary64 switch neighbour (384-bit precision).
    let x = f64::from_bits(0x3fac_28f5_c28f_5c2c);
    let want = f64::from_bits(0x3faa_ba49_bbdd_95e7);
    let got = tsci_specials::lambertw(x, 0);
    assert!(ulps(got, want) <= 2, "W₀({x:?}) = {got:?}, want {want:?}");
}

#[test]
fn lambertw_f64_wm1_nearzero_is_within_2_ulp() {
    // Correctly rounded Arb reference for this binary64 tail input (384-bit precision).
    let x = f64::from_bits(0xb6d1_4c94_4c56_afa1);
    let want = f64::from_bits(0xc05a_7219_888b_c027);
    let got = tsci_specials::lambertw(x, -1);
    assert!(ulps(got, want) <= 2, "W₋₁({x:?}) = {got:?}, want {want:?}");
}
