//! Double-double `I_0`, `I_1`, `K_0`, `K_1` (plain and scaled) and `K_n` below the Debye switch
//! against Arb (#12). The fixture (scripts/gen_bessel_ik_df64.py) holds dense random two-word
//! arguments, every switch point and polynomial-piece boundary of the kernels with `lo = ±ulp/4`
//! neighbours, and the audit's hard points. The allowance is `16 2^-106` relative for the
//! `I`/`K` functions (documented: 1e-30, about `81 2^-106`) and the documented
//! `(3.5 |n| + 40) 2^-106` for `kn`, plus `2^-1074`; results below `2^-969` have a subnormal low
//! word and are held to `2^-52` relative.

#[cfg(feature = "xprec")]
use tsci_specials::{i0, i0e, i1, i1e, k0, k0e, k1, k1e, kn};
#[cfg(feature = "xprec")]
use xprec::Df64;

#[cfg(feature = "xprec")]
fn field_bits(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

#[test]
#[cfg(feature = "xprec")]
fn df64_ik_match_arb() {
    let unit = 2.0_f64.powi(-106);
    let mut count = 0;
    let mut worst = std::collections::BTreeMap::<String, f64>::new();
    for line in include_str!("data/bessel_ik_df64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let fields: Vec<_> = line.split(',').collect();
        let n: i64 = fields[1].parse().unwrap();
        let x = Df64::new_full(field_bits(fields[2]), field_bits(fields[3]));
        let want = Df64::new_full(field_bits(fields[4]), field_bits(fields[5]));
        let (got, units) = match fields[0] {
            "i0" => (i0(x), 16.0),
            "i0e" => (i0e(x), 16.0),
            "i1" => (i1(x), 16.0),
            "i1e" => (i1e(x), 16.0),
            "k0" => (k0(x), 16.0),
            "k0e" => (k0e(x), 16.0),
            "k1" => (k1(x), 16.0),
            "k1e" => (k1e(x), 16.0),
            "kn" => (kn(n, x), 3.5 * n.unsigned_abs() as f64 + 40.0),
            other => panic!("unknown function {other}"),
        };
        let size = want.hi().abs();
        let relative = if size < 2.0_f64.powi(-969) {
            f64::EPSILON
        } else {
            units * unit
        };
        let allowance = relative * size + f64::from_bits(1);
        let error = (got - want).abs().hi();
        let key = format!("{}({n})", fields[0]);
        let w = worst.entry(key).or_insert(0.0);
        *w = w.max(error / (size * unit).max(f64::MIN_POSITIVE));
        assert!(
            error <= allowance,
            "{}({n}, {x:?}) = {got:?}, want {want:?}; error {error:e}, allowance {allowance:e}",
            fields[0]
        );
        count += 1;
    }
    println!("worst error in units of 2^-106: {worst:?}");
    assert!(count >= 1900, "only checked {count} rows");
}

#[test]
#[cfg(feature = "xprec")]
fn df64_ik_symmetry() {
    // I_0 and exp(-|x|) I_0 are even, I_1 and exp(-|x|) I_1 odd, at every kernel.
    for &x in &[
        1e-300, 0.3, 1.0, 3.999, 4.0, 4.001, 17.5, 39.99, 40.0, 40.01, 123.0, 700.0,
    ] {
        let p = Df64::new_full(x, x * 2.0_f64.powi(-60));
        let m = -p;
        assert_eq!(i0(m), i0(p));
        assert_eq!(i0e(m), i0e(p));
        assert_eq!(i1(m), -i1(p));
        assert_eq!(i1e(m), -i1e(p));
    }
}

#[cfg(not(feature = "xprec"))]
#[test]
fn f64_i0_remains_available_without_xprec() {
    // The suite stays active in the no-default-features gate: I_0(1) = 1.2660658777520082.
    assert!((tsci_specials::i0(1.0_f64) - 1.2660658777520082).abs() <= 2e-16);
}
