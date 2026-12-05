//! Check the `f64` kernels of `I_0`, `I_1`, `K_0`, `K_1` and their scaled forms against Arb
//! (`scripts/gen_ik_f64.py`, checked against mpmath): at every switch with its neighbours (0.5,
//! each interval of the table, 700, 709.78, 1024, `2^-40`, `2^-1021`), the overflow of `I_n`,
//! the underflow of `K_n`, subnormal and random arguments. Within 2 ulp everywhere (Cephes' kernels,
//! until this test, were up to 9.6 ulp from `I_1`, 7.6 from `K_0` and 12.8 from `k0e` on
//! `[0.5, 2]`, where `chbevl(x^2 - 2) - ln(x/2) I_0(x)` cancels), with the class (`0`, `inf`,
//! NaN) and sign of the reference.

/// The ulp distance of two `f64` of the same sign (subnormals in units of `2^-1074`).
fn distance(a: f64, b: f64) -> u64 {
    if a.is_sign_negative() != b.is_sign_negative() {
        return if a == 0.0 && b == 0.0 { 0 } else { u64::MAX };
    }
    a.to_bits().abs_diff(b.to_bits())
}

type UnaryKernel = fn(f64) -> f64;

const FUNCTIONS: [(&str, UnaryKernel); 8] = [
    ("i0", tsci_specials::i0::<f64>),
    ("i0e", tsci_specials::i0e::<f64>),
    ("i1", tsci_specials::i1::<f64>),
    ("i1e", tsci_specials::i1e::<f64>),
    ("k0", tsci_specials::k0::<f64>),
    ("k0e", tsci_specials::k0e::<f64>),
    ("k1", tsci_specials::k1::<f64>),
    ("k1e", tsci_specials::k1e::<f64>),
];

#[test]
fn ik_f64_within_two_ulp_of_arb() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for row in include_str!("data/ik_f64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let mut fields = row
            .split(',')
            .map(|h| f64::from_bits(u64::from_str_radix(h, 16).unwrap()));
        let x = fields.next().unwrap();
        for ((name, f), reference) in FUNCTIONS.iter().zip(fields) {
            let got = f(x);
            let ok = if reference.is_nan() {
                got.is_nan()
            } else if reference.is_infinite() || reference == 0.0 {
                got == reference
            } else {
                got.is_finite() && distance(got, reference) <= 2
            };
            if !ok {
                failures.push(format!(
                    "{name}({x:?}) = {got:?}, want {reference:?} ({} ulp)",
                    distance(got, reference)
                ));
            }
            checked += 1;
        }
    }
    assert!(checked > 8000, "{checked} values");
    assert!(
        failures.is_empty(),
        "{} of {checked} values:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The special values of xsf and SciPy, kept by the new kernels.
#[test]
fn ik_f64_special_values() {
    let inf = f64::INFINITY;
    let bits = f64::to_bits;
    for x in [inf, -inf, f64::NAN] {
        assert!(tsci_specials::i0(x).is_nan(), "i0({x})");
        assert!(tsci_specials::i1(x).is_nan(), "i1({x})");
    }
    assert_eq!(bits(tsci_specials::i0e(inf)), bits(0.0));
    assert_eq!(bits(tsci_specials::i0e(-inf)), bits(0.0));
    assert_eq!(bits(tsci_specials::i1e(inf)), bits(0.0));
    assert_eq!(bits(tsci_specials::i1e(-inf)), bits(-0.0));
    for z in [0.0, -0.0] {
        assert_eq!(tsci_specials::i0(z), 1.0);
        assert_eq!(tsci_specials::i0e(z), 1.0);
        // xsf and SciPy: +0 at both zeros.
        assert_eq!(bits(tsci_specials::i1(z)), bits(0.0));
        assert_eq!(bits(tsci_specials::i1e(z)), bits(0.0));
    }
    for f in [
        tsci_specials::k0::<f64>,
        tsci_specials::k0e,
        tsci_specials::k1,
        tsci_specials::k1e,
    ] {
        assert_eq!(f(0.0), inf);
        assert_eq!(f(-0.0), inf);
        assert!(f(-1.0).is_nan() && f(-inf).is_nan() && f(f64::NAN).is_nan());
        assert!(f(-f64::MIN_POSITIVE).is_nan());
    }
    for f in [
        tsci_specials::k0::<f64>,
        tsci_specials::k0e,
        tsci_specials::k1,
        tsci_specials::k1e,
    ] {
        assert_eq!(bits(f(inf)), bits(0.0));
    }
    for f in [
        tsci_specials::i0e::<f64>,
        tsci_specials::i1e,
        tsci_specials::k0e,
        tsci_specials::k1e,
    ] {
        assert!(f(f64::NAN).is_nan());
    }
    // `I_1(2^-1074) = 2^-1074 (1/2 + 2^-2151)` rounds up, while the scaled value is below the
    // halfway point and rounds to zero. At three minimum subnormals, the scaled value is just
    // below 1.5 subnormals and rounds down to one.
    assert_eq!(tsci_specials::i1(f64::from_bits(1)), f64::from_bits(1));
    assert_eq!(tsci_specials::i1(-f64::from_bits(1)), -f64::from_bits(1));
    assert_eq!(tsci_specials::i1e(f64::from_bits(1)), 0.0);
    assert_eq!(tsci_specials::i1e(f64::from_bits(3)), f64::from_bits(1));
}
