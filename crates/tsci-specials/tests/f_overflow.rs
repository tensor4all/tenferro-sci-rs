use tsci_specials::{fdtr, fdtrc};

#[test]
fn f_distribution_overflowing_product() {
    // Zero absolute tolerance: these inputs are far into the upper tail at
    // enormous degrees of freedom, so the survival probabilities underflow.
    for (a, b, x) in [
        (1.7e308, 1.7e308, 1.1),
        (1e308, 1e308, 2.0),
        (1e200, f64::MAX, 1.797693134862316e108),
    ] {
        let lower = fdtr(a, b, x);
        let upper = fdtrc(a, b, x);
        println!("({a:e}, {b:e}, {x:e}): fdtr={lower:?}, fdtrc={upper:?}");
        assert_eq!(lower, 1.0);
        assert_eq!(upper, 0.0);
    }
}
