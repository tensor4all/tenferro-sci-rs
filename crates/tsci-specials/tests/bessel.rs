//! Identities of the integer-order Bessel functions (#12), independent of the mpmath tables:
//! the Wronskians (DLMF 10.5.2, 10.28.2), the recurrence in the order (10.6.1) across the
//! switches between the algorithms, and the behaviour of `kn` and `yn` at large order.
//! The `Df64` tests need the `xprec` feature.

#[cfg(feature = "xprec")]
use xprec::Df64;

/// `J_1 Y_0 - J_0 Y_1 = 2/(pi x)`, and `I_0 K_1 + I_1 K_0 = 1/x`, in `f64`: relative 1e-13 away from
/// the zeros (the left side is a difference of products of size `1/x`).
#[test]
fn f64_wronskians() {
    for x in [0.3, 1.0, 2.5, 7.0, 9.6, 30.0, 123.4] {
        let w = tsci_specials::j1(x) * tsci_specials::y0(x)
            - tsci_specials::j0(x) * tsci_specials::y1(x);
        let e = (w * core::f64::consts::PI * x / 2.0 - 1.0).abs();
        assert!(e < 1e-13, "J Y Wronskian at {x}: {e:e}");
    }
    for x in [0.3_f64, 1.0, 2.5, 7.0, 30.0, 100.0] {
        let w = tsci_specials::i0(x) * tsci_specials::k1(x)
            + tsci_specials::i1(x) * tsci_specials::k0(x);
        let e = (w * x - 1.0).abs();
        assert!(e < 1e-13, "I K Wronskian at {x}: {e:e}");
    }
}

/// The same in double-double, across every switch (1, 2, 40) and at huge arguments (the exact
/// phase reduction; beyond 1e100 the products have a subnormal low word, and those arguments
/// are checked against mpmath in `reference.rs`): relative 1e-28.
#[cfg(feature = "xprec")]
#[test]
fn df64_wronskians() {
    let pi = <Df64 as num_traits::FloatConst>::PI();
    for x in [
        0.3,
        0.999999,
        1.000001,
        1.9999999,
        2.0000001,
        5.5,
        20.0,
        39.9999999,
        40.0000001,
        77.7,
        1e3,
        1e6 + 0.3,
        1e12,
        1e50,
    ] {
        let x = Df64::from(x);
        let w = tsci_specials::j1(x) * tsci_specials::y0(x)
            - tsci_specials::j0(x) * tsci_specials::y1(x);
        let e = (w * pi * x / Df64::from(2.0) - Df64::from(1.0)).abs().hi();
        // The oscillating terms cancel to the Wronskian: absolute error eps times their size.
        assert!(e < 1e-28, "J Y Wronskian at {x:?}: {e:e}");
    }
    for x in [
        0.3, 0.999999, 1.000001, 5.5, 20.0, 39.9999999, 40.0000001, 77.7, 300.0,
    ] {
        let x = Df64::from(x);
        let w = tsci_specials::i0(x) * tsci_specials::k1(x)
            + tsci_specials::i1(x) * tsci_specials::k0(x);
        let e = (w * x - Df64::from(1.0)).abs().hi();
        assert!(e < 1e-28, "I K Wronskian at {x:?}: {e:e}");
    }
}

/// `K_(n+1) = K_(n-1) + 2n/x K_n` and `Y_(n+1) = 2n/x Y_n - Y_(n-1)` hold for the public
/// functions, `f64` and `Df64`, including `n = 31 -> 32` where xsf's `kn` stops.
#[test]
fn order_recurrences() {
    for x in [0.7_f64, 1.5, 3.0, 12.0, 60.0] {
        for n in [1_i64, 2, 10, 31, 40] {
            let nf = n as f64;
            let k = tsci_specials::kn(n + 1, x);
            let r = tsci_specials::kn(n - 1, x) + 2.0 * nf / x * tsci_specials::kn(n, x);
            assert!(((k - r) / k).abs() < 1e-13, "K recurrence n={n} x={x}");
            let y = tsci_specials::yn(n + 1, x);
            let r = 2.0 * nf / x * tsci_specials::yn(n, x) - tsci_specials::yn(n - 1, x);
            // Away from the zeros of Y_(n+1): absolute 1e-13 of the terms.
            let scale = (2.0 * nf / x * tsci_specials::yn(n, x))
                .abs()
                .max(tsci_specials::yn(n - 1, x).abs());
            assert!((y - r).abs() < 1e-13 * scale, "Y recurrence n={n} x={x}");
        }
    }
}

#[test]
fn kn_large_order_and_negative_order() {
    // xsf returns +inf for every |n| > 31; K_32(100) is 7.29e-43.
    let v = tsci_specials::kn(32, 100.0_f64);
    assert!((v / 7.290577483719562e-43 - 1.0).abs() < 1e-13, "{v:e}");
    assert_eq!(tsci_specials::kn(-32, 100.0_f64), v);
    assert_eq!(tsci_specials::kn(50, 1e-300_f64), f64::INFINITY);
    assert_eq!(tsci_specials::kn(40, 1e5_f64), 0.0);
    // Y_(-n) = (-1)^n Y_n.
    assert_eq!(
        tsci_specials::yn(-3, 2.0_f64),
        -tsci_specials::yn(3, 2.0_f64)
    );
    assert_eq!(
        tsci_specials::yn(-4, 2.0_f64),
        tsci_specials::yn(4, 2.0_f64)
    );
    #[cfg(feature = "xprec")]
    {
        let d = tsci_specials::kn(32, Df64::from(100.0)).hi();
        assert!((d / 7.290577483719562e-43 - 1.0).abs() < 1e-13, "{d:e}");
        let y = tsci_specials::yn(-3, Df64::from(2.0)).hi();
        assert!((y + tsci_specials::yn(3, 2.0_f64)).abs() < 1e-15, "{y:e}");
    }
}
