//! Zeros of `J_n`, `J_n'`, `Y_n` and `Y_n'` (#99), against the references of
//! `scripts/gen_bessel_zeros_reference.py`: mpmath with indices from counted sign changes,
//! and SciPy 1.16.3 parity separately.

use tsci_specials::{
    jn_zeros, jnjnp_zeros, jnp_zeros, jnyn_zeros, y0_zeros, y1_zeros, y1p_zeros, yn_zeros,
    ynp_zeros, BesselZerosError,
};

type Zeros = fn(i64, usize) -> Result<Vec<f64>, BesselZerosError>;
const FUNCTIONS: [(&str, Zeros); 4] = [
    ("jn", jn_zeros),
    ("jnp", jnp_zeros),
    ("yn", yn_zeros),
    ("ynp", ynp_zeros),
];

fn rows(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| l.split(',').map(|s| s.parse().unwrap()).collect())
        .collect()
}

/// The documented bound: `2 ε x`.
#[test]
fn zeros_match_mpmath() {
    let rows = rows(include_str!("data/bessel_zeros.csv"));
    assert!(rows.len() > 140);
    let mut worst = [(0.0, 0.0, 0.0); 4];
    for order in rows.chunk_by(|a, b| a[0] == b[0]) {
        let n = order[0][0];
        let nt = order.iter().map(|r| r[1] as usize).max().unwrap();
        for (f, (name, zeros)) in FUNCTIONS.iter().enumerate() {
            let got = zeros(n as i64, nt).unwrap();
            assert_eq!(got.len(), nt);
            for r in order {
                let (x, want) = (got[r[1] as usize - 1], r[2 + f]);
                let e = ((x - want) / want).abs() / f64::EPSILON;
                assert!(
                    e <= 2.0,
                    "{name}({n}, {}): {x:e}, want {want:e}: {e} eps",
                    r[1]
                );
                if e > worst[f].0 {
                    worst[f] = (e, n, r[1]);
                }
            }
        }
    }
    println!("worst error in eps, order, index: {worst:?}");
}

/// The documented bound: `16 ε` relative.
#[test]
fn values_at_the_zeros_match_mpmath() {
    let rows = rows(include_str!("data/bessel_zeros_values.csv"));
    assert_eq!(rows.len(), 13);
    let mut worst = 0.0_f64;
    for (f, zeros) in [y0_zeros, y1_zeros, y1p_zeros].into_iter().enumerate() {
        let (z, v) = zeros(1000).unwrap();
        assert_eq!(
            z,
            [yn_zeros, yn_zeros, ynp_zeros][f]([0, 1, 1][f], 1000).unwrap()
        );
        for r in &rows {
            let (got, want) = (v[r[0] as usize - 1], r[1 + f]);
            let e = ((got - want) / want).abs() / f64::EPSILON;
            assert!(
                e <= 16.0,
                "{f} at {}: {got:e}, want {want:e}: {e} eps",
                r[0]
            );
            worst = worst.max(e);
        }
    }
    println!("worst error in eps: {worst}");
}

/// SciPy's zeros agree to `1e-12` relative.
#[test]
fn zeros_match_scipy() {
    let rows = rows(include_str!("data/bessel_zeros_scipy.csv"));
    assert_eq!(rows.len(), 7 * 20);
    for order in rows.chunks(20) {
        let (j, jp, y, yp) = jnyn_zeros(order[0][0] as i64, 20).unwrap();
        for (k, r) in order.iter().enumerate() {
            for (got, want) in [j[k], jp[k], y[k], yp[k]].into_iter().zip(&r[2..]) {
                assert!((got - want).abs() <= 1e-12 * want, "{r:?}: {got:e}");
            }
        }
    }
}

/// SciPy sorts computed values, so the order of `J_1` and `J_0'` at a common zero depends on the
/// rounding (`J_1` first up to the tenth). The port always puts `J_1` first.
#[test]
fn modes_match_scipy() {
    let mut rows = rows(include_str!("data/bessel_zeros_modes_scipy.csv"));
    let mut swapped = 0;
    for i in 1..rows.len() {
        if rows[i - 1][1] == 0.0 && rows[i][1] == 1.0 && rows[i][0] - rows[i - 1][0] < 1e-9 {
            rows.swap(i - 1, i);
            swapped += 1;
        }
    }
    assert!(swapped <= 3, "{swapped}");
    let got = jnjnp_zeros(400).unwrap();
    assert_eq!((got.len(), rows.len()), (400, 400));
    for (z, r) in got.iter().zip(&rows) {
        let labels = [
            f64::from(z.order),
            z.index as f64,
            f64::from(u8::from(z.derivative)),
        ];
        assert_eq!(labels, r[1..], "at {}", z.zero);
        assert!((z.zero - r[0]).abs() <= 1e-10 * r[0], "{z:?}: {}", r[0]);
    }
}

/// `jnjnp_zeros` returns every zero below its last one, each once.
#[test]
fn modes_are_complete() {
    let got = jnjnp_zeros(3000).unwrap();
    assert!(got.windows(2).all(|w| w[0].zero <= w[1].zero));
    let last = got[2999].zero;
    let mut all = vec![0.0];
    for n in 0..=last as i64 {
        for zeros in [jn_zeros, jnp_zeros] {
            all.extend(zeros(n, 80).unwrap().into_iter().filter(|z| *z <= last));
        }
    }
    all.sort_by(f64::total_cmp);
    assert_eq!(all, got.iter().map(|z| z.zero).collect::<Vec<_>>());
}

/// DLMF 10.21.2 and 10.21.3: `n < j'_k < y_k < y'_k < j_k < j'_(k+1)`, and the zeros of
/// consecutive orders interlace. A skipped or repeated zero breaks both.
#[test]
fn zeros_interlace() {
    let nt = 40;
    let orders = [1, 2, 3, 4, 6, 9, 17, 33, 77, 150, 401, 998, 2500, 16_382];
    for n in orders {
        let (j, jp, y, yp) = jnyn_zeros(n, nt).unwrap();
        let next = jnyn_zeros(n + 1, nt).unwrap();
        assert!(jp[0] > n as f64);
        for k in 0..nt {
            assert!(jp[k] < y[k] && y[k] < yp[k] && yp[k] < j[k], "{n}, {k}");
            assert!(j[k] < next.0[k] && y[k] < next.2[k], "{n}, {k}");
            if k + 1 < nt {
                assert!(j[k] < jp[k + 1], "{n}, {k}");
                assert!(next.0[k] < j[k + 1] && next.2[k] < y[k + 1], "{n}, {k}");
            }
        }
    }
}

#[test]
fn conventions_and_errors() {
    for (_, zeros) in FUNCTIONS {
        assert_eq!(zeros(-7, 5), zeros(7, 5));
        assert_eq!(zeros(0, 0), Err(BesselZerosError::InvalidCount(0)));
        assert_eq!(
            zeros(0, usize::MAX),
            Err(BesselZerosError::InvalidCount(usize::MAX))
        );
        assert_eq!(
            zeros(16_384, 1),
            Err(BesselZerosError::InvalidOrder(16_384))
        );
        assert_eq!(
            zeros(i64::MIN, 1),
            Err(BesselZerosError::InvalidOrder(1 << 63))
        );
    }
    assert_eq!(jnp_zeros(0, 9), jn_zeros(1, 9));
    assert_eq!(ynp_zeros(0, 9), yn_zeros(1, 9));
    assert_eq!(jnyn_zeros(0, 0), Err(BesselZerosError::InvalidCount(0)));
    assert_eq!(y0_zeros(0), Err(BesselZerosError::InvalidCount(0)));
    assert_eq!(jnjnp_zeros(0), Err(BesselZerosError::InvalidCount(0)));
    assert_eq!(
        jnjnp_zeros(usize::MAX),
        Err(BesselZerosError::InvalidCount(usize::MAX))
    );
    assert_eq!(jnjnp_zeros(1).unwrap().len(), 1);
}

/// `tests/xsf_tests/test_cyzo.cpp` of scipy/xsf at
/// `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (both cases, real zeros), with its tolerances. Its
/// value for `Y_0` is `Y_1 = -Y_0'`.
#[test]
fn xsf_cyzo_real_zeros() {
    type RealZeros = fn(usize) -> Result<(Vec<f64>, Vec<f64>), BesselZerosError>;
    let relative = |got: f64, want: f64| (got - want).abs() / want.abs();
    // function, sign of the value, x5, v5, x140, x150, v150.
    let cases: [(RealZeros, f64, [f64; 5]); 3] = [
        (
            y0_zeros,
            -1.0,
            [
                13.361097473872764,
                -0.21835829659767134,
                437.4670627473985,
                468.882970138688,
                0.0368474938665893,
            ],
        ),
        (
            y1_zeros,
            1.0,
            [
                14.897442128336726,
                0.2065471103565926,
                439.03671919843214,
                470.4527027720758,
                -0.03678592741791805,
            ],
        ),
        (
            y1p_zeros,
            1.0,
            [
                16.44005800729328,
                0.19682760568385493,
                440.6063837622912,
                472.022442473055,
                -0.03672475095937137,
            ],
        ),
    ];
    for (zeros, sign, [x5, v5, x140, x150, v150]) in cases {
        let (z, v) = zeros(150).unwrap();
        assert!(relative(z[4], x5) <= 1e-12);
        assert!(relative(sign * v[4], v5) <= 5e-12);
        assert!(relative(z[139], x140) <= 1e-14);
        assert!(relative(z[149], x150) <= 1e-14);
        assert!(relative(sign * v[149], v150) <= 1e-13);
    }
}
