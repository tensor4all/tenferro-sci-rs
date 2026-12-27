//! Zeros of the Airy and Kelvin functions (#99), against the references of
//! `scripts/gen_airy_kelvin_zeros_reference.py`: mpmath with indices from counted sign changes,
//! and SciPy 1.16.3 parity separately.

use tsci_specials::{
    ai_zeros, bei_zeros, beip_zeros, ber_zeros, berp_zeros, bi_zeros, kei_zeros, keip_zeros,
    kelvin_zeros, ker_zeros, kerp_zeros, BesselZerosError,
};

fn rows(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| l.split(',').map(|s| s.parse().unwrap()).collect())
        .collect()
}

fn airy(nt: usize) -> [Vec<f64>; 8] {
    let (a, ap, ai, aip) = ai_zeros(nt).unwrap();
    let (b, bp, bi, bip) = bi_zeros(nt).unwrap();
    [a, ap, ai, aip, b, bp, bi, bip]
}

/// Asserts the relative error `tolerance` in all eight columns and prints the largest one.
fn compare(got: &[Vec<f64>; 8], rows: &[Vec<f64>], tolerance: f64) {
    let mut worst = [(0.0, 0.0); 8];
    for r in rows {
        for (i, column) in got.iter().enumerate() {
            let (x, want) = (column[r[0] as usize - 1], r[1 + i]);
            assert!(x.is_finite(), "column {i}, zero {}: {x}", r[0]);
            let e = ((x - want) / want).abs() / f64::EPSILON;
            if e > worst[i].0 {
                worst[i] = (e, r[0]);
            }
        }
    }
    println!("worst error in eps, index: {worst:.2?}");
    assert!(
        worst.iter().all(|w| w.0 * f64::EPSILON <= tolerance),
        "{worst:?}"
    );
}

#[test]
#[should_panic(expected = "column 3, zero 1: NaN")]
fn compare_rejects_nan() {
    let mut got = airy(1);
    got[3][0] = f64::NAN;
    let rows = rows(include_str!("data/airy_zeros.csv"));
    compare(&got, &rows[..1], 4.0 * f64::EPSILON);
}

/// The documented bound: `4 ε`.
#[test]
fn airy_zeros_match_mpmath() {
    let rows = rows(include_str!("data/airy_zeros.csv"));
    assert_eq!(rows.len(), 26);
    compare(&airy(20_000), &rows, 4.0 * f64::EPSILON);
}

/// The documented bound: `8 ε`.
#[test]
fn kelvin_zeros_match_mpmath() {
    let rows = rows(include_str!("data/kelvin_zeros.csv"));
    assert_eq!(rows.len(), 27);
    compare(&kelvin_zeros(5000).unwrap(), &rows, 8.0 * f64::EPSILON);
}

/// SciPy's values are off by up to `2.5e-11`.
#[test]
fn zeros_match_scipy() {
    let airy_rows = rows(include_str!("data/airy_zeros_scipy.csv"));
    let kelvin_rows = rows(include_str!("data/kelvin_zeros_scipy.csv"));
    assert_eq!((airy_rows.len(), kelvin_rows.len()), (50, 50));
    compare(&airy(50), &airy_rows, 1e-10);
    compare(&kelvin_zeros(50).unwrap(), &kelvin_rows, 1e-10);
}

/// No zero is skipped or repeated, also where the constants, the iteration and the phase meet.
#[test]
fn zeros_interlace() {
    let [a, ap, _, _, b, bp, _, _] = airy(300);
    let [ber, bei, ker, kei, berp, beip, kerp, keip] = kelvin_zeros(300).unwrap();
    for k in 0..299 {
        // DLMF 9.9(i).
        assert!(
            ap[k] > b[k] && b[k] > bp[k] && bp[k] > a[k] && a[k] > ap[k + 1],
            "{k}"
        );
        // The phases of DLMF 10.70 increase in this order.
        let z = [
            ker[k],
            ber[k],
            kerp[k],
            kei[k],
            beip[k],
            bei[k],
            keip[k],
            berp[k],
            ker[k + 1],
        ];
        // Zeros with the same leading phase: (ber, ker'), (kei, bei'), (bei, kei').
        for (i, j) in [
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 3),
            (1, 4),
            (2, 4),
            (3, 5),
            (4, 5),
            (5, 7),
            (6, 7),
            (7, 8),
        ] {
            assert!(z[i] < z[j] && z[j] - z[i] < 2.7, "{k}: {i} {j} {z:?}");
        }
    }
}

#[test]
fn conventions_and_errors() {
    type Zeros = fn(usize) -> Result<Vec<f64>, BesselZerosError>;
    let each: [Zeros; 8] = [
        ber_zeros, bei_zeros, ker_zeros, kei_zeros, berp_zeros, beip_zeros, kerp_zeros, keip_zeros,
    ];
    let all = kelvin_zeros(12).unwrap();
    for (zeros, want) in each.into_iter().zip(&all) {
        assert_eq!(zeros(12).as_ref(), Ok(want));
        assert_eq!(zeros(0), Err(BesselZerosError::InvalidCount(0)));
    }
    assert_eq!(kelvin_zeros(0), Err(BesselZerosError::InvalidCount(0)));
    for nt in [0, usize::MAX] {
        assert_eq!(ai_zeros(nt), Err(BesselZerosError::InvalidCount(nt)));
        assert_eq!(bi_zeros(nt), Err(BesselZerosError::InvalidCount(nt)));
        assert_eq!(ber_zeros(nt), Err(BesselZerosError::InvalidCount(nt)));
    }
}
