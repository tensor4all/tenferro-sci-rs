//! Argument validation, batching and subinterval lists of `quad` (exact assertions).

use tsci_integrate::{pointwise, quad, QuadOptions, QuadratureError};

fn opts() -> QuadOptions {
    QuadOptions::default()
}

#[test]
fn invalid_arguments_are_errors() {
    let mut f = pointwise(|x| x);
    let bad_limit = QuadOptions { limit: 0, ..opts() };
    assert_eq!(
        quad(&mut f, 0.0, 1.0, &bad_limit).unwrap_err(),
        QuadratureError::InvalidLimit { limit: 0 }
    );
    let bad_tol = QuadOptions {
        epsabs: 0.0,
        epsrel: 1e-15,
        ..opts()
    };
    assert_eq!(
        quad(&mut f, 0.0, 1.0, &bad_tol).unwrap_err(),
        QuadratureError::InvalidTolerance {
            epsabs: 0.0,
            epsrel: 1e-15
        }
    );
    let pts = QuadOptions {
        points: vec![0.5],
        ..opts()
    };
    assert_eq!(
        quad(&mut f, 0.0, f64::INFINITY, &pts).unwrap_err(),
        QuadratureError::PointsWithInfiniteLimit
    );
    let nan_pt = QuadOptions {
        points: vec![f64::NAN],
        ..opts()
    };
    assert_eq!(
        quad(&mut f, 0.0, 1.0, &nan_pt).unwrap_err(),
        QuadratureError::NanPoint
    );
    let many = QuadOptions {
        limit: 2,
        points: vec![0.2, 0.5],
        ..opts()
    };
    assert_eq!(
        quad(&mut f, 0.0, 1.0, &many).unwrap_err(),
        QuadratureError::TooManyPoints {
            points: 2,
            limit: 2
        }
    );
    assert!(matches!(
        quad(&mut f, f64::NAN, 1.0, &opts()),
        Err(QuadratureError::InvalidLimits { .. })
    ));
    assert!(matches!(
        quad(&mut f, f64::INFINITY, f64::INFINITY, &opts()),
        Err(QuadratureError::InvalidLimits { .. })
    ));
}

#[test]
fn batches_are_the_rule_nodes_and_sum_to_neval() {
    // QAGS/QAGP: 21 nodes per rule application; QAGI: 15 (30 for both limits infinite).
    for (a, b, per) in [
        (0.0, 1.0, 21usize),
        (0.0, f64::INFINITY, 15),
        (f64::NEG_INFINITY, f64::INFINITY, 30),
    ] {
        let mut sizes = Vec::new();
        let mut f = |x: &[f64], out: &mut [f64]| {
            sizes.push(x.len());
            for (o, &xi) in out.iter_mut().zip(x) {
                *o = 1.0 / (1.0 + xi * xi) + (-xi.abs()).exp();
            }
        };
        let r = quad(&mut f, a, b, &opts()).unwrap();
        assert!(
            sizes.iter().all(|&s| s == per),
            "batch sizes {sizes:?} must all be {per}"
        );
        assert_eq!(
            sizes.iter().sum::<usize>(),
            r.neval,
            "evaluations handed out equal neval"
        );
    }
}

#[test]
fn subinterval_lists_partition_the_range() {
    let mut f = pointwise(|x: f64| x.abs().sqrt());
    let r = quad(&mut f, -1.0, 2.0, &opts()).unwrap();
    assert_eq!(r.alist.len(), r.last);
    assert_eq!(r.blist.len(), r.last);
    assert_eq!(r.rlist.len(), r.last);
    assert_eq!(r.elist.len(), r.last);
    let mut pieces: Vec<(f64, f64)> = r
        .alist
        .iter()
        .copied()
        .zip(r.blist.iter().copied())
        .collect();
    pieces.sort_by(|p, q| p.0.total_cmp(&q.0));
    assert_eq!(pieces.first().unwrap().0, -1.0);
    assert_eq!(pieces.last().unwrap().1, 2.0);
    for w in pieces.windows(2) {
        assert_eq!(
            w[0].1, w[1].0,
            "adjacent subintervals share an end point (exact)"
        );
    }
}
