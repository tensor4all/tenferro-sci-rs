use std::sync::{Arc, Barrier};
use std::thread;

use super::*;
use crate::pointwise;

/// Orders reserved cold for `fixed_quad_concurrent_cold_init_and_fifo_eviction_preserve_bits_and_bound`
/// so the concurrent barrier genuinely races on uninitialized `SMALL_RULES` slots as well.
const COLD_SMALL_ORDERS: [usize; 6] = [3, 7, 19, 31, 47, 63];

#[test]
fn cached_nodes_and_weights_are_bitwise_identical_to_uncached() {
    let mut orders: Vec<usize> = (1..=256)
        .filter(|n| !COLD_SMALL_ORDERS.contains(n))
        .collect();
    orders.extend([512, 1000]);
    for n in orders {
        let (raw_x, raw_w) = compute_gauss_legendre(n);
        let (cached_x, cached_w) = gauss_legendre(n);
        assert_eq!(raw_x.len(), cached_x.len());
        for (i, (&a, &b)) in raw_x.iter().zip(&cached_x).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "node mismatch at n={n}, i={i}");
        }
        for (i, (&a, &b)) in raw_w.iter().zip(&cached_w).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "weight mismatch at n={n}, i={i}");
        }
    }
}

#[test]
fn fixed_quad_concurrent_cold_init_and_fifo_eviction_preserve_bits_and_bound() {
    // Both COLD_SMALL_ORDERS (<= 64) and 300..390 (90 > LARGE_CACHE_CAPACITY = 64)
    // start cold so threads race on initial cache population and drive FIFO eviction.
    let mut orders: Vec<usize> = COLD_SMALL_ORDERS.to_vec();
    orders.extend(300..390);
    let max_n = *orders.iter().max().unwrap();

    // Ground truth directly from uncached `compute_gauss_legendre` before `fixed_quad` runs.
    let mut expected = vec![0u64; max_n + 1];
    let mut raw_y = Vec::new();
    let mut raw_fy = Vec::new();
    for &n in &orders {
        let (raw_x, raw_w) = compute_gauss_legendre(n);
        raw_y.resize(n, 0.0);
        raw_fy.resize(n, 0.0);
        let v = eval_fixed_quad(
            &mut pointwise(|x: f64| (-x * x).exp()),
            -1.5,
            2.5,
            &raw_x,
            &raw_w,
            &mut raw_y,
            &mut raw_fy,
        );
        expected[n] = v.to_bits();
    }

    let orders = Arc::new(orders);
    let expected = Arc::new(expected);
    let threads = 16;
    let barrier = Arc::new(Barrier::new(threads));

    let handles: Vec<_> = (0..threads)
        .map(|tid| {
            let barrier = Arc::clone(&barrier);
            let orders = Arc::clone(&orders);
            let expected = Arc::clone(&expected);
            thread::spawn(move || {
                barrier.wait();
                let len = orders.len();
                for round in 0..3 {
                    for step in 0..len {
                        let idx = (step + tid * 7 + round * 13) % len;
                        let n = orders[idx];
                        let got = fixed_quad(&mut pointwise(|x: f64| (-x * x).exp()), -1.5, 2.5, n)
                            .unwrap();
                        assert_eq!(
                            got.to_bits(),
                            expected[n],
                            "thread {tid} round {round} n={n}"
                        );
                    }
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    let retained = LARGE_RULES
        .get()
        .expect("large rule cache initialized")
        .read()
        .unwrap()
        .len();
    assert_eq!(
        retained, LARGE_CACHE_CAPACITY,
        "large rule cache must stay bounded at {LARGE_CACHE_CAPACITY}, got {retained}"
    );

    // Also verify cached node/weight bits for the reserved cold small orders.
    for n in COLD_SMALL_ORDERS {
        let (raw_x, raw_w) = compute_gauss_legendre(n);
        let (cached_x, cached_w) = gauss_legendre(n);
        assert_eq!(raw_x.len(), cached_x.len());
        for (i, (&a, &b)) in raw_x.iter().zip(&cached_x).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "node mismatch at n={n}, i={i}");
        }
        for (i, (&a, &b)) in raw_w.iter().zip(&cached_w).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "weight mismatch at n={n}, i={i}");
        }
    }
}
