//! Heap allocations of a two-operand einsum with a conjugated operand.
//!
//! A test binary of its own: the counting global allocator sees every
//! allocation of the process, so it runs one serial measurement at a time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::{ConcreteEinsumPlan, ConjMask, EinsumOps, EinsumOptions};
use tenferro_tensor::{
    Conj, DType, Dest, DotGeneralAccumulation, DotGeneralConfig, Tensor, TensorDot, TensorRead,
    TensorView, TensorWrite,
};

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static MAX_SINGLE: AtomicUsize = AtomicUsize::new(0);
static SERIAL: Mutex<()> = Mutex::new(());

// SAFETY: forwards every call to `System` unchanged and only counts sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOCS.fetch_add(1, Ordering::SeqCst);
            BYTES.fetch_add(layout.size(), Ordering::SeqCst);
            MAX_SINGLE.fetch_max(layout.size(), Ordering::SeqCst);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` with this `layout`.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[derive(Clone, Copy, Debug)]
struct Stats {
    allocs: usize,
    bytes: usize,
    max_single: usize,
}

fn measure<R>(f: impl FnOnce() -> R) -> (R, Stats) {
    ALLOCS.store(0, Ordering::SeqCst);
    BYTES.store(0, Ordering::SeqCst);
    MAX_SINGLE.store(0, Ordering::SeqCst);
    let result = f();
    let stats = Stats {
        allocs: ALLOCS.load(Ordering::SeqCst),
        bytes: BYTES.load(Ordering::SeqCst),
        max_single: MAX_SINGLE.load(Ordering::SeqCst),
    };
    (result, stats)
}

fn c64_tensor(shape: &[usize], seed: usize) -> Tensor {
    let n: usize = shape.iter().product();
    let data = (0..n)
        .map(|i| {
            Complex64::new(
                ((i + seed) % 7) as f64 * 0.5 - 1.5,
                ((i * 3 + seed) % 5) as f64 * 0.25 - 0.5,
            )
        })
        .collect::<Vec<_>>();
    Tensor::from_vec_col_major(shape.to_vec(), data).expect("c64 tensor")
}

/// Run one contraction on this thread first: faer's x86 GEMM backend reserves
/// a thread-local page pool on a thread's first GEMM, once per thread and
/// independent of the contraction, which would mask the run.
fn warm_this_thread() {
    let a = c64_tensor(&[8, 8], 0);
    let b = c64_tensor(&[8, 8], 1);
    let mut engine = CpuEngine::serial();
    [&a, &b]
        .einsum("ij,jk->ik", &mut engine)
        .expect("warmup einsum");
}

/// Warm the contraction kernels for one operand order and output shape with
/// all conjugation flags, so the measured call is not charged for a one-time
/// thread-local kernel initialization.
fn warm_dot(
    engine: &mut CpuEngine,
    lhs: &Tensor,
    rhs: &Tensor,
    config: &DotGeneralConfig,
    out_shape: &[usize],
) {
    let out_len: usize = out_shape.iter().product();
    for (lhs_conj, rhs_conj) in [(false, false), (true, false), (false, true), (true, true)] {
        let out = engine
            .dot_general_with_conj_read(
                TensorRead::from_tensor(lhs),
                TensorRead::from_tensor(rhs),
                config,
                lhs_conj,
                rhs_conj,
            )
            .expect("warm dot");
        let mut into =
            Tensor::from_vec_col_major(out_shape.to_vec(), vec![Complex64::new(0.0, 0.0); out_len])
                .expect("warm out");
        let mut accumulation = DotGeneralAccumulation::overwrite(DType::C64).expect("overwrite");
        accumulation.lhs_conj = lhs_conj;
        accumulation.rhs_conj = rhs_conj;
        engine
            .dot_general_read_into_accum(
                TensorRead::from_tensor(lhs),
                TensorRead::from_tensor(rhs),
                config,
                accumulation,
                TensorWrite::from_tensor(&mut into),
            )
            .expect("warm dot into");
        drop(out);
    }
}

/// Populate the contraction plan cache for the measured shapes in both operand
/// orders with both conjugation flags, then empty the buffer pool, so the
/// measured call is not charged for a one-time plan build or a retained buffer.
fn warm_plans(engine: &mut CpuEngine, lhs: &Tensor, rhs: &Tensor) {
    let config = DotGeneralConfig {
        lhs_contracting_dims: tinyvec::tiny_vec![0],
        rhs_contracting_dims: tinyvec::tiny_vec![0],
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    warm_dot(engine, lhs, rhs, &config, &[lhs.shape()[1], rhs.shape()[1]]);
    warm_dot(engine, rhs, lhs, &config, &[rhs.shape()[1], lhs.shape()[1]]);
    engine.reset_buffer_pool();
}

#[test]
fn conjugated_binary_einsum_does_not_allocate_an_operand_sized_buffer() {
    let _serial = SERIAL.lock().expect("serial test lock");
    warm_this_thread();

    // A^H B: lhs[k, i] (400x12) and rhs[k, j] (400x4) -> out[i, j] (12x4).
    let lhs = c64_tensor(&[400, 12], 1);
    let rhs = c64_tensor(&[400, 4], 2);
    let operand_bytes = 400 * 4 * std::mem::size_of::<Complex64>();
    let options = EinsumOptions::default().conj(ConjMask::new([Conj::Yes, Conj::No]));

    let mut engine = CpuEngine::serial();
    warm_plans(&mut engine, &lhs, &rhs);
    let (value, with_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_with("ki,kj->ij", &options, &mut engine)
            .expect("einsum_with conj")
    });
    assert_eq!(value.shape(), &[12, 4]);
    println!("einsum_with conj: {with_stats:?} (operand bytes {operand_bytes})");

    engine.reset_buffer_pool();
    let mut out = Tensor::from_vec_col_major(vec![12, 4], vec![Complex64::new(0.0, 0.0); 12 * 4])
        .expect("out tensor");
    let (_, into_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_into(
                "ki,kj->ij",
                &options,
                &mut engine,
                Dest::overwrite(&mut out),
            )
            .expect("einsum_into conj")
    });
    println!("einsum_into conj: {into_stats:?}");

    let plan = ConcreteEinsumPlan::prepare(&[&lhs, &rhs], "ki,kj->ij", &options)
        .expect("prepare conj plan");
    engine.reset_buffer_pool();
    let (_, plan_stats) = measure(|| {
        plan.execute(&[&lhs, &rhs], &mut engine)
            .expect("plan execute conj")
    });
    println!("plan.execute conj: {plan_stats:?}");

    // Output permutation of the same dot_general: dot result [i, j] -> [j, i].
    engine.reset_buffer_pool();
    let (permuted, permuted_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_with("ki,kj->ji", &options, &mut engine)
            .expect("einsum_with conj permutation")
    });
    assert_eq!(permuted.shape(), &[4, 12]);
    println!("einsum_with conj permuted: {permuted_stats:?}");

    let rhs_conj_options = EinsumOptions::default().conj(ConjMask::new([Conj::No, Conj::Yes]));
    engine.reset_buffer_pool();
    let (_, rhs_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_with("ki,kj->ij", &rhs_conj_options, &mut engine)
            .expect("einsum_with rhs conj")
    });
    println!("einsum_with rhs conj: {rhs_stats:?}");

    let both_conj_options = EinsumOptions::default().conj(ConjMask::new([Conj::Yes, Conj::Yes]));
    engine.reset_buffer_pool();
    let (_, both_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_with("ki,kj->ij", &both_conj_options, &mut engine)
            .expect("einsum_with both conj")
    });
    println!("einsum_with both conj: {both_stats:?}");

    engine.reset_buffer_pool();
    let (_, accum_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_into(
                "ki,kj->ij",
                &options,
                &mut engine,
                Dest::accumulate(&mut out),
            )
            .expect("einsum_into accumulate conj")
    });
    println!("einsum_into accumulate conj: {accum_stats:?}");

    engine.reset_buffer_pool();
    let (_, scaled_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_into(
                "ki,kj->ij",
                &options,
                &mut engine,
                Dest::scaled(&mut out, Complex64::new(2.0, 1.0), Complex64::new(0.5, 0.0)),
            )
            .expect("einsum_into scaled conj")
    });
    println!("einsum_into scaled conj: {scaled_stats:?}");

    engine.reset_buffer_pool();
    let (_, plan_into_stats) = measure(|| {
        plan.execute_into(&[&lhs, &rhs], &mut engine, Dest::overwrite(&mut out))
            .expect("plan execute_into conj")
    });
    println!("plan.execute_into conj: {plan_into_stats:?}");

    // The same call without conjugation uses the same planning path and
    // allocation count.
    engine.reset_buffer_pool();
    let (_, plain_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum("ki,kj->ij", &mut engine)
            .expect("einsum plain")
    });
    println!("einsum plain: {plain_stats:?}");

    let all = [
        ("einsum_with", with_stats),
        ("einsum_into", into_stats),
        ("plan.execute", plan_stats),
        ("einsum_with permuted", permuted_stats),
        ("einsum_with rhs conj", rhs_stats),
        ("einsum_with both conj", both_stats),
        ("einsum_into accumulate", accum_stats),
        ("einsum_into scaled", scaled_stats),
        ("plan.execute_into", plan_into_stats),
    ];
    for (name, stats) in all {
        assert!(
            stats.max_single < operand_bytes,
            "{name}: an operand-sized buffer was allocated: {stats:?}, operand bytes {operand_bytes}"
        );
        assert!(
            stats.bytes < operand_bytes,
            "{name}: total allocation reached an operand-sized buffer: {stats:?}, operand bytes {operand_bytes}"
        );
    }
    assert!(
        with_stats.allocs <= plain_stats.allocs,
        "conjugated einsum_with must stay on the plain planning path: {with_stats:?} vs {plain_stats:?}"
    );
}

#[test]
fn conjugated_permuted_binary_einsum_does_not_allocate_an_operand_sized_buffer() {
    let _serial = SERIAL.lock().expect("serial test lock");
    warm_this_thread();

    // Batched dot with an output permutation: lhs[b, i, j] (4x12x100) and
    // rhs[b, j, k] (4x100x4) -> out[b, i, k] (4x12x4), while the dot result
    // order is [i, k, b].
    let lhs = c64_tensor(&[4, 12, 100], 1);
    let rhs = c64_tensor(&[4, 100, 4], 2);
    let out_shape = [4, 12, 4];
    let out_len: usize = out_shape.iter().product();
    let operand_bytes = 4 * 100 * 4 * std::mem::size_of::<Complex64>();
    let spec = "bij,bjk->bik";
    let options = EinsumOptions::default().conj(ConjMask::new([Conj::Yes, Conj::No]));

    let mut engine = CpuEngine::serial();
    let config = DotGeneralConfig {
        lhs_contracting_dims: tinyvec::tiny_vec![2],
        rhs_contracting_dims: tinyvec::tiny_vec![1],
        lhs_batch_dims: tinyvec::tiny_vec![0],
        rhs_batch_dims: tinyvec::tiny_vec![0],
    };
    warm_dot(&mut engine, &lhs, &rhs, &config, &[12, 4, 4]);
    let plan = ConcreteEinsumPlan::prepare(&[&lhs, &rhs], spec, &options)
        .expect("prepare permuted conj plan");
    let fill = || {
        Tensor::from_vec_col_major(out_shape.to_vec(), vec![Complex64::new(0.0, 0.0); out_len])
            .expect("out tensor")
    };

    engine.reset_buffer_pool();
    let (value, with_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_with(spec, &options, &mut engine)
            .expect("einsum_with permuted conj")
    });
    assert_eq!(value.shape(), out_shape);
    println!("einsum_with permuted conj: {with_stats:?} (operand bytes {operand_bytes})");

    engine.reset_buffer_pool();
    let mut out = fill();
    let (_, into_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_into(spec, &options, &mut engine, Dest::overwrite(&mut out))
            .expect("einsum_into permuted overwrite")
    });
    println!("einsum_into permuted overwrite: {into_stats:?}");

    engine.reset_buffer_pool();
    let mut out = fill();
    let (_, accum_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_into(spec, &options, &mut engine, Dest::accumulate(&mut out))
            .expect("einsum_into permuted accumulate")
    });
    println!("einsum_into permuted accumulate: {accum_stats:?}");

    engine.reset_buffer_pool();
    let mut out = fill();
    let (_, scaled_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_into(
                spec,
                &options,
                &mut engine,
                Dest::scaled(&mut out, Complex64::new(2.0, 1.0), Complex64::new(0.5, 0.0)),
            )
            .expect("einsum_into permuted scaled")
    });
    println!("einsum_into permuted scaled: {scaled_stats:?}");

    engine.reset_buffer_pool();
    let (_, plan_stats) = measure(|| {
        plan.execute(&[&lhs, &rhs], &mut engine)
            .expect("plan execute permuted conj")
    });
    println!("plan.execute permuted conj: {plan_stats:?}");

    engine.reset_buffer_pool();
    let mut out = fill();
    let (_, plan_into_stats) = measure(|| {
        plan.execute_into(&[&lhs, &rhs], &mut engine, Dest::overwrite(&mut out))
            .expect("plan execute_into permuted overwrite")
    });
    println!("plan.execute_into permuted overwrite: {plan_into_stats:?}");

    engine.reset_buffer_pool();
    let mut out = fill();
    let (_, plan_accum_stats) = measure(|| {
        plan.execute_into(&[&lhs, &rhs], &mut engine, Dest::accumulate(&mut out))
            .expect("plan execute_into permuted accumulate")
    });
    println!("plan.execute_into permuted accumulate: {plan_accum_stats:?}");

    engine.reset_buffer_pool();
    let mut out = fill();
    let (_, plan_scaled_stats) = measure(|| {
        plan.execute_into(
            &[&lhs, &rhs],
            &mut engine,
            Dest::scaled(&mut out, Complex64::new(2.0, 1.0), Complex64::new(0.5, 0.0)),
        )
        .expect("plan execute_into permuted scaled")
    });
    println!("plan.execute_into permuted scaled: {plan_scaled_stats:?}");

    let all = [
        ("einsum_with", with_stats),
        ("einsum_into overwrite", into_stats),
        ("einsum_into accumulate", accum_stats),
        ("einsum_into scaled", scaled_stats),
        ("plan.execute", plan_stats),
        ("plan.execute_into overwrite", plan_into_stats),
        ("plan.execute_into accumulate", plan_accum_stats),
        ("plan.execute_into scaled", plan_scaled_stats),
    ];
    for (name, stats) in all {
        assert!(
            stats.max_single < operand_bytes,
            "{name}: an operand-sized buffer was allocated: {stats:?}, operand bytes {operand_bytes}"
        );
        assert!(
            stats.bytes < operand_bytes,
            "{name}: total allocation reached an operand-sized buffer: {stats:?}, operand bytes {operand_bytes}"
        );
    }
}

#[test]
fn conjugated_binary_einsum_into_uses_fast_ascii_path_without_planning_allocations() {
    let _serial = SERIAL.lock().expect("serial test lock");
    warm_this_thread();

    // A^H B: lhs[k, i] (400x12) and rhs[k, j] (400x4) -> out[i, j] (12x4)
    // and swapped exact output order ki,kj->ji -> out[j, i] (4x12).
    let lhs = c64_tensor(&[400, 12], 1);
    let rhs = c64_tensor(&[400, 4], 2);
    let operand_bytes = 400 * 4 * std::mem::size_of::<Complex64>();

    let mut engine = CpuEngine::serial();
    warm_plans(&mut engine, &lhs, &rhs);

    let plain = EinsumOptions::default();
    let masks = [
        ("lhs conj", ConjMask::new([Conj::Yes, Conj::No])),
        ("rhs conj", ConjMask::new([Conj::No, Conj::Yes])),
        ("both conj", ConjMask::new([Conj::Yes, Conj::Yes])),
    ];

    for (spec, out_shape) in [("ki,kj->ij", [12, 4]), ("ki,kj->ji", [4, 12])] {
        let out_len: usize = out_shape.iter().product();
        let mut out =
            Tensor::from_vec_col_major(out_shape.to_vec(), vec![Complex64::new(0.0, 0.0); out_len])
                .expect("out tensor");

        engine.reset_buffer_pool();
        let (_, plain_overwrite) = measure(|| {
            [&lhs, &rhs]
                .einsum_into(spec, &plain, &mut engine, Dest::overwrite(&mut out))
                .expect("plain einsum_into overwrite")
        });
        println!("{spec} plain overwrite: {plain_overwrite:?}");
        assert!(
            plain_overwrite.allocs <= 2,
            "{spec} plain overwrite should stay on fast ASCII path: {plain_overwrite:?}"
        );

        for (label, mask) in &masks {
            let options = EinsumOptions::default().conj(mask.clone());

            engine.reset_buffer_pool();
            let (_, overwrite_stats) = measure(|| {
                [&lhs, &rhs]
                    .einsum_into(spec, &options, &mut engine, Dest::overwrite(&mut out))
                    .expect("conj einsum_into overwrite")
            });
            println!("{spec} {label} overwrite: {overwrite_stats:?}");

            engine.reset_buffer_pool();
            let (_, accum_stats) = measure(|| {
                [&lhs, &rhs]
                    .einsum_into(spec, &options, &mut engine, Dest::accumulate(&mut out))
                    .expect("conj einsum_into accumulate")
            });
            println!("{spec} {label} accumulate: {accum_stats:?}");

            engine.reset_buffer_pool();
            let (_, scaled_stats) = measure(|| {
                [&lhs, &rhs]
                    .einsum_into(
                        spec,
                        &options,
                        &mut engine,
                        Dest::scaled(&mut out, Complex64::new(2.0, 1.0), Complex64::new(0.5, 0.0)),
                    )
                    .expect("conj einsum_into scaled")
            });
            println!("{spec} {label} scaled: {scaled_stats:?}");

            for (mode, stats) in [
                ("overwrite", overwrite_stats),
                ("accumulate", accum_stats),
                ("scaled", scaled_stats),
            ] {
                assert!(
                    stats.allocs <= 2,
                    "{spec} {label} {mode}: expected <= 2 allocations on fast ASCII path, got {stats:?}"
                );
                assert_eq!(
                    stats.allocs, plain_overwrite.allocs,
                    "{spec} {label} {mode}: conj allocation count should match plain fast path: {stats:?} vs {plain_overwrite:?}"
                );
                assert!(
                    stats.bytes < operand_bytes,
                    "{spec} {label} {mode}: total allocation reached operand size: {stats:?}"
                );
            }
        }
    }
}

#[test]
fn plain_swapped_output_einsum_into_stays_on_fast_ascii_path() {
    let _serial = SERIAL.lock().expect("serial test lock");
    warm_this_thread();

    // Swapped exact output order: ij,jk->ki lowers via Swapped dot_general
    // (rhs[j, k], lhs[i, j] -> out[k, i]) directly through try_einsum_into_fast_ascii.
    let lhs = c64_tensor(&[12, 400], 3);
    let rhs = c64_tensor(&[400, 4], 4);
    let operand_bytes = 400 * 4 * std::mem::size_of::<Complex64>();
    let mut out = Tensor::from_vec_col_major(vec![4, 12], vec![Complex64::new(0.0, 0.0); 4 * 12])
        .expect("out tensor");

    let mut engine = CpuEngine::serial();
    let plain = EinsumOptions::default();
    // Warm the contraction plan for ij,jk->ki.
    [&lhs, &rhs]
        .einsum_into("ij,jk->ki", &plain, &mut engine, Dest::overwrite(&mut out))
        .expect("warm ij,jk->ki");

    engine.reset_buffer_pool();
    let (_, owned_stats) = measure(|| {
        [&lhs, &rhs]
            .einsum_into("ij,jk->ki", &plain, &mut engine, Dest::overwrite(&mut out))
            .expect("plain ij,jk->ki owned")
    });
    println!("ij,jk->ki plain owned overwrite: {owned_stats:?}");

    let lhs_read = TensorRead::from_tensor(&lhs);
    let rhs_read = TensorRead::from_tensor(&rhs);
    engine.reset_buffer_pool();
    let (_, read_stats) = measure(|| {
        [lhs_read.clone(), rhs_read.clone()]
            .einsum_into("ij,jk->ki", &plain, &mut engine, Dest::overwrite(&mut out))
            .expect("plain ij,jk->ki read")
    });
    println!("ij,jk->ki plain read overwrite: {read_stats:?}");

    let lhs_view = TensorRead::from_view(TensorView::C64(
        lhs.as_typed::<Complex64>().expect("lhs c64").as_view(),
    ));
    let rhs_view = TensorRead::from_view(TensorView::C64(
        rhs.as_typed::<Complex64>().expect("rhs c64").as_view(),
    ));
    engine.reset_buffer_pool();
    let (_, view_stats) = measure(|| {
        [lhs_view.clone(), rhs_view.clone()]
            .einsum_into("ij,jk->ki", &plain, &mut engine, Dest::overwrite(&mut out))
            .expect("plain ij,jk->ki view")
    });
    println!("ij,jk->ki plain view overwrite: {view_stats:?}");

    for (label, stats) in [
        ("owned", owned_stats),
        ("read", read_stats),
        ("view", view_stats),
    ] {
        assert!(
            stats.allocs <= 2,
            "ij,jk->ki plain {label} overwrite should stay on fast ASCII path: {stats:?}"
        );
        assert!(
            stats.bytes < operand_bytes,
            "ij,jk->ki plain {label} overwrite allocated an operand-sized buffer: {stats:?}"
        );
    }
}
