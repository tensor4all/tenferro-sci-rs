//! A BFGS iteration allocates nothing after the state is created, also when it falls back to `wolfe2` (design requirement:
//! workspace is allocated by cloning `x0` in `BfgsState::new`, `clone_from` reuses it; the search state is plain data).
//!
//! Validates: with a counting global allocator, the allocations made by the ask/tell loop on `Vec<f64>` after `new` are exactly
//! zero on two runs:
//!
//! 1. Rosenbrock (n = 5), at least 20 iterations and a line search with more than one trial: the `wolfe1` path alone (the
//!    behaviour this change must not break);
//! 2. the unbounded objective `f = −x₀` of the data run `w2_unbounded`: `wolfe1` ends at its limit of 100 trials, `wolfe2` runs its
//!    eleven requests, its last trial is accepted and the update is skipped: 112 evaluations and one iteration, the path of the fallback
//!    (`zoom` state, the cache comparison of trial points, the gradient counter).
//!
//! The test lives in its own binary because a `#[global_allocator]` is per binary; the counter only counts the thread that switches it
//! on. Pattern of `lbfgs_alloc.rs` and `zoom_alloc.rs`.
//!
//! Source: tensor4all-meta `docs/design/tenferro-sci.md` § Optimizers ("an iteration allocates nothing").

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use tsci_optimize::bfgs::{BfgsConfig, BfgsState, Step};

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
}

fn note() {
    // `try_with`: the thread-local may be gone during thread teardown
    if ON.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
    }
}

// SAFETY: forwards every call to `System` unchanged; the counter has no effect on the memory handed out.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Rosenbrock without allocating: writes the gradient into `g`.
fn rosen(x: &[f64], g: &mut [f64]) -> f64 {
    g.iter_mut().for_each(|t| *t = 0.0);
    let mut f = 0.0;
    for i in 0..x.len() - 1 {
        let t = x[i + 1] - x[i] * x[i];
        f += 100.0 * t * t + (1.0 - x[i]) * (1.0 - x[i]);
        g[i] += -400.0 * x[i] * t - 2.0 * (1.0 - x[i]);
        g[i + 1] += 200.0 * t;
    }
    f
}

/// `f = −x₀`, `g = (−1, 0)`: unbounded below.
fn linear(x: &[f64], g: &mut [f64]) -> f64 {
    g[0] = -1.0;
    g[1] = 0.0;
    -x[0]
}

/// Runs the ask/tell loop with the counter on; returns `(allocations, tells, state)`.
fn run(
    cfg: &BfgsConfig,
    x0: Vec<f64>,
    f: impl Fn(&[f64], &mut [f64]) -> f64,
) -> (usize, usize, BfgsState<Vec<f64>>) {
    let mut g = vec![0.0; x0.len()];
    let mut state = BfgsState::new(cfg, &mut (), x0);
    ON.with(|c| c.set(true));
    let before = ALLOCATIONS.load(Ordering::SeqCst);
    let mut told = 0;
    while let Step::Evaluate { x } = state.ask() {
        let v = f(x, &mut g);
        state.tell(cfg, &mut (), v, &g);
        told += 1;
    }
    let after = ALLOCATIONS.load(Ordering::SeqCst);
    ON.with(|c| c.set(false));
    (after - before, told, state)
}

#[test]
fn wolfe1_iterations_allocate_nothing_after_construction() {
    let cfg = BfgsConfig::new(1e-8, 0.0, 1e-4, 0.9, 400).expect("valid");
    let (allocs, told, state) = run(&cfg, vec![-1.2, 1.0, -1.2, 1.0, -1.2], rosen);
    assert!(
        state.iterations() >= 20,
        "only {} iterations: the loop must run",
        state.iterations()
    );
    assert!(
        told > state.iterations() + 1,
        "at least one line search needed more than one trial"
    );
    assert_eq!(allocs, 0, "{allocs} allocations in {told} evaluations");
}

/// The path of the fallback: 100 `wolfe1` trials, eleven `wolfe2` requests, one accepted step. A state that does not fall back
/// ends with `LineSearchFailed` after 101 evaluations and no iteration, so the floors below fail on it, not the allocation count.
#[test]
fn a_run_that_falls_back_allocates_nothing_after_construction() {
    let cfg = BfgsConfig::new(1e-5, 0.0, 1e-4, 0.9, 1).expect("valid");
    let (allocs, told, state) = run(&cfg, vec![0.0, 0.0], linear);
    assert_eq!(
        (state.iterations(), told),
        (1, 112),
        "the run went through wolfe1 (101 evaluations) and wolfe2 (11)"
    );
    assert_eq!(state.gradient_requests(), 112);
    assert_eq!(allocs, 0, "{allocs} allocations in {told} evaluations");
}
