//! A CG ask/tell iteration reuses its construction-time vector workspaces.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use tsci_optimize::cg::{CgConfig, CgState, Step};

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
}

fn note() {
    if ON.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
    }
}

// SAFETY: forwards allocation requests unchanged; the counter only observes calls.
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

fn rosen(x: &[f64], g: &mut [f64]) -> f64 {
    let (a, b) = (x[0], x[1]);
    g[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
    g[1] = 200.0 * (b - a * a);
    (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
}

#[test]
fn ask_tell_and_wolfe2_fallback_allocate_nothing_after_construction() {
    let cfg = CgConfig::scipy_default(2);
    let mut ctx = ();
    let mut state = CgState::new(&cfg, &mut ctx, vec![-1.2, 1.0]);
    let mut grad = vec![0.0; 2];
    ALLOCATIONS.store(0, Ordering::SeqCst);
    ON.with(|enabled| enabled.set(true));
    while let Step::Evaluate { x } = state.ask() {
        let value = rosen(x, &mut grad);
        state.tell(&cfg, &mut ctx, value, &grad);
    }
    ON.with(|enabled| enabled.set(false));

    assert_eq!(
        state.termination(),
        Some(tsci_optimize::cg::Termination::GradTol)
    );
    assert_eq!(state.iterations(), 36);
    assert_eq!(state.wolfe2_calls(), 1);
    assert_eq!(ALLOCATIONS.load(Ordering::SeqCst), 0);
}
