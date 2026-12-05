//! A zoom search allocates nothing after `start` (the state is plain `Copy` data).
//!
//! Validates: with a counting global allocator, the allocations made between `Zoom::start` and the
//! `Done` step of two runs are exactly zero:
//!
//! - a run with a bracketing phase of at least 3 doublings (phi = -a, `maxiter` 5);
//! - a run with a zoom phase of at least 5 trials (phi = a^2 + a, whose zoom phase has 11).
//!
//! The runs themselves are asserted from the step log (counted without allocating): a test that
//! sees fewer doublings or zoom trials than that has not exercised the search. The test lives in its own
//! binary because a `#[global_allocator]` is per binary; the counter only counts the thread that switches
//! it on. The compile-time assertion that `Zoom` is `Copy` is `assert_copy` below.
//!
//! Source: tensor4all-meta `docs/design/tenferro-sci.md` § Optimizers ("an iteration allocates nothing").

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use tsci_optimize::linesearch::zoom::{Phase, Step, Zoom, ZoomConfig};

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

/// Compile-time: the state machine is plain data.
const fn assert_copy<T: Copy>() {}
const _: () = assert_copy::<Zoom>();

/// What a run did, counted without allocating.
#[derive(Default, Debug)]
struct Counts {
    phis: usize,
    dphis: usize,
    zoom_phis: usize,
    /// bracketing trials after the first one (each is a doubling)
    doublings: usize,
}

/// Run the search on `f` and count the allocations between `start` and `Done`.
fn run(
    cfg: &ZoomConfig,
    (phi0, dphi0): (f64, f64),
    f: impl Fn(f64) -> (f64, f64),
) -> (usize, Counts) {
    let mut counts = Counts::default();
    ON.with(|c| c.set(true));
    let before = ALLOCATIONS.load(Ordering::SeqCst);
    let (mut zoom, mut step) = Zoom::start(cfg, phi0, dphi0, 1.0).expect("start");
    for _ in 0..10_000 {
        step = match step {
            Step::Phi { alpha } => {
                counts.phis += 1;
                match zoom.phase() {
                    Phase::Zoom => counts.zoom_phis += 1,
                    Phase::Bracketing => counts.doublings += usize::from(counts.phis > 1),
                }
                zoom.tell_phi(cfg, f(alpha).0)
            }
            Step::Dphi { alpha } => {
                counts.dphis += 1;
                zoom.tell_dphi(cfg, f(alpha).1)
            }
            Step::ExtraCondition { .. } => zoom.tell_extra(cfg, true),
            Step::Done(_) => break,
        };
    }
    let after = ALLOCATIONS.load(Ordering::SeqCst);
    ON.with(|c| c.set(false));
    (after - before, counts)
}

#[test]
fn a_search_allocates_nothing_after_start() {
    // bracketing: phi = -a with maxiter 5 doubles 1, 2, 4, 8, 16
    let cfg = ZoomConfig::new(1e-4, 0.9, f64::INFINITY, 5).expect("valid");
    let (allocs, bracketing) = run(&cfg, (0.0, -1.0), |a| (-a, -1.0));
    assert!(
        bracketing.doublings >= 3 && bracketing.dphis >= 3,
        "the bracketing run did not double 3 times: {bracketing:?}"
    );
    assert_eq!(
        allocs, 0,
        "{allocs} allocations in the bracketing run {bracketing:?}"
    );

    // zoom: phi = a^2 + a from phi'(0) = 1 shrinks a bracket 11 times
    let (allocs, zooming) = run(&ZoomConfig::DEFAULT, (0.0, 1.0), |a| {
        (a * a + a, 2.0 * a + 1.0)
    });
    assert!(
        zooming.zoom_phis >= 5,
        "the zoom run had {} zoom trials, need at least 5: {zooming:?}",
        zooming.zoom_phis
    );
    assert_eq!(
        allocs, 0,
        "{allocs} allocations in the zoom run {zooming:?}"
    );
}
