//! The `tell` contract on the gradient length: a wrong length is a programming error.
//!
//! `BfgsState::tell` states `grad.len() == x0.len()` as a precondition. A debug build (this crate's `dev`, `test` and `ci`
//! profiles keep `debug-assertions` on) stops at the `debug_assert!`; a release build ends the run with
//! `Termination::NonFiniteValue` without counting an evaluation and without touching the iterate. This differs from L-BFGS,
//! whose `Vec` path truncates; the difference is intended and documented on `tell`. The release outcome is pinned by a
//! test that is compiled only where the assertion is off (`cargo test --release -p tsci-optimize --test bfgs_grad_length`); the CI
//! profile runs the debug half.

use tsci_optimize::bfgs::{BfgsConfig, BfgsState};
#[cfg(not(debug_assertions))]
use tsci_optimize::bfgs::{Step, Termination};

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "grad must have the length of x0")]
fn wrong_length_grad_is_caught_by_the_debug_assertion() {
    let cfg = BfgsConfig::scipy_default(2);
    let mut state = BfgsState::new(&cfg, &mut (), vec![1.0, 2.0]);
    state.tell(&cfg, &mut (), 1.0, &vec![1.0]);
}

#[cfg(not(debug_assertions))]
#[test]
fn wrong_length_grad_ends_a_release_run_with_non_finite_value() {
    for bad in [vec![], vec![1.0], vec![1.0, 2.0, 3.0]] {
        let cfg = BfgsConfig::scipy_default(2);
        let mut state = BfgsState::new(&cfg, &mut (), vec![1.0, 2.0]);
        state.tell(&cfg, &mut (), 1.0, &bad);
        assert!(matches!(
            state.ask(),
            Step::Converged(Termination::NonFiniteValue)
        ));
        assert_eq!(state.evaluations(), 0, "the rejected call is not counted");
        assert_eq!(state.x(), &vec![1.0, 2.0], "the iterate is untouched");
    }
}
