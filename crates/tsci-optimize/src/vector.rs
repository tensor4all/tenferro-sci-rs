//! The vector operations the quasi-Newton iterations need (tensor4all/tenferro-sci-rs#40, decision 1).
//!
//! The set follows the design's "operations krylov uses" plus the ∞-norm SciPy's `gtol` is measured in. The trait
//! belongs to `tsci-optimize`, not to krylov, so the two cores release independently. `tenferro-optimize` implements it
//! for tenferro tensors. Workspace is allocated by cloning `x0` when a state is created; [`Clone::clone_from`] reuses it
//! afterwards, so an iteration allocates nothing.
//!
//! The scalar is `f64` for now (the scalar trait is still private, as decided on #38). This is provisional: the
//! scalar becomes an associated type of `Vector` (and `LbfgsConfig` generic over it) when the scalar trait of #38 is
//! public and a second precision has parity data; the migration is replacing `f64` in the five signatures by
//! `Self::Real`.
//!
//! # Contracts
//!
//! - **Workspace reuse.** The zero-allocation promise of the iteration is per implementation: a `Vector` type used
//!   in the iteration must override [`Clone::clone_from`] so that it reuses the destination's storage (the default
//!   `clone_from` reallocates). `Vec<f64>` does; `tests/lbfgs_alloc.rs` pins that path only. There is deliberately no
//!   second mechanism (`similar`/`copy_from` as in krylov); if a tensor type cannot reuse device memory through
//!   `clone_from`, reopen the question before 0.1 instead of adding one speculatively.
//! - **Infallible by design, for now.** Shape and dtype are fixed when the state is created (every vector is a clone
//!   of `x0`); an operand of another shape is a programming error and an implementation may panic (`Vec<f64>`
//!   panics in debug builds). If the tenferro implementation needs fallible operations, an error type is added to
//!   the trait before 0.1 as a planned breaking change; infallibility is not a promise for ever.
//! - **`Ctx`** is the caller's execution context (device, stream), not an allocation arena. It is passed to every
//!   operation; the host implementation (`Ctx = ()`) ignores it.

/// A vector space element as the L-BFGS and BFGS iterations use it.
///
/// Every operation takes the caller's execution context, so an implementation can run on the caller's engine
/// without global state.
///
/// # Examples
///
/// ```
/// use tsci_optimize::Vector;
///
/// let mut y = vec![1.0, 2.0];
/// let x = vec![3.0, -4.0];
/// y.axpy(&mut (), 2.0, &x); // y += 2 x
/// assert_eq!(y, vec![7.0, -6.0]);
/// assert_eq!(x.norm_inf(&mut ()), 4.0);
/// assert_eq!(x.norm_l1(&mut ()), 7.0);
/// assert_eq!(x.dim(), 2);
/// ```
pub trait Vector: Clone {
    /// The caller-held execution context passed to every operation (`()` for plain `Vec<f64>`).
    type Ctx;
    /// `self += a * x`.
    fn axpy(&mut self, ctx: &mut Self::Ctx, a: f64, x: &Self);
    /// `self *= a`.
    fn scale(&mut self, ctx: &mut Self::Ctx, a: f64);
    /// The inner product `selfᵀ x`.
    fn dot(&self, ctx: &mut Self::Ctx, x: &Self) -> f64;
    /// The Euclidean norm.
    fn norm(&self, ctx: &mut Self::Ctx) -> f64;
    /// The maximum absolute entry (SciPy's `gtol` norm). NaN if any entry is NaN.
    fn norm_inf(&self, ctx: &mut Self::Ctx) -> f64;
    /// The L1 norm `Σ|xᵢ|` (SciPy's `maggrad` and `update_l1norm` in Newton-CG). NaN if any
    /// entry is NaN.
    fn norm_l1(&self, ctx: &mut Self::Ctx) -> f64;
    /// The dimension (number of entries) of the vector space.
    fn dim(&self) -> usize;
}

// The `Vec<f64>` implementation is the BLAS-1 reference for plain vectors. The kernels are handwritten
// loops by design: the tenferro implementation (`tenferro-optimize`) goes through tenferro. Each loop
// carries the repository's `contraction-kernel-ok` marker (REPOSITORY_RULES.md, "Kernels").
//
// Length mismatches are a caller bug in every BLAS-1 routine; `zip` stops at the shorter operand and
// `debug_assert_eq!` reports it in debug and test builds. Nothing here can panic in release builds.
impl Vector for Vec<f64> {
    type Ctx = ();

    fn axpy(&mut self, _ctx: &mut (), a: f64, x: &Self) {
        debug_assert_eq!(self.len(), x.len(), "axpy: operands differ in length");
        // contraction-kernel-ok: BLAS-1 reference implementation for plain Vec<f64>; the tenferro implementation goes through tenferro
        for (yi, xi) in self.iter_mut().zip(x) {
            *yi += a * xi;
        }
    }

    fn scale(&mut self, _ctx: &mut (), a: f64) {
        // contraction-kernel-ok: BLAS-1 reference implementation for plain Vec<f64>; the tenferro implementation goes through tenferro
        for yi in self.iter_mut() {
            *yi *= a;
        }
    }

    fn dot(&self, _ctx: &mut (), x: &Self) -> f64 {
        debug_assert_eq!(self.len(), x.len(), "dot: operands differ in length");
        let mut sum = 0.0;
        // contraction-kernel-ok: BLAS-1 reference implementation for plain Vec<f64>; the tenferro implementation goes through tenferro
        for (a, b) in self.iter().zip(x) {
            sum += a * b;
        }
        sum
    }

    fn norm(&self, ctx: &mut ()) -> f64 {
        // Scaled by the largest entry so that the squares neither overflow nor underflow:
        // |x|₂ = m sqrt(Σ (xᵢ/m)²), m = |x|∞. NaN and ∞ pass through `norm_inf`.
        let m = self.norm_inf(ctx);
        if m == 0.0 || !m.is_finite() {
            return m;
        }
        let mut sum = 0.0;
        // contraction-kernel-ok: BLAS-1 reference implementation for plain Vec<f64>; the tenferro implementation goes through tenferro
        for xi in self.iter() {
            let t = xi / m;
            sum += t * t;
        }
        m * sum.sqrt()
    }

    fn norm_inf(&self, _ctx: &mut ()) -> f64 {
        let mut m = 0.0_f64;
        // contraction-kernel-ok: BLAS-1 reference implementation for plain Vec<f64>; the tenferro implementation goes through tenferro
        for xi in self.iter() {
            let a = xi.abs();
            // `f64::max` would drop a NaN (1.0_f64.max(NAN) == 1.0) and let a NaN gradient pass `‖g‖∞ ≤ gtol`.
            if a.is_nan() {
                return f64::NAN;
            }
            if a > m {
                m = a;
            }
        }
        m
    }

    fn norm_l1(&self, _ctx: &mut ()) -> f64 {
        let mut sum = 0.0_f64;
        // contraction-kernel-ok: BLAS-1 reference implementation for plain Vec<f64>; the tenferro implementation goes through tenferro
        for xi in self.iter() {
            let a = xi.abs();
            if a.is_nan() {
                return f64::NAN;
            }
            sum += a;
        }
        sum
    }

    fn dim(&self) -> usize {
        self.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axpy_scale_dot_on_small_vectors() {
        let mut y = vec![1.0, 2.0, 3.0];
        y.axpy(&mut (), -2.0, &vec![0.5, 1.0, 1.5]);
        assert_eq!(y, vec![0.0, 0.0, 0.0]);
        let mut z = vec![1.0, -2.0, 4.0];
        z.scale(&mut (), 0.5);
        assert_eq!(z, vec![0.5, -1.0, 2.0]);
        // exact in binary floating point: 0.5·4 + (−1)·(−2) + 2·0.25
        assert_eq!(z.dot(&mut (), &vec![4.0, -2.0, 0.25]), 4.5);
    }

    #[test]
    fn norm_matches_the_pythagorean_triples_exactly() {
        assert_eq!(vec![3.0, 4.0].norm(&mut ()), 5.0);
        assert_eq!(vec![-3.0, 0.0, 4.0, 0.0].norm(&mut ()), 5.0);
        assert_eq!(Vec::<f64>::new().norm(&mut ()), 0.0);
        assert_eq!(vec![0.0, -0.0].norm(&mut ()), 0.0);
    }

    #[test]
    fn norm_does_not_overflow_or_underflow() {
        let big = vec![3.0e200, 4.0e200];
        assert!((big.norm(&mut ()) / 5.0e200 - 1.0).abs() < 4.0 * f64::EPSILON);
        let tiny = vec![3.0e-200, 4.0e-200];
        assert!((tiny.norm(&mut ()) / 5.0e-200 - 1.0).abs() < 4.0 * f64::EPSILON);
    }

    #[test]
    fn norm_inf_is_the_largest_absolute_entry() {
        assert_eq!(vec![1.0, -7.5, 3.0].norm_inf(&mut ()), 7.5);
        assert_eq!(Vec::<f64>::new().norm_inf(&mut ()), 0.0);
    }

    #[test]
    fn norm_l1_is_the_sum_of_absolute_entries() {
        assert_eq!(vec![1.0, -7.5, 3.0].norm_l1(&mut ()), 11.5);
        assert_eq!(Vec::<f64>::new().norm_l1(&mut ()), 0.0);
        assert_eq!(vec![0.0, -0.0].norm_l1(&mut ()), 0.0);
        assert_eq!(vec![3.0, 4.0].norm_l1(&mut ()), 7.0);
    }

    #[test]
    fn norm_l1_propagates_a_nan() {
        assert!(vec![1.0, f64::NAN, 2.0].norm_l1(&mut ()).is_nan());
    }

    #[test]
    fn dim_is_the_number_of_entries() {
        assert_eq!(vec![1.0, 2.0, 3.0].dim(), 3);
        assert_eq!(Vec::<f64>::new().dim(), 0);
        assert_eq!(vec![42.0].dim(), 1);
    }

    #[test]
    fn norm_inf_propagates_a_nan_among_finite_entries() {
        // f64::max would return 2.0 here and a NaN gradient would pass `‖g‖∞ ≤ gtol`.
        assert!(vec![1.0, f64::NAN, 2.0].norm_inf(&mut ()).is_nan());
        assert!(vec![f64::NAN, 1.0].norm_inf(&mut ()).is_nan());
        assert!(vec![1.0, 2.0, f64::NAN].norm_inf(&mut ()).is_nan());
        // a NaN next to an infinity is still NaN, whichever comes first
        assert!(vec![f64::INFINITY, f64::NAN].norm_inf(&mut ()).is_nan());
        assert!(vec![f64::NAN, f64::NEG_INFINITY].norm_inf(&mut ()).is_nan());
    }

    #[test]
    fn norm_inf_and_norm_of_infinite_entries() {
        assert_eq!(
            vec![1.0, f64::NEG_INFINITY].norm_inf(&mut ()),
            f64::INFINITY
        );
        assert_eq!(vec![1.0, f64::INFINITY].norm_inf(&mut ()), f64::INFINITY);
        assert_eq!(vec![1.0, f64::NEG_INFINITY].norm(&mut ()), f64::INFINITY);
        assert!(vec![1.0, f64::NAN].norm(&mut ()).is_nan());
    }

    // A length mismatch is a programming error: it must not be truncated silently by `zip`. The check is a
    // `debug_assert_eq!` (no panic in release builds), so these tests exist in debug and test builds only.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "axpy: operands differ in length")]
    fn axpy_with_a_length_mismatch_panics_in_debug_builds() {
        vec![1.0, 2.0].axpy(&mut (), 1.0, &vec![1.0]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "dot: operands differ in length")]
    fn dot_with_a_length_mismatch_panics_in_debug_builds() {
        let _ = vec![1.0, 2.0].dot(&mut (), &vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn clone_from_reuses_the_allocation() {
        // The workspace contract of the module docs: `clone_from` into a vector of the same length
        // does not allocate, so its buffer address does not change.
        let mut dst = vec![0.0; 8];
        let before = dst.as_ptr();
        dst.clone_from(&vec![1.0; 8]);
        assert_eq!(dst.as_ptr(), before);
        assert_eq!(dst, vec![1.0; 8]);
    }
}
