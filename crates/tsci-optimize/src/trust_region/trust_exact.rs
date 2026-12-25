//! Nearly exact trust-region subproblem solver (SciPy's `minimize(method="trust-exact")`).
//!
//! Semantics derived from reading SciPy `scipy/optimize/_trustregion.py`
//! (`_minimize_trust_region`, `BaseQuadraticSubproblem`) and
//! `scipy/optimize/_trustregion_exact.py` (`IterativeSubproblem`), v1.16.3
//! (commit b9105ccc2237f57acb1060202cd77f6dd264fb34); the Rust is not a
//! translation. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`).
//!
//! The trust-exact method (Conn, Gould & Toint, *Trust region methods*,
//! 2000, pp. 169-200; More & Sorensen, 1983) solves the trust-region
//! subproblem by iteratively adjusting a damping factor λ so that
//! `H + λI` is positive definite and the solution of `(H + λI) p = -g`
//! approximately satisfies `‖p‖ = Δ`. Unlike dogleg, it handles indefinite
//! Hessians by increasing λ. The hard case (gradient orthogonal to the
//! minimum eigenvector) is detected via smallest-singular-value estimation.
//!
//! Like dogleg, this requires the dense Hessian. All linear algebra goes
//! through `colmat`. The state is generic over [`crate::Vector`] with the
//! host-memory bound of [`crate::bfgs::BfgsState`]; see [`TrustExactState`].
//!
//! ## Convention note
//!
//! SciPy uses LAPACK `potrf` with `lower=False`, producing an upper
//! triangular `U` with `H = UᵀU`. colmat's Cholesky produces a lower
//! triangular `L` with `H = LLᵀ`. The two are related by `L = Uᵀ`.
//! All helper functions below are written against colmat's `L` convention;
//! the mapping from SciPy's `U` is noted at each site.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::llt::factor::{cholesky_in_place, LltError};
use colmat::linalg::solvers::Llt;
use colmat::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use colmat::mat::{Mat, MatMut, MatRef};
use colmat::Par;

use super::config::TrustRegionConfig;
use super::dense;
use super::outer::{boundary_intersections, OuterLoop};
use super::state::Termination;
use crate::Vector;

const UPDATE_COEFF: f64 = 0.01;
const K_EASY: f64 = 0.1;
const K_HARD: f64 = 0.2;
const EPS: f64 = f64::EPSILON;

/// A finite Hessian with `‖H‖∞` above this, 2⁹⁶⁰, is divided by
/// [`HUGE_HESSIAN_SCALE`] before the solve, and so is `g`.
///
/// Above `f64::MAX`, `‖H‖∞` itself overflows, and with it the threshold below
/// which the gradient counts as zero. Below that, intermediates of the solve
/// still overflow: the squares that a failed factorization sums, and `λ·Δ²`. On
/// random problems with finite row sums, the first solve that failed only for
/// this reason had `‖H‖∞` near 2⁹⁷⁶, and the first one that succeeded with other
/// bits near 2¹⁰⁰⁵, some of them with a step that did not decrease the model.
/// 2⁹⁶⁰ is below both. Just under it, `a²/d` with a pivot `d` at rounding level,
/// about `2⁵³ a ≤ 2¹⁰¹³`, still fits in an `f64`, and so does `‖H‖∞·Δ²` for
/// `Δ` up to 2³¹. Two such pivots in a row would not; none was seen there.
const HUGE_HESSIAN_THRESHOLD: f64 = f64::from_bits((1023 + 960) << 52);

/// 2¹²⁸, what a huge Hessian is divided by (see [`HessianData::new`]).
const HUGE_HESSIAN_SCALE: f64 = f64::from_bits((1023 + 128) << 52);

/// Limit on the damping updates of one subproblem solve. A normal solve takes
/// a handful; reaching the limit means that rounding keeps λ from converging.
const MAX_DAMPING_UPDATES: usize = 1000;

/// What the caller does next in a trust-exact run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{TrustExactState, TrustExactStep, TrustRegionConfig};
///
/// let cfg = TrustRegionConfig::scipy_default(2);
/// let state = TrustExactState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// match state.ask() {
///     TrustExactStep::Evaluate { x } => assert_eq!(x, &[1.0, -1.0]),
///     _ => panic!("nothing is evaluated yet"),
/// }
/// ```
#[derive(Debug)]
pub enum TrustExactStep<'a, V> {
    /// Compute `f(x)` and its gradient, then call [`TrustExactState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// Compute the dense Hessian `H(x)` as a column-major `n × n` slice, then
    /// call [`TrustExactState::tell_hessian`].
    Hessian {
        /// The point at which the Hessian is evaluated.
        x: &'a V,
    },
    /// The run is over.
    Converged(Termination),
}

/// Where the state machine is within one outer iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Waiting for the initial evaluation at `x0`.
    Start,
    /// Waiting for the dense Hessian at the current iterate.
    Hessian,
    /// Waiting for the evaluation at the trial point `x + p`.
    EvaluateTrial,
    /// Waiting for the dense Hessian at the trial point (SciPy creates
    /// `m_proposed = subproblem(x_proposed, ...)` before the acceptance
    /// decision, and `IterativeSubproblem.__init__` eagerly accesses
    /// `self.hess` for Gershgorin bounds and norms).
    HessianTrial,
}

/// Precomputed Hessian data (SciPy's `IterativeSubproblem.__init__`).
///
/// Every field but `scale` describes `H / scale`. `scale` is 1 unless a finite
/// `H` has `‖H‖∞` above [`HUGE_HESSIAN_THRESHOLD`]; see [`new`](Self::new).
#[derive(Clone, Debug)]
struct HessianData {
    /// What `H` was divided by: 1 or [`HUGE_HESSIAN_SCALE`].
    scale: f64,
    /// Column-major n×n `H / scale`.
    h: Vec<f64>,
    /// Gershgorin lower bound on eigenvalues.
    gershgorin_lb: f64,
    /// Gershgorin upper bound on eigenvalues.
    gershgorin_ub: f64,
    /// Infinity norm of H.
    hess_inf: f64,
    /// Frobenius norm of H.
    hess_fro: f64,
    /// `n * eps * hess_inf` — threshold below which the gradient is "close to zero".
    close_to_zero: f64,
    /// Minimum diagonal element of H.
    min_diag: f64,
}

impl HessianData {
    /// The data of `H`, or of `H / 2¹²⁸` where every entry is finite and
    /// `‖H‖∞` is above [`HUGE_HESSIAN_THRESHOLD`], an overflowing row sum
    /// included.
    ///
    /// The subproblem for `H / s` and `g / s` has the same minimizer, with the
    /// damping factor divided by `s`. `s` is a power of four, which divides
    /// exactly, also under the square roots of the Cholesky factorization.
    ///
    /// Headroom: the row sums need only `s ≥ 4n`, but a failed factorization
    /// sums squares `l_kj²`, about `a²/d` for an entry `a` and an earlier pivot
    /// `d`, in [`singular_leading_submatrix`]. A pivot at rounding level,
    /// `d ≈ 2⁻⁵³ a`, gives `2⁵³ a`, and two such pivots in a row `2¹⁰⁶ a`.
    /// With `a ≤ MAX / s`, `s = 2¹²⁸` admits both.
    ///
    /// Cost: what becomes subnormal is rounded, which takes a value below
    /// `2⁻⁸⁹⁴` in `H` or `g`. The largest entry of `H` is above `2⁹⁶⁰ / n`, so
    /// that is more than `2¹⁸⁵⁴/n` times smaller, far below the rounding level
    /// of the factorization and of the threshold for a negligible gradient.
    /// Only a block of `H` decoupled from the large entries could tell, one
    /// with entries below `2⁻⁸⁹⁴` next to rows that sum above `2⁹⁶⁰`.
    /// [`solve_exact`] divides `g`, and [`product`](Self::product) restores the
    /// scale of `H·p`.
    fn new(h: &[f64], n: usize) -> Self {
        let data = Self::of(h.to_vec(), n);
        if data.hess_inf <= HUGE_HESSIAN_THRESHOLD || !h.iter().all(|v| v.is_finite()) {
            return data;
        }
        let mut scaled = data.h;
        scaled.scale(&mut (), HUGE_HESSIAN_SCALE.recip());
        Self {
            scale: HUGE_HESSIAN_SCALE,
            ..Self::of(scaled, n)
        }
    }

    /// `H·p` of the unscaled Hessian.
    fn product(&self, p: &[f64]) -> Vec<f64> {
        let mut hp = dense::product(&self.h, p);
        if self.scale != 1.0 {
            hp.scale(&mut (), self.scale);
        }
        hp
    }

    fn of(h: Vec<f64>, n: usize) -> Self {
        let (gershgorin_lb, gershgorin_ub) = gershgorin_bounds(&h, n);
        let mut hess_inf: f64 = 0.0;
        let mut hess_fro: f64 = 0.0;
        let mut min_diag: f64 = f64::INFINITY;
        for i in 0..n {
            let mut row_sum: f64 = 0.0;
            for j in 0..n {
                let v = h[i + j * n]; // column-major: h[row + col*n]
                row_sum += v.abs();
                hess_fro += v * v;
            }
            if row_sum > hess_inf {
                hess_inf = row_sum;
            }
            let diag = h[i + i * n];
            if diag < min_diag {
                min_diag = diag;
            }
        }
        hess_fro = hess_fro.sqrt();
        let close_to_zero = (n as f64) * EPS * hess_inf;
        Self {
            scale: 1.0,
            h,
            gershgorin_lb,
            gershgorin_ub,
            hess_inf,
            hess_fro,
            close_to_zero,
            min_diag,
        }
    }
}

/// Gershgorin bounds on the eigenvalues of a symmetric matrix.
///
/// SciPy: `gershgorin_bounds(H)` in `_trustregion_exact.py`.
/// `H` is column-major `n × n`.
fn gershgorin_bounds(h: &[f64], n: usize) -> (f64, f64) {
    let mut lb: f64 = f64::INFINITY;
    let mut ub: f64 = f64::NEG_INFINITY;
    for i in 0..n {
        let diag = h[i + i * n];
        let diag_abs = diag.abs();
        let mut row_sum: f64 = 0.0;
        for j in 0..n {
            row_sum += h[i + j * n].abs();
        }
        // [`HessianData`] divides a finite H with entries this large before it
        // uses these bounds, so a solve no longer depends on the next branch.
        // SciPy's order of operations, except where `diag ± |diag|` overflows
        // (`|diag| > MAX/2`) although the row sum does not: there `|diag|`
        // leaves the row sum first.
        let huge = diag_abs > f64::MAX / 2.0 && row_sum.is_finite();
        let lower = if huge && diag > 0.0 {
            diag - (row_sum - diag_abs)
        } else {
            diag + diag_abs - row_sum
        };
        let upper = if huge && diag < 0.0 {
            diag + (row_sum - diag_abs)
        } else {
            diag - diag_abs + row_sum
        };
        if lower < lb {
            lb = lower;
        }
        if upper > ub {
            ub = upper;
        }
    }
    (lb, ub)
}

/// Estimate the smallest singular value of a lower triangular matrix `L`
/// and the corresponding right singular vector, in O(n²) operations.
///
/// SciPy: `estimate_smallest_singular_value(U)` in `_trustregion_exact.py`,
/// where `U` is upper triangular. Here `l` is colmat's lower triangular
/// factor with `l = Uᵀ`. The algorithm of Cline, Moler, Stewart & Wilkinson
/// (1979) is adapted: SciPy solves `Uᵀ w = e` (lower triangular, = `L w = e`)
/// then `U v = w` (upper triangular, = `Lᵀ v = w`).
///
/// `l` is the full `n × n` column-major buffer; only the lower triangle
/// (including diagonal) is read.
fn estimate_smallest_singular_value(l: &[f64], n: usize) -> (f64, Vec<f64>) {
    // Step 1: find w with components from {+1, -1} such that the solution
    // of L w = e is as large as possible. (SciPy: Uᵀ w = e; Uᵀ = L.)
    // Golub & Van Loan, algorithm 3.5.1, p. 142, adapted for lower triangular.
    let mut p = vec![0.0; n];
    let mut w = vec![0.0; n];
    // contraction-kernel-ok: the condition-estimator sign choice (Golub & Van Loan 3.5.1) picks each
    // w[k] from two candidates by comparing partial sums; it is not a solve colmat offers
    for k in 0..n {
        let diag = l[k + k * n]; // L[k,k] = U[k,k]
        let wp = (1.0 - p[k]) / diag;
        let wm = (-1.0 - p[k]) / diag;
        // SciPy: pp = p[k+1:] + U.T[k+1:, k] * wp
        // U.T[k+1:, k] = U[k, k+1:] = L[k+1:, k] (column k of L below diagonal)
        let mut norm_pp: f64 = 0.0;
        let mut norm_pm: f64 = 0.0;
        for i in (k + 1)..n {
            let lik = l[i + k * n]; // L[i,k] = U[k,i]
            let pp_i = p[i] + lik * wp;
            let pm_i = p[i] + lik * wm;
            norm_pp += pp_i.abs();
            norm_pm += pm_i.abs();
        }
        if wp.abs() + norm_pp >= wm.abs() + norm_pm {
            w[k] = wp;
            for i in (k + 1)..n {
                p[i] += l[i + k * n] * wp;
            }
        } else {
            w[k] = wm;
            for i in (k + 1)..n {
                p[i] += l[i + k * n] * wm;
            }
        }
    }

    // Step 2: solve Lᵀ v = w (SciPy: U v = w; U = Lᵀ, upper triangular).
    // Backward substitution on Lᵀ = forward substitution on L's rows.
    // (Lᵀ v)_i = sum_j L[j,i] v[j] = L[i,i] v[i] + sum_{j>i} L[j,i] v[j] = w[i]
    let mut v = w.clone();
    let l_mat = MatRef::from_column_major_slice(l, n, n);
    solve_upper_triangular_in_place(
        l_mat.transpose(),
        MatMut::from_column_major_slice_mut(&mut v, n, 1),
        Par::Seq,
    );

    let v_norm = v.norm(&mut ());
    let w_norm = w.norm(&mut ());
    let s_min = w_norm / v_norm;
    let z_min: Vec<f64> = v.iter().map(|x| x / v_norm).collect();
    (s_min, z_min)
}

/// Compute the term that makes the leading `k` by `k` submatrix of `A`
/// singular, where `k` is the 0-based pivot index at which the Cholesky
/// factorization of `A` failed.
///
/// SciPy: `singular_leading_submatrix(A, U, info)` where `info` is 1-based
/// (`info = k + 1`). `U` is the partial upper triangular factor from
/// `potrf(lower=False)`. Here `l` is colmat's partial lower triangular
/// factor (`l = Uᵀ`) in a column-major `n × n` buffer; only the lower
/// triangle is read.
///
/// Returns `(delta, v)` where `delta` added to `A[k,k]` makes the leading
/// `(k+1)×(k+1)` submatrix singular, and `v` satisfies `vᵀ B v = 0` for the
/// modified matrix `B`.
fn singular_leading_submatrix(a: &[f64], l: &[f64], n: usize, k: usize) -> (f64, Vec<f64>) {
    // SciPy (0-based with k0 = info - 1 = k):
    //   delta = sum(U[:k, k]^2) - A[k, k]
    // U[:k, k] = column k of U, rows 0..k-1 = row k of L, columns 0..k-1 = L[k, :k]
    let mut delta = 0.0;
    for j in 0..k {
        let l_kj = l[k + j * n]; // L[k,j] = U[j,k]
        delta += l_kj * l_kj;
    }
    delta -= a[k + k * n];

    let mut v = vec![0.0; n];
    v[k] = 1.0;
    if k != 0 {
        // SciPy: v[:k] = solve_triangular(U[:k, :k], -U[:k, k])
        // U[:k, :k] = L[:k, :k]ᵀ (upper triangular)
        // U[:k, k] = L[k, :k]ᵀ (column vector)
        // System: L[:k,:k]ᵀ x = -L[k,:k]ᵀ  (upper triangular solve)
        // Backward substitution on L[:k,:k]ᵀ:
        // (Lᵀ x)_i = sum_j L[j,i] x[j] for i,j < k
        // = L[i,i] x[i] + sum_{j>i, j<k} L[j,i] x[j] = -L[k,i]
        for i in 0..k {
            v[i] = -l[k + i * n]; // -L[k,i] = -U[i,k]
        }
        let l_mat = MatRef::from_column_major_slice(l, n, n);
        solve_upper_triangular_in_place(
            l_mat.submatrix(0, 0, k, k).transpose(),
            MatMut::from_column_major_slice_mut(&mut v[..k], k, 1),
            Par::Seq,
        );
    }
    (delta, v)
}

/// The state of a trust-exact run.
///
/// The caller answers [`TrustExactStep::Evaluate`] with `f` and the
/// gradient, and [`TrustExactStep::Hessian`] with the dense Hessian as a
/// column-major `n × n` slice.
///
/// Unlike dogleg, the Hessian is requested at every trial point (not just
/// accepted ones), matching SciPy's `IterativeSubproblem.__init__` which
/// eagerly accesses `self.hess`. This means `nhev = 1 + nit = nfev`, except
/// for a run that stops at `x0` before the first iteration: it requests no
/// Hessian (`nhev = 0`), where SciPy has already evaluated one (`nhev = 1`).
///
/// **Trust-exact is host-only because its state is dense.** `V` must therefore
/// expose its entries (`AsRef<[f64]>`, `AsMut<[f64]>`), because the Cholesky
/// factorization of `H + λI` needs them. This is a bound of this state alone,
/// not of [`Vector`], as for [`BfgsState`](crate::bfgs::BfgsState).
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
///
/// let cfg = TrustRegionConfig::scipy_default(3);
/// let state = TrustExactState::new(&cfg, &mut (), vec![0.0; 3]);
/// assert_eq!(state.x(), &[0.0; 3]);
/// assert_eq!((state.iterations(), state.evaluations()), (0, 0));
/// ```
pub struct TrustExactState<V> {
    /// Iterate, trust radius, acceptance, stopping rules and counters.
    outer: OuterLoop<V>,
    phase: Phase,
    /// Hessian data at the current iterate; set by the first Hessian.
    hd: Option<HessianData>,
    /// The caller's last gradient (at the trial point while its Hessian is
    /// awaited), with its norm and the objective there.
    grad: V,
    grad_norm: f64,
    f_trial: f64,
    /// Whether the trial step was accepted; applied once its Hessian is known.
    trial_accepted: bool,
    /// Lower damping bound and trust radius of the last solve at this iterate.
    /// SciPy keeps them on the subproblem object, so an accepted step resets them.
    previous_solve: Option<(f64, f64)>,
    chol: Cholesky,
}

// Manual: the Cholesky and MemStack scratch buffers carry no state worth printing.
impl<V: core::fmt::Debug> core::fmt::Debug for TrustExactState<V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TrustExactState")
            .field("outer", &self.outer)
            .field("phase", &self.phase)
            .field("previous_solve", &self.previous_solve)
            .finish_non_exhaustive()
    }
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> TrustExactState<V> {
    /// A state at `x0`; nothing is evaluated yet.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(3);
    /// let state = TrustExactState::new(&cfg, &mut (), vec![0.0; 3]);
    /// assert_eq!(state.x(), &[0.0; 3]);
    /// ```
    pub fn new(cfg: &TrustRegionConfig, _ctx: &mut V::Ctx, x0: V) -> Self {
        let n = x0.as_ref().len();
        Self {
            grad: x0.clone(),
            outer: OuterLoop::new(cfg, x0),
            phase: Phase::Start,
            hd: None,
            grad_norm: f64::NAN,
            f_trial: f64::NAN,
            trial_accepted: false,
            previous_solve: None,
            chol: Cholesky::new(n),
        }
    }

    /// What to do next.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustExactStep, TrustRegionConfig};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let state = TrustExactState::new(&cfg, &mut (), vec![2.0]);
    /// assert!(matches!(state.ask(), TrustExactStep::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> TrustExactStep<'_, V> {
        match self.outer.terminated {
            Some(t) => TrustExactStep::Converged(t),
            None => match self.phase {
                Phase::Start => TrustExactStep::Evaluate { x: &self.outer.x },
                Phase::Hessian => TrustExactStep::Hessian { x: &self.outer.x },
                Phase::EvaluateTrial => TrustExactStep::Evaluate {
                    x: &self.outer.x_trial,
                },
                Phase::HessianTrial => TrustExactStep::Hessian {
                    x: &self.outer.x_trial,
                },
            },
        }
    }

    /// Passes `f` and the gradient at the point last asked by
    /// [`TrustExactStep::Evaluate`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustExactStep, TrustRegionConfig};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = TrustExactState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// assert!(matches!(state.ask(), TrustExactStep::Hessian { .. } | TrustExactStep::Converged(_)));
    /// ```
    pub fn tell(&mut self, cfg: &TrustRegionConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        if self.outer.terminated.is_some() {
            return;
        }
        if grad.as_ref().len() != self.grad.as_ref().len() {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        match self.phase {
            Phase::Start => {
                self.grad.clone_from(grad);
                if self.outer.start(cfg, ctx, f, grad) {
                    self.phase = Phase::Hessian;
                }
            }
            Phase::EvaluateTrial => {
                self.grad.clone_from(grad);
                self.grad_norm = grad.norm(ctx);
                self.f_trial = f;
                if let Some(accepted) = self.outer.judge(cfg, f, self.grad_norm) {
                    self.trial_accepted = accepted;
                    // SciPy creates m_proposed (evaluating its Hessian) before
                    // it applies the acceptance decision, so the Hessian at the
                    // trial point is requested either way.
                    self.phase = Phase::HessianTrial;
                }
            }
            Phase::Hessian | Phase::HessianTrial => {
                self.outer.stop(Termination::NonFiniteValue);
            }
        }
    }

    /// Passes the dense Hessian at the point last asked by
    /// [`TrustExactStep::Hessian`], as a column-major `n × n` slice.
    ///
    /// The Hessian must be symmetric. This is not checked: the Cholesky
    /// factorization reads only the lower triangle, while the eigenvalue bounds
    /// and the model prediction use the full matrix, so for an asymmetric `hess`
    /// the step and its model disagree.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustExactStep, TrustRegionConfig};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = TrustExactState::new(&cfg, &mut (), vec![2.0]);
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// state.tell_hessian(&cfg, &mut (), &[1.0]);
    /// assert!(matches!(state.ask(), TrustExactStep::Evaluate { .. } | TrustExactStep::Converged(_)));
    /// ```
    pub fn tell_hessian(&mut self, cfg: &TrustRegionConfig, ctx: &mut V::Ctx, hess: &[f64]) {
        if self.outer.terminated.is_some() {
            return;
        }
        let n = self.grad.as_ref().len();
        if hess.len() != n * n {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        if hess.iter().any(|v| !v.is_finite()) {
            self.outer.stop(Termination::NonFiniteValue);
            return;
        }
        match self.phase {
            Phase::Hessian => {
                self.outer.nhev += 1;
                self.hd = Some(HessianData::new(hess, n));
                self.solve_subproblem(ctx);
            }
            Phase::HessianTrial => {
                self.outer.nhev += 1;
                if self.trial_accepted {
                    self.outer.accept(self.f_trial, &self.grad, self.grad_norm);
                    self.hd = Some(HessianData::new(hess, n));
                    self.previous_solve = None;
                }
                if self.outer.end_iteration(cfg) {
                    self.solve_subproblem(ctx);
                }
            }
            _ => {
                self.outer.stop(Termination::NonFiniteValue);
            }
        }
    }

    /// The last accepted iterate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.x(), &[3.0]);
    /// ```
    pub fn x(&self) -> &V {
        &self.outer.x
    }

    /// `f` at [`x`](Self::x); NaN before the first `tell`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert!(state.f().is_nan());
    /// ```
    pub fn f(&self) -> f64 {
        self.outer.f
    }

    /// The gradient at [`x`](Self::x).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// assert_eq!(state.grad().len(), 2);
    /// ```
    pub fn grad(&self) -> &V {
        &self.outer.g
    }

    /// The current trust radius.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.trust_radius(), 1.0);
    /// ```
    pub fn trust_radius(&self) -> f64 {
        self.outer.trust_radius
    }

    /// Accepted iterations (SciPy's `nit`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn iterations(&self) -> usize {
        self.outer.iterations
    }

    /// Function evaluations (SciPy's `nfev`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.evaluations(), 0);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.outer.nfev
    }

    /// Gradient evaluations (SciPy's `njev`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.gradient_requests(), 0);
    /// ```
    pub fn gradient_requests(&self) -> usize {
        self.outer.njev
    }

    /// Dense Hessian evaluations (SciPy's `nhev`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.hessian_requests(), 0);
    /// ```
    pub fn hessian_requests(&self) -> usize {
        self.outer.nhev
    }

    /// Why the run ended, `None` while it is running.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.outer.terminated
    }
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> TrustExactState<V> {
    /// Solves the subproblem at the current iterate and sets up the trial point.
    fn solve_subproblem(&mut self, ctx: &mut V::Ctx) {
        let outer = &mut self.outer;
        let Some(hd) = &self.hd else {
            outer.stop(Termination::NonFiniteValue);
            return;
        };
        let radius = outer.trust_radius;
        // A lower bound on λ found for a larger radius still holds.
        let known_lb = match self.previous_solve {
            Some((lb, previous_radius)) if radius < previous_radius => lb,
            _ => 0.0,
        };
        let step = match solve_exact(
            hd,
            outer.g.as_ref(),
            outer.g_norm,
            radius,
            known_lb,
            &mut self.chol,
        ) {
            Ok(step) => step,
            Err(reason) => {
                outer.stop(reason);
                return;
            }
        };
        self.previous_solve = Some((step.lambda_lb, radius));
        let hp = dense::vector_like(&outer.x, &hd.product(&step.p));
        let p = dense::vector_like(&outer.x, &step.p);
        if outer.propose(ctx, &p, &hp, step.hits_boundary) {
            self.phase = Phase::EvaluateTrial;
        }
    }
}

/// Cholesky factor of `H + λI` with its workspace.
struct Cholesky {
    /// `L` in the lower triangle after a successful [`factor`](Self::factor).
    l: Mat<f64>,
    mem: MemBuffer,
}

impl Cholesky {
    fn new(n: usize) -> Self {
        Self {
            l: Mat::zeros(n, n),
            mem: MemBuffer::new(Llt::<f64>::new_scratch(n, Par::Seq.shape())),
        }
    }

    /// Factorizes `H + λI`; `Err` holds the 0-based index of the first
    /// non-positive pivot (LAPACK's `info - 1`).
    fn factor(&mut self, h: &[f64], lambda: f64) -> Result<(), usize> {
        #[cfg(test)]
        scipy_cases::record_factor(lambda);
        let n = self.l.nrows();
        self.l.copy_from(MatRef::from_column_major_slice(h, n, n));
        for i in 0..n {
            self.l[(i, i)] += lambda;
        }
        cholesky_in_place(
            self.l.as_mut(),
            Default::default(),
            Par::Seq,
            MemStack::new(&mut self.mem),
            Default::default(),
        )
        .map(|_| ())
        .map_err(|LltError::NonPositivePivot { index }| index)
    }

    /// `L⁻¹ v`.
    fn solve_l(&self, v: &[f64]) -> Vec<f64> {
        let mut out = v.to_vec();
        solve_lower_triangular_in_place(
            self.l.as_ref(),
            MatMut::from_column_major_slice_mut(&mut out, v.len(), 1),
            Par::Seq,
        );
        out
    }

    /// `L⁻ᵀ v`.
    fn solve_lt(&self, v: &[f64]) -> Vec<f64> {
        let mut out = v.to_vec();
        solve_upper_triangular_in_place(
            self.l.as_ref().transpose(),
            MatMut::from_column_major_slice_mut(&mut out, v.len(), 1),
            Par::Seq,
        );
        out
    }

    /// `L` as a column-major slice with a zero upper triangle.
    fn lower(&self) -> Vec<f64> {
        let n = self.l.nrows();
        let mut out = vec![0.0; n * n];
        for j in 0..n {
            for i in j..n {
                out[i + j * n] = self.l[(i, j)];
            }
        }
        out
    }
}

/// Result of one subproblem solve.
#[derive(Debug)]
struct ExactStep {
    p: Vec<f64>,
    hits_boundary: bool,
    /// The final lower bound on the damping factor, divided by the
    /// [`HessianData::scale`] of the solve.
    lambda_lb: f64,
}

/// The next damping factor inside the bounds (SciPy's safeguarded geometric mean).
fn damping_between(lb: f64, ub: f64) -> f64 {
    let product = lb * ub;
    let mean = if product.is_normal() {
        product.sqrt()
    } else {
        // The product overflows or underflows where the mean does not.
        lb.sqrt() * ub.sqrt()
    };
    mean.max(lb + UPDATE_COEFF * (ub - lb))
}

/// The damping factor after one that was too small: `next`, or `lambda` plus a
/// growing `nudge` if rounding left `next` no larger than `lambda`. `lambda`
/// must be finite: no nudge moves an infinite one.
fn increased(lambda: f64, next: f64, nudge: &mut f64) -> f64 {
    if next > lambda {
        return next;
    }
    while lambda + *nudge <= lambda {
        *nudge *= 2.0;
    }
    let next = lambda + *nudge;
    *nudge *= 2.0;
    next
}

/// Solves the trust-region subproblem nearly exactly (SciPy's
/// `IterativeSubproblem.solve`). `g` and `g_norm` are of the unscaled problem.
/// `known_lb` is the `lambda_lb` of an earlier solve with the same `hd`, or 0.
///
/// SciPy's loop has no iteration limit and repeats forever once rounding keeps
/// λ from changing. Safeguards make this one finite; none acts while λ
/// still moves as SciPy's does:
///
/// - a λ that is too small (failed factorization, or a step outside the
///   boundary) always increases ([`increased`]);
/// - with a negligible gradient, a λ at rounding level counts as λ = 0;
/// - a step inside the boundary is taken as the hard case once the bounds have
///   collapsed onto its λ;
/// - a λ that is not finite (`‖g‖/Δ` overflows) ends the run with
///   [`Termination::LinalgError`];
/// - a solve that is not done after [`MAX_DAMPING_UPDATES`] ends the run with
///   [`Termination::LinalgError`].
fn solve_exact(
    hd: &HessianData,
    g: &[f64],
    g_norm: f64,
    radius: f64,
    known_lb: f64,
    chol: &mut Cholesky,
) -> Result<ExactStep, Termination> {
    let ctx = &mut ();
    let (k_easy, k_hard) = stop_criteria();
    let n = g.len();
    // From here on H, g and λ are all divided by `hd.scale`; p is unchanged.
    let mut neg_g = g.to_vec();
    neg_g.scale(ctx, -hd.scale.recip());
    let g_norm = g_norm / hd.scale;

    // Initial bounds and damping factor (SciPy's _initial_values).
    let mut lambda_ub =
        (g_norm / radius + (-hd.gershgorin_lb).min(hd.hess_fro).min(hd.hess_inf)).max(0.0);
    let mut lambda_lb = (0.0f64)
        .max(-hd.min_diag)
        .max(g_norm / radius - hd.gershgorin_ub.min(hd.hess_fro).min(hd.hess_inf))
        .max(known_lb);
    let mut lambda = if lambda_lb == 0.0 {
        0.0
    } else {
        damping_between(lambda_lb, lambda_ub)
    };
    // Smallest increase of a λ that is too small; doubled at each use.
    let mut nudge = hd.close_to_zero.max(f64::MIN_POSITIVE);

    let mut factored = chol.factor(&hd.h, lambda);
    for _ in 0..MAX_DAMPING_UPDATES {
        // ‖g‖/Δ overflows for a tiny or underflowed radius; no λ solves that.
        if !lambda.is_finite() {
            return Err(Termination::LinalgError);
        }
        match factored {
            Ok(()) if g_norm > hd.close_to_zero => {
                // (H + λI) p = -g as L y = -g, Lᵀ p = y.
                let y = chol.solve_l(&neg_g);
                let mut p = chol.solve_lt(&y);
                let p_norm = p.norm(ctx);
                if p_norm <= radius && lambda == 0.0 {
                    return Ok(ExactStep {
                        p,
                        hits_boundary: false,
                        lambda_lb,
                    });
                }
                // Newton step for λ (Nocedal & Wright, formula 4.44, p. 87).
                let w_norm = chol.solve_l(&p).norm(ctx);
                let ratio = p_norm / w_norm;
                let lambda_new = lambda + ratio * ratio * (p_norm - radius) / radius;

                if p_norm < radius {
                    // Inside the boundary: check for the hard case.
                    let (s_min, z_min) = estimate_smallest_singular_value(&chol.lower(), n);
                    let (ta, tb) = boundary_intersections(ctx, &p, &z_min, radius);
                    let step_len = if ta.abs() < tb.abs() { ta } else { tb };
                    // pᵀ(H + λI)p = ‖Lᵀp‖² = ‖y‖².
                    let quadratic_term = y.dot(ctx, &y);
                    let relative_error = (step_len * step_len * s_min * s_min)
                        / (quadratic_term + lambda * radius * radius);
                    lambda_ub = lambda;
                    if relative_error > k_hard {
                        lambda_lb = lambda_lb.max(lambda - s_min * s_min);
                        factored = chol.factor(&hd.h, lambda_new);
                        if factored.is_ok() {
                            lambda = lambda_new;
                            continue;
                        }
                        lambda_lb = lambda_lb.max(lambda_new);
                        lambda = damping_between(lambda_lb, lambda_ub);
                    }
                    // Hard case; also taken when the bounds have collapsed onto
                    // this λ, so that no better one can be represented.
                    if relative_error <= k_hard || lambda >= lambda_ub {
                        p.axpy(ctx, step_len, &z_min);
                        return Ok(ExactStep {
                            p,
                            hits_boundary: true,
                            lambda_lb,
                        });
                    }
                } else {
                    if (p_norm - radius).abs() / radius <= k_easy {
                        return Ok(ExactStep {
                            p,
                            hits_boundary: true,
                            lambda_lb,
                        });
                    }
                    lambda_lb = lambda;
                    lambda = increased(lambda, lambda_new, &mut nudge);
                }
            }
            Ok(()) => {
                // Gradient very close to zero.
                if lambda == 0.0 {
                    return Ok(ExactStep {
                        p: vec![0.0; n],
                        hits_boundary: false,
                        lambda_lb,
                    });
                }
                let (s_min, mut z_min) = estimate_smallest_singular_value(&chol.lower(), n);
                if radius * radius * s_min * s_min <= k_hard * lambda * radius * radius {
                    z_min.scale(ctx, radius);
                    return Ok(ExactStep {
                        p: z_min,
                        hits_boundary: true,
                        lambda_lb,
                    });
                }
                if lambda <= hd.close_to_zero {
                    // H is positive semidefinite up to rounding: like λ = 0
                    // above. For a singular H the test on s_min never passes and
                    // λ would shrink forever.
                    return Ok(ExactStep {
                        p: vec![0.0; n],
                        hits_boundary: false,
                        lambda_lb,
                    });
                }
                lambda_ub = lambda;
                lambda_lb = lambda_lb.max(lambda - s_min * s_min);
                lambda = damping_between(lambda_lb, lambda_ub);
            }
            Err(pivot) => {
                let mut a = hd.h.clone();
                for i in 0..n {
                    a[i + i * n] += lambda;
                }
                let (delta, v) = singular_leading_submatrix(&a, &chol.lower(), n, pivot);
                let v_norm = v.norm(ctx);
                lambda_lb = lambda_lb.max(lambda + delta / (v_norm * v_norm));
                lambda = increased(lambda, damping_between(lambda_lb, lambda_ub), &mut nudge);
                lambda_ub = lambda_ub.max(lambda);
            }
        }
        factored = chol.factor(&hd.h, lambda);
    }
    Err(Termination::LinalgError)
}

/// Final result of a trust-exact run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{minimize_trust_exact, Termination, TrustRegionConfig};
///
/// let f = |x: &[f64], g: &mut [f64]| {
///     g[0] = x[0] - 3.0;
///     0.5 * (x[0] - 3.0) * (x[0] - 3.0)
/// };
/// let hess = |_x: &[f64], h: &mut [f64]| { h[0] = 1.0; };
/// let rep = minimize_trust_exact(f, hess, vec![0.0], &TrustRegionConfig::scipy_default(1));
/// assert_eq!(rep.termination, Termination::GradTol);
/// assert!((rep.x[0] - 3.0).abs() < 1e-4);
/// ```
#[derive(Clone, Debug)]
pub struct TrustExactReport {
    /// Last accepted point.
    pub x: Vec<f64>,
    /// Objective at x.
    pub f: f64,
    /// Gradient at x.
    pub grad: Vec<f64>,
    /// Why the solver stopped.
    pub termination: Termination,
    /// Outer iterations, SciPy nit.
    pub iterations: usize,
    /// Function evaluations, SciPy nfev.
    pub evaluations: usize,
    /// Gradient evaluations, SciPy njev.
    pub gradient_requests: usize,
    /// Dense Hessian evaluations, SciPy nhev.
    pub hessian_requests: usize,
}

/// Minimizes with a combined objective+gradient callback and a dense Hessian
/// callback, using the nearly exact trust-region method (SciPy's
/// `method="trust-exact"`).
///
/// The Hessian must be symmetric; see [`TrustExactState::tell_hessian`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{minimize_trust_exact, Termination, TrustRegionConfig};
///
/// // f(x) = (x - 3)^2 / 2, f'(x) = x - 3, H(x) = [[1]]
/// let f = |x: &[f64], g: &mut [f64]| {
///     g[0] = x[0] - 3.0;
///     0.5 * (x[0] - 3.0) * (x[0] - 3.0)
/// };
/// let hess = |_x: &[f64], h: &mut [f64]| {
///     h[0] = 1.0;
/// };
/// let rep = minimize_trust_exact(f, hess, vec![0.0], &TrustRegionConfig::scipy_default(1));
/// assert_eq!(rep.termination, Termination::GradTol);
/// assert!((rep.x[0] - 3.0).abs() < 1e-4);
/// ```
pub fn minimize_trust_exact<F, H>(
    mut f: F,
    mut hess: H,
    x0: Vec<f64>,
    cfg: &TrustRegionConfig,
) -> TrustExactReport
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
    H: FnMut(&[f64], &mut [f64]),
{
    let n = x0.len();
    let mut state = TrustExactState::new(cfg, &mut (), x0);
    let mut grad = vec![0.0; n];
    let mut hess_buf = vec![0.0; n * n];
    let termination = loop {
        match state.ask() {
            TrustExactStep::Evaluate { x } => {
                let value = f(x, &mut grad);
                state.tell(cfg, &mut (), value, &grad);
            }
            TrustExactStep::Hessian { x } => {
                hess(x, &mut hess_buf);
                state.tell_hessian(cfg, &mut (), &hess_buf);
            }
            TrustExactStep::Converged(reason) => break reason,
        }
    };
    TrustExactReport {
        x: state.x().to_vec(),
        f: state.f(),
        grad: state.grad().to_vec(),
        termination,
        iterations: state.iterations(),
        evaluations: state.evaluations(),
        gradient_requests: state.gradient_requests(),
        hessian_requests: state.hessian_requests(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64: a fixed sequence, so that a failure is reproducible.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        /// Small integers and zeros (exact ties, singular matrices) or a full mantissa.
        fn entry(&mut self) -> f64 {
            match self.below(3) {
                0 => 0.0,
                1 => self.below(7) as f64 - 3.0,
                _ => 2.0 * (self.next() >> 11) as f64 / (1u64 << 53) as f64 - 1.0,
            }
        }

        /// A power of ten from 1e-lo to 1e+hi.
        fn scale(&mut self, lo: i32, hi: i32) -> f64 {
            10f64.powi(self.below((lo + hi + 1) as u64) as i32 - lo)
        }
    }

    fn model(h: &[f64], g: &Vec<f64>, p: &Vec<f64>) -> f64 {
        g.dot(&mut (), p) + 0.5 * p.dot(&mut (), &dense::product(h, p))
    }

    #[test]
    fn every_random_degenerate_subproblem_is_solved() {
        // H has zeros, ties and singular blocks, g goes down to rounding level, and the scales
        // spread over many decades: the inputs on which λ can stop moving.
        let mut rng = Rng(197);
        let mut solved = 0;
        for case in 0..20_000 {
            let n = 1 + rng.below(4) as usize;
            let (h_scale, g_scale) = (rng.scale(12, 12), rng.scale(24, 6));
            let radius = rng.scale(8, 3);
            let mut h = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..=j {
                    let v = h_scale * rng.entry();
                    h[i + j * n] = v;
                    h[j + i * n] = v;
                }
            }
            let g: Vec<f64> = (0..n).map(|_| g_scale * rng.entry()).collect();
            let g_norm = g.norm(&mut ());
            if g_norm == 0.0 {
                continue;
            }
            let hd = HessianData::new(&h, n);
            let input = format!("case {case}: H = {h:?}, g = {g:?}, radius = {radius:e}");
            let p = solve_exact(&hd, &g, g_norm, radius, 0.0, &mut Cholesky::new(n))
                .unwrap_or_else(|reason| panic!("{input}: {reason:?}"))
                .p;
            solved += 1;
            let p_norm = p.norm(&mut ());
            if p_norm == 0.0 {
                assert!(g_norm <= hd.close_to_zero, "{input}: zero step");
                continue;
            }
            assert!(
                p_norm <= (1.0 + K_EASY) * radius * (1.0 + 1e-12),
                "{input}: norm {p_norm:e}"
            );
            // At least half the reduction of the Cauchy point, up to rounding in the model.
            let ghg = g.dot(&mut (), &dense::product(&h, &g));
            let mut t = radius / g_norm;
            if ghg > 0.0 {
                t = t.min(g_norm / ghg * g_norm);
            }
            let mut cauchy = g.clone();
            cauchy.scale(&mut (), -t);
            let rounding = hd.close_to_zero * p_norm * p_norm;
            let (m, m_cauchy) = (model(&h, &g, &p), model(&h, &g, &cauchy));
            assert!(
                m <= 0.5 * m_cauchy + rounding,
                "{input}: model {m:e}, Cauchy {m_cauchy:e}"
            );
        }
        assert!(solved > 15_000, "{solved}");
    }

    #[test]
    fn extreme_scales_always_terminate() {
        // Scales over the whole exponent range: norms, bounds and λ overflow or underflow. A step
        // may overflow too; `OuterLoop::propose` ends the run with `NonFiniteValue` on it.
        let mut rng = Rng(231);
        let mut solved = 0;
        for case in 0..4_000 {
            let n = 1 + rng.below(3) as usize;
            let (h_scale, g_scale) = (rng.scale(320, 300), rng.scale(320, 300));
            let radius = rng.scale(323, 300);
            let mut h = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..=j {
                    let v = h_scale * rng.entry();
                    h[i + j * n] = v;
                    h[j + i * n] = v;
                }
            }
            let g: Vec<f64> = (0..n).map(|_| g_scale * rng.entry()).collect();
            let g_norm = g.norm(&mut ());
            if g_norm == 0.0 || radius == 0.0 {
                continue;
            }
            let hd = HessianData::new(&h, n);
            match solve_exact(&hd, &g, g_norm, radius, 0.0, &mut Cholesky::new(n)) {
                Ok(_) => solved += 1,
                Err(reason) => assert_eq!(reason, Termination::LinalgError, "case {case}"),
            }
        }
        assert!(solved > 500, "{solved}");
    }

    #[test]
    fn a_diagonal_above_half_of_max_gives_finite_gershgorin_bounds() {
        // d > MAX/2, so d + |d| overflows; o and d ± o are exact.
        let (d, o) = (2f64.powi(1023), 2f64.powi(1020));
        assert_eq!(gershgorin_bounds(&[d], 1), (d, d));
        assert_eq!(gershgorin_bounds(&[-d], 1), (-d, -d));
        assert_eq!(gershgorin_bounds(&[d, o, o, d], 2), (d - o, d + o));
        assert_eq!(gershgorin_bounds(&[-d, o, o, -d], 2), (-d - o, -d + o));
        // With an upper bound of -inf the lower bound on λ was +inf: LinalgError.
        let g = [1.0];
        let hd = HessianData::new(&[-d], 1);
        let step = solve_exact(&hd, &g, 1.0, 1.0, 0.0, &mut Cholesky::new(1)).unwrap();
        assert!(step.hits_boundary && step.p[0].abs() == 1.0, "{step:?}");
    }

    /// One example of each way in which λ stops moving in SciPy's loop.
    #[test]
    fn stalled_damping_factor_still_gives_a_step() {
        let solve = |h: &[f64], g: &[f64], radius: f64| {
            let g_norm = g.to_vec().norm(&mut ());
            let hd = HessianData::new(h, g.len());
            solve_exact(&hd, g, g_norm, radius, 0.0, &mut Cholesky::new(g.len())).unwrap()
        };
        // The factorization fails at the collapsed bound λ = 1.
        let step = solve(&[-1.0], &[1e-20], 1.0);
        assert!(step.hits_boundary && step.p[0].abs() == 1.0, "{step:?}");
        // Outside the boundary, where the Newton update of λ rounds to nothing.
        let step = solve(&[-10.0], &[-2e-14], 10.0);
        assert!(step.hits_boundary, "{step:?}");
        assert!((step.p[0] - 10.0).abs() <= 1.0, "{step:?}");
        // A singular positive-semidefinite H with a gradient at rounding level: no useful step.
        let step = solve(&[1000.0, 0.0, 0.0, 0.0], &[0.0, 1e-16], 1.0);
        assert_eq!(step.p, vec![0.0, 0.0]);
        assert!(!step.hits_boundary);
        // The bounds collapse on a λ whose step stays inside the boundary.
        let step = solve(&[0.0, 0.0, 0.0, 3e-7], &[0.0, 7.305816619675709e-22], 1e3);
        assert!(step.p.norm(&mut ()) <= 1e3 * (1.0 + 1e-12), "{step:?}");
    }

    /// `(name, n, column-major H, g, radius, hits_boundary)`.
    type Subproblem = (&'static str, usize, Vec<f64>, Vec<f64>, f64, bool);

    /// Subproblems with finite entries of which an absolute row sum overflows, except `n = 1`,
    /// where a row sum is one entry and cannot.
    fn row_sum_overflow_cases() -> Vec<Subproblem> {
        let (d, o) = (1e308, 9e307);
        let pd = vec![d, o, o, d];
        // Eigenvalues 2.5e308 along (1, 1) and -5e307 along (1, -1).
        let indefinite = vec![1e308, 1.5e308, 1.5e308, 1e308];
        // Diagonal 9e307, the rest 4e307: eigenvalues 5e307 and 2.5e308.
        let mut five = vec![4e307; 25];
        for i in 0..5 {
            five[i * 6] = 9e307;
        }
        let g5 = vec![1e300, -2e299, 0.0, 5e299, -1e300];
        vec![
            ("interior", 2, pd.clone(), vec![-1e300, 0.0], 1.0, false),
            ("boundary", 2, pd, vec![-1e300, 0.0], 1e-8, true),
            (
                "indefinite",
                2,
                indefinite.clone(),
                vec![1e300, 0.0],
                1.0,
                true,
            ),
            ("hard case", 2, indefinite, vec![1e300, 1e300], 1.0, true),
            ("n = 1", 1, vec![f64::MAX], vec![1e300], 1.0, false),
            ("n = 5 interior", 5, five.clone(), g5.clone(), 1.0, false),
            ("n = 5 boundary", 5, five, g5, 1e-8, true),
        ]
    }

    fn solve_divided(
        (name, n, h, g, radius, _): &Subproblem,
        divisor: f64,
        known_lb: f64,
    ) -> ExactStep {
        let h: Vec<f64> = h.iter().map(|v| v / divisor).collect();
        let g: Vec<f64> = g.iter().map(|v| v / divisor).collect();
        let g_norm = g.norm(&mut ());
        let hd = HessianData::new(&h, *n);
        solve_exact(&hd, &g, g_norm, *radius, known_lb, &mut Cholesky::new(*n))
            .unwrap_or_else(|reason| panic!("{name} / {divisor}, radius {radius:e}: {reason:?}"))
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn row_sum_overflow_gives_the_step_of_the_divided_problem() {
        // Dividing H and g by one number leaves the subproblem's minimizer unchanged, and by a
        // power of four also every rounding of the iteration (Cholesky takes square roots). The
        // divided problems are below the threshold, so they are solved as they are.
        for case in row_sum_overflow_cases() {
            let step = solve_divided(&case, 1.0, 0.0);
            let (name, radius, hits_boundary) = (case.0, case.4, case.5);
            assert_eq!(step.hits_boundary, hits_boundary, "{name}: {step:?}");
            let p_norm = step.p.norm(&mut ());
            if hits_boundary {
                assert!(
                    (p_norm / radius - 1.0).abs() <= K_EASY + 1e-12,
                    "{name}: {step:?}"
                );
            } else {
                assert!(p_norm > 0.0 && p_norm < radius, "{name}: {step:?}");
            }
            for divisor in [2f64.powi(100), 2f64.powi(200)] {
                let divided = solve_divided(&case, divisor, 0.0);
                assert_eq!(bits(&step.p), bits(&divided.p), "{name} / {divisor}");
                assert_eq!(step.hits_boundary, divided.hits_boundary, "{name}");
            }
        }
    }

    #[test]
    fn huge_hessian_steps_reach_the_reference_value() {
        // ‖H‖∞ > 2⁹⁶⁰, with and without overflowing row sums: failed factorizations with a pivot
        // at rounding level, and radii above 1, where intermediates of an undivided solve
        // overflow. Reference values from `scripts/gen_trust_exact_huge_hessian_reference.py`
        // (mpmath), in units of 2⁶⁰⁰.
        let csv = include_str!("../../tests/data/trust_exact/huge_hessian.csv");
        let numbers =
            |field: &str| -> Vec<f64> { field.split(' ').map(|t| t.parse().unwrap()).collect() };
        let unit = 2f64.powi(-600);
        let mut problems = 0;
        for line in csv.lines().filter(|line| !line.starts_with('#')).skip(1) {
            let field: Vec<&str> = line.split(',').collect();
            let (name, n) = (field[0], field[1].parse::<usize>().unwrap());
            let (radius, optimum) = (numbers(field[2])[0], numbers(field[3])[0]);
            let (h, g) = (numbers(field[4]), numbers(field[5]));
            let hd = HessianData::new(&h, n);
            let g_norm = g.norm(&mut ());
            let p = solve_exact(&hd, &g, g_norm, radius, 0.0, &mut Cholesky::new(n))
                .unwrap_or_else(|reason| panic!("{name}: {reason:?}"))
                .p;
            assert!(p.norm(&mut ()) <= (1.0 + K_EASY) * radius, "{name}: {p:?}");
            let small = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| x * unit).collect() };
            let value = model(&small(&h), &small(&g), &p);
            assert!(
                value <= (1.0 - K_HARD) * optimum,
                "{name}: {value:e} against {optimum:e}"
            );
            problems += 1;
        }
        assert_eq!(problems, 8);
    }

    #[test]
    fn huge_hessian_threshold_is_2_to_the_960() {
        // H = [[3b, c], [c, 3b]] has ‖H‖∞ = 3b + c: 2⁹⁶⁰ at c = b, and the next double at
        // c = b + 2⁹⁰⁸.
        let (b, at) = (2f64.powi(958), 2f64.powi(960));
        let g = [2f64.powi(955), -(2f64.powi(950))];
        let mut steps = Vec::new();
        for (c, norm, scale) in [
            (b, at, 1.0),
            (b + 2f64.powi(908), at.next_up(), 2f64.powi(128)),
        ] {
            let h = [3.0 * b, c, c, 3.0 * b];
            let hd = HessianData::new(&h, 2);
            assert_eq!((hd.scale, hd.hess_inf * hd.scale), (scale, norm));
            // Interior and boundary: the same bits with and without the division.
            for radius in [1.0, 1e-3] {
                let solve = |hd: &HessianData| {
                    let g_norm = g.to_vec().norm(&mut ());
                    solve_exact(hd, &g, g_norm, radius, 0.0, &mut Cholesky::new(2)).unwrap()
                };
                let (step, undivided) = (solve(&hd), solve(&HessianData::of(h.to_vec(), 2)));
                assert_eq!(
                    bits(&step.p),
                    bits(&undivided.p),
                    "{norm:e}, radius {radius}"
                );
                assert!(step.p.norm(&mut ()) > 0.0);
                steps.push(step.p);
            }
        }
        // The two Hessians differ in the last bit, and so do the steps at most.
        for (x, y) in steps[..2].iter().zip(&steps[2..]) {
            for (x, y) in x.iter().zip(y) {
                assert!((x - y).abs() <= 8.0 * EPS * x.abs(), "{x:e} {y:e}");
            }
        }
    }

    #[test]
    fn row_sum_overflow_keeps_a_negligible_gradient_negligible() {
        // n·eps·‖H‖∞ is about 1e293: g = (1e200, 0) is rounding noise for this H.
        let h = vec![1e308, 9e307, 9e307, 1e308];
        let case: Subproblem = ("negligible", 2, h, vec![1e200, 0.0], 1.0, false);
        for divisor in [1.0, 2f64.powi(100)] {
            let step = solve_divided(&case, divisor, 0.0);
            assert_eq!(step.p, vec![0.0, 0.0], "/ {divisor}");
            assert!(!step.hits_boundary);
        }
    }

    #[test]
    fn row_sum_overflow_leaves_the_hessian_product_unscaled() {
        // The row (1e308, 1e308, -1e308) sums to 3e308 in absolute value, and to 1e308 at
        // p = (1, 1, 1).
        let a = 1e308;
        let h = [a, a, -a, a, -a, a, -a, a, a];
        assert_eq!(HessianData::new(&h, 3).product(&[1.0; 3]), vec![a; 3]);
    }

    #[test]
    fn row_sum_overflow_carries_the_damping_bound_to_a_smaller_radius() {
        for case in row_sum_overflow_cases() {
            if case.1 == 1 {
                continue;
            }
            let first = solve_divided(&case, 1.0, 0.0);
            let first_small = solve_divided(&case, 2f64.powi(100), 0.0);
            let mut smaller = case.clone();
            smaller.4 *= 0.25;
            let again = solve_divided(&smaller, 1.0, first.lambda_lb);
            let again_small = solve_divided(&smaller, 2f64.powi(100), first_small.lambda_lb);
            assert!(again.p.norm(&mut ()) > 0.0, "{}", case.0);
            assert_eq!(bits(&again.p), bits(&again_small.p), "{}", case.0);
        }
    }
}

/// `(k_easy, k_hard)`, SciPy's stop criteria of the subproblem. Only a test can replace them.
fn stop_criteria() -> (f64, f64) {
    #[cfg(test)]
    if let Some(criteria) = scipy_cases::STOP_CRITERIA.with(std::cell::Cell::get) {
        return criteria;
    }
    (K_EASY, K_HARD)
}

#[cfg(test)]
mod scipy_cases;
