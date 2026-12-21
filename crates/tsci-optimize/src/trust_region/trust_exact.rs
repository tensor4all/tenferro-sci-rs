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
//! through `colmat`. The state works on `Vec<f64>` directly.
//!
//! ## Convention note
//!
//! SciPy uses LAPACK `potrf` with `lower=False`, producing an upper
//! triangular `U` with `H = UᵀU`. colmat's Cholesky produces a lower
//! triangular `L` with `H = LLᵀ`. The two are related by `L = Uᵀ`.
//! All helper functions below are written against colmat's `L` convention;
//! the mapping from SciPy's `U` is noted at each site.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::llt::factor::cholesky_in_place;
use colmat::linalg::solvers::Llt;
use colmat::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use colmat::mat::{Mat, MatMut, MatRef};
use colmat::Par;

use super::config::TrustRegionConfig;
use super::state::Termination;

const UPDATE_COEFF: f64 = 0.01;
const K_EASY: f64 = 0.1;
const K_HARD: f64 = 0.2;
const EPS: f64 = f64::EPSILON;

/// What the caller does next in a trust-exact run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{TrustExactState, TrustExactStep, TrustRegionConfig};
///
/// let cfg = TrustRegionConfig::scipy_default(2);
/// let state = TrustExactState::new(&cfg, vec![1.0, -1.0]);
/// match state.ask() {
///     TrustExactStep::Evaluate { x } => assert_eq!(x, &[1.0, -1.0]),
///     _ => panic!("nothing is evaluated yet"),
/// }
/// ```
#[derive(Debug)]
pub enum TrustExactStep<'a> {
    /// Compute `f(x)` and its gradient, then call [`TrustExactState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a [f64],
    },
    /// Compute the dense Hessian `H(x)` as a column-major `n × n` slice, then
    /// call [`TrustExactState::tell_hessian`].
    Hessian {
        /// The point at which the Hessian is evaluated.
        x: &'a [f64],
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
#[derive(Clone, Debug)]
struct HessianData {
    /// Column-major n×n Hessian.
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
    fn new(h: &[f64], n: usize) -> Self {
        let (gershgorin_lb, gershgorin_ub) = gershgorin_bounds(h, n);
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
            h: h.to_vec(),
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
        let lower = diag + diag_abs - row_sum;
        let upper = diag - diag_abs + row_sum;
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

    let v_norm = l2_norm(&v);
    let w_norm = l2_norm(&w);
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

/// Euclidean norm of a slice.
fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The state of a trust-exact run.
///
/// The caller answers [`TrustExactStep::Evaluate`] with `f` and the
/// gradient, and [`TrustExactStep::Hessian`] with the dense Hessian as a
/// column-major `n × n` slice.
///
/// Unlike dogleg, the Hessian is requested at every trial point (not just
/// accepted ones), matching SciPy's `IterativeSubproblem.__init__` which
/// eagerly accesses `self.hess`. This means `nhev = 1 + nit = nfev`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
///
/// let cfg = TrustRegionConfig::scipy_default(3);
/// let state = TrustExactState::new(&cfg, vec![0.0; 3]);
/// assert_eq!(state.x(), &[0.0; 3]);
/// assert_eq!((state.iterations(), state.evaluations()), (0, 0));
/// ```
pub struct TrustExactState {
    x: Vec<f64>,
    f: f64,
    g: Vec<f64>,
    g_norm: f64,
    trust_radius: f64,
    phase: Phase,
    n: usize,
    /// Hessian data at the current iterate.
    hd: Option<HessianData>,
    /// Hessian data at the trial point (for m_proposed).
    hd_trial: Option<HessianData>,
    /// Proposed step from the subproblem solve.
    p: Vec<f64>,
    hits_boundary: bool,
    predicted_value: f64,
    x_trial: Vec<f64>,
    f_trial: f64,
    g_trial: Vec<f64>,
    g_trial_norm: f64,
    /// Whether the current trial step was accepted (set in EvaluateTrial,
    /// consumed in HessianTrial).
    trial_accepted: bool,
    /// Damping factor state carried between outer iterations.
    lambda_lb: Option<f64>,
    previous_tr_radius: f64,
    iterations: usize,
    nfev: usize,
    njev: usize,
    nhev: usize,
    terminated: Option<Termination>,
    /// Scratch buffer for Cholesky factorization.
    chol_buf: Mat<f64>,
    /// Scratch buffer for the MemStack.
    mem: MemBuffer,
}

// Manual: the Cholesky and MemStack scratch buffers carry no state worth printing.
impl core::fmt::Debug for TrustExactState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TrustExactState")
            .field("x", &self.x)
            .field("f", &self.f)
            .field("g", &self.g)
            .field("trust_radius", &self.trust_radius)
            .field("phase", &self.phase)
            .field("lambda_lb", &self.lambda_lb)
            .field("iterations", &self.iterations)
            .field("nfev", &self.nfev)
            .field("njev", &self.njev)
            .field("nhev", &self.nhev)
            .field("terminated", &self.terminated)
            .finish_non_exhaustive()
    }
}

impl TrustExactState {
    /// A state at `x0`; nothing is evaluated yet.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(3);
    /// let state = TrustExactState::new(&cfg, vec![0.0; 3]);
    /// assert_eq!(state.x(), &[0.0; 3]);
    /// ```
    pub fn new(cfg: &TrustRegionConfig, x0: Vec<f64>) -> Self {
        let n = x0.len();
        let scratch = Llt::<f64>::new_scratch(n, Par::Seq.shape());
        Self {
            g: vec![0.0; n],
            p: vec![0.0; n],
            x_trial: vec![0.0; n],
            g_trial: vec![0.0; n],
            chol_buf: Mat::zeros(n, n),
            mem: MemBuffer::new(scratch),
            x: x0,
            f: f64::NAN,
            g_norm: f64::NAN,
            trust_radius: cfg.initial_trust_radius(),
            phase: Phase::Start,
            n,
            hd: None,
            hd_trial: None,
            hits_boundary: false,
            predicted_value: f64::NAN,
            f_trial: f64::NAN,
            g_trial_norm: f64::NAN,
            trial_accepted: false,
            lambda_lb: None,
            previous_tr_radius: -1.0,
            iterations: 0,
            nfev: 0,
            njev: 0,
            nhev: 0,
            terminated: None,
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
    /// let state = TrustExactState::new(&cfg, vec![2.0]);
    /// assert!(matches!(state.ask(), TrustExactStep::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> TrustExactStep<'_> {
        match self.terminated {
            Some(t) => TrustExactStep::Converged(t),
            None => match self.phase {
                Phase::Start => TrustExactStep::Evaluate { x: &self.x },
                Phase::Hessian => TrustExactStep::Hessian { x: &self.x },
                Phase::EvaluateTrial => TrustExactStep::Evaluate { x: &self.x_trial },
                Phase::HessianTrial => TrustExactStep::Hessian { x: &self.x_trial },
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
    /// let mut state = TrustExactState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]);
    /// assert!(matches!(state.ask(), TrustExactStep::Hessian { .. } | TrustExactStep::Converged(_)));
    /// ```
    pub fn tell(&mut self, cfg: &TrustRegionConfig, f: f64, grad: &[f64]) {
        if self.terminated.is_some() {
            return;
        }
        if grad.len() != self.n {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        match self.phase {
            Phase::Start => self.tell_start(cfg, f, grad),
            Phase::EvaluateTrial => self.tell_trial(cfg, f, grad),
            Phase::Hessian | Phase::HessianTrial => {
                self.terminated = Some(Termination::NonFiniteValue);
            }
        }
    }

    /// Passes the dense Hessian at the point last asked by
    /// [`TrustExactStep::Hessian`], as a column-major `n × n` slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustExactStep, TrustRegionConfig};
    ///
    /// let cfg = TrustRegionConfig::scipy_default(1);
    /// let mut state = TrustExactState::new(&cfg, vec![2.0]);
    /// state.tell(&cfg, 2.0, &[2.0]);
    /// state.tell_hessian(&cfg, &[1.0]);
    /// assert!(matches!(state.ask(), TrustExactStep::Evaluate { .. } | TrustExactStep::Converged(_)));
    /// ```
    pub fn tell_hessian(&mut self, cfg: &TrustRegionConfig, hess: &[f64]) {
        if self.terminated.is_some() {
            return;
        }
        if hess.len() != self.n * self.n {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        if hess.iter().any(|v| !v.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        match self.phase {
            Phase::Hessian => {
                self.nhev += 1;
                let hd = HessianData::new(hess, self.n);
                self.hd = Some(hd);
                self.solve_and_set_trial(cfg);
            }
            Phase::HessianTrial => {
                self.nhev += 1;
                let hd_trial = HessianData::new(hess, self.n);
                self.hd_trial = Some(hd_trial);
                self.after_hessian_trial(cfg);
            }
            _ => {
                self.terminated = Some(Termination::NonFiniteValue);
            }
        }
    }

    /// The last accepted iterate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert_eq!(state.x(), &[3.0]);
    /// ```
    pub fn x(&self) -> &[f64] {
        &self.x
    }

    /// `f` at [`x`](Self::x); NaN before the first `tell`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert!(state.f().is_nan());
    /// ```
    pub fn f(&self) -> f64 {
        self.f
    }

    /// The gradient at [`x`](Self::x).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(2), vec![3.0, 4.0]);
    /// assert_eq!(state.grad().len(), 2);
    /// ```
    pub fn grad(&self) -> &[f64] {
        &self.g
    }

    /// The current trust radius.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert_eq!(state.trust_radius(), 1.0);
    /// ```
    pub fn trust_radius(&self) -> f64 {
        self.trust_radius
    }

    /// Accepted iterations (SciPy's `nit`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Function evaluations (SciPy's `nfev`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert_eq!(state.evaluations(), 0);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.nfev
    }

    /// Gradient evaluations (SciPy's `njev`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert_eq!(state.gradient_requests(), 0);
    /// ```
    pub fn gradient_requests(&self) -> usize {
        self.njev
    }

    /// Dense Hessian evaluations (SciPy's `nhev`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert_eq!(state.hessian_requests(), 0);
    /// ```
    pub fn hessian_requests(&self) -> usize {
        self.nhev
    }

    /// Why the run ended, `None` while it is running.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustExactState, TrustRegionConfig};
    /// let state = TrustExactState::new(&TrustRegionConfig::scipy_default(1), vec![3.0]);
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<Termination> {
        self.terminated
    }
}

// Implementation of the state machine internals follows in the next section.

impl TrustExactState {
    fn tell_start(&mut self, cfg: &TrustRegionConfig, f: f64, grad: &[f64]) {
        self.nfev += 1;
        self.njev += 1;
        let g_norm = l2_norm(grad);
        if !(f.is_finite() && g_norm.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.f = f;
        self.g.clone_from_slice(grad);
        self.g_norm = g_norm;
        if g_norm < cfg.gtol() {
            self.terminated = Some(Termination::GradTol);
            return;
        }
        self.phase = Phase::Hessian;
    }

    fn tell_trial(&mut self, cfg: &TrustRegionConfig, f_trial: f64, grad_trial: &[f64]) {
        self.nfev += 1;
        let g_trial_norm = l2_norm(grad_trial);
        if !(f_trial.is_finite() && g_trial_norm.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.f_trial = f_trial;
        self.g_trial.clone_from_slice(grad_trial);
        self.g_trial_norm = g_trial_norm;

        let actual_reduction = self.f - f_trial;
        let predicted_reduction = self.f - self.predicted_value;
        if predicted_reduction <= 0.0 {
            self.terminated = Some(Termination::BadApproximation);
            return;
        }
        let rho = actual_reduction / predicted_reduction;
        if rho < 0.25 {
            self.trust_radius *= 0.25;
        } else if rho > 0.75 && self.hits_boundary {
            self.trust_radius = (2.0 * self.trust_radius).min(cfg.max_trust_radius());
        }
        self.trial_accepted = rho > cfg.eta();
        self.iterations += 1;
        // SciPy creates m_proposed (evaluating its Hessian) before the
        // acceptance decision is applied. Request the Hessian at the trial
        // point regardless of acceptance.
        self.phase = Phase::HessianTrial;
    }

    /// After receiving the Hessian at the trial point: apply the acceptance
    /// decision, check convergence, and solve the next subproblem.
    fn after_hessian_trial(&mut self, cfg: &TrustRegionConfig) {
        if self.trial_accepted {
            self.njev += 1;
            self.x.clone_from_slice(&self.x_trial);
            self.f = self.f_trial;
            self.g.clone_from_slice(&self.g_trial);
            self.g_norm = self.g_trial_norm;
            self.hd = self.hd_trial.take();
            // Reset the iterative subproblem state: SciPy re-instantiates
            // IterativeSubproblem at each accepted iterate, so lambda_lb
            // and previous_tr_radius must not carry over.
            self.lambda_lb = None;
            self.previous_tr_radius = -1.0;
        }
        // Convergence checks (SciPy's order).
        if self.g_norm < cfg.gtol() {
            self.terminated = Some(Termination::GradTol);
            return;
        }
        if self.iterations >= cfg.maxiter() {
            self.terminated = Some(Termination::MaxIter);
            return;
        }
        self.solve_and_set_trial(cfg);
    }

    /// Solves the trust-region subproblem at the current iterate using the
    /// iterative damping-factor method, then sets up the trial point.
    ///
    /// This is a port of `IterativeSubproblem.solve()` from SciPy's
    /// `_trustregion_exact.py`.
    fn solve_and_set_trial(&mut self, _cfg: &TrustRegionConfig) {
        let hd = match &self.hd {
            Some(hd) => hd,
            None => {
                self.terminated = Some(Termination::NonFiniteValue);
                return;
            }
        };
        let n = self.n;
        let tr_radius = self.trust_radius;
        let jac_mag = self.g_norm;

        // Initial values for the damping factor (SciPy's _initial_values).
        let mut lambda_ub =
            (jac_mag / tr_radius + (-hd.gershgorin_lb).min(hd.hess_fro).min(hd.hess_inf)).max(0.0);
        let mut lambda_lb = (0.0f64)
            .max(-hd.min_diag)
            .max(jac_mag / tr_radius - hd.gershgorin_ub.min(hd.hess_fro).min(hd.hess_inf));
        // Improve bounds with previous info.
        if tr_radius < self.previous_tr_radius
            && let Some(prev_lb) = self.lambda_lb
        {
            lambda_lb = lambda_lb.max(prev_lb);
        }
        let mut lambda_current = if lambda_lb == 0.0 {
            0.0
        } else {
            (lambda_lb * lambda_ub)
                .sqrt()
                .max(lambda_lb + UPDATE_COEFF * (lambda_ub - lambda_lb))
        };

        let mut hits_boundary = true;
        let mut already_factorized = false;
        // Factorization result: (upper triangle of L buffer, info).
        // info = 0 means success; info > 0 means pivot index (0-based) + 1.
        let mut factorized = false;
        let mut info: usize = 0;

        let p: Vec<f64>;
        loop {
            // Compute Cholesky factorization of H + lambda*I.
            if already_factorized {
                already_factorized = false;
            } else {
                // Build H + lambda*I into chol_buf (column-major).
                for j in 0..n {
                    for i in 0..n {
                        let mut v = hd.h[i + j * n];
                        if i == j {
                            v += lambda_current;
                        }
                        self.chol_buf[(i, j)] = v;
                    }
                }
                let stack = MemStack::new(&mut self.mem);
                let result = cholesky_in_place(
                    self.chol_buf.as_mut(),
                    Default::default(),
                    Par::Seq,
                    stack,
                    Default::default(),
                );
                match result {
                    Ok(_) => {
                        factorized = true;
                        info = 0;
                    }
                    Err(colmat::linalg::cholesky::llt::factor::LltError::NonPositivePivot {
                        index,
                    }) => {
                        factorized = false;
                        info = index + 1; // Convert to 1-based like LAPACK.
                    }
                }
            }

            if factorized && jac_mag > hd.close_to_zero {
                // Successful factorization, gradient not close to zero.
                // Extract L (lower triangle of chol_buf).
                // Solve (H + lambda*I) p = -g via L Lᵀ p = -g.
                let l_buf = self.chol_buf.as_ref();
                // Solve (H + lambda*I) p = -g as L y = -g, then Lᵀ p = y.
                let mut p_vec: Vec<f64> = self.g.iter().map(|g| -g).collect();
                solve_lower_triangular_in_place(
                    l_buf,
                    MatMut::from_column_major_slice_mut(&mut p_vec, n, 1),
                    Par::Seq,
                );
                solve_upper_triangular_in_place(
                    l_buf.transpose(),
                    MatMut::from_column_major_slice_mut(&mut p_vec, n, 1),
                    Par::Seq,
                );
                let p_norm = l2_norm(&p_vec);

                // Check for interior convergence.
                if p_norm <= tr_radius && lambda_current == 0.0 {
                    hits_boundary = false;
                    p = p_vec;
                    break;
                }

                // Solve L w = p (SciPy: Uᵀ w = p; Uᵀ = L, lower triangular).
                let mut w = p_vec.clone();
                solve_lower_triangular_in_place(
                    l_buf,
                    MatMut::from_column_major_slice_mut(&mut w, n, 1),
                    Par::Seq,
                );
                let w_norm = l2_norm(&w);

                // Newton step for lambda (formula 4.44 p.87 from Nocedal & Wright).
                let delta_lambda =
                    (p_norm / w_norm) * (p_norm / w_norm) * (p_norm - tr_radius) / tr_radius;
                let lambda_new = lambda_current + delta_lambda;

                if p_norm < tr_radius {
                    // Inside boundary: check the hard case.
                    // Extract lower triangle of L into a flat buffer for the
                    // singular value estimation.
                    let mut l_flat = vec![0.0; n * n];
                    for j in 0..n {
                        for i in j..n {
                            l_flat[i + j * n] = l_buf[(i, j)];
                        }
                    }
                    let (s_min, z_min) = estimate_smallest_singular_value(&l_flat, n);

                    // Boundary intersections along z_min from p.
                    let (ta, tb) = boundary_intersections(&p_vec, &z_min, tr_radius);
                    let step_len = if ta.abs() < tb.abs() { ta } else { tb };

                    // Quadratic term pᵀ(H + lambda*I)p.
                    let mut quadratic_term = 0.0;
                    for i in 0..n {
                        for j in 0..n {
                            let mut hij = hd.h[i + j * n];
                            if i == j {
                                hij += lambda_current;
                            }
                            quadratic_term += p_vec[i] * hij * p_vec[j];
                        }
                    }

                    let relative_error = (step_len * step_len * s_min * s_min)
                        / (quadratic_term + lambda_current * tr_radius * tr_radius);
                    if relative_error <= K_HARD {
                        // Hard case convergence: augment p with step_len * z_min.
                        for i in 0..n {
                            p_vec[i] += step_len * z_min[i];
                        }
                        p = p_vec;
                        break;
                    }

                    // Update uncertainty bounds.
                    lambda_ub = lambda_current;
                    lambda_lb = lambda_lb.max(lambda_current - s_min * s_min);

                    // Try factorizing at lambda_new.
                    for j in 0..n {
                        for i in 0..n {
                            let mut v = hd.h[i + j * n];
                            if i == j {
                                v += lambda_new;
                            }
                            self.chol_buf[(i, j)] = v;
                        }
                    }
                    let stack = MemStack::new(&mut self.mem);
                    let result = cholesky_in_place(
                        self.chol_buf.as_mut(),
                        Default::default(),
                        Par::Seq,
                        stack,
                        Default::default(),
                    );
                    if result.is_ok() {
                        lambda_current = lambda_new;
                        already_factorized = true;
                        factorized = true;
                        info = 0;
                    } else {
                        lambda_lb = lambda_lb.max(lambda_new);
                        lambda_current = (lambda_lb * lambda_ub)
                            .sqrt()
                            .max(lambda_lb + UPDATE_COEFF * (lambda_ub - lambda_lb));
                        factorized = false;
                    }
                } else {
                    // Outside boundary.
                    let relative_error = (p_norm - tr_radius).abs() / tr_radius;
                    if relative_error <= K_EASY {
                        p = p_vec;
                        break;
                    }
                    lambda_lb = lambda_current;
                    lambda_current = lambda_new;
                    factorized = false;
                }
            } else if factorized && jac_mag <= hd.close_to_zero {
                // Gradient very close to zero.
                if lambda_current == 0.0 {
                    p = vec![0.0; n];
                    hits_boundary = false;
                    break;
                }
                let l_buf = self.chol_buf.as_ref();
                let mut l_flat = vec![0.0; n * n];
                for j in 0..n {
                    for i in j..n {
                        l_flat[i + j * n] = l_buf[(i, j)];
                    }
                }
                let (s_min, z_min) = estimate_smallest_singular_value(&l_flat, n);
                let step_len = tr_radius;

                if step_len * step_len * s_min * s_min
                    <= K_HARD * lambda_current * tr_radius * tr_radius
                {
                    p = z_min.iter().map(|z| step_len * z).collect();
                    break;
                }

                lambda_ub = lambda_current;
                lambda_lb = lambda_lb.max(lambda_current - s_min * s_min);
                lambda_current = (lambda_lb * lambda_ub)
                    .sqrt()
                    .max(lambda_lb + UPDATE_COEFF * (lambda_ub - lambda_lb));
                factorized = false;
            } else {
                // Unsuccessful factorization.
                // info is 1-based (LAPACK convention); k0 = info - 1 is 0-based.
                let k0 = info - 1;
                // Build flat buffers for singular_leading_submatrix.
                let mut l_flat = vec![0.0; n * n];
                {
                    let l_buf = self.chol_buf.as_ref();
                    for j in 0..n {
                        for i in j..n {
                            l_flat[i + j * n] = l_buf[(i, j)];
                        }
                    }
                }
                // H + lambda_current*I as a flat buffer.
                let mut a_flat = vec![0.0; n * n];
                for j in 0..n {
                    for i in 0..n {
                        let mut v = hd.h[i + j * n];
                        if i == j {
                            v += lambda_current;
                        }
                        a_flat[i + j * n] = v;
                    }
                }
                let (delta, v) = singular_leading_submatrix(&a_flat, &l_flat, n, k0);
                let v_norm = l2_norm(&v);

                lambda_lb = lambda_lb.max(lambda_current + delta / (v_norm * v_norm));
                lambda_current = (lambda_lb * lambda_ub)
                    .sqrt()
                    .max(lambda_lb + UPDATE_COEFF * (lambda_ub - lambda_lb));
                factorized = false;
            }
        }

        self.lambda_lb = Some(lambda_lb);
        self.previous_tr_radius = tr_radius;
        self.p = p;
        self.hits_boundary = hits_boundary;

        // Compute the model prediction m(p) = f + gᵀp + ½pᵀ(H·p).
        let hd = match &self.hd {
            Some(hd) => hd,
            None => {
                self.terminated = Some(Termination::NonFiniteValue);
                return;
            }
        };
        // H·p through colmat, then the two dot products (as in dogleg).
        let hp = MatRef::from_column_major_slice(&hd.h, n, n)
            * MatRef::from_column_major_slice(&self.p, n, 1);
        let hp = hp.col(0);
        let gp = dot(&self.g, &self.p);
        let php: f64 = (0..n).map(|i| self.p[i] * hp[i]).sum();
        self.predicted_value = self.f + gp + 0.5 * php;
        if !self.predicted_value.is_finite() {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        for i in 0..n {
            self.x_trial[i] = self.x[i] + self.p[i];
        }
        self.phase = Phase::EvaluateTrial;
    }
}

/// Solves `‖p + t·d‖₂ == trust_radius` for `t`, returning `(ta, tb)`
/// sorted from low to high. Same numerically stable form as SciPy's
/// `get_boundaries_intersections` (Matrix Computations p. 97).
fn boundary_intersections(p: &[f64], d: &[f64], trust_radius: f64) -> (f64, f64) {
    let a = dot(d, d);
    let b = 2.0 * dot(p, d);
    let c = dot(p, p) - trust_radius * trust_radius;
    let sqrt_discriminant = (b * b - 4.0 * a * c).sqrt();
    let aux = b + sqrt_discriminant.copysign(b);
    let ta = -aux / (2.0 * a);
    let tb = -2.0 * c / aux;
    if ta <= tb {
        (ta, tb)
    } else {
        (tb, ta)
    }
}

/// Inner product of two slices.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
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
    let mut state = TrustExactState::new(cfg, x0);
    let mut grad = vec![0.0; n];
    let mut hess_buf = vec![0.0; n * n];
    let termination = loop {
        match state.ask() {
            TrustExactStep::Evaluate { x } => {
                let value = f(x, &mut grad);
                state.tell(cfg, value, &grad);
            }
            TrustExactStep::Hessian { x } => {
                hess(x, &mut hess_buf);
                state.tell_hessian(cfg, &hess_buf);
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
