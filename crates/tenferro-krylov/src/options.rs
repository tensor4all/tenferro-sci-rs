//! Options of the traced solves.

use krylov::{Cg, Gmres, Lanczos};

/// KrylovKit.jl's defaults, which krylov leaves to its caller.
const KRYLOVDIM: usize = 30;
const MAXITER: usize = 100;
const TOL: f64 = 1e-12;

/// What a traced solve does when it has not reached its tolerance after the
/// allowed iterations.
///
/// # Examples
///
/// ```
/// use tenferro_krylov::Unconverged;
///
/// assert_eq!(Unconverged::default(), Unconverged::Error);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Unconverged {
    /// The run fails with [`Error::NotConverged`](crate::Error::NotConverged).
    #[default]
    Error,
    /// The run returns the last iterate; the caller reads
    /// [`TracedSolveInfo::converged`](crate::TracedSolveInfo::converged).
    Return,
}

/// Options of [`TracedKrylovOps::eigsolve_with`](crate::TracedKrylovOps::eigsolve_with).
///
/// # Examples
///
/// ```
/// use tenferro_krylov::{EigsolveOptions, Lanczos, Unconverged};
///
/// let options = EigsolveOptions::default();
/// assert_eq!(options.algorithm, Lanczos::new(30, 100, 1e-12));
///
/// let options = EigsolveOptions::default()
///     .algorithm(Lanczos::new(20, 50, 1e-9))
///     .unconverged(Unconverged::Return);
/// assert_eq!(options.algorithm.get_krylovdim(), 20);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EigsolveOptions {
    /// Krylov dimension, number of restarts, absolute residual tolerance and
    /// orthogonalization. The default is `Lanczos::new(30, 100, 1e-12)`. The
    /// Krylov dimension is lowered to the number of elements of `x` when that
    /// is smaller.
    pub algorithm: Lanczos,
    /// What to do without convergence.
    pub unconverged: Unconverged,
}

impl Default for EigsolveOptions {
    fn default() -> Self {
        Self {
            algorithm: Lanczos::new(KRYLOVDIM, MAXITER, TOL),
            unconverged: Unconverged::default(),
        }
    }
}

impl EigsolveOptions {
    /// Sets the algorithm settings.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{EigsolveOptions, Lanczos};
    ///
    /// let options = EigsolveOptions::default().algorithm(Lanczos::new(10, 5, 1e-8));
    /// assert_eq!(options.algorithm.get_maxiter(), 5);
    /// ```
    #[must_use]
    pub fn algorithm(mut self, algorithm: Lanczos) -> Self {
        self.algorithm = algorithm;
        self
    }

    /// Sets what to do without convergence.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{EigsolveOptions, Unconverged};
    ///
    /// let options = EigsolveOptions::default().unconverged(Unconverged::Return);
    /// assert_eq!(options.unconverged, Unconverged::Return);
    /// ```
    #[must_use]
    pub fn unconverged(mut self, unconverged: Unconverged) -> Self {
        self.unconverged = unconverged;
        self
    }
}

/// The algorithm of a traced linear solve.
///
/// # Examples
///
/// ```
/// use tenferro_krylov::{Cg, Gmres, LinearAlgorithm};
///
/// assert_eq!(LinearAlgorithm::from(Cg::new(200, 1e-10)).tol(), 1e-10);
/// assert!(matches!(Gmres::new(20, 50, 1e-10).into(), LinearAlgorithm::Gmres(_)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum LinearAlgorithm {
    /// Conjugate gradients: the operator, with its shift, must be Hermitian
    /// positive definite.
    Cg(Cg),
    /// Restarted GMRES, for a general operator. The Krylov dimension is
    /// lowered to the number of elements of `b` when that is smaller.
    Gmres(Gmres),
}

impl LinearAlgorithm {
    /// The absolute residual tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{Gmres, LinearAlgorithm};
    ///
    /// assert_eq!(LinearAlgorithm::from(Gmres::new(20, 50, 1e-9)).tol(), 1e-9);
    /// ```
    pub fn tol(&self) -> f64 {
        match self {
            Self::Cg(cg) => cg.get_tol(),
            Self::Gmres(gmres) => gmres.get_tol(),
        }
    }
}

impl From<Cg> for LinearAlgorithm {
    fn from(cg: Cg) -> Self {
        Self::Cg(cg)
    }
}

impl From<Gmres> for LinearAlgorithm {
    fn from(gmres: Gmres) -> Self {
        Self::Gmres(gmres)
    }
}

/// Options of [`TracedKrylovOps::linsolve_with`](crate::TracedKrylovOps::linsolve_with)
/// and [`TracedKrylovOps::shifted_linsolve_with`](crate::TracedKrylovOps::shifted_linsolve_with).
///
/// # Examples
///
/// ```
/// use tenferro_krylov::{Cg, Gmres, LinearAlgorithm, LinsolveOptions};
///
/// let options = LinsolveOptions::default();
/// assert_eq!(options.algorithm, LinearAlgorithm::Gmres(Gmres::new(30, 100, 1e-12)));
///
/// let options = LinsolveOptions::default().algorithm(Cg::new(500, 1e-10));
/// assert_eq!(options.algorithm.tol(), 1e-10);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LinsolveOptions {
    /// The algorithm and its settings. The default is
    /// `Gmres::new(30, 100, 1e-12)`, which needs no property of the operator.
    pub algorithm: LinearAlgorithm,
    /// What to do without convergence.
    pub unconverged: Unconverged,
}

impl Default for LinsolveOptions {
    fn default() -> Self {
        Self {
            algorithm: Gmres::new(KRYLOVDIM, MAXITER, TOL).into(),
            unconverged: Unconverged::default(),
        }
    }
}

impl LinsolveOptions {
    /// Sets the algorithm: a [`Cg`] or a [`Gmres`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{Cg, LinearAlgorithm, LinsolveOptions};
    ///
    /// let options = LinsolveOptions::default().algorithm(Cg::new(100, 1e-10));
    /// assert!(matches!(options.algorithm, LinearAlgorithm::Cg(_)));
    /// ```
    #[must_use]
    pub fn algorithm(mut self, algorithm: impl Into<LinearAlgorithm>) -> Self {
        self.algorithm = algorithm.into();
        self
    }

    /// Sets what to do without convergence.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{LinsolveOptions, Unconverged};
    ///
    /// let options = LinsolveOptions::default().unconverged(Unconverged::Return);
    /// assert_eq!(options.unconverged, Unconverged::Return);
    /// ```
    #[must_use]
    pub fn unconverged(mut self, unconverged: Unconverged) -> Self {
        self.unconverged = unconverged;
        self
    }
}
