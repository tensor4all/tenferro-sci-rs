//! The rectangular linear sum assignment problem, SciPy's `linear_sum_assignment`.
//!
//! Given an `nrows × ncols` cost matrix `C`, [`linear_sum_assignment`] assigns each row to a distinct column (or, when
//! there are more rows than columns, each column to a distinct row) so that the sum of the assigned costs is minimal, or
//! maximal with `maximize = true`. `min(nrows, ncols)` pairs are returned, with the row indices ascending.
//!
//! The cost matrix is a column-major buffer, as everywhere in this crate: `cost[j * nrows + i]` is the cost of assigning
//! row `i` to column `j`. A `+inf` entry (a `-inf` entry under `maximize = true`) forbids that assignment.
//!
//! Ported from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/rectangular_lsap/rectangular_lsap.cpp` (PM Larsen; the shortest augmenting path algorithm of
//! D. F. Crouse, "On implementing 2D rectangular assignment algorithms", IEEE Transactions on Aerospace and Electronic
//! Systems 52(4):1679–1696, 2016, pp. 1685–1686) and its wrapper `scipy/optimize/_lsap.c`. The arithmetic, the order of
//! the dual updates and the tie-breaking follow the C++ code, so the assignment equals SciPy's, ties included. The
//! file's BSD-3-Clause notice is in `LICENSE-NOTICE-rectangular-lsap`.
//!
//! Differences from SciPy:
//!
//! - The cost type is `f64` only. SciPy converts every input to `float64` as well; integer costs are converted by the
//!   caller.
//! - Errors are values of [`Error`]. SciPy's `ValueError("expected a matrix (2-D array), ...")` becomes
//!   [`Error::ShapeMismatch`] (a buffer whose length is not `nrows * ncols`), `"matrix contains invalid numeric
//!   entries"` becomes [`Error::InvalidEntry`], which names an offending entry, and `"cost matrix is infeasible"`
//!   becomes [`Error::Infeasible`].

/// The optimal assignment: row `row_ind[k]` is assigned to column `col_ind[k]`.
///
/// Both vectors have `min(nrows, ncols)` entries, and `row_ind` is ascending. For `nrows <= ncols` it is
/// `0..nrows`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linear_sum_assignment::linear_sum_assignment;
///
/// // [[4, 1, 3], [2, 0, 5], [3, 2, 2]] in column-major order
/// let cost = [4.0, 2.0, 3.0, 1.0, 0.0, 2.0, 3.0, 5.0, 2.0];
/// let assignment = linear_sum_assignment(&cost, 3, 3, false).unwrap();
/// assert_eq!(assignment.row_ind, [0, 1, 2]);
/// assert_eq!(assignment.col_ind, [1, 0, 2]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assignment {
    /// Row indices, ascending.
    pub row_ind: Vec<usize>,
    /// The column assigned to the row at the same position of `row_ind`.
    pub col_ind: Vec<usize>,
}

/// Why [`linear_sum_assignment`] found no assignment.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linear_sum_assignment::{linear_sum_assignment, Error};
///
/// // Every assignment of row 0 is forbidden.
/// let cost = [f64::INFINITY, 1.0, f64::INFINITY, 1.0];
/// assert_eq!(linear_sum_assignment(&cost, 2, 2, false), Err(Error::Infeasible));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The cost buffer does not hold `nrows * ncols` entries (or that product overflows `usize`).
    #[error(
        "cost buffer has {len} entries, but a {nrows} x {ncols} matrix needs nrows * ncols; pass the matrix in column-major order with its shape"
    )]
    ShapeMismatch {
        /// The number of rows passed.
        nrows: usize,
        /// The number of columns passed.
        ncols: usize,
        /// The length of the cost buffer.
        len: usize,
    },
    /// An entry is NaN, or `-inf` when minimizing, or `+inf` when maximizing. The first such entry in column-major
    /// order is named.
    #[error(
        "cost[{row}, {col}] is NaN, or -inf when minimizing (+inf when maximizing); use a finite cost, or +inf (-inf when maximizing) to forbid the assignment"
    )]
    InvalidEntry {
        /// Row of the entry.
        row: usize,
        /// Column of the entry.
        col: usize,
    },
    /// No assignment of `min(nrows, ncols)` pairs avoids every forbidden entry.
    #[error(
        "cost matrix is infeasible: every complete assignment uses a forbidden (infinite) entry"
    )]
    Infeasible,
}

/// Solves the linear sum assignment problem for the `nrows × ncols` column-major `cost` matrix, minimizing the total
/// cost, or maximizing it with `maximize = true` (SciPy's `linear_sum_assignment(cost_matrix, maximize)`).
///
/// An empty matrix (`nrows == 0` or `ncols == 0`) returns an empty assignment, as in SciPy.
///
/// # Errors
///
/// - [`Error::ShapeMismatch`] if `cost.len() != nrows * ncols`.
/// - [`Error::InvalidEntry`] if an entry is NaN, or `-inf` with `maximize = false`, or `+inf` with `maximize = true`.
/// - [`Error::Infeasible`] if every complete assignment uses a forbidden entry.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linear_sum_assignment::linear_sum_assignment;
///
/// // Three workers (rows), two jobs (columns): one worker stays unassigned.
/// // [[1, 9], [4, 2], [3, 3]] in column-major order
/// let cost = [1.0, 4.0, 3.0, 9.0, 2.0, 3.0];
/// let assignment = linear_sum_assignment(&cost, 3, 2, false).unwrap();
/// assert_eq!(assignment.row_ind, [0, 1]);
/// assert_eq!(assignment.col_ind, [0, 1]);
///
/// let best = linear_sum_assignment(&cost, 3, 2, true).unwrap();
/// assert_eq!((best.row_ind, best.col_ind), (vec![0, 1], vec![1, 0]));
/// ```
pub fn linear_sum_assignment(
    cost: &[f64],
    nrows: usize,
    ncols: usize,
    maximize: bool,
) -> Result<Assignment, Error> {
    let _ = (cost, nrows, ncols, maximize);
    todo!("#88: port rectangular_lsap.cpp")
}
