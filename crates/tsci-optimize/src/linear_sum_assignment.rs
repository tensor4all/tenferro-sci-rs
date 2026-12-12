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
    if nrows.checked_mul(ncols) != Some(cost.len()) {
        return Err(Error::ShapeMismatch {
            nrows,
            ncols,
            len: cost.len(),
        });
    }
    // `solve`: trivial inputs first, as SciPy returns them before any validity test.
    if nrows == 0 || ncols == 0 {
        return Ok(Assignment {
            row_ind: Vec::new(),
            col_ind: Vec::new(),
        });
    }
    // SciPy tests the (transposed, negated) matrix for NaN and -inf; on the caller's entries that is NaN and the
    // infinity of the wrong sign for the direction. The first one in column-major order is named.
    let forbidden_sign = if maximize {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    if let Some(index) = cost
        .iter()
        .position(|&value| value.is_nan() || value == forbidden_sign)
    {
        return Err(Error::InvalidEntry {
            row: index % nrows,
            col: index / nrows,
        });
    }

    // SciPy works on a row-major `nr x nc` matrix with `nr <= nc`, transposing a tall matrix. The caller's column-major
    // buffer is the row-major transpose, so a tall matrix is used as it is, and a wide one is reordered.
    let transpose = ncols < nrows;
    let (nr, nc) = if transpose {
        (ncols, nrows)
    } else {
        (nrows, ncols)
    };
    let sign = if maximize { -1.0 } else { 1.0 };
    let mut work = vec![0.0; nr * nc];
    if transpose {
        for (w, &c) in work.iter_mut().zip(cost) {
            *w = sign * c;
        }
    } else {
        for i in 0..nr {
            for j in 0..nc {
                work[i * nc + j] = sign * cost[j * nrows + i];
            }
        }
    }

    let col4row = solve(&work, nr, nc).ok_or(Error::Infeasible)?;
    if transpose {
        // `argsort_iter(col4row)`: the internal rows are the caller's columns, and `col4row` (distinct values) holds the
        // caller's rows.
        let mut order: Vec<usize> = (0..nr).collect();
        order.sort_unstable_by_key(|&v| col4row[v]);
        Ok(Assignment {
            row_ind: order.iter().map(|&v| col4row[v]).collect(),
            col_ind: order,
        })
    } else {
        Ok(Assignment {
            row_ind: (0..nr).collect(),
            col_ind: col4row,
        })
    }
}

/// No row or column yet (SciPy's `-1`).
const NONE: usize = usize::MAX;

/// The main loop of SciPy's `solve` on the row-major `nr x nc` matrix `cost` (`nr <= nc`, no NaN, no `-inf`): one
/// shortest augmenting path per row, then the dual update and the augmentation. Returns the column of each row, or
/// `None` if a row has no finite path (`RECTANGULAR_LSAP_INFEASIBLE`).
fn solve(cost: &[f64], nr: usize, nc: usize) -> Option<Vec<usize>> {
    let mut u = vec![0.0; nr];
    let mut v = vec![0.0; nc];
    let mut shortest_path_costs = vec![0.0; nc];
    let mut path = vec![NONE; nc];
    let mut col4row = vec![NONE; nr];
    let mut row4col = vec![NONE; nc];
    let mut sr = vec![false; nr];
    let mut sc = vec![false; nc];
    let mut remaining = vec![0usize; nc];

    for cur_row in 0..nr {
        let (sink, min_val) = augmenting_path(
            nc,
            cost,
            &u,
            &v,
            &mut path,
            &row4col,
            &mut shortest_path_costs,
            cur_row,
            &mut sr,
            &mut sc,
            &mut remaining,
        )?;

        // Update the dual variables.
        u[cur_row] += min_val;
        for i in 0..nr {
            if sr[i] && i != cur_row {
                u[i] += min_val - shortest_path_costs[col4row[i]];
            }
        }
        for j in 0..nc {
            if sc[j] {
                v[j] -= min_val - shortest_path_costs[j];
            }
        }

        // Augment the previous solution.
        let mut j = sink;
        loop {
            let i = path[j];
            row4col[j] = i;
            std::mem::swap(&mut col4row[i], &mut j);
            if i == cur_row {
                break;
            }
        }
    }
    Some(col4row)
}

/// SciPy's `augmenting_path`: Dijkstra-like search from row `i` over the reduced costs `cost - u - v`. Returns the sink
/// column and the path's length, or `None` if no finite path exists.
#[allow(clippy::too_many_arguments)] // the state of SciPy's `augmenting_path`, kept as its signature for the port
fn augmenting_path(
    nc: usize,
    cost: &[f64],
    u: &[f64],
    v: &[f64],
    path: &mut [usize],
    row4col: &[usize],
    shortest_path_costs: &mut [f64],
    mut i: usize,
    sr: &mut [bool],
    sc: &mut [bool],
    remaining: &mut [usize],
) -> Option<(usize, f64)> {
    let mut min_val = 0.0;

    // Crouse's pseudocode uses set complements; SciPy keeps the remaining columns in a vector, filled in reverse order
    // so that a constant cost matrix gives the identity (scipy/scipy#11602).
    let mut num_remaining = nc;
    for (it, slot) in remaining.iter_mut().enumerate() {
        *slot = nc - it - 1;
    }
    sr.fill(false);
    sc.fill(false);
    shortest_path_costs.fill(f64::INFINITY);

    let mut sink = NONE;
    while sink == NONE {
        let mut index = NONE;
        let mut lowest = f64::INFINITY;
        sr[i] = true;

        for (it, &j) in remaining[..num_remaining].iter().enumerate() {
            let r = min_val + cost[i * nc + j] - u[i] - v[j];
            if r < shortest_path_costs[j] {
                path[j] = i;
                shortest_path_costs[j] = r;
            }
            // Among equal minima, prefer a column that is a new sink.
            if shortest_path_costs[j] < lowest
                || (shortest_path_costs[j] == lowest && row4col[j] == NONE)
            {
                lowest = shortest_path_costs[j];
                index = it;
            }
        }

        min_val = lowest;
        if min_val == f64::INFINITY {
            return None;
        }

        let j = remaining[index];
        if row4col[j] == NONE {
            sink = j;
        } else {
            i = row4col[j];
        }
        sc[j] = true;
        num_remaining -= 1;
        remaining[index] = remaining[num_remaining];
    }
    Some((sink, min_val))
}
