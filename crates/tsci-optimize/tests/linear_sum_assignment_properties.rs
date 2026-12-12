//! `linear_sum_assignment` against an independent oracle and its error contract.
//!
//! The oracle enumerates every injective assignment of the smaller side for matrices up to 6 x 6 with small integer
//! costs (some forbidden by an infinite entry). Integer-valued sums are exact in binary64, so the optimal total is
//! compared exactly. The matrices come from a fixed linear congruential generator, so the test is reproducible without
//! a random-number dependency.

use tsci_optimize::linear_sum_assignment::{linear_sum_assignment, Assignment, Error};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Column-major `nrows x ncols` matrix with integer costs in `[-20, 20]`; `forbidden_percent` of the entries are
/// forbidden (`+inf`, or `-inf` for maximization).
fn random_matrix(
    rng: &mut Lcg,
    nrows: usize,
    ncols: usize,
    forbidden_percent: u64,
    maximize: bool,
) -> Vec<f64> {
    (0..nrows * ncols)
        .map(|_| {
            if rng.below(100) < forbidden_percent {
                if maximize {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else {
                rng.below(41) as f64 - 20.0
            }
        })
        .collect()
}

/// The best total over all injective assignments of the smaller side, or `None` if every one uses a forbidden entry.
fn brute_force(cost: &[f64], nrows: usize, ncols: usize, maximize: bool) -> Option<f64> {
    struct Search<'a> {
        cost: &'a [f64],
        nrows: usize,
        ncols: usize,
        maximize: bool,
        used: Vec<bool>,
        best: Option<f64>,
    }
    impl Search<'_> {
        /// Entry for index `s` of the smaller side and `l` of the larger side.
        fn entry(&self, s: usize, l: usize) -> f64 {
            let (i, j) = if self.nrows <= self.ncols {
                (s, l)
            } else {
                (l, s)
            };
            self.cost[j * self.nrows + i]
        }

        fn recurse(&mut self, s: usize, total: f64) {
            if s == self.nrows.min(self.ncols) {
                let better =
                    self.best
                        .is_none_or(|b| if self.maximize { total > b } else { total < b });
                if better {
                    self.best = Some(total);
                }
                return;
            }
            for l in 0..self.nrows.max(self.ncols) {
                let value = self.entry(s, l);
                if self.used[l] || value.is_infinite() {
                    continue;
                }
                self.used[l] = true;
                self.recurse(s + 1, total + value);
                self.used[l] = false;
            }
        }
    }
    let mut search = Search {
        cost,
        nrows,
        ncols,
        maximize,
        used: vec![false; nrows.max(ncols)],
        best: None,
    };
    search.recurse(0, 0.0);
    search.best
}

fn check_valid(assignment: &Assignment, nrows: usize, ncols: usize) {
    let k = nrows.min(ncols);
    assert_eq!(assignment.row_ind.len(), k);
    assert_eq!(assignment.col_ind.len(), k);
    assert!(
        assignment.row_ind.windows(2).all(|w| w[0] < w[1]),
        "rows ascending and distinct"
    );
    if nrows <= ncols {
        assert_eq!(assignment.row_ind, (0..nrows).collect::<Vec<_>>());
    }
    let mut cols = assignment.col_ind.clone();
    cols.sort_unstable();
    cols.dedup();
    assert_eq!(cols.len(), k, "columns distinct");
    assert!(assignment.row_ind.iter().all(|&i| i < nrows));
    assert!(assignment.col_ind.iter().all(|&j| j < ncols));
}

#[test]
fn optimal_total_matches_exhaustive_search() {
    let mut rng = Lcg(0x5eed_0088);
    let mut feasible = 0;
    let mut infeasible = 0;
    for nrows in 1..=6 {
        for ncols in 1..=6 {
            for maximize in [false, true] {
                for forbidden_percent in [0, 30, 60] {
                    for _ in 0..4 {
                        let cost =
                            random_matrix(&mut rng, nrows, ncols, forbidden_percent, maximize);
                        let want = brute_force(&cost, nrows, ncols, maximize);
                        let got = linear_sum_assignment(&cost, nrows, ncols, maximize);
                        match (want, got) {
                            (Some(want), Ok(assignment)) => {
                                check_valid(&assignment, nrows, ncols);
                                let total: f64 = assignment
                                    .row_ind
                                    .iter()
                                    .zip(&assignment.col_ind)
                                    .map(|(&i, &j)| cost[j * nrows + i])
                                    .sum();
                                assert_eq!(total, want, "{nrows}x{ncols} maximize={maximize}: {cost:?}");
                                feasible += 1;
                            }
                            (None, Err(Error::Infeasible)) => infeasible += 1,
                            (want, got) => panic!(
                                "{nrows}x{ncols} maximize={maximize}: oracle {want:?}, solver {got:?} for {cost:?}"
                            ),
                        }
                    }
                }
            }
        }
    }
    // Both outcomes are exercised.
    assert!(
        feasible > 500 && infeasible > 50,
        "feasible {feasible}, infeasible {infeasible}"
    );
}

#[test]
fn empty_matrices_return_empty_assignments() {
    for (nrows, ncols) in [(0, 0), (2, 0), (0, 3)] {
        for maximize in [false, true] {
            assert_eq!(
                linear_sum_assignment(&[], nrows, ncols, maximize),
                Ok(Assignment {
                    row_ind: vec![],
                    col_ind: vec![],
                })
            );
        }
    }
}

#[test]
fn shape_mismatch_is_an_error() {
    assert_eq!(
        linear_sum_assignment(&[1.0, 2.0, 3.0], 2, 2, false),
        Err(Error::ShapeMismatch {
            nrows: 2,
            ncols: 2,
            len: 3
        })
    );
    // An empty matrix still needs an empty buffer.
    assert_eq!(
        linear_sum_assignment(&[1.0], 0, 3, false),
        Err(Error::ShapeMismatch {
            nrows: 0,
            ncols: 3,
            len: 1
        })
    );
    // nrows * ncols overflows usize.
    assert_eq!(
        linear_sum_assignment(&[1.0], usize::MAX, 2, false),
        Err(Error::ShapeMismatch {
            nrows: usize::MAX,
            ncols: 2,
            len: 1
        })
    );
}

#[test]
fn invalid_entries_depend_on_the_direction() {
    // Column-major 2 x 2: cost[1, 0] is the entry at index 1.
    let nan = [1.0, f64::NAN, 2.0, 3.0];
    for maximize in [false, true] {
        assert_eq!(
            linear_sum_assignment(&nan, 2, 2, maximize),
            Err(Error::InvalidEntry { row: 1, col: 0 })
        );
    }
    // -inf is invalid when minimizing and a forbidden entry when maximizing; +inf the other way round.
    let neg = [1.0, 2.0, f64::NEG_INFINITY, 3.0];
    assert_eq!(
        linear_sum_assignment(&neg, 2, 2, false),
        Err(Error::InvalidEntry { row: 0, col: 1 })
    );
    assert_eq!(
        linear_sum_assignment(&neg, 2, 2, true),
        Ok(Assignment {
            row_ind: vec![0, 1],
            col_ind: vec![0, 1]
        })
    );
    let pos = [1.0, 2.0, f64::INFINITY, 3.0];
    assert_eq!(
        linear_sum_assignment(&pos, 2, 2, true),
        Err(Error::InvalidEntry { row: 0, col: 1 })
    );
    assert_eq!(
        linear_sum_assignment(&pos, 2, 2, false),
        Ok(Assignment {
            row_ind: vec![0, 1],
            col_ind: vec![0, 1]
        })
    );
    // The first invalid entry in column-major order is named, also for a tall matrix (which SciPy transposes).
    let tall = [0.0, 1.0, 2.0, 3.0, f64::NAN, f64::NAN];
    assert_eq!(
        linear_sum_assignment(&tall, 3, 2, false),
        Err(Error::InvalidEntry { row: 1, col: 1 })
    );
}

#[test]
fn errors_display_a_remedy() {
    let message = Error::InvalidEntry { row: 1, col: 2 }.to_string();
    assert!(
        message.contains("cost[1, 2]") && message.contains("forbid"),
        "{message}"
    );
    let message = Error::ShapeMismatch {
        nrows: 2,
        ncols: 3,
        len: 5,
    }
    .to_string();
    assert!(message.contains("column-major"), "{message}");
}
