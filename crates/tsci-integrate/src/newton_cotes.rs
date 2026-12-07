//! `newton_cotes`: weights and error coefficient of Newton-Cotes rules.
//!
//! Ports `newton_cotes` and its table `_builtincoeffs` from SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/integrate/_quadrature.py`.
//! SciPy forms the inverse of the moment matrix and refines it by two Newton-Schulz steps; here the
//! moment system is solved with colmat's pivoted LU and two steps of iterative refinement, the
//! same quantity computed without the explicit inverse.

use crate::QuadratureError;
use colmat::linalg::solvers::Solve;
use colmat::{Mat, Par};

/// Sample positions of a Newton-Cotes rule.
///
/// ```
/// use tsci_integrate::{newton_cotes, NewtonCotesNodes};
///
/// let by_order = newton_cotes(NewtonCotesNodes::Order(3), false).unwrap();
/// let by_positions = newton_cotes(NewtonCotesNodes::Positions(&[0.0, 1.0, 2.0, 3.0]), false).unwrap();
/// assert_eq!(by_order, by_positions);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NewtonCotesNodes<'a> {
    /// Equally spaced samples `0, 1, ..., N` (SciPy's integer `rn = N`).
    Order(usize),
    /// Explicit sample positions: the first is `0`, the last is `N`, and `N + 1` is their number.
    Positions(&'a [f64]),
}

/// Weights and error coefficient of a Newton-Cotes rule.
///
/// `integral = dx * sum(weights[i] * f(x_i)) + error_coefficient * dx^(p + 1) * f^(p)(xi)` with
/// `dx = (x_N - x_0) / N`.
///
/// ```
/// use tsci_integrate::{newton_cotes, NewtonCotesNodes};
///
/// let rule = newton_cotes(NewtonCotesNodes::Order(4), false).unwrap();
/// assert_eq!(rule.weights.len(), 5);
/// assert!((rule.weights.iter().sum::<f64>() - 4.0).abs() < 1e-14); // the weights sum to N
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct NewtonCotes {
    /// Weights `a_i` for the `N + 1` samples.
    pub weights: Vec<f64>,
    /// Error coefficient `B_N`.
    pub error_coefficient: f64,
}

/// SciPy's `_builtincoeffs`: `(num_a, den_a, int_a, num_B, den_B)` for `N = 1..=14`.
const BUILTIN: [(i64, i64, &[i64], i64, i64); 14] = [
    (1, 2, &[1, 1], -1, 12),
    (1, 3, &[1, 4, 1], -1, 90),
    (3, 8, &[1, 3, 3, 1], -3, 80),
    (2, 45, &[7, 32, 12, 32, 7], -8, 945),
    (5, 288, &[19, 75, 50, 50, 75, 19], -275, 12096),
    (1, 140, &[41, 216, 27, 272, 27, 216, 41], -9, 1400),
    (
        7,
        17280,
        &[751, 3577, 1323, 2989, 2989, 1323, 3577, 751],
        -8183,
        518400,
    ),
    (
        4,
        14175,
        &[989, 5888, -928, 10496, -4540, 10496, -928, 5888, 989],
        -2368,
        467775,
    ),
    (
        9,
        89600,
        &[
            2857, 15741, 1080, 19344, 5778, 5778, 19344, 1080, 15741, 2857,
        ],
        -4671,
        394240,
    ),
    (
        5,
        299376,
        &[
            16067, 106300, -48525, 272400, -260550, 427368, -260550, 272400, -48525, 106300, 16067,
        ],
        -673175,
        163459296,
    ),
    (
        11,
        87091200,
        &[
            2171465, 13486539, -3237113, 25226685, -9595542, 15493566, 15493566, -9595542,
            25226685, -3237113, 13486539, 2171465,
        ],
        -2224234463,
        237758976000,
    ),
    (
        1,
        5255250,
        &[
            1364651, 9903168, -7587864, 35725120, -51491295, 87516288, -87797136, 87516288,
            -51491295, 35725120, -7587864, 9903168, 1364651,
        ],
        -3012,
        875875,
    ),
    (
        13,
        402361344000,
        &[
            8181904909,
            56280729661,
            -31268252574,
            156074417954,
            -151659573325,
            206683437987,
            -43111992612,
            -43111992612,
            206683437987,
            -151659573325,
            156074417954,
            -31268252574,
            56280729661,
            8181904909,
        ],
        -2639651053,
        344881152000,
    ),
    (
        7,
        2501928000,
        &[
            90241897,
            710986864,
            -770720657,
            3501442784,
            -6625093363,
            12630121616,
            -16802270373,
            19534438464,
            -16802270373,
            12630121616,
            -6625093363,
            3501442784,
            -770720657,
            710986864,
            90241897,
        ],
        -3740727473,
        1275983280000,
    ),
];

fn singular(lu: &colmat::linalg::solvers::PartialPivLu<f64>) -> bool {
    let u = lu.U();
    (0..u.nrows()).any(|i| !u[(i, i)].is_finite() || u[(i, i)] == 0.0)
}

/// Weights and error coefficient of the Newton-Cotes rule with the given sample positions, as
/// `scipy.integrate.newton_cotes(rn, equal)`.
///
/// `equal = true` forces equally spaced positions (SciPy's `equal=1`). Orders `1..=14` with equally
/// spaced samples use SciPy's tabulated rational coefficients; every other rule solves the moment
/// equations of the Gauss-Legendre normalization (`t_i = 2 i / N - 1`) with colmat.
///
/// # Errors
///
/// * [`QuadratureError::InvalidNewtonCotesOrder`] for order 0;
/// * [`QuadratureError::InvalidPositions`] if the positions do not start at 0 and end at `N`;
/// * [`QuadratureError::SingularMoments`] for repeated positions.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{newton_cotes, NewtonCotesNodes};
///
/// // Simpson's rule: weights 1/3, 4/3, 1/3.
/// let rule = newton_cotes(NewtonCotesNodes::Order(2), false).unwrap();
/// assert!((rule.weights[1] - 4.0 / 3.0).abs() < 1e-15);
/// assert!((rule.error_coefficient + 1.0 / 90.0).abs() < 1e-15);
/// ```
pub fn newton_cotes(
    nodes: NewtonCotesNodes<'_>,
    equal: bool,
) -> Result<NewtonCotes, QuadratureError> {
    let (n, positions, equal) = match nodes {
        NewtonCotesNodes::Order(n) => (n, None, true),
        NewtonCotesNodes::Positions(rn) => {
            if rn.is_empty() {
                return Err(QuadratureError::InvalidPositions);
            }
            let diffs_one = rn.windows(2).all(|w| w[1] - w[0] == 1.0);
            (rn.len() - 1, Some(rn), equal || diffs_one)
        }
    };
    if n == 0 {
        return Err(QuadratureError::InvalidNewtonCotesOrder);
    }
    if equal && n <= BUILTIN.len() {
        let (na, da, vi, nb, db) = BUILTIN[n - 1];
        let weights = vi
            .iter()
            .map(|&v| (na as f64 * v as f64) / da as f64)
            .collect();
        return Ok(NewtonCotes {
            weights,
            error_coefficient: nb as f64 / db as f64,
        });
    }
    // `equal` replaces the given positions by 0..=N.
    let rn: Vec<f64> = match positions {
        Some(rn) if !equal => rn.to_vec(),
        _ => (0..=n).map(|i| i as f64).collect(),
    };
    if rn[0] != 0.0 || rn[n] != n as f64 {
        return Err(QuadratureError::InvalidPositions);
    }
    let nf = n as f64;
    let y: Vec<f64> = rn.iter().map(|&r| r / nf).collect();
    let t: Vec<f64> = y.iter().map(|&yi| 2.0 * yi - 1.0).collect();
    // Moment matrix C[k, i] = t_i^k and right-hand side: the moments of [-1, 1].
    let c = Mat::from_fn(n + 1, n + 1, |k, i| t[i].powi(k as i32));
    let rhs = Mat::from_fn(n + 1, 1, |k, _| {
        if k % 2 == 0 {
            2.0 / (k as f64 + 1.0)
        } else {
            0.0
        }
    });
    let lu = c.partial_piv_lu(Par::Seq);
    if singular(&lu) {
        return Err(QuadratureError::SingularMoments);
    }
    let mut sol = rhs.clone();
    lu.solve_in_place(sol.as_mut(), Par::Seq);
    // Iterative refinement (SciPy refines its inverse twice).
    for _ in 0..2 {
        let mut correction = &rhs - &(&c * &sol);
        lu.solve_in_place(correction.as_mut(), Par::Seq);
        sol = &sol + &correction;
    }
    let weights: Vec<f64> = (0..=n).map(|i| sol[(i, 0)] * (nf / 2.0)).collect();
    let (mut bn, power) = if n % 2 == 0 && equal {
        (nf / (nf + 3.0), n + 2)
    } else {
        (nf / (nf + 2.0), n + 1)
    };
    let ypow = Mat::from_fn(n + 1, 1, |i, _| y[i].powi(power as i32));
    let w = Mat::from_fn(n + 1, 1, |i, _| weights[i]);
    bn -= (ypow.transpose() * &w)[(0, 0)];
    // fac = N^power / power!
    let fac = (1..=power).fold(1.0, |acc, k| acc * (nf / k as f64));
    Ok(NewtonCotes {
        weights,
        error_coefficient: bn * fac,
    })
}
