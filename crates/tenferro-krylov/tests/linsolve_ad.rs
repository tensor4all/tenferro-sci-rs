//! Derivatives of the traced linear solves (`semantic_ad_rules`) against central finite differences
//! and exact values, forward, reverse and second order.
//!
//! Tolerances: the solves reach residuals below `TOL = 1e-13` for solutions of order one, so
//!
//! * a central difference with step `1e-4` has an error of about `1e-8` from truncation and `1e-9`
//!   from the solves: `1e-7` absolute, and `1e-6` for the difference of a gradient;
//! * `⟨x̄, J·v⟩ = ⟨Jᴴ·x̄, v⟩` compares two solves: `1e-11`.

#[path = "common/ad.rs"]
mod ad;
mod common;

use ad::{
    assert_close, dtype, entries, freeze, inner, krylov_error, moved, real_and_complex, run,
    scalars, values, zeros, Data,
};
use common::{tensor, TestScalar};
use num_complex::Complex64;
use tenferro_ad::semantic_transform::SemanticAdProgram;
use tenferro_ad::AdContext;
use tenferro_krylov::{
    Cg, Error, Gmres, KrylovOperator, LinearAlgorithm, LinsolveOptions, TracedKrylovOps,
    Unconverged,
};
use tenferro_runtime::program::FrozenProgram;
use tenferro_runtime::TraceContext;
use tenferro_tensor::{DType, Tensor};

/// `x` is an `N × COLUMNS` matrix, so that its inner product runs over two axes.
const N: usize = 4;
const COLUMNS: usize = 2;
const TOL: f64 = 1e-13;

fn ad_context() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(tenferro_krylov::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap()
}

// ---------------------------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------------------------

/// `A(θ)·x = x + C·θ·(θ·x)`: not Hermitian, quadratic in `θ`, with `C` captured.
fn general<S: TestScalar>() -> KrylovOperator {
    KrylovOperator::record(dtype::<S>(), 2, &[2], |t, x, p| {
        let c = t.from_vec_col_major(vec![N, N], scalars::<S>(&small::<S>(9)))?;
        c.matmul(&p[0].matmul(&p[0].matmul(x)?)?)?.add(x)
    })
    .unwrap()
}

/// `A(θ)·x = x + θᴴ·θ·x`, Hermitian and positive definite.
fn positive<S: TestScalar>() -> KrylovOperator {
    KrylovOperator::record(dtype::<S>(), 2, &[2], |_, x, p| {
        let adjoint = p[0].conj()?.transpose(&[1, 0])?;
        adjoint.matmul(&p[0].matmul(x)?)?.add(x)
    })
    .unwrap()
}

/// `A(θ)·x = 0`, written without `x` and `θ`.
fn zero<S: TestScalar>() -> KrylovOperator {
    KrylovOperator::record(dtype::<S>(), 2, &[2], |t, _, _| {
        t.from_vec_col_major(vec![N, COLUMNS], scalars::<S>(&zeros(N * COLUMNS)))
    })
    .unwrap()
}

#[derive(Clone, Copy)]
struct Problem {
    shifted: bool,
    algorithm: LinearAlgorithm,
    unconverged: Unconverged,
    /// Whether the output is `Σ |x|²` instead of `x`.
    loss: bool,
}

/// A shifted GMRES solve, which the tests vary.
fn gmres() -> Problem {
    Problem {
        shifted: true,
        algorithm: Gmres::new(30, 20, TOL).into(),
        unconverged: Unconverged::Error,
        loss: false,
    }
}

impl Problem {
    /// `(b, a₀, a₁, θ, captures) ↦ (output, residual norm)`, without `a₀, a₁` if not shifted.
    fn program<S: TestScalar>(self, operator: &KrylovOperator) -> FrozenProgram {
        let ranks: &[usize] = if self.shifted { &[2, 0, 0, 2] } else { &[2, 2] };
        let inputs: Vec<_> = ranks.iter().map(|&rank| (dtype::<S>(), rank)).collect();
        let options = LinsolveOptions::default()
            .algorithm(self.algorithm)
            .unconverged(self.unconverged);
        let recorded = TraceContext::record(&inputs, |t, v| {
            let (x, info) = if self.shifted {
                t.shifted_linsolve_with(operator, &[&v[3]], &v[0], &v[1], &v[2], &options)
            } else {
                t.linsolve_with(operator, &[&v[1]], &v[0], &options)
            }
            .unwrap();
            let output = if self.loss {
                x.conj()?.mul(&x)?.reduce_sum(None)?
            } else {
                x
            };
            Ok(vec![output, info.residual_norm])
        })
        .unwrap();
        freeze(recorded.subprogram())
    }

    /// A point, or a direction, in the inputs of [`program`](Self::program) for [`general`].
    fn point<S: TestScalar>(self, seed: u64) -> Vec<Data> {
        let mut point = vec![entries::<S>(N * COLUMNS, seed)];
        if self.shifted {
            point.push(vec![S::from_c(Complex64::new(0.5, 0.25)).to_c()]);
            point.push(vec![S::from_c(Complex64::new(-0.75, 0.5)).to_c()]);
        }
        point.extend([small::<S>(seed + 1), small::<S>(seed + 2)]);
        point
    }
}

/// `true` for the output of [`Problem::program`], `false` for the residual norm.
const OUTPUT: [bool; 2] = [true, false];

// ---------------------------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------------------------

/// An `N × N` matrix with entries of at most `1/2`: the operators stay well conditioned, and their
/// dependence on `θ` and the capture is not negligible.
fn small<S: TestScalar>(seed: u64) -> Data {
    let entries = entries::<S>(N * N, seed);
    entries.iter().map(|x| x / 2.0).collect()
}

/// The point of [`Problem::point`] with a shift that keeps `a₀ + a₁·A` well conditioned.
fn base<S: TestScalar>(problem: Problem) -> Vec<Data> {
    let mut point = problem.point::<S>(1);
    if problem.shifted {
        point[1] = vec![S::from_c(Complex64::new(1.5, 0.75)).to_c()];
        point[2] = vec![S::from_c(Complex64::new(0.75, -0.5)).to_c()];
    }
    point
}

// ---------------------------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------------------------

fn try_run<S: TestScalar>(
    program: &FrozenProgram,
    inputs: &[Data],
) -> tenferro_runtime::Result<Vec<Tensor>> {
    let tensors: Vec<_> = inputs
        .iter()
        .map(|data| {
            let shape = match data.len() {
                1 => vec![],
                len => vec![N, len / N],
            };
            tensor(shape, scalars::<S>(data))
        })
        .collect();
    run(program, &tensors)
}

/// The derivative outputs that exist.
fn derivative<S: TestScalar>(program: &SemanticAdProgram, inputs: &[&[Data]]) -> Vec<Data> {
    let outputs = try_run::<S>(program.frozen(), &inputs.concat()).unwrap();
    let indices = program.derivative_output_indices().iter().flatten();
    indices.map(|&index| values::<S>(&outputs[index])).collect()
}

/// `(f(p + h·d) − f(p − h·d)) / 2h` for the outputs selected by `outputs`.
fn central_difference<S: TestScalar>(
    program: &FrozenProgram,
    outputs: &[usize],
    point: &[Data],
    direction: &[Data],
    rest: &[Data],
) -> Vec<Data> {
    const STEP: f64 = 1e-4;
    let side = |step| -> Vec<Data> {
        let inputs = [&moved(point, direction, step), rest].concat();
        let tensors = try_run::<S>(program, &inputs).unwrap();
        outputs.iter().map(|&k| values::<S>(&tensors[k])).collect()
    };
    moved(&side(STEP), &side(-STEP), -1.0)
        .into_iter()
        .map(|data| data.into_iter().map(|x| x / (2.0 * STEP)).collect())
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Derivatives
// ---------------------------------------------------------------------------------------------

/// Every input alone, and all of them together, so that a missing term fails.
fn jvp_matches_finite_differences<S: TestScalar>() {
    let ad = ad_context();
    for shifted in [false, true] {
        for unconverged in [Unconverged::Error, Unconverged::Return] {
            let problem = Problem {
                shifted,
                unconverged,
                ..gmres()
            };
            let program = problem.program::<S>(&general::<S>());
            let (at, all) = (base::<S>(problem), problem.point::<S>(20));
            let count = at.len();
            let mut masks: Vec<_> = (0..count)
                .map(|k| (0..count).map(|j| j == k).collect())
                .collect();
            masks.push(vec![true; count]);
            for active in masks {
                let mut direction = all.clone();
                let mut seeds = vec![];
                for (data, &active) in direction.iter_mut().zip(&active) {
                    if active {
                        seeds.push(data.clone());
                    } else {
                        *data = zeros(data.len());
                    }
                }
                let jvp = ad.jvp_program(&program, &active).unwrap();
                // The residual norm is convergence data: no derivative.
                assert_eq!(jvp.derivative_output_indices().len(), 2);
                assert_eq!(jvp.derivative_output_indices()[1], None);
                let actual = derivative::<S>(&jvp, &[&at, &seeds]);
                let expected = central_difference::<S>(&program, &[0], &at, &direction, &[]);
                assert!(inner(&expected, &expected).norm() > 1e-4, "{active:?}");
                assert_close(&actual, &expected, 1e-7);
            }
        }
    }
}

/// `⟨x̄, J·v⟩ = ⟨Jᴴ·x̄, v⟩` for an operator that is not Hermitian and a complex shift.
fn vjp_is_the_adjoint_of_jvp<S: TestScalar>() {
    let ad = ad_context();
    for shifted in [false, true] {
        let problem = Problem { shifted, ..gmres() };
        let program = problem.program::<S>(&general::<S>());
        let (at, direction) = (base::<S>(problem), problem.point::<S>(20));
        let seed = [entries::<S>(N * COLUMNS, 40)];
        let active = vec![true; at.len()];
        let jvp = ad.jvp_program(&program, &active).unwrap();
        let vjp = ad.vjp_program(&program, &active, &OUTPUT).unwrap();
        let tangent = derivative::<S>(&jvp, &[&at, &direction]);
        let cotangents = derivative::<S>(&vjp, &[&at, &seed]);
        assert_eq!(cotangents.len(), at.len());
        let (lhs, rhs) = (inner(&seed, &tangent), inner(&cotangents, &direction));
        assert!(lhs.norm() > 1e-2, "trivial: {lhs}");
        assert!((lhs - rhs).norm() <= 1e-11, "{lhs} is not {rhs}");
        // One input at a time gives the same cotangents.
        for (k, expected) in cotangents.iter().enumerate() {
            let active: Vec<_> = (0..at.len()).map(|j| j == k).collect();
            let vjp = ad.vjp_program(&program, &active, &OUTPUT).unwrap();
            let actual = derivative::<S>(&vjp, &[&at, &seed]);
            assert_close(&actual, std::slice::from_ref(expected), 1e-12);
        }
    }
}

/// CG on a Hermitian operator, whose derivatives solve with CG too. The shift stays real.
fn cg_derivatives_match_finite_differences<S: TestScalar>() {
    let ad = ad_context();
    let problem = Problem {
        algorithm: Cg::new(100, TOL).into(),
        ..gmres()
    };
    let program = problem.program::<S>(&positive::<S>());
    let real = |x: f64| vec![Complex64::new(x, 0.0)];
    let mut at = problem.point::<S>(1);
    (at[1], at[2]) = (real(0.5), real(1.25));
    let mut direction = problem.point::<S>(20);
    (direction[1], direction[2]) = (real(0.5), real(-0.25));
    // `positive` captures nothing.
    at.truncate(4);
    direction.truncate(4);

    let jvp = ad.jvp_program(&program, &[true; 4]).unwrap();
    let tangent = derivative::<S>(&jvp, &[&at, &direction]);
    let expected = central_difference::<S>(&program, &[0], &at, &direction, &[]);
    assert_close(&tangent, &expected, 1e-7);

    // `θᴴ` is not holomorphic in `θ`, so only the real parts agree.
    let seed = [entries::<S>(N * COLUMNS, 40)];
    let vjp = ad.vjp_program(&program, &[true; 4], &OUTPUT).unwrap();
    let cotangents = derivative::<S>(&vjp, &[&at, &seed]);
    let (lhs, rhs) = (inner(&seed, &tangent).re, inner(&cotangents, &direction).re);
    assert!(lhs.abs() > 1e-2, "trivial: {lhs}");
    assert!((lhs - rhs).abs() <= 1e-11, "{lhs} is not {rhs}");
}

/// The JVP of the gradient of `Σ |x|²` against differences of the gradient, also through the
/// convergence check.
fn hvp_matches_finite_differences<S: TestScalar>() {
    let ad = ad_context();
    for unconverged in [Unconverged::Error, Unconverged::Return] {
        let problem = Problem {
            unconverged,
            loss: true,
            ..gmres()
        };
        let program = problem.program::<S>(&general::<S>());
        let (at, direction) = (base::<S>(problem), problem.point::<S>(20));
        let one = [vec![Complex64::ONE]];
        let gradient = ad.vjp_program(&program, &[true; 5], &OUTPUT).unwrap();
        let outputs: Vec<_> = gradient
            .derivative_output_indices()
            .iter()
            .flatten()
            .copied()
            .collect();
        assert_eq!(outputs.len(), 5);
        let active = [true, true, true, true, true, false];
        let hvp = ad.jvp_program(gradient.frozen(), &active).unwrap();
        let actual = derivative::<S>(&hvp, &[&at, &one, &direction]);
        let expected = central_difference::<S>(gradient.frozen(), &outputs, &at, &direction, &one);
        assert_close(&actual, &expected, 1e-6);
    }
}

/// A linear solve's derivative must stay homogeneous in both the tangent and cotangent seed.
fn assert_derivatives_scale_with_seeds<S: TestScalar>(
    program: &FrozenProgram,
    at: &[Data],
    direction: &[Data],
) {
    let ad = ad_context();
    let active = vec![true; at.len()];
    let jvp = ad.jvp_program(program, &active).unwrap();
    let tangent = derivative::<S>(&jvp, &[at, direction]);
    assert!(inner(&tangent, &tangent).re > 1e-8);

    let seed = [entries::<S>(N * COLUMNS, 42)];
    let vjp = ad.vjp_program(program, &active, &OUTPUT).unwrap();
    let cotangent = derivative::<S>(&vjp, &[at, &seed]);
    assert!(inner(&cotangent, &cotangent).re > 1e-8);

    let assert_scaled = |label: &str, actual: &[Data], base: &[Data], scale: f64| {
        let expected: Vec<_> = base
            .iter()
            .map(|vector| vector.iter().map(|value| value * scale).collect())
            .collect();
        let error = moved(actual, &expected, -1.0);
        let error_norm = inner(&error, &error).re.sqrt();
        let expected_norm = inner(&expected, &expected).re.sqrt();
        assert!(
            error_norm <= 1e-8 * expected_norm,
            "{label}, scale {scale:e}: error {error_norm:e} > {:e}",
            1e-8 * expected_norm
        );
    };

    for scale in [1e-8, 1e-12, 1e8] {
        let scaled_direction: Vec<_> = direction
            .iter()
            .map(|vector| vector.iter().map(|value| value * scale).collect())
            .collect();
        let actual_tangent = derivative::<S>(&jvp, &[at, &scaled_direction]);
        assert_scaled("JVP", &actual_tangent, &tangent, scale);

        let scaled_seed: Vec<_> = seed
            .iter()
            .map(|vector| vector.iter().map(|value| value * scale).collect())
            .collect();
        let actual_cotangent = derivative::<S>(&vjp, &[at, &scaled_seed]);
        assert_scaled("VJP", &actual_cotangent, &cotangent, scale);
    }
}

fn derivatives_scale_with_seeds<S: TestScalar>() {
    let gmres_problem = gmres();
    let gmres_program = gmres_problem.program::<S>(&general::<S>());
    let gmres_at = base::<S>(gmres_problem);
    let gmres_direction: Vec<_> = gmres_at
        .iter()
        .enumerate()
        .map(|(index, value)| entries::<S>(value.len(), 41 + index as u64))
        .collect();
    assert_derivatives_scale_with_seeds::<S>(&gmres_program, &gmres_at, &gmres_direction);

    let cg_problem = Problem {
        algorithm: Cg::new(100, TOL).into(),
        ..gmres()
    };
    let cg_program = cg_problem.program::<S>(&positive::<S>());
    let mut at = base::<S>(cg_problem);
    at[1] = vec![Complex64::new(0.5, 0.0)];
    at[2] = vec![Complex64::new(1.25, 0.0)];
    at.truncate(4);
    let mut direction: Vec<_> = at
        .iter()
        .enumerate()
        .map(|(index, value)| entries::<S>(value.len(), 51 + index as u64))
        .collect();
    direction[1] = vec![Complex64::new(0.5, 0.0)];
    direction[2] = vec![Complex64::new(-0.25, 0.0)];
    assert_derivatives_scale_with_seeds::<S>(&cg_program, &at, &direction);
}

/// With `A = 0` and `a₀ = 1` the solution is `b`: both derivatives in `b` are the identity, and
/// nothing depends on `θ`.
fn a_zero_operator_has_the_identity_as_derivative<S: TestScalar>() {
    let ad = ad_context();
    let program = gmres().program::<S>(&zero::<S>());
    let mut at = base::<S>(gmres());
    at[1] = vec![Complex64::ONE];
    // The capture is the zero that the operator returns.
    at[4] = zeros(N * COLUMNS);
    let seed = [entries::<S>(N * COLUMNS, 40)];

    let only_b = [true, false, false, false, false];
    let jvp = ad.jvp_program(&program, &only_b).unwrap();
    assert_close(&derivative::<S>(&jvp, &[&at, &seed]), &seed, 1e-14);
    let vjp = ad.vjp_program(&program, &only_b, &OUTPUT).unwrap();
    assert_close(&derivative::<S>(&vjp, &[&at, &seed]), &seed, 1e-14);

    let only_theta = [false, false, false, true, false];
    let jvp = ad.jvp_program(&program, &only_theta).unwrap();
    assert_eq!(jvp.derivative_output_indices(), [None, None]);
    let vjp = ad.vjp_program(&program, &only_theta, &OUTPUT).unwrap();
    assert!(vjp.derivative_output_indices().iter().all(Option::is_none));
}

real_and_complex!(
    jvp_matches_finite_differences,
    vjp_is_the_adjoint_of_jvp,
    cg_derivatives_match_finite_differences,
    hvp_matches_finite_differences,
    derivatives_scale_with_seeds,
    a_zero_operator_has_the_identity_as_derivative,
);

/// The adjoint of `a₀ + a₁·A` conjugates both coefficients: with `A = 1`, `a₀ = i` and `a₁ = 1` it is
/// `1 − i`, and the cotangent `1` becomes `1/(1 − i) = (1 + i)/2`.
#[test]
fn the_adjoint_conjugates_the_shift() {
    let operator = KrylovOperator::record(DType::C64, 2, &[2], |_, x, _| x.add(x)?.sub(x)).unwrap();
    let program = gmres().program::<Complex64>(&operator);
    let mut at = base::<Complex64>(gmres());
    at.truncate(4);
    at[1] = vec![Complex64::I];
    at[2] = vec![Complex64::ONE];
    let seed = [vec![Complex64::ONE; N * COLUMNS]];
    let active = [true, false, false, false];
    let vjp = ad_context()
        .vjp_program(&program, &active, &OUTPUT)
        .unwrap();
    let expected = [vec![Complex64::new(0.5, 0.5); N * COLUMNS]];
    let actual = derivative::<Complex64>(&vjp, &[&at, &seed]);
    assert_close(&actual, &expected, 1e-14);
}

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

/// The rules hold at the exact solution only. With a zero seed the solve of the derivative itself
/// converges at once, so the error can only come from the check of the original solve.
#[test]
fn the_derivative_of_an_unconverged_iterate_is_an_error() {
    let problem = Problem {
        algorithm: Gmres::new(2, 1, TOL).into(),
        unconverged: Unconverged::Return,
        ..gmres()
    };
    let program = problem.program::<f64>(&general::<f64>());
    let at = base::<f64>(problem);
    let outputs = try_run::<f64>(&program, &at).unwrap();
    let norm = values::<f64>(&outputs[1])[0].re;
    assert!(norm > TOL);

    let ad = ad_context();
    let only_b = [true, false, false, false, false];
    let seed = vec![zeros(N * COLUMNS)];
    let inputs = [at, seed].concat();
    for derivative in [
        ad.jvp_program(&program, &only_b).unwrap(),
        ad.vjp_program(&program, &only_b, &OUTPUT).unwrap(),
    ] {
        let error = try_run::<f64>(derivative.frozen(), &inputs).unwrap_err();
        match krylov_error(&error) {
            Error::NotConverged {
                converged: 0,
                requested: 1,
                residual_norm,
                tolerance,
                iterations,
            } => {
                assert_eq!((*residual_norm, *tolerance), (norm, TOL));
                assert_eq!(*iterations, 1);
            }
            other => panic!("{other:?}"),
        }
    }
}
