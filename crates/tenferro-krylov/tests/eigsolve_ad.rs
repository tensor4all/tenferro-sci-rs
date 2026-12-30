//! Derivatives of the traced Hermitian eigensolve (`semantic_ad_rules`) against those of the dense
//! `eigh` of tenferro-linalg and against central finite differences.
//!
//! The matrix is `H = (C + θ) + (C + θ)ᴴ + θᴴ·θ` with a captured `C`. At `θ = 0` its eigenvalues are
//! chosen exactly, and the last term enters the second derivatives.
//!
//! Tolerances: the solves reach residuals below `TOL = 1e-12`, and the gaps are of order one unless
//! a test says otherwise.
//!
//! * Both gradients are exact formulas at vectors with errors of about `1e-12`: `1e-10` relative.
//! * A central difference with step `1e-4` has an error of about `1e-8`: `1e-6` relative.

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
    EigsolveOptions, Error, KrylovOperator, Lanczos, TracedKrylovOps, Unconverged, Which,
};
use tenferro_linalg::TracedLinalgOps;
use tenferro_runtime::program::FrozenProgram;
use tenferro_runtime::{TraceContext, TracedTensor};
use tenferro_tensor::{DType, DotGeneralConfig, Tensor};

const N: usize = 6;
const TOL: f64 = 1e-12;

/// Distinct eigenvalues of both signs.
const SPREAD: [f64; N] = [-2.5, -1.25, 0.5, 1.5, 2.75, 4.0];

// ---------------------------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Loss {
    /// `Σ cᵢ·εᵢ`.
    Values,
    /// `Σ cᵢ·εᵢ + Σ wᵢ·Re(vᵢᴴ·B·vᵢ)`.
    Invariant,
    /// `Σ cᵢ·Re(Σ vᵢ) + Σ wᵢ·Re(vᵢᴴ·B·vᵢ)`: the first term depends on the phases of the eigenvectors.
    Phase,
}

#[derive(Clone, Copy)]
enum Solver {
    Dense,
    Krylov {
        howmany: usize,
        which: Which,
        algorithm: Lanczos,
        unconverged: Unconverged,
    },
}

fn lanczos(howmany: usize, which: Which) -> Solver {
    Solver::Krylov {
        howmany,
        which,
        algorithm: Lanczos::new(20, 50, TOL),
        unconverged: Unconverged::Error,
    }
}

/// `H`, from `θ` and `C`.
fn hermitian(theta: &TracedTensor, c: &TracedTensor) -> tenferro_runtime::Result<TracedTensor> {
    let half = c.add(theta)?;
    let square = theta.conj()?.transpose(&[1, 0])?.matmul(theta)?;
    half.add(&half.conj()?.transpose(&[1, 0])?)?.add(&square)
}

/// `(θ, x₀, B, c, w, C) ↦ loss`. The dense solver returns all eigenvalues, so its `c` and `w` have
/// `N` elements; for the vectors a Krylov solve sees `N × 1` matrices.
fn program<S: TestScalar>(solver: Solver, loss: Loss, c: &Data) -> FrozenProgram {
    let s = dtype::<S>();
    let inputs = [(s, 2), (s, 2), (s, 2), (DType::F64, 1), (DType::F64, 1)];
    let recorded = TraceContext::record(&inputs, |t, v| {
        let (values, vectors) = match solver {
            Solver::Dense => {
                let c = t.from_vec_col_major(vec![N, N], scalars::<S>(c))?;
                let pairs = hermitian(&v[0], &c)?.eigh()?;
                (pairs.values, pairs.vectors)
            }
            Solver::Krylov {
                howmany,
                which,
                algorithm,
                unconverged,
            } => {
                let operator = KrylovOperator::record(s, 2, &[2], |t, x, p| {
                    let c = t.from_vec_col_major(vec![N, N], scalars::<S>(c))?;
                    hermitian(&p[0], &c)?.matmul(x)
                });
                let options = EigsolveOptions::default()
                    .algorithm(algorithm)
                    .unconverged(unconverged);
                let solved = t.eigsolve_with(
                    &operator.unwrap(),
                    &[&v[0]],
                    &v[1],
                    howmany,
                    which,
                    &options,
                );
                let (values, vectors, _) = solved.unwrap();
                (values, vectors)
            }
        };
        let axes: &[isize] = match solver {
            Solver::Dense => &[0],
            Solver::Krylov { .. } => &[0, 1],
        };
        let first = match loss {
            Loss::Values | Loss::Invariant => values,
            Loss::Phase => vectors.reduce_sum(Some(axes))?.cast(DType::F64)?,
        };
        let first = first.mul(&v[3])?.reduce_sum(None)?;
        let loss = match loss {
            Loss::Values => first,
            Loss::Invariant | Loss::Phase => {
                let config = DotGeneralConfig {
                    lhs_contracting_dims: [1].as_slice().into(),
                    rhs_contracting_dims: [0].as_slice().into(),
                    lhs_batch_dims: [].as_slice().into(),
                    rhs_batch_dims: [].as_slice().into(),
                };
                let image = v[2].dot_general(&vectors, config)?;
                let forms = vectors.conj()?.mul(&image)?.reduce_sum(Some(axes))?;
                let forms = forms.cast(DType::F64)?;
                forms.mul(&v[4])?.reduce_sum(None)?.add(&first)?
            }
        };
        Ok(vec![loss])
    })
    .unwrap();
    freeze(recorded.subprogram())
}

fn ad_context() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(tenferro_krylov::semantic_ad_rules().unwrap())
        .unwrap()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap()
}

/// `θ` and the captured `C`.
const ACTIVE: [bool; 6] = [true, false, false, false, false, true];

// ---------------------------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------------------------

/// `C = U·diag(ε)·Uᴴ/2` for a reflection `U`, so that `H` has the eigenvalues `ε` at `θ = 0`.
fn matrix_with<S: TestScalar>(eigenvalues: [f64; N]) -> Data {
    let u = entries::<S>(N, 5);
    let square: f64 = u.iter().map(|x| x.norm_sqr()).sum();
    let reflection = |i: usize, j: usize| f64::from(i == j) - u[i] * u[j].conj() * (2.0 / square);
    let mut c = zeros(N * N);
    for (k, epsilon) in eigenvalues.into_iter().enumerate() {
        for j in 0..N {
            for i in 0..N {
                c[i + j * N] += reflection(i, k) * reflection(j, k).conj() * (epsilon / 2.0);
            }
        }
    }
    c
}

/// Weights of the losses, all different.
fn weights(howmany: usize) -> [Vec<f64>; 2] {
    let c = [0.75, -1.5, 0.5, 1.25, -0.25, 2.0];
    let w = [1.0, -0.5, 2.0, 0.25, -1.25, 0.75];
    [c[..howmany].to_vec(), w[..howmany].to_vec()]
}

fn square<S: TestScalar>(data: &[Complex64]) -> Tensor {
    tensor(vec![N, N], scalars::<S>(data))
}

/// The inputs of [`program`].
fn point<S: TestScalar>(theta: &Data, c: &Data, [a, b]: [Vec<f64>; 2]) -> Vec<Tensor> {
    vec![
        square::<S>(theta),
        tensor(vec![N, 1], scalars::<S>(&entries::<S>(N, 7))),
        square::<S>(&entries::<S>(N * N, 11)),
        tensor(vec![a.len()], a),
        tensor(vec![b.len()], b),
        square::<S>(c),
    ]
}

/// The weights of the first `howmany` pairs in the order of `which`, for all pairs in ascending
/// order of the eigenvalue.
fn dense_weights(howmany: usize, which: Which) -> [Vec<f64>; 2] {
    weights(howmany).map(|mut weights| {
        weights.resize(N, 0.0);
        if which == Which::LargestReal {
            weights.reverse();
        }
        weights
    })
}

// ---------------------------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------------------------

fn derivative<S: TestScalar>(
    program: &SemanticAdProgram,
    inputs: &[Tensor],
) -> tenferro_runtime::Result<Vec<Data>> {
    let outputs = run(program.frozen(), inputs)?;
    let indices = program.derivative_output_indices().iter().flatten();
    Ok(indices
        .map(|&index| match outputs[index].dtype() {
            DType::F64 => values::<f64>(&outputs[index]),
            _ => values::<S>(&outputs[index]),
        })
        .collect())
}

fn one() -> Tensor {
    tensor(vec![], vec![1.0_f64])
}

/// The cotangents of `θ` and `C` for the cotangent 1 of the loss.
fn gradient<S: TestScalar>(
    program: &FrozenProgram,
    inputs: Vec<Tensor>,
) -> tenferro_runtime::Result<Vec<Data>> {
    pullback::<S>(program, inputs, 1.0)
}

/// The cotangents of `θ` and `C` for a cotangent of the loss.
fn pullback<S: TestScalar>(
    program: &FrozenProgram,
    mut inputs: Vec<Tensor>,
    cotangent: f64,
) -> tenferro_runtime::Result<Vec<Data>> {
    let vjp = ad_context().vjp_program(program, &ACTIVE, &[true]).unwrap();
    inputs.push(tensor(vec![], vec![cotangent]));
    derivative::<S>(&vjp, &inputs)
}

/// The Krylov gradient, after comparing it with the dense one.
fn check_gradient<S: TestScalar>(
    eigenvalues: [f64; N],
    howmany: usize,
    which: Which,
    loss: Loss,
    tolerance: f64,
) -> Vec<Data> {
    let (theta, c) = (zeros(N * N), matrix_with::<S>(eigenvalues));
    let krylov = gradient::<S>(
        &program::<S>(lanczos(howmany, which), loss, &c),
        point::<S>(&theta, &c, weights(howmany)),
    )
    .unwrap();
    let dense = gradient::<S>(
        &program::<S>(Solver::Dense, loss, &c),
        point::<S>(&theta, &c, dense_weights(howmany, which)),
    )
    .unwrap();
    assert_eq!(krylov.len(), 2);
    let size = inner(&dense, &dense).re.sqrt();
    assert!(size > 0.1, "trivial: {size}");
    assert_close(&krylov, &dense, tolerance * size);
    krylov
}

// ---------------------------------------------------------------------------------------------
// Derivatives
// ---------------------------------------------------------------------------------------------

/// One pair, several, and all of them, where nothing is left outside their span; from both ends of
/// the spectrum.
fn gradients_match_dense_eigh<S: TestScalar>() {
    for howmany in [1, 3, N] {
        for which in [Which::SmallestReal, Which::LargestReal] {
            for loss in [Loss::Values, Loss::Invariant] {
                check_gradient::<S>(SPREAD, howmany, which, loss, 1e-10);
            }
        }
    }
}

/// Two requested eigenvalues at a distance of `1e-5`: the errors of the solve grow by `1/gap`.
fn gradients_match_for_a_close_pair<S: TestScalar>() {
    let close = [-2.5, -2.5 + 1e-5, 0.5, 1.5, 2.75, 4.0];
    let gradient = check_gradient::<S>(close, 3, Which::SmallestReal, Loss::Invariant, 1e-7);
    let size = inner(&gradient, &gradient).re.sqrt();
    assert!(size > 1e3, "the pair does not matter: {size}");
}

/// `A − ε₀` with `ε₀ = 0` is zero on the span of the eigenvectors, and for all pairs only rounding
/// errors are left outside it: the inner solve must not fail on them.
fn gradients_match_for_a_zero_eigenvalue<S: TestScalar>() {
    let zero = [0.0, 0.75, 1.5, 2.25, 3.0, 4.0];
    for howmany in [1, 2, N] {
        check_gradient::<S>(zero, howmany, Which::SmallestReal, Loss::Invariant, 1e-10);
    }
}

/// GMRES reaches a relative residual of `1e-6` after two steps, because the other eigenvalues are close
/// together: the solve must go on to the tolerance of the eigensolve.
fn gradients_match_for_a_cluster_outside<S: TestScalar>() {
    let cluster = [-2.5, 0.998, 0.999, 1.0, 1.001, 1.002];
    check_gradient::<S>(cluster, 1, Which::SmallestReal, Loss::Invariant, 1e-10);
}

fn tangents<S: TestScalar>() -> [Data; 2] {
    [21, 22].map(|seed| entries::<S>(N * N, seed))
}

/// The value at `θ + h·θ̇` and `C + h·Ċ`; `C` is an input of the closed program.
fn central_difference<S: TestScalar>(
    [theta, c]: [&Data; 2],
    direction: &[Data],
    f: impl Fn(Vec<Tensor>) -> Vec<Data>,
) -> Vec<Data> {
    const STEP: f64 = 1e-4;
    let at = [theta.clone(), c.clone()];
    let side = |step| {
        let at = moved(&at, direction, step);
        f(point::<S>(&at[0], &at[1], weights(3)))
    };
    moved(&side(STEP), &side(-STEP), -1.0)
        .into_iter()
        .map(|data| data.into_iter().map(|x| x / (2.0 * STEP)).collect())
        .collect()
}

/// Forward mode, and reverse mode as its transpose. The loss is real, so only the real part of
/// `⟨grad, v⟩` is its derivative.
fn jvp_matches_finite_differences<S: TestScalar>() {
    let ad = ad_context();
    let (theta, c) = (zeros(N * N), matrix_with::<S>(SPREAD));
    let direction = tangents::<S>();
    for loss in [Loss::Values, Loss::Invariant] {
        for unconverged in [Unconverged::Error, Unconverged::Return] {
            let mut solver = lanczos(3, Which::SmallestReal);
            if let Solver::Krylov { unconverged: u, .. } = &mut solver {
                *u = unconverged;
            }
            let program = program::<S>(solver, loss, &c);
            let expected = central_difference::<S>([&theta, &c], &direction, |inputs| {
                vec![values::<f64>(&run(&program, &inputs).unwrap()[0])]
            });
            let size = inner(&expected, &expected).re.sqrt();
            assert!(size > 0.1, "trivial: {size}");

            let at = point::<S>(&theta, &c, weights(3));
            let jvp = ad.jvp_program(&program, &ACTIVE).unwrap();
            let mut inputs = point::<S>(&theta, &c, weights(3));
            inputs.extend(direction.iter().map(|d| square::<S>(d)));
            let actual = derivative::<S>(&jvp, &inputs).unwrap();
            assert_close(&actual, &expected, 1e-6 * size);

            let gradient = gradient::<S>(&program, at).unwrap();
            let paired = inner(&gradient, &direction).re;
            let forward = actual[0][0].re;
            assert!(
                (paired - forward).abs() <= 1e-10 * size,
                "{paired} {forward}"
            );
        }
    }
}

/// Both modes are linear, also far below and above the tolerance of the solves, and stay each other's
/// transpose when only one of them is scaled.
fn derivatives_scale_with_their_seeds<S: TestScalar>() {
    let (theta, c) = (zeros(N * N), matrix_with::<S>(SPREAD));
    let direction = tangents::<S>();
    let program = program::<S>(lanczos(2, Which::SmallestReal), Loss::Invariant, &c);
    let at = || point::<S>(&theta, &c, weights(2));
    let jvp = ad_context().jvp_program(&program, &ACTIVE).unwrap();
    let forward = |scale: f64| {
        let scaled = moved(&[zeros(N * N), zeros(N * N)], &direction, scale);
        let mut inputs = at();
        inputs.extend(scaled.iter().map(|d| square::<S>(d)));
        derivative::<S>(&jvp, &inputs).unwrap()[0][0].re
    };
    let gradient = gradient::<S>(&program, at()).unwrap();
    let size = inner(&gradient, &gradient).re.sqrt();
    let paired = inner(&gradient, &direction).re;
    assert!(paired.abs() > 0.1, "trivial: {paired}");
    for scale in [1e-30, 1e-13, 1.0, 1e13, 1e30] {
        let pulled = pullback::<S>(&program, at(), scale).unwrap();
        let unscaled = moved(&[zeros(N * N), zeros(N * N)], &pulled, 1.0 / scale);
        assert_close(&unscaled, &gradient, 1e-10 * size);
        let pushed = forward(scale) / scale;
        assert!((pushed - paired).abs() <= 1e-10 * size, "{pushed} {paired}");
    }
}

/// The JVP of the gradient against differences of the gradient, and its VJP, which is the same
/// because the second derivative is symmetric.
fn hvp_matches_finite_differences<S: TestScalar>() {
    let ad = ad_context();
    let (theta, c) = (zeros(N * N), matrix_with::<S>(SPREAD));
    let direction = tangents::<S>();
    let program = program::<S>(lanczos(3, Which::SmallestReal), Loss::Invariant, &c);
    let vjp = ad.vjp_program(&program, &ACTIVE, &[true]).unwrap();
    let expected = central_difference::<S>([&theta, &c], &direction, |mut inputs| {
        inputs.push(one());
        derivative::<S>(&vjp, &inputs).unwrap()
    });
    let size = inner(&expected, &expected).re.sqrt();
    assert!(size > 0.1, "trivial: {size}");

    let active = [&ACTIVE[..], &[false]].concat();
    let hvp = ad.jvp_program(vjp.frozen(), &active).unwrap();
    let mut inputs = point::<S>(&theta, &c, weights(3));
    inputs.push(one());
    inputs.extend(direction.iter().map(|d| square::<S>(d)));
    let actual = derivative::<S>(&hvp, &inputs).unwrap();
    assert_close(&actual, &expected, 1e-6 * size);

    let mut outputs = vec![false; vjp.frozen().program.outputs().len()];
    for &index in vjp.derivative_output_indices().iter().flatten() {
        outputs[index] = true;
    }
    let reverse = ad.vjp_program(vjp.frozen(), &active, &outputs).unwrap();
    let mut inputs = point::<S>(&theta, &c, weights(3));
    inputs.push(one());
    inputs.extend(direction.iter().map(|d| square::<S>(d)));
    let reverse = derivative::<S>(&reverse, &inputs).unwrap();
    assert_close(&reverse, &actual, 1e-9 * size);
}

real_and_complex!(
    gradients_match_dense_eigh,
    gradients_match_for_a_close_pair,
    gradients_match_for_a_zero_eigenvalue,
    gradients_match_for_a_cluster_outside,
    jvp_matches_finite_differences,
    derivatives_scale_with_their_seeds,
    hvp_matches_finite_differences,
);

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

/// Only complex eigenvectors have a phase that a derivative can see; for real ones the sign is
/// locally constant.
#[test]
fn a_loss_that_depends_on_the_phase_is_an_error() {
    let c = matrix_with::<Complex64>(SPREAD);
    let program = program::<Complex64>(lanczos(2, Which::SmallestReal), Loss::Phase, &c);
    let at = point::<Complex64>(&zeros(N * N), &c, weights(2));
    let error = gradient::<Complex64>(&program, at).unwrap_err();
    match krylov_error(&error) {
        Error::PhaseDependentCotangent {
            component,
            tolerance,
            ..
        } => assert!(component > &1e-2 && tolerance < &1e-6),
        other => panic!("{other:?}"),
    }
}

/// Each eigenvector is checked at its own scale: a large cotangent of another one hides nothing, and
/// neither does a small seed. The same weights without the phase are accepted.
#[test]
fn the_phase_check_follows_the_scale_of_each_cotangent() {
    let c = matrix_with::<Complex64>(SPREAD);
    let solver = lanczos(2, Which::SmallestReal);
    let program = program::<Complex64>(solver, Loss::Phase, &c);
    let pull = |weights: [Vec<f64>; 2], seed| {
        let at = point::<Complex64>(&zeros(N * N), &c, weights);
        pullback::<Complex64>(&program, at, seed)
    };
    for seed in [1e-30, 1e-13, 1.0, 1e13] {
        for (phase, form) in [
            ([1.0, 0.0], [0.0, 0.0]),
            ([1.0, 0.0], [0.0, 1e9]),
            ([0.0, 1.0], [1e9, 0.0]),
        ] {
            let error = pull([phase.to_vec(), form.to_vec()], seed).unwrap_err();
            let expected = usize::from(phase[1] != 0.0);
            match krylov_error(&error) {
                Error::PhaseDependentCotangent { index, .. } => assert_eq!(*index, expected),
                other => panic!("{other:?}"),
            }
            pull([vec![0.0; 2], form.to_vec()], seed).unwrap();
        }
        pull([vec![0.0; 2], vec![1.0, 1e9]], seed).unwrap();
    }
}

/// An eigenvalue that was not requested equals a requested one: the vector has no derivative. Here
/// the inner solve has no solution, so it fails; equal eigenvalues as such are not detected.
#[test]
fn an_unrequested_equal_eigenvalue_is_an_error() {
    let c = matrix_with::<f64>([-2.5, -2.5, 0.5, 1.5, 2.75, 4.0]);
    let at = || point::<f64>(&zeros(N * N), &c, weights(1));
    let solver = lanczos(1, Which::SmallestReal);
    let error = gradient::<f64>(&program::<f64>(solver, Loss::Invariant, &c), at()).unwrap_err();
    let error = krylov_error(&error);
    assert!(matches!(error, Error::NotConverged { .. }), "{error:?}");
    // Without the vectors nothing is solved.
    gradient::<f64>(&program::<f64>(solver, Loss::Values, &c), at()).unwrap();
}

/// The rules hold at the exact eigenpairs only, also for the eigenvalues, which need no solve.
#[test]
fn the_derivative_of_unconverged_pairs_is_an_error() {
    let c = matrix_with::<f64>(SPREAD);
    let solver = Solver::Krylov {
        howmany: 1,
        which: Which::SmallestReal,
        algorithm: Lanczos::new(3, 1, TOL),
        unconverged: Unconverged::Return,
    };
    let ad = ad_context();
    for loss in [Loss::Values, Loss::Invariant] {
        let program = program::<f64>(solver, loss, &c);
        let at = point::<f64>(&zeros(N * N), &c, weights(1));
        run(&program, &at).unwrap();
        let mut inputs = point::<f64>(&zeros(N * N), &c, weights(1));
        inputs.extend(tangents::<f64>().iter().map(|d| square::<f64>(d)));
        let jvp = ad.jvp_program(&program, &ACTIVE).unwrap();
        for error in [
            derivative::<f64>(&jvp, &inputs).unwrap_err(),
            gradient::<f64>(&program, at).unwrap_err(),
        ] {
            match krylov_error(&error) {
                Error::NotConverged {
                    converged: 0,
                    requested: 1,
                    residual_norm,
                    ..
                } => assert!(*residual_norm > TOL),
                other => panic!("{other:?}"),
            }
        }
    }
}
