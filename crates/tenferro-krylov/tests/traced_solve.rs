//! `TracedKrylovOps` on the CPU engine: `eigsolve` and `linsolve` of a recorded operator, run as
//! part of a compiled program.
//!
//! The reference problems and values are those of `scipy_reference.rs` (dense
//! `numpy.linalg.eigh` / `scipy.linalg.solve`, and SciPy's `eigsh`, `cg` and `gmres`). Tolerances:
//!
//! * eigenvalues vs dense and `eigsh`: `1e-9` absolute, as there (eigenvalues are at most ~21,
//!   residuals below `1e-11`);
//! * eigenvectors: recomputed residual `‖Av - θv‖ ≤ 1e-10`, and `‖v‖ = 1` within `1e-12`;
//! * solutions vs dense and SciPy: `‖x - x*‖ ≤ 1e-9·‖x*‖`;
//! * against the same krylov solve without recording: `1e-12` relative. Both run the same iteration
//!   with the same kernels, so only the rounding of the operator could differ.

mod common;

use std::any::Any;
use std::error::Error as StdError;
use std::hash::Hasher;
use std::sync::Arc;

use common::{cases, dense_map, diff_norm, matrix, norm, tensor, tvec, Case, TestScalar, Values};
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::TracedEinsumOps;
use tenferro_krylov::{
    eigsolve, linsolve, Cg, EigsolveOptions, Error, Gmres, KrylovOperator, Lanczos,
    LinearAlgorithm, LinsolveOptions, OperatorValue, TensorBasis, TracedKrylovOps, Unconverged,
    Which, Workspace,
};
use tenferro_runtime::extension::{
    self, define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
    ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{
    ExecutionEngine, ExtensionCacheKey, ExtensionExecutionContext, GraphCompiler, Runtime, SymDim,
    TraceContext, TracedTensor,
};
use tenferro_tensor::{DType, StridedSliceSpec, Tensor, TensorRead};

type TestResult = Result<(), Box<dyn StdError>>;

// ---------------------------------------------------------------------------------------------
// An identity operation that counts its applications in the engine's extension caches
// ---------------------------------------------------------------------------------------------

const COUNTED: &str = "tenferro-krylov-tests.counted.v1";
const APPLICATIONS: ExtensionCacheKey = ExtensionCacheKey::new(COUNTED, "applications", 0);

#[derive(Clone, Copy, Debug)]
struct Counted;

impl ExtensionOp for Counted {
    fn family_id(&self) -> &'static str {
        COUNTED
    }
    fn payload_hash(&self, _state: &mut dyn Hasher) {}
    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }
    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(*self)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn input_count(&self) -> usize {
        1
    }
    fn output_count(&self) -> usize {
        1
    }
    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }
    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

fn count_application(
    _op: &Counted,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>> {
    let (engine, caches) = context.parts_mut();
    let count = caches.get::<usize>(&APPLICATIONS).copied().unwrap_or(0);
    caches.put(APPLICATIONS, count + 1, size_of::<usize>());
    Ok(vec![engine.to_contiguous_read(inputs[0].clone())?])
}

define_extension_runtime!(
    runtime = CountedRuntime,
    family_id = COUNTED,
    op_type = Counted,
    execute_with_subprograms = count_application,
);

// ---------------------------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------------------------

struct Host {
    engine: CpuEngine,
    runtime: Runtime,
}

impl Host {
    fn new(engine: CpuEngine) -> Self {
        let id = || tenferro_cpu::runtime_engine_id().unwrap();
        let mut builder = Runtime::builder();
        builder
            .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
            .unwrap();
        for module in [
            tenferro_krylov::extension_module::<CpuEngine>(id()).unwrap(),
            tenferro_einsum::extension_module::<CpuEngine>(id()).unwrap(),
            extension_module::<CpuEngine>(id()).unwrap(),
        ] {
            builder.install_extension_module(module).unwrap();
        }
        let runtime = builder.build().unwrap();
        Self { engine, runtime }
    }

    fn serial() -> Self {
        Self::new(CpuEngine::serial())
    }

    /// Compiles `outputs` as a program of `inputs` and runs it once per entry of `data`.
    fn run_all(
        &mut self,
        outputs: &[&TracedTensor],
        inputs: &[&TracedTensor],
        data: &[Vec<&Tensor>],
    ) -> tenferro_runtime::Result<Vec<Vec<Tensor>>> {
        let program = GraphCompiler::new().compile(outputs, inputs)?;
        data.iter()
            .map(|tensors| {
                let reads: Vec<_> = tensors.iter().map(|t| TensorRead::from_tensor(t)).collect();
                let target = self.engine.target();
                let prepared = self.runtime.prepare(&program, &reads, &[target])?;
                let outputs = self
                    .runtime
                    .run(&mut [&mut self.engine], &prepared, &reads)?;
                outputs
                    .into_iter()
                    .map(|output| Ok(output.into_tensor(&mut self.engine)?))
                    .collect()
            })
            .collect()
    }

    /// Runs a program whose inputs are all bound on the trace.
    fn run(&mut self, outputs: &[&TracedTensor]) -> tenferro_runtime::Result<Vec<Tensor>> {
        Ok(self.run_all(outputs, &[], &[vec![]])?.remove(0))
    }

    /// How often `Counted` has run on this engine.
    fn applications(&mut self) -> usize {
        let mut caches = ExecutionEngine::take_extension_caches(&mut self.engine);
        let count = caches.get::<usize>(&APPLICATIONS).copied().unwrap_or(0);
        ExecutionEngine::restore_extension_caches(&mut self.engine, caches);
        count
    }
}

/// The krylov error inside a failed run.
fn krylov_error(error: &tenferro_runtime::Error) -> &Error {
    error
        .source()
        .and_then(|source| source.downcast_ref::<Error>())
        .unwrap_or_else(|| panic!("no tenferro_krylov::Error in {error:?}"))
}

fn values<S: TestScalar>(tensor: &Tensor) -> Vec<Complex64> {
    let values = tensor.as_slice::<S>().unwrap();
    values.iter().map(|x| x.to_c()).collect()
}

fn integer(tensor: &Tensor) -> i64 {
    assert_eq!(tensor.shape(), &[] as &[usize]);
    tensor.as_slice::<i64>().unwrap()[0]
}

/// `x ↦ A·x` with the matrix as the parameter.
fn dense_operator(dtype: DType) -> KrylovOperator {
    KrylovOperator::record(dtype, 1, &[2], |t, x, p| {
        let y = t.einsum(&[&p[0], x], "ij,j->i")?;
        Ok(extension::apply(Arc::new(Counted), &[&y])?.remove(0))
    })
    .unwrap()
}

fn bound<S: TestScalar>(trace: &TraceContext, shape: Vec<usize>, data: Vec<S>) -> TracedTensor {
    trace.from_vec_col_major(shape, data).unwrap()
}

/// `A·x` on the host.
fn host_matvec(a: &[Complex64], x: &[Complex64]) -> Vec<Complex64> {
    let n = x.len();
    (0..n)
        .map(|i| (0..n).map(|j| a[i + j * n] * x[j]).sum())
        .collect()
}

fn assert_close(what: &str, x: &[Complex64], reference: &[Complex64], relative: f64) {
    let d = diff_norm(x, reference);
    let bound = relative * norm(reference);
    assert!(d <= bound, "{what}: {d:.3e} > {bound:.3e}");
}

// ---------------------------------------------------------------------------------------------
// SciPy reference cases
// ---------------------------------------------------------------------------------------------

fn which(w: &str) -> Which {
    match w {
        "LM" => Which::LargestMagnitude,
        "LA" => Which::LargestReal,
        "SA" => Which::SmallestReal,
        other => panic!("unsupported which {other}"),
    }
}

fn check_eigen<S: TestScalar>(host: &mut Host, c: &Case, reference: &Values) {
    let a_data = matrix::<S>(&c.generator, c.n, c.seed_a);
    let x0_data = common::vector::<S>(c.n, c.seed_b);
    let algorithm = Lanczos::new(c.krylovdim, c.maxiter, c.tol);
    let operator = dense_operator(<S as tenferro_tensor::TensorScalar>::dtype());
    let solve = |host: &mut Host, unconverged| {
        let trace = TraceContext::new();
        let a = bound(&trace, vec![c.n, c.n], a_data.clone());
        let x0 = bound(&trace, vec![c.n], x0_data.clone());
        let options = EigsolveOptions::default()
            .algorithm(algorithm)
            .unconverged(unconverged);
        let (values, vectors, info) = trace
            .eigsolve_with(&operator, &[&a], &x0, c.howmany, which(&c.which), &options)
            .unwrap();
        host.run(&[
            &values,
            &vectors,
            &info.residual_norm,
            &info.converged,
            &info.iterations,
            &info.applications,
        ])
    };

    if c.case.ends_with("_noconv") {
        let error = solve(host, Unconverged::Error).unwrap_err();
        match krylov_error(&error) {
            Error::NotConverged {
                converged,
                requested,
                residual_norm,
                tolerance,
                iterations,
            } => {
                assert!(converged < requested, "{}", c.case);
                assert!(residual_norm > tolerance, "{}", c.case);
                assert_eq!((*requested, *iterations), (c.howmany, c.maxiter));
            }
            other => panic!("{}: {other:?}", c.case),
        }
        let out = solve(host, Unconverged::Return).unwrap();
        assert!(integer(&out[3]) < c.howmany as i64, "{}", c.case);
        return;
    }

    let before = host.applications();
    let out = solve(host, Unconverged::Error).unwrap();
    // The operator ran on this engine with its caches, as often as reported.
    let applications = host.applications() - before;
    assert_eq!(integer(&out[5]), applications as i64, "{}", c.case);
    assert_eq!(integer(&out[3]), c.howmany as i64, "{}", c.case);
    assert!(integer(&out[4]) >= 1);

    let thetas = values::<f64>(&out[0]);
    assert_eq!(out[1].shape(), &[c.n, c.howmany]);
    let vectors = values::<S>(&out[1]);
    let a_host: Vec<_> = a_data.iter().map(|x| x.to_c()).collect();
    let norms = values::<f64>(&out[2]);
    for (k, (&theta, v)) in thetas.iter().zip(vectors.chunks(c.n)).enumerate() {
        assert!((norm(v) - 1.0).abs() <= 1e-12, "{} #{k}", c.case);
        let scaled: Vec<_> = v.iter().map(|x| theta * x).collect();
        let residual = diff_norm(&host_matvec(&a_host, v), &scaled);
        assert!(residual <= 1e-10, "{} #{k}: ‖r‖ {residual:.3e}", c.case);
        assert!(norms[k].re <= c.tol, "{} #{k}", c.case);
    }
    let mut sorted: Vec<f64> = thetas.iter().map(|t| t.re).collect();
    sorted.sort_by(f64::total_cmp);
    for quantity in ["dense_eigenvalue", "scipy_eigenvalue"] {
        for (theta, expected) in sorted.iter().zip(reference.get(&c.case, quantity)) {
            let d = (theta - expected.re).abs();
            assert!(d <= 1e-9, "{} vs {quantity}: {d:.3e}", c.case);
        }
    }

    // The same solve without recording.
    let cx = &mut host.engine;
    let a = tensor(vec![c.n, c.n], a_data.clone());
    let x0 = tvec(x0_data.clone());
    let basis = TensorBasis::with_capacity(&x0, c.krylovdim, cx).unwrap();
    let mut ws = Workspace::new(basis, &x0, cx).unwrap();
    let (direct, _, _) = eigsolve(
        &mut dense_map::<S>(&a),
        &x0,
        c.howmany,
        which(&c.which),
        &algorithm,
        &mut ws,
        cx,
    )
    .unwrap();
    let direct: Vec<_> = direct[..c.howmany].iter().map(|x| x.to_c()).collect();
    assert_close(&c.case, &thetas, &direct, 1e-12);
}

fn check_solve<S: TestScalar>(host: &mut Host, c: &Case, reference: &Values) {
    let a_data = matrix::<S>(&c.generator, c.n, c.seed_a);
    let b_data = common::vector::<S>(c.n, c.seed_b);
    let algorithm: LinearAlgorithm = match c.kind.as_str() {
        "cg" => Cg::new(c.maxiter, c.tol).into(),
        "gmres" => Gmres::new(c.krylovdim, c.maxiter, c.tol).into(),
        other => panic!("unknown solver {other}"),
    };
    let one = Complex64::new(1.0, 0.0);
    let shifted = c.a0 != Complex64::new(0.0, 0.0) || c.a1 != one;
    let operator = dense_operator(<S as tenferro_tensor::TensorScalar>::dtype());
    let solve = |host: &mut Host, unconverged| {
        let trace = TraceContext::new();
        let a = bound(&trace, vec![c.n, c.n], a_data.clone());
        let b = bound(&trace, vec![c.n], b_data.clone());
        let options = LinsolveOptions::default()
            .algorithm(algorithm)
            .unconverged(unconverged);
        let (x, info) = if shifted {
            let a0 = bound(&trace, vec![], vec![S::from_c(c.a0)]);
            let a1 = bound(&trace, vec![], vec![S::from_c(c.a1)]);
            trace.shifted_linsolve_with(&operator, &[&a], &b, &a0, &a1, &options)
        } else {
            trace.linsolve_with(&operator, &[&a], &b, &options)
        }
        .unwrap();
        host.run(&[
            &x,
            &info.residual_norm,
            &info.converged,
            &info.iterations,
            &info.applications,
        ])
    };
    let scipy = reference.get(&c.case, "scipy_solution");

    if c.case.ends_with("_noconv") {
        let error = solve(host, Unconverged::Error).unwrap_err();
        match krylov_error(&error) {
            Error::NotConverged {
                converged: 0,
                requested: 1,
                residual_norm,
                tolerance,
                iterations,
            } => {
                assert!(residual_norm > tolerance);
                assert_eq!(*iterations, c.maxiter);
            }
            other => panic!("{}: {other:?}", c.case),
        }
        let out = solve(host, Unconverged::Return).unwrap();
        assert_eq!(integer(&out[2]), 0);
        // The same iterations as SciPy's.
        assert_close(&c.case, &values::<S>(&out[0]), scipy, 1e-9);
        return;
    }

    let before = host.applications();
    let out = solve(host, Unconverged::Error).unwrap();
    let applications = host.applications() - before;
    assert_eq!(integer(&out[4]), applications as i64, "{}", c.case);
    assert_eq!(integer(&out[2]), 1);
    assert!(integer(&out[3]) >= 1);
    assert!(out[1].as_slice::<f64>().unwrap()[0] < c.tol);
    let x = values::<S>(&out[0]);
    assert_close(&c.case, &x, reference.get(&c.case, "dense_solution"), 1e-9);
    assert_close(&c.case, &x, scipy, 1e-9);

    // The same solve without recording.
    let cx = &mut host.engine;
    let a = tensor(vec![c.n, c.n], a_data.clone());
    let b = tvec(b_data.clone());
    let x0 = tvec(vec![S::from_c(Complex64::new(0.0, 0.0)); c.n]);
    let basis = TensorBasis::with_capacity(&b, c.krylovdim, cx).unwrap();
    let mut ws = Workspace::new(basis, &b, cx).unwrap();
    let mut map = dense_map::<S>(&a);
    let (a0, a1) = (S::from_c(c.a0), S::from_c(c.a1));
    let (direct, _) = match algorithm {
        LinearAlgorithm::Cg(alg) => linsolve(&mut map, &b, &x0, &alg, a0, a1, &mut ws, cx),
        LinearAlgorithm::Gmres(alg) => linsolve(&mut map, &b, &x0, &alg, a0, a1, &mut ws, cx),
        other => panic!("{other:?}"),
    }
    .unwrap();
    assert_close(&c.case, &x, &common::host(&direct), 1e-12);
}

fn check_reference_cases(host: &mut Host) {
    let reference = Values::load();
    let all = cases();
    assert_eq!(all.len(), 17);
    for c in &all {
        match (c.kind.as_str(), c.dtype.as_str()) {
            ("eigsh", "f64") => check_eigen::<f64>(host, c, &reference),
            ("eigsh", "c64") => check_eigen::<Complex64>(host, c, &reference),
            (_, "f64") => check_solve::<f64>(host, c, &reference),
            (_, "c64") => check_solve::<Complex64>(host, c, &reference),
            other => panic!("unknown case kind {other:?}"),
        }
    }
}

#[test]
fn reference_cases_on_the_serial_cpu_engine() {
    check_reference_cases(&mut Host::serial());
}

#[test]
fn reference_cases_on_a_two_thread_cpu_engine() {
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    check_reference_cases(&mut Host::new(CpuEngine::new(pool)));
}

// ---------------------------------------------------------------------------------------------
// One recording, several sizes
// ---------------------------------------------------------------------------------------------

/// The effective Hamiltonian of a matrix product state for environments `L`, `R` and an operator
/// tensor `W`: one recording and one compiled program at two bond dimensions. With
/// `W[w, s, t, v] = δ_{wv}·h_w[s, t]` and symmetric slices `L_w`, `R_w`, `h_w`, the operator is the
/// symmetric matrix `Σ_w R_w ⊗ h_w ⊗ L_w`, which the test forms and applies on the host.
#[test]
fn one_program_solves_at_two_bond_dimensions() -> TestResult {
    let h = KrylovOperator::record(DType::F64, 3, &[3, 4, 3], |t, x, p| {
        t.einsum(&[&p[0], &p[1], &p[2], x], "awc,wstv,bvd,ctd->asb")
    })?;
    let trace = TraceContext::new();
    let input = |rank| trace.input_symbolic_shape(DType::F64, rank);
    let (l, w, r, x0) = (input(3)?, input(4)?, input(3)?, input(3)?);
    let options = EigsolveOptions::default().algorithm(Lanczos::new(30, 100, 1e-11));
    let (value, vector, _) =
        trace.eigsolve_with(&h, &[&l, &w, &r], &x0, 1, Which::SmallestReal, &options)?;

    let data = |d: usize, dw: usize| {
        let symmetric = |n: usize, k: usize, i: usize, j: usize| {
            let (i, j) = (i.min(j), i.max(j));
            (((3 * i + 5 * j + 7 * k + n) % 11) as f64 - 5.0) / 8.0
        };
        let environment = |shift: usize| {
            let mut t = vec![0.0; d * dw * d];
            for c in 0..d {
                for w in 0..dw {
                    for a in 0..d {
                        t[a + d * (w + dw * c)] = symmetric(d, w + shift, a, c);
                    }
                }
            }
            t
        };
        let mut w = vec![0.0; dw * 2 * 2 * dw];
        for k in 0..dw {
            for s in 0..2 {
                for t in 0..2 {
                    w[k + dw * (s + 2 * (t + 2 * k))] = symmetric(2, k + 4, s, t);
                }
            }
        }
        let (l, r) = (environment(0), environment(3));
        let n = d * 2 * d;
        let mut dense = vec![Complex64::new(0.0, 0.0); n * n];
        for (a, s, b) in (0..n).map(|i| (i % d, i / d % 2, i / (2 * d))) {
            for (c, t, e) in (0..n).map(|j| (j % d, j / d % 2, j / (2 * d))) {
                dense[a + d * (s + 2 * b) + n * (c + d * (t + 2 * e))] = (0..dw)
                    .map(|k| {
                        l[a + d * (k + dw * c)]
                            * w[k + dw * (s + 2 * (t + 2 * k))]
                            * r[b + d * (k + dw * e)]
                    })
                    .sum::<f64>()
                    .into();
            }
        }
        let x0: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64 / 4.0).collect();
        let tensors = [
            tensor(vec![d, dw, d], l),
            tensor(vec![dw, 2, 2, dw], w),
            tensor(vec![d, dw, d], r),
            tensor(vec![d, 2, d], x0),
        ];
        (tensors, dense)
    };
    let problems = [data(3, 2), data(5, 3)];
    let inputs: Vec<Vec<&Tensor>> = problems.iter().map(|(t, _)| t.iter().collect()).collect();
    let results = Host::serial().run_all(&[&value, &vector], &[&l, &w, &r, &x0], &inputs)?;

    for ((tensors, dense), out) in problems.iter().zip(&results) {
        let mut shape = tensors[3].shape().to_vec();
        shape.push(1);
        assert_eq!(out[1].shape(), shape);
        let theta = values::<f64>(&out[0])[0];
        let v = values::<f64>(&out[1]);
        let av = host_matvec(dense, &v);
        let residual = diff_norm(&av, &v.iter().map(|x| theta * x).collect::<Vec<_>>());
        assert!(residual <= 1e-10, "‖r‖ {residual:.3e}");

        // The lowest eigenvalue of the dense matrix, from a solve over the full space.
        let n = v.len();
        let a = tensor(vec![n, n], dense.iter().map(|z| z.re).collect::<Vec<f64>>());
        let x = tvec(
            values::<f64>(&tensors[3])
                .iter()
                .map(|z| z.re)
                .collect::<Vec<f64>>(),
        );
        let cx = &mut CpuEngine::serial();
        let basis = TensorBasis::with_capacity(&x, 30.min(n), cx)?;
        let mut ws = Workspace::new(basis, &x, cx)?;
        let algorithm = Lanczos::new(30.min(n), 100, 1e-11);
        let mut map = dense_map::<f64>(&a);
        let (lowest, _, info) = eigsolve(
            &mut map,
            &x,
            1,
            Which::SmallestReal,
            &algorithm,
            &mut ws,
            cx,
        )?;
        assert!(info.converged >= 1);
        assert!(
            (theta.re - lowest[0]).abs() <= 1e-10,
            "{theta} vs {}",
            lowest[0]
        );
    }
    Ok(())
}

/// A parameter that the outer program computes, and a matrix the operator captures.
#[test]
fn computed_parameters_and_captures_reach_the_operator() -> TestResult {
    // A(θ) = θᵀ + C with θᵀ = [[4, 1], [0, 3]] and C = [[0, 0], [1, 0]].
    let operator = KrylovOperator::record(DType::F64, 1, &[2], |t, x, p| {
        let c = t.from_vec_col_major(vec![2, 2], vec![0.0_f64, 1.0, 0.0, 0.0])?;
        t.einsum(&[&p[0].add(&c)?, x], "ij,j->i")
    })?;
    let trace = TraceContext::new();
    let theta = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 1.0, 0.0, 3.0])?;
    let theta = theta.transpose(&[1, 0])?;
    let b = trace.from_vec_col_major(vec![2], vec![6.0_f64, 7.0])?;
    let (x, _) = trace.linsolve(&operator, &[&theta], &b)?;
    // The solution is an operand of a later operation.
    let y = x.add(&x)?;
    let out = Host::serial().run(&[&x, &y])?;
    // [[4, 1], [1, 3]]·x = [6, 7] has the solution [1, 2].
    let expected = [1.0, 2.0].map(|x| Complex64::new(x, 0.0));
    assert_close("x", &values::<f64>(&out[0]), &expected, 1e-12);
    assert_close(
        "2x",
        &values::<f64>(&out[1]),
        &expected.map(|x| 2.0 * x),
        1e-12,
    );
    Ok(())
}

/// A parameter and a right-hand side bound to strided views; a sub-program takes compact inputs only.
#[test]
fn strided_inputs_are_packed_for_the_operator() -> TestResult {
    let trace = TraceContext::new();
    let theta = trace.input_symbolic_shape(DType::F64, 1)?;
    let b = trace.input_symbolic_shape(DType::F64, 1)?;
    let (x, _) = trace.linsolve(&diagonal(), &[&theta], &b)?;
    let program = GraphCompiler::new().compile(&[&x], &[&theta, &b])?;

    let every_other = StridedSliceSpec::new(0, Some(4), 2);
    let theta = tensor(vec![4], vec![2.0_f64, f64::NAN, 4.0, f64::NAN]);
    let b = tensor(vec![4], vec![6.0_f64, f64::NAN, 4.0, f64::NAN]);
    let theta = theta.as_typed::<f64>().ok_or("not f64")?.as_view();
    let b = b.as_typed::<f64>().ok_or("not f64")?.as_view();
    let reads = [
        theta.slice_axis_view(0, every_other)?.into_tensor_read()?,
        b.slice_axis_view(0, every_other)?.into_tensor_read()?,
    ];
    assert!(!reads[0].is_col_major_contiguous()?);

    let mut host = Host::serial();
    let prepared = host
        .runtime
        .prepare(&program, &reads, &[host.engine.target()])?;
    let out = host
        .runtime
        .run(&mut [&mut host.engine], &prepared, &reads)?;
    let read = out[0].read();
    let expected = [3.0, 1.0].map(|x| Complex64::new(x, 0.0));
    let x: Vec<_> = read.as_slice::<f64>()?.iter().map(|x| x.to_c()).collect();
    assert_close("x", &x, &expected, 1e-12);
    Ok(())
}

#[test]
fn an_empty_right_hand_side_has_an_empty_solution() -> TestResult {
    let mut host = Host::serial();
    let trace = TraceContext::new();
    let theta = trace.from_vec_col_major(vec![0], Vec::<f64>::new())?;
    let b = trace.from_vec_col_major(vec![0], Vec::<f64>::new())?;
    for algorithm in [
        LinearAlgorithm::from(Cg::new(10, 1e-12)),
        Gmres::new(10, 10, 1e-12).into(),
    ] {
        let options = LinsolveOptions::default().algorithm(algorithm);
        let (x, info) = trace.linsolve_with(&diagonal(), &[&theta], &b, &options)?;
        let out = host.run(&[&x, &info.converged])?;
        assert_eq!(out[0].shape(), &[0]);
        assert_eq!(integer(&out[1]), 1);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

/// `diag(θ)`.
fn diagonal() -> KrylovOperator {
    KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x)).unwrap()
}

#[test]
fn an_invariant_start_vector_gives_too_few_eigenpairs() -> TestResult {
    let trace = TraceContext::new();
    let theta = trace.from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
    let x0 = trace.from_vec_col_major(vec![3], vec![0.0_f64, 1.0, 0.0])?;
    let options = EigsolveOptions::default().unconverged(Unconverged::Return);
    let (values, ..) =
        trace.eigsolve_with(&diagonal(), &[&theta], &x0, 2, Which::LargestReal, &options)?;
    let error = Host::serial().run(&[&values]).unwrap_err();
    assert!(matches!(
        krylov_error(&error),
        Error::TooFewEigenpairs {
            requested: 2,
            found: 1
        }
    ));
    Ok(())
}

#[test]
fn krylov_failures_are_typed_and_leave_the_engine_usable() -> TestResult {
    let mut host = Host::serial();
    let trace = TraceContext::new();
    let theta = trace.from_vec_col_major(vec![2], vec![1.0_f64, -1.0])?;
    let b = trace.from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?;
    let options = LinsolveOptions::default().algorithm(Cg::new(10, 1e-12));
    let (x, _) = trace.linsolve_with(&diagonal(), &[&theta], &b, &options)?;
    let error = host.run(&[&x]).unwrap_err();
    match krylov_error(&error) {
        Error::Solver(source) => {
            assert!(matches!(
                **source,
                tenferro_krylov::krylov::Error::NotPositiveDefinite
            ));
        }
        other => panic!("{other:?}"),
    }

    let (x, _) = trace.linsolve(&diagonal(), &[&theta], &b)?;
    let out = host.run(&[&x])?;
    let expected = [0.0, -1.0].map(|x| Complex64::new(x, 0.0));
    assert_close("x", &values::<f64>(&out[0]), &expected, 1e-12);
    Ok(())
}

#[test]
fn inputs_that_do_not_fit_the_recording_are_rejected_while_tracing() -> TestResult {
    let operator = diagonal();
    let trace = TraceContext::new();
    let v = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    let m = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?;
    let z = trace.from_vec_col_major(vec![2], vec![Complex64::new(1.0, 0.0); 2])?;

    let error = trace.linsolve(&operator, &[], &v).unwrap_err();
    assert!(matches!(
        error,
        Error::OperatorParameterCount {
            expected: 1,
            actual: 0
        }
    ));
    let error = trace.linsolve(&operator, &[&m], &v).unwrap_err();
    assert!(matches!(
        error,
        Error::OperatorRank {
            value: OperatorValue::Parameter(0),
            expected: 1,
            actual: 2
        }
    ));
    let error = trace.linsolve(&operator, &[&v], &z).unwrap_err();
    assert!(matches!(
        error,
        Error::OperatorDType {
            value: OperatorValue::X,
            actual: DType::C64,
            ..
        }
    ));
    let error = trace
        .eigsolve(&operator, &[&v], &v, 0, Which::LargestReal)
        .unwrap_err();
    assert!(matches!(error, Error::Solver(_)));

    let other = TraceContext::new();
    let foreign = other.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    let error = trace.linsolve(&operator, &[&foreign], &v).unwrap_err();
    assert!(matches!(error, Error::Runtime(_)), "{error:?}");
    Ok(())
}

/// `x ↦ A·x` with a 3 × 2 matrix maps to another space. The extents are symbolic while tracing, so
/// the program is rejected when it is prepared for these shapes.
#[test]
fn an_operator_that_changes_the_shape_is_rejected_before_it_runs() -> TestResult {
    let operator = dense_operator(DType::F64);
    let trace = TraceContext::new();
    let a = trace.input_symbolic_shape(DType::F64, 2)?;
    let b = trace.input_symbolic_shape(DType::F64, 1)?;
    let (x, _) = trace.linsolve(&operator, &[&a], &b)?;
    let (matrix, vector) = (
        tensor(vec![3, 2], vec![1.0_f64; 6]),
        tensor(vec![2], vec![1.0; 2]),
    );
    let mut host = Host::serial();
    let result = host.run_all(&[&x], &[&a, &b], &[vec![&matrix, &vector]]);
    let error = result.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("shape guard Equal failed: 3 vs 2"),
        "{error}"
    );
    assert_eq!(host.applications(), 0);
    Ok(())
}
