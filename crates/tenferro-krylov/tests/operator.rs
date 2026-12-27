//! `KrylovOperator`: one recording of the effective-Hamiltonian contraction, run at two sizes and
//! compared with direct einsum (forward, `jvp_program`, `vjp_program`), and every error path.
//!
//! The solve operations that will run a recorded operator wait for tenferro-rs#3345. Here the
//! recorded program is frozen as a program of its own and run through tenferro's public
//! compile/prepare/run path.

mod common;

use common::{tensor, vector, TestScalar};
use num_complex::Complex64;
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::{EinsumOps, TracedEinsumOps};
use tenferro_krylov::{Error, KrylovOperator, OperatorValue};
use tenferro_runtime::program::{
    FrozenProgram, ProgramImport, ProgramInputSpec, SemanticProgramBuilder,
};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, SymDim, TraceContext};
use tenferro_tensor::{DType, Tensor, TensorRead};

const HEFF: &str = "awc,wstv,bvd,ctd->asb";
/// Physical dimension of the contraction.
const PHYS: usize = 2;
/// `(D, Dw)`, both run from one recording.
const SIZES: [(usize, usize); 2] = [(2, 2), (5, 3)];

fn heff(dtype: DType) -> KrylovOperator {
    KrylovOperator::record(dtype, 3, &[3, 4, 3], |t, x, p| {
        t.einsum(&[&p[0], &p[1], &p[2], x], HEFF)
    })
    .unwrap()
}

fn random<S: TestScalar>(shape: &[usize], seed: u64) -> Tensor {
    tensor(shape.to_vec(), vector::<S>(shape.iter().product(), seed))
}

/// `x`, `L`, `W`, `R`, in the order of the program inputs.
fn inputs<S: TestScalar>((d, dw): (usize, usize)) -> [Tensor; 4] {
    [
        random::<S>(&[d, PHYS, d], 1),
        random::<S>(&[d, dw, d], 2),
        random::<S>(&[dw, PHYS, PHYS, dw], 3),
        random::<S>(&[d, dw, d], 4),
    ]
}

/// The recorded program as a frozen program with the same inputs, captures included.
fn freeze(operator: &KrylovOperator) -> FrozenProgram {
    let program = operator.recorded().subprogram().program();
    let mut builder = SemanticProgramBuilder::new();
    let input_map: Vec<_> = program
        .inputs()
        .iter()
        .map(|&input| {
            let metadata = program.value_metadata(input).unwrap().clone();
            let spec = ProgramInputSpec::from_metadata(metadata);
            (input, builder.input(spec).unwrap())
        })
        .collect();
    let imported = builder
        .import(ProgramImport {
            program,
            bindings: None,
            roots: program.outputs(),
            input_map: &input_map,
        })
        .unwrap();
    builder.finish(imported.roots()).unwrap()
}

/// Runs a one-output program on the serial CPU engine.
fn run(program: &FrozenProgram, inputs: &[&Tensor]) -> tenferro_runtime::Result<Tensor> {
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            tenferro_einsum::extension_module::<CpuEngine>(
                tenferro_cpu::runtime_engine_id().unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    let runtime = builder.build().unwrap();
    let compiled = GraphCompiler::new().compile_frozen_program(program)?;
    let reads: Vec<_> = inputs.iter().map(|t| TensorRead::from_tensor(t)).collect();
    let prepared = runtime.prepare(&compiled, &reads, &[engine.target()])?;
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &reads)?;
    assert_eq!(outputs.len(), 1);
    Ok(outputs.remove(0).into_tensor(&mut engine)?)
}

fn direct(inputs: &[&Tensor], subscripts: &str) -> Tensor {
    inputs.einsum(subscripts, &mut CpuEngine::serial()).unwrap()
}

fn values<S: TestScalar>(t: &Tensor) -> Vec<Complex64> {
    t.as_slice::<S>()
        .unwrap()
        .iter()
        .map(|z| z.to_c())
        .collect()
}

fn conj<S: TestScalar>(t: &Tensor) -> Tensor {
    let data = values::<S>(t).iter().map(|z| S::from_c(z.conj())).collect();
    tensor(t.shape().to_vec(), data)
}

/// Exact equality. Every entry (or its real and imaginary part) is `k/1024` with `|k| ≤ 1024`, so an
/// output entry, a sum of at most D·Dw·d·Dw·D = 450 products of four entries of modulus ≤ √2, is an
/// integer below 2^51 times 2^-40: no contraction order rounds.
fn assert_exact<S: TestScalar>(actual: &Tensor, expected: &Tensor, what: &str) {
    assert_eq!(actual.shape(), expected.shape(), "{what}");
    let expected = values::<S>(expected);
    assert!(expected.iter().any(|z| z.norm() > 0.1), "{what}: trivial");
    assert_eq!(values::<S>(actual), expected, "{what}");
}

fn ad_context() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(tenferro_einsum::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap()
}

// ---------------------------------------------------------------------------------------------
// One recording, two sizes
// ---------------------------------------------------------------------------------------------

fn forward_matches_direct_einsum<S: TestScalar>(dtype: DType) {
    let operator = heff(dtype);
    let program = freeze(&operator);
    for size in SIZES {
        let [x, l, w, r] = inputs::<S>(size);
        operator
            .check_inputs(
                TensorRead::from_tensor(&x),
                &[&l, &w, &r].map(TensorRead::from_tensor),
            )
            .unwrap();
        let y = run(&program, &[&x, &l, &w, &r]).unwrap();
        assert_eq!(y.shape(), x.shape());
        assert_exact::<S>(
            &y,
            &direct(&[&l, &w, &r, &x], HEFF),
            &format!("{dtype:?} A·x at {size:?}"),
        );
    }
}

#[test]
fn one_recording_matches_direct_einsum_at_two_sizes_f64() {
    forward_matches_direct_einsum::<f64>(DType::F64);
}

#[test]
fn one_recording_matches_direct_einsum_at_two_sizes_c64() {
    forward_matches_direct_einsum::<Complex64>(DType::C64);
}

/// `jvp_program` with respect to `L`: `dL ↦ A(dL, W, R)·x`.
fn jvp_matches_direct_einsum<S: TestScalar>(dtype: DType) {
    let jvp = ad_context()
        .jvp_program(&freeze(&heff(dtype)), &[false, true, false, false])
        .unwrap();
    assert_eq!(jvp.derivative_input_indices(), [None, Some(4), None, None]);
    for size in SIZES {
        let [x, l, w, r] = inputs::<S>(size);
        let dl = random::<S>(l.shape(), 5);
        let dy = run(jvp.frozen(), &[&x, &l, &w, &r, &dl]).unwrap();
        assert_exact::<S>(
            &dy,
            &direct(&[&dl, &w, &r, &x], HEFF),
            &format!("{dtype:?} JVP in L at {size:?}"),
        );
    }
}

#[test]
fn jvp_program_matches_direct_einsum_f64() {
    jvp_matches_direct_einsum::<f64>(DType::F64);
}

#[test]
fn jvp_program_matches_direct_einsum_c64() {
    jvp_matches_direct_einsum::<Complex64>(DType::C64);
}

/// `vjp_program` with respect to `x` gives the adjoint `Aᴴ·ct`; with respect to `L`, the
/// contraction of `ct` with the conjugates of the other tensors.
fn vjp_matches_direct_einsum<S: TestScalar>(dtype: DType) {
    let ad = ad_context();
    let program = freeze(&heff(dtype));
    let vjp_x = ad
        .vjp_program(&program, &[true, false, false, false], &[true])
        .unwrap();
    let vjp_l = ad
        .vjp_program(&program, &[false, true, false, false], &[true])
        .unwrap();
    for size in SIZES {
        let [x, l, w, r] = inputs::<S>(size);
        let ct = random::<S>(x.shape(), 6);
        let [xc, lc, wc, rc] = [&x, &l, &w, &r].map(conj::<S>);
        let primal_and_seed = [&x, &l, &w, &r, &ct];
        assert_exact::<S>(
            &run(vjp_x.frozen(), &primal_and_seed).unwrap(),
            &direct(&[&lc, &wc, &rc, &ct], "awc,wstv,bvd,asb->ctd"),
            &format!("{dtype:?} VJP in x at {size:?}"),
        );
        assert_exact::<S>(
            &run(vjp_l.frozen(), &primal_and_seed).unwrap(),
            &direct(&[&ct, &wc, &rc, &xc], "asb,wstv,bvd,ctd->awc"),
            &format!("{dtype:?} VJP in L at {size:?}"),
        );
    }
}

#[test]
fn vjp_program_matches_direct_einsum_f64() {
    vjp_matches_direct_einsum::<f64>(DType::F64);
}

#[test]
fn vjp_program_matches_direct_einsum_c64() {
    vjp_matches_direct_einsum::<Complex64>(DType::C64);
}

#[test]
fn the_closure_runs_once_on_symbolic_shapes_and_a_captured_tensor_is_a_constant() {
    let mut calls = 0;
    // A·x = θ∘x + d∘x with a captured diagonal d.
    let operator = KrylovOperator::record(DType::F64, 1, &[1], |t, x, p| {
        calls += 1;
        assert!(x.concrete_shape().is_err());
        assert!(p[0].concrete_shape().is_err());
        let d = t.from_vec_col_major(vec![2], vec![10.0_f64, 100.0])?;
        p[0].mul(x)?.add(&d.mul(x)?)
    })
    .unwrap();
    assert_eq!(calls, 1);

    let captures: Vec<Tensor> = operator
        .recorded()
        .captures()
        .map(|c| {
            let read = c.tensor_read().unwrap();
            tensor(c.shape().to_vec(), read.as_slice::<f64>().unwrap().to_vec())
        })
        .collect();
    assert_eq!(captures.len(), 1);
    let x = tensor(vec![2], vec![1.0_f64, 2.0]);
    let theta = tensor(vec![2], vec![3.0_f64, 4.0]);
    let y = run(&freeze(&operator), &[&x, &theta, &captures[0]]).unwrap();
    assert_eq!(y.as_slice::<f64>().unwrap(), [13.0, 208.0]); // exact: (3+10)·1, (4+100)·2
}

// ---------------------------------------------------------------------------------------------
// Errors of `record`
// ---------------------------------------------------------------------------------------------

#[test]
fn record_rejects_an_unsupported_dtype_without_calling_the_closure() {
    for dtype in [DType::F32, DType::C32, DType::I64] {
        let err = KrylovOperator::record(dtype, 1, &[], |_, _, _| panic!("must not be called"))
            .unwrap_err();
        assert!(matches!(err, Error::UnsupportedDType { actual } if actual == dtype));
        assert!(err.to_string().ends_with("; use F64 or C64"));
    }
}

#[test]
fn record_rejects_an_output_of_another_dtype_or_rank() {
    let err = KrylovOperator::record(DType::F64, 1, &[], |_, x, _| x.cast(DType::F32)).unwrap_err();
    assert!(
        matches!(
            err,
            Error::OperatorDType {
                value: OperatorValue::Output,
                expected: DType::F64,
                actual: DType::F32
            }
        ),
        "{err:?}"
    );
    let err = KrylovOperator::record(DType::F64, 2, &[2], |t, x, p| {
        t.einsum(&[&p[0], x], "ij,ij->i")
    })
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::OperatorRank {
                value: OperatorValue::Output,
                expected: 2,
                actual: 1
            }
        ),
        "{err:?}"
    );
    assert_eq!(err.to_string(), "operator output has rank 1, expected 2");
}

#[test]
fn record_passes_tenferro_errors_through() {
    // An error of the closure: extents are symbolic.
    let err = KrylovOperator::record(DType::F64, 1, &[], |_, x, _| {
        x.concrete_shape()?;
        Ok(x.clone())
    })
    .unwrap_err();
    assert!(matches!(err, Error::Runtime(_)), "{err:?}");

    // A traced value of another trace, as an operand and as the output.
    let other = TraceContext::new();
    let foreign = other.from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    let err = KrylovOperator::record(DType::F64, 1, &[], |_, x, _| x.mul(&foreign)).unwrap_err();
    assert!(matches!(err, Error::Runtime(_)), "{err:?}");
    let err =
        KrylovOperator::record(DType::F64, 1, &[], |_, _, _| Ok(foreign.clone())).unwrap_err();
    assert!(matches!(err, Error::Runtime(_)), "{err:?}");

    // A placeholder that is not a declared parameter.
    let err = KrylovOperator::record(DType::F64, 1, &[], |t, x, _| {
        x.add(&t.input_symbolic_shape(DType::F64, 1)?)
    })
    .unwrap_err();
    assert!(matches!(err, Error::Runtime(_)), "{err:?}");
}

// ---------------------------------------------------------------------------------------------
// Errors of `check_inputs`
// ---------------------------------------------------------------------------------------------

fn check(operator: &KrylovOperator, x: &Tensor, parameters: &[&Tensor]) -> Result<(), Error> {
    let parameters: Vec<_> = parameters
        .iter()
        .map(|t| TensorRead::from_tensor(t))
        .collect();
    operator.check_inputs(TensorRead::from_tensor(x), &parameters)
}

#[test]
fn check_inputs_rejects_a_wrong_count_dtype_or_rank() {
    let operator = heff(DType::F64);
    let [x, l, w, r] = inputs::<f64>((2, 2));
    for parameters in [vec![&l, &w], vec![&l, &w, &r, &r]] {
        let err = check(&operator, &x, &parameters).unwrap_err();
        assert!(
            matches!(err, Error::OperatorParameterCount { expected: 3, actual }
                if actual == parameters.len()),
            "{err:?}"
        );
    }

    let [xc, _, wc, _] = inputs::<Complex64>((2, 2));
    for (err, expected_value) in [
        (check(&operator, &xc, &[&l, &w, &r]), OperatorValue::X),
        (
            check(&operator, &x, &[&l, &wc, &r]),
            OperatorValue::Parameter(1),
        ),
    ] {
        let err = err.unwrap_err();
        assert!(
            matches!(err, Error::OperatorDType { value, expected: DType::F64, actual: DType::C64 }
                if value == expected_value),
            "{err:?}"
        );
    }

    for (err, expected) in [
        (
            check(&operator, &w, &[&l, &w, &r]),
            (OperatorValue::X, 3, 4),
        ),
        (
            check(&operator, &x, &[&l, &w, &w]),
            (OperatorValue::Parameter(2), 3, 4),
        ),
    ] {
        let err = err.unwrap_err();
        assert!(
            matches!(err, Error::OperatorRank { value, expected: e, actual }
                if (value, e, actual) == expected),
            "{err:?}"
        );
    }
}

#[test]
fn check_inputs_rejects_an_output_shape_other_than_that_of_x() {
    // `L` maps bond dimension 2 to 3, so the output is [3, 2, 2].
    let operator = heff(DType::F64);
    let [x, _, w, r] = inputs::<f64>((2, 2));
    let l = random::<f64>(&[3, 2, 2], 2);
    let err = check(&operator, &x, &[&l, &w, &r]).unwrap_err();
    assert!(
        matches!(&err, Error::OperatorShape { expected, actual }
            if *expected == [2, 2, 2] && *actual == [3, 2, 2]),
        "{err:?}"
    );
    // The recorded program does produce that shape.
    let y = run(&freeze(&operator), &[&x, &l, &w, &r]).unwrap();
    assert_eq!(y.shape(), [3, 2, 2]);

    // An output extent fixed by a captured tensor.
    let operator = KrylovOperator::record(DType::F64, 1, &[], |t, x, _| {
        let a = t.from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?;
        t.einsum(&[&a, x], "ij,j->i")
    })
    .unwrap();
    check(&operator, &tensor(vec![2], vec![0.0_f64; 2]), &[]).unwrap();
    let err = check(&operator, &tensor(vec![3], vec![0.0_f64; 3]), &[]).unwrap_err();
    assert!(
        matches!(&err, Error::OperatorShape { expected, actual }
            if *expected == [3] && *actual == [2]),
        "{err:?}"
    );
}

#[test]
fn check_inputs_reports_an_extent_that_cannot_be_evaluated() {
    // The output has `n - 3` elements, which a vector of 2 elements cannot give.
    let operator = KrylovOperator::record(DType::F64, 1, &[], |_, x, _| {
        let shorter = x.sym_size(0)? - SymDim::from(3);
        x.reduce_sum(None)?
            .broadcast_in_dim_sym(&[shorter], &[], &[x])
    })
    .unwrap();
    let err = check(&operator, &tensor(vec![2], vec![0.0_f64; 2]), &[]).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Runtime(tenferro_runtime::Error::RuntimeStateSource { .. })
        ),
        "{err:?}"
    );
    let err = check(&operator, &tensor(vec![5], vec![0.0_f64; 5]), &[]).unwrap_err();
    assert!(
        matches!(&err, Error::OperatorShape { actual, .. } if *actual == [2]),
        "{err:?}"
    );
}

#[test]
fn check_inputs_leaves_a_data_dependent_extent_to_execution() {
    let operator = KrylovOperator::record(DType::F64, 1, &[], |_, x, _| {
        x.dynamic_truncate(&x.shape_of(0)?, 0)
    })
    .unwrap();
    check(&operator, &tensor(vec![2], vec![0.0_f64; 2]), &[]).unwrap();
}
