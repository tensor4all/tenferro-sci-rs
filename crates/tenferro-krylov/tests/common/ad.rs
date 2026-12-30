//! Helpers of the autodiff tests: closed programs, their runs, and data as complex numbers for both
//! dtypes.

use std::error::Error as StdError;

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_krylov::Error;
use tenferro_runtime::program::{
    FrozenProgram, ProgramImport, ProgramInputSpec, SemanticProgramBuilder, Subprogram,
};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime};
use tenferro_tensor::{DType, Tensor, TensorRead, TensorScalar};

use crate::common::{vector, TestScalar};

pub type Data = Vec<Complex64>;

pub fn dtype<S: TestScalar>() -> DType {
    <S as TensorScalar>::dtype()
}

/// The recorded program with its captures as inputs.
pub fn freeze(recorded: &Subprogram) -> FrozenProgram {
    let program = recorded.program();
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

pub fn entries<S: TestScalar>(len: usize, seed: u64) -> Data {
    vector::<S>(len, seed).iter().map(|x| x.to_c()).collect()
}

pub fn scalars<S: TestScalar>(data: &[Complex64]) -> Vec<S> {
    data.iter().map(|&x| S::from_c(x)).collect()
}

pub fn zeros(len: usize) -> Data {
    vec![Complex64::ZERO; len]
}

pub fn moved(point: &[Data], direction: &[Data], step: f64) -> Vec<Data> {
    let pairs = point.iter().zip(direction);
    pairs
        .map(|(p, d)| p.iter().zip(d).map(|(p, d)| p + d * step).collect())
        .collect()
}

/// `⟨u, v⟩`, conjugating `u`.
pub fn inner(u: &[Data], v: &[Data]) -> Complex64 {
    let pairs = u.iter().flatten().zip(v.iter().flatten());
    pairs.map(|(u, v)| u.conj() * v).sum()
}

#[track_caller]
pub fn assert_close(actual: &[Data], expected: &[Data], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (k, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.len(), expected.len(), "#{k}");
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).norm() <= tolerance, "#{k}: {a} is not {e}");
        }
    }
}

/// Runs `program` on a serial CPU engine, with the operations of this crate and of tenferro-linalg.
pub fn run(program: &FrozenProgram, inputs: &[Tensor]) -> tenferro_runtime::Result<Vec<Tensor>> {
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let id = tenferro_cpu::runtime_engine_id().unwrap();
    for module in [
        tenferro_krylov::extension_module::<CpuEngine>(id.clone()).unwrap(),
        tenferro_linalg::extension_module::<CpuEngine>(id).unwrap(),
    ] {
        builder.install_extension_module(module).unwrap();
    }
    let runtime = builder.build().unwrap();
    let reads: Vec<_> = inputs.iter().map(TensorRead::from_tensor).collect();
    let compiled = GraphCompiler::new().compile_frozen_program(program)?;
    let prepared = runtime.prepare(&compiled, &reads, &[engine.target()])?;
    let outputs = runtime.run(&mut [&mut engine], &prepared, &reads)?;
    outputs
        .into_iter()
        .map(|output| Ok(output.into_tensor(&mut engine)?))
        .collect()
}

pub fn values<S: TestScalar>(tensor: &Tensor) -> Data {
    let values = tensor.as_slice::<S>().unwrap();
    values.iter().map(|x| x.to_c()).collect()
}

/// The krylov error inside a failed run.
pub fn krylov_error(error: &tenferro_runtime::Error) -> &Error {
    error
        .source()
        .and_then(|source| source.downcast_ref::<Error>())
        .unwrap_or_else(|| panic!("no tenferro_krylov::Error in {error:?}"))
}

/// Each test as `real::name` for `f64` and `complex::name` for `Complex64`.
macro_rules! real_and_complex {
    ($($name:ident),* $(,)?) => {
        mod real {
            $(#[test] fn $name() { super::$name::<f64>(); })*
        }
        mod complex {
            $(#[test] fn $name() { super::$name::<num_complex::Complex64>(); })*
        }
    };
}
pub(crate) use real_and_complex;
