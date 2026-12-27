// The NN extensions lower to primitive standard ops (tensor4all/tenferro-rs#3183,
// D6 of tensor4all/tenferro-rs#3181). Exercise the traced nodes through
// `tenferro-xla` as well as checking the standard graphs.
//
// Every assertion is exact on fixed inputs: the op sequence, the constant
// bytes, the broadcast shapes, the StableHLO op sequence and the values of an
// in-test evaluation of the lowered graph.

use computegraph::graph::{Graph, GraphBuilder};
use computegraph::types::{ValueKey, ValueRef};
use tenferro_cpu::CpuEngine;
use tenferro_nn::{gelu_tanh, silu, GeluTanh, NnOps};
use tenferro_runtime::extension::{ExtensionOp, ExtensionStandardLowering, SymDim};
use tenferro_runtime::{
    DType, DimExpr, GraphCompiler, StdTensorOp, Tensor, TensorInputKey, TraceContext,
};

const CUBIC: f64 = 0.044_715;
const SQRT_2_OVER_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;

/// Lower `GeluTanh` for one input of `dtype` and `shape` into a built graph.
fn lowered(dtype: DType, shape: &[usize]) -> Graph<StdTensorOp> {
    let mut builder = GraphBuilder::<StdTensorOp>::new();
    let x = builder.add_input(TensorInputKey::User { id: 0 });
    let shape: Vec<SymDim> = shape.iter().copied().map(SymDim::from).collect();
    let outcome = GeluTanh
        .lower_to_standard_ops(&mut builder, &[ValueRef::Local(x)], &[dtype], &[&shape])
        .expect("gelu_tanh lowers");
    let ExtensionStandardLowering::Lowered(outputs) = outcome else {
        panic!("gelu_tanh lowering is supported for a static shape");
    };
    assert_eq!(outputs.len(), 1);
    let ValueRef::Local(output) = outputs[0] else {
        panic!("gelu_tanh lowering returned an external output");
    };
    builder.set_outputs(vec![output]);
    builder.build()
}

/// The op names of `graph` in emission order, with constants and broadcast
/// targets spelled out.
fn op_names(graph: &Graph<StdTensorOp>) -> Vec<String> {
    graph
        .operations()
        .iter()
        .map(|node| match &node.operation {
            StdTensorOp::Constant { dtype, bytes } => {
                let value = match dtype {
                    DType::F64 => f64::from_le_bytes(bytes.as_slice().try_into().unwrap()),
                    DType::F32 => {
                        f64::from(f32::from_le_bytes(bytes.as_slice().try_into().unwrap()))
                    }
                    other => panic!("unexpected constant dtype {other:?}"),
                };
                format!("Constant({dtype:?}, {value:e})")
            }
            StdTensorOp::BroadcastInDim { shape, dims } => {
                assert!(dims.is_empty(), "a scalar broadcast maps no axes");
                let extents: Vec<usize> = shape
                    .iter()
                    .map(|dim| match dim {
                        DimExpr::Const(extent) => *extent,
                        other => panic!("broadcast target {other:?} is not static"),
                    })
                    .collect();
                format!("BroadcastInDim{extents:?}")
            }
            StdTensorOp::Mul => "Mul".into(),
            StdTensorOp::Add => "Add".into(),
            StdTensorOp::Tanh => "Tanh".into(),
            other => panic!("non-primitive op in the gelu_tanh lowering: {other:?}"),
        })
        .collect()
}

/// Evaluate `graph` elementwise on `x` (every value has the input's shape or
/// is a scalar constant), rounding each op to `T` like a kernel of that dtype.
fn evaluate<T>(graph: &Graph<StdTensorOp>, x: &[T]) -> Vec<T>
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T> + Tanh + FromLe,
{
    let mut values: Vec<Option<Vec<T>>> = vec![None; graph.values().len()];
    values[graph.inputs()[0]] = Some(x.to_vec());
    let read = |values: &Vec<Option<Vec<T>>>, input: &ValueRef<StdTensorOp>| -> Vec<T> {
        let ValueRef::Local(id) = input else {
            panic!("external input")
        };
        values[*id].clone().expect("operand evaluated before use")
    };
    for node in graph.operations() {
        let out = match &node.operation {
            StdTensorOp::Constant { bytes, .. } => vec![T::from_le(bytes)],
            StdTensorOp::BroadcastInDim { .. } => vec![read(&values, &node.inputs[0])[0]; x.len()],
            StdTensorOp::Tanh => read(&values, &node.inputs[0])
                .into_iter()
                .map(Tanh::tanh)
                .collect(),
            op @ (StdTensorOp::Mul | StdTensorOp::Add) => {
                let lhs = read(&values, &node.inputs[0]);
                let rhs = read(&values, &node.inputs[1]);
                assert_eq!(lhs.len(), rhs.len(), "binary operands share one shape");
                lhs.into_iter()
                    .zip(rhs)
                    .map(|(a, b)| {
                        if matches!(op, StdTensorOp::Mul) {
                            a * b
                        } else {
                            a + b
                        }
                    })
                    .collect()
            }
            other => panic!("unexpected op {other:?}"),
        };
        values[node.outputs[0]] = Some(out);
    }
    values[graph.outputs()[0]]
        .clone()
        .expect("output evaluated")
}

trait Tanh {
    fn tanh(self) -> Self;
}
impl Tanh for f64 {
    fn tanh(self) -> Self {
        f64::tanh(self)
    }
}
impl Tanh for f32 {
    fn tanh(self) -> Self {
        f32::tanh(self)
    }
}

trait FromLe {
    fn from_le(bytes: &[u8]) -> Self;
}
impl FromLe for f64 {
    fn from_le(bytes: &[u8]) -> Self {
        f64::from_le_bytes(bytes.try_into().unwrap())
    }
}
impl FromLe for f32 {
    fn from_le(bytes: &[u8]) -> Self {
        f32::from_le_bytes(bytes.try_into().unwrap())
    }
}

const X: [f64; 8] = [-3.0, -1.0, -0.5, 0.0, 0.25, 1.0, 2.0, 5.0];

#[test]
fn gelu_tanh_lowers_to_primitive_ops_in_core_order() {
    let graph = lowered(DType::F64, &[2, 4]);
    let expected: Vec<String> = [
        "Mul".to_string(),
        "Mul".into(),
        format!("Constant(F64, {CUBIC:e})"),
        "BroadcastInDim[2, 4]".into(),
        "Mul".into(),
        "Add".into(),
        format!("Constant(F64, {SQRT_2_OVER_PI:e})"),
        "BroadcastInDim[2, 4]".into(),
        "Mul".into(),
        "Tanh".into(),
        "Constant(F64, 1e0)".into(),
        "BroadcastInDim[2, 4]".into(),
        "Add".into(),
        "Mul".into(),
        "Constant(F64, 5e-1)".into(),
        "BroadcastInDim[2, 4]".into(),
        "Mul".into(),
    ]
    .into();
    assert_eq!(op_names(&graph), expected);
}

#[test]
fn gelu_tanh_lowering_of_a_scalar_emits_no_broadcast() {
    let names = op_names(&lowered(DType::F64, &[]));
    assert_eq!(names.len(), 13);
    assert!(names.iter().all(|name| !name.starts_with("BroadcastInDim")));
}

#[test]
fn gelu_tanh_lowering_rounds_f32_constants_once() {
    let graph = lowered(DType::F32, &[3]);
    let constants: Vec<Vec<u8>> = graph
        .operations()
        .iter()
        .filter_map(|node| match &node.operation {
            StdTensorOp::Constant { dtype, bytes } => {
                assert_eq!(*dtype, DType::F32);
                Some(bytes.clone())
            }
            _ => None,
        })
        .collect();
    let expected: Vec<Vec<u8>> = [CUBIC as f32, SQRT_2_OVER_PI as f32, 1.0, 0.5]
        .iter()
        .map(|value| value.to_le_bytes().to_vec())
        .collect();
    assert_eq!(constants, expected);
}

#[test]
fn gelu_tanh_lowering_rejects_bad_metadata_and_defers_symbolic_shapes() {
    let mut builder = GraphBuilder::<StdTensorOp>::new();
    let x = ValueRef::Local(builder.add_input(TensorInputKey::User { id: 0 }));
    let static_shape = [SymDim::from(2_usize)];

    let symbolic = [SymDim::tensor_axis(0, 0)];
    let outcome = GeluTanh
        .lower_to_standard_ops(
            &mut builder,
            std::slice::from_ref(&x),
            &[DType::F64],
            &[&symbolic],
        )
        .expect("a symbolic shape is a capability miss, not an error");
    assert_eq!(outcome, ExtensionStandardLowering::Unsupported);

    let err = GeluTanh
        .lower_to_standard_ops(
            &mut builder,
            std::slice::from_ref(&x),
            &[DType::I64],
            &[&static_shape],
        )
        .unwrap_err();
    assert!(err.to_string().contains("F32 and F64"), "{err}");

    let err = GeluTanh
        .lower_to_standard_ops(
            &mut builder,
            &[x.clone(), x],
            &[DType::F64],
            &[&static_shape],
        )
        .unwrap_err();
    assert!(err.to_string().contains("expects 1 input"), "{err}");
}

/// The lowered graph computes the formula in the core op order, bit for bit,
/// and agrees with the extension's own kernel.
#[test]
fn lowered_gelu_tanh_values_match_the_formula_exactly() {
    let graph = lowered(DType::F64, &[X.len()]);
    let got = evaluate(&graph, &X);
    let formula: Vec<f64> = X
        .iter()
        .map(|&x| (x * (1.0 + ((x + (x * x * x) * CUBIC) * SQRT_2_OVER_PI).tanh())) * 0.5)
        .collect();
    assert_eq!(got, formula);
    // Fixed reference points: gelu_tanh(0) = 0 and gelu_tanh(1).
    assert_eq!(got[3], 0.0);
    assert!((got[5] - 0.841_191_990_608_276_8).abs() <= 1e-15);

    let input = Tensor::from_vec_col_major(vec![X.len()], X.to_vec()).unwrap();
    let kernel = input.gelu_tanh(&mut CpuEngine::serial()).unwrap();
    for (lowered, kernel) in got.iter().zip(kernel.as_slice::<f64>().unwrap()) {
        assert!(
            (lowered - kernel).abs() <= 4.0 * f64::EPSILON * kernel.abs().max(1.0),
            "lowered {lowered} vs kernel {kernel}"
        );
    }

    let graph = lowered(DType::F32, &[X.len()]);
    let x32: Vec<f32> = X.iter().map(|&x| x as f32).collect();
    let got = evaluate(&graph, &x32);
    let (c, k) = (CUBIC as f32, SQRT_2_OVER_PI as f32);
    let formula: Vec<f32> = x32
        .iter()
        .map(|&x| (x * (1.0 + ((x + (x * x * x) * c) * k).tanh())) * 0.5)
        .collect();
    assert_eq!(got, formula);
}

/// StableHLO op names of a lowered module, in order, without the `func`
/// scaffolding.
fn stablehlo_ops(module: &str) -> Vec<String> {
    module
        .lines()
        .filter_map(|line| {
            let start = line.find("stablehlo.")?;
            let name: String = line[start..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '_')
                .collect();
            Some(name.trim_start_matches("stablehlo.").to_string())
        })
        .filter(|name| name != "return")
        .collect()
}

fn stablehlo_of(
    build: impl FnOnce(&tenferro_runtime::TracedTensor) -> tenferro_runtime::TracedTensor,
) -> Vec<String> {
    stablehlo_for(DType::F64, &[4, 8], build)
}

fn stablehlo_for(
    dtype: DType,
    shape: &[usize],
    build: impl FnOnce(&tenferro_runtime::TracedTensor) -> tenferro_runtime::TracedTensor,
) -> Vec<String> {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(dtype, shape).unwrap();
    let y = build(&x);
    let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();
    let module = tenferro_xla::lower_compiled_to_stablehlo(&program).unwrap();
    stablehlo_ops(module.as_str())
}

#[test]
fn xla_lowers_the_silu_extension_through_standard_ops() {
    for dtype in [DType::F32, DType::F64] {
        for shape in [&[4, 8][..], &[]] {
            let ops = stablehlo_for(dtype, shape, |x| silu(x).unwrap());
            // Two bounded exponentials share one zero. Only non-scalars
            // need to broadcast that zero to the input shape.
            let mut expected = vec!["negate", "constant"];
            if !shape.is_empty() {
                expected.push("broadcast_in_dim");
            }
            expected.extend([
                "maximum",
                "negate",
                "exponential",
                "maximum",
                "negate",
                "exponential",
                "add",
                "divide",
                "multiply",
            ]);
            assert_eq!(ops, expected, "{dtype:?} {shape:?}");
        }
    }
}

/// The unfused kernel count of a module: every StableHLO op except
/// `constant` (the count of tenferro-rs PR #3302's `count_unfused_stablehlo_ops`).
fn unfused_kernels(ops: &[String]) -> usize {
    ops.iter().filter(|op| *op != "constant").count()
}

#[test]
fn xla_lowers_the_gelu_tanh_extension_through_standard_ops() {
    let extension = stablehlo_of(|x| gelu_tanh(x).unwrap());
    // The graph compiler schedules the `1` splat first; the arithmetic order
    // is the lowering's.
    let expected = [
        "constant",
        "broadcast_in_dim",
        "multiply",
        "multiply",
        "constant",
        "broadcast_in_dim",
        "multiply",
        "add",
        "constant",
        "broadcast_in_dim",
        "multiply",
        "tanh",
        "add",
        "multiply",
        "constant",
        "broadcast_in_dim",
        "multiply",
    ];
    assert_eq!(extension, expected);
    assert_eq!(unfused_kernels(&extension), 13);

    // The arithmetic is the core `GeluTanh` lowering's, op for op; the core
    // lowering splats its constants at full shape instead of broadcasting.
    let core = stablehlo_of(|x| x.gelu_tanh().unwrap());
    let arithmetic = |ops: &[String]| -> Vec<String> {
        ops.iter()
            .filter(|op| *op != "constant" && *op != "broadcast_in_dim")
            .cloned()
            .collect()
    };
    assert_eq!(arithmetic(&extension), arithmetic(&core));
    assert_eq!(unfused_kernels(&core), 9);
}

#[test]
fn xla_lowers_a_chain_of_gelu_tanh_extensions() {
    // Two NN extension nodes and a core op in one program: every node lowers.
    let ops = stablehlo_of(|x| gelu_tanh(&gelu_tanh(x).unwrap()).unwrap().neg().unwrap());
    assert_eq!(unfused_kernels(&ops), 2 * 13 + 1);
    assert_eq!(ops.last().map(String::as_str), Some("negate"));
    assert_eq!(ops.iter().filter(|op| *op == "tanh").count(), 2);
}

#[test]
fn lowered_graph_reads_only_the_extension_input() {
    let graph = lowered(DType::F64, &[2]);
    assert_eq!(graph.inputs().len(), 1);
    let key = &graph.values()[graph.inputs()[0]].key;
    assert!(matches!(
        key,
        ValueKey::Input(TensorInputKey::User { id: 0 })
    ));
}
