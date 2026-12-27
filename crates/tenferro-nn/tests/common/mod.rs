//! Standard-op graph checks shared by the activation tests.

use std::ops::{Add, Div, Mul, Neg};

use computegraph::graph::{Graph, GraphBuilder};
use computegraph::types::ValueRef;
use tenferro_runtime::extension::{ExtensionOp, ExtensionStandardLowering, SymDim};
use tenferro_runtime::{DType, DimExpr, StdTensorOp, TensorInputKey};
use tenferro_tensor::TensorScalar;

pub fn lowered(op: &dyn ExtensionOp, dtype: DType, shape: &[usize]) -> Graph<StdTensorOp> {
    let mut builder = GraphBuilder::<StdTensorOp>::new();
    let x = builder.add_input(TensorInputKey::User { id: 0 });
    let shape: Vec<SymDim> = shape.iter().copied().map(SymDim::from).collect();
    let outcome = op
        .lower_to_standard_ops(&mut builder, &[ValueRef::Local(x)], &[dtype], &[&shape])
        .expect("valid activation metadata");
    let ExtensionStandardLowering::Lowered(outputs) = outcome else {
        panic!("{} must lower for static shapes", op.family_id());
    };
    let [ValueRef::Local(output)] = outputs.as_slice() else {
        panic!("expected one local output for {}", op.family_id());
    };
    builder.set_outputs(vec![*output]);
    builder.build()
}

pub trait TestFloat:
    TensorScalar
    + PartialOrd
    + Add<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn from_le(bytes: &[u8]) -> Self;
    fn tanh(self) -> Self;
    fn exp(self) -> Self;
}

macro_rules! test_float {
    ($ty:ty) => {
        impl TestFloat for $ty {
            fn from_le(bytes: &[u8]) -> Self {
                Self::from_le_bytes(bytes.try_into().unwrap())
            }
            fn tanh(self) -> Self {
                self.tanh()
            }
            fn exp(self) -> Self {
                self.exp()
            }
        }
    };
}
test_float!(f32);
test_float!(f64);

/// Evaluate each primitive at the input precision. An activation has one
/// input and every intermediate is either a scalar or has the input shape.
pub fn evaluate<T: TestFloat>(graph: &Graph<StdTensorOp>, x: &[T]) -> Vec<T> {
    let mut values: Vec<Option<Vec<T>>> = vec![None; graph.values().len()];
    values[graph.inputs()[0]] = Some(x.to_vec());
    for node in graph.operations() {
        let read = |index: usize| {
            let ValueRef::Local(id) = node.inputs[index] else {
                panic!("external input")
            };
            values[id].as_deref().expect("operand evaluated before use")
        };
        let out = match &node.operation {
            StdTensorOp::Constant { dtype, bytes } => {
                assert_eq!(*dtype, T::dtype());
                vec![T::from_le(bytes)]
            }
            StdTensorOp::BroadcastInDim { shape, dims } => {
                assert!(dims.is_empty());
                assert_eq!(read(0).len(), 1);
                assert_eq!(shape.as_slice(), &[DimExpr::Const(x.len())]);
                vec![read(0)[0]; x.len()]
            }
            StdTensorOp::Tanh => read(0).iter().copied().map(T::tanh).collect(),
            StdTensorOp::Neg => read(0).iter().copied().map(Neg::neg).collect(),
            StdTensorOp::Exp => read(0).iter().copied().map(T::exp).collect(),
            op
            @ (StdTensorOp::Mul | StdTensorOp::Add | StdTensorOp::Div | StdTensorOp::Maximum) => {
                let (lhs, rhs) = (read(0), read(1));
                assert_eq!(lhs.len(), rhs.len(), "binary operands share one shape");
                lhs.iter()
                    .zip(rhs)
                    .map(|(&a, &b)| match op {
                        StdTensorOp::Mul => a * b,
                        StdTensorOp::Add => a + b,
                        StdTensorOp::Div => a / b,
                        // Unlike f32::max and f64::max, Maximum propagates either NaN.
                        StdTensorOp::Maximum => match a.partial_cmp(&b) {
                            Some(std::cmp::Ordering::Greater) => a,
                            Some(_) => b,
                            None => a + b,
                        },
                        _ => unreachable!(),
                    })
                    .collect()
            }
            other => panic!("unexpected op {other:?}"),
        };
        values[node.outputs[0]] = Some(out);
    }
    let result = values[graph.outputs()[0]].take().expect("output evaluated");
    assert_eq!(result.len(), x.len());
    result
}
