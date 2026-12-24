//! Autodiff checks for the five special-function tensor ops.
//!
//! Derivative references are closed forms (`lgamma' = digamma`,
//! `digamma' = trigamma`, `polygamma(n)' = polygamma(n + 1)`, the scaled
//! Bessel derivative chain) evaluated from the committed mpmath tables in
//! `crates/tsci-specials/tests/data/` and the exact constants `pi^2/6`,
//! `pi^2/2`, `-2 zeta(3)`, `pi^4/15` and `1/2` at zero.

use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use tenferro_ad::extension::ExtensionOp;
use tenferro_ad::semantic_extension::{AdValue, ResidualSpec};
use tenferro_ad::{AdContext, EagerRuntime};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::ExtensionShapeContext;
use tenferro_runtime::program::{ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    DType, DimExpr, ExecutionEngine, GraphCompiler, Runtime, SymDim, TraceContext, TracedTensor,
};
use tenferro_special::{semantic_ad_rules, EagerSpecialOps, SpecialOp, TracedSpecialOps};
use tenferro_tensor::Tensor;

fn ad_context() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap()
}

fn cpu_runtime_with_special(engine: &CpuEngine) -> Runtime {
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            tenferro_special::extension_module::<CpuEngine>(
                tenferro_cpu::runtime_engine_id().unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    builder.build().unwrap()
}

fn run_traced(output: &TracedTensor) -> Tensor {
    let program = GraphCompiler::new().compile(&[output], &[]).unwrap();
    let mut engine = CpuEngine::serial();
    let runtime = cpu_runtime_with_special(&engine);
    let prepared = runtime.prepare(&program, &[], &[engine.target()]).unwrap();
    let out = runtime
        .run(
            &mut [&mut engine as &mut dyn ExecutionEngine],
            &prepared,
            &[],
        )
        .unwrap()
        .pop()
        .unwrap();
    out.into_tensor(&mut engine).unwrap()
}

fn apply_traced(op: SpecialOp, x: &TracedTensor) -> TracedTensor {
    match op {
        SpecialOp::Lgamma => x.lgamma().unwrap(),
        SpecialOp::Digamma => x.digamma().unwrap(),
        SpecialOp::Polygamma(n) => x.polygamma(n).unwrap(),
        SpecialOp::I0e => x.i0e().unwrap(),
        SpecialOp::I1e => x.i1e().unwrap(),
    }
}

fn apply_eager(
    session: &mut tenferro_ad::EagerSession<'_>,
    op: SpecialOp,
    x: &tenferro_ad::EagerTensor,
) -> tenferro_ad::EagerTensor {
    match op {
        SpecialOp::Lgamma => session.lgamma(x).unwrap(),
        SpecialOp::Digamma => session.digamma(x).unwrap(),
        SpecialOp::Polygamma(n) => session.polygamma(n, x).unwrap(),
        SpecialOp::I0e => session.i0e(x).unwrap(),
        SpecialOp::I1e => session.i1e(x).unwrap(),
    }
}

fn assert_close(actual: &[f64], expected: &[f64], atol: f64, rtol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let bound = atol + rtol * e.abs();
        assert!(
            (a - e).abs() <= bound,
            "{what}[{index}]: actual={a}, expected={e}, error={:e}, bound={bound:e}",
            (a - e).abs()
        );
    }
}

/// Check JVP and VJP on a vector `x` with tangent/cotangent of ones against
/// the analytic derivative.
fn check_traced_ad(
    op: SpecialOp,
    x_values: &[f64],
    expected_derivative: &[f64],
    atol: f64,
    rtol: f64,
) {
    let ad = ad_context();
    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![x_values.len()], x_values.to_vec())
        .unwrap();
    let dx = trace
        .from_vec_col_major(vec![x_values.len()], vec![1.0_f64; x_values.len()])
        .unwrap();
    let y = apply_traced(op, &x);
    let cotangent = trace
        .from_vec_col_major(vec![x_values.len()], vec![1.0_f64; x_values.len()])
        .unwrap();

    let jvp = run_traced(&ad.jvp(&y, &x, &dx).unwrap());
    let vjp = run_traced(&ad.vjp(&y, &x, &cotangent).unwrap());
    assert_close(
        jvp.as_slice::<f64>().unwrap(),
        expected_derivative,
        atol,
        rtol,
        &format!("{op:?} jvp"),
    );
    assert_close(
        vjp.as_slice::<f64>().unwrap(),
        expected_derivative,
        atol,
        rtol,
        &format!("{op:?} vjp"),
    );
}

#[test]
fn lgamma_derivative_is_digamma() {
    check_traced_ad(
        SpecialOp::Lgamma,
        &[0.5, 2.0],
        &[-1.9635100260214235, 0.42278433509846713],
        1e-15,
        2e-15,
    );
}

#[test]
fn digamma_derivative_is_trigamma() {
    let pi2_over_6 = core::f64::consts::PI.powi(2) / 6.0;
    check_traced_ad(
        SpecialOp::Digamma,
        &[1.0, 2.0],
        &[pi2_over_6, pi2_over_6 - 1.0],
        1e-15,
        2e-15,
    );
}

#[test]
fn polygamma_derivative_increments_the_order() {
    check_traced_ad(
        SpecialOp::Polygamma(2),
        &[0.5, 1.0],
        &[97.40909103400244, 6.493939402266829],
        1e-15,
        5e-13,
    );
}

#[test]
fn i0e_derivative_uses_i1e_i0e_and_sign() {
    check_traced_ad(
        SpecialOp::I0e,
        &[0.5, 1.0],
        &[-0.4886144672642784, -0.257849192243932],
        1e-15,
        2e-15,
    );
}

#[test]
fn i1e_derivative_uses_i0e_i1e_and_sign() {
    check_traced_ad(
        SpecialOp::I1e,
        &[0.5, 1.0],
        &[0.175_772_860_894_535, 0.04993877689422355],
        1e-15,
        2e-15,
    );
}

#[test]
fn i1e_derivative_has_removable_limit_half_at_zero() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![0.0_f64, -0.0])
        .unwrap();
    let dx = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 1.0])
        .unwrap();
    let y = x.i1e().unwrap();
    let cotangent = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 1.0])
        .unwrap();
    let jvp = run_traced(&ad.jvp(&y, &x, &dx).unwrap());
    let vjp = run_traced(&ad.vjp(&y, &x, &cotangent).unwrap());
    assert_eq!(jvp.as_slice::<f64>().unwrap(), &[0.5, 0.5]);
    assert_eq!(vjp.as_slice::<f64>().unwrap(), &[0.5, 0.5]);
}

#[test]
fn stated_chain_composes_in_higher_order_traced_ad() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(vec![], vec![1.0_f64]).unwrap();

    // lgamma' = digamma, lgamma'' = trigamma(1) = pi^2/6.
    let g1 = ad.grad(&x.lgamma().unwrap(), &x).unwrap();
    let g2 = ad.grad(&g1, &x).unwrap();
    let value = run_traced(&g2);
    assert_close(
        value.as_slice::<f64>().unwrap(),
        &[core::f64::consts::PI.powi(2) / 6.0],
        1e-15,
        2e-15,
        "lgamma second derivative",
    );

    // digamma'' at 1 = polygamma(2, 1) = -2 zeta(3).
    let g1 = ad.grad(&x.digamma().unwrap(), &x).unwrap();
    let g2 = ad.grad(&g1, &x).unwrap();
    let value = run_traced(&g2);
    assert_close(
        value.as_slice::<f64>().unwrap(),
        &[-2.4041138063191885],
        1e-15,
        5e-13,
        "digamma second derivative",
    );

    // polygamma(2)' = polygamma(3); at 1 this is 6 zeta(4) = pi^4/15.
    let g1 = ad.grad(&x.polygamma(2).unwrap(), &x).unwrap();
    let value = run_traced(&g1);
    assert_close(
        value.as_slice::<f64>().unwrap(),
        &[6.493939402266829],
        1e-15,
        5e-13,
        "polygamma(2) derivative",
    );
}

#[test]
fn i1e_derivative_limit_is_half_in_f32() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![0.0_f32, -0.0])
        .unwrap();
    let dx = trace
        .from_vec_col_major(vec![2], vec![1.0_f32, 1.0])
        .unwrap();
    let y = x.i1e().unwrap();
    let cotangent = trace
        .from_vec_col_major(vec![2], vec![1.0_f32, 1.0])
        .unwrap();
    let jvp = run_traced(&ad.jvp(&y, &x, &dx).unwrap());
    let vjp = run_traced(&ad.vjp(&y, &x, &cotangent).unwrap());
    assert_eq!(jvp.as_slice::<f32>().unwrap(), &[0.5, 0.5]);
    assert_eq!(vjp.as_slice::<f32>().unwrap(), &[0.5, 0.5]);
}

#[test]
fn i1e_derivative_is_accurate_at_subnormal_arguments() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let x32 = f32::from_bits(1);
    let x = trace.from_vec_col_major(vec![2], vec![x32, -x32]).unwrap();
    let dx = trace
        .from_vec_col_major(vec![2], vec![1.0_f32, 1.0])
        .unwrap();
    let y = x.i1e().unwrap();
    let cotangent = trace
        .from_vec_col_major(vec![2], vec![1.0_f32, 1.0])
        .unwrap();
    let jvp = run_traced(&ad.jvp(&y, &x, &dx).unwrap());
    let vjp = run_traced(&ad.vjp(&y, &x, &cotangent).unwrap());
    assert_eq!(jvp.as_slice::<f32>().unwrap(), &[0.5, 0.5]);
    assert_eq!(vjp.as_slice::<f32>().unwrap(), &[0.5, 0.5]);
}

#[test]
fn eager_vjp_uses_the_same_rules() {
    let ad = ad_context();
    let runtime = EagerRuntime::with_ad_context(&ad).unwrap();
    let mut engine = CpuEngine::serial();
    let x_values = [0.5_f64, 1.0];
    let x = runtime
        .variable_from(Tensor::from_vec_col_major(vec![2], x_values.to_vec()).unwrap())
        .unwrap();
    let seed = runtime
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let expected = [
        (
            SpecialOp::Lgamma,
            vec![-1.9635100260214235, -core::f64::consts::EULER_GAMMA],
        ),
        (
            SpecialOp::Digamma,
            vec![
                core::f64::consts::PI.powi(2) / 2.0,
                core::f64::consts::PI.powi(2) / 6.0,
            ],
        ),
        (
            SpecialOp::Polygamma(2),
            vec![97.40909103400244, 6.493939402266829],
        ),
        (
            SpecialOp::I0e,
            vec![-0.4886144672642784, -0.257849192243932],
        ),
        (
            SpecialOp::I1e,
            vec![0.175_772_860_894_535, 0.04993877689422355],
        ),
    ];
    for (op, derivative) in expected {
        let y = runtime
            .with_eager_session(&mut engine, |s| {
                Ok::<_, tenferro_ad::Error>(apply_eager(s, op, &x))
            })
            .unwrap();
        let grad = runtime
            .with_eager_session(&mut engine, |s| s.vjp(&y, &x, &seed))
            .unwrap();
        let values = grad.value().unwrap();
        let values = values.as_slice::<f64>().unwrap();
        assert_close(
            values,
            &derivative,
            1e-15,
            5e-13,
            &format!("eager {op:?} vjp"),
        );
    }
}

#[derive(Debug)]
struct UnknownSpecialPayload;

impl ExtensionOp for UnknownSpecialPayload {
    fn family_id(&self) -> &'static str {
        tenferro_special::SPECIAL_EXTENSION_FAMILY_ID
    }

    fn payload_hash(&self, _hasher: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(Self)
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
}

#[test]
fn residual_mask_declares_output_zero_only_for_ops_that_read_it() {
    let rules = semantic_ad_rules().unwrap();
    let family = tenferro_special::SPECIAL_EXTENSION_FAMILY_ID;
    let vjp_rule = rules.lookup_primal_vjp(family).unwrap();
    let transpose_rule = rules.lookup_linear_transpose(family).unwrap();

    let expected_family_mask = ResidualSpec::input(0).with_output(0);
    assert_eq!(vjp_rule.residual_mask(), expected_family_mask);
    assert_eq!(transpose_rule.residual_mask(), expected_family_mask);
    assert_eq!(
        vjp_rule.residual_mask_for_op(&UnknownSpecialPayload),
        expected_family_mask
    );
    assert_eq!(
        transpose_rule.residual_mask_for_op(&UnknownSpecialPayload),
        expected_family_mask
    );
    assert_ne!(
        vjp_rule.residual_mask_for_op(&SpecialOp::Lgamma),
        vjp_rule.residual_mask_for_op(&SpecialOp::I0e)
    );
    assert_ne!(
        transpose_rule.residual_mask_for_op(&SpecialOp::Lgamma),
        transpose_rule.residual_mask_for_op(&SpecialOp::I0e)
    );

    for (op, reads_output) in [
        (SpecialOp::Lgamma, false),
        (SpecialOp::Digamma, false),
        (SpecialOp::Polygamma(0), false),
        (SpecialOp::Polygamma(2), false),
        (SpecialOp::I0e, true),
        (SpecialOp::I1e, true),
    ] {
        for (role, mask) in [
            ("primal_vjp", vjp_rule.residual_mask_for_op(&op)),
            ("linear_transpose", transpose_rule.residual_mask_for_op(&op)),
        ] {
            assert!(mask.declares_input(0), "{role} {op:?}");
            assert_eq!(mask.declares_output(0), reads_output, "{role} {op:?}");
        }

        let shape = || ProgramInputSpec::new(DType::F64, [DimExpr::Const(2)]);
        let mut source_builder = SemanticProgramBuilder::new();
        let source_x = source_builder.input(shape()).unwrap();
        let source_y = source_builder
            .add_extension(Arc::new(op), &[source_x])
            .unwrap()[0];
        let source = source_builder.finish(&[source_y]).unwrap();
        let operation = source.program.operations().next().unwrap();

        // Dispatch applies the per-op mask, so a rule that read an undeclared
        // output would fail here.
        for role in ["primal_vjp", "linear_transpose"] {
            let mut builder = SemanticProgramBuilder::new();
            let x = builder.input(shape()).unwrap();
            let saved_y = builder.input(shape()).unwrap();
            let seed = builder.input(shape()).unwrap();
            let cotangent = if role == "primal_vjp" {
                rules
                    .primal_vjp_operation(
                        operation,
                        &[x],
                        &[saved_y],
                        &[AdValue::Value(seed)],
                        &[true],
                        &mut builder,
                    )
                    .unwrap()
            } else {
                rules
                    .linear_transpose_operation(
                        operation,
                        &[x],
                        &[saved_y],
                        &[AdValue::Value(seed)],
                        &[true],
                        &[],
                        &mut builder,
                    )
                    .unwrap()
            };
            let AdValue::Value(cotangent) = cotangent[0] else {
                panic!("{role} for {op:?} returned no cotangent");
            };
            let derived = builder.finish(&[cotangent]).unwrap();
            let operations: Vec<_> = derived.program.operations().collect();
            assert_eq!(
                operations
                    .iter()
                    .any(|operation| operation.inputs().contains(&saved_y)),
                reads_output,
                "{role} for {op:?}: use of the saved primal output 0"
            );
            assert!(
                operations
                    .iter()
                    .any(|operation| operation.inputs().contains(&x)),
                "{role} for {op:?} must read the declared primal input 0"
            );
            assert!(
                operations.iter().all(|operation| {
                    !matches!(
                        operation.op(),
                        tenferro_runtime::program::SemanticOpRef::Extension(extension)
                            if extension.family_id() == family && extension.payload_eq(&op)
                    )
                }),
                "{role} for {op:?} must not re-emit its own op"
            );
        }
    }
}
