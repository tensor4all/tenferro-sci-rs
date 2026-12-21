//! Einsum-specific StableHLO lowering, PJRT, and OpenXLA execution tests.
//!
//! Migrated from `tensor4all/tenferro-rs` commit
//! `01ed8d9fdd61954125a41f9d9916be4fa46e742f`
//! (`crates/tenferro-xla/tests/integration/{stablehlo_lowering,pjrt_execution,xla_tool_execution}.rs`)
//! per tensor4all/tenferro-rs#2694 step 6, rewritten to depend solely on the
//! public `tenferro-runtime`, `tenferro-tensor`, `tenferro-einsum`, and
//! `tenferro-xla` APIs.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use tenferro_einsum::TracedEinsumOps;
use tenferro_runtime::{CompiledGraph, DType, GraphCompiler, TraceContext};
use tenferro_tensor::Tensor;
use tenferro_xla::{
    lower_compiled_to_stablehlo, lower_to_stablehlo, StableHloModule, XlaExecutor,
    TENFERRO_PJRT_PLUGIN_ENV,
};

const RUN_HLO_MODULE_ENV: &str = "TENFERRO_XLA_RUN_HLO_MODULE";
const RUN_HLO_PLATFORM_ENV: &str = "TENFERRO_XLA_RUN_HLO_PLATFORM";

fn pjrt_env_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn compile_nary_einsum_f64() -> CompiledGraph {
    let trace = TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let mid = trace.input_concrete_shape(DType::F64, &[3, 4]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[4, 2]).unwrap();
    let product = trace.einsum(&[&lhs, &mid, &rhs], "ij,jk,kl->il").unwrap();
    GraphCompiler::new()
        .compile(&[&product], &[&lhs, &mid, &rhs])
        .unwrap()
}

fn compile_nary_einsum_f32(postprocess: bool) -> CompiledGraph {
    let trace = TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F32, &[2, 3]).unwrap();
    let mid = trace.input_concrete_shape(DType::F32, &[3, 4]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F32, &[4, 2]).unwrap();
    let mut output = trace.einsum(&[&lhs, &mid, &rhs], "ij,jk,kl->il").unwrap();
    if postprocess {
        output = output
            .abs()
            .unwrap()
            .sqrt()
            .unwrap()
            .log1p()
            .unwrap()
            .exp()
            .unwrap();
    }
    GraphCompiler::new()
        .compile(&[&output], &[&lhs, &mid, &rhs])
        .unwrap()
}

#[test]
fn lowers_concrete_nary_einsum_via_standard_ops() {
    let program = compile_nary_einsum_f64();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.dot_general"));
    assert_eq!(text.matches("stablehlo.dot_general").count(), 2);
    assert!(!text.contains("tenferro.einsum"));
    assert!(text.contains("-> tensor<2x2xf64>"));
}

#[test]
fn pjrt_einsum_programs_lower_to_stablehlo_without_plugin() {
    let einsum = compile_nary_einsum_f32(false);
    let einsum_module = lower_compiled_to_stablehlo(&einsum).unwrap();
    assert!(einsum_module.as_str().contains("stablehlo.dot_general"));
    assert_eq!(
        einsum_module
            .as_str()
            .matches("stablehlo.dot_general")
            .count(),
        2
    );
    assert!(!einsum_module.as_str().contains("tenferro.einsum"));

    let einsum_post = compile_nary_einsum_f32(true);
    let einsum_post_module = lower_compiled_to_stablehlo(&einsum_post).unwrap();
    assert!(einsum_post_module
        .as_str()
        .contains("stablehlo.dot_general"));
    assert!(einsum_post_module
        .as_str()
        .contains("stablehlo.exponential"));
}

#[test]
fn pjrt_executes_nary_einsum_from_rust_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_nary_einsum_f32(false);

    let lhs_values = vec![1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0];
    let mid_values = vec![
        1.0_f32, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 4.0, 8.0, 12.0,
    ];
    let rhs_values = vec![1.0_f32, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0];
    let lhs_input = Tensor::from_vec_col_major(vec![2, 3], lhs_values.clone()).unwrap();
    let mid_input = Tensor::from_vec_col_major(vec![3, 4], mid_values.clone()).unwrap();
    let rhs_input = Tensor::from_vec_col_major(vec![4, 2], rhs_values.clone()).unwrap();

    let output = executor
        .run_compiled_with_inputs(&program, &[&lhs_input, &mid_input, &rhs_input])
        .unwrap();
    let expected = expected_ij_jk_kl_to_il(&lhs_values, &mid_values, &rhs_values);
    assert_eq!(output.shape(), &[2, 2]);
    assert_close_f32(output.as_slice::<f32>().unwrap(), &expected, 1.0e-4);
}

#[test]
fn pjrt_executes_nary_einsum_plus_elementwise_from_rust_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_nary_einsum_f32(true);

    let lhs_values = vec![1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0];
    let mid_values = vec![
        1.0_f32, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 4.0, 8.0, 12.0,
    ];
    let rhs_values = vec![1.0_f32, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0];
    let lhs_input = Tensor::from_vec_col_major(vec![2, 3], lhs_values.clone()).unwrap();
    let mid_input = Tensor::from_vec_col_major(vec![3, 4], mid_values.clone()).unwrap();
    let rhs_input = Tensor::from_vec_col_major(vec![4, 2], rhs_values.clone()).unwrap();

    let output = executor
        .run_compiled_with_inputs(&program, &[&lhs_input, &mid_input, &rhs_input])
        .unwrap();
    let expected = expected_ij_jk_kl_to_il(&lhs_values, &mid_values, &rhs_values)
        .into_iter()
        .map(|value| value.abs().sqrt().ln_1p().exp())
        .collect::<Vec<_>>();
    assert_eq!(output.shape(), &[2, 2]);
    assert_close_f32(output.as_slice::<f32>().unwrap(), &expected, 1.0e-3);
}

#[test]
fn nary_einsum_extension_stablehlo_executes_with_xla_run_hlo_module_when_configured() {
    let Some(config) = XlaToolConfig::from_env() else {
        return;
    };
    let program = compile_nary_einsum_f32(false);
    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();
    assert_eq!(text.matches("stablehlo.dot_general").count(), 2);
    assert!(!text.contains("tenferro.einsum"));

    run_hlo_module(&config, "tenferro-einsum-xla-nary", &module);
}

fn configured_executor() -> Option<(MutexGuard<'static, ()>, XlaExecutor)> {
    let guard = pjrt_env_lock();
    if std::env::var_os(TENFERRO_PJRT_PLUGIN_ENV).is_none_or(|path| path.is_empty()) {
        assert!(
            std::env::var_os("TENFERRO_REQUIRE_GPU").is_none(),
            "required PJRT execution needs {TENFERRO_PJRT_PLUGIN_ENV}"
        );
        eprintln!("skipping PJRT execution check; set {TENFERRO_PJRT_PLUGIN_ENV}");
        return None;
    }
    Some((guard, XlaExecutor::from_env().unwrap()))
}

struct XlaToolConfig {
    run_hlo_module: PathBuf,
    platform: String,
}

impl XlaToolConfig {
    fn from_env() -> Option<Self> {
        let Some(run_hlo_module) = std::env::var_os(RUN_HLO_MODULE_ENV).map(PathBuf::from) else {
            eprintln!("skipping XLA execution check; set {RUN_HLO_MODULE_ENV} to run_hlo_module");
            return None;
        };
        let platform = std::env::var(RUN_HLO_PLATFORM_ENV).unwrap_or_else(|_| "Host".to_string());
        Some(Self {
            run_hlo_module,
            platform,
        })
    }
}

fn run_hlo_module(config: &XlaToolConfig, prefix: &str, module: &StableHloModule) {
    let module_path = write_temp_stablehlo(prefix, module.as_str());

    let output = Command::new(&config.run_hlo_module)
        .arg(&module_path)
        .arg("--input_format=stablehlo")
        .arg(format!("--platform={}", config.platform))
        .arg("--iterations=1")
        .output()
        .unwrap_or_else(|err| panic!("failed to run {:?}: {err}", config.run_hlo_module));

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "run_hlo_module failed with status {:?}\nstdout:\n{}\nstderr:\n{}\nStableHLO:\n{}",
        output.status,
        stdout,
        stderr,
        module.as_str()
    );
    assert!(
        stderr.contains("Results on") || stderr.contains("Skipping reference runner"),
        "run_hlo_module did not report execution success\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

fn write_temp_stablehlo(prefix: &str, text: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time must be after UNIX_EPOCH")
        .as_nanos();
    path.push(format!("{prefix}-{}-{timestamp}.mlir", std::process::id()));
    std::fs::write(&path, text).unwrap_or_else(|err| {
        panic!(
            "failed to write StableHLO module to {}: {err}",
            display_path(&path)
        )
    });
    path
}

fn display_path(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn expected_ij_jk_kl_to_il(lhs: &[f32], mid: &[f32], rhs: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; 4];
    for i in 0..2 {
        for l in 0..2 {
            let mut sum = 0.0_f32;
            for j in 0..3 {
                for k in 0..4 {
                    let lhs_ij = lhs[i + 2 * j];
                    let mid_jk = mid[j + 3 * k];
                    let rhs_kl = rhs[k + 4 * l];
                    sum += lhs_ij * mid_jk * rhs_kl;
                }
            }
            out[i + 2 * l] = sum;
        }
    }
    out
}

fn assert_close_f32(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let residual = (actual - expected).abs();
        assert!(
            residual <= tolerance,
            "value {index} differs: actual={actual}, expected={expected}, residual={residual}"
        );
    }
}
