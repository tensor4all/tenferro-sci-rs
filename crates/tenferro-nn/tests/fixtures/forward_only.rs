use tenferro_cpu::CpuEngine;
use tenferro_nn::NnOps;
use tenferro_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Tensor::from_vec_col_major(vec![3], vec![-1.0_f64, 0.0, 1.0])?;
    let y = x.gelu_tanh(&mut CpuEngine::serial())?;
    let values = y.as_slice::<f64>()?;
    let expected = [-0.15880800939172324, 0.0, 0.8411919906082768];
    assert_eq!(values.len(), expected.len());
    for (&actual, expected) in values.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-15, "{actual} != {expected}");
    }
    println!("gelu_tanh: {values:?}");
    Ok(())
}
