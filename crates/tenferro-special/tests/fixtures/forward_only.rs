use tenferro_cpu::CpuEngine;
use tenferro_special::SpecialOps;
use tenferro_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Tensor::from_vec_col_major(vec![2], vec![0.5_f64, 1.0])?;
    let y = x.lgamma(&mut CpuEngine::serial())?;
    let values = y.as_slice::<f64>()?;
    let expected = [0.5723649429247001, 0.0];
    assert_eq!(values.len(), expected.len());
    for (&actual, expected) in values.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-15, "{actual} != {expected}");
    }
    println!("lgamma: {values:?}");
    Ok(())
}
