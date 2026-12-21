//! Executable source of truth for fragment snippets in `docs/guides/tenferro-fft.md`.

#[test]
fn tenferro_fft_22() -> Result<(), Box<dyn std::error::Error>> {
    // snippet: tenferro_fft_22
    use num_complex::Complex64;
    use tenferro_cpu::CpuEngine;
    use tenferro_fft::FftOps;
    use tenferro_tensor::{Tensor, TensorRead, TensorView, TypedTensorView};

    let mut engine = CpuEngine::serial();
    let x = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    let full = x.fft(&mut engine)?;
    let one_sided = x.rfft(&mut engine)?;
    assert_eq!(full.as_slice::<Complex64>()?[0], Complex64::new(10.0, 0.0));
    assert_eq!(one_sided.shape(), &[3]);

    let data = [1.0_f64, 99.0, 2.0, 99.0, 3.0, 99.0, 4.0];
    let view = TypedTensorView::from_slice([4], [2], 0, &data)?;
    let read = TensorRead::from_view(TensorView::F64(view));
    let read_full = read.fft(&mut engine)?;
    assert_eq!(
        read_full.as_slice::<Complex64>()?[0],
        Complex64::new(10.0, 0.0),
    );
    // end-snippet
    Ok(())
}
