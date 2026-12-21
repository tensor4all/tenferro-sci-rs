// Independently implemented from the Array API FFT frequency-bin conventions.
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{DType, Error, Result, Tensor};

/// Frequency bins in FFT order, in cycles per unit sample spacing.
/// Uses spacing 1 and f64. The CPU engine argument selects host placement.
///
/// # Errors
/// Returns an error if the length is zero or allocation fails.
///
/// ```
/// let x = tenferro_fft::fftfreq(4, &mut tenferro_cpu::CpuEngine::serial())?;
/// assert_eq!(x.as_slice::<f64>()?, &[0., 0.25, -0.5, -0.25]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub fn fftfreq(n: usize, engine: &mut CpuEngine) -> Result<Tensor> {
    fftfreq_with(n, 1.0, DType::F64, engine)
}

/// Frequency bins in FFT order with explicit spacing and output precision.
/// The result is a host tensor. For tracing or eager execution, insert it as
/// a constant in the caller's context; no differentiation rule is needed.
///
/// # Errors
/// Returns an error for zero length, a nonfinite or zero spacing, a dtype
/// other than f32 or f64, or an allocation failure.
///
/// ```
/// use tenferro_tensor::DType;
/// let x = tenferro_fft::fftfreq_with(2, 2., DType::F32, &mut tenferro_cpu::CpuEngine::serial())?;
/// assert_eq!(x.as_slice::<f32>()?, &[0., -0.25]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub fn fftfreq_with(n: usize, d: f64, dtype: DType, _engine: &mut CpuEngine) -> Result<Tensor> {
    grid("fftfreq", n, d, dtype, false)
}

/// Real FFT bins, including even-length Nyquist with the same sign as the other bins.
/// Uses spacing 1 and f64. The CPU engine argument selects host placement.
///
/// # Errors
/// Returns an error if the length is zero or allocation fails.
///
/// ```
/// let x = tenferro_fft::rfftfreq(4, &mut tenferro_cpu::CpuEngine::serial())?;
/// assert_eq!(x.as_slice::<f64>()?, &[0., 0.25, 0.5]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub fn rfftfreq(n: usize, engine: &mut CpuEngine) -> Result<Tensor> {
    rfftfreq_with(n, 1.0, DType::F64, engine)
}

/// Real FFT bins with explicit sample spacing and precision. Negative spacing reverses the signs.
/// Like [`fftfreq_with`], this creates a host tensor suitable for use as a constant.
///
/// # Errors
/// Returns an error for zero length, a nonfinite or zero spacing, a dtype
/// other than f32 or f64, or an allocation failure.
///
/// ```
/// use tenferro_tensor::DType;
/// let x = tenferro_fft::rfftfreq_with(2, 2., DType::F32, &mut tenferro_cpu::CpuEngine::serial())?;
/// assert_eq!(x.as_slice::<f32>()?, &[0., 0.25]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub fn rfftfreq_with(n: usize, d: f64, dtype: DType, _engine: &mut CpuEngine) -> Result<Tensor> {
    grid("rfftfreq", n, d, dtype, true)
}

fn grid(op: &'static str, n: usize, d: f64, dtype: DType, one_sided: bool) -> Result<Tensor> {
    if n == 0 {
        return Err(Error::invalid_argument(op, "n", "length must be positive"));
    }
    if !d.is_finite() || d == 0.0 {
        return Err(Error::invalid_argument(
            op,
            "d",
            "spacing must be finite and nonzero",
        ));
    }
    let len = if one_sided { n / 2 + 1 } else { n };
    let bin = |i| {
        let k = if one_sided || i < n.div_ceil(2) {
            i as f64
        } else {
            -((n - i) as f64)
        };
        (k / n as f64) / d
    };
    fn collect<T>(op: &'static str, len: usize, bin: impl Fn(usize) -> T) -> Result<Vec<T>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|err| Error::invalid_argument(op, "n", err.to_string()))?;
        values.extend((0..len).map(bin));
        Ok(values)
    }
    match dtype {
        DType::F32 => Tensor::from_vec_col_major([len], collect(op, len, |i| bin(i) as f32)?),
        DType::F64 => Tensor::from_vec_col_major([len], collect(op, len, bin)?),
        _ => Err(crate::tensor_unsupported_dtype(op, dtype, "F32 or F64")),
    }
}
