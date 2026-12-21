//! The #2552 call grammar for FFTs: `op` and `op_with` on three layers.
//!
//! [`registry`] declares every operation once; the traits it generates
//! ([`FftOps`], [`TracedFftOps`], `EagerFftOps`) forward to the hand-written
//! bodies in [`concrete`], [`traced`] and `eager`.

pub(crate) mod concrete;
#[cfg(feature = "autodiff")]
pub(crate) mod eager;
mod registry;
mod repr;
pub(crate) mod traced;

#[cfg(feature = "autodiff")]
pub use registry::EagerFftOps;
pub use registry::{FftOps, TracedFftOps};

pub use repr::{FftRepr, FftScalar};

// Independently implemented from the Array API FFT extension's Hermitian length convention.
fn spectrum_resize(
    shape: &[usize],
    o: &crate::FftOptions,
) -> tenferro_tensor::Result<Option<tenferro_tensor::PadConfig>> {
    let Some(n) = o.n else {
        return Ok(None);
    };
    let axis = crate::normalize_axis("hfft", o.axis, shape.len())?;
    let target = n / 2 + 1;
    if target == shape[axis] {
        return Ok(None);
    }
    let mut high = vec![0; shape.len()];
    high[axis] = i64::try_from(target as i128 - shape[axis] as i128).map_err(|_| {
        tenferro_tensor::Error::invalid_argument("hfft", "n", "spectrum resize exceeds i64")
    })?;
    Ok(Some(tenferro_tensor::PadConfig {
        edge_padding_low: vec![0; shape.len()],
        edge_padding_high: high,
        interior_padding: vec![0; shape.len()],
    }))
}

fn shift_slices(
    op: &'static str,
    shape: &[usize],
    axes: &crate::ShiftOptions,
    inverse: bool,
) -> tenferro_tensor::Result<
    Vec<(
        usize,
        tenferro_tensor::SliceConfig,
        tenferro_tensor::SliceConfig,
    )>,
> {
    let axes = match &axes.axes {
        Some(axes) => axes
            .iter()
            .map(|&axis| crate::normalize_axis(op, axis, shape.len()))
            .collect::<tenferro_tensor::Result<Vec<_>>>()?,
        None => (0..shape.len()).collect(),
    };
    Ok(axes
        .into_iter()
        .filter_map(|axis| {
            let n = shape[axis];
            if n < 2 {
                return None;
            }
            let split = if inverse { n / 2 } else { n - n / 2 };
            let mut tail = tenferro_tensor::SliceConfig {
                starts: vec![0; shape.len()],
                limits: shape.to_vec(),
                strides: vec![1; shape.len()],
            };
            let mut head = tail.clone();
            tail.starts[axis] = split;
            head.limits[axis] = split;
            Some((axis, tail, head))
        })
        .collect())
}

#[cfg(test)]
mod tests;
