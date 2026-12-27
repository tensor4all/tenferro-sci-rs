//! [`TensorVec`]: a tenferro tensor as a krylov [`Vector`].

use std::marker::PhantomData;

use krylov::Vector;
use tenferro_tensor::{Tensor, TensorRead, TensorScalar, TensorWrite};

use crate::{Context, DynEngine, Error, KrylovScalar};

/// A tenferro [`Tensor`] of scalar type `S`, used as one vector of a krylov
/// solver.
///
/// The tensor may have any shape; the vector space is that of all tensors of
/// this shape and dtype, with the Euclidean inner product over all elements.
/// The dtype is checked once, in [`TensorVec::new`]. Every operation runs on
/// the caller's engine, which krylov passes as the context
/// (`Context = dyn Engine`), through tenferro's session BLAS-1 operations:
///
/// | krylov | tenferro session operation |
/// | --- | --- |
/// | `similar` | [`Engine::fill_scalar`](tenferro_tensor::Engine::fill_scalar) (zero) |
/// | `copy_from` | `copy_read_into` |
/// | `inner` | [`Engine::vdot_read`](tenferro_tensor::Engine::vdot_read) |
/// | `norm` | [`Engine::norm_squared_read`](tenferro_tensor::Engine::norm_squared_read), then `sqrt`; when the sum of squares overflows or underflows, `abs_read`, `reduce_max_read` and `scale_read_into` give the scaled norm `m·‖x/m‖` |
/// | `axpby`, `b ≠ 0` | [`Engine::axpby_read_into_accum`](tenferro_tensor::Engine::axpby_read_into_accum) |
/// | `axpby`, `b = 0` | [`Engine::scale_read_into`](tenferro_tensor::Engine::scale_read_into), which never reads `self` |
///
/// The scalar results of `inner` and `norm` are rank-0 tensors that are
/// copied to the host with the engine's `download_to_host`, because krylov
/// branches on them.
///
/// # Examples
///
/// ```
/// use krylov::Vector;
/// use tenferro_cpu::CpuEngine;
/// use tenferro_krylov::{Context, TensorVec};
/// use tenferro_tensor::Tensor;
///
/// let mut engine = CpuEngine::serial();
/// let cx: &mut Context = &mut engine;
/// let x = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![2], vec![3.0, 4.0])?)?;
/// assert_eq!(x.norm(cx)?, 5.0);
///
/// let mut y = x.similar(cx)?;
/// y.axpby(cx, 2.0, &x, 0.0)?; // y ← 2x, without reading y
/// assert_eq!(y.as_tensor().as_slice::<f64>()?, &[6.0, 8.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct TensorVec<S> {
    tensor: Tensor,
    _scalar: PhantomData<S>,
}

impl<S: KrylovScalar> TensorVec<S> {
    /// Wraps `tensor` after checking that its dtype is that of `S`.
    ///
    /// # Errors
    ///
    /// [`Error::DType`] when the tensor's dtype is not `S`'s.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_krylov::TensorVec;
    /// use tenferro_tensor::Tensor;
    ///
    /// let z = Tensor::from_vec_col_major(vec![1], vec![Complex64::new(0.0, 1.0)])?;
    /// let v = TensorVec::<Complex64>::new(z)?;
    /// assert_eq!(v.shape(), &[1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(tensor: Tensor) -> Result<Self, Error> {
        let expected = <S as TensorScalar>::dtype();
        let actual = tensor.dtype();
        if actual != expected {
            return Err(Error::DType { expected, actual });
        }
        Ok(Self {
            tensor,
            _scalar: PhantomData,
        })
    }

    /// The wrapped tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::TensorVec;
    /// use tenferro_tensor::Tensor;
    ///
    /// let v = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?)?;
    /// assert_eq!(v.as_tensor().as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn as_tensor(&self) -> &Tensor {
        &self.tensor
    }

    /// Returns the wrapped tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::TensorVec;
    /// use tenferro_tensor::Tensor;
    ///
    /// let v = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?)?;
    /// let t: Tensor = v.into_tensor();
    /// assert_eq!(t.shape(), &[2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn into_tensor(self) -> Tensor {
        self.tensor
    }

    /// The tensor's shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::TensorVec;
    /// use tenferro_tensor::Tensor;
    ///
    /// let v = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![2, 3], vec![0.0; 6])?)?;
    /// assert_eq!(v.shape(), &[2, 3]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn shape(&self) -> &[usize] {
        self.tensor.shape()
    }

    /// The tensor as the read operand of a session operation, for example
    /// the input of a linear map.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::TensorVec;
    /// use tenferro_tensor::Tensor;
    ///
    /// let v = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?)?;
    /// assert_eq!(v.read().shape(), &[2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read(&self) -> TensorRead<'_> {
        TensorRead::from_tensor(&self.tensor)
    }

    /// The tensor as the destination of a session operation, for example the
    /// output of a linear map. Session operations check the destination's
    /// dtype and shape, so the vector keeps both.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_krylov::{Context, TensorVec};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut engine = CpuEngine::serial();
    /// let cx: &mut Context = &mut engine;
    /// let x = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?)?;
    /// let mut y = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![2], vec![0.0; 2])?)?;
    /// cx.copy_read_into(x.read(), y.write())?;
    /// assert_eq!(y.as_tensor().as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn write(&mut self) -> TensorWrite<'_> {
        TensorWrite::from_tensor(&mut self.tensor)
    }
}

/// Reads the elements of a session result on the host.
pub(crate) fn host_values<S: KrylovScalar>(
    cx: &mut DynEngine<'_>,
    tensor: &Tensor,
) -> Result<Vec<S>, Error> {
    let host = cx.download_to_host(TensorRead::from_tensor(tensor))?;
    Ok(host.as_slice::<S>()?.to_vec())
}

/// Reads the single element of a rank-0 session result on the host.
pub(crate) fn host_scalar<T: TensorScalar>(
    cx: &mut DynEngine<'_>,
    tensor: &Tensor,
) -> Result<T, Error> {
    let host = cx.download_to_host(TensorRead::from_tensor(tensor))?;
    host.as_slice::<T>()?
        .first()
        .copied()
        .ok_or(Error::Basis("a scalar session result has no element"))
}

impl<S: KrylovScalar> TensorVec<S> {
    /// `‖x‖₂` as `m·‖x/m‖₂` with `m = maxᵢ|xᵢ|`, so that no square leaves the
    /// range of `f64` while the result does fit. Slow path of `norm`: besides
    /// the plain reduction it takes `abs`, a maximum, and a scaled copy.
    fn scaled_norm(&self, cx: &mut DynEngine<'_>) -> Result<f64, Error> {
        let abs = cx.abs_read(self.read())?;
        let axes: Vec<usize> = (0..self.shape().len()).collect();
        let max = cx.reduce_max_read(TensorRead::from_tensor(&abs), &axes)?;
        let m: f64 = host_scalar(cx, &max)?;
        if m == 0.0 || !m.is_finite() {
            return Ok(m); // zero, or an infinite element (or NaN)
        }
        // `1/m` overflows for subnormal `m`; `f64::MAX` still brings every
        // element to at most one.
        let s = (1.0 / m).min(f64::MAX);
        let mut scaled = cx.fill_scalar(self.shape(), S::zero().contraction_scalar())?;
        cx.scale_read_into(
            S::real_contraction_scalar(s),
            self.read(),
            TensorWrite::from_tensor(&mut scaled),
        )?;
        let squared = cx.norm_squared_read(TensorRead::from_tensor(&scaled))?;
        let squared: f64 = host_scalar(cx, &squared)?;
        Ok(squared.sqrt() / s)
    }
}

/// The vector operations on any engine borrow. krylov's `Context` is one fixed
/// type, but a solve inside an extension operation reaches its engine through
/// another context (`crate::execute`), so both `Vector` impls call these.
impl<S: KrylovScalar> TensorVec<S> {
    pub(crate) fn similar_on(&self, cx: &mut DynEngine<'_>) -> Result<Self, Error> {
        let zero = cx.fill_scalar(self.shape(), S::zero().contraction_scalar())?;
        Self::new(zero)
    }

    pub(crate) fn copy_from_on(&mut self, cx: &mut DynEngine<'_>, x: &Self) -> Result<(), Error> {
        cx.copy_read_into(x.read(), self.write())?;
        Ok(())
    }

    pub(crate) fn inner_on(&self, cx: &mut DynEngine<'_>, y: &Self) -> Result<S, Error> {
        let dot = cx.vdot_read(self.read(), y.read())?;
        host_scalar(cx, &dot)
    }

    pub(crate) fn norm_on(&self, cx: &mut DynEngine<'_>) -> Result<f64, Error> {
        if self.tensor.shape().iter().product::<usize>() == 0 {
            return Ok(0.0);
        }
        let squared = cx.norm_squared_read(self.read())?;
        let squared: f64 = host_scalar(cx, &squared)?;
        // The sum of squares is exact enough unless it overflowed, underflowed
        // or lost terms to underflow (some element below `√MIN_POSITIVE`).
        if squared.is_nan() || (squared.is_finite() && squared >= f64::MIN_POSITIVE / f64::EPSILON)
        {
            return Ok(squared.sqrt());
        }
        self.scaled_norm(cx)
    }

    pub(crate) fn axpby_on(
        &mut self,
        cx: &mut DynEngine<'_>,
        a: S,
        x: &Self,
        b: S,
    ) -> Result<(), Error> {
        if b.is_zero() {
            // krylov's contract: overwrite without reading `self` (BLAS beta = 0).
            cx.scale_read_into(a.contraction_scalar(), x.read(), self.write())?;
        } else {
            cx.axpby_read_into_accum(
                a.contraction_scalar(),
                x.read(),
                b.contraction_scalar(),
                self.write(),
            )?;
        }
        Ok(())
    }
}

impl<S: KrylovScalar> Vector for TensorVec<S> {
    type Scalar = S;
    type Error = Error;
    type Context = Context;

    fn similar(&self, cx: &mut Context) -> Result<Self, Error> {
        self.similar_on(cx)
    }

    fn copy_from(&mut self, cx: &mut Context, x: &Self) -> Result<(), Error> {
        self.copy_from_on(cx, x)
    }

    fn inner(&self, cx: &mut Context, y: &Self) -> Result<S, Error> {
        self.inner_on(cx, y)
    }

    fn norm(&self, cx: &mut Context) -> Result<f64, Error> {
        self.norm_on(cx)
    }

    fn axpby(&mut self, cx: &mut Context, a: S, x: &Self, b: S) -> Result<(), Error> {
        self.axpby_on(cx, a, x, b)
    }
}
