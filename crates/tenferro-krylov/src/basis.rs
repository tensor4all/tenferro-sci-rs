//! [`TensorBasis`]: a krylov [`Basis`] stored as one tensor.

use std::marker::PhantomData;

use krylov::{Basis, MatRef};
use tenferro_tensor::{
    DotGeneralAccumulation, DotGeneralConfig, StridedSliceSpec, Tensor, TensorRead, TensorWrite,
    TypedTensorWrite,
};

use crate::vector::host_values;
use crate::{Context, DynEngine, Error, KrylovScalar, TensorVec};

/// A krylov [`Basis`] of [`TensorVec`]s stored as one tensor of shape
/// `[vector shape..., capacity]`, the basis vectors being its columns along
/// the last axis.
///
/// The block operations are single tenferro contractions over that tensor
/// instead of krylov's per-vector loops of [`VecBasis`](krylov::VecBasis):
///
/// | `Basis` method | tenferro |
/// | --- | --- |
/// | `project`: `out ← Vᴴx` | one GEMV (`dot_general`, `V` conjugated) |
/// | `combine_into`: `y ← a·V·c + b·y` | one GEMV (`dot_general` with `alpha = a`, `beta = b`) |
/// | `rotate`: `V ← V·Q[:, ..keep]` | one GEMM into a new `[vector shape..., keep]` tensor, then one copy |
/// | `push`, `inner_at`, `axpy_at` | session BLAS-1 on one column view |
///
/// No method assumes orthonormal columns, so the basis can also hold the
/// images `A·V` that Davidson stores. `combine_into` with `b = 0` overwrites
/// `y` without reading it, as krylov's `axpby` does.
///
/// Memory: the basis is `capacity` vectors; `rotate` allocates a temporary of
/// `keep` vectors for the product, and `project` and `combine_into` a
/// length-`len` tensor for the coefficients.
///
/// # Examples
///
/// ```
/// use krylov::{Basis, Vector};
/// use tenferro_cpu::CpuEngine;
/// use tenferro_krylov::{Context, TensorBasis, TensorVec};
/// use tenferro_tensor::Tensor;
///
/// let mut engine = CpuEngine::serial();
/// let cx: &mut Context = &mut engine;
/// let x = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![3], vec![1.0, 0.0, 0.0])?)?;
/// let y = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![3], vec![0.0, 2.0, 0.0])?)?;
///
/// let mut basis = TensorBasis::with_capacity(&x, 4, cx)?;
/// basis.push(cx, &x, 1.0)?;
/// basis.push(cx, &y, 0.5)?; // stores y/2
/// assert_eq!(basis.len(), 2);
///
/// let probe = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![3], vec![3.0, 5.0, 7.0])?)?;
/// let mut out = [0.0; 2];
/// basis.project(cx, &probe, &mut out)?; // out ← Vᴴ·probe
/// assert_eq!(out, [3.0, 5.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct TensorBasis<S> {
    storage: Tensor,
    vector_shape: Vec<usize>,
    len: usize,
    _scalar: PhantomData<S>,
}

impl<S: KrylovScalar> TensorBasis<S> {
    /// An empty basis for vectors like `x`, with room for `capacity`
    /// vectors, allocated (zero-filled) on the engine.
    ///
    /// Inside a [`Workspace`](krylov::Workspace) the solver needs two more
    /// vectors: `Workspace::new(basis, &x0, cx)` allocates them.
    ///
    /// # Errors
    ///
    /// [`Error::Tensor`] when the engine cannot allocate the storage.
    ///
    /// # Examples
    ///
    /// ```
    /// use krylov::Basis;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_krylov::{TensorBasis, TensorVec};
    /// use tenferro_tensor::{Engine, Tensor};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let x = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![2, 2], vec![0.0; 4])?)?;
    /// let basis = TensorBasis::with_capacity(&x, 5, &mut engine)?;
    /// assert_eq!(basis.storage().shape(), &[2, 2, 5]);
    /// assert_eq!((basis.len(), basis.capacity()), (0, 5));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_capacity(
        x: &TensorVec<S>,
        capacity: usize,
        cx: &mut Context,
    ) -> Result<Self, Error> {
        Self::with_capacity_on(x, capacity, cx)
    }

    /// [`TensorBasis::with_capacity`] on any engine borrow.
    pub(crate) fn with_capacity_on(
        x: &TensorVec<S>,
        capacity: usize,
        cx: &mut DynEngine<'_>,
    ) -> Result<Self, Error> {
        let vector_shape = x.shape().to_vec();
        let mut shape = vector_shape.clone();
        shape.push(capacity);
        let storage = cx.fill_scalar(&shape, S::zero().contraction_scalar())?;
        Ok(Self {
            storage,
            vector_shape,
            len: 0,
            _scalar: PhantomData,
        })
    }

    /// The whole storage tensor, `[vector shape..., capacity]`; only the
    /// first [`len`](Basis::len) columns are basis vectors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_krylov::{TensorBasis, TensorVec};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut engine = CpuEngine::serial();
    /// let x = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![3], vec![0.0; 3])?)?;
    /// let basis = TensorBasis::with_capacity(&x, 2, &mut engine)?;
    /// assert_eq!(basis.storage().shape(), &[3, 2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn storage(&self) -> &Tensor {
        &self.storage
    }

    /// Returns the storage tensor.
    pub(crate) fn into_storage(self) -> Tensor {
        self.storage
    }

    /// The shape of one basis vector.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_krylov::{TensorBasis, TensorVec};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut engine = CpuEngine::serial();
    /// let x = TensorVec::<f64>::new(Tensor::from_vec_col_major(vec![3], vec![0.0; 3])?)?;
    /// let basis = TensorBasis::with_capacity(&x, 2, &mut engine)?;
    /// assert_eq!(basis.vector_shape(), &[3]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn vector_shape(&self) -> &[usize] {
        &self.vector_shape
    }

    fn rank(&self) -> usize {
        self.vector_shape.len()
    }

    fn check_shape(&self, v: &TensorVec<S>) -> Result<(), Error> {
        if v.shape() == self.vector_shape.as_slice() {
            Ok(())
        } else {
            Err(Error::Shape {
                expected: self.vector_shape.clone(),
                actual: v.shape().to_vec(),
            })
        }
    }

    fn typed_error() -> Error {
        Error::Basis("the storage is not a native tensor of the basis scalar type")
    }

    /// Columns `start..end` as one read view of shape `[vector shape..., end - start]`.
    fn columns(&self, start: usize, end: usize) -> Result<TensorRead<'_>, Error> {
        let typed = self.storage.as_typed::<S>().ok_or_else(Self::typed_error)?;
        let view = typed
            .as_view()
            .slice_axis_view(self.rank(), slice(start, end)?)?;
        Ok(view.into_tensor_read()?)
    }

    /// Column `j` as a read view of the vector shape.
    fn column(&self, j: usize) -> Result<TensorRead<'_>, Error> {
        let typed = self.storage.as_typed::<S>().ok_or_else(Self::typed_error)?;
        let view = typed
            .as_view()
            .slice_axis_view(self.rank(), slice(j, j + 1)?)?
            .reshape_view(&self.vector_shape)?;
        Ok(view.into_tensor_read()?)
    }

    /// Runs `f` on columns `start..end` as one write view. With `squeeze` the
    /// view has the vector shape (and `end` must be `start + 1`).
    fn with_columns_mut<R>(
        &mut self,
        start: usize,
        end: usize,
        squeeze: bool,
        f: impl FnOnce(TensorWrite<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let rank = self.rank();
        let typed = self
            .storage
            .as_typed_mut::<S>()
            .ok_or_else(Self::typed_error)?;
        let mut whole = typed.as_view_mut();
        let mut cols = whole.slice_axis_view(rank, slice(start, end)?)?;
        if squeeze {
            let col = cols.reshape_view(&self.vector_shape)?;
            f(TypedTensorWrite::from_view(col).into_tensor_write())
        } else {
            f(TypedTensorWrite::from_view(cols).into_tensor_write())
        }
    }

    /// Uploads a short host coefficient vector or matrix to the engine.
    fn upload(cx: &mut DynEngine<'_>, shape: Vec<usize>, data: Vec<S>) -> Result<Tensor, Error> {
        let host = Tensor::from_vec_col_major(shape, data)?;
        Ok(cx.upload_host_tensor(TensorRead::from_tensor(&host))?)
    }

    /// The contraction of the leading `rank` axes of `V` with those of `x`.
    fn vector_axes(&self) -> Vec<usize> {
        (0..self.rank()).collect()
    }
}

fn slice(start: usize, end: usize) -> Result<StridedSliceSpec, Error> {
    let start = isize::try_from(start).map_err(|_| Error::Basis("column index overflows isize"))?;
    let end = isize::try_from(end).map_err(|_| Error::Basis("column index overflows isize"))?;
    Ok(StridedSliceSpec::new(start, Some(end), 1))
}

fn config(lhs: &[usize], rhs: &[usize]) -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: lhs.into(),
        rhs_contracting_dims: rhs.into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    }
}

/// The basis operations on any engine borrow, as for [`TensorVec`].
impl<S: KrylovScalar> TensorBasis<S> {
    pub(crate) fn push_on(
        &mut self,
        cx: &mut DynEngine<'_>,
        v: &TensorVec<S>,
        a: S,
    ) -> Result<(), Error> {
        self.check_shape(v)?;
        let j = self.len;
        if j >= self.capacity() {
            return Err(Error::Basis("push on a full basis"));
        }
        self.with_columns_mut(j, j + 1, true, |col| {
            cx.scale_read_into(a.contraction_scalar(), v.read(), col)?;
            Ok(())
        })?;
        self.len += 1;
        Ok(())
    }

    pub(crate) fn project_on(
        &self,
        cx: &mut DynEngine<'_>,
        x: &TensorVec<S>,
        out: &mut [S],
    ) -> Result<(), Error> {
        self.check_shape(x)?;
        if out.len() != self.len {
            return Err(Error::Basis("project: out.len() != len()"));
        }
        if self.len == 0 {
            return Ok(());
        }
        let axes = self.vector_axes();
        let mut result = cx.fill_scalar(&[self.len], S::zero().contraction_scalar())?;
        let accumulation = DotGeneralAccumulation {
            lhs_conj: true,
            rhs_conj: false,
            alpha: S::one().contraction_scalar(),
            beta: S::zero().contraction_scalar(),
        };
        cx.dot_general_read_into_accum(
            self.columns(0, self.len)?,
            x.read(),
            &config(&axes, &axes),
            accumulation,
            TensorWrite::from_tensor(&mut result),
        )?;
        out.copy_from_slice(&host_values::<S>(cx, &result)?);
        Ok(())
    }

    pub(crate) fn combine_into_on(
        &self,
        cx: &mut DynEngine<'_>,
        c: &[S],
        y: &mut TensorVec<S>,
        a: S,
        b: S,
    ) -> Result<(), Error> {
        self.check_shape(y)?;
        if c.len() != self.len {
            return Err(Error::Basis("combine_into: c.len() != len()"));
        }
        if self.len == 0 {
            // y ← b·y.
            if b.is_zero() {
                let zero = cx.fill_scalar(&self.vector_shape, S::zero().contraction_scalar())?;
                cx.copy_read_into(TensorRead::from_tensor(&zero), y.write())?;
            } else if !b.is_one() {
                let mut scaled = y.similar_on(cx)?;
                scaled.axpby_on(cx, b, y, S::zero())?;
                y.copy_from_on(cx, &scaled)?;
            }
            return Ok(());
        }
        let coefficients = Self::upload(cx, vec![self.len], c.to_vec())?;
        let accumulation = DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: a.contraction_scalar(),
            beta: b.contraction_scalar(),
        };
        cx.dot_general_read_into_accum(
            self.columns(0, self.len)?,
            TensorRead::from_tensor(&coefficients),
            &config(&[self.rank()], &[0]),
            accumulation,
            y.write(),
        )?;
        Ok(())
    }

    pub(crate) fn rotate_on(
        &mut self,
        cx: &mut DynEngine<'_>,
        q: MatRef<'_, S>,
        keep: usize,
    ) -> Result<(), Error> {
        let m = self.len;
        if q.nrows() != m || keep > q.ncols() || keep > m {
            return Err(Error::Basis("rotate: q is not len() × (>= keep)"));
        }
        if keep == 0 {
            self.len = 0;
            return Ok(());
        }
        let mut data = Vec::with_capacity(m * keep);
        for j in 0..keep {
            data.extend_from_slice(q.col(j));
        }
        let q = Self::upload(cx, vec![m, keep], data)?;
        let rotated = cx.dot_general_read(
            self.columns(0, m)?,
            TensorRead::from_tensor(&q),
            &config(&[self.rank()], &[0]),
        )?;
        self.with_columns_mut(0, keep, false, |cols| {
            cx.copy_read_into(TensorRead::from_tensor(&rotated), cols)?;
            Ok(())
        })?;
        self.len = keep;
        Ok(())
    }

    pub(crate) fn inner_at_on(
        &self,
        cx: &mut DynEngine<'_>,
        i: usize,
        x: &TensorVec<S>,
    ) -> Result<S, Error> {
        self.check_shape(x)?;
        if i >= self.len {
            return Err(Error::Basis("inner_at: index past len()"));
        }
        let dot = cx.vdot_read(self.column(i)?, x.read())?;
        crate::vector::host_scalar(cx, &dot)
    }

    pub(crate) fn axpy_at_on(
        &self,
        cx: &mut DynEngine<'_>,
        i: usize,
        a: S,
        y: &mut TensorVec<S>,
    ) -> Result<(), Error> {
        self.check_shape(y)?;
        if i >= self.len {
            return Err(Error::Basis("axpy_at: index past len()"));
        }
        cx.axpby_read_into_accum(
            a.contraction_scalar(),
            self.column(i)?,
            S::one().contraction_scalar(),
            y.write(),
        )?;
        Ok(())
    }
}

impl<S: KrylovScalar> Basis<TensorVec<S>> for TensorBasis<S> {
    fn len(&self) -> usize {
        self.len
    }

    fn capacity(&self) -> usize {
        self.storage.shape().last().copied().unwrap_or(0)
    }

    fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    fn push(&mut self, cx: &mut Context, v: &TensorVec<S>, a: S) -> Result<(), Error> {
        self.push_on(cx, v, a)
    }

    fn project(&self, cx: &mut Context, x: &TensorVec<S>, out: &mut [S]) -> Result<(), Error> {
        self.project_on(cx, x, out)
    }

    fn combine_into(
        &self,
        cx: &mut Context,
        c: &[S],
        y: &mut TensorVec<S>,
        a: S,
        b: S,
    ) -> Result<(), Error> {
        self.combine_into_on(cx, c, y, a, b)
    }

    fn rotate(&mut self, cx: &mut Context, q: MatRef<'_, S>, keep: usize) -> Result<(), Error> {
        self.rotate_on(cx, q, keep)
    }

    fn inner_at(&self, cx: &mut Context, i: usize, x: &TensorVec<S>) -> Result<S, Error> {
        self.inner_at_on(cx, i, x)
    }

    fn axpy_at(&self, cx: &mut Context, i: usize, a: S, y: &mut TensorVec<S>) -> Result<(), Error> {
        self.axpy_at_on(cx, i, a, y)
    }
}
