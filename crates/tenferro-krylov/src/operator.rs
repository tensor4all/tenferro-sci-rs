//! [`KrylovOperator`]: a linear operator recorded once as a tenferro program.

use tenferro_runtime::{
    DimExpr, ErrorPhase, RecordedProgram, ShapeConstraintEvalError, ShapeExtent, TraceContext,
    TracedTensor,
};
use tenferro_tensor::{DType, TensorRead};

use crate::{Error, OperatorValue};

const RECORD_OP: &str = "KrylovOperator::record";
const CHECK_OP: &str = "KrylovOperator::check_inputs";

/// A linear operator `(x, θ) ↦ A(θ)·x`, recorded once with symbolic shapes.
///
/// The operator is a Rust closure over tenferro traced operations.
/// [`KrylovOperator::record`] calls it once, on inputs whose rank and dtype
/// are known and whose extents are symbolic, and keeps the resulting program.
/// One recording serves every size of `x` and of the parameters `θ`.
///
/// The program's inputs are `x`, then the parameters in order, then the
/// tensors the closure captured; its single output is `A(θ)·x`, with the dtype
/// and the shape of `x`.
///
/// [`TracedKrylovOps`](crate::TracedKrylovOps) solves with a recorded operator
/// as part of a traced program. The re-exported krylov solvers take a closure
/// over concrete tensors instead, as the [`LinearMap`](crate::LinearMap).
///
/// # Examples
///
/// The effective Hamiltonian of a matrix product state, with the environments
/// and the operator tensor as parameters:
///
/// ```
/// use tenferro_einsum::TracedEinsumOps;
/// use tenferro_krylov::KrylovOperator;
/// use tenferro_tensor::{DType, Tensor, TensorRead};
///
/// let h = KrylovOperator::record(DType::F64, 3, &[3, 4, 3], |t, x, p| {
///     t.einsum(&[&p[0], &p[1], &p[2], x], "awc,wstv,bvd,ctd->asb")
/// })?;
/// let program = h.recorded().subprogram();
/// assert_eq!((program.parameter_count(), program.capture_count()), (4, 0));
///
/// // The same recording fits bond dimensions (D, Dw) = (2, 2) and (5, 3).
/// for (d, dw) in [(2, 2), (5, 3)] {
///     let zeros = |shape: Vec<usize>| {
///         let len = shape.iter().product();
///         Tensor::from_vec_col_major(shape, vec![0.0_f64; len])
///     };
///     let (l, w, r) = (zeros(vec![d, dw, d])?, zeros(vec![dw, 2, 2, dw])?, zeros(vec![d, dw, d])?);
///     let x = zeros(vec![d, 2, d])?;
///     h.check_inputs(TensorRead::from_tensor(&x), &[&l, &w, &r].map(TensorRead::from_tensor))?;
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct KrylovOperator {
    recorded: RecordedProgram,
    dtype: DType,
    x_rank: usize,
    parameter_ranks: Box<[usize]>,
    /// Extents of `A(θ)·x` in terms of the program's inputs.
    output_shape: Box<[ShapeExtent<DimExpr>]>,
}

impl KrylovOperator {
    /// Records `operator` once, as a program of `x` and the parameters.
    ///
    /// `operator` receives a fresh trace, the vector `x` of rank `x_rank`, and
    /// one parameter per entry of `parameter_ranks`, all of dtype `dtype`
    /// (`F64` or `C64`). It must return `A(θ)·x`, linear in `x`; linearity is
    /// the caller's contract and is not checked.
    ///
    /// - Extents are symbolic, so the closure cannot branch on them:
    ///   `concrete_shape()` on an input is an error.
    /// - A tensor used by the operator can be passed as a parameter or
    ///   captured by the closure. A concrete tensor the closure puts on the
    ///   trace (for example with [`TraceContext::from_tensor_concrete_shape`])
    ///   is recorded as a capture, not a parameter. Captures are operands of a
    ///   traced solve and can receive gradients just like parameters.
    /// - A traced value of another trace is rejected.
    ///
    /// Whether the output has the shape of `x` can depend on the extents, so
    /// only its rank is checked here; [`KrylovOperator::check_inputs`] checks
    /// the shape.
    ///
    /// # Errors
    ///
    /// - [`Error::UnsupportedDType`] when `dtype` is not `F64` or `C64`.
    /// - [`Error::Runtime`] when `operator` returns an error, returns a value
    ///   of another trace, or uses a placeholder input it added itself.
    /// - [`Error::OperatorDType`] or [`Error::OperatorRank`] when the output's
    ///   dtype or rank is not that of `x`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{Error, KrylovOperator, OperatorValue};
    /// use tenferro_tensor::DType;
    ///
    /// // A(θ)·x = θ ∘ x + x, with θ of the shape of x.
    /// let a = KrylovOperator::record(DType::F64, 1, &[1], |_, x, p| p[0].mul(x)?.add(x))?;
    /// assert_eq!(a.recorded().subprogram().parameter_count(), 2);
    ///
    /// // A map to a scalar is not an operator on vectors.
    /// let err = KrylovOperator::record(DType::F64, 1, &[], |_, x, _| x.reduce_sum(None))
    ///     .unwrap_err();
    /// assert!(matches!(
    ///     err,
    ///     Error::OperatorRank { value: OperatorValue::Output, expected: 1, actual: 0 }
    /// ));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn record<F>(
        dtype: DType,
        x_rank: usize,
        parameter_ranks: &[usize],
        operator: F,
    ) -> Result<Self, Error>
    where
        F: FnOnce(
            &TraceContext,
            &TracedTensor,
            &[TracedTensor],
        ) -> tenferro_runtime::Result<TracedTensor>,
    {
        if !matches!(dtype, DType::F64 | DType::C64) {
            return Err(Error::UnsupportedDType { actual: dtype });
        }
        let inputs: Vec<(DType, usize)> = std::iter::once(x_rank)
            .chain(parameter_ranks.iter().copied())
            .map(|rank| (dtype, rank))
            .collect();
        let recorded = TraceContext::record(&inputs, |trace, inputs| {
            // INVARIANT: `record` passes one value per entry of `inputs`, which starts with `x`.
            Ok(vec![operator(trace, &inputs[0], &inputs[1..])?])
        })?;

        let program = recorded.subprogram().program();
        // INVARIANT: the closure above returns exactly one output.
        let output = program
            .value_metadata(program.outputs()[0])
            .map_err(|source| {
                tenferro_runtime::Error::runtime_state_source(
                    RECORD_OP,
                    ErrorPhase::GraphBuild,
                    source,
                )
            })?;
        check_value(
            OperatorValue::Output,
            (dtype, x_rank),
            (output.dtype(), output.shape().len()),
        )?;
        let output_shape = output.shape().into();
        Ok(Self {
            recorded,
            dtype,
            x_rank,
            parameter_ranks: parameter_ranks.into(),
            output_shape,
        })
    }

    /// The recorded program and the tensors the closure captured.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::KrylovOperator;
    /// use tenferro_tensor::DType;
    ///
    /// // The diagonal is data of the closure, so it is a capture, not a parameter.
    /// let a = KrylovOperator::record(DType::F64, 1, &[], |t, x, _| {
    ///     t.from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?.mul(x)
    /// })?;
    /// let captures: Vec<_> = a.recorded().captures().map(|c| c.shape().to_vec()).collect();
    /// assert_eq!(captures, [vec![2]]);
    /// # Ok::<(), tenferro_krylov::Error>(())
    /// ```
    pub fn recorded(&self) -> &RecordedProgram {
        &self.recorded
    }

    /// Checks concrete inputs against the recording: the number of parameters,
    /// every dtype and rank, and that `A(θ)·x` has the shape of `x`.
    ///
    /// It does not check the shape conditions of the recorded operations
    /// themselves, such as equal extents of a contracted index; tenferro
    /// reports those when it prepares the program. An output extent that
    /// tenferro does not know exactly before execution is not checked either.
    ///
    /// # Errors
    ///
    /// - [`Error::OperatorParameterCount`] for a wrong number of parameters.
    /// - [`Error::OperatorDType`] or [`Error::OperatorRank`] naming the first
    ///   input with a wrong dtype or rank.
    /// - [`Error::OperatorShape`] when the output's shape is not that of `x`.
    /// - [`Error::Runtime`] when an output extent cannot be evaluated for
    ///   these shapes, for example a difference of extents below zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_krylov::{Error, KrylovOperator};
    /// use tenferro_tensor::{DType, Tensor, TensorRead};
    ///
    /// // x ↦ xᵀ keeps the shape of a square x only.
    /// let a = KrylovOperator::record(DType::F64, 2, &[], |_, x, _| x.transpose(&[1, 0]))?;
    /// let square = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// a.check_inputs(TensorRead::from_tensor(&square), &[])?;
    /// let wide = Tensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6])?;
    /// let err = a.check_inputs(TensorRead::from_tensor(&wide), &[]).unwrap_err();
    /// assert!(matches!(err, Error::OperatorShape { .. }));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn check_inputs(
        &self,
        x: TensorRead<'_>,
        parameters: &[TensorRead<'_>],
    ) -> Result<(), Error> {
        let x_shape = x.shape();
        let parameter_meta: Vec<_> = parameters
            .iter()
            .map(|parameter| (parameter.dtype(), parameter.shape().len()))
            .collect();
        self.check_metadata((x.dtype(), x_shape.len()), &parameter_meta)?;

        // Extents are expressions in the shapes of the program inputs: `x`, parameters, captures.
        let shapes: Vec<&[usize]> = std::iter::once(x_shape)
            .chain(parameters.iter().map(|parameter| parameter.shape()))
            .chain(self.recorded.captures().map(|capture| capture.shape()))
            .collect();
        let mut actual = Vec::with_capacity(x_shape.len());
        for (extent, &expected) in self.output_shape.iter().zip(x_shape) {
            actual.push(match extent {
                ShapeExtent::Exact(extent) => extent.eval(&shapes).map_err(|source| {
                    tenferro_runtime::Error::runtime_state_source(
                        CHECK_OP,
                        ErrorPhase::Execution,
                        ShapeConstraintEvalError::from(source),
                    )
                })?,
                ShapeExtent::UpperBound(_) | ShapeExtent::Unknown => expected,
            });
        }
        if actual != x_shape {
            return Err(Error::OperatorShape {
                expected: x_shape.to_vec(),
                actual,
            });
        }
        Ok(())
    }

    /// The dtype of `x`, the parameters and the output.
    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    /// The part of [`check_inputs`](Self::check_inputs) that needs no extents:
    /// the `(dtype, rank)` of `x` and of each parameter.
    pub(crate) fn check_metadata(
        &self,
        x: (DType, usize),
        parameters: &[(DType, usize)],
    ) -> Result<(), Error> {
        if parameters.len() != self.parameter_ranks.len() {
            return Err(Error::OperatorParameterCount {
                expected: self.parameter_ranks.len(),
                actual: parameters.len(),
            });
        }
        check_value(OperatorValue::X, (self.dtype, self.x_rank), x)?;
        for (index, (&parameter, &rank)) in parameters.iter().zip(&self.parameter_ranks).enumerate()
        {
            check_value(
                OperatorValue::Parameter(index),
                (self.dtype, rank),
                parameter,
            )?;
        }
        Ok(())
    }
}

/// Compares the dtype and rank of one operator value with the expected ones.
fn check_value(
    value: OperatorValue,
    expected: (DType, usize),
    actual: (DType, usize),
) -> Result<(), Error> {
    if actual.0 != expected.0 {
        return Err(Error::OperatorDType {
            value,
            expected: expected.0,
            actual: actual.0,
        });
    }
    if actual.1 != expected.1 {
        return Err(Error::OperatorRank {
            value,
            expected: expected.1,
            actual: actual.1,
        });
    }
    Ok(())
}
