//! Concrete forward bodies of the registry (`EinsumOps`, `TensordotOps`) and
//! the grammar of [`ConcreteEinsumPlan`].
//!
//! Default options (automatic order without annealing, no conjugation) with an
//! overwriting or fresh result take the former entry for the input kind, so
//! results are bit-identical to the former API: inputs that are all owned
//! erased tensors take the owned route, every other input list (views, typed
//! tensors) the borrowed-read route. Two-operand `einsum_into` calls with
//! default contraction order, matching dtypes, and an exact-output ASCII spec
//! share an allocation-free borrowed-label binary-dot fast path across plain
//! and conjugated operands and all destination modes. Every other choice falls
//! back to the general binary-dot shortcut or a [`ConcreteEinsumPlan`] prepared
//! with that order and conjugation.

use tenferro_tensor::{
    AsView, Conj, Dest, DestMode, Engine, Repr, Tensor, TensorRead, TensorWrite,
};

use crate::concrete::{
    execute_binary_dot_config_read_into, execute_binary_dot_config_read_into_accum,
    fast_ascii_binary_dot_config, read_input_specs, resolve_read_notation, OwnedEinsum,
    OwnedEinsumInto, ReadEinsum, ReadEinsumInto,
};
use crate::eager::{
    binary_dot_output_dim, binary_dot_plan_for_shapes_general, execute_binary_dot_plan_with_conj,
    execute_binary_dot_plan_with_conj_into_accum,
};
use crate::options::{ConjMask, EinsumInputs, EinsumOptions, EinsumSpec, Spec};
use crate::{parse_einsum_notation, ConcreteEinsumPlan, Error, Subscripts, TensorDotAxes};

type Res<T> = tenferro_tensor::Result<T>;
type Val<I> = <<I as EinsumInputs>::Repr as Repr>::Value;
type Write<'a, I> = <<I as EinsumInputs>::Repr as Repr>::Write<'a>;

const OP: &str = "einsum";
const INTO_OP: &str = "einsum_into";

pub(crate) fn tensor_err(error: Error) -> tenferro_tensor::Error {
    error.into_tensor_error(OP)
}

/// The inputs as owned erased tensors, when every one of them is exactly that.
fn all_owned<'a>(reads: &[TensorRead<'a>]) -> Option<Vec<&'a Tensor>> {
    reads.iter().map(TensorRead::as_tensor).collect()
}

/// Integer subscripts of `spec` for inputs of the given shapes.
pub(crate) fn resolve(spec: Spec<'_>, reads: &[TensorRead<'_>]) -> crate::Result<Subscripts> {
    match spec {
        Spec::Text(text) => resolve_read_notation(reads, &parse_einsum_notation(text)?),
        Spec::Notation(notation) => resolve_read_notation(reads, notation),
        Spec::Subscripts(subscripts) => Ok(Subscripts::from(subscripts)),
    }
}

/// Conjugated copies of the operands `mask` selects; `None` for the others.
pub(crate) fn conjugate(
    reads: &[TensorRead<'_>],
    mask: &ConjMask,
    exec: &mut dyn Engine,
) -> Res<Vec<Option<Tensor>>> {
    check_mask(mask, reads.len())?;
    reads
        .iter()
        .enumerate()
        .map(|(i, read)| {
            if mask.get(i).is_yes() {
                exec.conj_read(read.clone()).map(Some)
            } else {
                Ok(None)
            }
        })
        .collect()
}

pub(crate) fn check_mask(mask: &ConjMask, inputs: usize) -> Res<()> {
    if mask.len() > inputs {
        return Err(tensor_err(Error::invalid_argument(
            OP,
            "conj",
            format!(
                "the conjugation mask has {} entries for {inputs} inputs",
                mask.len()
            ),
        )));
    }
    Ok(())
}

/// `reads` with the conjugated copies substituted.
pub(crate) fn substituted<'a>(
    reads: &[TensorRead<'a>],
    conj: &'a [Option<Tensor>],
) -> Vec<TensorRead<'a>> {
    reads
        .iter()
        .zip(conj)
        .map(|(read, c)| match c {
            Some(t) => TensorRead::from_tensor(t),
            None => read.clone(),
        })
        .collect()
}

/// Whether `optimize` is the automatic order without annealing, the default
/// that takes the direct binary-dot route.
fn uses_default_order(optimize: &crate::EinsumOptimize) -> bool {
    matches!(optimize, crate::EinsumOptimize::Auto(options) if !options.anneals())
}

/// A two-operand contraction that lowers to one `dot_general`, including an
/// output permutation of its result, with matching operand dtypes.
fn binary_dot_plan(
    reads: &[TensorRead<'_>],
    subscripts: &Subscripts,
) -> Option<crate::binary_dot::BinaryDotPlan> {
    if reads.len() != 2 || subscripts.inputs.len() != 2 || reads[0].dtype() != reads[1].dtype() {
        return None;
    }
    let shapes: [&[usize]; 2] = [reads[0].shape(), reads[1].shape()];
    binary_dot_plan_for_shapes_general(&shapes, subscripts)
}

/// Output shape of `subscripts` on `reads` when every output label is unique.
fn output_shape_for_reads(subscripts: &Subscripts, reads: &[TensorRead<'_>]) -> Option<Vec<usize>> {
    let [lhs_labels, rhs_labels] = subscripts.inputs.as_slice() else {
        return None;
    };
    let [lhs, rhs] = reads else {
        return None;
    };
    subscripts
        .output
        .iter()
        .map(|&label| {
            let axis = lhs_labels
                .iter()
                .position(|candidate| *candidate == label)
                .map(|axis| (lhs.shape(), axis))
                .or_else(|| {
                    rhs_labels
                        .iter()
                        .position(|candidate| *candidate == label)
                        .map(|axis| (rhs.shape(), axis))
                })?;
            axis.0.get(axis.1).copied()
        })
        .collect()
}

// ---------------------------------------------------------------------- einsum

/// The former entries for default options.
fn einsum_plain(
    reads: &[TensorRead<'_>],
    spec: Spec<'_>,
    exec: &mut dyn Engine,
) -> crate::Result<Tensor> {
    match all_owned(reads) {
        Some(owned) => {
            let owned: &[&Tensor] = &owned;
            match spec {
                Spec::Text(t) => OwnedEinsum::einsum(owned, t, exec),
                Spec::Notation(n) => OwnedEinsum::einsum_notation(owned, n, exec),
                Spec::Subscripts(s) => OwnedEinsum::einsum_subscripts(owned, s, exec),
            }
        }
        None => match spec {
            Spec::Text(t) => ReadEinsum::einsum_read(reads, t, exec),
            Spec::Notation(n) => ReadEinsum::einsum_read_notation(reads, n, exec),
            Spec::Subscripts(s) => ReadEinsum::einsum_read_subscripts(reads, s, exec),
        },
    }
}

pub(crate) fn einsum_erased(
    reads: &[TensorRead<'_>],
    spec: Spec<'_>,
    options: &EinsumOptions,
    exec: &mut dyn Engine,
) -> Res<Tensor> {
    if options.is_plain() {
        return einsum_plain(reads, spec, exec).map_err(tensor_err);
    }
    check_mask(&options.conj, reads.len())?;
    let subscripts = resolve(spec, reads).map_err(tensor_err)?;
    if !options.conj.is_none() && uses_default_order(&options.optimize) {
        if let Some(plan) = binary_dot_plan(reads, &subscripts) {
            let lhs_conj = options.conj.get(0).is_yes();
            let rhs_conj = options.conj.get(1).is_yes();
            return execute_binary_dot_plan_with_conj(exec, reads, &plan, lhs_conj, rhs_conj);
        }
    }
    let plan = ConcreteEinsumPlan::prepare_planned(
        read_input_specs(reads),
        &subscripts,
        &options.optimize,
        options.conj.clone(),
    )
    .map_err(tensor_err)?;
    plan_reads(&plan, reads, exec)
}

pub(crate) fn einsum<I: EinsumInputs + ?Sized>(
    inputs: &I,
    spec: &(impl EinsumSpec + ?Sized),
    options: &EinsumOptions,
    exec: &mut dyn Engine,
) -> Res<Val<I>> {
    let reads = inputs.reads();
    let result = einsum_erased(&reads, spec.spec(), options, exec)?;
    <I::Repr as Repr>::wrap_value(result)
}

/// The former overwrite entries for default options.
fn einsum_into_plain(
    reads: &[TensorRead<'_>],
    spec: Spec<'_>,
    exec: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> crate::Result<()> {
    match all_owned(reads) {
        Some(owned) => {
            let owned: &[&Tensor] = &owned;
            match spec {
                Spec::Text(t) => OwnedEinsumInto::einsum_into(owned, t, exec, out),
                Spec::Notation(n) => OwnedEinsumInto::einsum_into_notation(owned, n, exec, out),
                Spec::Subscripts(s) => OwnedEinsumInto::einsum_into_subscripts(owned, s, exec, out),
            }
        }
        None => match spec {
            Spec::Text(t) => ReadEinsumInto::einsum_read_into(reads, t, exec, out),
            Spec::Notation(n) => ReadEinsumInto::einsum_read_into_notation(reads, n, exec, out),
            Spec::Subscripts(s) => ReadEinsumInto::einsum_read_into_subscripts(reads, s, exec, out),
        },
    }
}

/// One-shot sampled einsum (#2675): prepare a [`crate::SampledEinsumPlan`]
/// with `options` and execute it.
pub(crate) fn einsum_at<I: EinsumInputs + ?Sized>(
    inputs: &I,
    spec: &(impl EinsumSpec + ?Sized),
    samples: &crate::Samples,
    options: &crate::SampleOptions,
    exec: &mut dyn Engine,
) -> Res<Val<I>> {
    crate::SampledEinsumPlan::prepare(inputs, spec, samples, options)?.execute(inputs, exec)
}

/// Validate destination dtype and shape against a matched exact-output
/// two-operand binary dot without allocating on the success path.
fn validate_fast_binary_dot_output<L: Copy + PartialEq>(
    reads: &[TensorRead<'_>],
    lhs_labels: &[L],
    rhs_labels: &[L],
    output_labels: &[L],
    dtype: tenferro_tensor::DType,
    out: &TensorWrite<'_>,
) -> Res<()> {
    if out.dtype() != dtype {
        return Err(tensor_err(Error::dtype_mismatch(
            INTO_OP,
            dtype,
            out.dtype(),
        )));
    }
    let lhs_shape = reads[0].shape();
    let rhs_shape = reads[1].shape();
    let out_shape = out.shape();
    let shape_matches = out_shape.len() == output_labels.len()
        && output_labels.iter().enumerate().all(|(axis, &label)| {
            binary_dot_output_dim(lhs_shape, rhs_shape, lhs_labels, rhs_labels, label)
                == Some(out_shape[axis])
        });
    if !shape_matches {
        let expected_shape = output_labels
            .iter()
            .map(|&label| {
                binary_dot_output_dim(lhs_shape, rhs_shape, lhs_labels, rhs_labels, label)
            })
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(|| {
                tensor_err(Error::invalid_argument(
                    INTO_OP,
                    "output labels",
                    "an output label is missing from all inputs",
                ))
            })?;
        return Err(tensor_err(Error::shape_mismatch(
            INTO_OP,
            expected_shape,
            out_shape.to_vec(),
        )));
    }
    Ok(())
}

/// Shared allocation-free borrowed-ASCII binary-dot fast path for `einsum_into`
/// (plain and conjugated, all destination modes).
///
/// Returns `Ok(Ok(()))` when handled directly, `Ok(Err(dest))` when the inputs
/// or spec do not match the fast path (returning `dest` untouched for the
/// fallback), or `Err` when destination validation or contraction execution
/// fails.
fn try_einsum_into_fast_ascii<'a, R: Repr>(
    reads: &[TensorRead<'_>],
    spec: Spec<'_>,
    options: &EinsumOptions,
    exec: &mut dyn Engine,
    dest: Dest<R::Write<'a>>,
) -> Res<Result<(), Dest<R::Write<'a>>>> {
    let Spec::Text(text) = spec else {
        return Ok(Err(dest));
    };
    let Some(fast) = fast_ascii_binary_dot_config(reads, text) else {
        return Ok(Err(dest));
    };
    let dest = match dest {
        Dest::Overwrite(out) => Dest::Overwrite(R::erase_write(out)),
        Dest::Accumulate(out) => Dest::Accumulate(R::erase_write(out)),
        Dest::Scaled { out, alpha, beta } => Dest::Scaled {
            out: R::erase_write(out),
            alpha,
            beta,
        },
        other => return Ok(Err(other)),
    };
    let dtype = reads[0].dtype();
    validate_fast_binary_dot_output(
        reads,
        fast.lhs_labels,
        fast.rhs_labels,
        fast.output_labels,
        dtype,
        dest.target(),
    )?;
    let lhs_conj = options.conj.get(0);
    let rhs_conj = options.conj.get(1);
    if !lhs_conj.is_yes() && !rhs_conj.is_yes() && dest.mode() == DestMode::Overwrite {
        let out = dest.into_target();
        execute_binary_dot_config_read_into(exec, reads, fast.order, &fast.config, out)
            .map_err(tensor_err)?;
        return Ok(Ok(()));
    }
    let (out, accumulation) = dest
        .into_accumulation(dtype, lhs_conj, rhs_conj)
        .map_err(Error::from)
        .map_err(tensor_err)?;
    execute_binary_dot_config_read_into_accum(
        exec,
        reads,
        fast.order,
        &fast.config,
        accumulation,
        out,
    )
    .map_err(tensor_err)?;
    Ok(Ok(()))
}

pub(crate) fn einsum_into<I: EinsumInputs + ?Sized>(
    inputs: &I,
    spec: &(impl EinsumSpec + ?Sized),
    options: &EinsumOptions,
    exec: &mut dyn Engine,
    dest: Dest<Write<'_, I>>,
) -> Res<()> {
    let reads = inputs.reads();
    let spec = spec.spec();
    let is_plain_overwrite = options.is_plain() && dest.mode() == DestMode::Overwrite;
    if !is_plain_overwrite {
        check_mask(&options.conj, reads.len())?;
    }
    let dest = if uses_default_order(&options.optimize) {
        match try_einsum_into_fast_ascii::<I::Repr>(&reads, spec, options, exec, dest)? {
            Ok(()) => return Ok(()),
            Err(dest) => dest,
        }
    } else {
        dest
    };
    if is_plain_overwrite {
        let out = <I::Repr as Repr>::erase_write(dest.into_target());
        return einsum_into_plain(&reads, spec, exec, out).map_err(tensor_err);
    }
    let subscripts = resolve(spec, &reads).map_err(tensor_err)?;
    if !options.conj.is_none() && uses_default_order(&options.optimize) {
        if let Some(binary_dot) = binary_dot_plan(&reads, &subscripts) {
            let dtype = reads[0].dtype();
            let expected_shape = output_shape_for_reads(&subscripts, &reads).ok_or_else(|| {
                tensor_err(Error::invalid_argument(
                    OP,
                    "output labels",
                    "an output label is missing from all inputs",
                ))
            })?;
            let overwrite = dest.mode() == DestMode::Overwrite;
            let (out, mut accumulation) = dest.into_accumulation(dtype, Conj::No, Conj::No)?;
            let out = <I::Repr as Repr>::erase_write(out);
            if out.dtype() != dtype {
                return Err(tensor_err(Error::dtype_mismatch(OP, dtype, out.dtype())));
            }
            if out.shape() != expected_shape.as_slice() {
                return Err(tensor_err(Error::shape_mismatch(
                    OP,
                    expected_shape,
                    out.shape().to_vec(),
                )));
            }
            accumulation.lhs_conj = options.conj.get(0).is_yes();
            accumulation.rhs_conj = options.conj.get(1).is_yes();
            return execute_binary_dot_plan_with_conj_into_accum(
                exec,
                &reads,
                &binary_dot,
                accumulation,
                overwrite,
                out,
            );
        }
    }
    let plan = ConcreteEinsumPlan::prepare_planned(
        read_input_specs(&reads),
        &subscripts,
        &options.optimize,
        options.conj.clone(),
    )
    .map_err(tensor_err)?;
    plan_into_reads::<I::Repr>(&plan, &reads, exec, dest)
}

// ------------------------------------------------------------------ the plan

/// Runs `plan` on borrowed reads, applying its conjugation.
pub(crate) fn plan_reads(
    plan: &ConcreteEinsumPlan,
    reads: &[TensorRead<'_>],
    exec: &mut dyn Engine,
) -> Res<Tensor> {
    if plan.conj_mask().is_none() {
        return match all_owned(reads) {
            Some(owned) => plan.run_owned(&owned[..], exec),
            None => plan.run_reads(reads, exec),
        }
        .map_err(tensor_err);
    }
    if let Some(result) = plan
        .run_binary_dot_conj_reads(reads, exec)
        .map_err(tensor_err)?
    {
        return Ok(result);
    }
    let conj = conjugate(reads, plan.conj_mask(), exec)?;
    let reads = substituted(reads, &conj);
    plan.run_reads(&reads[..], exec).map_err(tensor_err)
}

/// Writes `plan` on borrowed reads into a destination of representation `R`.
///
/// A conjugated two-operand contraction that lowers to one `dot_general` passes
/// its conjugation flags to the contraction and allocates no operand copy; the
/// output permutation, when any, is applied to the dot result. Other paths
/// (more than two operands or a contraction that is not one `dot_general`)
/// conjugate the selected operands first, exactly as [`plan_reads`] and the
/// owned entrance do, so `einsum` and `einsum_into` with the same options give
/// equal values. The sign of an exact zero may differ between the flag-carrying
/// kernel and an explicitly conjugated input (#410, formerly #2580).
pub(crate) fn plan_into_reads<R: Repr>(
    plan: &ConcreteEinsumPlan,
    reads: &[TensorRead<'_>],
    exec: &mut dyn Engine,
    dest: Dest<R::Write<'_>>,
) -> Res<()> {
    let mask = plan.conj_mask();
    if mask.is_none() && dest.mode() == DestMode::Overwrite {
        let out = R::erase_write(dest.into_target());
        return match all_owned(reads) {
            Some(owned) => plan.run_owned_into(&owned[..], exec, out),
            None => plan.run_reads_into(reads, exec, out),
        }
        .map_err(tensor_err);
    }
    if plan.conj_binary_dot_plan().is_some() {
        let dtype = reads.first().map(TensorRead::dtype).ok_or_else(|| {
            tensor_err(Error::invalid_argument(
                OP,
                "inputs",
                "einsum requires at least one input tensor",
            ))
        })?;
        let overwrite = dest.mode() == DestMode::Overwrite;
        let (out, accumulation) = dest.into_accumulation(dtype, Conj::No, Conj::No)?;
        let out = R::erase_write(out);
        return plan
            .run_binary_dot_conj_into_accum(reads, exec, accumulation, overwrite, out)
            .map_err(tensor_err);
    }
    let conj = conjugate(reads, mask, exec)?;
    let reads = substituted(reads, &conj);
    if dest.mode() == DestMode::Overwrite {
        let out = R::erase_write(dest.into_target());
        return plan
            .run_reads_into(&reads[..], exec, out)
            .map_err(tensor_err);
    }
    let dtype = reads.first().map(TensorRead::dtype).ok_or_else(|| {
        tensor_err(Error::invalid_argument(
            OP,
            "inputs",
            "einsum requires at least one input tensor",
        ))
    })?;
    let (out, accumulation) = dest.into_accumulation(dtype, Conj::No, Conj::No)?;
    let out = R::erase_write(out);
    plan.run_reads_into_accum(&reads[..], exec, accumulation, out)
        .map_err(tensor_err)
}

// ------------------------------------------------------------------- tensordot

pub(crate) fn tensordot<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    axes: TensorDotAxes<'_>,
    exec: &mut dyn Engine,
) -> Res<<X::Repr as Repr>::Value> {
    let (a, b) = (a.as_read(), b.as_read());
    let result = match (a.as_tensor(), b.as_tensor()) {
        (Some(ta), Some(tb)) => crate::concrete::tensordot_owned(ta, tb, axes, exec),
        _ => crate::concrete::tensordot_reads(a, b, axes, exec),
    }
    .map_err(|e| e.into_tensor_error("tensordot"))?;
    <X::Repr as Repr>::wrap_value(result)
}
