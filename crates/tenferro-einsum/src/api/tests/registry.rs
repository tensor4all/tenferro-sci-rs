//! The guards of the generated einsum grammar (#2552 §4.4), the error causes
//! (§6.5) and the generated documentation check (§4.5).

use std::error::Error as StdError;

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor};
use tenferro_tensor::{
    Conj, DType, Dest, ErrorKind, ShapeMismatch, StridedSliceSpec, Tensor, TensorRead,
    TensorScalar, ValidationKind,
};

use crate::api::registry::{api_docs_sync, API_OPS};
use crate::{
    ConcreteEinsumPlan, ConjMask, EinsumOps, EinsumOptimize, EinsumOptions, TensorDotAxes,
    TensordotOps, TracedEinsumOps, TracedTensordotOps,
};

type R<T> = Result<T, Box<dyn StdError>>;

fn bits(t: &Tensor) -> R<Vec<u64>> {
    let mut out: Vec<u64> = t.shape().iter().map(|&d| d as u64).collect();
    out.push(u64::MAX);
    match t.dtype() {
        DType::F64 => out.extend(t.as_slice::<f64>()?.iter().map(|x| x.to_bits())),
        DType::C64 => out.extend(
            t.as_slice::<Complex64>()?
                .iter()
                .flat_map(|x| [x.re.to_bits(), x.im.to_bits()]),
        ),
        other => return Err(format!("dtype {other:?}").into()),
    }
    Ok(out)
}

/// Equal values, shape and dtype; `+0.0` and `-0.0` compare equal. The
/// allocating and `_into` routes agree on values, but on some hosts (notably
/// x86_64) they may differ in the sign of an exactly cancelled zero.
fn same_values(a: &Tensor, b: &Tensor) -> R<bool> {
    if a.shape() != b.shape() || a.dtype() != b.dtype() {
        return Ok(false);
    }
    Ok(match a.dtype() {
        DType::F32 => a
            .as_slice::<f32>()?
            .iter()
            .zip(b.as_slice::<f32>()?)
            .all(|(x, y)| x == y),
        DType::F64 => a
            .as_slice::<f64>()?
            .iter()
            .zip(b.as_slice::<f64>()?)
            .all(|(x, y)| x == y),
        DType::C32 => a
            .as_slice::<Complex32>()?
            .iter()
            .zip(b.as_slice::<Complex32>()?)
            .all(|(x, y)| x.re == y.re && x.im == y.im),
        DType::C64 => a
            .as_slice::<Complex64>()?
            .iter()
            .zip(b.as_slice::<Complex64>()?)
            .all(|(x, y)| x.re == y.re && x.im == y.im),
        other => return Err(format!("dtype {other:?}").into()),
    })
}

/// Integer-valued data, so every summation order is exact and layouts can be
/// compared bit for bit.
fn ints(shape: &[usize], seed: i64) -> R<Tensor> {
    let n: usize = shape.iter().product();
    Ok(Tensor::from_vec_col_major(
        shape.to_vec(),
        (0..n as i64)
            .map(|i| ((i * 7 + seed) % 11 - 5) as f64)
            .collect::<Vec<_>>(),
    )?)
}

fn cints(shape: &[usize], seed: i64) -> R<Tensor> {
    let n: usize = shape.iter().product();
    Ok(Tensor::from_vec_col_major(
        shape.to_vec(),
        (0..n as i64)
            .map(|i| {
                Complex64::new(
                    ((i * 7 + seed) % 11 - 5) as f64,
                    ((i * 3 + seed) % 5 - 2) as f64,
                )
            })
            .collect::<Vec<_>>(),
    )?)
}

fn run_traced(outputs: &[&TracedTensor]) -> R<Vec<Tensor>> {
    let program = GraphCompiler::new().compile(outputs, &[])?;
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
    builder.install_extension_module(crate::extension_module::<CpuEngine>(
        tenferro_cpu::runtime_engine_id()?,
    )?)?;
    let runtime = builder.build()?;
    let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
    let results = {
        let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
        runtime.run(&mut engines, &prepared, &[])?
    };
    results
        .into_iter()
        .map(|r| r.into_tensor(&mut engine).map_err(Into::into))
        .collect()
}

fn traced_of(trace: &TraceContext, t: &Tensor) -> R<TracedTensor> {
    Ok(trace.from_tensor_concrete_shape(t.duplicate()?)?)
}

// ------------------------------------------------------------ 1. forwarding

/// `(op, layer)` -> bits of the plain call and of `_with(default)`.
fn forwarding(op: &str, layer: &str, complex: bool) -> R<(Vec<u64>, Vec<u64>)> {
    let mk = |s: &[usize], seed| {
        if complex {
            cints(s, seed)
        } else {
            ints(s, seed)
        }
    };
    let (a, b, c) = (mk(&[2, 3], 1)?, mk(&[3, 4], 2)?, mk(&[4, 2], 3)?);
    let mut e = CpuEngine::serial();
    match (op, layer) {
        ("einsum", "concrete") => Ok((
            bits(&[&a, &b, &c].einsum("ij,jk,kl->il", &mut e)?)?,
            bits(&[&a, &b, &c].einsum_with("ij,jk,kl->il", &EinsumOptions::default(), &mut e)?)?,
        )),
        ("einsum_at", "concrete") => {
            let samples = crate::Samples::new(
                [u32::from(b'i'), u32::from(b'l')],
                3,
                vec![1, 0, 1, 0, 1, 0],
            );
            Ok((
                bits(&[&a, &b, &c].einsum_at("ij,jk,kl->il", &samples, &mut e)?)?,
                bits(&[&a, &b, &c].einsum_at_with(
                    "ij,jk,kl->il",
                    &samples,
                    &crate::SampleOptions::default(),
                    &mut e,
                )?)?,
            ))
        }
        ("tensordot", "concrete_tensordot") => Ok((
            bits(&a.tensordot(&b, TensorDotAxes::Count(1), &mut e)?)?,
            bits(&a.tensordot(&b, TensorDotAxes::Count(1), &mut e)?)?,
        )),
        ("einsum", "traced") => {
            let trace = TraceContext::new();
            let (ta, tb, tc) = (
                traced_of(&trace, &a)?,
                traced_of(&trace, &b)?,
                traced_of(&trace, &c)?,
            );
            let p = trace.einsum(&[&ta, &tb, &tc], "ij,jk,kl->il")?;
            let w =
                trace.einsum_with(&[&ta, &tb, &tc], "ij,jk,kl->il", &EinsumOptions::default())?;
            let out = run_traced(&[&p, &w])?;
            Ok((bits(&out[0])?, bits(&out[1])?))
        }
        ("tensordot", "traced_tensordot") => {
            let trace = TraceContext::new();
            let (ta, tb) = (traced_of(&trace, &a)?, traced_of(&trace, &b)?);
            let p = ta.tensordot(&tb, TensorDotAxes::Count(1))?;
            let w = ta.tensordot(&tb, TensorDotAxes::Count(1))?;
            let out = run_traced(&[&p, &w])?;
            Ok((bits(&out[0])?, bits(&out[1])?))
        }
        #[cfg(feature = "autodiff")]
        (op, "eager") => {
            use crate::EagerEinsumOps;
            let runtime = tenferro_ad::EagerRuntime::new()?;
            let (p, w) = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
                let xa = s.constant_from(a.duplicate()?)?;
                let xb = s.constant_from(b.duplicate()?)?;
                let xc = s.constant_from(c.duplicate()?)?;
                if op == "einsum" {
                    Ok::<_, tenferro_ad::Error>((
                        s.einsum(&[&xa, &xb, &xc], "ij,jk,kl->il")?,
                        s.einsum_with(&[&xa, &xb, &xc], "ij,jk,kl->il", &EinsumOptions::default())?,
                    ))
                } else if op == "einsum_at" {
                    let samples = crate::Samples::new(
                        [u32::from(b'i'), u32::from(b'l')],
                        3,
                        vec![1, 0, 1, 0, 1, 0],
                    );
                    Ok((
                        s.einsum_at(&[&xa, &xb, &xc], "ij,jk,kl->il", &samples)?,
                        s.einsum_at_with(
                            &[&xa, &xb, &xc],
                            "ij,jk,kl->il",
                            &samples,
                            &crate::SampleOptions::default(),
                        )?,
                    ))
                } else {
                    Ok((
                        s.tensordot(&xa, &xb, TensorDotAxes::Count(1))?,
                        s.tensordot(&xa, &xb, TensorDotAxes::Count(1))?,
                    ))
                }
            })?;
            Ok((
                bits(
                    &p.runtime()
                        .with_eager_session(&mut e, |s| s.duplicate_value(&p))?,
                )?,
                bits(
                    &w.runtime()
                        .with_eager_session(&mut e, |s| s.duplicate_value(&w))?,
                )?,
            ))
        }
        other => Err(format!("no forwarding case for {other:?}").into()),
    }
}

#[test]
fn every_registry_op_and_layer_forwards_plain_to_with_default_bit_for_bit() -> R<()> {
    let mut checked = 0;
    for op in API_OPS {
        for layer in op.layers {
            if *layer == "eager" && cfg!(not(feature = "autodiff")) {
                continue;
            }
            for complex in [false, true] {
                let (plain, with) = forwarding(op.name, layer, complex)?;
                assert_eq!(plain, with, "{layer}.{} complex={complex}", op.name);
                checked += 1;
            }
        }
    }
    let expected = if cfg!(feature = "autodiff") { 16 } else { 10 };
    assert_eq!(checked, expected);
    Ok(())
}

// ---------------------------------------------------------- 2. input shapes

#[test]
fn every_input_kind_returns_the_owned_result() -> R<()> {
    let mut e = CpuEngine::serial();
    let a = ints(&[3, 3], 1)?;
    let b = ints(&[3, 3], 4)?;
    let ta = a.as_typed::<f64>().ok_or("typed")?.duplicate()?;
    let tb = b.as_typed::<f64>().ok_or("typed")?.duplicate()?;
    let want = |l: &Tensor, r: &Tensor, e: &mut CpuEngine| -> R<Vec<u64>> {
        bits(&[l, r].einsum("ij,jk->ik", e)?)
    };
    let base = want(&a, &b, &mut e)?;

    // compact borrowed view
    let reads = [TensorRead::from_tensor(&a), TensorRead::from_tensor(&b)];
    assert_eq!(
        bits(&reads.einsum("ij,jk->ik", &mut e)?)?,
        base,
        "compact view"
    );
    // typed tensors
    let typed = [&ta, &tb].einsum("ij,jk->ik", &mut e)?;
    assert_eq!(bits(&Tensor::from_typed(typed))?, base, "typed");
    // transposed and negative-stride views against the materialized matrix
    for (label, view) in [
        ("transposed", ta.as_view().transpose_view([1, 0])?),
        (
            "negative-stride",
            ta.as_view()
                .slice_view(&[StridedSliceSpec::reverse(), StridedSliceSpec::reverse()])?,
        ),
    ] {
        let mut data = Vec::new();
        for col in 0..3 {
            for row in 0..3 {
                data.push(*view.get(&[row, col]).ok_or("index")?);
            }
        }
        let logical = Tensor::from_vec_col_major(vec![3, 3], data)?;
        let expected = want(&logical, &b, &mut e)?;
        let views = [view.clone(), tb.as_view()];
        let got = views.einsum("ij,jk->ik", &mut e)?;
        assert_eq!(
            bits(&Tensor::from_typed(got))?,
            expected,
            "{label} typed view"
        );
        let erased = [
            TensorRead::from_view(f64::tensor_view(view)),
            TensorRead::from_tensor(&b),
        ];
        assert_eq!(
            bits(&erased.einsum("ij,jk->ik", &mut e)?)?,
            expected,
            "{label} erased view"
        );
    }
    Ok(())
}

// ------------------------------------------------------------------ 3. _into

fn filled(shape: &[usize], v: f64) -> R<Tensor> {
    Ok(Tensor::from_vec_col_major(
        shape.to_vec(),
        vec![v; shape.iter().product()],
    )?)
}

#[test]
fn einsum_into_honours_every_destination_mode() -> R<()> {
    let mut e = CpuEngine::serial();
    let o = EinsumOptions::default();
    for (spec, inputs, shape) in [
        (
            "ij,jk->ik",
            vec![ints(&[2, 3], 1)?, ints(&[3, 2], 2)?],
            vec![2, 2],
        ),
        (
            "ij,jk,kl->il",
            vec![ints(&[2, 3], 1)?, ints(&[3, 4], 2)?, ints(&[4, 2], 3)?],
            vec![2, 2],
        ),
    ] {
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let r = refs.einsum(spec, &mut e)?;
        let r = r.as_slice::<f64>()?.to_vec();
        // Overwrite never reads the destination.
        for poison in [f64::NAN, -0.0, f64::INFINITY] {
            let mut out = filled(&shape, poison)?;
            refs.einsum_into(spec, &o, &mut e, Dest::overwrite(&mut out))?;
            assert_eq!(out.as_slice::<f64>()?, &r[..], "{spec} overwrite {poison}");
        }
        // Accumulate adds.
        let mut out = filled(&shape, 1.5)?;
        refs.einsum_into(spec, &o, &mut e, Dest::accumulate(&mut out))?;
        let want: Vec<f64> = r.iter().map(|x| x + 1.5).collect();
        assert_eq!(out.as_slice::<f64>()?, &want[..], "{spec} accumulate");
        // Scaled with beta = 0 leaks no NaN and no -0.
        for poison in [f64::NAN, -0.0] {
            let mut out = filled(&shape, poison)?;
            refs.einsum_into(spec, &o, &mut e, Dest::scaled(&mut out, 2.0, 0.0))?;
            let want: Vec<u64> = r.iter().map(|x| (2.0 * x + 0.0).to_bits()).collect();
            let got: Vec<u64> = out.as_slice::<f64>()?.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, want, "{spec} scaled beta=0 over {poison}");
        }
        // Scaled with alpha and beta.
        let mut out = filled(&shape, 2.0)?;
        refs.einsum_into(spec, &o, &mut e, Dest::scaled(&mut out, 3.0, 0.5))?;
        let want: Vec<f64> = r.iter().map(|x| 3.0 * x + 1.0).collect();
        assert_eq!(out.as_slice::<f64>()?, &want[..], "{spec} scaled");
    }
    Ok(())
}

// ----------------------------------------------- 4. refusals and omissions

#[test]
fn refusals_happen_before_any_write() -> R<()> {
    let mut e = CpuEngine::serial();
    let (a, b) = (ints(&[2, 3], 1)?, ints(&[3, 2], 2)?);
    // A conjugation mask longer than the input list.
    let o = EinsumOptions::default().conj(ConjMask::new([Conj::No, Conj::No, Conj::Yes]));
    let mut out = filled(&[2, 2], 7.0)?;
    let err = [&a, &b]
        .einsum_into("ij,jk->ik", &o, &mut e, Dest::accumulate(&mut out))
        .expect_err("mask longer than the inputs");
    assert_eq!(
        err.kind(),
        ErrorKind::Validation(ValidationKind::InvalidArgument),
        "{err}"
    );
    assert_eq!(out.as_slice::<f64>()?, &[7.0; 4]);
    // A scaled destination whose scalars have another dtype.
    let mut out = filled(&[2, 2], 7.0)?;
    let err = [&a, &b]
        .einsum_into(
            "ij,jk->ik",
            &EinsumOptions::default(),
            &mut e,
            Dest::scaled(&mut out, 1.0_f32, 0.0_f32),
        )
        .expect_err("scalar dtype");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(out.as_slice::<f64>()?, &[7.0; 4]);
    // An explicit path that does not fit is refused, never ignored.
    let bad = EinsumOptions::default().optimize(EinsumOptimize::Path(vec![(0, 5)]));
    let c = ints(&[2, 2], 3)?;
    assert!([&a, &b, &c]
        .einsum_with("ij,jk,kl->il", &bad, &mut e)
        .is_err());
    assert!(ConcreteEinsumPlan::prepare(&[&a, &b, &c], "ij,jk,kl->il", &bad).is_err());
    Ok(())
}

#[test]
fn einsum_in_a_lane_is_unsupported_and_leaves_the_destination() -> R<()> {
    use tenferro_cpu::BufferPool;
    let (a, b) = (ints(&[2, 3], 1)?, ints(&[3, 2], 2)?);
    let mut engine = CpuEngine::serial();
    let mut pools = [BufferPool::new()];
    let kinds = engine.with_lanes(&[1], &mut pools, |_, lane| {
        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![7.0_f64; 4]).ok();
        let fresh = [&a, &b]
            .einsum("ij,jk->ik", lane)
            .map(|_| ())
            .map_err(|e| e.kind());
        let into = match out.as_mut() {
            Some(out) => [&a, &b]
                .einsum_into(
                    "ij,jk->ik",
                    &EinsumOptions::default(),
                    lane,
                    Dest::overwrite(out),
                )
                .map_err(|e| e.kind()),
            None => Ok(()),
        };
        let untouched = out
            .as_ref()
            .and_then(|o| o.as_slice::<f64>().ok().map(|s| s == [7.0; 4]));
        (fresh, into, untouched)
    })?;
    let (fresh, into, untouched) = &kinds[0];
    assert_eq!(fresh, &Err(ErrorKind::Unsupported));
    assert_eq!(into, &Err(ErrorKind::Unsupported));
    assert_eq!(untouched, &Some(true));
    Ok(())
}

// ------------------------------------------------- options are honoured

#[test]
fn conjugation_mask_conjugates_the_selected_operands_on_every_layer() -> R<()> {
    let mut e = CpuEngine::serial();
    let (a, b, c) = (cints(&[2, 3], 1)?, cints(&[3, 2], 2)?, cints(&[2, 2], 3)?);
    let conj = |t: &Tensor, e: &mut CpuEngine| -> R<Tensor> {
        Ok(tenferro_tensor::TensorElementwise::conj_read(
            e,
            TensorRead::from_tensor(t),
        )?)
    };
    let (ca, cc) = (conj(&a, &mut e)?, conj(&c, &mut e)?);
    for (spec, inputs, explicit, flag_route) in [
        ("ij,jk->ik", vec![&a, &b], vec![&ca, &b], true),
        ("ij,jk,kl->il", vec![&a, &b, &c], vec![&ca, &b, &cc], false),
    ] {
        let mask = ConjMask::new([Conj::Yes, Conj::No, Conj::Yes]);
        let mask = ConjMask::new((0..inputs.len()).map(|i| mask.get(i)));
        let o = EinsumOptions::default().conj(mask);
        let want = explicit.einsum(spec, &mut e)?;
        let want_bits = bits(&want)?;
        let concrete = inputs.einsum_with(spec, &o, &mut e)?;
        if flag_route {
            assert!(same_values(&concrete, &want)?, "concrete {spec}");
        } else {
            assert_eq!(bits(&concrete)?, want_bits, "concrete {spec}");
        }
        // `_into`: the selected operands are conjugated by the contraction
        // flags where the path supports them (#410); the explicit inputs are
        // the value reference.
        let zero = || Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(0.0, 0.0); 4]);
        let (mut out, mut want_into) = (zero()?, zero()?);
        inputs.einsum_into(spec, &o, &mut e, Dest::overwrite(&mut out))?;
        explicit.einsum_into(
            spec,
            &EinsumOptions::default(),
            &mut e,
            Dest::overwrite(&mut want_into),
        )?;
        if flag_route {
            assert!(same_values(&out, &want_into)?, "concrete into {spec}");
        } else {
            assert_eq!(bits(&out)?, bits(&want_into)?, "concrete into {spec}");
        }
        assert!(same_values(&out, &want)?, "concrete into values {spec}");
        // the plan
        let plan = ConcreteEinsumPlan::prepare(&inputs, spec, &o)?;
        let planned = plan.execute(&inputs, &mut e)?;
        if flag_route {
            assert!(same_values(&planned, &want)?, "plan {spec}");
        } else {
            assert_eq!(bits(&planned)?, want_bits, "plan {spec}");
        }
        // traced
        let trace = TraceContext::new();
        let ts: Vec<TracedTensor> = inputs
            .iter()
            .map(|t| traced_of(&trace, t))
            .collect::<R<_>>()?;
        let refs: Vec<&TracedTensor> = ts.iter().collect();
        let t = trace.einsum_with(&refs, spec, &o)?;
        assert_eq!(bits(&run_traced(&[&t])?[0])?, want_bits, "traced {spec}");
    }
    Ok(())
}

/// #410: a two-operand `dot_general` with a conjugation mask carries the flag
/// to the contraction and keeps the values of the explicitly conjugated
/// inputs for c32/c64, either or both operands conjugated, exact or permuted
/// output, and every destination mode; real dtypes are unchanged.
#[test]
fn conjugated_two_operand_values_match_explicit_conjugation_for_c32_c64_and_real() -> R<()> {
    let mut e = CpuEngine::serial();
    let conj = |t: &Tensor, e: &mut CpuEngine| -> R<Tensor> {
        Ok(tenferro_tensor::TensorElementwise::conj_read(
            e,
            TensorRead::from_tensor(t),
        )?)
    };
    macro_rules! check_complex {
        ($ty:ty, $alpha:expr, $beta:expr, $initial:expr, $zero:expr) => {{
            let lhs = Tensor::from_vec_col_major(
                vec![2, 3],
                vec![
                    <$ty>::new(1.0, -0.5),
                    <$ty>::new(-2.0, 1.5),
                    <$ty>::new(0.5, 2.0),
                    <$ty>::new(3.0, 0.25),
                    <$ty>::new(-1.0, -2.5),
                    <$ty>::new(2.0, 1.0),
                ],
            )?;
            let rhs = Tensor::from_vec_col_major(
                vec![2, 4],
                (0..8)
                    .map(|i| {
                        <$ty>::new(
                            ((i as f64) * 0.5 - 1.0) as _,
                            (0.75 - (i as f64) * 0.25) as _,
                        )
                    })
                    .collect::<Vec<_>>(),
            )?;
            let (clhs, crhs) = (conj(&lhs, &mut e)?, conj(&rhs, &mut e)?);
            for (lhs_conj, rhs_conj) in [(true, false), (false, true), (true, true)] {
                let mask = ConjMask::new([
                    if lhs_conj { Conj::Yes } else { Conj::No },
                    if rhs_conj { Conj::Yes } else { Conj::No },
                ]);
                let options = EinsumOptions::default().conj(mask);
                let plain = EinsumOptions::default();
                let explicit = [
                    if lhs_conj { &clhs } else { &lhs },
                    if rhs_conj { &crhs } else { &rhs },
                ];
                for (spec, out_shape) in [("ki,kj->ij", vec![3, 4]), ("ki,kj->ji", vec![4, 3])] {
                    let at = format!("{spec} conj=({lhs_conj}, {rhs_conj})");
                    let owned = [&lhs, &rhs].einsum_with(spec, &options, &mut e)?;
                    let want = explicit.einsum(spec, &mut e)?;
                    assert!(same_values(&owned, &want)?, "owned {at}");
                    let fill = |v: $ty| -> R<Tensor> {
                        Tensor::from_vec_col_major(
                            out_shape.clone(),
                            vec![v; out_shape.iter().product()],
                        )
                        .map_err(Into::into)
                    };
                    let (mut out, mut want_out) = (fill($zero)?, fill($zero)?);
                    [&lhs, &rhs].einsum_into(spec, &options, &mut e, Dest::overwrite(&mut out))?;
                    explicit.einsum_into(spec, &plain, &mut e, Dest::overwrite(&mut want_out))?;
                    assert!(same_values(&out, &want_out)?, "overwrite {at}");
                    let (mut out, mut want_out) = (fill($initial)?, fill($initial)?);
                    [&lhs, &rhs].einsum_into(spec, &options, &mut e, Dest::accumulate(&mut out))?;
                    explicit.einsum_into(spec, &plain, &mut e, Dest::accumulate(&mut want_out))?;
                    assert!(same_values(&out, &want_out)?, "accumulate {at}");
                    let (mut out, mut want_out) = (fill($initial)?, fill($initial)?);
                    [&lhs, &rhs].einsum_into(
                        spec,
                        &options,
                        &mut e,
                        Dest::scaled(&mut out, $alpha, $beta),
                    )?;
                    explicit.einsum_into(
                        spec,
                        &plain,
                        &mut e,
                        Dest::scaled(&mut want_out, $alpha, $beta),
                    )?;
                    assert!(same_values(&out, &want_out)?, "scaled {at}");
                }
            }
        }};
    }
    check_complex!(
        Complex32,
        Complex32::new(2.0, 1.0),
        Complex32::new(0.5, -0.25),
        Complex32::new(1.0, -1.0),
        Complex32::new(0.0, 0.0)
    );
    check_complex!(
        Complex64,
        Complex64::new(2.0, 1.0),
        Complex64::new(0.5, -0.25),
        Complex64::new(1.0, -1.0),
        Complex64::new(0.0, 0.0)
    );

    // Real dtypes have no conjugation; the flagged route is the plain route.
    macro_rules! check_real {
        ($ty:ty) => {{
            let lhs = Tensor::from_vec_col_major(
                vec![2, 3],
                vec![1.0, -2.0, 0.5, 3.0, -1.0, 2.0]
                    .into_iter()
                    .map(|value| value as $ty)
                    .collect::<Vec<_>>(),
            )?;
            let rhs = Tensor::from_vec_col_major(
                vec![2, 4],
                (0..8).map(|i| i as $ty * 0.5 - 1.0).collect::<Vec<_>>(),
            )?;
            let options = EinsumOptions::default().conj(ConjMask::new([Conj::Yes, Conj::No]));
            let plain = EinsumOptions::default();
            for spec in ["ki,kj->ij", "ki,kj->ji"] {
                let got = [&lhs, &rhs].einsum_with(spec, &options, &mut e)?;
                let want = [&lhs, &rhs].einsum_with(spec, &plain, &mut e)?;
                assert!(same_values(&got, &want)?, "real {spec}");
                let shape = want.shape().to_vec();
                let fill = || -> R<Tensor> {
                    Tensor::from_vec_col_major(
                        shape.clone(),
                        vec![0.0 as $ty; shape.iter().product()],
                    )
                    .map_err(Into::into)
                };
                let (mut got_out, mut want_out) = (fill()?, fill()?);
                [&lhs, &rhs].einsum_into(spec, &options, &mut e, Dest::overwrite(&mut got_out))?;
                [&lhs, &rhs].einsum_into(spec, &plain, &mut e, Dest::overwrite(&mut want_out))?;
                assert!(same_values(&got_out, &want_out)?, "real into {spec}");
            }
        }};
    }
    check_real!(f32);
    check_real!(f64);
    Ok(())
}

/// #410: a contraction whose dot result needs a post-contraction output
/// permutation (`bij,bjk->bik`) cannot be made exact by swapping operands, so
/// it exercises the permuted binary-dot plan, both entrances, every destination
/// mode and both plan methods.
#[test]
fn conjugated_permuted_two_operand_values_match_explicit_conjugation() -> R<()> {
    let mut e = CpuEngine::serial();
    let conj = |t: &Tensor, e: &mut CpuEngine| -> R<Tensor> {
        Ok(tenferro_tensor::TensorElementwise::conj_read(
            e,
            TensorRead::from_tensor(t),
        )?)
    };
    macro_rules! check_complex {
        ($ty:ty, $alpha:expr, $beta:expr, $initial:expr) => {{
            let lhs = Tensor::from_vec_col_major(
                vec![2, 2, 3],
                (0..12)
                    .map(|i| {
                        <$ty>::new(
                            ((i as f64) * 0.5 - 2.0) as _,
                            (1.25 - (i as f64) * 0.25) as _,
                        )
                    })
                    .collect::<Vec<_>>(),
            )?;
            let rhs = Tensor::from_vec_col_major(
                vec![2, 3, 4],
                (0..24)
                    .map(|i| {
                        <$ty>::new(
                            ((i as f64) * 0.25 - 1.5) as _,
                            (0.75 - (i as f64) * 0.125) as _,
                        )
                    })
                    .collect::<Vec<_>>(),
            )?;
            let spec = "bij,bjk->bik";
            let out_shape = vec![2, 2, 4];
            let (clhs, crhs) = (conj(&lhs, &mut e)?, conj(&rhs, &mut e)?);
            for (lhs_conj, rhs_conj) in [(true, false), (false, true), (true, true)] {
                let mask = ConjMask::new([
                    if lhs_conj { Conj::Yes } else { Conj::No },
                    if rhs_conj { Conj::Yes } else { Conj::No },
                ]);
                let options = EinsumOptions::default().conj(mask);
                let plain = EinsumOptions::default();
                let explicit = [
                    if lhs_conj { &clhs } else { &lhs },
                    if rhs_conj { &crhs } else { &rhs },
                ];
                let at = format!("{spec} conj=({lhs_conj}, {rhs_conj})");
                let owned = [&lhs, &rhs].einsum_with(spec, &options, &mut e)?;
                let want = explicit.einsum(spec, &mut e)?;
                assert!(same_values(&owned, &want)?, "owned {at}");
                let fill = |v: $ty| -> R<Tensor> {
                    Tensor::from_vec_col_major(
                        out_shape.clone(),
                        vec![v; out_shape.iter().product()],
                    )
                    .map_err(Into::into)
                };
                let zero = <$ty>::new(0.0, 0.0);
                let (mut out, mut want_out) = (fill(zero)?, fill(zero)?);
                [&lhs, &rhs].einsum_into(spec, &options, &mut e, Dest::overwrite(&mut out))?;
                explicit.einsum_into(spec, &plain, &mut e, Dest::overwrite(&mut want_out))?;
                assert!(same_values(&out, &want_out)?, "overwrite {at}");
                assert!(same_values(&out, &want)?, "overwrite values {at}");
                let (mut out, mut want_out) = (fill($initial)?, fill($initial)?);
                [&lhs, &rhs].einsum_into(spec, &options, &mut e, Dest::accumulate(&mut out))?;
                explicit.einsum_into(spec, &plain, &mut e, Dest::accumulate(&mut want_out))?;
                assert!(same_values(&out, &want_out)?, "accumulate {at}");
                let (mut out, mut want_out) = (fill($initial)?, fill($initial)?);
                [&lhs, &rhs].einsum_into(
                    spec,
                    &options,
                    &mut e,
                    Dest::scaled(&mut out, $alpha, $beta),
                )?;
                explicit.einsum_into(
                    spec,
                    &plain,
                    &mut e,
                    Dest::scaled(&mut want_out, $alpha, $beta),
                )?;
                assert!(same_values(&out, &want_out)?, "scaled {at}");

                let plan = ConcreteEinsumPlan::prepare(&[&lhs, &rhs], spec, &options)?;
                assert!(
                    same_values(&plan.execute(&[&lhs, &rhs], &mut e)?, &want)?,
                    "plan execute {at}"
                );
                let (mut out, mut want_out) = (fill(zero)?, fill(zero)?);
                plan.execute_into(&[&lhs, &rhs], &mut e, Dest::overwrite(&mut out))?;
                explicit.einsum_into(spec, &plain, &mut e, Dest::overwrite(&mut want_out))?;
                assert!(same_values(&out, &want_out)?, "plan overwrite {at}");
                let (mut out, mut want_out) = (fill($initial)?, fill($initial)?);
                plan.execute_into(&[&lhs, &rhs], &mut e, Dest::accumulate(&mut out))?;
                explicit.einsum_into(spec, &plain, &mut e, Dest::accumulate(&mut want_out))?;
                assert!(same_values(&out, &want_out)?, "plan accumulate {at}");
                let (mut out, mut want_out) = (fill($initial)?, fill($initial)?);
                plan.execute_into(&[&lhs, &rhs], &mut e, Dest::scaled(&mut out, $alpha, $beta))?;
                explicit.einsum_into(
                    spec,
                    &plain,
                    &mut e,
                    Dest::scaled(&mut want_out, $alpha, $beta),
                )?;
                assert!(same_values(&out, &want_out)?, "plan scaled {at}");
            }
        }};
    }
    check_complex!(
        Complex32,
        Complex32::new(2.0, 1.0),
        Complex32::new(0.5, -0.25),
        Complex32::new(1.0, -1.0)
    );
    check_complex!(
        Complex64,
        Complex64::new(2.0, 1.0),
        Complex64::new(0.5, -0.25),
        Complex64::new(1.0, -1.0)
    );

    macro_rules! check_real {
        ($ty:ty) => {{
            let lhs = Tensor::from_vec_col_major(
                vec![2, 2, 3],
                (0..12).map(|i| (i as $ty) * 0.5 - 2.0).collect::<Vec<_>>(),
            )?;
            let rhs = Tensor::from_vec_col_major(
                vec![2, 3, 4],
                (0..24).map(|i| (i as $ty) * 0.25 - 1.5).collect::<Vec<_>>(),
            )?;
            let spec = "bij,bjk->bik";
            let options = EinsumOptions::default().conj(ConjMask::new([Conj::Yes, Conj::No]));
            let plain = EinsumOptions::default();
            let want = [&lhs, &rhs].einsum_with(spec, &plain, &mut e)?;
            let got = [&lhs, &rhs].einsum_with(spec, &options, &mut e)?;
            assert!(same_values(&got, &want)?, "real owned");
            let shape = want.shape().to_vec();
            let fill = |v: $ty| -> R<Tensor> {
                Tensor::from_vec_col_major(shape.clone(), vec![v; shape.iter().product()])
                    .map_err(Into::into)
            };
            let (mut got_out, mut want_out) = (fill(0.0)?, fill(0.0)?);
            [&lhs, &rhs].einsum_into(spec, &options, &mut e, Dest::overwrite(&mut got_out))?;
            [&lhs, &rhs].einsum_into(spec, &plain, &mut e, Dest::overwrite(&mut want_out))?;
            assert!(same_values(&got_out, &want_out)?, "real into overwrite");
            let plan = ConcreteEinsumPlan::prepare(&[&lhs, &rhs], spec, &options)?;
            assert!(
                same_values(&plan.execute(&[&lhs, &rhs], &mut e)?, &want)?,
                "real plan execute"
            );
            let (mut got_out, mut want_out) = (fill(0.0)?, fill(0.0)?);
            plan.execute_into(&[&lhs, &rhs], &mut e, Dest::overwrite(&mut got_out))?;
            [&lhs, &rhs].einsum_into(spec, &plain, &mut e, Dest::overwrite(&mut want_out))?;
            assert!(
                same_values(&got_out, &want_out)?,
                "real plan into overwrite"
            );
        }};
    }
    check_real!(f32);
    check_real!(f64);
    Ok(())
}

/// #410: fast ASCII `einsum_into` with conjugation matches explicit conjugation
/// for `c32` and `c64`, either or both operands conjugated, original and
/// swapped output orders, every destination mode, at 1 and 4 threads.
#[test]
fn conjugated_two_operand_einsum_into_matches_explicit_conjugation_multithreaded() -> R<()> {
    let mut engines = [
        ("1 thread", CpuEngine::serial()),
        (
            "4 threads",
            CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build()?),
        ),
    ];
    let conj = |t: &Tensor, e: &mut CpuEngine| -> R<Tensor> {
        Ok(tenferro_tensor::TensorElementwise::conj_read(
            e,
            TensorRead::from_tensor(t),
        )?)
    };
    macro_rules! check_complex {
        ($ty:ty, $alpha:expr, $beta:expr, $initial:expr, $zero:expr) => {{
            // Small exact integer components keep parallel and serial
            // accumulation exact without loosening any tolerance.
            let lhs = Tensor::from_vec_col_major(
                vec![400, 12],
                (0..400 * 12)
                    .map(|i| <$ty>::new(((i % 7) as i32 - 3) as _, (((i * 3) % 5) as i32 - 2) as _))
                    .collect::<Vec<_>>(),
            )?;
            let rhs = Tensor::from_vec_col_major(
                vec![400, 4],
                (0..400 * 4)
                    .map(|i| {
                        <$ty>::new(
                            (((i * 5) % 7) as i32 - 3) as _,
                            (((i * 2) % 5) as i32 - 2) as _,
                        )
                    })
                    .collect::<Vec<_>>(),
            )?;
            for (thread_label, e) in &mut engines {
                let (clhs, crhs) = (conj(&lhs, e)?, conj(&rhs, e)?);
                for (lhs_conj, rhs_conj) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let mask = ConjMask::new([
                        if lhs_conj { Conj::Yes } else { Conj::No },
                        if rhs_conj { Conj::Yes } else { Conj::No },
                    ]);
                    let options = EinsumOptions::default().conj(mask);
                    let plain = EinsumOptions::default();
                    let explicit = [
                        if lhs_conj { &clhs } else { &lhs },
                        if rhs_conj { &crhs } else { &rhs },
                    ];
                    for (spec, out_shape) in
                        [("ki,kj->ij", vec![12, 4]), ("ki,kj->ji", vec![4, 12])]
                    {
                        let at = format!("{thread_label} {spec} conj=({lhs_conj}, {rhs_conj})");
                        let fill = |v: $ty| -> R<Tensor> {
                            Tensor::from_vec_col_major(
                                out_shape.clone(),
                                vec![v; out_shape.iter().product()],
                            )
                            .map_err(Into::into)
                        };
                        let (mut out, mut want) = (fill($zero)?, fill($zero)?);
                        [&lhs, &rhs].einsum_into(spec, &options, e, Dest::overwrite(&mut out))?;
                        explicit.einsum_into(spec, &plain, e, Dest::overwrite(&mut want))?;
                        assert!(same_values(&out, &want)?, "overwrite {at}");

                        let (mut out, mut want) = (fill($initial)?, fill($initial)?);
                        [&lhs, &rhs].einsum_into(spec, &options, e, Dest::accumulate(&mut out))?;
                        explicit.einsum_into(spec, &plain, e, Dest::accumulate(&mut want))?;
                        assert!(same_values(&out, &want)?, "accumulate {at}");

                        let (mut out, mut want) = (fill($initial)?, fill($initial)?);
                        [&lhs, &rhs].einsum_into(
                            spec,
                            &options,
                            e,
                            Dest::scaled(&mut out, $alpha, $beta),
                        )?;
                        explicit.einsum_into(
                            spec,
                            &plain,
                            e,
                            Dest::scaled(&mut want, $alpha, $beta),
                        )?;
                        assert!(same_values(&out, &want)?, "scaled {at}");
                    }
                }
            }
        }};
    }
    check_complex!(
        Complex32,
        Complex32::new(2.0, -1.0),
        Complex32::new(0.5, 0.25),
        Complex32::new(1.0, -1.0),
        Complex32::new(0.0, 0.0)
    );
    check_complex!(
        Complex64,
        Complex64::new(2.0, -1.0),
        Complex64::new(0.5, 0.25),
        Complex64::new(1.0, -1.0),
        Complex64::new(0.0, 0.0)
    );
    Ok(())
}

/// #410: fallback routes for conjugated two-operand `einsum_into` (parsed
/// notation, integer subscripts, non-ASCII Unicode labels, ellipsis,
/// non-default optimize, size-1 broadcast, unequal input dtypes) and fast-path
/// error precedence.
#[test]
fn conjugated_two_operand_einsum_into_fallback_and_error_precedence() -> R<()> {
    let mut e = CpuEngine::serial();
    let conj = |t: &Tensor, e: &mut CpuEngine| -> R<Tensor> {
        Ok(tenferro_tensor::TensorElementwise::conj_read(
            e,
            TensorRead::from_tensor(t),
        )?)
    };
    let lhs = cints(&[3, 4], 1)?;
    let rhs = cints(&[3, 5], 2)?;
    let (clhs, crhs) = (conj(&lhs, &mut e)?, conj(&rhs, &mut e)?);
    let mask = ConjMask::new([Conj::Yes, Conj::No]);
    let options = EinsumOptions::default().conj(mask.clone());
    let plain = EinsumOptions::default();
    let explicit = [&clhs, &rhs];
    let fill = |shape: &[usize], v: Complex64| -> R<Tensor> {
        Tensor::from_vec_col_major(shape.to_vec(), vec![v; shape.iter().product()])
            .map_err(Into::into)
    };
    let zero = Complex64::new(0.0, 0.0);
    let initial = Complex64::new(1.5, -0.5);
    let alpha = Complex64::new(2.0, 1.0);
    let beta = Complex64::new(0.5, -0.25);

    // 1. Parsed EinsumNotation fallback.
    let notation = crate::EinsumNotation::parse("ki,kj->ij")?;
    for mode in ["overwrite", "accumulate", "scaled"] {
        let (mut got, mut want) = (fill(&[4, 5], initial)?, fill(&[4, 5], initial)?);
        match mode {
            "overwrite" => {
                [&lhs, &rhs].einsum_into(&notation, &options, &mut e, Dest::overwrite(&mut got))?;
                explicit.einsum_into(&notation, &plain, &mut e, Dest::overwrite(&mut want))?;
            }
            "accumulate" => {
                [&lhs, &rhs].einsum_into(
                    &notation,
                    &options,
                    &mut e,
                    Dest::accumulate(&mut got),
                )?;
                explicit.einsum_into(&notation, &plain, &mut e, Dest::accumulate(&mut want))?;
            }
            _ => {
                [&lhs, &rhs].einsum_into(
                    &notation,
                    &options,
                    &mut e,
                    Dest::scaled(&mut got, alpha, beta),
                )?;
                explicit.einsum_into(
                    &notation,
                    &plain,
                    &mut e,
                    Dest::scaled(&mut want, alpha, beta),
                )?;
            }
        }
        assert!(same_values(&got, &want)?, "notation {mode}");
    }

    // 2. Integer EinsumSubscripts fallback.
    let subscripts = crate::EinsumSubscripts::new(&[&[0, 1], &[0, 2]], &[1, 2]);
    let (mut got, mut want) = (fill(&[4, 5], zero)?, fill(&[4, 5], zero)?);
    [&lhs, &rhs].einsum_into(&subscripts, &options, &mut e, Dest::overwrite(&mut got))?;
    explicit.einsum_into(&subscripts, &plain, &mut e, Dest::overwrite(&mut want))?;
    assert!(same_values(&got, &want)?, "subscripts overwrite");

    // 3. Non-ASCII Unicode label fallback.
    let (mut got, mut want) = (fill(&[4, 5], zero)?, fill(&[4, 5], zero)?);
    [&lhs, &rhs].einsum_into("αi,αj->ij", &options, &mut e, Dest::overwrite(&mut got))?;
    explicit.einsum_into("αi,αj->ij", &plain, &mut e, Dest::overwrite(&mut want))?;
    assert!(same_values(&got, &want)?, "non-ASCII Unicode text");

    // 4. Ellipsis text fallback.
    let blhs = cints(&[2, 3, 4], 3)?;
    let brhs = cints(&[2, 3, 5], 4)?;
    let cblhs = conj(&blhs, &mut e)?;
    let (mut got, mut want) = (fill(&[2, 4, 5], zero)?, fill(&[2, 4, 5], zero)?);
    [&blhs, &brhs].einsum_into(
        "...ki,...kj->...ij",
        &options,
        &mut e,
        Dest::overwrite(&mut got),
    )?;
    [&cblhs, &brhs].einsum_into(
        "...ki,...kj->...ij",
        &plain,
        &mut e,
        Dest::overwrite(&mut want),
    )?;
    assert!(same_values(&got, &want)?, "ellipsis text");

    // 5. Non-default optimize fallback.
    let non_default = EinsumOptions::default()
        .optimize(EinsumOptimize::False)
        .conj(mask.clone());
    let (mut got, mut want) = (fill(&[4, 5], zero)?, fill(&[4, 5], zero)?);
    [&lhs, &rhs].einsum_into("ki,kj->ij", &non_default, &mut e, Dest::overwrite(&mut got))?;
    explicit.einsum_into("ki,kj->ij", &plain, &mut e, Dest::overwrite(&mut want))?;
    assert!(same_values(&got, &want)?, "non-default optimize");

    // 6. Size-1 broadcast fallback (rhs conj).
    let bcast_lhs = cints(&[1, 4], 5)?;
    let bcast_rhs = cints(&[3, 5], 6)?;
    let cbcast_rhs = conj(&bcast_rhs, &mut e)?;
    let rhs_conj_opts = EinsumOptions::default().conj(ConjMask::new([Conj::No, Conj::Yes]));
    let (mut got, mut want) = (fill(&[4, 5], zero)?, fill(&[4, 5], zero)?);
    [&bcast_lhs, &bcast_rhs].einsum_into(
        "ki,kj->ij",
        &rhs_conj_opts,
        &mut e,
        Dest::overwrite(&mut got),
    )?;
    [&bcast_lhs, &cbcast_rhs].einsum_into(
        "ki,kj->ij",
        &plain,
        &mut e,
        Dest::overwrite(&mut want),
    )?;
    assert!(same_values(&got, &want)?, "broadcast fallback");

    // 7. Unequal input dtypes fallback -> DTypeMismatch, destination untouched.
    let lhs_c32 = Tensor::from_vec_col_major(vec![3, 4], vec![Complex32::new(1.0, 2.0); 12])?;
    let mut out = fill(&[4, 5], initial)?;
    let err = [&lhs_c32, &rhs]
        .einsum_into("ki,kj->ij", &options, &mut e, Dest::overwrite(&mut out))
        .expect_err("unequal input dtypes");
    assert_eq!(
        err.kind(),
        ErrorKind::Validation(ValidationKind::DTypeMismatch),
        "{err}"
    );
    assert!(same_values(&out, &fill(&[4, 5], initial)?)?);

    // 8. Error precedence on the fast ASCII path: destination untouched on every refusal.
    // Overlong mask with Conj::Yes -> InvalidArgument before any write.
    let mut out = fill(&[4, 5], initial)?;
    let err = [&lhs, &rhs]
        .einsum_into(
            "ki,kj->ij",
            &EinsumOptions::default().conj(ConjMask::new([Conj::Yes, Conj::No, Conj::No])),
            &mut e,
            Dest::overwrite(&mut out),
        )
        .expect_err("overlong conj mask with Conj::Yes");
    assert_eq!(
        err.kind(),
        ErrorKind::Validation(ValidationKind::InvalidArgument),
        "{err}"
    );
    assert!(same_values(&out, &fill(&[4, 5], initial)?)?);

    // Overlong all-No mask on plain Overwrite preserves main/einsum_with
    // behaviour and succeeds (both 2-input fast path and 3-input fallback),
    // while non-Overwrite still rejects it.
    let overlong_all_no =
        EinsumOptions::default().conj(ConjMask::new([Conj::No, Conj::No, Conj::No]));
    let (mut got, mut want) = (fill(&[4, 5], initial)?, fill(&[4, 5], initial)?);
    [&lhs, &rhs].einsum_into(
        "ki,kj->ij",
        &overlong_all_no,
        &mut e,
        Dest::overwrite(&mut got),
    )?;
    [&lhs, &rhs].einsum_into("ki,kj->ij", &plain, &mut e, Dest::overwrite(&mut want))?;
    assert!(
        same_values(&got, &want)?,
        "2-input overlong all-No overwrite"
    );

    let mut out = fill(&[4, 5], initial)?;
    let err = [&lhs, &rhs]
        .einsum_into(
            "ki,kj->ij",
            &overlong_all_no,
            &mut e,
            Dest::accumulate(&mut out),
        )
        .expect_err("overlong all-No mask on accumulate");
    assert_eq!(
        err.kind(),
        ErrorKind::Validation(ValidationKind::InvalidArgument),
        "{err}"
    );
    assert!(same_values(&out, &fill(&[4, 5], initial)?)?);

    let third = cints(&[5, 2], 7)?;
    let overlong_all_no_4 =
        EinsumOptions::default().conj(ConjMask::new([Conj::No, Conj::No, Conj::No, Conj::No]));
    let (mut got3, mut want3) = (fill(&[4, 2], initial)?, fill(&[4, 2], initial)?);
    [&lhs, &rhs, &third].einsum_into(
        "ki,kj,jl->il",
        &overlong_all_no_4,
        &mut e,
        Dest::overwrite(&mut got3),
    )?;
    [&lhs, &rhs, &third].einsum_into(
        "ki,kj,jl->il",
        &plain,
        &mut e,
        Dest::overwrite(&mut want3),
    )?;
    assert!(
        same_values(&got3, &want3)?,
        "3-input overlong all-No overwrite"
    );

    // Wrong output shape -> ShapeMismatch with (expected: [4, 5], actual: [5, 4])
    // matching Error::shape_mismatch(op, expected, actual) and the conj binary-dot
    // fallback (&notation); destination untouched.
    for (label, err, expected_op) in [
        (
            "fast ASCII conj",
            {
                let mut bad_shape_out = fill(&[5, 4], initial)?;
                let err = [&lhs, &rhs]
                    .einsum_into(
                        "ki,kj->ij",
                        &options,
                        &mut e,
                        Dest::overwrite(&mut bad_shape_out),
                    )
                    .expect_err("wrong output shape (fast ASCII conj)");
                assert!(same_values(&bad_shape_out, &fill(&[5, 4], initial)?)?);
                err
            },
            "einsum_into",
        ),
        (
            "fast ASCII plain",
            {
                let mut bad_shape_out = fill(&[5, 4], initial)?;
                let err = [&lhs, &rhs]
                    .einsum_into(
                        "ki,kj->ij",
                        &plain,
                        &mut e,
                        Dest::overwrite(&mut bad_shape_out),
                    )
                    .expect_err("wrong output shape (fast ASCII plain)");
                assert!(same_values(&bad_shape_out, &fill(&[5, 4], initial)?)?);
                err
            },
            "einsum_into",
        ),
        (
            "conj binary-dot fallback",
            {
                let mut bad_shape_out = fill(&[5, 4], initial)?;
                let err = [&lhs, &rhs]
                    .einsum_into(
                        &notation,
                        &options,
                        &mut e,
                        Dest::overwrite(&mut bad_shape_out),
                    )
                    .expect_err("wrong output shape (conj binary-dot fallback)");
                assert!(same_values(&bad_shape_out, &fill(&[5, 4], initial)?)?);
                err
            },
            "einsum",
        ),
    ] {
        match err {
            tenferro_tensor::Error::Validation {
                op,
                source: tenferro_tensor::ValidationError::ShapeMismatch(mismatch),
            } => {
                assert_eq!(op, expected_op, "{label}: unexpected op");
                match mismatch.as_ref() {
                    ShapeMismatch::ExpectedActual { expected, actual } => {
                        assert_eq!(expected.as_slice(), &[4, 5], "{label}: expected shape");
                        assert_eq!(actual.as_slice(), &[5, 4], "{label}: actual shape");
                    }
                    other => panic!("{label}: expected ExpectedActual, got {other:?}"),
                }
            }
            other => panic!("{label}: expected ShapeMismatch, got {other:?}"),
        }
    }

    // Wrong output dtype -> DTypeMismatch (op: "einsum_into"), destination untouched.
    let mut bad_dtype_out = filled(&[4, 5], 7.0)?;
    let err = [&lhs, &rhs]
        .einsum_into(
            "ki,kj->ij",
            &options,
            &mut e,
            Dest::overwrite(&mut bad_dtype_out),
        )
        .expect_err("wrong output dtype");
    assert!(
        matches!(
            err,
            tenferro_tensor::Error::Validation {
                op: "einsum_into",
                source: tenferro_tensor::ValidationError::DTypeMismatch {
                    expected: DType::C64,
                    actual: DType::F64,
                },
            }
        ),
        "expected einsum_into output dtype mismatch, got {err:?}"
    );
    assert_eq!(bad_dtype_out.as_slice::<f64>()?, &[7.0; 20]);

    // Wrong output dtype with matching scaled scalars (f64 out + f64 scalars
    // for c64 inputs) reports the output dtype mismatch before into_accumulation.
    let mut bad_dtype_scaled_out = filled(&[4, 5], 7.0)?;
    let err = [&lhs, &rhs]
        .einsum_into(
            "ki,kj->ij",
            &options,
            &mut e,
            Dest::scaled(&mut bad_dtype_scaled_out, 1.0_f64, 0.0_f64),
        )
        .expect_err("wrong output dtype with matching scaled scalars");
    assert!(
        matches!(
            err,
            tenferro_tensor::Error::Validation {
                op: "einsum_into",
                source: tenferro_tensor::ValidationError::DTypeMismatch {
                    expected: DType::C64,
                    actual: DType::F64,
                },
            }
        ),
        "expected einsum_into output dtype mismatch before scalar check, got {err:?}"
    );
    assert_eq!(bad_dtype_scaled_out.as_slice::<f64>()?, &[7.0; 20]);

    // Wrong scaled scalar dtype -> DTypeMismatch, destination untouched.
    let mut out = fill(&[4, 5], initial)?;
    let err = [&lhs, &rhs]
        .einsum_into(
            "ki,kj->ij",
            &options,
            &mut e,
            Dest::scaled(&mut out, 1.0_f64, 0.0_f64),
        )
        .expect_err("wrong scaled scalar dtype");
    assert_eq!(
        err.kind(),
        ErrorKind::Validation(ValidationKind::DTypeMismatch),
        "{err}"
    );
    assert!(same_values(&out, &fill(&[4, 5], initial)?)?);

    // Invalid spec with conj -> InvalidSubscripts, destination untouched.
    let mut out = fill(&[4, 5], initial)?;
    let err = [&lhs, &rhs]
        .einsum_into("ki,(kj)->ij", &options, &mut e, Dest::overwrite(&mut out))
        .expect_err("invalid spec with conj");
    assert_eq!(
        err.kind(),
        ErrorKind::Validation(ValidationKind::InvalidArgument),
        "{err}"
    );
    assert!(is_invalid_subscripts(&err), "{err:?}");
    assert!(same_values(&out, &fill(&[4, 5], initial)?)?);

    // Both-conj notation fallback.
    let both_conj = EinsumOptions::default().conj(ConjMask::new([Conj::Yes, Conj::Yes]));
    let (mut got, mut want) = (fill(&[4, 5], zero)?, fill(&[4, 5], zero)?);
    [&lhs, &rhs].einsum_into(&notation, &both_conj, &mut e, Dest::overwrite(&mut got))?;
    [&clhs, &crhs].einsum_into(&notation, &plain, &mut e, Dest::overwrite(&mut want))?;
    assert!(same_values(&got, &want)?, "notation both conj");

    Ok(())
}

#[test]
fn explicit_orders_are_used_and_give_the_automatic_values() -> R<()> {
    let mut e = CpuEngine::serial();
    let (a, b, c) = (ints(&[2, 3], 1)?, ints(&[3, 4], 2)?, ints(&[4, 2], 3)?);
    let want = bits(&[&a, &b, &c].einsum("ij,jk,kl->il", &mut e)?)?;
    let subs = crate::Subscripts::parse("ij,jk,kl->il")?;
    let tree =
        crate::ContractionTree::from_pairs(&subs, &[&[2, 3], &[3, 4], &[4, 2]], &[(1, 2), (0, 3)])?;
    for optimize in [
        EinsumOptimize::False,
        EinsumOptimize::Path(vec![(1, 2), (0, 1)]),
        EinsumOptimize::Tree(tree),
    ] {
        let o = EinsumOptions::default().optimize(optimize.clone());
        // Integer data: every order is exact.
        assert_eq!(
            bits(&[&a, &b, &c].einsum_with("ij,jk,kl->il", &o, &mut e)?)?,
            want,
            "{optimize:?}"
        );
        let plan = ConcreteEinsumPlan::prepare(&[&a, &b, &c], "ij,jk,kl->il", &o)?;
        assert_eq!(
            bits(&plan.execute(&[&a, &b, &c], &mut e)?)?,
            want,
            "plan {optimize:?}"
        );
    }
    // The plan really follows the requested pairs.
    let o = EinsumOptions::default().optimize(EinsumOptimize::Path(vec![(1, 2), (0, 1)]));
    let plan = ConcreteEinsumPlan::prepare(&[&a, &b, &c], "ij,jk,kl->il", &o)?;
    assert_eq!(plan.tree_step_pair(0), Some((1, 2)));
    Ok(())
}

// ------------------------------------------------------- 6.5 error causes

fn is_invalid_subscripts(err: &(dyn StdError + 'static)) -> bool {
    let mut cur = Some(err);
    while let Some(e) = cur {
        if matches!(
            e.downcast_ref::<crate::Error>(),
            Some(crate::Error::InvalidSubscripts { .. })
        ) {
            return true;
        }
        cur = e.source();
    }
    false
}

#[test]
fn an_invalid_spec_has_one_kind_and_cause_on_every_layer() -> R<()> {
    let invalid = ErrorKind::Validation(ValidationKind::InvalidArgument);
    let (a, b) = (ints(&[2, 3], 1)?, ints(&[3, 2], 2)?);
    let spec = "ij,(jk)->ik";
    let concrete = [&a, &b]
        .einsum(spec, &mut CpuEngine::serial())
        .expect_err("concrete");
    assert_eq!(concrete.kind(), invalid);
    assert!(is_invalid_subscripts(&concrete), "concrete: {concrete:?}");
    let plan =
        ConcreteEinsumPlan::prepare(&[&a, &b], spec, &EinsumOptions::default()).expect_err("plan");
    assert_eq!(plan.kind(), invalid);
    assert!(is_invalid_subscripts(&plan), "plan: {plan:?}");

    let trace = TraceContext::new();
    let (ta, tb) = (traced_of(&trace, &a)?, traced_of(&trace, &b)?);
    let traced = trace.einsum(&[&ta, &tb], spec).expect_err("traced");
    assert_eq!(traced.kind(), invalid);
    assert!(is_invalid_subscripts(&traced), "traced: {traced:?}");

    #[cfg(feature = "autodiff")]
    {
        use crate::EagerEinsumOps;
        let runtime = tenferro_ad::EagerRuntime::new()?;
        let eager = runtime
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let xa = s.constant_from(a.duplicate()?)?;
                let xb = s.constant_from(b.duplicate()?)?;
                s.einsum(&[&xa, &xb], spec)
            })
            .expect_err("eager");
        assert_eq!(eager.kind(), invalid);
        assert!(is_invalid_subscripts(&eager), "eager: {eager:?}");
    }
    Ok(())
}

#[test]
fn a_traced_input_from_another_trace_is_refused() -> R<()> {
    let (one, other) = (TraceContext::new(), TraceContext::new());
    let a = traced_of(&other, &ints(&[2, 2], 1)?)?;
    let err = one.einsum(&[&a], "ij->ji").expect_err("foreign input");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    Ok(())
}

// --------------------------------------------------------- generated docs

#[test]
fn api_docs_are_current() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/spec/generated/api-ops.md"
    );
    let current = std::fs::read_to_string(path).expect("read docs/spec/generated/api-ops.md");
    let expected = api_docs_sync(&current);
    if std::env::var_os("UPDATE_API_DOCS").is_some() {
        std::fs::write(path, &expected).expect("write docs/spec/generated/api-ops.md");
        return;
    }
    assert!(
        current == expected,
        "docs/spec/generated/api-ops.md is stale; run \
         `UPDATE_API_DOCS=1 cargo test -p tenferro-einsum --features autodiff api_docs_are_current`"
    );
}

/// `einsum_into` with a conjugation mask gives the same values as the same
/// `_into` route on the explicitly conjugated inputs, for every destination
/// mode, and the same values as the owned entrance. #410 passes the
/// conjugation flag to the contraction for two-operand `dot_general` paths,
/// so only the sign of an exactly cancelled zero may differ there; the
/// unchanged copy path (more than two operands) stays bit-exact (#2580).
#[test]
fn conjugation_mask_into_matches_explicit_conjugation_values_in_every_mode() -> R<()> {
    let mut e = CpuEngine::serial();
    let conj = |t: &Tensor, e: &mut CpuEngine| -> R<Tensor> {
        Ok(tenferro_tensor::TensorElementwise::conj_read(
            e,
            TensorRead::from_tensor(t),
        )?)
    };
    let neg_zero = Complex64::new(-0.0, -0.0);
    let masks = [
        [Conj::Yes, Conj::No, Conj::Yes],
        [Conj::No, Conj::Yes, Conj::No],
        [Conj::Yes; 3],
    ];
    for (m, k, n) in [(1, 2, 4), (1, 2, 5), (2, 3, 2), (3, 4, 3)] {
        for seed in 0..6 {
            let (a, b, c) = (
                cints(&[m, k], seed)?,
                cints(&[k, n], seed + 3)?,
                cints(&[n, 2], seed + 5)?,
            );
            let (ca, cb, cc) = (conj(&a, &mut e)?, conj(&b, &mut e)?, conj(&c, &mut e)?);
            for mask in masks {
                let pick = |i: usize| mask[i].is_yes();
                let ea = if pick(0) { &ca } else { &a };
                let eb = if pick(1) { &cb } else { &b };
                let ec = if pick(2) { &cc } else { &c };
                for (spec, inputs, explicit, cols, flag_route) in [
                    ("ij,jk->ik", vec![&a, &b], vec![ea, eb], n, true),
                    ("ij,jk,kl->il", vec![&a, &b, &c], vec![ea, eb, ec], 2, false),
                ] {
                    let o = EinsumOptions::default()
                        .conj(ConjMask::new((0..inputs.len()).map(|i| mask[i])));
                    let plain = EinsumOptions::default();
                    let at = format!("{spec} m{m} k{k} n{n} seed {seed} {mask:?}");
                    let owned = inputs.einsum_with(spec, &o, &mut e)?;
                    assert!(
                        same_values(&owned, &explicit.einsum(spec, &mut e)?)?,
                        "owned {at}"
                    );
                    let fill = |v| Tensor::from_vec_col_major(vec![m, cols], vec![v; m * cols]);
                    let zero = Complex64::new(0.0, 0.0);
                    let (mut out, mut want) = (fill(zero)?, fill(zero)?);
                    inputs.einsum_into(spec, &o, &mut e, Dest::overwrite(&mut out))?;
                    explicit.einsum_into(spec, &plain, &mut e, Dest::overwrite(&mut want))?;
                    if flag_route {
                        assert!(same_values(&out, &want)?, "overwrite {at}");
                    } else {
                        assert_eq!(bits(&out)?, bits(&want)?, "overwrite {at}");
                    }
                    assert!(same_values(&out, &owned)?, "overwrite values {at}");
                    // accumulating modes: the same mode on the explicit inputs
                    let (mut got, mut want) = (fill(neg_zero)?, fill(neg_zero)?);
                    inputs.einsum_into(spec, &o, &mut e, Dest::accumulate(&mut got))?;
                    explicit.einsum_into(spec, &plain, &mut e, Dest::accumulate(&mut want))?;
                    if flag_route {
                        assert!(same_values(&got, &want)?, "accumulate {at}");
                    } else {
                        assert_eq!(bits(&got)?, bits(&want)?, "accumulate {at}");
                    }
                    let (alpha, beta) = (Complex64::new(2.0, 0.0), Complex64::new(0.5, 0.0));
                    let (mut got, mut want) = (
                        fill(Complex64::new(1.0, -1.0))?,
                        fill(Complex64::new(1.0, -1.0))?,
                    );
                    inputs.einsum_into(spec, &o, &mut e, Dest::scaled(&mut got, alpha, beta))?;
                    explicit.einsum_into(
                        spec,
                        &plain,
                        &mut e,
                        Dest::scaled(&mut want, alpha, beta),
                    )?;
                    if flag_route {
                        assert!(same_values(&got, &want)?, "scaled {at}");
                    } else {
                        assert_eq!(bits(&got)?, bits(&want)?, "scaled {at}");
                    }
                }
            }
        }
    }
    Ok(())
}

// ------------------------------------------------ options only where they mean something

/// #2552 Q14: an operation has an options type and an `_with` form only when
/// it has semantic options. The set of options-bearing operations is fixed, every
/// options type has at least one field, and the generated method names of each
/// operation are exactly `op`, `op_with` (iff options) and `op_into` (iff `into`).
#[test]
fn options_exist_exactly_for_the_operations_that_declare_them() {
    use crate::api::registry::api_ops_markdown;

    let mut with_options: Vec<&str> = API_OPS
        .iter()
        .filter(|op| op.options != "none")
        .map(|op| op.name)
        .collect();
    with_options.sort_unstable();
    assert_eq!(with_options, ["einsum", "einsum_at"]);

    // Every declared options type is non-empty: a derived `Debug` prints
    // `Name { field: .. }` for a struct with fields and only `Name` for an
    // empty one.
    let defaults: &[(&str, String)] = &[
        (
            "EinsumOptions",
            format!("{:?}", crate::EinsumOptions::default()),
        ),
        (
            "SampleOptions",
            format!("{:?}", crate::SampleOptions::default()),
        ),
    ];
    for op in API_OPS.iter().filter(|op| op.options != "none") {
        let name = op.options.rsplit("::").next().unwrap_or(op.options);
        let (_, shown) = defaults
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("no default for options type {name} of {}", op.name));
        assert!(
            shown.contains(" { "),
            "{name} of {} has no field: {shown}",
            op.name
        );
    }

    let md = api_ops_markdown();
    for op in API_OPS {
        let mut want = vec![format!("`{}`", op.name)];
        if op.options != "none" {
            want.push(format!("`{}_with`", op.name));
        }
        if !op.into.is_empty() {
            want.push(format!("`{}_into` ({})", op.name, op.into.join(", ")));
        }
        let row = md
            .lines()
            .find(|line| line.starts_with(&format!("| `{}` |", op.name)))
            .unwrap_or_else(|| panic!("no table row for {}", op.name));
        let cell = row.trim_end_matches(" |").rsplit("| ").next().unwrap_or("");
        assert_eq!(cell, want.join(", "), "{}", op.name);
    }
}
