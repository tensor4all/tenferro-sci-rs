//! CPU FFT lane execution over disjoint output index sets.
mod strided;
#[cfg(test)]
mod tests;
use self::strided::{
    copy_lines, gather_lines, lines_per_pass, passes, scatter_lines, selected_passes,
};
use super::{lane_scratch, scale_for, zeroed_lane_scratch, LaneLayout};
use crate::cache::{
    cached_fft_plan, cached_real_plan, CachedFftPlanScalar, FftPlanProvider, RealPlan,
};
use crate::{FftNorm, FftOperation};
use num_complex::Complex;
use num_traits::Zero;
use std::{marker::PhantomData, mem::MaybeUninit};
use tenferro_cpu::threadteam::Exec;
use tenferro_cpu::{BufferPool, PoolScalar};

/// Disjoint per-job lane buffers, shared by the forked jobs.
///
/// `Exec::fork` runs job `i` exactly once, so job `i` is the only code that
/// touches element `i`; that is what makes the unchecked per-job access sound.
pub(super) struct JobSlots<T>(pub(super) *mut T);
// SAFETY: each job index runs exactly once under `Exec::fork`, so jobs access
// distinct elements; the fork joins before the owning slice is used again.
unsafe impl<T: Send> Send for JobSlots<T> {}
// SAFETY: as above, shared access is only used for the disjoint elements.
unsafe impl<T: Send> Sync for JobSlots<T> {}
impl<T> JobSlots<T> {
    /// # Safety
    /// The requested range must be in bounds and exclusive to this job.
    #[allow(clippy::mut_from_ref)]
    // INVARIANT: fork assigns each disjoint range to exactly one job.
    pub(super) unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        // SAFETY: the caller proves range bounds and exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }

    /// # Safety
    /// `index` must be in bounds and exclusive to this job.
    pub(super) unsafe fn at(&self, index: usize) -> *mut T {
        // SAFETY: the caller proves index bounds and exclusive access.
        unsafe { self.0.add(index) }
    }
}

pub(super) enum Input<'a, T> {
    Complex(&'a [Complex<T>]),
    Real(&'a [T]),
}

pub(super) trait Projection<T, O>: Sync {
    fn project(&self, value: Complex<T>) -> O;

    /// For an identity projection, return the same output span as complex
    /// values, which may then be written without calling `project`.
    ///
    /// The return type makes the compiler check that `O` is `Complex<T>`. Use
    /// [`complex_output`], which also checks that the span is the same.
    fn as_complex_output<'a>(
        &self,
        _output: &'a mut [MaybeUninit<O>],
    ) -> Option<&'a mut [MaybeUninit<Complex<T>>]> {
        None
    }
}

/// The whole `output` as complex values if `project` is an identity.
///
/// `Projection` is a safe trait, so unsafe code must not rely on an
/// implementation returning the span it was given: any other span counts as
/// "not an identity".
fn complex_output<'a, T, O>(
    project: &impl Projection<T, O>,
    output: &'a mut [MaybeUninit<O>],
) -> Option<&'a mut [MaybeUninit<Complex<T>>]> {
    let (start, len) = (output.as_ptr().cast::<()>(), output.len());
    project
        .as_complex_output(output)
        .filter(|complex| complex.as_ptr().cast::<()>() == start && complex.len() == len)
}

impl<T, O, F: Fn(Complex<T>) -> O + Sync> Projection<T, O> for F {
    #[inline]
    fn project(&self, value: Complex<T>) -> O {
        self(value)
    }
}

pub(super) struct ComplexIdentity;

impl<T: Copy> Projection<T, Complex<T>> for ComplexIdentity {
    #[inline]
    fn project(&self, value: Complex<T>) -> Complex<T> {
        value
    }

    #[inline]
    fn as_complex_output<'a>(
        &self,
        output: &'a mut [MaybeUninit<Complex<T>>],
    ) -> Option<&'a mut [MaybeUninit<Complex<T>>]> {
        Some(output)
    }
}

pub(super) struct Output<'a, T> {
    pub(super) pointer: *mut MaybeUninit<T>,
    pub(super) _borrow: PhantomData<&'a mut [MaybeUninit<T>]>,
}
// SAFETY: execute partitions the complete lane domain among jobs. Distinct lanes
// write disjoint indices, and the scoped parallel iterator joins before return.
unsafe impl<T: Send> Send for Output<'_, T> {}
// SAFETY: shared access is used only for the disjoint writes proven above.
unsafe impl<T: Send> Sync for Output<'_, T> {}
impl<T> Output<'_, T> {
    pub(super) unsafe fn write(&self, index: usize, value: T) {
        // SAFETY: the caller proves index is in the output span and uniquely
        // assigned to its lane for the duration of this scoped execution.
        unsafe {
            self.pointer.add(index).write(MaybeUninit::new(value));
        }
    }

    /// Write `project(read(row, line) * scale)` for the lines of one pass.
    ///
    /// # Safety
    /// `base + row * stride + line` must be in the output span and uniquely
    /// assigned to the current job for every `row < rows` and `line < lines`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn scatter<U: num_traits::Float>(
        &self,
        base: usize,
        stride: usize,
        rows: usize,
        lines: usize,
        scale: U,
        read: impl Fn(usize, usize) -> Complex<U>,
        project: impl Fn(Complex<U>) -> T,
    ) {
        let write = |row: usize, line: usize, value| {
            // SAFETY: the caller proves the index for every copied element.
            unsafe { self.write(base + row * stride + line, project(value)) };
        };
        // Dispatch before the scatter loop. Selecting per element can emit
        // an unconditional complex multiply and a mask even for unit scale.
        if scale == U::one() {
            copy_lines(rows, lines, |row, line| write(row, line, read(row, line)));
        } else {
            copy_lines(rows, lines, |row, line| {
                write(row, line, read(row, line) * scale);
            });
        }
    }
}

// FFT work includes gather/scatter and the transform, unlike elementwise maps.
// Below this grain spawning jobs costs more than the representative small FFTs.
pub(super) const MIN_PARALLEL_ELEMENTS: usize = 32 * 1024;

// A line-selected axis runs the same per-lane transforms as the full box over
// only the selected lines. Its output can be far below the full-box grain while
// still paying the fork cost once; the measured sweep of 27^3 with 2-16 bands
// and 132^3 places the knee at 2048 selected elements.
const MIN_PARALLEL_SELECTED_ELEMENTS: usize = 2048;

// L1-friendly working set (in complex elements) for scaling contiguous
// batches and transforming pairs of adjacent strided lines in place.
const IN_PLACE_BLOCK_ELEMENTS: usize = 2048;

// L2-friendly working set (in complex elements) for contiguous FFTW
// `plan_many` batches that are unscaled or threaded. Bounds private planning
// buffers (<= 256 KiB for c64) and keeps cached `howmany` counts small while
// still capturing direct batched SIMD codelets. A threaded plan pays for
// dispatching FFTW's threads on every execution, which outweighs scaling a chunk
// that has left L1. Scaled single-threaded batches keep the L1 bound: a larger
// one measured no faster (#260).
#[cfg(feature = "fftw")]
const FFTW_BATCH_BLOCK_ELEMENTS: usize = 16 * 1024;
#[cfg(feature = "fftw")]
const FFTW_MAX_BATCH_LANES: usize = 1024;

#[cfg(feature = "fftw")]
fn fftw_batch_lanes(
    fft_len: usize,
    lanes: usize,
    jobs: usize,
    per_job: usize,
    unit_scale: bool,
    threaded: bool,
) -> usize {
    if per_job <= 1 {
        return 1;
    }
    let block_elements = if unit_scale || threaded {
        FFTW_BATCH_BLOCK_ELEMENTS
    } else {
        IN_PLACE_BLOCK_ELEMENTS
    };
    let raw_max = (block_elements / fft_len).clamp(1, FFTW_MAX_BATCH_LANES);
    let max_lanes = 1usize << raw_max.ilog2();
    if max_lanes <= 1 {
        return 1;
    }
    if per_job <= max_lanes {
        if jobs == 1 || lanes.is_multiple_of(per_job) {
            per_job
        } else {
            1usize << per_job.ilog2()
        }
    } else {
        max_lanes
    }
}

/// The batched and per-lane FFTW plans of one contiguous transform. Each entry
/// is alignment-aware and serves buffers of either FFTW alignment class, so
/// which plans exist depends on the lane counts only, never on an address.
#[cfg(feature = "fftw")]
struct FftwContiguousPlans<T> {
    batch_lanes: usize,
    batch: Option<std::sync::Arc<crate::fftw::LanePlan<T>>>,
    lane: Option<std::sync::Arc<crate::fftw::LanePlan<T>>>,
}

#[cfg(feature = "fftw")]
impl<T: CachedFftPlanScalar> FftwContiguousPlans<T> {
    #[allow(clippy::too_many_arguments)]
    fn plan(
        provider: &crate::Fftw,
        cache: &mut tenferro_runtime::ExtensionCacheStore,
        batch_lanes: usize,
        lanes: usize,
        per_job: usize,
        fft_len: usize,
        operation: FftOperation,
        threaded: bool,
    ) -> tenferro_tensor::Result<Self> {
        // Jobs hold `per_job` lanes each, except a possibly shorter last one.
        let job_lanes = [per_job.min(lanes), lanes % per_job];
        let batched = batch_lanes > 1 && job_lanes.iter().any(|&n| n >= batch_lanes);
        let remainder = job_lanes
            .iter()
            .any(|&n| (batch_lanes <= 1 && n > 0) || n % batch_lanes != 0);
        let mut plan_many = |howmany: usize| {
            provider.plan_many::<T>(cache, fft_len, howmany, fft_len, operation, threaded, true)
        };
        Ok(Self {
            batch_lanes,
            batch: batched.then(|| plan_many(batch_lanes)).transpose()?,
            lane: remainder.then(|| plan_many(1)).transpose()?,
        })
    }

    fn exec_batch(&self, chunk: &mut [Complex<T>]) {
        match &self.batch {
            Some(plan) => plan.complex_many(chunk),
            None => unreachable!("planned every executed batch chunk"),
        }
    }

    fn exec_lane(&self, lane: &mut [Complex<T>]) {
        match &self.lane {
            Some(plan) => plan.complex(lane),
            None => unreachable!("planned every executed remainder lane"),
        }
    }
}

/// Lane jobs for one transform, and whether each lane runs a threaded FFTW plan.
///
/// A threaded FFTW provider parallelizes within one lane. Lane jobs take
/// precedence when they can occupy the whole engine budget; otherwise a single
/// job runs threaded plans. The two kinds of threads never nest. A one-slot
/// token of a team (a share of a forked operation) runs single-threaded plans:
/// its budget allows no parallelism, and its thread may be placed on one CPU.
pub(super) fn lane_parallelism(
    _plans: &mut (impl FftPlanProvider + ?Sized),
    lanes: usize,
    output_len: usize,
    selected: bool,
    exec: &Exec<'_>,
) -> (usize, bool) {
    #[cfg(feature = "fftw")]
    let threaded = _plans
        .fftw()
        .is_some_and(|(provider, _)| provider.threaded());
    #[cfg(not(feature = "fftw"))]
    let threaded = false;
    let threaded = threaded && !(exec.is_serial() && exec.carries_team());
    let budget = exec.budget().get();
    let min_elements = if selected {
        MIN_PARALLEL_SELECTED_ELEMENTS
    } else {
        MIN_PARALLEL_ELEMENTS
    };
    let lane_jobs = if output_len < min_elements {
        1
    } else {
        budget.min(lanes)
    };
    if threaded && (lane_jobs == 1 || lanes < budget) {
        (1, true)
    } else {
        (lane_jobs, false)
    }
}

/// Run `f`, which plans or executes FFTW plans, so that threads FFTW starts
/// are not confined to one CPU.
///
/// FFTW starts its worker threads from the thread that plans or executes, and
/// they keep that thread's CPU mask for the rest of the process. A placed team
/// leader or member runs on one CPU, so threaded FFTW work with a team token
/// goes through [`Exec::external`], which runs it in the pool on a worker that
/// restored its own mask. A serial token runs it inline: a `Serial` engine
/// places nothing, so its calling thread keeps the caller's own mask, and
/// [`lane_parallelism`] gives a team's one-slot token no threaded plans.
/// Single-threaded plans start no FFTW threads and run inline.
#[cfg(feature = "fftw")]
pub(super) fn fftw_region<R: Send>(
    threaded: bool,
    exec: Exec<'_>,
    f: impl FnOnce() -> R + Send,
) -> R {
    if threaded {
        exec.external(|_| f())
    } else {
        f()
    }
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: these arguments are validated FFT metadata and the two borrowed
// buffers; no public configurable operation descriptor is duplicated here.
/// # Safety
/// For absent input (in-place), O must be Complex<T>, the output must initially contain valid
/// complex values, and the operation must be shape-preserving c2c with identity
/// projection. Out-of-place variants have no additional unsafe preconditions.
pub(super) unsafe fn execute<T, O>(
    input: Option<Input<'_, T>>,
    in_shape: &[usize],
    axis: usize,
    selected: Option<&[usize]>,
    fft_len: usize,
    out_axis_len: usize,
    operation: FftOperation,
    norm: FftNorm,
    plans: &mut (impl FftPlanProvider + ?Sized),
    buffers: &mut BufferPool,
    output: &mut [MaybeUninit<O>],
    project: impl Projection<T, O>,
    #[cfg_attr(not(feature = "fftw"), allow(unused_mut))] mut exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar,
    O: Send,
    Complex<T>: PoolScalar,
{
    let LaneLayout {
        stride,
        in_block,
        out_block,
        lanes,
        input_len,
        output_len,
    } = LaneLayout::new(in_shape, axis, out_axis_len)?;
    if fft_len == 0 || out_axis_len > fft_len {
        return Err(tenferro_tensor::Error::invalid_argument(
            "fft",
            "transform lengths",
            "FFT length must be positive and cover the output lane",
        ));
    }
    let in_len = in_shape[axis];
    if operation == FftOperation::C2r {
        // Mirror reads must stay inside the gathered initialized spectrum.
        crate::validate_c2r_spectrum_len(in_len, fft_len)?;
    }

    let input_actual = match &input {
        Some(Input::Complex(x)) => x.len(),
        Some(Input::Real(x)) => x.len(),
        None => output.len(),
    };
    if input_actual != input_len || output.len() != output_len {
        return Err(tenferro_tensor::Error::invalid_argument(
            "fft",
            "buffer length",
            "FFT buffers do not match validated lane coverage",
        ));
    }
    if lanes == 0 || selected.is_some_and(<[usize]>::is_empty) {
        return Ok(());
    }
    let work_lanes = selected.map_or(lanes, <[usize]>::len);
    let work_output_len =
        selected.map_or(output_len, |lines| lines.len().saturating_mul(out_axis_len));
    #[cfg_attr(not(feature = "fftw"), allow(unused_variables))]
    let (jobs, fftw_threads) = lane_parallelism(
        plans,
        work_lanes,
        work_output_len,
        selected.is_some(),
        &exec,
    );
    let scale = scale_for::<T>(norm, operation.is_forward(), fft_len)?;
    // Every lane here is a full complex transform, including the mirrored
    // spectrum of `C2r`, so FFTW needs a c2c plan in the operation's direction.
    #[cfg(feature = "fftw")]
    let fftw_operation = if operation.is_forward() {
        FftOperation::C2cForward
    } else {
        FftOperation::C2cInverse
    };
    let contiguous_c2c = selected.is_none()
        && stride == 1
        && in_len == fft_len
        && out_axis_len == fft_len
        && matches!(
            operation,
            FftOperation::C2cForward | FftOperation::C2cInverse
        )
        && (input.is_none()
            || (matches!(input, Some(Input::Complex(_)))
                && complex_output(&project, output).is_some()));
    if contiguous_c2c {
        let per_job = lanes.div_ceil(jobs);
        #[cfg(feature = "fftw")]
        let fftw_contiguous = plans
            .fftw()
            .map(|(provider, cache)| {
                let unit_scale = scale == T::one();
                let batch_lanes =
                    fftw_batch_lanes(fft_len, lanes, jobs, per_job, unit_scale, fftw_threads);
                fftw_region(fftw_threads, exec.reborrow(), || {
                    FftwContiguousPlans::plan(
                        provider,
                        cache,
                        batch_lanes,
                        lanes,
                        per_job,
                        fft_len,
                        fftw_operation,
                        fftw_threads,
                    )
                })
            })
            .transpose()?;
        #[cfg(feature = "fftw")]
        let plan = fftw_contiguous
            .is_none()
            .then(|| cached_fft_plan::<T, _>(plans, fft_len, operation.is_forward()));
        #[cfg(not(feature = "fftw"))]
        let plan = Some(cached_fft_plan::<T, _>(
            plans,
            fft_len,
            operation.is_forward(),
        ));
        let scratch_len = plan
            .as_ref()
            .map_or(0, |plan| plan.get_inplace_scratch_len());
        let values = match input.as_ref() {
            None => {
                debug_assert_eq!(std::mem::size_of::<O>(), std::mem::size_of::<Complex<T>>());
                debug_assert_eq!(
                    std::mem::align_of::<O>(),
                    std::mem::align_of::<Complex<T>>()
                );
                // SAFETY: execute's in-place caller supplies an exclusive
                // initialized Complex<T> span and uses the identity projection.
                Some(unsafe {
                    std::slice::from_raw_parts_mut(
                        output.as_mut_ptr().cast::<Complex<T>>(),
                        output.len(),
                    )
                })
            }
            Some(Input::Complex(source)) => {
                // INVARIANT: equal axis lengths and the checked layout and span
                // lengths above ensure source and output have the same length.
                // Planning completed above, preserving validation-before-write.
                complex_output(&project, output).map(|output| output.write_copy_of_slice(source))
            }
            _ => None,
        };
        if let Some(values) = values {
            return execute_in_place_contiguous(
                values,
                lanes,
                fft_len,
                scale,
                jobs,
                per_job,
                scratch_len,
                plan.as_deref(),
                #[cfg(feature = "fftw")]
                fftw_contiguous.as_ref(),
                #[cfg(feature = "fftw")]
                fftw_threads,
                buffers,
                exec,
            );
        }
    }
    #[cfg(feature = "fftw")]
    let fftw = plans
        .fftw()
        .map(|(provider, cache)| {
            fftw_region(fftw_threads, exec.reborrow(), || {
                provider.plan::<T>(cache, fft_len, fftw_operation, fftw_threads)
            })
        })
        .transpose()?;
    #[cfg(feature = "fftw")]
    let plan = fftw
        .is_none()
        .then(|| cached_fft_plan::<T, _>(plans, fft_len, operation.is_forward()));
    #[cfg(not(feature = "fftw"))]
    let plan = Some(cached_fft_plan::<T, _>(
        plans,
        fft_len,
        operation.is_forward(),
    ));
    let scratch_len = plan
        .as_ref()
        .map_or(0, |plan| plan.get_inplace_scratch_len());
    // Destination of values that need neither scaling nor projection.
    let unprojected = if scale != T::one() {
        None
    } else if input.is_none() {
        // The in-place caller proves O=Complex<T>.
        Some(output.as_mut_ptr().cast::<MaybeUninit<Complex<T>>>())
    } else {
        complex_output(&project, output).map(<[_]>::as_mut_ptr)
    };
    let unprojected = unprojected.map(|pointer| Output {
        pointer,
        _borrow: PhantomData,
    });
    let out = Output {
        // Both pointers cover the same span. Borrowing `output` again would
        // invalidate the first one, so derive the second from it.
        pointer: match &unprojected {
            Some(complex) => complex.pointer.cast::<MaybeUninit<O>>(),
            None => output.as_mut_ptr(),
        },
        _borrow: PhantomData,
    };
    // Lines per RustFFT call. Its SSE `f32` kernels round a pair of lines and a
    // single line differently (lengths 24 and 32), so this rule, unlike the
    // width of a pass, is part of the result: pairs for unscaled in-place lines
    // of an even stride, as long as every job has one.
    let call_lines = if selected.is_none()
        && input.is_none()
        && scale == T::one()
        && stride.is_multiple_of(2)
        && fft_len <= IN_PLACE_BLOCK_ELEMENTS / 2
        && work_lanes > 2
        && work_lanes / 2 >= jobs
    {
        2
    } else {
        1
    };
    // The split into jobs counts calls, so it does not depend on the width. An
    // even start keeps the pairs together: with an even stride every pass of
    // such a job has an even number of lines.
    let per_job = work_lanes.div_ceil(jobs).next_multiple_of(call_lines);
    let width = lines_per_pass(fft_len, stride, per_job);
    let lane_len = super::checked_mul("fft", "lane storage", width, fft_len)?;
    let job_len = lane_len.checked_add(scratch_len).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument("fft", "scratch length", "overflows usize")
    })?;
    let total_len = super::checked_mul("fft", "parallel scratch", jobs, job_len)?;
    // Both lane and vendor scratch storage are reused as one slab, avoiding
    // per-job metadata allocations even when the engine changes job count.
    let mut storage = lane_scratch::<Complex<T>>(buffers, total_len);
    // SAFETY: capacity covers total_len; MaybeUninit exposes no uninitialized
    // Complex values, and the owning Vec stays length zero until recycled.
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(
            storage.as_mut_ptr().cast::<MaybeUninit<Complex<T>>>(),
            total_len,
        )
    };
    let run = |job: usize, storage: &mut [MaybeUninit<Complex<T>>]| {
        let (lane_storage, scratch_storage) = storage.split_at_mut(lane_len);
        scratch_storage.fill(MaybeUninit::new(Complex::zero()));
        // SAFETY: every vendor scratch element was initialized immediately above.
        let scratch = unsafe {
            std::slice::from_raw_parts_mut(
                scratch_storage.as_mut_ptr().cast::<Complex<T>>(),
                scratch_len,
            )
        };
        // A trailing job can start past the last lane when `per_job` is rounded
        // up; clamp it to an empty range instead of slicing `start..end` backwards.
        let start = (job * per_job).min(work_lanes);
        let end = start.saturating_add(per_job).min(work_lanes);
        let copy_len = in_len.min(fft_len);
        let mut process_pass = |pass: strided::Pass| {
            let input_base = pass.outer * in_block + pass.inner;
            let output_base = pass.outer * out_block + pass.inner;
            let gathered = &mut lane_storage[..pass.count * fft_len];
            let lanes = gathered.as_mut_ptr().cast::<Complex<T>>();
            let source = match &input {
                // The in-place caller proves O=Complex<T> and initialized values.
                None => Some(out.pointer.cast_const().cast::<Complex<T>>()),
                Some(Input::Complex(values)) => Some(values.as_ptr()),
                Some(Input::Real(values)) => {
                    copy_lines(copy_len, pass.count, |row, line| {
                        // SAFETY: the pass lies in one block of the checked input
                        // span: row < in_len and inner + line < stride. The lane
                        // element is inside `gathered`: row < copy_len <= fft_len.
                        unsafe {
                            let value = *values.get_unchecked(input_base + row * stride + line);
                            lanes
                                .add(line * fft_len + row)
                                .write(Complex::new(value, T::zero()));
                        }
                    });
                    None
                }
            };
            if let Some(source) = source {
                // An empty input axis has no element at `input_base`.
                let source = source.wrapping_add(input_base);
                // SAFETY: as for the real input. In place, a job touches only
                // its own lines, and the gather completes before the scatter.
                unsafe {
                    gather_lines(source, stride, lanes, fft_len, copy_len, pass.count);
                }
            }
            for lane_storage in gathered.chunks_exact_mut(fft_len) {
                if operation == FftOperation::C2r {
                    for k in copy_len..fft_len {
                        // SAFETY: the spectrum prefix is gathered above; later
                        // mirrored indices refer only to that initialized prefix.
                        let mirrored = unsafe { lane_storage[fft_len - k].assume_init() }.conj();
                        lane_storage[k].write(mirrored);
                    }
                } else {
                    // INVARIANT: only missing input positions are padding; the
                    // gathered slots were written above, including real-input
                    // imaginary parts.
                    lane_storage[copy_len..].fill(MaybeUninit::new(Complex::zero()));
                }
            }
            // SAFETY: gather plus padding/mirroring initialized every lane.
            let gathered = unsafe { gathered.assume_init_mut() };
            if let Some(plan) = &plan {
                debug_assert!(pass.count.is_multiple_of(call_lines));
                for lane in gathered.chunks_exact_mut(call_lines * fft_len) {
                    plan.process_with_scratch(lane, scratch);
                }
            }
            #[cfg(feature = "fftw")]
            if let Some(plan) = &fftw {
                for lane in gathered.chunks_exact_mut(fft_len) {
                    plan.complex(lane);
                }
            }
            if let Some(complex) = &unprojected {
                // An empty output axis has no element at `output_base`.
                let target = complex
                    .pointer
                    .cast::<Complex<T>>()
                    .wrapping_add(output_base);
                let lanes = gathered.as_ptr();
                // SAFETY: each lane owns base + k*stride, k < out_axis_len.
                // Unique (outer, inner + line) pairs tile the checked output,
                // which `complex` covers completely.
                unsafe {
                    scatter_lines(lanes, fft_len, target, stride, out_axis_len, pass.count);
                }
                return;
            }
            let gathered = &*gathered;
            let read = |row: usize, line: usize| {
                // SAFETY: row < out_axis_len <= fft_len and line < pass.count.
                unsafe { *gathered.get_unchecked(line * fft_len + row) }
            };
            // SAFETY: as above, for the projected values.
            unsafe {
                out.scatter(
                    output_base,
                    stride,
                    out_axis_len,
                    pass.count,
                    scale,
                    read,
                    |x| project.project(x),
                );
            }
        };
        if let Some(lines) = selected {
            for pass in selected_passes(&lines[start..end], stride, width) {
                process_pass(pass);
            }
        } else {
            for pass in passes(start, end, stride, width) {
                process_pass(pass);
            }
        }
    };
    if jobs == 1 {
        #[cfg(feature = "fftw")]
        fftw_region(fftw_threads, exec, || run(0, uninit));
        #[cfg(not(feature = "fftw"))]
        run(0, uninit);
    } else {
        let slots = JobSlots(uninit.as_mut_ptr());
        exec.fork(jobs, |job, _child| {
            // SAFETY: job < jobs, and the checked slab has jobs disjoint job_len ranges.
            run(job, unsafe { slots.slice(job * job_len, job_len) });
        });
    }
    Complex::<T>::pool_release(buffers, storage);
    Ok(())
}

/// Execute a shape-preserving in-place C2C transform directly on contiguous
/// (unit-stride) caller lines without per-lane gather/scatter scratch copies.
#[allow(clippy::too_many_arguments)]
// INVARIANT: validated contiguous in-place C2C metadata and borrowed execution
// resources already split out by `execute`.
fn execute_in_place_contiguous<T>(
    values: &mut [Complex<T>],
    lanes: usize,
    fft_len: usize,
    scale: T,
    jobs: usize,
    per_job: usize,
    scratch_len: usize,
    plan: Option<&dyn rustfft::Fft<T>>,
    #[cfg(feature = "fftw")] fftw: Option<&FftwContiguousPlans<T>>,
    #[cfg(feature = "fftw")] fftw_threads: bool,
    buffers: &mut BufferPool,
    exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar,
    Complex<T>: PoolScalar,
{
    debug_assert_eq!(values.len(), lanes * fft_len);
    let total_scratch = super::checked_mul("fft", "parallel scratch", jobs, scratch_len)?;
    let mut storage =
        (total_scratch > 0).then(|| lane_scratch::<Complex<T>>(buffers, total_scratch));
    let run_slice = |job_values: &mut [Complex<T>], scratch: &mut [Complex<T>]| {
        debug_assert!(!job_values.is_empty() && job_values.len().is_multiple_of(fft_len));
        if let Some(plan) = plan {
            if scale == T::one() {
                plan.process_with_scratch(job_values, scratch);
            } else {
                let block_len = (IN_PLACE_BLOCK_ELEMENTS / fft_len).max(1) * fft_len;
                for block in job_values.chunks_mut(block_len) {
                    plan.process_with_scratch(block, scratch);
                    for value in block.iter_mut() {
                        *value = *value * scale;
                    }
                }
            }
        }
        #[cfg(feature = "fftw")]
        if let Some(fftw) = fftw {
            let mut rest = job_values;
            if fftw.batch_lanes > 1 {
                let chunk_elems = fftw.batch_lanes * fft_len;
                while rest.len() >= chunk_elems {
                    let (chunk, tail) = rest.split_at_mut(chunk_elems);
                    fftw.exec_batch(chunk);
                    if scale != T::one() {
                        for value in chunk.iter_mut() {
                            *value = *value * scale;
                        }
                    }
                    rest = tail;
                }
            }
            for lane in rest.chunks_exact_mut(fft_len) {
                fftw.exec_lane(lane);
                if scale != T::one() {
                    for value in lane.iter_mut() {
                        *value = *value * scale;
                    }
                }
            }
        }
    };
    if jobs == 1 {
        let mut run_serial = |values: &mut [Complex<T>]| {
            if let Some(storage) = storage.as_mut() {
                // SAFETY: capacity covers scratch_len; MaybeUninit exposes no
                // uninitialized Complex values, and the owning Vec stays length
                // zero until recycled.
                let scratch_storage = unsafe {
                    std::slice::from_raw_parts_mut(
                        storage.as_mut_ptr().cast::<MaybeUninit<Complex<T>>>(),
                        scratch_len,
                    )
                };
                scratch_storage.fill(MaybeUninit::new(Complex::zero()));
                // SAFETY: every vendor scratch element was initialized immediately above.
                let scratch = unsafe {
                    std::slice::from_raw_parts_mut(
                        scratch_storage.as_mut_ptr().cast::<Complex<T>>(),
                        scratch_len,
                    )
                };
                run_slice(values, scratch);
            } else {
                run_slice(values, &mut []);
            }
        };
        #[cfg(feature = "fftw")]
        fftw_region(fftw_threads, exec, || run_serial(values));
        #[cfg(not(feature = "fftw"))]
        run_serial(values);
    } else {
        let value_slots = JobSlots(values.as_mut_ptr());
        let scratch_slots = storage
            .as_mut()
            .map(|s| JobSlots(s.as_mut_ptr().cast::<MaybeUninit<Complex<T>>>()));
        exec.fork(jobs, |job, _child| {
            let start = job * per_job;
            let end = start.saturating_add(per_job).min(lanes);
            if start >= end {
                return;
            }
            // SAFETY: distinct jobs own disjoint lane ranges
            // `[start * fft_len .. end * fft_len)` inside `values`, and
            // `Exec::fork` joins before `values` is used again.
            let job_values = unsafe { value_slots.slice(start * fft_len, (end - start) * fft_len) };
            if let Some(scratch_slots) = &scratch_slots {
                // SAFETY: job < jobs, and the checked slab has jobs disjoint scratch_len ranges.
                let scratch_storage =
                    unsafe { scratch_slots.slice(job * scratch_len, scratch_len) };
                scratch_storage.fill(MaybeUninit::new(Complex::zero()));
                // SAFETY: every vendor scratch element was initialized immediately above.
                let scratch = unsafe {
                    std::slice::from_raw_parts_mut(
                        scratch_storage.as_mut_ptr().cast::<Complex<T>>(),
                        scratch_len,
                    )
                };
                run_slice(job_values, scratch);
            } else {
                run_slice(job_values, &mut []);
            }
        });
    }
    if let Some(storage) = storage {
        Complex::<T>::pool_release(buffers, storage);
    }
    Ok(())
}

/// Execute a real-to-complex or complex-to-real transform with a `realfft` plan.
///
/// The input lanes gather the real (R2C) or one-sided spectrum (C2R) values; the
/// plan produces the spectrum (R2C) or the real output (C2R). The normalization
/// is folded into the scatter, like the complex path.
#[allow(clippy::too_many_arguments)]
// INVARIANT: these arguments are validated FFT metadata and the two borrowed
// buffers; no public configurable operation descriptor is duplicated here.
/// # Safety
/// The caller proves the input and output lengths match the validated lane
/// coverage and that real transforms are out of place (`input` is `Some`).
pub(super) unsafe fn execute_real<T, O>(
    input: Option<Input<'_, T>>,
    in_shape: &[usize],
    axis: usize,
    fft_len: usize,
    out_axis_len: usize,
    operation: FftOperation,
    norm: FftNorm,
    plans: &mut (impl FftPlanProvider + ?Sized),
    buffers: &mut BufferPool,
    output: &mut [MaybeUninit<O>],
    project: impl Fn(Complex<T>) -> O + Sync,
    #[cfg_attr(not(feature = "fftw"), allow(unused_mut))] mut exec: Exec<'_>,
) -> tenferro_tensor::Result<()>
where
    T: CachedFftPlanScalar + PoolScalar,
    O: Send,
    Complex<T>: PoolScalar,
{
    let LaneLayout {
        stride,
        in_block,
        out_block,
        lanes,
        input_len,
        output_len,
    } = LaneLayout::new(in_shape, axis, out_axis_len)?;
    let in_len = in_shape[axis];
    let input_actual = match &input {
        Some(Input::Complex(values)) => values.len(),
        Some(Input::Real(values)) => values.len(),
        None => 0,
    };
    if input_actual != input_len || output.len() != output_len {
        return Err(tenferro_tensor::Error::invalid_argument(
            "fft",
            "buffer length",
            "FFT buffers do not match validated lane coverage",
        ));
    }
    if lanes == 0 {
        return Ok(());
    }
    #[cfg_attr(not(feature = "fftw"), allow(unused_variables))]
    let (jobs, fftw_threads) = lane_parallelism(plans, lanes, output_len, false, &exec);
    #[cfg(feature = "fftw")]
    let fftw = plans
        .fftw()
        .map(|(provider, cache)| {
            fftw_region(fftw_threads, exec.reborrow(), || {
                provider.plan::<T>(cache, fft_len, operation, fftw_threads)
            })
        })
        .transpose()?;
    #[cfg(feature = "fftw")]
    let plan = fftw
        .is_none()
        .then(|| cached_real_plan::<T, _>(plans, fft_len, operation.is_forward()));
    #[cfg(not(feature = "fftw"))]
    let plan = Some(cached_real_plan::<T, _>(
        plans,
        fft_len,
        operation.is_forward(),
    ));
    let scale = scale_for::<T>(norm, operation.is_forward(), fft_len)?;
    let per_job = lanes.div_ceil(jobs);
    let out = Output {
        pointer: output.as_mut_ptr(),
        _borrow: PhantomData,
    };
    let real_len = fft_len;
    let spectrum_len = fft_len / 2 + 1;
    let even_length = fft_len.is_multiple_of(2);
    let mirror_end = if even_length {
        spectrum_len - 1
    } else {
        spectrum_len
    };
    // `R2cFull` asks for the full spectrum, so the lane holds room for the
    // conjugate mirror as well as the plan's non-negative half.
    let lane_len = out_axis_len.max(spectrum_len);
    let complex_len = if operation == FftOperation::C2r {
        spectrum_len
    } else {
        lane_len
    };
    let scratch_len = match &plan {
        Some(RealPlan::Forward(plan)) => plan.get_scratch_len(),
        Some(RealPlan::Inverse(plan)) => plan.get_scratch_len(),
        None => 0,
    };
    let width = lines_per_pass(fft_len, stride, per_job);
    let complex_lanes_len = super::checked_mul("fft", "complex lanes", width, complex_len)?;
    let complex_job_len = complex_lanes_len.checked_add(scratch_len).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument("fft", "scratch length", "overflows usize")
    })?;
    let real_job_len = super::checked_mul("fft", "real lanes", width, real_len)?;
    let real_total = super::checked_mul("fft", "parallel real lanes", jobs, real_job_len)?;
    let complex_total = super::checked_mul("fft", "parallel complex lanes", jobs, complex_job_len)?;
    // INVARIANT: realfft's safe API requires initialized mutable output and
    // scratch slices. Initialize each pooled slab once; per-lane gathering
    // below only zeroes semantic padding, never the overwritten output.
    let mut real_lanes = zeroed_lane_scratch::<T>(buffers, real_total);
    let mut complex_lanes = zeroed_lane_scratch::<Complex<T>>(buffers, complex_total);
    let run = |job: usize,
               real_storage: &mut [T],
               complex_storage: &mut [Complex<T>]|
     -> tenferro_tensor::Result<()> {
        let (complex_storage, scratch) = complex_storage.split_at_mut(complex_lanes_len);
        let start = job * per_job;
        let end = start.saturating_add(per_job).min(lanes);
        for pass in passes(start, end, stride, width) {
            let input_base = pass.outer * in_block + pass.inner;
            let output_base = pass.outer * out_block + pass.inner;
            let real_lanes = &mut real_storage[..pass.count * real_len];
            let complex_lanes = &mut complex_storage[..pass.count * complex_len];
            match (&input, operation) {
                (Some(Input::Real(values)), FftOperation::R2cFull | FftOperation::R2cOnesided) => {
                    let copy_len = in_len.min(real_len);
                    // SAFETY: row < copy_len and line < pass.count stay in the
                    // exclusively borrowed real lanes and in one block of the
                    // checked input span.
                    unsafe {
                        let source = values.as_ptr().wrapping_add(input_base);
                        let lanes = real_lanes.as_mut_ptr();
                        gather_lines(source, stride, lanes, real_len, copy_len, pass.count);
                    }
                    for (real_lane, complex_lane) in real_lanes
                        .chunks_exact_mut(real_len)
                        .zip(complex_lanes.chunks_exact_mut(complex_len))
                    {
                        // Only missing input samples are semantic padding. Every
                        // spectrum value is overwritten by realfft or mirroring.
                        real_lane[copy_len..].fill(T::zero());
                        if let Some(RealPlan::Forward(plan)) = &plan {
                            plan.process_with_scratch(
                                real_lane,
                                complex_lane[..spectrum_len].as_mut(),
                                scratch,
                            )
                            .map_err(|error| {
                                tenferro_tensor::Error::runtime_state(
                                    "fft",
                                    format!(
                                        "real-to-complex plan rejected the lane buffers: {error}"
                                    ),
                                )
                            })?;
                        }
                        #[cfg(feature = "fftw")]
                        if let Some(plan) = &fftw {
                            plan.real(real_lane, &mut complex_lane[..spectrum_len]);
                        }
                        // Fill the negative-frequency half only when the caller
                        // asked for the full spectrum; the one-sided output already
                        // holds every requested bin.
                        if out_axis_len > spectrum_len {
                            for k in 1..mirror_end {
                                let mirrored = complex_lane[k].conj();
                                complex_lane[out_axis_len - k] = mirrored;
                            }
                        }
                    }
                    let complex_lanes = &*complex_lanes;
                    let read = |row: usize, line: usize| {
                        // SAFETY: row < out_axis_len <= complex_len and
                        // line < pass.count.
                        unsafe { *complex_lanes.get_unchecked(line * complex_len + row) }
                    };
                    // SAFETY: each lane owns indices base + k*stride,
                    // k<out_axis_len; the jobs tile the checked output.
                    unsafe {
                        out.scatter(
                            output_base,
                            stride,
                            out_axis_len,
                            pass.count,
                            scale,
                            read,
                            &project,
                        );
                    }
                }
                (Some(Input::Complex(values)), FftOperation::C2r) => {
                    let copy_len = in_len.min(spectrum_len);
                    // SAFETY: as for the real gather, with complex lanes.
                    unsafe {
                        let source = values.as_ptr().wrapping_add(input_base);
                        let lanes = complex_lanes.as_mut_ptr();
                        gather_lines(source, stride, lanes, complex_len, copy_len, pass.count);
                    }
                    for (real_lane, complex_lane) in real_lanes
                        .chunks_exact_mut(real_len)
                        .zip(complex_lanes.chunks_exact_mut(complex_len))
                    {
                        complex_lane[copy_len..].fill(Complex::zero());
                        // A real inverse transform treats the one-sided spectrum as
                        // Hermitian: DC is real for every length. A Nyquist bin
                        // exists only for even lengths; the final odd-length bin
                        // keeps its imaginary component.
                        if spectrum_len > 0 {
                            complex_lane[0] = Complex::new(complex_lane[0].re, T::zero());
                            if even_length {
                                let last = spectrum_len - 1;
                                complex_lane[last] = Complex::new(complex_lane[last].re, T::zero());
                            }
                        }
                        if let Some(RealPlan::Inverse(plan)) = &plan {
                            plan.process_with_scratch(complex_lane, real_lane, scratch)
                                .map_err(|error| {
                                    tenferro_tensor::Error::runtime_state(
                                        "fft",
                                        format!(
                                            "complex-to-real plan rejected the lane buffers: {error}"
                                        ),
                                    )
                                })?;
                        }
                        #[cfg(feature = "fftw")]
                        if let Some(plan) = &fftw {
                            plan.real(real_lane, complex_lane);
                        }
                    }
                    let real_lanes = &*real_lanes;
                    let read = |row: usize, line: usize| {
                        // SAFETY: row < out_axis_len <= real_len and
                        // line < pass.count.
                        let value = unsafe { *real_lanes.get_unchecked(line * real_len + row) };
                        Complex::new(value, T::zero())
                    };
                    // SAFETY: each lane owns indices base + k*stride,
                    // k<out_axis_len; the jobs tile the checked output.
                    unsafe {
                        out.scatter(
                            output_base,
                            stride,
                            out_axis_len,
                            pass.count,
                            scale,
                            read,
                            &project,
                        );
                    }
                }
                _ => {
                    return Ok(());
                }
            }
        }
        Ok(())
    };
    let result = if jobs == 1 {
        #[cfg(feature = "fftw")]
        let result = fftw_region(fftw_threads, exec, || {
            run(0, &mut real_lanes, &mut complex_lanes)
        });
        #[cfg(not(feature = "fftw"))]
        let result = run(0, &mut real_lanes, &mut complex_lanes);
        result
    } else {
        let real_slots = JobSlots(real_lanes.as_mut_ptr());
        let complex_slots = JobSlots(complex_lanes.as_mut_ptr());
        let first_error = std::sync::Mutex::new(None);
        exec.fork(jobs, |job, _child| {
            // SAFETY: each job owns one checked, disjoint range of each slab.
            let outcome = run(
                job,
                unsafe { real_slots.slice(job * real_job_len, real_job_len) },
                unsafe { complex_slots.slice(job * complex_job_len, complex_job_len) },
            );
            if let Err(error) = outcome {
                first_error
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_or_insert(error);
            }
        });
        match first_error
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    };
    T::pool_release(buffers, real_lanes);
    Complex::<T>::pool_release(buffers, complex_lanes);
    result
}
