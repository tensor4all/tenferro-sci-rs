//! Block gathering of strided lines (#394): the split, its bounds, and bitwise
//! agreement with one line at a time.
use super::super::strided::{lines_per_pass, passes};
use super::*;
use num_traits::FromPrimitive;

#[test]
fn pass_width_is_a_bounded_power_of_two() {
    for (line_len, expected) in [
        (1, 16),
        (192, 16),
        (256, 16),
        (257, 8),
        (4096, 8),
        (4097, 4),
        (16 * 1024, 2),
        (16 * 1024 + 1, 1),
        (1 << 24, 1),
    ] {
        assert_eq!(lines_per_pass(line_len, 1 << 20, 1 << 20), expected);
        // Storage of one job: at most 32 Ki elements, or a single line.
        assert!(expected == 1 || expected * line_len <= 32 * 1024);
    }
    // No storage for neighbours or lines that do not exist.
    assert_eq!(lines_per_pass(8, 1, 100), 1);
    assert_eq!(lines_per_pass(8, 12, 100), 8);
    assert_eq!(lines_per_pass(8, 100, 3), 2);
}

#[test]
fn passes_cover_each_line_once_inside_its_block() {
    for stride in [1, 2, 3, 7, 16, 21, 40] {
        for width in [1, 2, 4, 8, 16] {
            for (start, end) in [
                (0, 0),
                (0, 80),
                (5, 80),
                (13, 14),
                (39, 41),
                (80, 80),
                (9, 3),
            ] {
                let mut line = start;
                for pass in passes(start, end, stride, width) {
                    assert!(pass.count.is_power_of_two() && pass.count <= width);
                    assert!(pass.inner + pass.count <= stride);
                    assert_eq!(pass.outer * stride + pass.inner, line);
                    line += pass.count;
                }
                assert_eq!(line, end.max(start), "{start}..{end} {stride} {width}");
            }
        }
    }
}

/// Bits of a value, so that signed zeros and rounding are compared exactly.
trait Bits: Copy {
    fn bits(self) -> [u64; 2];
}
impl Bits for Complex<f32> {
    fn bits(self) -> [u64; 2] {
        [self.re.to_bits().into(), self.im.to_bits().into()]
    }
}
impl Bits for Complex<f64> {
    fn bits(self) -> [u64; 2] {
        [self.re.to_bits(), self.im.to_bits()]
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    stride: usize,
    in_len: usize,
    outer: usize,
    fft_len: usize,
    operation: FftOperation,
    norm: FftNorm,
}

impl Case {
    fn out_len(&self) -> usize {
        match self.operation {
            FftOperation::R2cOnesided => self.fft_len / 2 + 1,
            _ => self.fft_len,
        }
    }
}

fn run<T: CachedFftPlanScalar + PoolScalar>(
    case: Case,
    complex: &[Complex<T>],
    in_place: bool,
    plans: &mut FftPlanCache,
    exec: Exec<'_>,
) -> Vec<Complex<T>>
where
    Complex<T>: PoolScalar,
{
    let real: Vec<T> = complex.iter().map(|x| x.re).collect();
    let shape = [case.stride, case.in_len, case.outer];
    let (fft_len, out_len) = (case.fft_len, case.out_len());
    let mut output = vec![MaybeUninit::uninit(); case.stride * out_len * case.outer];
    if in_place {
        output.write_copy_of_slice(complex);
    }
    let buffers = &mut BufferPool::new();
    let identity = std::convert::identity::<Complex<T>>;
    let (op, norm) = (case.operation, case.norm);
    let real_plan = matches!(
        op,
        FftOperation::R2cOnesided | FftOperation::R2cFull | FftOperation::C2r
    );
    let input = match op {
        FftOperation::R2cOnesided | FftOperation::R2cFull => Input::Real(&real[..]),
        _ => Input::Complex(complex),
    };
    let input = (!in_place).then_some(input);
    // SAFETY: input and output are disjoint and cover the shape; the in-place
    // cases are shape-preserving C2C on initialized storage with the identity.
    unsafe {
        if real_plan {
            execute_real(
                input,
                &shape,
                1,
                fft_len,
                out_len,
                op,
                norm,
                plans,
                buffers,
                &mut output,
                identity,
                exec,
            )
        } else {
            execute(
                input,
                &shape,
                1,
                None,
                fft_len,
                out_len,
                op,
                norm,
                plans,
                buffers,
                &mut output,
                ComplexIdentity,
                exec,
            )
        }
        .unwrap();
        output.into_iter().map(|x| x.assume_init()).collect()
    }
}

/// The transform of `case`, computed for each line as an array of its own.
fn one_line_at_a_time<T: CachedFftPlanScalar + PoolScalar>(
    case: Case,
    input: &[Complex<T>],
    plans: &mut FftPlanCache,
) -> Vec<Complex<T>>
where
    Complex<T>: PoolScalar,
{
    let single = Case {
        stride: 1,
        outer: 1,
        ..case
    };
    let mut output = vec![Complex::zero(); case.stride * case.out_len() * case.outer];
    for line in 0..case.stride * case.outer {
        let (outer, inner) = (line / case.stride, line % case.stride);
        let base = outer * case.stride * case.in_len + inner;
        let gathered: Vec<_> = (0..case.in_len)
            .map(|k| input[base + k * case.stride])
            .collect();
        let result = run(single, &gathered, false, plans, Exec::serial());
        let base = outer * case.stride * case.out_len() + inner;
        for (k, value) in result.into_iter().enumerate() {
            output[base + k * case.stride] = value;
        }
    }
    output
}

/// The lines of each RustFFT call belong to the result (see `execute`), so they
/// must not follow the width of a pass or the number of jobs.
#[test]
fn wide_passes_keep_the_lines_of_each_rustfft_call() {
    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    for (stride, outer, norm, call_lines) in [
        (22, 71, FftNorm::Backward, 2),
        (22, 71, FftNorm::Forward, 1),
        (21, 71, FftNorm::Backward, 1),
    ] {
        for threads in [1, 3, 4] {
            let mut plans = RecordingFftPlans::default();
            let mut output =
                vec![MaybeUninit::new(Complex::new(1.0_f32, 0.0)); stride * 24 * outer];
            let exec = if threads == 1 {
                Exec::serial()
            } else {
                assert!(output.len() >= MIN_PARALLEL_ELEMENTS);
                Exec::new(&pool, threads).unwrap()
            };
            // SAFETY: initialized storage, shape-preserving C2C, identity.
            unsafe {
                execute::<f32, Complex<f32>>(
                    None,
                    &[stride, 24, outer],
                    1,
                    None,
                    24,
                    24,
                    FftOperation::C2cForward,
                    norm,
                    &mut plans,
                    &mut BufferPool::new(),
                    &mut output,
                    std::convert::identity,
                    exec,
                )
                .unwrap();
            }
            let calls = plans.take_calls();
            assert_eq!(calls.len() * call_lines, stride * outer);
            assert!(calls.iter().all(|&(_, len)| len == call_lines * 24));
        }
    }
}

fn check<T: CachedFftPlanScalar + PoolScalar + FromPrimitive>()
where
    Complex<T>: PoolScalar + Bits,
{
    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    let mut plans = FftPlanCache::default();
    let norms = [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho];
    // Strides below, at and above every width, with and without a remainder;
    // lengths of each width class. The larger arrays run in parallel. Without
    // AVX, RustFFT rounds `f32` pairs of length 24 and 32 differently from a
    // single line, so the comparison leaves these two lengths out.
    let shapes = [
        (1, 12, 9),
        (2, 16, 5),
        (3, 15, 4),
        (7, 8, 3),
        (16, 20, 2),
        (31, 48, 1),
        (43, 192, 5),
        (96, 128, 3),
        (13, 300, 9),
        (5, 4099, 2),
        (3, 16 * 1024, 1),
    ];
    for (index, (stride, in_len, outer)) in shapes.into_iter().enumerate() {
        let value = |i: usize| T::from_f64((i * 7919 % 1009) as f64 / 1009.0 - 0.5).unwrap();
        let input: Vec<_> = (0..stride * in_len * outer)
            .map(|i| Complex::new(value(i), value(3 * i + 1)))
            .collect();
        for operation in [
            FftOperation::C2cForward,
            FftOperation::C2cInverse,
            FftOperation::R2cOnesided,
            FftOperation::R2cFull,
            FftOperation::C2r,
        ] {
            // Equal, padded and truncated lines.
            // Long lines only differ in the width, so one mode covers them.
            let modes = [in_len, in_len + 3, in_len - 1];
            let modes = &modes[..if in_len > 1000 { 1 } else { 3 }];
            for (mode, &fft_len) in modes.iter().enumerate() {
                let case = Case {
                    stride,
                    in_len,
                    outer,
                    fft_len,
                    operation,
                    norm: norms[(index + mode) % 3],
                };
                let expected = one_line_at_a_time(case, &input, &mut plans);
                let c2c = matches!(
                    operation,
                    FftOperation::C2cForward | FftOperation::C2cInverse
                );
                for threads in [1, 3, 4] {
                    for in_place in [false, true] {
                        if in_place && !(c2c && fft_len == in_len) {
                            continue;
                        }
                        let exec = if threads == 1 {
                            Exec::serial()
                        } else {
                            Exec::new(&pool, threads).unwrap()
                        };
                        let actual = run(case, &input, in_place, &mut plans, exec);
                        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                            assert_eq!(
                                a.bits(),
                                b.bits(),
                                "{case:?} threads={threads} in_place={in_place} element {i}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn blocks_of_f32_lines_match_single_lines_bit_for_bit() {
    check::<f32>();
}

#[test]
fn blocks_of_f64_lines_match_single_lines_bit_for_bit() {
    check::<f64>();
}

/// A pass with `inner > 0` has no output element at its base when the output
/// axis is empty, so not even the address may be formed with `ptr::add`.
#[test]
fn empty_output_axis_accepts_every_pass() {
    fn check(project: impl Projection<f64, Complex<f64>>, norm: FftNorm) {
        // 21 lines per block: passes start at the lines 0, 16 and 20.
        let input = vec![Complex::new(1.0, -1.0); 21 * 8 * 2];
        let mut output: Vec<MaybeUninit<Complex<f64>>> = Vec::new();
        // SAFETY: the transform is out of place.
        unsafe {
            execute(
                Some(Input::Complex(&input)),
                &[21, 8, 2],
                1,
                None,
                8,
                0,
                FftOperation::C2cForward,
                norm,
                &mut FftPlanCache::default(),
                &mut BufferPool::new(),
                &mut output,
                project,
                Exec::serial(),
            )
        }
        .unwrap();
    }
    for norm in [FftNorm::Backward, FftNorm::Forward] {
        check(ComplexIdentity, norm);
        check(std::convert::identity::<Complex<f64>>, norm);
    }
}

/// A safe `Projection` may return any span; only the output itself is used.
#[test]
fn a_projection_cannot_redirect_the_output() {
    /// Returns the output without its last element.
    struct Shorter;
    impl Projection<f64, Complex<f64>> for Shorter {
        fn project(&self, value: Complex<f64>) -> Complex<f64> {
            value
        }
        fn as_complex_output<'a>(
            &self,
            output: &'a mut [MaybeUninit<Complex<f64>>],
        ) -> Option<&'a mut [MaybeUninit<Complex<f64>>]> {
            output.split_last_mut().map(|(_, rest)| rest)
        }
    }
    /// Returns another span of the same length.
    struct Elsewhere;
    impl Projection<f64, Complex<f64>> for Elsewhere {
        fn project(&self, value: Complex<f64>) -> Complex<f64> {
            value
        }
        fn as_complex_output<'a>(
            &self,
            output: &'a mut [MaybeUninit<Complex<f64>>],
        ) -> Option<&'a mut [MaybeUninit<Complex<f64>>]> {
            Some(vec![MaybeUninit::uninit(); output.len()].leak())
        }
    }
    let mut output = vec![MaybeUninit::new(Complex::zero()); 6];
    let start = output.as_ptr();
    assert!(complex_output(&Shorter, &mut output).is_none());
    assert!(complex_output(&Elsewhere, &mut output).is_none());
    assert!(complex_output(&std::convert::identity::<Complex<f64>>, &mut output).is_none());
    let complex = complex_output(&ComplexIdentity, &mut output).unwrap();
    assert_eq!((complex.as_ptr(), complex.len()), (start, 6));
}
