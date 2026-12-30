//! Lines gathered per pass for one strided, unnormalized, in-place C2C axis (#394).
//!
//! The arms gather `width` neighbouring lines, run one RustFFT batch and scatter
//! them, like `fft_ndim/in_place.rs` does for one line. Every arm of a case
//! uses the same array and plan, runs once per round, and must reproduce the
//! one-line result bit for bit.
//!
//! ```text
//! taskset -c 4 cargo bench -p tenferro-fft --bench strided_width -- \
//!     sizes=128,192,200 threads=1 rounds=7
//! GLIBC_TUNABLES=glibc.malloc.hugetlb=1 taskset -c 4 cargo bench ... # huge pages
//! cargo bench -p tenferro-fft --bench strided_width -- model         # cache model
//! ```
//!
//! `model` replays the addresses of the same loops through an LRU model of an
//! L1 and an L2 cache, for hosts that do not permit hardware counters. It has
//! no prefetcher, so it counts conflict and capacity misses, not time.

use num_complex::Complex;
use rustfft::{Fft, FftNum, FftPlanner};
use std::hint::black_box;
use std::time::Instant;
use tenferro_cpu::threadteam::Exec;

struct Options {
    sizes: Vec<usize>,
    widths: Vec<usize>,
    axes: Vec<usize>,
    threads: Vec<usize>,
    rounds: usize,
    /// Byte offset of the array from a cache line. glibc returns 16 for a large
    /// allocation, which it maps directly.
    offset: usize,
    model: bool,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            sizes: vec![48, 96, 128, 192, 200, 256],
            widths: vec![1, 2, 4, 8, 16],
            axes: vec![1, 2],
            threads: vec![1],
            rounds: 7,
            offset: 16,
            model: false,
        };
        for argument in std::env::args().skip(1) {
            let (key, value) = argument.split_once('=').unwrap_or((&argument, ""));
            let list = || value.split(',').map(|x| x.parse().unwrap()).collect();
            match key {
                "sizes" => options.sizes = list(),
                "widths" => options.widths = list(),
                "axes" => options.axes = list(),
                "threads" => options.threads = list(),
                "rounds" => options.rounds = value.parse().unwrap(),
                "offset" => options.offset = value.parse().unwrap(),
                "model" => options.model = true,
                "--bench" => {}
                _ => panic!("unknown argument {argument}"),
            }
        }
        options
    }
}

/// The array of one case, shared by the jobs that own disjoint lines of it.
struct Shared<T>(*mut T);
// SAFETY: `pass` gives every line to exactly one job and joins before it returns.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Lines `[line, line + count)` of one pass, never crossing a stride block.
fn passes(
    lines: std::ops::Range<usize>,
    stride: usize,
    width: usize,
) -> impl Iterator<Item = (usize, usize)> {
    let mut line = lines.start;
    std::iter::from_fn(move || {
        let inner = line % stride;
        let count = (width - inner % width)
            .min(stride - inner)
            .min(lines.end.checked_sub(line)?);
        let first = line;
        line += count;
        (count > 0).then_some((first, count))
    })
}

fn pass<T: FftNum>(
    data: &mut [Complex<T>],
    n: usize,
    stride: usize,
    width: usize,
    plan: &dyn Fft<T>,
    storage: &mut [Vec<Complex<T>>],
    exec: Exec<'_>,
) {
    let lines = data.len() / n;
    let jobs = storage.len();
    let per_job = lines.div_ceil(jobs);
    let array = Shared(data.as_mut_ptr());
    let slots = Shared(storage.as_mut_ptr());
    exec.fork(jobs, |job, _| {
        // SAFETY: each job index runs once and owns its storage.
        let storage = unsafe { &mut *slots.get().add(job) };
        let (buffer, scratch) = storage.split_at_mut(width * n);
        let range = (job * per_job).min(lines)..((job + 1) * per_job).min(lines);
        for (line, count) in passes(range, stride, width) {
            let base = (line / stride) * stride * n + line % stride;
            // SAFETY: the pass covers `count` lines of one stride block inside
            // the array, and no other job reads or writes them.
            let source = unsafe { array.get().add(base) };
            let buffer = &mut buffer[..count * n];
            // A constant width lets the compiler unroll the copy of one row.
            macro_rules! run {
                ($width:expr) => {{
                    let width = $width;
                    for k in 0..n {
                        for j in 0..width {
                            // SAFETY: as above; j < count and k < n.
                            unsafe {
                                *buffer.get_unchecked_mut(j * n + k) = *source.add(k * stride + j);
                            }
                        }
                    }
                    plan.process_with_scratch(buffer, scratch);
                    for k in 0..n {
                        for j in 0..width {
                            // SAFETY: as above.
                            unsafe {
                                *source.add(k * stride + j) = *buffer.get_unchecked(j * n + k);
                            }
                        }
                    }
                }};
            }
            match count {
                1 => run!(1),
                2 => run!(2),
                4 => run!(4),
                8 => run!(8),
                16 => run!(16),
                _ => run!(count),
            }
        }
    });
}

fn huge_page_kib() -> usize {
    let text = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    text.lines()
        .find_map(|line| line.strip_prefix("AnonHugePages:"))
        .and_then(|value| value.trim().trim_end_matches(" kB").parse().ok())
        .unwrap_or(0)
}

fn time<T: FftNum>(name: &str, options: &Options, value: impl Fn(usize) -> Complex<T>)
where
    Complex<T>: PartialEq,
{
    let bytes = std::mem::size_of::<Complex<T>>();
    for &threads in &options.threads {
        let pool = tenferro_cpu::Pool::builder()
            .threads(threads)
            .build()
            .unwrap();
        for &n in &options.sizes {
            let plan = FftPlanner::<T>::new().plan_fft_forward(n);
            let seed: Vec<_> = (0..n * n * n).map(&value).collect();
            let mut storage = vec![Complex::new(T::zero(), T::zero()); n * n * n + 128 / bytes];
            let skip = (0..64 / bytes)
                .find(|&i| (storage[i..].as_ptr() as usize) % 64 == options.offset)
                .expect("the offset is a multiple of the element size");
            let data = &mut storage[skip..skip + n * n * n];
            for &axis in &options.axes {
                let stride = n.pow(axis as u32);
                let mut times = vec![Vec::new(); options.widths.len()];
                let mut expected: Option<Vec<Complex<T>>> = None;
                for round in 0..=options.rounds {
                    for (&width, times) in options.widths.iter().zip(&mut times) {
                        let mut slots: Vec<_> = (0..threads)
                            .map(|_| {
                                let len = width * n + plan.get_inplace_scratch_len();
                                vec![Complex::new(T::zero(), T::zero()); len]
                            })
                            .collect();
                        data.copy_from_slice(&seed);
                        let exec = Exec::new(&pool, threads).unwrap();
                        let start = Instant::now();
                        pass(
                            black_box(&mut *data),
                            n,
                            stride,
                            width,
                            plan.as_ref(),
                            &mut slots,
                            exec,
                        );
                        let elapsed = start.elapsed().as_secs_f64();
                        // Round zero warms the caches and checks the values.
                        if round > 0 {
                            times.push(elapsed * 1e9 / data.len() as f64);
                        } else {
                            let expected = expected.get_or_insert_with(|| data.to_vec());
                            // SAFETY: Complex<f32> and Complex<f64> have no padding.
                            let bits = |x: &[Complex<T>]| unsafe {
                                std::slice::from_raw_parts(
                                    x.as_ptr().cast::<u32>(),
                                    std::mem::size_of_val(x) / 4,
                                )
                                .to_vec()
                            };
                            assert!(bits(data) == bits(expected), "width {width} changed bits");
                        }
                    }
                }
                print!("time {name} n={n} axis={axis} threads={threads} ns/element");
                for (width, times) in options.widths.iter().zip(&mut times) {
                    times.sort_by(f64::total_cmp);
                    print!("  {width}: {:.3}/{:.3}", times[0], times[times.len() / 2]);
                }
                println!("  hugeKiB={}", huge_page_kib());
            }
        }
    }
}

/// One set-associative, write-allocate cache with LRU replacement.
struct Cache {
    ways: usize,
    /// Most recently used tag first, `ways` entries per set.
    tags: Vec<u64>,
    misses: u64,
}

impl Cache {
    fn new(bytes: usize, ways: usize) -> Self {
        Self {
            ways,
            tags: vec![u64::MAX; bytes / 64],
            misses: 0,
        }
    }

    fn hit(&mut self, line: u64) -> bool {
        let sets = self.tags.len() / self.ways;
        let start = (line as usize % sets) * self.ways;
        let set = &mut self.tags[start..start + self.ways];
        let found = set.iter().position(|&tag| tag == line);
        self.misses += u64::from(found.is_none());
        set[..=found.unwrap_or(self.ways - 1)].rotate_right(1);
        set[0] = line;
        found.is_some()
    }
}

/// Misses per element of one single-threaded pass over an `n`-cube.
///
/// The transform is modelled as two sweeps over each gathered line and the
/// vendor scratch. With 4 KiB pages the L2 index uses a pseudo-random frame.
fn model(bytes: usize, n: usize, axis: usize, width: usize, offset: usize, huge: bool) -> [f64; 2] {
    // Zen 5: 48 KiB 12-way L1d and 1 MiB 16-way L2.
    let mut l1 = Cache::new(48 << 10, 12);
    let mut l2 = Cache::new(1 << 20, 16);
    let mut touch = |address: usize| {
        let line = (address / 64) as u64;
        if !l1.hit(line) {
            let page = (address >> 12) as u64;
            let frame = page.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 24;
            l2.hit(if huge {
                line
            } else {
                (frame << 6) | (line & 63)
            });
        }
    };
    let stride = n.pow(axis as u32);
    let buffer = 1 << 40;
    // Two outer blocks of axis 1 repeat identically; one slab is enough there.
    let lines = if axis == 1 { 32 * n } else { n * n };
    for (line, count) in passes(0..lines, stride, width) {
        let base = offset + ((line / stride) * stride * n + line % stride) * bytes;
        let copy = |touch: &mut dyn FnMut(usize)| {
            for k in 0..n {
                for j in 0..count {
                    touch(base + (k * stride + j) * bytes);
                    touch(buffer + (j * n + k) * bytes);
                }
            }
        };
        copy(&mut touch);
        for j in 0..count {
            for _ in 0..2 {
                for k in 0..n {
                    touch(buffer + (j * n + k) * bytes);
                    touch(buffer + (width * n + k) * bytes);
                }
            }
        }
        copy(&mut touch);
    }
    let elements = (lines * n) as f64;
    [l1.misses as f64 / elements, l2.misses as f64 / elements]
}

fn main() {
    let options = Options::parse();
    if options.model {
        for (name, bytes) in [("c64", 16), ("c32", 8)] {
            for &n in &options.sizes {
                for &axis in &options.axes {
                    for huge in [false, true] {
                        let pages = if huge { "2M" } else { "4K" };
                        print!("model {name} n={n} axis={axis} pages={pages} L1/L2 per element");
                        for &width in &options.widths {
                            let [l1, l2] = model(bytes, n, axis, width, options.offset, huge);
                            print!("  {width}: {l1:.3}/{l2:.3}");
                        }
                        println!();
                    }
                }
            }
        }
        return;
    }
    let value = |i: usize| {
        let re = ((i * 17 + 3) % 257) as f64 / 257.0 - 0.5;
        let im = ((i * 29 + 5) % 263) as f64 / 263.0 - 0.5;
        (re, im)
    };
    time::<f64>("c64", &options, |i| {
        let (re, im) = value(i);
        Complex::new(re, im)
    });
    time::<f32>("c32", &options, |i| {
        let (re, im) = value(i);
        Complex::new(re as f32, im as f32)
    });
}
