//! Warm three-axis transforms of cubes through the public API (#394).
//!
//! It uses released API only, so the same file times an older checkout: build
//! it in both and alternate the binaries (A B B A). One line per case gives the
//! minimum and the median in ns per element of the complex grid, and a hash of
//! the results of round zero.
//!
//! ```text
//! taskset -c 4 cargo bench -p tenferro-fft --bench fft_cubes -- \
//!     sizes=128,192,256 threads=1 rounds=5
//! GLIBC_TUNABLES=glibc.malloc.hugetlb=1 ... # huge pages
//! ```

use num_complex::{Complex32, Complex64};
use std::time::Instant;
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_fft::{FftExecutor, FftnOptions};
use tenferro_tensor::{Dest, Tensor, TensorWrite};

/// FNV-1a over the bits of a result, to compare two checkouts.
fn hash(state: &mut u64, tensor: &Tensor) {
    let mut feed = |bits: u64| *state = (*state ^ bits).wrapping_mul(0x0100_0000_01b3);
    if let Ok(values) = tensor.as_slice::<Complex64>() {
        values.iter().for_each(|x| {
            [x.re, x.im]
                .map(f64::to_bits)
                .into_iter()
                .for_each(&mut feed)
        });
    } else if let Ok(values) = tensor.as_slice::<Complex32>() {
        values.iter().for_each(|x| {
            [x.re, x.im]
                .map(|x| x.to_bits().into())
                .into_iter()
                .for_each(&mut feed)
        });
    } else if let Ok(values) = tensor.as_slice::<f64>() {
        values.iter().for_each(|x| feed(x.to_bits()));
    } else {
        let values = tensor.as_slice::<f32>().unwrap();
        values.iter().for_each(|x| feed(x.to_bits().into()));
    }
}

fn main() {
    let mut sizes = vec![48usize, 96, 128, 189, 192, 200, 256];
    let mut threads = 1usize;
    let mut rounds = 5usize;
    let mut fftw = false;
    let mut dtypes = vec!["c64".to_owned(), "c32".to_owned()];
    for argument in std::env::args().skip(1) {
        let (key, value) = argument.split_once('=').unwrap_or((&argument, ""));
        match key {
            "sizes" => sizes = value.split(',').map(|x| x.parse().unwrap()).collect(),
            "threads" => threads = value.parse().unwrap(),
            "rounds" => rounds = value.parse().unwrap(),
            "dtypes" => dtypes = value.split(',').map(str::to_owned).collect(),
            "fftw" => fftw = true,
            "--bench" => {}
            _ => panic!("unknown argument {argument}"),
        }
    }
    let mut engine = if threads == 1 {
        CpuEngine::serial()
    } else {
        CpuEngine::new(Pool::builder().threads(threads).build().unwrap())
    };
    if fftw {
        #[cfg(feature = "fftw")]
        tenferro_fft::Fftw::load(
            tenferro_fft::FftwPlanning::Estimate,
            std::num::NonZeroUsize::MIN,
        )
        .unwrap()
        .install(&mut engine);
        #[cfg(not(feature = "fftw"))]
        panic!("build with --features fftw");
    }
    let options = FftnOptions::default().axes(vec![0, 1, 2]);
    for dtype in &dtypes {
        for &n in &sizes {
            // The batched 24-cubes of #250 in place of a single tiny cube.
            let shape = if n == 24 {
                vec![24, 24, 24, 35]
            } else {
                vec![n; 3]
            };
            // The real transform runs along the last listed, strided axis.
            let mut half = shape.clone();
            half[2] = n / 2 + 1;
            let len: usize = shape.iter().product();
            let value = |i: usize| {
                let re = ((i * 17 + 3) % 257) as f64 / 257.0 - 0.5;
                let im = ((i * 29 + 5) % 263) as f64 / 263.0 - 0.5;
                (re, im)
            };
            macro_rules! tensor {
                ($shape:expr, $map:expr) => {{
                    let len = $shape.iter().product();
                    Tensor::from_vec_col_major(
                        $shape.clone(),
                        (0..len).map(value).map($map).collect::<Vec<_>>(),
                    )
                    .unwrap()
                }};
            }
            let (mut grid, input, mut output, mut real, mut spectrum) = if dtype == "c64" {
                let complex = |(re, im)| Complex64::new(re, im);
                (
                    tensor!(shape, complex),
                    tensor!(shape, complex),
                    tensor!(shape, complex),
                    tensor!(shape, |(re, _): (f64, f64)| re),
                    tensor!(half, complex),
                )
            } else {
                let complex = |(re, im)| Complex32::new(re as f32, im as f32);
                (
                    tensor!(shape, complex),
                    tensor!(shape, complex),
                    tensor!(shape, complex),
                    tensor!(shape, |(re, _): (f64, f64)| re as f32),
                    tensor!(half, complex),
                )
            };
            let mut executor = FftExecutor::default();
            let mut times = [const { Vec::new() }; 6];
            let mut bits = 0xcbf2_9ce4_8422_2325;
            for round in 0..=rounds {
                let mut arm = 0;
                macro_rules! time {
                    ($call:expr) => {{
                        let start = Instant::now();
                        $call.unwrap();
                        let elapsed = start.elapsed().as_secs_f64();
                        // Round zero plans and warms the buffer pool.
                        if round > 0 {
                            times[arm].push(elapsed * 1e9 / len as f64);
                        }
                        arm += 1;
                    }};
                }
                // Forward and inverse alternate, so the values stay bounded.
                let write = TensorWrite::from_tensor(&mut grid);
                time!(executor.fftn_in_place(write, &options, &mut engine));
                let write = TensorWrite::from_tensor(&mut grid);
                time!(executor.ifftn_in_place(write, &options, &mut engine));
                let dest = Dest::overwrite(&mut output);
                time!(executor.fftn_into(&input, &options, &mut engine, dest));
                let dest = Dest::overwrite(&mut output);
                time!(executor.ifftn_into(&input, &options, &mut engine, dest));
                let dest = Dest::overwrite(&mut spectrum);
                time!(executor.rfftn_into(&real, &options, &mut engine, dest));
                let lengths = options.clone().shape(Some(shape[..3].to_vec()));
                let dest = Dest::overwrite(&mut real);
                time!(executor.irfftn_into(&spectrum, &lengths, &mut engine, dest));
                assert_eq!(arm, times.len());
                if round == 0 {
                    for tensor in [&grid, &output, &spectrum, &real] {
                        hash(&mut bits, tensor);
                    }
                    // The inverse replaced the forward result; repeat that one.
                    let dest = Dest::overwrite(&mut output);
                    executor
                        .fftn_into(&input, &options, &mut engine, dest)
                        .unwrap();
                    hash(&mut bits, &output);
                }
            }
            print!("{dtype} n={n} threads={threads}");
            let names = ["fft!", "ifft!", "fft", "ifft", "rfft", "irfft"];
            for (name, times) in names.iter().zip(&mut times) {
                times.sort_by(f64::total_cmp);
                print!("  {name} {:.3}/{:.3}", times[0], times[times.len() / 2]);
            }
            println!("  bits={bits:016x}");
        }
    }
}
