//! Line-selective in-place batched C2C FFT (#402).
//!
//! The caller names the lines of one axis only; the kernel derives the lines of
//! the other transformed axes. Tests use a deterministic 3D sphere of active
//! plane-wave coefficients and compare against the full-box transform.

use std::collections::BTreeSet;

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftLines, FftNorm, FftOps, FftnOptions};
use tenferro_tensor::{Dest, ErrorKind, Tensor, TensorWrite, TypedTensorViewMut, TypedTensorWrite};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn ramp(count: usize) -> Vec<Complex64> {
    (0..count)
        .map(|i| {
            c(
                ((i * 7) % 13) as f64 / 4.0 - 1.5,
                ((i * 5) % 11) as f64 / 8.0 - 0.5,
            )
        })
        .collect()
}

#[track_caller]
fn assert_close(actual: &[Complex64], expected: &[Complex64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).norm() <= tol * (1.0 + e.norm()),
            "element {index}: {a} != {e}"
        );
    }
}

fn run_n(
    values: &[Complex64],
    shape: &[usize],
    options: &FftnOptions,
    inverse: bool,
) -> Vec<Complex64> {
    let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), values.to_vec()).unwrap();
    let mut executor = FftExecutor::default();
    let mut engine = CpuEngine::serial();
    let data = TensorWrite::from_tensor(&mut tensor);
    if inverse {
        executor.ifftn_in_place(data, options, &mut engine).unwrap();
    } else {
        executor.fftn_in_place(data, options, &mut engine).unwrap();
    }
    tensor.as_slice::<Complex64>().unwrap().to_vec()
}

/// Active points of a deterministic sphere in a 3D box and the sorted line
/// indices of the active sticks `(i1, i2)` along axis 0.
fn sphere(dims: [usize; 3], radius2: i32) -> (Vec<[usize; 3]>, Vec<usize>) {
    let [n0, n1, n2] = dims;
    let mut points = Vec::new();
    let mut sticks = BTreeSet::new();
    for i2 in 0..n2 {
        for i1 in 0..n1 {
            for i0 in 0..n0 {
                let d0 = 2 * i0 as i32 - (n0 as i32 - 1);
                let d1 = 2 * i1 as i32 - (n1 as i32 - 1);
                let d2 = 2 * i2 as i32 - (n2 as i32 - 1);
                if d0 * d0 + d1 * d1 + d2 * d2 <= radius2 {
                    points.push([i0, i1, i2]);
                    sticks.insert(i1 + n1 * i2);
                }
            }
        }
    }
    (points, sticks.into_iter().collect())
}

fn flat_3d(shape: [usize; 3], i: [usize; 3]) -> usize {
    let [n0, n1, _] = shape;
    i[0] + n0 * (i[1] + n1 * i[2])
}

#[test]
fn sphere_nonzero_input_and_needed_output_match_the_full_transform() {
    let shape = [5, 6, 4];
    let [n0, n1, n2] = shape;
    let (points, sticks) = sphere(shape, 5);
    assert!(!sticks.is_empty() && sticks.len() < n1 * n2);
    let mut sparse = vec![c(0.0, 0.0); n0 * n1 * n2];
    for (ordinal, &point) in points.iter().enumerate() {
        let value = c(
            point[0] as f64 + 0.5,
            point[1] as f64 - 0.25 * point[2] as f64 + 0.1 * ordinal as f64,
        );
        sparse[flat_3d(shape, point)] = value;
    }

    let forward_axes = vec![0, 1, 2];
    let backward_axes = vec![2, 1, 0];

    // G -> r: nonzero_input on the first executed axis 0 (sticks).
    let nonzero = FftnOptions::default()
        .axes(forward_axes.clone())
        .lines(Some(FftLines::nonzero_input(sticks.clone())));
    let selected = run_n(&sparse, &shape, &nonzero, true);
    let full = run_n(
        &sparse,
        &shape,
        &FftnOptions::default().axes(forward_axes),
        true,
    );
    assert_close(&selected, &full, 1e-12);

    // r -> G: needed_output on the last executed axis 0 (sticks) with axes [2, 1, 0].
    let needed = FftnOptions::default()
        .axes(backward_axes.clone())
        .lines(Some(FftLines::needed_output(sticks.clone())));
    let dense = ramp(n0 * n1 * n2);
    let selected = run_n(&dense, &shape, &needed, false);
    let full = run_n(
        &dense,
        &shape,
        &FftnOptions::default().axes(backward_axes),
        false,
    );
    for &stick in &sticks {
        let i1 = stick % n1;
        let i2 = stick / n1;
        for i0 in 0..n0 {
            let index = flat_3d(shape, [i0, i1, i2]);
            assert!(
                (selected[index] - full[index]).norm() <= 1e-11 * (1.0 + full[index].norm()),
                "stick {stick}, element {i0}: {} != {}",
                selected[index],
                full[index]
            );
        }
    }

    // Round trip G -> r -> G on the selected lines recovers the sparse input.
    let roundtrip = run_n(
        &selected_from_ifftn(&sparse, &shape, &sticks),
        &shape,
        &needed,
        false,
    );
    for &stick in &sticks {
        let i1 = stick % n1;
        let i2 = stick / n1;
        for i0 in 0..n0 {
            let index = flat_3d(shape, [i0, i1, i2]);
            assert!((roundtrip[index] - sparse[index]).norm() <= 1e-11);
        }
    }
}

fn selected_from_ifftn(
    sparse: &[Complex64],
    shape: &[usize; 3],
    sticks: &[usize],
) -> Vec<Complex64> {
    let options = FftnOptions::default()
        .axes(vec![0, 1, 2])
        .lines(Some(FftLines::nonzero_input(sticks.to_vec())));
    run_n(sparse, shape, &options, true)
}

#[test]
fn batch_axis_is_not_part_of_the_line_index() {
    // Interleaved batch axis 1: transformed axes are [0, 2, 3].
    let shape = [5usize, 2, 6, 4];
    let dims = [shape[0], shape[2], shape[3]];
    let [n0, _, n1, _] = shape;
    let (points, sticks) = sphere(dims, 5);
    assert!(!sticks.is_empty() && sticks.len() < dims[1] * dims[2]);
    let count: usize = shape.iter().product();
    let mut sparse = vec![c(0.0, 0.0); count];
    let index = |band: usize, [i0, i1, i2]: [usize; 3]| i0 + n0 * (band + 2 * (i1 + n1 * i2));
    for band in 0..2 {
        for (ordinal, &point) in points.iter().enumerate() {
            sparse[index(band, point)] = c(
                point[0] as f64 + 0.25 * band as f64,
                point[1] as f64 - point[2] as f64 + 0.05 * ordinal as f64,
            );
        }
    }
    let axes = vec![0, 2, 3];
    let selected_options = FftnOptions::default()
        .axes(axes.clone())
        .lines(Some(FftLines::nonzero_input(sticks)));
    let selected = run_n(&sparse, &shape, &selected_options, true);
    let full = run_n(&sparse, &shape, &FftnOptions::default().axes(axes), true);
    assert_close(&selected, &full, 1e-12);
}

#[test]
fn complex32_selection_matches_the_full_transform() {
    let shape = [5, 6, 4];
    let [n0, n1, n2] = shape;
    let (points, sticks) = sphere(shape, 5);
    let mut sparse = vec![Complex32::new(0.0, 0.0); n0 * n1 * n2];
    for (ordinal, &point) in points.iter().enumerate() {
        sparse[flat_3d(shape, point)] = Complex32::new(
            point[0] as f32 + 0.5,
            point[1] as f32 - 0.25 * point[2] as f32 + 0.1 * ordinal as f32,
        );
    }
    let run = |options: &FftnOptions| {
        let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), sparse.clone()).unwrap();
        FftExecutor::default()
            .ifftn_in_place(
                TensorWrite::from_tensor(&mut tensor),
                options,
                &mut CpuEngine::serial(),
            )
            .unwrap();
        tensor.as_slice::<Complex32>().unwrap().to_vec()
    };
    let selected = run(&FftnOptions::default()
        .axes(vec![0, 1, 2])
        .lines(Some(FftLines::nonzero_input(sticks))));
    let full = run(&FftnOptions::default().axes(vec![0, 1, 2]));
    for (a, e) in selected.iter().zip(&full) {
        assert!((a - e).norm() <= 1e-4 * (1.0 + e.norm()), "{a} != {e}");
    }
}

#[test]
fn empty_and_all_line_lists_are_valid() {
    let shape = [3, 4];
    let count = 12;
    // Empty nonzero_input with an all-zero input transforms nothing.
    let zeros = vec![c(0.0, 0.0); count];
    let empty = FftnOptions::default()
        .axes(vec![0, 1])
        .lines(Some(FftLines::nonzero_input(vec![])));
    assert_close(&run_n(&zeros, &shape, &empty, true), &zeros, 0.0);
    // Empty needed_output leaves the buffer untouched.
    let dense = ramp(count);
    let empty_output = FftnOptions::default()
        .axes(vec![0, 1])
        .lines(Some(FftLines::needed_output(vec![])));
    let unchanged = run_n(&dense, &shape, &empty_output, false);
    for (a, e) in unchanged.iter().zip(&dense) {
        assert_eq!(
            (a.re.to_bits(), a.im.to_bits()),
            (e.re.to_bits(), e.im.to_bits())
        );
    }
    // All lines along the named axis match the full transform.
    let all = FftnOptions::default()
        .axes(vec![0, 1])
        .lines(Some(FftLines::nonzero_input((0..4).collect())));
    let selected = run_n(&dense, &shape, &all, true);
    let full = run_n(
        &dense,
        &shape,
        &FftnOptions::default().axes(vec![0, 1]),
        true,
    );
    assert_close(&selected, &full, 1e-12);
    let all_output = FftnOptions::default()
        .axes(vec![1, 0])
        .lines(Some(FftLines::needed_output((0..4).collect())));
    let selected = run_n(&dense, &shape, &all_output, false);
    let full = run_n(
        &dense,
        &shape,
        &FftnOptions::default().axes(vec![1, 0]),
        false,
    );
    assert_close(&selected, &full, 1e-12);
}

#[track_caller]
fn assert_rejected(shape: &[usize], options: &FftnOptions, inverse: bool, message: &str) {
    let count: usize = shape.iter().product();
    let x = ramp(count);
    let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), x.clone()).unwrap();
    let mut executor = FftExecutor::default();
    let mut engine = CpuEngine::serial();
    let data = TensorWrite::from_tensor(&mut tensor);
    let error = if inverse {
        executor
            .ifftn_in_place(data, options, &mut engine)
            .unwrap_err()
    } else {
        executor
            .fftn_in_place(data, options, &mut engine)
            .unwrap_err()
    };
    assert!(matches!(error.kind(), ErrorKind::Validation(_)), "{error}");
    assert!(error.to_string().contains(message), "{error}");
    let after = tensor.as_slice::<Complex64>().unwrap();
    assert!(
        after
            .iter()
            .zip(&x)
            .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()),
        "a rejected call wrote the caller's data"
    );
}

#[test]
fn invalid_line_lists_are_rejected_before_any_write() {
    assert_rejected(
        &[3, 4],
        &FftnOptions::default()
            .axes(vec![0, 1])
            .lines(Some(FftLines::nonzero_input(vec![2, 1]))),
        true,
        "strictly increasing",
    );
    assert_rejected(
        &[3, 4],
        &FftnOptions::default()
            .axes(vec![0, 1])
            .lines(Some(FftLines::nonzero_input(vec![1, 1]))),
        true,
        "strictly increasing",
    );
    assert_rejected(
        &[3, 4],
        &FftnOptions::default()
            .axes(vec![0, 1])
            .lines(Some(FftLines::nonzero_input(vec![4]))),
        true,
        "out of range",
    );
    assert_rejected(
        &[3, 4],
        &FftnOptions::default()
            .axes(vec![1, 0])
            .lines(Some(FftLines::needed_output(vec![4]))),
        false,
        "out of range",
    );
    assert_rejected(
        &[3, 4],
        &FftnOptions::default()
            .axes(vec![1, 0])
            .lines(Some(FftLines::needed_output(vec![3, 2]))),
        false,
        "strictly increasing",
    );
}

#[cfg(debug_assertions)]
#[test]
fn nonzero_input_outside_named_lines_is_rejected_unchanged() {
    assert_rejected(
        &[3, 4],
        &FftnOptions::default()
            .axes(vec![0, 1])
            .lines(Some(FftLines::nonzero_input(vec![0]))),
        true,
        "outside the named lines",
    );
    assert_rejected(
        &[3, 4],
        &FftnOptions::default()
            .axes(vec![0, 1])
            .lines(Some(FftLines::nonzero_input(vec![]))),
        true,
        "outside the named lines",
    );
}

#[test]
fn parallel_selected_strided_axis_matches_the_full_transform_on_needed_lines() {
    let shape = [64usize, 32, 32];
    let [n0, n1, n2] = shape;
    let count = n0 * n1 * n2;
    let dense = ramp(count);
    let lines: Vec<usize> = (0..1024).collect();
    let options = FftnOptions::default()
        .axes(vec![0, 1, 2])
        .lines(Some(FftLines::needed_output(lines.clone())));
    let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), dense.clone()).unwrap();
    let mut engine = CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    FftExecutor::default()
        .fftn_in_place(TensorWrite::from_tensor(&mut tensor), &options, &mut engine)
        .unwrap();
    let selected = tensor.as_slice::<Complex64>().unwrap();
    let full = run_n(
        &dense,
        &shape,
        &FftnOptions::default().axes(vec![0, 1, 2]),
        false,
    );
    for &line in &lines {
        let i0 = line % n0;
        let i1 = line / n0;
        for i2 in 0..n2 {
            let index = i0 + n0 * (i1 + n1 * i2);
            assert!(
                (selected[index] - full[index]).norm() <= 1e-10 * (1.0 + full[index].norm()),
                "line {line}, element {i2}: {} != {}",
                selected[index],
                full[index]
            );
        }
    }
}

#[test]
fn parallel_selected_lines_with_remainder_job_match_the_full_transform() {
    // 5 selected lines over 4 jobs gives per_job = 2 and a trailing job that
    // starts past the line list.
    let shape = [8192usize, 8];
    let n0 = shape[0];
    let count = n0 * shape[1];
    let dense = ramp(count);
    let lines: Vec<usize> = (0..5).collect();
    let options = FftnOptions::default()
        .axes(vec![1, 0])
        .lines(Some(FftLines::needed_output(lines.clone())));
    let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), dense.clone()).unwrap();
    let mut engine = CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    FftExecutor::default()
        .fftn_in_place(TensorWrite::from_tensor(&mut tensor), &options, &mut engine)
        .unwrap();
    let selected = tensor.as_slice::<Complex64>().unwrap();
    let full = run_n(
        &dense,
        &shape,
        &FftnOptions::default().axes(vec![1, 0]),
        false,
    );
    for &line in &lines {
        for i0 in 0..n0 {
            let index = i0 + n0 * line;
            assert!(
                (selected[index] - full[index]).norm() <= 1e-10 * (1.0 + full[index].norm()),
                "line {line}, element {i0}: {} != {}",
                selected[index],
                full[index]
            );
        }
    }
}

#[test]
fn parallel_small_selected_work_is_bit_identical_across_threads_and_matches_full() {
    // 27^3 with 4 bands: 85 selected sticks and 297 derived slabs, so both
    // selected axes stay below the full-box parallel grain but above the
    // selected-work grain.
    let bands = 4usize;
    let count = 27 * 27 * 27 * bands;
    let mut sticks = Vec::new();
    for row in 0..11 {
        let i2 = 8 + row;
        let width = if row < 8 { 8 } else { 7 };
        let start = (27 - width) / 2;
        for i1 in start..start + width {
            sticks.push(i1 + 27 * i2);
        }
    }
    sticks.sort_unstable();
    let mut sparse = vec![c(0.0, 0.0); count];
    for band in 0..bands {
        for (ordinal, &stick) in sticks.iter().enumerate() {
            for i0 in 0..27 {
                let index = i0 + 27 * stick + 27 * 27 * 27 * band;
                sparse[index] = c(
                    i0 as f64 + 0.5 + ordinal as f64,
                    band as f64 - 0.25 * i0 as f64,
                );
            }
        }
    }
    let options = FftnOptions::default()
        .axes(vec![0, 1, 2])
        .lines(Some(FftLines::nonzero_input(sticks)));
    let full_options = FftnOptions::default().axes(vec![0, 1, 2]);
    let tensor_shape = vec![27, 27, 27, bands];
    let run = |engine: &mut CpuEngine| {
        let mut tensor = Tensor::from_vec_col_major(tensor_shape.clone(), sparse.clone()).unwrap();
        FftExecutor::default()
            .ifftn_in_place(TensorWrite::from_tensor(&mut tensor), &options, engine)
            .unwrap();
        tensor.as_slice::<Complex64>().unwrap().to_vec()
    };
    let serial = run(&mut CpuEngine::serial());
    let mut parallel_engine =
        CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    let parallel = run(&mut parallel_engine);
    for (index, (a, b)) in serial.iter().zip(&parallel).enumerate() {
        assert_eq!(
            (a.re.to_bits(), a.im.to_bits()),
            (b.re.to_bits(), b.im.to_bits()),
            "element {index}: {a} != {b}"
        );
    }
    let full = run_n(&sparse, &tensor_shape, &full_options, true);
    assert_close(&serial, &full, 1e-12);
}

#[test]
fn needed_output_with_batch_axis_and_negative_axes_matches_full() {
    let shape = [5usize, 2, 6, 4];
    let [n0, _, n1, n2] = shape;
    let (_, sticks) = sphere([n0, n1, n2], 5);
    assert!(!sticks.is_empty() && sticks.len() < n1 * n2);
    let count = n0 * 2 * n1 * n2;
    let dense = ramp(count);
    // Normalized to [3, 2, 0]; the last executed axis is 0.
    let axes = vec![-1isize, -2, -4];
    let options = FftnOptions::default()
        .axes(axes.clone())
        .lines(Some(FftLines::needed_output(sticks.clone())));
    let selected = run_n(&dense, &shape, &options, false);
    let full = run_n(&dense, &shape, &FftnOptions::default().axes(axes), false);
    for band in 0..2 {
        for &stick in &sticks {
            let i1 = stick % n1;
            let i2 = stick / n1;
            for i0 in 0..n0 {
                let index = i0 + n0 * (band + 2 * (i1 + n1 * i2));
                assert!(
                    (selected[index] - full[index]).norm() <= 1e-11 * (1.0 + full[index].norm()),
                    "band {band}, stick {stick}, element {i0}: {} != {}",
                    selected[index],
                    full[index]
                );
            }
        }
    }
}

#[test]
fn complex32_needed_output_matches_the_full_transform() {
    let shape = [5usize, 6, 4];
    let [n0, n1, n2] = shape;
    let dense: Vec<Complex32> = (0..n0 * n1 * n2)
        .map(|i| {
            Complex32::new(
                ((i * 7) % 13) as f32 / 4.0 - 1.5,
                ((i * 5) % 11) as f32 / 8.0 - 0.5,
            )
        })
        .collect();
    let lines: Vec<usize> = (0..6).collect();
    let run = |options: &FftnOptions| {
        let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), dense.clone()).unwrap();
        FftExecutor::default()
            .fftn_in_place(
                TensorWrite::from_tensor(&mut tensor),
                options,
                &mut CpuEngine::serial(),
            )
            .unwrap();
        tensor.as_slice::<Complex32>().unwrap().to_vec()
    };
    let selected = run(&FftnOptions::default()
        .axes(vec![0, 1, 2])
        .lines(Some(FftLines::needed_output(lines.clone()))));
    let full = run(&FftnOptions::default().axes(vec![0, 1, 2]));
    for &line in &lines {
        let i0 = line % n0;
        let i1 = line / n0;
        for i2 in 0..n2 {
            let index = i0 + n0 * (i1 + n1 * i2);
            assert!(
                (selected[index] - full[index]).norm() <= 1e-4 * (1.0 + full[index].norm()),
                "line {line}, element {i2}: {} != {}",
                selected[index],
                full[index]
            );
        }
    }
}

#[test]
fn line_selection_matches_full_for_forward_and_ortho_norms() {
    let shape = [3usize, 4, 5];
    let [n0, n1, n2] = shape;
    let count = n0 * n1 * n2;
    let axes = vec![1isize, 0, 2];
    // needed_output names axis 2 (lines over axes [0, 1]); nonzero_input names
    // axis 1 (lines over axes [0, 2]).
    let output_lines: Vec<usize> = vec![0, 2, 5, n0 * n1 - 1];
    let input_lines: Vec<usize> = vec![0, 1, n0, n0 * n2 - 1];
    let mut sparse = vec![c(0.0, 0.0); count];
    for (ordinal, &line) in input_lines.iter().enumerate() {
        let i0 = line % n0;
        let i2 = line / n0;
        for i1 in 0..n1 {
            let index = i0 + n0 * (i1 + n1 * i2);
            sparse[index] = c(
                i0 as f64 + 0.5 + ordinal as f64,
                i1 as f64 - 0.25 * i2 as f64,
            );
        }
    }
    let dense = ramp(count);
    for norm in [FftNorm::Forward, FftNorm::Ortho] {
        let needed = FftnOptions::default()
            .axes(axes.clone())
            .norm(norm)
            .lines(Some(FftLines::needed_output(output_lines.clone())));
        let selected = run_n(&dense, &shape, &needed, false);
        let full = run_n(
            &dense,
            &shape,
            &FftnOptions::default().axes(axes.clone()).norm(norm),
            false,
        );
        for &line in &output_lines {
            let i0 = line % n0;
            let i1 = line / n0;
            for i2 in 0..n2 {
                let index = i0 + n0 * (i1 + n1 * i2);
                assert!(
                    (selected[index] - full[index]).norm() <= 1e-11 * (1.0 + full[index].norm()),
                    "{norm:?} output line {line}, element {i2}: {} != {}",
                    selected[index],
                    full[index]
                );
            }
        }
        let nonzero = FftnOptions::default()
            .axes(axes.clone())
            .norm(norm)
            .lines(Some(FftLines::nonzero_input(input_lines.clone())));
        let selected = run_n(&sparse, &shape, &nonzero, true);
        let full = run_n(
            &sparse,
            &shape,
            &FftnOptions::default().axes(axes.clone()).norm(norm),
            true,
        );
        assert_close(&selected, &full, 1e-11);
    }
}

#[test]
fn line_selection_on_a_borrowed_view_with_offset_matches_full() {
    let shape = [5usize, 6];
    let [n0, n1] = shape;
    let count = n0 * n1;
    let offset = 3usize;
    let sentinel = c(99.0, -7.0);
    let dense = ramp(count);
    let mut storage = vec![sentinel; offset + count + 2];
    storage[offset..offset + count].copy_from_slice(&dense);
    let lines: Vec<usize> = vec![0, 2, 4];
    let options = FftnOptions::default()
        .axes(vec![0, 1])
        .lines(Some(FftLines::needed_output(lines.clone())));
    {
        let view = TypedTensorViewMut::from_slice(
            shape,
            [1isize, n0 as isize],
            offset as isize,
            &mut storage,
        )
        .unwrap();
        let data = TypedTensorWrite::from_view(view).into_tensor_write();
        FftExecutor::default()
            .fftn_in_place(data, &options, &mut CpuEngine::serial())
            .unwrap();
    }
    assert!(storage[..offset].iter().all(|&value| value == sentinel));
    assert!(storage[offset + count..]
        .iter()
        .all(|&value| value == sentinel));
    let full = run_n(
        &dense,
        &shape,
        &FftnOptions::default().axes(vec![0, 1]),
        false,
    );
    for &line in &lines {
        for i1 in 0..n1 {
            let index = line + n0 * i1;
            assert!(
                (storage[offset + index] - full[index]).norm()
                    <= 1e-11 * (1.0 + full[index].norm()),
                "line {line}, element {i1}: {} != {}",
                storage[offset + index],
                full[index]
            );
        }
    }
}

#[test]
fn out_of_place_and_into_entries_reject_lines_with_unsupported() {
    let x = Tensor::from_vec_col_major([2, 2], vec![c(1.0, 0.0); 4]).unwrap();
    let options = FftnOptions::default().lines(Some(FftLines::needed_output(vec![0])));
    let mut engine = CpuEngine::serial();
    let error = x.fftn_with(&options, &mut engine).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
    assert!(error.to_string().contains("lines"), "{error}");

    let mut out = Tensor::from_vec_col_major([2, 2], vec![c(0.0, 0.0); 4]).unwrap();
    let error = FftExecutor::default()
        .fftn_into(&x, &options, &mut engine, Dest::overwrite(&mut out))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
    assert!(error.to_string().contains("lines"), "{error}");
    assert!(out
        .as_slice::<Complex64>()
        .unwrap()
        .iter()
        .all(|v| *v == c(0.0, 0.0)));
}

#[test]
fn traced_n_axes_rejects_lines_with_unsupported() {
    use tenferro_fft::TracedFftOps;
    use tenferro_runtime::TraceContext;

    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2, 2], vec![c(1.0, 0.0); 4])
        .unwrap();
    let options = FftnOptions::default().lines(Some(FftLines::needed_output(vec![0])));
    let error = x.fftn_with(&options).unwrap_err();
    assert!(error.to_string().contains("lines"), "{error}");
}

#[cfg(feature = "autodiff")]
#[test]
fn eager_n_axes_rejects_lines_with_unsupported() {
    use tenferro_ad::EagerRuntime;
    use tenferro_fft::EagerFftOps;

    let runtime = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let options = FftnOptions::default().lines(Some(FftLines::needed_output(vec![0])));
    let result = runtime.with_eager_session(&mut engine, |s| {
        let x = s.constant_from(Tensor::from_vec_col_major([2, 2], vec![c(1.0, 0.0); 4])?)?;
        let _ = s.fftn_with(&x, &options)?;
        Ok::<_, tenferro_ad::Error>(())
    });
    let error = result.unwrap_err();
    assert!(error.to_string().contains("lines"), "{error}");
}

#[test]
fn line_selection_matches_the_previous_output_bit_for_bit() {
    // Values captured from the uncached implementation before LinePlan was
    // cached on the executor (#403). Both line kinds must keep the same bits.
    const NEEDED: &[(usize, u64, u64)] = &[
        (0x0, 0xc000000000000000, 0x401f800000000000),
        (0xc, 0x3fddc7a6736bb28e, 0x3fc29d9e7f6289d0),
        (0x18, 0xbfe03adc10adecef, 0x3ffba26d92e89a20),
        (0x24, 0x3ff81d6e0856f676, 0xc00bd136c9744d0e),
        (0x30, 0x3fe11c2cc64a26b7, 0xbffe53b3cfec5136),
        (0x2, 0xbfd9126145e9ece4, 0xc002d20cd1372fe8),
        (0xe, 0xbfb36f993f455cb0, 0xc013231bc0d47982),
        (0x1a, 0x400135b7dd91dd9e, 0x4022b1c267f09911),
        (0x26, 0xc016cfd4c53a26f2, 0xc01f10298c0b1c36),
        (0x32, 0xbfea052f2406fca8, 0xbff9c0fe0c0671a4),
        (0x5, 0x400f800000000000, 0xbfc7945c021a5a00),
        (0x11, 0xbfeb1f11e4bcdfa8, 0xc01882ba4d3cb3a8),
        (0x1d, 0x3ff88ecad4c082c5, 0x4017fbc8bb130058),
        (0x29, 0xbff329a423d71a2d, 0xc011841ca173c86c),
        (0x35, 0xc00b6acedf457c62, 0xc001709dd8a362e4),
        (0xb, 0x4004800000000000, 0xc00486ba3fde5a5c),
        (0x17, 0x3ff447809dac92c6, 0xc016393f986f0003),
        (0x23, 0x4016029803972098, 0x4021762dcb243202),
        (0x2f, 0xc0222df0d7e8bd5f, 0xc00a157b9f8d77a2),
        (0x3b, 0xbfcf12cf66195198, 0xc010e5010e237b04),
    ];
    const NONZERO: &[(usize, u64, u64)] = &[
        (0x0, 0x3fe7777777777778, 0x3fd4444444444444),
        (0x1, 0xbfbfd8ca15846d20, 0xbfacf29a5ef86cca),
        (0x2, 0xbf824ac064eda793, 0x3fd28d423acdfc89),
        (0x3, 0x3fc1111111111111, 0xbfc1111111111111),
        (0x4, 0x3fa1111111111113, 0xbfa1111111111113),
        (0x5, 0x3fa1111111111113, 0xbfa1111111111113),
        (0x6, 0x0000000000000000, 0xbfc1111111111111),
        (0x7, 0x0000000000000000, 0xbfa1111111111113),
        (0x8, 0x0000000000000000, 0xbfa1111111111113),
        (0x9, 0xbfc1111111111111, 0xbfc1111111111111),
        (0xa, 0xbfa1111111111113, 0xbfa1111111111113),
        (0xb, 0xbfa1111111111113, 0xbfa1111111111113),
        (0xc, 0x3fd44ded1b81a723, 0x3fa7786df5da9694),
        (0xd, 0xbfe0f5427b627c3b, 0x3fdb05c79f5a199a),
        (0xe, 0x3fcd5ddda73f03c8, 0x3fd89f27b62e1618),
        (0xf, 0x3fb6572eb9621c15, 0xbfb6572eb9621c15),
        (0x10, 0x3fafac63a205f55d, 0x3fb2b923328c9a98),
        (0x11, 0x3fb3ae3d9b17f0f5, 0xbf962f89ff4f2c31),
        (0x12, 0x0000000000000000, 0xbfb6572eb9621c15),
        (0x13, 0x3fb147aa81c7caa3, 0x3f77178b0c4cff47),
        (0x14, 0x3f9c44b636884bd0, 0xbfa93a201aebbc01),
        (0x15, 0xbfb6572eb9621c15, 0xbfb6572eb9621c15),
        (0x16, 0x3fb2b923328c9a98, 0xbfafac63a205f55d),
        (0x17, 0xbf962f89ff4f2c31, 0xbfb3ae3d9b17f0f5),
        (0x18, 0xbfd0b20315587cef, 0xbf88753d4b5dc99a),
        (0x19, 0xbfd914de0c4df65b, 0x3fe2c0fb87f18278),
        (0x1a, 0x3fc9c47cd4746fb0, 0xbfc75b65775706cd),
        (0x1b, 0x3f8a135701bbec27, 0xbf8a135701bbec27),
        (0x1c, 0x3fb15d0f6b682632, 0x3fb86bde2f239d70),
        (0x1d, 0xbf65f7bef76a4ae0, 0xbfa601ef375c8e35),
        (0x1e, 0x0000000000000000, 0xbf8a135701bbec27),
        (0x1f, 0x3fb4e476cd45e1d0, 0x3f8c3b3b0eeddcfa),
        (0x20, 0xbf97616b26d332e2, 0xbf94a27347e5e988),
        (0x21, 0xbf8a135701bbec27, 0xbf8a135701bbec27),
        (0x22, 0x3fb86bde2f239d70, 0xbfb15d0f6b682632),
        (0x23, 0xbfa601ef375c8e35, 0x3f65f7bef76a4ae0),
        (0x24, 0xbfc9ddf828e86f50, 0x3fcc90e4326c4d98),
        (0x25, 0x3fb954ee1029a2dd, 0x3fcab18e2d35db10),
        (0x26, 0xbfabddf914689102, 0xbfe41772676f9ae9),
        (0x27, 0x3f8a135701bbec27, 0xbf8a135701bbec27),
        (0x28, 0x3fa601ef375c8e35, 0x3f65f7bef76a4ae0),
        (0x29, 0xbfb86bde2f239d70, 0xbfb15d0f6b682632),
        (0x2a, 0x0000000000000000, 0xbf8a135701bbec27),
        (0x2b, 0x3f97616b26d332e2, 0xbf94a27347e5e988),
        (0x2c, 0xbfb4e476cd45e1d0, 0x3f8c3b3b0eeddcfa),
        (0x2d, 0xbf8a135701bbec27, 0xbf8a135701bbec27),
        (0x2e, 0x3f65f7bef76a4ae0, 0xbfa601ef375c8e35),
        (0x2f, 0xbfb15d0f6b682632, 0x3fb86bde2f239d70),
        (0x30, 0x3fda64231f5c1e88, 0x3fdb47e5ce25306c),
        (0x31, 0x3fd0e9df1c1154ba, 0xbfc824209820fd63),
        (0x32, 0xbfc7993a5f99db65, 0xbfd57ff49459d92e),
        (0x33, 0x3fb6572eb9621c15, 0xbfb6572eb9621c15),
        (0x34, 0x3f962f89ff4f2c31, 0xbfb3ae3d9b17f0f5),
        (0x35, 0xbfb2b923328c9a98, 0xbfafac63a205f55d),
        (0x36, 0x0000000000000000, 0xbfb6572eb9621c15),
        (0x37, 0xbf9c44b636884bd0, 0xbfa93a201aebbc01),
        (0x38, 0xbfb147aa81c7caa3, 0x3f77178b0c4cff47),
        (0x39, 0xbfb6572eb9621c15, 0xbfb6572eb9621c15),
        (0x3a, 0xbfb3ae3d9b17f0f5, 0xbf962f89ff4f2c31),
        (0x3b, 0xbfafac63a205f55d, 0x3fb2b923328c9a98),
    ];
    let shape = [3usize, 4, 5];
    let [n0, n1, n2] = shape;
    let count = n0 * n1 * n2;
    let axes = vec![1isize, 0, 2];
    let output_lines: Vec<usize> = vec![0, 2, 5, n0 * n1 - 1];
    let input_lines: Vec<usize> = vec![0, 1, n0, n0 * n2 - 1];
    let mut sparse = vec![c(0.0, 0.0); count];
    for (ordinal, &line) in input_lines.iter().enumerate() {
        let i0 = line % n0;
        let i2 = line / n0;
        for i1 in 0..n1 {
            let index = i0 + n0 * (i1 + n1 * i2);
            sparse[index] = c(
                i0 as f64 + 0.5 + ordinal as f64,
                i1 as f64 - 0.25 * i2 as f64,
            );
        }
    }
    let dense = ramp(count);
    let needed = FftnOptions::default()
        .axes(axes.clone())
        .lines(Some(FftLines::needed_output(output_lines)));
    let selected_needed = run_n(&dense, &shape, &needed, false);
    for &(index, re, im) in NEEDED {
        let value = selected_needed[index];
        assert_eq!(
            (value.re.to_bits(), value.im.to_bits()),
            (re, im),
            "needed_output element {index}"
        );
    }
    let nonzero = FftnOptions::default()
        .axes(axes)
        .lines(Some(FftLines::nonzero_input(input_lines)));
    let selected_nonzero = run_n(&sparse, &shape, &nonzero, true);
    for &(index, re, im) in NONZERO {
        let value = selected_nonzero[index];
        assert_eq!(
            (value.re.to_bits(), value.im.to_bits()),
            (re, im),
            "nonzero_input element {index}"
        );
    }
}

#[test]
fn cached_line_plan_is_keyed_by_shape_axes_dtype_and_lines() {
    let shape = [5usize, 6, 4];
    let [n0, n1, n2] = shape;
    let count = n0 * n1 * n2;
    let dense = ramp(count);
    let input_lines: Vec<usize> = vec![0, 1, n0, n0 * n2 - 1];
    let mut sparse = vec![c(0.0, 0.0); count];
    for (ordinal, &line) in input_lines.iter().enumerate() {
        let i0 = line % n0;
        let i2 = line / n0;
        for i1 in 0..n1 {
            let index = i0 + n0 * (i1 + n1 * i2);
            sparse[index] = c(
                i0 as f64 + 0.5 + ordinal as f64,
                i1 as f64 - 0.25 * i2 as f64,
            );
        }
    }
    let dense32: Vec<Complex32> = dense
        .iter()
        .map(|v| Complex32::new(v.re as f32, v.im as f32))
        .collect();
    let output_lines = vec![0, 2, 5, 11];
    let run64 =
        |executor: &mut FftExecutor, values: &[Complex64], options: &FftnOptions, inverse: bool| {
            let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), values.to_vec()).unwrap();
            let data = TensorWrite::from_tensor(&mut tensor);
            if inverse {
                executor
                    .ifftn_in_place(data, options, &mut CpuEngine::serial())
                    .unwrap();
            } else {
                executor
                    .fftn_in_place(data, options, &mut CpuEngine::serial())
                    .unwrap();
            }
            tensor.as_slice::<Complex64>().unwrap().to_vec()
        };
    let run32 = |executor: &mut FftExecutor, values: &[Complex32], options: &FftnOptions| {
        let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), values.to_vec()).unwrap();
        executor
            .fftn_in_place(
                TensorWrite::from_tensor(&mut tensor),
                options,
                &mut CpuEngine::serial(),
            )
            .unwrap();
        tensor.as_slice::<Complex32>().unwrap().to_vec()
    };
    let assert_bits = |actual: &[Complex64], expected: &[Complex64]| {
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (e.re.to_bits(), e.im.to_bits()),
                "element {index}"
            );
        }
    };
    let mut shared = FftExecutor::default();
    // Same shape and lines, different axes.
    let axes_a = FftnOptions::default()
        .axes(vec![1isize, 0, 2])
        .lines(Some(FftLines::needed_output(output_lines.clone())));
    let axes_b = FftnOptions::default()
        .axes(vec![2isize, 0, 1])
        .lines(Some(FftLines::needed_output(output_lines.clone())));
    let a = run64(&mut shared, &dense, &axes_a, false);
    let b = run64(&mut shared, &dense, &axes_b, false);
    assert_bits(
        &a,
        &run64(&mut FftExecutor::default(), &dense, &axes_a, false),
    );
    assert_bits(
        &b,
        &run64(&mut FftExecutor::default(), &dense, &axes_b, false),
    );
    // Same shape and axes, different line kind.
    let nonzero = FftnOptions::default()
        .axes(vec![1isize, 0, 2])
        .lines(Some(FftLines::nonzero_input(input_lines)));
    let n = run64(&mut shared, &sparse, &nonzero, true);
    assert_bits(
        &n,
        &run64(&mut FftExecutor::default(), &sparse, &nonzero, true),
    );
    // Same shape, axes and lines, different dtype.
    let c32 = run32(&mut shared, &dense32, &axes_a);
    let expected32 = run32(&mut FftExecutor::default(), &dense32, &axes_a);
    for (index, (a, e)) in c32.iter().zip(&expected32).enumerate() {
        assert_eq!(
            (a.re.to_bits(), a.im.to_bits()),
            (e.re.to_bits(), e.im.to_bits()),
            "c32 element {index}"
        );
    }
    // Different shape on the same executor.
    let shape_b = [4usize, 3, 5];
    let dense_b: Vec<Complex64> = ramp(shape_b.iter().product());
    let options_b = FftnOptions::default()
        .axes(vec![0isize, 1, 2])
        .lines(Some(FftLines::needed_output(vec![0, 2, 5])));
    let mut tensor = Tensor::from_vec_col_major(shape_b.to_vec(), dense_b.clone()).unwrap();
    shared
        .fftn_in_place(
            TensorWrite::from_tensor(&mut tensor),
            &options_b,
            &mut CpuEngine::serial(),
        )
        .unwrap();
    let actual_b = tensor.as_slice::<Complex64>().unwrap();
    let mut reference = Tensor::from_vec_col_major(shape_b.to_vec(), dense_b).unwrap();
    FftExecutor::default()
        .fftn_in_place(
            TensorWrite::from_tensor(&mut reference),
            &options_b,
            &mut CpuEngine::serial(),
        )
        .unwrap();
    assert_bits(actual_b, reference.as_slice::<Complex64>().unwrap());
}
