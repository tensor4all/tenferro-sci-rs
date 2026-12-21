use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{
    fftfreq, fftfreq_with, rfftfreq, rfftfreq_with, FftNorm, FftOps, FftOptions, ShiftOptions,
};
use tenferro_tensor::{DType, Tensor};

type Case = (usize, FftNorm, &'static [f64], &'static [(f64, f64)]);
include!("data/fft_extension.inc");

#[test]
fn hermitian_numpy_reference() {
    let mut engine = CpuEngine::serial();
    let z = [
        (1., 0.),
        (2., 3.),
        (4., -1.),
        (2., 0.),
        (1., -2.),
        (0., -1.),
    ];
    let r = [1., 2., 4., 2., 1., -1.];
    let x =
        Tensor::from_vec_col_major([3, 2], z.map(|(a, b)| Complex64::new(a, b)).to_vec()).unwrap();
    let xf = Tensor::from_vec_col_major(
        [3, 2],
        z.map(|(a, b)| Complex32::new(a as f32, b as f32)).to_vec(),
    )
    .unwrap();
    let y = Tensor::from_vec_col_major([3, 2], r.to_vec()).unwrap();
    let yf = Tensor::from_vec_col_major([3, 2], r.map(|v| v as f32).to_vec()).unwrap();
    for &(n, norm, h, ih) in CASES {
        let o = FftOptions::default().axis(0).n(Some(n)).norm(norm);
        let a = x.hfft_with(&o, &mut engine).unwrap();
        let af = xf.hfft_with(&o, &mut engine).unwrap();
        let b = y.ihfft_with(&o, &mut engine).unwrap();
        let bf = yf.ihfft_with(&o, &mut engine).unwrap();
        assert_eq!(a.shape(), &[n, 2]);
        assert_eq!(af.shape(), a.shape());
        assert_eq!(b.shape(), &[n / 2 + 1, 2]);
        assert_eq!(bf.shape(), b.shape());
        for ((&a, &af), &h) in a
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .zip(af.as_slice::<f32>().unwrap())
            .zip(h)
        {
            assert!((a - h).abs() < 2e-14, "hfft n={n} {norm:?}: {a} vs {h}");
            assert!((f64::from(af) - h).abs() < 3e-6);
        }
        for ((&b, &bf), &(re, im)) in b
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .zip(bf.as_slice::<Complex32>().unwrap())
            .zip(ih)
        {
            let expected = Complex64::new(re, im);
            assert!(
                (b - expected).norm() < 2e-14,
                "ihfft n={n} {norm:?}: {b} vs {expected}"
            );
            assert!((Complex64::new(bf.re.into(), bf.im.into()) - expected).norm() < 3e-6);
        }
    }
    let delta =
        Tensor::from_vec_col_major([3], vec![Complex64::new(1., 0.), 0.0.into(), 0.0.into()])
            .unwrap();
    assert_eq!(
        delta.hfft(&mut engine).unwrap().as_slice::<f64>().unwrap(),
        &[1.; 4]
    );
}

#[test]
fn grids_and_shifts_numpy_reference() {
    let mut e = CpuEngine::serial();
    assert_eq!(
        fftfreq(4, &mut e).unwrap().as_slice::<f64>().unwrap(),
        &[0., 0.25, -0.5, -0.25]
    );
    assert_eq!(
        rfftfreq(4, &mut e).unwrap().as_slice::<f64>().unwrap(),
        &[0., 0.25, 0.5]
    );
    assert_eq!(
        fftfreq_with(5, 2., DType::F32, &mut e)
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        &[0., 0.1, 0.2, -0.2, -0.1]
    );
    assert_eq!(
        rfftfreq_with(5, 2., DType::F32, &mut e)
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        &[0., 0.1, 0.2]
    );
    assert!(fftfreq(0, &mut e).is_err());
    assert!(rfftfreq_with(4, 0., DType::F64, &mut e).is_err());
    assert!(fftfreq_with(4, 1., DType::C64, &mut e).is_err());
    let x = Tensor::from_vec_col_major([5], vec![0_i32, 1, 2, 3, 4]).unwrap();
    assert_eq!(
        x.fftshift(&mut e).unwrap().as_slice::<i32>().unwrap(),
        &[3, 4, 0, 1, 2]
    );
    assert_eq!(
        x.ifftshift(&mut e).unwrap().as_slice::<i32>().unwrap(),
        &[2, 3, 4, 0, 1]
    );
    let x = Tensor::from_vec_col_major([2, 3, 1], (0..6_i32).collect()).unwrap();
    let o = ShiftOptions {
        axes: Some(vec![0, -2, -1]),
    };
    assert_eq!(
        x.fftshift_with(&o, &mut e)
            .unwrap()
            .as_slice::<i32>()
            .unwrap(),
        &[5, 4, 1, 0, 3, 2]
    );
    assert_eq!(
        x.ifftshift_with(&o, &mut e)
            .unwrap()
            .as_slice::<i32>()
            .unwrap(),
        &[3, 2, 5, 4, 1, 0]
    );
    let empty = Tensor::from_vec_col_major([0, 3], Vec::<f32>::new()).unwrap();
    assert_eq!(empty.fftshift(&mut e).unwrap().shape(), &[0, 3]);
}
