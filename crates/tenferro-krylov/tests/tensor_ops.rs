//! The `Vector` and `Basis` operations one by one, on the serial CPU engine: exact values where
//! the arithmetic is exact (dyadic inputs, one product or sum per element), and `TensorBasis`
//! against krylov's `VecBasis` over the same `TensorVec`s where the block operations sum in a
//! different order (tolerance `1e-13`, for entries of size ≤ 1 and sums of ≤ 12 · 5 terms).

mod common;

use common::{host, tensor, Lcg, TestScalar};
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_krylov::{
    linsolve, Basis, Context, Error, Gmres, MatRef, TensorBasis, TensorVec, VecBasis, Vector,
    Workspace,
};
use tenferro_tensor::{DType, Tensor};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn tv<S: TestScalar>(shape: &[usize], data: Vec<S>) -> TensorVec<S> {
    TensorVec::new(tensor(shape.to_vec(), data)).unwrap()
}

fn nan<S: TestScalar>() -> S {
    S::from_c(c(f64::NAN, f64::NAN))
}

/// `len` dyadic entries `k/1024`; complex entries have both parts set.
fn random<S: TestScalar>(g: &mut Lcg, len: usize) -> Vec<S> {
    (0..len)
        .map(|_| {
            let re = g.unit();
            let im = if <S as TestScalar>::COMPLEX {
                g.unit()
            } else {
                0.0
            };
            S::from_c(c(re, im))
        })
        .collect()
}

#[test]
fn new_checks_the_dtype_once() {
    let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0]).unwrap();
    let err = TensorVec::<f64>::new(x).unwrap_err();
    assert!(matches!(
        err,
        Error::DType {
            expected: DType::F64,
            actual: DType::F32
        }
    ));
    let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    assert!(TensorVec::<Complex64>::new(x).is_err());
}

fn axpby_zero_b_overwrites_nan<S: TestScalar>(x: Vec<S>, a: S, expected: Vec<S>) {
    let mut engine = CpuEngine::serial();
    let cx: &mut Context = &mut engine;
    let n = x.len();
    let x = tv(&[n], x);
    let mut y = tv(&[n], vec![nan::<S>(); n]);
    y.axpby(cx, a, &x, S::from_c(c(0.0, 0.0))).unwrap();
    // Exact: one product per element, no read of the NaN destination.
    assert_eq!(
        host(&y),
        expected.into_iter().map(|e| e.to_c()).collect::<Vec<_>>()
    );
}

#[test]
fn axpby_with_zero_b_overwrites_a_nan_destination_f64() {
    axpby_zero_b_overwrites_nan::<f64>(vec![2.0, -3.0, 0.5], 2.0, vec![4.0, -6.0, 1.0]);
}

#[test]
fn axpby_with_zero_b_overwrites_a_nan_destination_c64() {
    axpby_zero_b_overwrites_nan::<Complex64>(
        vec![c(2.0, 1.0), c(-3.0, 4.0)],
        c(0.0, 2.0),
        vec![c(-2.0, 4.0), c(-8.0, -6.0)],
    );
}

#[test]
fn axpby_inner_norm_copy_and_similar_have_exact_values() {
    let mut engine = CpuEngine::serial();
    let cx: &mut Context = &mut engine;
    let x = tv::<Complex64>(&[2], vec![c(1.0, 1.0), c(0.0, -2.0)]);
    let mut y = tv::<Complex64>(&[2], vec![c(2.0, 0.0), c(1.0, 1.0)]);

    // ⟨x, y⟩ = conj(1+i)·2 + conj(-2i)·(1+i) = (2 - 2i) + (2i - 2) = 0
    assert_eq!(x.inner(cx, &y).unwrap(), c(0.0, 0.0));
    // conjugate-linear in self: ⟨y, x⟩ = conj(⟨x, y⟩)
    let x2 = tv::<Complex64>(&[2], vec![c(1.0, 0.0), c(0.0, 1.0)]);
    assert_eq!(x2.inner(cx, &y).unwrap(), c(3.0, -1.0)); // 2 + (-i)(1+i) = 3 - i
    assert_eq!(y.inner(cx, &x2).unwrap(), c(3.0, 1.0));
    // ‖x‖² = 2 + 4
    assert_eq!(x.norm(cx).unwrap(), 6.0_f64.sqrt());

    // y ← (1+i)·x + 2·y
    y.axpby(cx, c(1.0, 1.0), &x, c(2.0, 0.0)).unwrap();
    assert_eq!(host(&y), vec![c(4.0, 2.0), c(4.0, 0.0)]); // (2i + 4, (2 - 2i) + (2 + 2i))

    let mut z = y.similar(cx).unwrap();
    assert_eq!(z.shape(), &[2]);
    assert_eq!(host(&z), vec![c(0.0, 0.0); 2]);
    z.copy_from(cx, &x).unwrap();
    assert_eq!(host(&z), host(&x));
    // `similar` is independent storage: changing z leaves y as it was.
    assert_eq!(host(&y), vec![c(4.0, 2.0), c(4.0, 0.0)]);
}

/// Pushes the same vectors into a `TensorBasis` and a `VecBasis`.
fn two_bases<S: TestScalar>(
    cx: &mut Context,
    shape: &[usize],
    vectors: &[(Vec<S>, S)],
    capacity: usize,
) -> (TensorBasis<S>, VecBasis<TensorVec<S>>) {
    let len: usize = shape.iter().product();
    let zero = tv(shape, vec![S::from_c(c(0.0, 0.0)); len]);
    let mut tb = TensorBasis::with_capacity(cx, &zero, capacity).unwrap();
    let mut vb = VecBasis::with_capacity(cx, &zero, capacity).unwrap();
    for (data, a) in vectors {
        let v = tv(shape, data.clone());
        tb.push(cx, &v, *a).unwrap();
        vb.push(cx, &v, *a).unwrap();
    }
    (tb, vb)
}

fn close(a: &[Complex64], b: &[Complex64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).norm() <= tol)
}

fn basis_matches_vec_basis<S: TestScalar>() {
    let mut engine = CpuEngine::serial();
    let cx: &mut Context = &mut engine;
    let mut g = Lcg::new(7);
    let shape = [3, 4]; // a rank-2 vector: the basis is [3, 4, capacity]
    let n = 12;
    // Five non-orthonormal vectors, pushed with scalings.
    let vectors: Vec<(Vec<S>, S)> = (0..5)
        .map(|k| {
            (
                random::<S>(&mut g, n),
                S::from_c(c(0.5 + k as f64 / 4.0, 0.0)),
            )
        })
        .collect();
    let (mut tb, mut vb) = two_bases(cx, &shape, &vectors, 6);
    assert_eq!((tb.len(), tb.capacity()), (5, 6));
    assert_eq!(tb.storage().shape(), &[3, 4, 6]);

    let x = tv(&shape, random::<S>(&mut g, n));
    let tol = 1e-13;

    // project
    let mut pt = vec![S::from_c(c(0.0, 0.0)); 5];
    let mut pv = pt.clone();
    tb.project(cx, &x, &mut pt).unwrap();
    vb.project(cx, &x, &mut pv).unwrap();
    let to_c = |v: &[S]| v.iter().map(|s| s.to_c()).collect::<Vec<_>>();
    assert!(close(&to_c(&pt), &to_c(&pv), tol), "{pt:?} vs {pv:?}");

    // inner_at, axpy_at
    for i in 0..5 {
        let a = tb.inner_at(cx, i, &x).unwrap();
        let b = vb.inner_at(cx, i, &x).unwrap();
        assert!((a.to_c() - b.to_c()).norm() <= tol);
        let mut yt = tv(&shape, random::<S>(&mut Lcg::new(100 + i as u64), n));
        let mut yv = tv(&shape, random::<S>(&mut Lcg::new(100 + i as u64), n));
        let s = S::from_c(c(-0.75, 0.25));
        tb.axpy_at(cx, i, s, &mut yt).unwrap();
        vb.axpy_at(cx, i, s, &mut yv).unwrap();
        assert!(close(&host(&yt), &host(&yv), tol));
    }

    // combine_into, b ≠ 0
    let coef = random::<S>(&mut g, 5);
    let (a, b) = (S::from_c(c(1.5, -0.5)), S::from_c(c(-2.0, 0.0)));
    let mut yt = tv(&shape, random::<S>(&mut Lcg::new(9), n));
    let mut yv = tv(&shape, random::<S>(&mut Lcg::new(9), n));
    tb.combine_into(cx, &coef, &mut yt, a, b).unwrap();
    vb.combine_into(cx, &coef, &mut yv, a, b).unwrap();
    assert!(close(&host(&yt), &host(&yv), tol));

    // combine_into, b = 0, into a NaN-filled destination: overwritten, not read.
    let zero = S::from_c(c(0.0, 0.0));
    let mut yt = tv(&shape, vec![nan::<S>(); n]);
    let mut yv = tv(&shape, vec![nan::<S>(); n]);
    tb.combine_into(cx, &coef, &mut yt, a, zero).unwrap();
    vb.combine_into(cx, &coef, &mut yv, a, zero).unwrap();
    assert!(host(&yt)
        .iter()
        .all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!(close(&host(&yt), &host(&yv), tol));

    // rotate by Q with orthonormal columns (a Givens rotation in the (1, 3) plane and a
    // permutation), keeping 4 of 5: the result is V·Q[:, ..4] for the non-orthonormal V.
    let (cs, sn) = (0.6, 0.8);
    let mut q = vec![S::from_c(c(0.0, 0.0)); 25];
    let mut set = |i: usize, j: usize, v: f64| q[i + 5 * j] = S::from_c(c(v, 0.0));
    set(1, 0, cs);
    set(3, 0, sn);
    set(1, 1, -sn);
    set(3, 1, cs);
    set(0, 2, 1.0);
    set(4, 3, 1.0);
    set(2, 4, 1.0);
    let before: Vec<Vec<Complex64>> = (0..5)
        .map(|i| {
            let mut e = vec![S::from_c(c(0.0, 0.0)); 5];
            e[i] = S::from_c(c(1.0, 0.0));
            let mut y = tv(&shape, vec![zero; n]);
            tb.combine_into(cx, &e, &mut y, S::from_c(c(1.0, 0.0)), zero)
                .unwrap();
            host(&y)
        })
        .collect();
    tb.rotate(cx, MatRef::new(&q, 5, 5), 4).unwrap();
    vb.rotate(cx, MatRef::new(&q, 5, 5), 4).unwrap();
    assert_eq!((tb.len(), vb.len()), (4, 4));
    for j in 0..4 {
        let expected: Vec<Complex64> = (0..n)
            .map(|e| (0..5).map(|i| before[i][e] * q[i + 5 * j].to_c()).sum())
            .collect();
        let mut e = vec![S::from_c(c(0.0, 0.0)); 4];
        e[j] = S::from_c(c(1.0, 0.0));
        let mut yt = tv(&shape, vec![zero; n]);
        let mut yv = tv(&shape, vec![zero; n]);
        tb.combine_into(cx, &e, &mut yt, S::from_c(c(1.0, 0.0)), zero)
            .unwrap();
        vb.combine_into(cx, &e, &mut yv, S::from_c(c(1.0, 0.0)), zero)
            .unwrap();
        assert!(close(&host(&yt), &expected, tol), "column {j}");
        assert!(close(&host(&yv), &expected, tol), "column {j} (VecBasis)");
    }

    // truncate, then an empty-basis combine_into: y ← b·y, and y ← 0 for b = 0 without reading y.
    tb.truncate(0);
    assert_eq!(tb.len(), 0);
    let mut y = tv(&shape, vec![S::from_c(c(1.0, -1.0)); n]);
    tb.combine_into(cx, &[], &mut y, a, S::from_c(c(2.0, 0.0)))
        .unwrap();
    assert_eq!(host(&y), vec![S::from_c(c(2.0, -2.0)).to_c(); n]);
    let mut y = tv(&shape, vec![nan::<S>(); n]);
    tb.combine_into(cx, &[], &mut y, a, zero).unwrap();
    assert_eq!(host(&y), vec![c(0.0, 0.0); n]);
}

#[test]
fn tensor_basis_matches_vec_basis_f64() {
    basis_matches_vec_basis::<f64>();
}

#[test]
fn tensor_basis_matches_vec_basis_c64() {
    basis_matches_vec_basis::<Complex64>();
}

#[test]
fn basis_contract_violations_are_errors() {
    let mut engine = CpuEngine::serial();
    let cx: &mut Context = &mut engine;
    let x = tv::<f64>(&[2], vec![1.0, 0.0]);
    let mut basis = TensorBasis::with_capacity(cx, &x, 1).unwrap();
    basis.push(cx, &x, 1.0).unwrap();
    assert!(matches!(basis.push(cx, &x, 1.0), Err(Error::Basis(_))));
    let wrong = tv::<f64>(&[3], vec![0.0; 3]);
    assert!(matches!(
        basis.inner_at(cx, 0, &wrong),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(basis.inner_at(cx, 1, &x), Err(Error::Basis(_))));
    let mut out = [0.0; 2];
    assert!(matches!(
        basis.project(cx, &x, &mut out),
        Err(Error::Basis(_))
    ));
    let q = [1.0, 0.0];
    assert!(matches!(
        basis.rotate(cx, MatRef::new(&q, 2, 1), 1),
        Err(Error::Basis(_))
    ));
}

#[test]
fn norm_does_not_overflow_or_underflow_the_squares() {
    let mut engine = CpuEngine::serial();
    let cx: &mut Context = &mut engine;
    for extreme in [5e-324, 1e308] {
        assert_eq!(tv::<f64>(&[1], vec![extreme]).norm(cx).unwrap(), extreme);
    }
    for scale in [1e200, 1e-200, 1e-300] {
        let x = tv::<f64>(&[1], vec![scale]);
        assert_eq!(x.norm(cx).unwrap(), scale);
        // rank 2: ‖(3, 4, 12, 0)·scale‖ = 13·scale (exact up to rounding)
        let y = tv::<f64>(&[2, 2], vec![3.0 * scale / 4.0, scale, 3.0 * scale, 0.0]);
        let expected = 13.0 * scale / 4.0;
        let got = y.norm(cx).unwrap();
        assert!(
            (got - expected).abs() <= 4.0 * f64::EPSILON * expected,
            "scale {scale:e}: {got:e} vs {expected:e}"
        );
        let z = tv::<Complex64>(&[2], vec![c(3.0 * scale, 4.0 * scale), c(0.0, 0.0)]);
        let got = z.norm(cx).unwrap();
        assert!((got - 5.0 * scale).abs() <= 4.0 * f64::EPSILON * 5.0 * scale);
    }
    assert_eq!(tv::<f64>(&[2], vec![0.0, 0.0]).norm(cx).unwrap(), 0.0);
    assert!(tv::<f64>(&[2], vec![f64::NAN, 1e-200])
        .norm(cx)
        .unwrap()
        .is_nan());
    assert_eq!(
        tv::<f64>(&[2], vec![f64::INFINITY, 1.0]).norm(cx).unwrap(),
        f64::INFINITY
    );
}

#[test]
fn gmres_identity_at_small_scale_converges_to_a_solution_within_the_tolerance() {
    let mut engine = CpuEngine::serial();
    let cx: &mut Context = &mut engine;
    let b = tv::<f64>(&[1], vec![1e-200]);
    let x0 = b.similar(cx).unwrap();
    let basis = VecBasis::with_capacity(cx, &b, 2).unwrap();
    let mut ws = Workspace::new(cx, basis, &b).unwrap();
    let mut identity =
        |cx: &mut Context, x: &TensorVec<f64>, y: &mut TensorVec<f64>| y.copy_from(cx, x);
    let tol = 1e-210;
    let (x, info) = linsolve(
        cx,
        &mut identity,
        &b,
        &x0,
        &Gmres::new(2, 3, tol),
        0.0,
        1.0,
        &mut ws,
    )
    .unwrap();
    assert_eq!(info.converged, 1);
    let xh = host(&x);
    // The actual residual b - x, not the reported one.
    let residual = (1e-200 - xh[0].re).abs();
    assert!(
        residual <= tol,
        "residual {residual:e} > {tol:e}, x = {:?}",
        xh
    );
    assert!(info.normres <= tol);
}
