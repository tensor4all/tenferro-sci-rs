//! `eigsolve` (Lanczos) and `linsolve` (CG, GMRES) on tenferro tensors, against dense ground
//! truth (`numpy.linalg.eigh`, `scipy.linalg.solve`) and SciPy's `eigsh`, `cg` and `gmres` on the
//! same problems. The problems are rebuilt bit for bit from `scripts/gen_krylov_reference.py`'s
//! generator; the reference values are in `tests/data/` (SciPy 1.16.3, NumPy 2.3.5).
//!
//! Every case runs twice, with `TensorBasis` and with krylov's `VecBasis` over `TensorVec`.
//!
//! Tolerances (`‖A‖` is the largest |eigenvalue|, `eps` = `f64::EPSILON`):
//!
//! * eigenvalue `θ` vs the dense `λ`: `|θ - λ| ≤ ‖r‖ + 1e3·eps·‖A‖`, where `‖r‖ = ‖Av - θv‖` is
//!   recomputed here. For a Hermitian `A` and unit `v` some eigenvalue lies within `‖r‖` of `θ`
//!   (Parlett, *The Symmetric Eigenvalue Problem*, Thm 4.5.1); `1e3·eps·‖A‖` covers the
//!   rounding of the recomputation (`n = 40`).
//! * eigenvector vs the dense one, up to phase: `sin∠ ≤ ‖r‖/(gap - ‖r‖) + 1e-12` (Davis–Kahan,
//!   Parlett Thm 11.7.1), `gap` the distance from `λ` to the rest of the spectrum.
//! * eigenvalue vs SciPy's `eigsh` (`tol = 0`): `1e-9` absolute (eigenvalues are at most ~21).
//! * solution `x` vs the dense or SciPy solution `x*`: `‖x - x*‖ ≤ 1e-9·‖x*‖`; the systems have
//!   condition numbers below ~50 and are solved to an absolute residual of `1e-11`.
//! * recomputed residual `‖b - a₀x - a₁Ax‖ ≤ tol + 1e3·eps·(‖b‖ + ‖a₀ + a₁A‖·‖x‖)`.
//! * `TensorBasis` vs `VecBasis`: eigenvalues within `1e-10`, solutions within `1e-9·‖x‖`.

mod common;

use common::{
    cases, dense_map, diff_norm, host, matrix, norm, tensor, tvec, vdot, vector, Case, TestScalar,
    Values,
};
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_krylov::{
    eigsolve, linsolve, Basis, Cg, Context, Gmres, Lanczos, TensorBasis, TensorVec, VecBasis,
    Vector, Which, Workspace,
};
use tenferro_tensor::Tensor;

const EPS: f64 = f64::EPSILON;

fn which(w: &str) -> Which {
    match w {
        "LM" => Which::LargestMagnitude,
        "LA" => Which::LargestReal,
        "SA" => Which::SmallestReal,
        other => panic!("unsupported which {other}"),
    }
}

/// `‖A·v - θ·v‖` and `v` on the host, computed with tenferro.
fn residual<S: TestScalar>(cx: &mut Context, a: &Tensor, v: &TensorVec<S>, theta: f64) -> f64 {
    let mut av = v.similar(cx).unwrap();
    dense_map::<S>(a)(cx, v, &mut av).unwrap();
    av.axpby(
        cx,
        S::from_c(Complex64::new(-theta, 0.0)),
        v,
        S::from_c(Complex64::new(1.0, 0.0)),
    )
    .unwrap();
    av.norm(cx).unwrap()
}

struct EigenRun<S> {
    values: Vec<f64>,
    vectors: Vec<TensorVec<S>>,
    converged: usize,
    numops: usize,
}

fn run_eigen<S: TestScalar, B: Basis<TensorVec<S>>>(
    cx: &mut Context,
    c: &Case,
    a: &Tensor,
    x0: &TensorVec<S>,
    basis: B,
) -> EigenRun<S> {
    let mut ws = Workspace::new(cx, basis, x0).unwrap();
    let alg = Lanczos::new(c.krylovdim, c.maxiter, c.tol);
    let mut op = dense_map::<S>(a);
    let (values, vectors, info) =
        eigsolve(cx, &mut op, x0, c.howmany, which(&c.which), &alg, &mut ws).unwrap();
    EigenRun {
        values,
        vectors,
        converged: info.converged,
        numops: info.numops,
    }
}

fn check_eigen<S: TestScalar>(cx: &mut Context, c: &Case, ref_: &Values) {
    let a = tensor(vec![c.n, c.n], matrix::<S>(&c.generator, c.n, c.seed_a));
    let x0 = tvec(vector::<S>(c.n, c.seed_b));
    let tb = TensorBasis::with_capacity(cx, &x0, c.krylovdim).unwrap();
    let with_tensor = run_eigen(cx, c, &a, &x0, tb);
    let vb = VecBasis::with_capacity(cx, &x0, c.krylovdim).unwrap();
    let with_vec = run_eigen(cx, c, &a, &x0, vb);
    println!(
        "{}: converged {} / {} (numops {}; VecBasis converged {}, numops {})",
        c.case,
        with_tensor.converged,
        c.howmany,
        with_tensor.numops,
        with_vec.converged,
        with_vec.numops
    );

    if c.case.ends_with("_noconv") {
        assert!(c.scipy_outcome.starts_with("ArpackNoConvergence"), "{c:?}");
        assert!(
            with_tensor.converged < c.howmany,
            "{}: expected no convergence",
            c.case
        );
        assert!(
            with_vec.converged < c.howmany,
            "{}: expected no convergence",
            c.case
        );
        return;
    }
    assert_eq!(c.scipy_outcome, "converged");
    assert!(with_tensor.converged >= c.howmany, "{}", c.case);
    assert!(with_vec.converged >= c.howmany, "{}", c.case);

    // The `howmany` values selected by `which`, in ascending order, with their vectors.
    let mut pairs: Vec<(f64, &TensorVec<S>)> = with_tensor.values[..c.howmany]
        .iter()
        .copied()
        .zip(&with_tensor.vectors[..c.howmany])
        .collect();
    pairs.sort_by(|p, q| p.0.total_cmp(&q.0));
    let mut vec_values = with_vec.values[..c.howmany].to_vec();
    vec_values.sort_by(f64::total_cmp);

    let dense = ref_.get(&c.case, "dense_eigenvalue");
    let gaps = ref_.get(&c.case, "dense_gap");
    let scipy = ref_.get(&c.case, "scipy_eigenvalue");
    let anorm = 21.5; // max |eigenvalue| of the sym/herm generators, checked below
    for (k, &(theta, v)) in pairs.iter().enumerate() {
        let lambda = dense[k].re;
        assert!(lambda.abs() <= anorm);
        let r = residual(cx, &a, v, theta);
        let bound = r + 1e3 * EPS * anorm;
        assert!(
            (theta - lambda).abs() <= bound,
            "{} #{k}: θ {theta} λ {lambda} |Δ| {:.3e} > {bound:.3e}",
            c.case,
            (theta - lambda).abs()
        );
        let u = ref_.get(&c.case, &format!("dense_eigenvector_{k}"));
        let w = host(v);
        // sin∠(u, w) as the norm of w's component orthogonal to u (not √(1 - cos²), which
        // cannot resolve angles below √eps).
        let proj = vdot(u, &w) / vdot(u, u);
        let orth: Vec<Complex64> = w.iter().zip(u).map(|(wi, ui)| wi - proj * ui).collect();
        let sin = norm(&orth) / norm(&w);
        let gap = gaps[k].re;
        let sin_bound = r / (gap - r) + 1e-12;
        assert!(
            sin <= sin_bound,
            "{} #{k}: sin∠ {sin:.3e} > {sin_bound:.3e} (‖r‖ {r:.3e}, gap {gap})",
            c.case
        );
        assert!(
            (theta - scipy[k].re).abs() <= 1e-9,
            "{} #{k}: θ {theta} vs eigsh {}",
            c.case,
            scipy[k].re
        );
        assert!(
            (theta - vec_values[k]).abs() <= 1e-10,
            "{} #{k}: TensorBasis {theta} vs VecBasis {}",
            c.case,
            vec_values[k]
        );
    }
}

struct SolveRun<S> {
    x: TensorVec<S>,
    converged: usize,
    normres: f64,
}

fn run_solve<S: TestScalar, B: Basis<TensorVec<S>>>(
    cx: &mut Context,
    c: &Case,
    a: &Tensor,
    b: &TensorVec<S>,
    basis: B,
) -> SolveRun<S> {
    let x0 = b.similar(cx).unwrap();
    let mut ws = Workspace::new(cx, basis, b).unwrap();
    let mut op = dense_map::<S>(a);
    let (a0, a1) = (S::from_c(c.a0), S::from_c(c.a1));
    let (x, info) = match c.kind.as_str() {
        "cg" => linsolve(
            cx,
            &mut op,
            b,
            &x0,
            &Cg::new(c.maxiter, c.tol),
            a0,
            a1,
            &mut ws,
        ),
        "gmres" => linsolve(
            cx,
            &mut op,
            b,
            &x0,
            &Gmres::new(c.krylovdim, c.maxiter, c.tol),
            a0,
            a1,
            &mut ws,
        ),
        other => panic!("unknown solver {other}"),
    }
    .unwrap();
    SolveRun {
        x,
        converged: info.converged,
        normres: info.normres,
    }
}

fn check_solve<S: TestScalar>(cx: &mut Context, c: &Case, ref_: &Values) {
    if !<S as TestScalar>::COMPLEX {
        assert_eq!(c.a0.im, 0.0);
    }
    let a_host = matrix::<S>(&c.generator, c.n, c.seed_a);
    let a = tensor(vec![c.n, c.n], a_host.clone());
    let b = tvec(vector::<S>(c.n, c.seed_b));
    let cap = c.krylovdim.max(1);
    let tb = TensorBasis::with_capacity(cx, &b, cap).unwrap();
    let with_tensor = run_solve(cx, c, &a, &b, tb);
    let vb = VecBasis::with_capacity(cx, &b, cap).unwrap();
    let with_vec = run_solve(cx, c, &a, &b, vb);
    println!(
        "{}: converged {} normres {:.3e} (VecBasis converged {} normres {:.3e})",
        c.case, with_tensor.converged, with_tensor.normres, with_vec.converged, with_vec.normres
    );

    let x = host(&with_tensor.x);
    let xv = host(&with_vec.x);
    let scipy = ref_.get(&c.case, "scipy_solution");

    // Recomputed residual b - a0 x - a1 A x, here on the host.
    let bh = host(&b);
    let mut res = bh.clone();
    let mut mnorm2 = 0.0;
    for j in 0..c.n {
        for i in 0..c.n {
            let mut m = c.a1 * a_host[i + j * c.n].to_c();
            if i == j {
                m += c.a0;
            }
            mnorm2 += m.norm_sqr();
            res[i] -= m * x[j];
        }
    }
    let rnorm = norm(&res);
    let rbound = c.tol + 1e3 * EPS * (norm(&bh) + mnorm2.sqrt() * norm(&x));

    if c.case.ends_with("_noconv") {
        assert!(c.scipy_outcome.starts_with("info:"), "{c:?}");
        assert_eq!(with_tensor.converged, 0, "{}", c.case);
        assert_eq!(with_vec.converged, 0, "{}", c.case);
        assert!(with_tensor.normres > c.tol, "{}", c.case);
        assert!(rnorm > c.tol, "{}", c.case);
        // The same iterations as SciPy: the CG iterate after `maxiter` steps, or the GMRES
        // minimizer over the one Krylov space.
        let d = diff_norm(&x, scipy);
        assert!(
            d <= 1e-9 * norm(scipy),
            "{}: ‖x - x_scipy‖ {d:.3e} > 1e-9 × {:.3e}",
            c.case,
            norm(scipy)
        );
        return;
    }
    assert_eq!(c.scipy_outcome, "converged");
    assert_eq!(with_tensor.converged, 1, "{}", c.case);
    assert_eq!(with_vec.converged, 1, "{}", c.case);
    assert!(
        rnorm <= rbound,
        "{}: recomputed ‖r‖ {rnorm:.3e} > {rbound:.3e}",
        c.case
    );
    let dense = ref_.get(&c.case, "dense_solution");
    for (name, reference) in [("dense", dense), ("scipy", scipy)] {
        let d = diff_norm(&x, reference);
        assert!(
            d <= 1e-9 * norm(reference),
            "{}: ‖x - x_{name}‖ {d:.3e} > 1e-9 × {:.3e}",
            c.case,
            norm(reference)
        );
    }
    let d = diff_norm(&x, &xv);
    assert!(
        d <= 1e-9 * norm(&x),
        "{}: TensorBasis vs VecBasis ‖Δx‖ {d:.3e}",
        c.case
    );
}

fn run_all(cx: &mut Context) {
    let ref_ = Values::load();
    let all = cases();
    assert_eq!(all.len(), 17);
    for c in &all {
        match (c.kind.as_str(), c.dtype.as_str()) {
            ("eigsh", "f64") => check_eigen::<f64>(cx, c, &ref_),
            ("eigsh", "c64") => check_eigen::<Complex64>(cx, c, &ref_),
            (_, "f64") => check_solve::<f64>(cx, c, &ref_),
            (_, "c64") => check_solve::<Complex64>(cx, c, &ref_),
            other => panic!("unknown case kind {other:?}"),
        }
    }
}

#[test]
fn scipy_reference_cases_on_the_serial_cpu_engine() {
    let mut engine = CpuEngine::serial();
    run_all(&mut engine);
}

#[test]
fn scipy_reference_cases_on_a_two_thread_cpu_engine() {
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut engine = CpuEngine::new(pool);
    run_all(&mut engine);
}
