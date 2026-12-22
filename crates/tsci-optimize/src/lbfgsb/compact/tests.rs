use super::*;
use crate::lbfgs::memory::Push;
use crate::lbfgs::H0;

#[test]
fn projected_full_newton_point_keeps_unclipped_coordinates() {
    // This valid one-pair compact Hessian is [[2, 1], [1, 3]]. With g=[1, 0.1],
    // the generalized Cauchy point is interior at x≈[-0.4529, -0.0453], while
    // the full Newton point is [-0.58, 0.16]. The first coordinate clips at -0.5;
    // SciPy's subsm keeps the second coordinate at its full Newton value because
    // the projected displacement remains a descent direction.
    let template = vec![0.0, 0.0];
    let mut memory = Memory::new(3, &template);
    let mut products = PairProducts::new(3);
    assert_eq!(
        memory.push(&vec![1.0, 0.0], &vec![2.0, 1.0], 2.0, 0.0, 5.0),
        Push::Stored
    );
    assert!(products.push(&memory, &mut ()));
    let compact = Compact::new(&memory, &products, 2, H0::ScaledGamma).unwrap();
    let bounds = Bounds::new(vec![(Some(-0.5), None), (None, None)]).unwrap();
    let x = vec![0.0, 0.0];
    let gradient = vec![1.0, 0.1];
    let (cauchy, free) = compact
        .generalized_cauchy(&x, &gradient, &bounds, &mut ())
        .unwrap();
    assert!(free.iter().all(|is_free| *is_free));
    let point = compact
        .subspace(&x, &gradient, &cauchy, &free, &bounds, &mut ())
        .unwrap();
    assert!((cauchy[0] + 0.4529147982).abs() < 1e-9);
    assert!((point[0] + 0.5).abs() < 1e-12);
    assert!((point[1] - 0.16).abs() < 1e-12);
}

#[test]
fn fixed_identity_compact_hessian_matches_the_dense_bfgs_secant_update() {
    let template = vec![0.0, 0.0];
    let mut memory = Memory::new(2, &template);
    let mut products = PairProducts::new(2);
    let s = vec![1.0, 0.0];
    let y = vec![2.0, 1.0];
    assert_eq!(memory.push(&s, &y, 2.0, 0.0, 5.0), Push::Stored);
    assert!(products.push(&memory, &mut ()));
    assert_eq!(memory.gamma(), 0.4);

    // For B₀=I, B₁ = B₀ - (B₀s)(B₀s)ᵀ/(sᵀB₀s) + yyᵀ/(yᵀs)
    // is exactly [[2, 1], [1, 1.5]]. This pins θ=1 for FixedIdentity.
    let compact = Compact::new(&memory, &products, 2, H0::FixedIdentity).unwrap();
    assert_eq!(compact.theta, 1.0);
    assert_eq!(compact.apply(&[1.0, 0.0]).unwrap(), vec![2.0, 1.0]);
    assert_eq!(compact.apply(&[0.0, 1.0]).unwrap(), vec![1.0, 1.5]);
}

#[test]
fn generalized_cauchy_rejects_non_finite_derivative_after_last_breakpoint() {
    let template = vec![0.0];
    let memory = Memory::new(1, &template);
    let products = PairProducts::new(1);
    let compact = Compact::new(&memory, &products, 1, H0::ScaledGamma).unwrap();
    let bounds = Bounds::new(vec![(Some(0.0), None)]).unwrap();

    // Saturation keeps the initial derivative and curvature finite. At the
    // finite breakpoint, their coordinate updates overflow and produce NaNs.
    // Without a guard after the update, the final fallback accepts that time.
    assert!(compact
        .generalized_cauchy(
            &SaturatingVector(vec![1.0]),
            &SaturatingVector(vec![1.0e200]),
            &bounds,
            &mut (),
        )
        .is_none());
}

#[derive(Clone, Debug)]
struct SaturatingVector(Vec<f64>);

impl AsRef<[f64]> for SaturatingVector {
    fn as_ref(&self) -> &[f64] {
        &self.0
    }
}

impl AsMut<[f64]> for SaturatingVector {
    fn as_mut(&mut self) -> &mut [f64] {
        &mut self.0
    }
}

impl Vector for SaturatingVector {
    type Ctx = ();

    fn axpy(&mut self, _ctx: &mut (), a: f64, x: &Self) {
        for (y, x) in self.0.iter_mut().zip(&x.0) {
            *y += a * x;
        }
    }

    fn scale(&mut self, _ctx: &mut (), a: f64) {
        for y in &mut self.0 {
            *y *= a;
        }
    }

    fn dot(&self, _ctx: &mut (), x: &Self) -> f64 {
        self.0
            .iter()
            .zip(&x.0)
            .fold(0.0, |sum, (a, b)| match sum + a * b {
                value if value.is_infinite() => value.signum() * f64::MAX,
                value => value,
            })
    }

    fn norm(&self, ctx: &mut ()) -> f64 {
        self.norm_inf(ctx)
    }

    fn norm_inf(&self, _ctx: &mut ()) -> f64 {
        self.0
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()))
    }

    fn norm_l1(&self, _ctx: &mut ()) -> f64 {
        self.0.iter().map(|value| value.abs()).sum()
    }

    fn dim(&self) -> usize {
        self.0.len()
    }
}

#[derive(Clone, Debug)]
struct CountingVector(Vec<f64>);

impl AsRef<[f64]> for CountingVector {
    fn as_ref(&self) -> &[f64] {
        &self.0
    }
}

impl AsMut<[f64]> for CountingVector {
    fn as_mut(&mut self) -> &mut [f64] {
        &mut self.0
    }
}

impl Vector for CountingVector {
    type Ctx = usize;

    fn axpy(&mut self, _ctx: &mut usize, a: f64, x: &Self) {
        for (y, x) in self.0.iter_mut().zip(&x.0) {
            *y += a * x;
        }
    }

    fn scale(&mut self, _ctx: &mut usize, a: f64) {
        for y in &mut self.0 {
            *y *= a;
        }
    }

    fn dot(&self, ctx: &mut usize, x: &Self) -> f64 {
        *ctx += 1;
        self.0.iter().zip(&x.0).map(|(a, b)| a * b).sum()
    }

    fn norm(&self, _ctx: &mut usize) -> f64 {
        self.0.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn norm_inf(&self, _ctx: &mut usize) -> f64 {
        self.0.iter().fold(0.0, |largest, x| largest.max(x.abs()))
    }

    fn norm_l1(&self, _ctx: &mut usize) -> f64 {
        self.0.iter().map(|x| x.abs()).sum()
    }

    fn dim(&self) -> usize {
        self.0.len()
    }
}

fn scalar_dot(a: &CountingVector, b: &CountingVector) -> f64 {
    a.0.iter().zip(&b.0).map(|(x, y)| x * y).sum()
}

fn assert_products_match_memory(memory: &Memory<CountingVector>, products: &PairProducts) {
    assert_eq!(products.len(), memory.len());
    for i in 0..memory.len() {
        let (s_i, _) = memory.pair(i).unwrap();
        for j in 0..memory.len() {
            let (s_j, y_j) = memory.pair(j).unwrap();
            assert_eq!(products.ss(i, j), scalar_dot(s_i, s_j), "SᵀS[{i},{j}]");
            if i >= j {
                assert_eq!(products.sy(i, j), scalar_dot(s_i, y_j), "SᵀY[{i},{j}]");
            }
        }
    }
}

#[test]
fn pair_products_grow_incrementally_and_track_skips_eviction_and_reset() {
    let large_history = PairProducts::new(1024);
    assert_eq!(large_history.stride, 0, "large m starts unallocated");
    assert!(large_history.sy.is_empty() && large_history.ss.is_empty());

    let template = CountingVector(vec![0.0, 0.0]);
    let mut memory = Memory::new(3, &template);
    let mut products = PairProducts::new(3);
    let mut dot_calls = 0;
    assert_eq!(
        products.stride, 0,
        "no rows are allocated before the first stored pair"
    );

    for k in 1..=4 {
        let s = CountingVector(vec![k as f64, 1.0]);
        let y = CountingVector(vec![k as f64 + 1.0, 2.0]);
        assert_eq!(memory.push(&s, &y, 1.0, 0.0, 1.0), Push::Stored);
        assert!(products.push(&memory, &mut dot_calls));
        let old_count = memory.len() - 1;
        assert_eq!(dot_calls, 2 * old_count + 2, "pair {k} update dot count");
        dot_calls = 0;
        assert!(products.stride <= 3);
        assert_products_match_memory(&memory, &products);
    }

    let unchanged = products.clone();
    assert_eq!(
        memory.push(
            &CountingVector(vec![9.0, 1.0]),
            &CountingVector(vec![10.0, 2.0]),
            0.0,
            0.0,
            1.0,
        ),
        Push::Skipped
    );
    assert_eq!(products.sy, unchanged.sy);
    assert_eq!(products.ss, unchanged.ss);
    assert_eq!(products.head, unchanged.head);
    assert_eq!(products.len(), memory.len());

    memory.clear();
    products.clear();
    assert_eq!(products.len(), 0);
    let s = CountingVector(vec![7.0, 1.0]);
    let y = CountingVector(vec![8.0, 2.0]);
    assert_eq!(memory.push(&s, &y, 1.0, 0.0, 1.0), Push::Stored);
    assert!(products.push(&memory, &mut dot_calls));
    assert_products_match_memory(&memory, &products);
}
