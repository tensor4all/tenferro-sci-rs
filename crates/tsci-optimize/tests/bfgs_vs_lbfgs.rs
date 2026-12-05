//! BFGS and L-BFGS agree on the direction when they hold the same pairs and the same fixed `H₀ = I`.
//!
//! The design sketch's "with memory at least the number of iterations, both take the same path" is false for SciPy
//! (decision 4 on #40): SciPy's BFGS and L-BFGS-B differ in `H₀` (the identity vs `γ = sᵀy/yᵀy`), in the first trial
//! step (`min(1, 1.01·2Δf/φ')` vs `1/‖d‖` once, then 1) and in the line search (c₁ = 1e-4, xtol = 1e-14 vs 1e-3, 0.1), so
//! two full runs do not coincide and nothing here claims they do. What is true, and exact in exact arithmetic, is that
//! the L-BFGS two-loop recursion with `m ≥ k` stored pairs and a fixed `H₀ = I` is the product form of the BFGS update
//! applied `k` times to `I` (unrolling the update): the same `(s_j, y_j)` give the same `−H g`.
//!
//! Test: run L-BFGS with `H0::FixedIdentity` and `m` larger than the run; at every iteration `k ≥ 1` its first trial point
//! of the next line search is `x_k + d_k` (the initial step is 1 for `iter > 0`), so `d_k = trial − x_k` is the direction
//! its two-loop recursion computed. Build the dense `H_k` with [`tsci_optimize::bfgs::inverse_update`] from the pairs of that
//! same run (`s_j = x_{j+1} − x_j`, `y_j = g_{j+1} − g_j`) and compare `d_k` with `−H_k g_k`.
//!
//! **The bound grows with the number of accumulated updates `k`** (a fixed per-component bound was a test-design defect: two
//! equally valid roundings of the same update, one K = 2 matmul for the cross terms or three K = 1 rank-1 matmuls, differ by more
//! than a constant times ε·scale after ten updates, and platform kernels move it again). Derivation, never fitted: with
//! `ρⱼ = 1/(yⱼᵀsⱼ)`, `κⱼ = |yⱼ|ᵀ|sⱼ| / |yⱼᵀsⱼ|`, `κ̂ = maxⱼ κⱼ`, and the magnitude recursion `H̄₀ = I`,
//! `H̄ⱼ = (I + |ρⱼ||sⱼ||yⱼ|ᵀ) H̄ⱼ₋₁ (I + |ρⱼ||yⱼ||sⱼ|ᵀ) + |ρⱼ||sⱼ||sⱼ|ᵀ` (the terms of the product form before any cancellation,
//! as the data README's `S`), one update (dense) or one pair stage (the two-loop has a backward and a forward loop: two stages
//! per pair) adds at most `(2κ̂ + 4) γ_{n+6}` times its magnitude sum, and the later stages carry it on by at most `H̄`. Hence for
//! the direction `d = −H g`, each side deviates from the exact `−H_k g_k` of the same pairs by at most
//!
//!     B_k = (2k + 2) (2κ̂ + 4) γ_{n+6} (H̄_k |g_k|)ᵢ          (γ_m = m ε / (1 − m ε))
//!
//! (the `+2` is the final product with `g` and the `n`-term sums), and `d_two-loop` is compared with `d_dense` within `2 B_k` plus
//! the rounding of `trial − x_k`, `2 ε (|x_k| + |d|)`. The pairs are the pairs of the run as the test forms them, so the
//! comparison is exact in exact arithmetic. Because `H̄` is a magnitude recursion the bound is loose by a large factor on
//! well-conditioned runs; a dropped term of the update changes the direction by `O(1)`, which the bound still catches. The
//! observed maximum ratio `|diff| / (2 B_k + …)` is printed.
//!
//! Status in the red stage: L-BFGS is real, `inverse_update` is a stub that leaves `H` unchanged, so the comparison
//! fails until the BFGS update is implemented.

mod bfgs_common;

use bfgs_common::*;
use tsci_optimize::bfgs::{inverse_update, InverseHessian};
use tsci_optimize::lbfgs::{LbfgsConfig, LbfgsState, Step, H0};

/// `(x_k, g_k, d_k)` for every iteration `k ≥ 1` of an L-BFGS run with unbounded memory, `H₀ = I`.
fn lbfgs_run(problem: &str, x0: &[f64], iters: usize) -> Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let cfg =
        LbfgsConfig::new(1000, 0.0, 0.0, 10_000, 10_000, 20, H0::FixedIdentity).expect("valid");
    let obj = objective(problem);
    let mut state = LbfgsState::new(&cfg, &mut (), x0.to_vec());
    let mut out = Vec::new();
    let mut last_iter = usize::MAX;
    let mut evals = 0;
    while let Step::Evaluate { x } = state.ask() {
        let x = x.clone();
        evals += 1;
        assert!(evals < 10_000, "the run does not terminate");
        // the point asked right after an acceptance (iteration k ≥ 1) is x_k + d_k
        if state.iterations() >= 1 && state.iterations() != last_iter {
            last_iter = state.iterations();
            let d: Vec<f64> = x.iter().zip(state.x()).map(|(t, xk)| t - xk).collect();
            out.push((state.x().clone(), state.grad().clone(), d));
            assert_eq!(
                state.restarts(),
                0,
                "a restart empties the memory: the comparison is for pure runs"
            );
            assert_eq!(
                state.stored_pairs(),
                state.iterations(),
                "a skipped update changes the pair history"
            );
            if out.len() >= iters {
                break;
            }
        }
        let (f, g) = obj(&x);
        state.tell(&cfg, &mut (), f, &g);
    }
    out
}

fn check(problem: &str, x0: &[f64], iters: usize) {
    let n = x0.len();
    let run = lbfgs_run(problem, x0, iters);
    assert!(run.len() >= 3, "{problem}: only {} iterations", run.len());
    // L-BFGS's own iterates: x_0 = x0 is not recorded (k ≥ 1 only), so rebuild the pairs from consecutive records,
    // starting with the pair (x_1 − x_0, g_1 − g_0)
    let (f0, g0) = objective(problem)(x0);
    let _ = f0;
    let mut xs = vec![x0.to_vec()];
    let mut gs = vec![g0];
    for (x, g, _) in &run {
        xs.push(x.clone());
        gs.push(g.clone());
    }
    let mut h = InverseHessian::identity(n);
    let mut hbar = vec![vec![0.0; n]; n]; // H̄_k, the magnitude recursion
    for (i, row) in hbar.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut kappa_hat = 0.0_f64;
    let mut worst = 0.0_f64;
    for (idx, (x, g, d)) in run.iter().enumerate() {
        let k = idx + 1; // iteration number: k pairs are stored
        let s: Vec<f64> = xs[k].iter().zip(&xs[k - 1]).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gs[k].iter().zip(&gs[k - 1]).map(|(a, b)| a - b).collect();
        inverse_update(&mut h, &s, &y).unwrap_or_else(|e| panic!("{problem} pair {k}: {e}"));
        // magnitude recursion and the pair's conditioning
        let rho = (1.0 / dot(&s, &y)).abs();
        let (abs_s, abs_y): (Vec<f64>, Vec<f64>) = (
            s.iter().map(|t| t.abs()).collect(),
            y.iter().map(|t| t.abs()).collect(),
        );
        kappa_hat = kappa_hat.max(dot(&abs_y, &abs_s) * rho);
        let a1 = |i: usize, j: usize| f64::from(u8::from(i == j)) + rho * abs_s[i] * abs_y[j];
        let a2 = |i: usize, j: usize| f64::from(u8::from(i == j)) + rho * abs_y[i] * abs_s[j];
        let t: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (0..n).map(|m| hbar[i][m] * a2(m, j)).sum())
                    .collect()
            })
            .collect();
        hbar = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        (0..n).map(|m| a1(i, m) * t[m][j]).sum::<f64>() + rho * abs_s[i] * abs_s[j]
                    })
                    .collect()
            })
            .collect();
        let flat = h.to_row_major();
        let hr: Vec<Vec<f64>> = (0..n).map(|i| flat[i * n..(i + 1) * n].to_vec()).collect();
        let want: Vec<f64> = hr.iter().map(|row| -dot(row, g)).collect();
        let factor = (2 * k + 2) as f64 * (2.0 * kappa_hat + 4.0) * gamma(n + 6);
        let tol: Vec<f64> = (0..n)
            .map(|i| {
                2.0 * factor * hbar[i].iter().zip(g).map(|(a, b)| a * b.abs()).sum::<f64>()
                    + 2.0 * EPS * (x[i].abs() + d[i].abs())
            })
            .collect();
        if let Some(m) = within(
            &format!("{problem} iteration {k}: L-BFGS d vs dense −H g (bound B_k, k = {k}, κ̂ = {kappa_hat:.3})"),
            d,
            &want,
            &tol,
            false,
        ) {
            panic!("{m}");
        }
        for i in 0..n {
            worst = worst.max((d[i] - want[i]).abs() / tol[i]);
        }
    }
    eprintln!(
        "{problem}: {} iterations compared; largest |diff| / bound = {worst:.3e}",
        run.len()
    );
}

#[test]
fn lbfgs_direction_with_unbounded_memory_and_fixed_identity_equals_the_dense_bfgs_direction() {
    check("rosen2", &[-1.2, 1.0], 12);
    check("quad5", &[0.0; 5], 4);
    check("beale", &[1.0, 1.0], 8);
}
