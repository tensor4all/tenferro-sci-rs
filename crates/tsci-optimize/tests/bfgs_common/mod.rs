//! Shared helpers of the `tsci_optimize::bfgs` integration tests: the reader for the SciPy reference
//! data (`tests/data/bfgs`, see its README), the closed-form objectives, the tolerance rule, and the
//! ask/tell drivers (live and replay).
//!
//! The objectives mirror `scripts/gen_minimize_bfgs_reference.py` mathematically (same formulas);
//! live tests assert solutions and invariants, not paths, so the operation order need not match.
//! Quadratics read `A` and `b` from `problems.csv`.
//!
//! Written for this repository; the formulas are the textbook ones (Rosenbrock; Himmelblau;
//! Beale; Powell's singular function). Not a port.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;
use tsci_optimize::bfgs::{BfgsConfig, BfgsState, Step, Termination};

/// ε = 2⁻⁵², the unit the README's tolerances are written in.
pub const EPS: f64 = f64::EPSILON;
/// The CALIBRATED constant of the replay bound `C ε x_scale + 2 x_slack` (data README, "Two claims, two mechanisms"): measured on
/// an independent float64 mirror, which defines each run's comparison prefix with a 4× margin; never raised, the prefix is shortened.
pub const REPLAY_C: f64 = 32.0;

// ----------------------------------------------------------------------------------------------
// Data
// ----------------------------------------------------------------------------------------------

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/bfgs")
}

/// Rows of a CSV file of the data directory as column-name maps. `#` lines are comments; the
/// format is unquoted by construction, so a quote or backslash means a broken file and panics.
pub fn read_csv(name: &str) -> Vec<HashMap<String, String>> {
    let path = data_dir().join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let mut lines = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let header: Vec<&str> = lines.next().expect("empty csv").split(',').collect();
    lines
        .map(|l| {
            assert!(
                !l.contains('"') && !l.contains('\\'),
                "quote or escape in {name}: {l}"
            );
            let cells: Vec<&str> = l.split(',').collect();
            assert_eq!(cells.len(), header.len(), "bad row in {name}: {l}");
            header
                .iter()
                .zip(cells)
                .map(|(h, c)| (h.to_string(), c.to_string()))
                .collect()
        })
        .collect()
}

type Row = HashMap<String, String>;

fn num(row: &Row, key: &str) -> f64 {
    row[key]
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("{key}={:?}: {e}", row[key]))
}

fn count(row: &Row, key: &str) -> usize {
    row[key]
        .parse()
        .unwrap_or_else(|e| panic!("{key}={:?}: {e}", row[key]))
}

fn vecs(row: &Row, key: &str) -> Vec<f64> {
    row[key]
        .split(';')
        .map(|t| {
            t.parse::<f64>()
                .unwrap_or_else(|e| panic!("{key}: {t:?}: {e}"))
        })
        .collect()
}

fn opt_vecs(row: &Row, key: &str) -> Option<Vec<f64>> {
    (row[key] != "none").then(|| vecs(row, key))
}

/// One row of `problems.csv`.
#[derive(Clone, Debug)]
pub struct ProblemData {
    pub id: String,
    pub n: usize,
    /// Row-major `A` of a quadratic `½xᵀAx − bᵀx`.
    pub a: Option<Vec<f64>>,
    pub b: Option<Vec<f64>>,
    pub x_star: Option<Vec<f64>>,
    pub f_star: f64,
    /// A strong-convexity bound valid near `x*` (README of the data).
    pub mu: Option<f64>,
}

pub fn load_problems() -> HashMap<String, ProblemData> {
    read_csv("problems.csv")
        .into_iter()
        .map(|r| {
            let p = ProblemData {
                id: r["id"].clone(),
                n: count(&r, "n"),
                a: opt_vecs(&r, "A"),
                b: opt_vecs(&r, "b"),
                x_star: opt_vecs(&r, "x_star"),
                f_star: if r["f_star"] == "none" {
                    f64::NAN
                } else {
                    num(&r, "f_star")
                },
                mu: (r["mu"] != "none").then(|| num(&r, "mu")),
            };
            (p.id.clone(), p)
        })
        .collect()
}

/// One recorded SciPy evaluation `(x, f, g)` with the rounding scale of the requested point.
#[derive(Clone, Debug)]
pub struct Eval {
    pub x: Vec<f64>,
    pub f: f64,
    pub g: Vec<f64>,
    pub x_scale: Option<Vec<f64>>,
    pub x_slack: Option<Vec<f64>>,
    /// The line search the evaluation belongs to (0 for `x0`).
    pub search: Option<usize>,
}

/// One recorded line search (one iteration of `_minimize_bfgs`).
#[derive(Clone, Debug)]
pub struct Iter {
    pub k: usize,
    pub x: Vec<f64>,
    pub g: Vec<f64>,
    pub p: Vec<f64>,
    pub d_exact: Option<Vec<f64>>,
    pub d_scale: Option<Vec<f64>>,
    pub alpha: Option<f64>,
    /// The evaluations of the line search are `ev_start..ev_end` of the run's evaluations.
    pub ev_start: usize,
    pub ev_end: usize,
}

/// SciPy's final inverse Hessian with the exact matrix and the scale (row-major).
#[derive(Clone, Debug)]
pub struct Hess {
    pub n_updates: usize,
    pub h_scipy: Vec<f64>,
    pub h_exact: Vec<f64>,
    pub h_scale: f64,
    /// The final `H` is inside the claim (whole run in the prefix and the mirror agrees).
    pub h_compared: bool,
}

/// One iteration of SciPy's state (`steps.csv`): `H_k`, the pair `(s_k, y_k)`, SciPy's `H_{k+1}` and `g_{k+1}`, SciPy's next
/// direction `p_{k+1}` and the exact (mpmath) results from the same inputs. Matrices are row-major.
#[derive(Clone, Debug)]
pub struct StepRec {
    pub k: usize,
    pub n: usize,
    pub h: Vec<f64>,
    pub s: Vec<f64>,
    pub y: Vec<f64>,
    pub h_next: Vec<f64>,
    pub g_next: Vec<f64>,
    pub p_next: Vec<f64>,
    pub h_exact: Vec<f64>,
    pub p_exact: Vec<f64>,
}

/// One row of `fallback.csv`: a search whose `wolfe1` returned `None` (or met +inf) and went on with `wolfe2`, as SciPy did it.
#[derive(Clone, Debug)]
pub struct Fallback {
    pub search: usize,
    /// Evaluation index at which the search began (its first trial) and at which `wolfe2` began.
    pub ev_w1_start: usize,
    pub w2_first_eval: usize,
    /// `wolfe1` requests of f that reached SciPy's cache, and how many of those f and g requests were cache hits.
    pub w1_f_requests: usize,
    pub w1_f_hits: usize,
    pub w1_g_hits: usize,
    pub w1_fail: String,
    /// The `wolfe2` requests in order: `P` (phi) or `D` (phi'), the step, and whether SciPy's cache answered it.
    pub w2_kinds: String,
    pub w2_alphas: Vec<f64>,
    pub w2_hits: String,
    /// `converged`, `last_trial` (exhausted `maxiter`, not a Wolfe step) or `none`.
    pub w2_exit: String,
    pub w2_alpha: Option<f64>,
    pub w2_phi: Option<f64>,
    pub w2_warning: String,
    pub w2_f_new: usize,
    pub w2_g_new: usize,
    pub w2_f_hits: usize,
    pub w2_g_hits: usize,
    /// For `last_trial`: `Some(true)` if `_minimize_bfgs`'s `myfprime(xkp1)` was a counted gradient evaluation, `Some(false)` if
    /// SciPy's cache answered it; `None` for the other exits.
    pub w2_refetch: Option<bool>,
}

/// One run of `runs.csv` with its evaluations, line searches and final matrix.
#[derive(Clone, Debug)]
pub struct Run {
    pub id: String,
    pub group: String,
    pub problem: String,
    pub n: usize,
    pub x0: Vec<f64>,
    pub gtol: f64,
    pub xrtol: f64,
    pub c1: f64,
    pub c2: f64,
    pub maxiter: usize,
    pub status: i32,
    pub message: String,
    pub nit: usize,
    pub nfev: usize,
    /// SciPy's gradient evaluations (`njev`), exact in the data.
    pub njev: usize,
    pub wolfe2_calls: usize,
    pub wolfe2_first_eval: Option<usize>,
    /// One `0`/`1` per `wolfe2` call: it returned a step.
    pub wolfe2_found: String,
    /// One `0`/`1` per `wolfe2` call: it warned (an exhausted `maxiter` returns the last trial, not a Wolfe step).
    pub wolfe2_warned: String,
    /// Trials minus evaluations: SciPy's `ScalarFunction` skips the evaluation at the previous point.
    pub cache_hits: usize,
    /// Applied updates with `yᵀs == 0` (SciPy's `ρ = 1000`) and with `yᵀs <= 0`.
    pub n_rho1000: usize,
    pub n_ys_nonpos: usize,
    /// Observed maxima inside the prefix of the generator's replay mirror (README); NaN for non-parity runs.
    pub x_ratio_max: f64,
    pub dir_ratio_max: f64,
    /// Line searches inside the comparison prefix (parity runs): the replay compares points by value only there.
    pub cmp_nsearch: Option<usize>,
    pub n_ls: usize,
    pub wolfe1_fail: String,
    pub termination: String,
    /// What the port is expected to do on this run, from the generator's model of the port (parity and `exact` runs: SciPy's own
    /// numbers). `rust_nfev` is the number of evaluations (tells) and `rust_njev` the `gradient_requests`.
    pub rust_nit: usize,
    pub rust_nfev: usize,
    pub rust_njev: usize,
    pub rust_x: Vec<f64>,
    /// `exact` (the port replays SciPy's run), `outcome` (same ending by another path) or `divergence` (documented decision).
    pub claim: String,
    /// How `--check` compares the data across platforms: `exact` or `class`.
    pub repro: String,
    pub class_reason: String,
    /// One entry per search that fell back (`fallback.csv`), in order.
    pub fallbacks: Vec<Fallback>,
    pub parity: bool,
    pub final_x: Vec<f64>,
    pub final_f: f64,
    pub evals: Vec<Eval>,
    pub iters: Vec<Iter>,
    pub hess: Option<Hess>,
    pub steps: Vec<StepRec>,
}

impl Run {
    pub fn config(&self) -> BfgsConfig {
        BfgsConfig::new(self.gtol, self.xrtol, self.c1, self.c2, self.maxiter)
            .unwrap_or_else(|e| panic!("{}: recorded options are invalid: {e}", self.id))
    }

    pub fn expected_termination(&self) -> Termination {
        parse_termination(&self.termination)
    }
}

pub fn parse_termination(name: &str) -> Termination {
    match name {
        "GradTol" => Termination::GradTol,
        "StepTol" => Termination::StepTol,
        "MaxIter" => Termination::MaxIter,
        "LineSearchFailed" => Termination::LineSearchFailed,
        "NonFiniteValue" => Termination::NonFiniteValue,
        other => panic!("unknown termination {other:?} in the data"),
    }
}

pub fn load_runs() -> Vec<Run> {
    let mut evals: HashMap<String, Vec<(usize, Eval)>> = HashMap::new();
    for r in read_csv("evals.csv") {
        evals.entry(r["run"].clone()).or_default().push((
            count(&r, "i"),
            Eval {
                x: vecs(&r, "x"),
                f: num(&r, "f"),
                g: vecs(&r, "g"),
                x_scale: opt_vecs(&r, "x_scale"),
                x_slack: opt_vecs(&r, "x_slack"),
                search: (r["search"] != "none").then(|| count(&r, "search")),
            },
        ));
    }
    let mut iters: HashMap<String, Vec<Iter>> = HashMap::new();
    for r in read_csv("iters.csv") {
        iters.entry(r["run"].clone()).or_default().push(Iter {
            k: count(&r, "k"),
            x: vecs(&r, "x"),
            g: vecs(&r, "g"),
            p: vecs(&r, "p"),
            d_exact: opt_vecs(&r, "d_exact"),
            d_scale: opt_vecs(&r, "d_scale"),
            alpha: (r["alpha"] != "none").then(|| num(&r, "alpha")),
            ev_start: count(&r, "ev_start"),
            ev_end: count(&r, "ev_end"),
        });
    }
    let mut hess: HashMap<String, Hess> = HashMap::new();
    for r in read_csv("hess_final.csv") {
        hess.insert(
            r["run"].clone(),
            Hess {
                n_updates: count(&r, "n_updates"),
                h_scipy: vecs(&r, "h_scipy"),
                h_exact: vecs(&r, "h_exact"),
                h_scale: num(&r, "h_scale"),
                h_compared: r["h_compared"] == "true",
            },
        );
    }
    let mut fallbacks: HashMap<String, Vec<Fallback>> = HashMap::new();
    for r in read_csv("fallback.csv") {
        fallbacks
            .entry(r["run"].clone())
            .or_default()
            .push(Fallback {
                search: count(&r, "search"),
                ev_w1_start: count(&r, "ev_w1_start"),
                w2_first_eval: count(&r, "w2_first_eval"),
                w1_f_requests: count(&r, "w1_f_requests"),
                w1_f_hits: count(&r, "w1_f_hits"),
                w1_g_hits: count(&r, "w1_g_hits"),
                w1_fail: r["w1_fail"].clone(),
                w2_kinds: r["w2_kinds"].clone(),
                w2_alphas: vecs(&r, "w2_alphas"),
                w2_hits: r["w2_hits"].clone(),
                w2_exit: r["w2_exit"].clone(),
                w2_alpha: (r["w2_alpha"] != "none").then(|| num(&r, "w2_alpha")),
                w2_phi: (r["w2_phi"] != "none").then(|| num(&r, "w2_phi")),
                w2_warning: r["w2_warning"].clone(),
                w2_f_new: count(&r, "w2_f_new"),
                w2_g_new: count(&r, "w2_g_new"),
                w2_f_hits: count(&r, "w2_f_hits"),
                w2_g_hits: count(&r, "w2_g_hits"),
                w2_refetch: match r["w2_refetch"].as_str() {
                    "none" => None,
                    "1" => Some(true),
                    "0" => Some(false),
                    other => panic!("w2_refetch {other:?}"),
                },
            });
    }
    let mut steps: HashMap<String, Vec<StepRec>> = HashMap::new();
    for r in read_csv("steps.csv") {
        steps.entry(r["run"].clone()).or_default().push(StepRec {
            k: count(&r, "k"),
            n: count(&r, "n"),
            h: vecs(&r, "h"),
            s: vecs(&r, "s"),
            y: vecs(&r, "y"),
            h_next: vecs(&r, "h_next"),
            g_next: vecs(&r, "g_next"),
            p_next: vecs(&r, "p_next"),
            h_exact: vecs(&r, "h_exact"),
            p_exact: vecs(&r, "p_exact"),
        });
    }
    read_csv("runs.csv")
        .into_iter()
        .map(|r| {
            let id = r["id"].clone();
            let mut ev = evals.remove(&id).unwrap_or_default();
            ev.sort_by_key(|(i, _)| *i);
            for (pos, (i, _)) in ev.iter().enumerate() {
                assert_eq!(pos, *i, "{id}: evaluations are not 0..n in order");
            }
            let mut it = iters.remove(&id).unwrap_or_default();
            it.sort_by_key(|i| i.k);
            Run {
                n: count(&r, "n"),
                x0: vecs(&r, "x0"),
                gtol: num(&r, "gtol"),
                xrtol: num(&r, "xrtol"),
                c1: num(&r, "c1"),
                c2: num(&r, "c2"),
                maxiter: count(&r, "maxiter"),
                status: r["status"].parse().expect("status"),
                message: r["message"].clone(),
                nit: count(&r, "nit"),
                nfev: count(&r, "nfev"),
                njev: count(&r, "njev"),
                wolfe2_calls: count(&r, "wolfe2_calls"),
                wolfe2_first_eval: (r["wolfe2_first_eval"] != "none")
                    .then(|| count(&r, "wolfe2_first_eval")),
                wolfe2_found: r["wolfe2_found"].clone(),
                wolfe2_warned: r["wolfe2_warned"].clone(),
                cache_hits: count(&r, "cache_hits"),
                n_rho1000: count(&r, "n_rho1000"),
                n_ys_nonpos: count(&r, "n_ys_nonpos"),
                x_ratio_max: r["x_ratio_max"].parse().unwrap_or(f64::NAN),
                dir_ratio_max: r["dir_ratio_max"].parse().unwrap_or(f64::NAN),
                cmp_nsearch: (r["cmp_nsearch"] != "none").then(|| count(&r, "cmp_nsearch")),
                n_ls: count(&r, "n_ls"),
                wolfe1_fail: r["wolfe1_fail"].clone(),
                termination: r["termination"].clone(),
                rust_nit: count(&r, "rust_nit"),
                rust_nfev: count(&r, "rust_nfev"),
                rust_njev: count(&r, "rust_njev"),
                rust_x: vecs(&r, "rust_x"),
                claim: r["claim"].clone(),
                repro: r["repro"].clone(),
                class_reason: r["class_reason"].clone(),
                fallbacks: fallbacks.remove(&id).unwrap_or_default(),
                parity: r["parity"] == "true",
                final_x: vecs(&r, "final_x"),
                final_f: num(&r, "final_f"),
                group: r["group"].clone(),
                problem: r["problem"].clone(),
                hess: hess.remove(&id),
                steps: steps.remove(&id).unwrap_or_default(),
                evals: ev.into_iter().map(|(_, e)| e).collect(),
                iters: it,
                id,
            }
        })
        .collect()
}

pub fn run_by_id(id: &str) -> Run {
    load_runs()
        .into_iter()
        .find(|r| r.id == id)
        .unwrap_or_else(|| panic!("no run {id} in the data"))
}

// ----------------------------------------------------------------------------------------------
// The tolerance rule of the data README
// ----------------------------------------------------------------------------------------------

/// The replay bound for component `j`: `C ε scale_j + 2 slack_j` (`slack` empty means none).
pub fn tol(scale: &[f64], slack: &[f64], j: usize) -> f64 {
    REPLAY_C * EPS * scale[j] + 2.0 * slack.get(j).copied().unwrap_or(0.0)
}

/// `None` if `got` is within the replay bound of `want` componentwise, else a message that names the first failing
/// component and prints, over **all** components, the observed maximum of `(|diff| − 2 slack) / (ε scale)` next to the
/// calibrated constant `C`, so the constant can be re-examined from the failure alone.
pub fn mismatch(
    label: &str,
    got: &[f64],
    want: &[f64],
    scale: &[f64],
    slack: &[f64],
) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("{label}: length {} vs {}", got.len(), want.len()));
    }
    let mut ratio_max = 0.0_f64;
    let mut first_bad: Option<usize> = None;
    for j in 0..want.len() {
        let d = (got[j] - want[j]).abs();
        let r = (d - 2.0 * slack.get(j).copied().unwrap_or(0.0)).max(0.0)
            / (EPS * scale[j].max(f64::MIN_POSITIVE));
        ratio_max = if d.is_nan() {
            f64::NAN
        } else {
            ratio_max.max(r)
        };
        if first_bad.is_none() && (d.is_nan() || d > tol(scale, slack, j)) {
            first_bad = Some(j);
        }
    }
    first_bad.map(|j| {
        format!(
            "{label}[{j}]: got {:e}, want {:e}, |diff| {:e} > bound C ε scale + 2 slack = {:e}; observed maximum over components of \
             (|diff| − 2 slack)/(ε scale) = {ratio_max:.3} (calibrated C = {REPLAY_C})",
            got[j],
            want[j],
            (got[j] - want[j]).abs(),
            tol(scale, slack, j)
        )
    })
}

pub fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, t| m.max(t.abs()))
}

pub fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|t| t * t).sum::<f64>().sqrt()
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ----------------------------------------------------------------------------------------------
// Closed-form objectives
// ----------------------------------------------------------------------------------------------

/// `x ↦ (f(x), ∇f(x))`.
pub type ObjFn = dyn Fn(&[f64]) -> (f64, Vec<f64>);

pub type Objective = Box<ObjFn>;

pub fn rosenbrock(x: &[f64]) -> (f64, Vec<f64>) {
    let n = x.len();
    let mut f = 0.0;
    let mut g = vec![0.0; n];
    for i in 0..n - 1 {
        let t = x[i + 1] - x[i] * x[i];
        f += 100.0 * t * t + (1.0 - x[i]) * (1.0 - x[i]);
        g[i] += -400.0 * x[i] * t - 2.0 * (1.0 - x[i]);
        g[i + 1] += 200.0 * t;
    }
    (f, g)
}

pub fn himmelblau(x: &[f64]) -> (f64, Vec<f64>) {
    let a = x[0] * x[0] + x[1] - 11.0;
    let b = x[0] + x[1] * x[1] - 7.0;
    (
        a * a + b * b,
        vec![4.0 * a * x[0] + 2.0 * b, 2.0 * a + 4.0 * b * x[1]],
    )
}

pub fn beale(x: &[f64]) -> (f64, Vec<f64>) {
    let c = [1.5, 2.25, 2.625];
    let (mut f, mut g0, mut g1) = (0.0, 0.0, 0.0);
    for (i, ci) in c.iter().enumerate() {
        let k = (i + 1) as i32;
        let r = ci - x[0] * (1.0 - x[1].powi(k));
        f += r * r;
        g0 += 2.0 * r * -(1.0 - x[1].powi(k));
        g1 += 2.0 * r * (x[0] * k as f64 * x[1].powi(k - 1));
    }
    (f, vec![g0, g1])
}

pub fn powell(x: &[f64]) -> (f64, Vec<f64>) {
    let f = (x[0] + 10.0 * x[1]).powi(2)
        + 5.0 * (x[2] - x[3]).powi(2)
        + (x[1] - 2.0 * x[2]).powi(4)
        + 10.0 * (x[0] - x[3]).powi(4);
    let g = vec![
        2.0 * (x[0] + 10.0 * x[1]) + 40.0 * (x[0] - x[3]).powi(3),
        20.0 * (x[0] + 10.0 * x[1]) + 4.0 * (x[1] - 2.0 * x[2]).powi(3),
        10.0 * (x[2] - x[3]) - 8.0 * (x[1] - 2.0 * x[2]).powi(3),
        -10.0 * (x[2] - x[3]) - 40.0 * (x[0] - x[3]).powi(3),
    ];
    (f, g)
}

/// `A x` for a row-major `A`.
pub fn matvec(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    (0..n)
        .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
        .collect()
}

pub fn quadratic(a: Vec<f64>, b: Vec<f64>) -> Objective {
    let n = b.len();
    Box::new(move |x| {
        let ax = matvec(&a, n, x);
        let f = 0.5 * dot(x, &ax) - dot(&b, x);
        let g = ax.iter().zip(&b).map(|(u, v)| u - v).collect();
        (f, g)
    })
}

/// The objective named like a `problem` of the data (`problems.csv`).
pub fn objective(id: &str) -> Objective {
    match id {
        "rosen2" | "rosen5" => Box::new(rosenbrock),
        "himmelblau" => Box::new(himmelblau),
        "beale" => Box::new(beale),
        "powell" => Box::new(powell),
        "linear_unbounded" => Box::new(|x| (-x[0], vec![-1.0, 0.0])),
        "rosen2_neggrad" => Box::new(|x| {
            let (f, g) = rosenbrock(x);
            (f, g.into_iter().map(|t| -t).collect())
        }),
        "l1" => Box::new(|x| {
            (
                x.iter().map(|t| t.abs()).sum(),
                x.iter()
                    .map(|&t| if t == 0.0 { 0.0 } else { t.signum() })
                    .collect(),
            )
        }),
        "rosen2_noisy" => Box::new(|x| {
            let (f, g) = rosenbrock(x);
            (f + 1e-12 * (1e7 * x[0]).sin(), g)
        }),
        "rosen2_pert" => Box::new(|x| {
            let (f, mut g) = rosenbrock(x);
            g[0] += 1e-3;
            g[1] -= 1e-3;
            (f, g)
        }),
        // f = -x0 up to the wall, +inf beyond; the gradient stays (-1, 0)
        "linear_wall600" => Box::new(|x| {
            (
                if x[0] <= 600.0 { -x[0] } else { f64::INFINITY },
                vec![-1.0, 0.0],
            )
        }),
        "linear_wall100" => Box::new(|x| {
            (
                if x[0] <= 100.0 { -x[0] } else { f64::INFINITY },
                vec![-1.0, 0.0],
            )
        }),
        // NaN only for 700 < x0 < 1100: wolfe1's trials (1, 5, 21, ..., 1365, ...) skip the band, wolfe2's last trial 1024 does not
        "linear_nanband" => Box::new(|x| {
            (
                if x[0] > 700.0 && x[0] < 1100.0 {
                    f64::NAN
                } else {
                    -x[0]
                },
                vec![-1.0, 0.0],
            )
        }),
        "linear_2p53" => Box::new(|x| (-x[0], vec![-1.0, 0.0])),
        "quadlin_wall" => Box::new(|x| {
            let k = 3000.0;
            (
                if x[0] <= 330.0 {
                    -x[0] + x[0] * x[0] / (2.0 * k) + 0.5 * x[1] * x[1]
                } else {
                    f64::INFINITY
                },
                vec![-1.0 + x[0] / k, x[1]],
            )
        }),
        "rosen2_nan" => Box::new(|x| {
            if x[0] > 0.5 {
                (f64::NAN, vec![f64::NAN; x.len()])
            } else {
                rosenbrock(x)
            }
        }),
        "rosen2_inf" => Box::new(|x| {
            if x[0] > 0.5 {
                (f64::INFINITY, vec![f64::INFINITY; x.len()])
            } else {
                rosenbrock(x)
            }
        }),
        other => {
            let p = load_problems()
                .remove(other)
                .unwrap_or_else(|| panic!("no problem {other}"));
            quadratic(
                p.a.unwrap_or_else(|| panic!("{other} is not a quadratic")),
                p.b.expect("b"),
            )
        }
    }
}

// ----------------------------------------------------------------------------------------------
// Drivers
// ----------------------------------------------------------------------------------------------

/// The state at a moment the iteration count changed (and after the first evaluation).
#[derive(Clone, Debug)]
pub struct Snap {
    pub iterations: usize,
    pub nfev: usize,
    pub x: Vec<f64>,
    pub f: f64,
    pub g: Vec<f64>,
    /// The direction the next line search uses (meaningful only if `running`).
    pub p: Vec<f64>,
    /// Row-major copy of the inverse Hessian approximation.
    pub h: Vec<f64>,
    /// The state asked for another evaluation after this `tell`.
    pub running: bool,
}

/// A live run: every evaluation asked, the snapshots, and how it ended.
pub struct Trace {
    /// `(x asked, f, g)` as the objective returned them.
    pub evals: Vec<(Vec<f64>, f64, Vec<f64>)>,
    pub snaps: Vec<Snap>,
    pub termination: Termination,
    pub state: BfgsState<Vec<f64>>,
}

pub fn matrix_of(state: &BfgsState<Vec<f64>>) -> Vec<f64> {
    state.inverse_hessian().to_row_major()
}

fn snap(state: &BfgsState<Vec<f64>>) -> Snap {
    Snap {
        iterations: state.iterations(),
        nfev: state.evaluations(),
        x: state.x().clone(),
        f: state.f(),
        g: state.grad().clone(),
        p: state.direction().clone(),
        h: matrix_of(state),
        running: matches!(state.ask(), Step::Evaluate { .. }),
    }
}

/// Runs the state against a live objective until it says `Converged`; panics after `max_evals`.
pub fn drive(cfg: &BfgsConfig, x0: &[f64], obj: &ObjFn, max_evals: usize) -> Trace {
    let mut state = BfgsState::new(cfg, &mut (), x0.to_vec());
    let mut evals = Vec::new();
    let mut snaps: Vec<Snap> = Vec::new();
    let termination = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                assert!(
                    evals.len() < max_evals,
                    "more than {max_evals} evaluations: the run does not terminate"
                );
                let xr = x.clone();
                let (f, g) = obj(&xr);
                state.tell(cfg, &mut (), f, &g);
                evals.push((xr, f, g));
                if snaps.last().map(|s| s.iterations) != Some(state.iterations()) {
                    snaps.push(snap(&state));
                }
            }
            Step::Converged(t) => break t,
        }
    };
    Trace {
        evals,
        snaps,
        termination,
        state,
    }
}

/// The outcome of feeding a recorded run through the state.
pub struct Replay {
    /// The points the state asked for, in order.
    pub asked: Vec<Vec<f64>>,
    /// How it ended; `None` if it asked for more evaluations than SciPy made.
    pub termination: Option<Termination>,
    /// `(k, direction)` each time iteration `k` started.
    pub directions: Vec<(usize, Vec<f64>)>,
    pub state: BfgsState<Vec<f64>>,
}

/// Feeds the recorded `(f, g)` to the state. With `stop_after`, stops after that many `tell`s.
pub fn replay(run: &Run, stop_after: Option<usize>) -> Replay {
    let cfg = run.config();
    let mut state = BfgsState::new(&cfg, &mut (), run.x0.clone());
    let mut asked = Vec::new();
    let mut directions = Vec::new();
    let mut seen_iter: Option<usize> = None;
    let termination = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let i = asked.len();
                if i >= run.evals.len() || Some(i) == stop_after {
                    break None;
                }
                asked.push(x.clone());
                let e = &run.evals[i];
                state.tell(&cfg, &mut (), e.f, &e.g);
                if matches!(state.ask(), Step::Evaluate { .. })
                    && seen_iter != Some(state.iterations())
                {
                    seen_iter = Some(state.iterations());
                    directions.push((state.iterations(), state.direction().clone()));
                }
            }
            Step::Converged(t) => break Some(t),
        }
    };
    Replay {
        asked,
        termination,
        directions,
        state,
    }
}

// ----------------------------------------------------------------------------------------------
// Small dense helpers for the property tests (test code, not library)
// ----------------------------------------------------------------------------------------------

/// Cholesky factorization of a symmetric row-major matrix; `false` if a pivot is not positive.
pub fn is_positive_definite(a: &[f64], n: usize) -> bool {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if d.is_nan() || d <= 0.0 {
            return false;
        }
        let d = d.sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / d;
        }
    }
    true
}

// ----------------------------------------------------------------------------------------------
// The derived single-step bounds (data README, "Per-step replay"): never fitted
// ----------------------------------------------------------------------------------------------

/// Higham's `γ_k = k ε / (1 − k ε)`.
pub fn gamma(k: usize) -> f64 {
    k as f64 * EPS / (1.0 - k as f64 * EPS)
}

/// The entrywise bounds of one BFGS update of `H` (row-major `n × n`) with the pair `(s, y)`, as in the README:
/// `tol_m` for an implementation of the symmetric form against the exact result of SciPy's formula,
/// `tol_s` for SciPy's own form against it, and the pair's conditioning `κ = |y|ᵀ|s| / |yᵀs|`.
///
/// With `ρ = 1/(yᵀs)`, `ū = |H||y|`, `c̄ = |ρ| + ρ² |y|ᵀ ū`:
/// `M = |H| + c̄ |s||s|ᵀ + |ρ|(ū|s|ᵀ + |s|ū ᵀ)`, `S = (I + |ρ||s||y|ᵀ) |H| (I + |ρ||y||s|ᵀ) + |ρ||s||s|ᵀ`,
/// `tol_m = (2κ + 4) γ_{n+6} M + |ρ||s||w|ᵀ` with `w = |(Hᵀ − H) y|`, `tol_s = (2κ + 4) γ_{2n+6} S`.
pub fn step_bounds(h: &[f64], s: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let n = s.len();
    let sy = dot(s, y);
    let rho = (1.0 / sy).abs();
    let abs_s: Vec<f64> = s.iter().map(|t| t.abs()).collect();
    let abs_y: Vec<f64> = y.iter().map(|t| t.abs()).collect();
    let abs_h: Vec<f64> = h.iter().map(|t| t.abs()).collect();
    let ubar = matvec(&abs_h, n, &abs_y);
    let cbar = rho + rho * rho * dot(&abs_y, &ubar);
    // w = |(Hᵀ − H) y|
    let w: Vec<f64> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (h[j * n + i] - h[i * n + j]) * y[j])
                .sum::<f64>()
                .abs()
        })
        .collect();
    // A1m |H| A2m with A1m = I + ρ|s||y|ᵀ, A2m = I + ρ|y||s|ᵀ
    let a1: Vec<f64> = (0..n * n)
        .map(|ij| (if ij / n == ij % n { 1.0 } else { 0.0 }) + rho * abs_s[ij / n] * abs_y[ij % n])
        .collect();
    let a2: Vec<f64> = (0..n * n)
        .map(|ij| (if ij / n == ij % n { 1.0 } else { 0.0 }) + rho * abs_y[ij / n] * abs_s[ij % n])
        .collect();
    let mut t = vec![0.0; n * n]; // |H| A2m
    let mut sm = vec![0.0; n * n]; // A1m (|H| A2m)
    for i in 0..n {
        for j in 0..n {
            t[i * n + j] = (0..n).map(|k| abs_h[i * n + k] * a2[k * n + j]).sum();
        }
    }
    for i in 0..n {
        for j in 0..n {
            sm[i * n + j] = (0..n).map(|k| a1[i * n + k] * t[k * n + j]).sum::<f64>()
                + rho * abs_s[i] * abs_s[j];
        }
    }
    let kappa = dot(&abs_y, &abs_s) / sy.abs();
    let f = 2.0 * kappa + 4.0;
    let (gm, gs) = (gamma(n + 6), gamma(2 * n + 6));
    let mut tol_m = vec![0.0; n * n];
    let mut tol_s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let m = abs_h[i * n + j]
                + cbar * abs_s[i] * abs_s[j]
                + rho * (ubar[i] * abs_s[j] + abs_s[i] * ubar[j]);
            tol_m[i * n + j] = f * gm * m + rho * abs_s[i] * w[j];
            tol_s[i * n + j] = f * gs * sm[i * n + j];
        }
    }
    (tol_m, tol_s, kappa)
}

/// `None` if `|got − want| ≤ tol + rounding` componentwise (`rounding` = ε|want|: the data stores the exact value as a float),
/// else a message naming the first failing component and the observed maximum of `|got − want| / tol` over all of them.
pub fn within(
    label: &str,
    got: &[f64],
    want: &[f64],
    tol: &[f64],
    rounding_of_want: bool,
) -> Option<String> {
    let mut worst = 0.0_f64;
    let mut first: Option<usize> = None;
    for j in 0..want.len() {
        let t = tol[j]
            + if rounding_of_want {
                EPS * want[j].abs()
            } else {
                0.0
            };
        let d = (got[j] - want[j]).abs();
        let r = d / t.max(f64::MIN_POSITIVE);
        worst = if d.is_nan() { f64::NAN } else { worst.max(r) };
        if first.is_none() && (d.is_nan() || d > t) {
            first = Some(j);
        }
    }
    first.map(|j| {
        format!(
            "{label}[{j}]: got {:e}, want {:e}, |diff| {:e} > derived bound {:e}; observed maximum |diff| / bound over components = {worst:.3} (bound: README, per-step replay)",
            got[j],
            want[j],
            (got[j] - want[j]).abs(),
            tol[j] + if rounding_of_want { EPS * want[j].abs() } else { 0.0 }
        )
    })
}
