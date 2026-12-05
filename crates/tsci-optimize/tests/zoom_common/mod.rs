//! Shared helpers of the `tsci_optimize::linesearch::zoom` integration tests: the CSV reader for the
//! SciPy reference data in `tests/data/zoom/`, the closed-form test functions and the replay of a
//! recorded run through the ask/tell state machine.
//!
//! The closed-form functions mirror `scripts/gen_minimize_zoom_reference.py` operation for
//! operation (same expression order, `powf` where Python has `**`, no FMA), so a live run
//! evaluates the same arithmetic as the recorded `closed` runs.
//!
//! Sources: SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34),
//! `scipy/optimize/_linesearch.py` (`scalar_search_wolfe2`, `_zoom`) and
//! `scipy/optimize/tests/test_linesearch.py` (`assert_wolfe`); Moré & Thuente, ACM TOMS 20(3),
//! 1994, section 5 for the six test functions mt1-mt6.

#![allow(dead_code)]

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::PathBuf;

use tsci_optimize::linesearch::zoom::{
    ConfigError, Phase, Reason, Step, Termination, Zoom, ZoomConfig,
};
use tsci_optimize::linesearch::Point;

/// Relative tolerance on the requested steps of a replay: the recorded steps are themselves platform
/// values (libm `exp`/`sin`/`cos`, BLAS `dot`) and last-bit differences feed the next step, as in
/// the data's `SCIPY_REPRO_RTOL`; the replay feeds SciPy's own values, so only the port's own
/// arithmetic (`+ - * /`, correctly rounded) can differ, and a different branch moves a step by far
/// more. Do not loosen without a written reason.
pub const STEP_TOL: f64 = 1e-12;

// ---------------------------------------------------------------------------------------------
// Reference data
// ---------------------------------------------------------------------------------------------

/// One call at SciPy's `scalar_search_wolfe2` boundary: a row of `requests.csv`.
#[derive(Clone, Debug)]
pub struct Req {
    /// `f` (phi), `g` (phi') or `x` (`extra_condition`).
    pub kind: char,
    /// `d` driver evaluation of phi(0)/phi'(0), `b` bracketing, `z` zoom.
    pub phase: char,
    pub alpha: f64,
    /// The value; for `x` rows 1.0 = accepted.
    pub value: f64,
    pub zi: Option<usize>,
    /// `(a_lo, a_hi)` before the trial (zoom rows).
    pub zlo: Option<f64>,
    pub zhi: Option<f64>,
    /// `cubic`, `quad` or `bisect` (zoom rows).
    pub zsrc: Option<String>,
}

/// SciPy's four return values.
#[derive(Clone, Copy, Debug)]
pub struct ScipyReturn {
    pub alpha: Option<f64>,
    pub phi: Option<f64>,
    pub phi0: Option<f64>,
    pub dphi: Option<f64>,
}

/// One row of `cases.csv` with its requests attached.
#[derive(Clone, Debug)]
pub struct Case {
    pub id: String,
    pub group: String,
    /// `scipy_test`, `closed` or `frozen_bfgs`.
    pub source: String,
    /// `scalar` or `line`.
    pub kind: String,
    pub func: String,
    pub c1: f64,
    pub c2: f64,
    /// `None` = SciPy's `amax=None`.
    pub amax: Option<f64>,
    pub maxiter: usize,
    /// `none`, `reject_first` or `always_false` (as `Some(name)`).
    pub extra: Option<String>,
    pub phi0_given: bool,
    pub dphi0_given: bool,
    pub old_phi0: Option<f64>,
    pub phi0: f64,
    pub dphi0: f64,
    /// The first trial after SciPy's amax cap.
    pub alpha1: f64,
    pub scipy: ScipyReturn,
    /// `none`, `did_not_converge`, `rounding` or `amax`.
    pub warning: String,
    /// The expected Rust reason: a `Reason` name or `cfg_<ConfigError>`.
    pub reason: String,
    pub nf: usize,
    pub ng: usize,
    pub nx: usize,
    pub zoom_out: usize,
    pub zoom_near: usize,
    /// `exact`, `outcome`, `divergence` or `refused`.
    pub parity: String,
    pub reqs: Vec<Req>,
}

/// One row of `divergences.csv`.
#[derive(Clone, Debug)]
pub struct Divergence {
    pub id: String,
    pub scipy_outcome: String,
    pub rust_reason: String,
    pub why: String,
}

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/zoom")
}

/// Read a CSV file of the data directory: `#` lines are comments, the first other line is the
/// header. The format is unquoted by construction (the generator replaces commas in free text), so
/// a quote or a backslash in a cell means a broken file and panics instead of being parsed leniently.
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
                "quote or escape in {name} (the format is unquoted): {l}"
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

fn f(row: &HashMap<String, String>, key: &str) -> f64 {
    row[key]
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("{key}={:?}: {e}", row[key]))
}

fn opt_f(row: &HashMap<String, String>, key: &str) -> Option<f64> {
    if row[key] == "none" {
        None
    } else {
        Some(f(row, key))
    }
}

fn u(row: &HashMap<String, String>, key: &str) -> usize {
    row[key].parse().unwrap_or_else(|e| panic!("{key}: {e}"))
}

fn opt_u(row: &HashMap<String, String>, key: &str) -> Option<usize> {
    if row[key] == "none" {
        None
    } else {
        Some(u(row, key))
    }
}

/// All runs of `cases.csv`, each with its requests from `requests.csv` attached in order.
pub fn load_cases() -> Vec<Case> {
    let mut reqs: HashMap<String, Vec<(usize, Req)>> = HashMap::new();
    for row in read_csv("requests.csv") {
        let req = Req {
            kind: row["kind"].chars().next().expect("kind"),
            phase: row["phase"].chars().next().expect("phase"),
            alpha: f(&row, "alpha"),
            value: f(&row, "value"),
            zi: opt_u(&row, "zi"),
            zlo: opt_f(&row, "zlo"),
            zhi: opt_f(&row, "zhi"),
            zsrc: if row["zsrc"] == "none" {
                None
            } else {
                Some(row["zsrc"].clone())
            },
        };
        reqs.entry(row["id"].clone())
            .or_default()
            .push((u(&row, "k"), req));
    }
    let cases: Vec<Case> = read_csv("cases.csv")
        .into_iter()
        .map(|row| {
            let id = row["id"].clone();
            let mut r = reqs.remove(&id).unwrap_or_default();
            r.sort_by_key(|(k, _)| *k);
            assert!(
                r.iter().enumerate().all(|(i, (k, _))| i == *k),
                "{id}: request gap"
            );
            let case = Case {
                group: row["group"].clone(),
                source: row["source"].clone(),
                kind: row["kind"].clone(),
                func: row["fn"].clone(),
                c1: f(&row, "c1"),
                c2: f(&row, "c2"),
                amax: opt_f(&row, "amax"),
                maxiter: u(&row, "maxiter"),
                extra: if row["extra"] == "none" {
                    None
                } else {
                    Some(row["extra"].clone())
                },
                phi0_given: u(&row, "phi0_given") == 1,
                dphi0_given: u(&row, "dphi0_given") == 1,
                old_phi0: opt_f(&row, "old_phi0"),
                phi0: f(&row, "phi0"),
                dphi0: f(&row, "dphi0"),
                alpha1: f(&row, "alpha1"),
                scipy: ScipyReturn {
                    alpha: opt_f(&row, "scipy_alpha"),
                    phi: opt_f(&row, "scipy_phi"),
                    phi0: opt_f(&row, "scipy_phi0"),
                    dphi: opt_f(&row, "scipy_dphi"),
                },
                warning: row["warning"].clone(),
                reason: row["reason"].clone(),
                nf: u(&row, "nf"),
                ng: u(&row, "ng"),
                nx: u(&row, "nx"),
                zoom_out: u(&row, "zoom_out"),
                zoom_near: u(&row, "zoom_near"),
                parity: row["parity"].clone(),
                reqs: r.into_iter().map(|(_, x)| x).collect(),
                id,
            };
            let count = |k: char| case.reqs.iter().filter(|r| r.kind == k).count();
            assert_eq!(
                (count('f'), count('g'), count('x')),
                (case.nf, case.ng, case.nx),
                "{}: nf, ng, nx are not the request counts",
                case.id
            );
            case
        })
        .collect();
    let mut orphans: Vec<&String> = reqs.keys().collect();
    orphans.sort();
    assert!(
        orphans.is_empty(),
        "requests.csv has rows for ids without a case row: {orphans:?}"
    );
    cases
}

pub fn load_divergences() -> Vec<Divergence> {
    read_csv("divergences.csv")
        .into_iter()
        .map(|row| Divergence {
            id: row["id"].clone(),
            scipy_outcome: row["scipy_outcome"].clone(),
            rust_reason: row["rust_reason"].clone(),
            why: row["why"].clone(),
        })
        .collect()
}

pub fn case_by_id(id: &str) -> Case {
    load_cases()
        .into_iter()
        .find(|c| c.id == id)
        .unwrap_or_else(|| panic!("no case {id} in cases.csv"))
}

/// The cases of one parity class.
pub fn with_parity(parity: &str) -> Vec<Case> {
    load_cases()
        .into_iter()
        .filter(|c| c.parity == parity)
        .collect()
}

/// A `Reason` from its name as written in `cases.csv`.
pub fn reason_of(name: &str) -> Reason {
    match name {
        "Converged" => Reason::Converged,
        "MaxIterLastTrial" => Reason::MaxIterLastTrial,
        "ZoomMaxIter" => Reason::ZoomMaxIter,
        "RoundingErrors" => Reason::RoundingErrors,
        "NonFiniteStep" => Reason::NonFiniteStep,
        "NonFiniteValue" => Reason::NonFiniteValue,
        other => panic!("unknown reason {other:?}"),
    }
}

impl Case {
    /// The configuration of this run, without the extra condition.
    pub fn base_config(&self) -> Result<ZoomConfig, ConfigError> {
        ZoomConfig::new(
            self.c1,
            self.c2,
            self.amax.unwrap_or(f64::INFINITY),
            self.maxiter,
        )
    }

    /// The configuration of this run: the extra condition is on exactly for runs that had one.
    pub fn config(&self) -> ZoomConfig {
        self.base_config()
            .unwrap_or_else(|e| panic!("{}: refused configuration {e:?}", self.id))
            .with_extra_condition(self.extra.is_some())
    }

    /// The requests the core makes: everything except the driver's own phi(0), phi'(0).
    pub fn core_reqs(&self) -> impl DoubleEndedIterator<Item = &Req> {
        self.reqs.iter().filter(|r| r.phase != 'd')
    }

    /// Calls of phi (phi') the core makes, i.e. `nf` (`ng`) without the driver's.
    pub fn core_nf(&self) -> usize {
        self.nf - usize::from(!self.phi0_given)
    }

    pub fn core_ng(&self) -> usize {
        self.ng - usize::from(!self.dphi0_given)
    }

    /// The last phi request of the core.
    pub fn last_f(&self) -> &Req {
        self.core_reqs()
            .rfind(|r| r.kind == 'f')
            .unwrap_or_else(|| panic!("{}: no phi request", self.id))
    }
}

/// Whether the port stops with `NonFiniteValue` at this recorded request: a NaN or -inf phi, or a non-finite phi'. A +inf phi is
/// a failed trial (zoom's rule, as in SciPy), not a stop.
pub fn stops(r: &Req) -> bool {
    match r.kind {
        'f' => r.value.is_nan() || r.value == f64::NEG_INFINITY,
        'g' => !r.value.is_finite(),
        _ => false,
    }
}

/// `|a - b| / max(|a|, |b|)`, 0 for equal values (including both zero or both infinite).
pub fn rel_err(a: f64, b: f64) -> f64 {
    if a == b {
        0.0
    } else {
        (a - b).abs() / a.abs().max(b.abs())
    }
}

// ---------------------------------------------------------------------------------------------
// Test functions (closed form)
// ---------------------------------------------------------------------------------------------

const MT1_B: f64 = 2.0;
const MT2_B: f64 = 0.004;
const MT3_B: f64 = 0.01;
const MT3_L: f64 = 39.0;

fn mt3_p0(a: f64) -> f64 {
    if a <= 1.0 - MT3_B {
        1.0 - a
    } else if a >= 1.0 + MT3_B {
        a - 1.0
    } else {
        (a - 1.0) * (a - 1.0) / (2.0 * MT3_B) + MT3_B / 2.0
    }
}

fn mt3_d0(a: f64) -> f64 {
    if a <= 1.0 - MT3_B {
        -1.0
    } else if a >= 1.0 + MT3_B {
        1.0
    } else {
        (a - 1.0) / MT3_B
    }
}

fn yanai(b1: f64, b2: f64, a: f64) -> (f64, f64) {
    let g = |b: f64| (1.0 + b * b).sqrt() - b;
    let r1 = ((1.0 - a) * (1.0 - a) + b2 * b2).sqrt();
    let r2 = (a * a + b1 * b1).sqrt();
    (
        g(b1) * r1 + g(b2) * r2,
        g(b1) * (a - 1.0) / r1 + g(b2) * a / r2,
    )
}

/// Whether the closed-form function `name` of the data exists here (the runs of source `closed`).
pub fn has_eval(name: &str) -> bool {
    matches!(
        name,
        "sq5"
            | "sq0p8"
            | "sq0p3"
            | "lin_neg"
            | "asc"
            | "inf5"
            | "nan5"
            | "inf_late"
            | "nan_late"
            | "lin_neg_inf600"
            | "neginf_late"
            | "dphi_inf"
            | "inf_zoom"
            | "inf_rev"
            | "inf_rec"
            | "wt"
            | "reg12157"
            | "mt1"
            | "mt2"
            | "mt3"
            | "mt4"
            | "mt5"
            | "mt6"
    )
}

/// `(phi(a), phi'(a))` of the named closed-form function.
pub fn eval(name: &str, a: f64) -> (f64, f64) {
    match name {
        "sq5" => ((a - 5.0) * (a - 5.0), 2.0 * (a - 5.0)),
        "sq0p8" => ((a - 0.8) * (a - 0.8), 2.0 * (a - 0.8)),
        "sq0p3" => ((a - 0.3) * (a - 0.3), 2.0 * (a - 0.3)),
        "lin_neg" => (-a, -1.0),
        "asc" => (a * a + a, 2.0 * a + 1.0),
        "inf5" => {
            if a <= 0.5 {
                ((a - 5.0) * (a - 5.0), 2.0 * (a - 5.0))
            } else {
                (f64::INFINITY, f64::INFINITY)
            }
        }
        "nan5" => {
            if a <= 0.5 {
                ((a - 5.0) * (a - 5.0), 2.0 * (a - 5.0))
            } else {
                (f64::NAN, f64::NAN)
            }
        }
        "inf_late" => {
            if a < 16.0 {
                (-a, -1.0)
            } else {
                (f64::INFINITY, f64::INFINITY)
            }
        }
        "nan_late" => {
            if a < 16.0 {
                (-a, -1.0)
            } else {
                (f64::NAN, f64::NAN)
            }
        }
        // -a up to 600, then +inf: the last bracketing trial (1024) of `maxiter_inf_last_trial`
        "lin_neg_inf600" => {
            if a <= 600.0 {
                (-a, -1.0)
            } else {
                (f64::INFINITY, f64::INFINITY)
            }
        }
        // phi = -inf from 16 on, phi' finite
        "neginf_late" => {
            if a < 16.0 {
                (-a, -1.0)
            } else {
                (f64::NEG_INFINITY, -1.0)
            }
        }
        // phi = -a, phi' = +inf from 4 on
        "dphi_inf" => {
            if a < 4.0 {
                (-a, -1.0)
            } else {
                (-a, f64::INFINITY)
            }
        }
        // (a - 0.3)^2 with +inf on 0.25 < a < 0.35
        "inf_zoom" => (
            if 0.25 < a && a < 0.35 {
                f64::INFINITY
            } else {
                (a - 0.3) * (a - 0.3)
            },
            2.0 * (a - 0.3),
        ),
        // (a - 0.8)^2 with +inf on 0.7 < a < 0.9
        "inf_rev" => (
            if 0.7 < a && a < 0.9 {
                f64::INFINITY
            } else {
                (a - 0.8) * (a - 0.8)
            },
            2.0 * (a - 0.8),
        ),
        // mt1 with +inf on 1.2 < a < 1.8
        "inf_rec" => {
            let (p, d) = eval("mt1", a);
            (if 1.2 < a && a < 1.8 { f64::INFINITY } else { p }, d)
        }
        "wt" => (-a + 0.05 * (a * a), -1.0 + 0.05 * 2.0 * a),
        // gh-12157, minimum at 4/3
        "reg12157" => {
            if a < 1.0 {
                (-3.0 * PI / 2.0 * (a - 1.0), -3.0 * PI / 2.0)
            } else {
                (
                    (3.0 * PI / 2.0 * a - PI).cos(),
                    -3.0 * PI / 2.0 * (3.0 * PI / 2.0 * a - PI).sin(),
                )
            }
        }
        // Moré-Thuente (1994) section 5, equations (5.1)-(5.4)
        "mt1" => (
            -a / (a * a + MT1_B),
            (a * a - MT1_B) / ((a * a + MT1_B) * (a * a + MT1_B)),
        ),
        "mt2" => {
            let x = a + MT2_B;
            (
                x.powf(5.0) - 2.0 * x.powf(4.0),
                5.0 * x.powf(4.0) - 8.0 * x.powf(3.0),
            )
        }
        "mt3" => {
            let arg = MT3_L * PI * a / 2.0;
            (
                mt3_p0(a) + 2.0 * (1.0 - MT3_B) / (MT3_L * PI) * arg.sin(),
                mt3_d0(a) + (1.0 - MT3_B) * arg.cos(),
            )
        }
        "mt4" => yanai(1e-3, 1e-3, a),
        "mt5" => yanai(1e-2, 1e-3, a),
        "mt6" => yanai(1e-3, 1e-2, a),
        other => panic!("unknown closed-form function {other}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Replay of a recorded run
// ---------------------------------------------------------------------------------------------

/// One request of a replay with the state around it.
#[derive(Clone, Debug)]
pub struct TraceRow {
    /// The recorded request this row answers (its `value` was fed).
    pub rec: Req,
    /// The kind of the request the port made: `f`, `g` or `x`.
    pub kind: char,
    /// The step the port asked for (the point's step for `x`).
    pub asked: f64,
    pub phase_before: Phase,
    pub bracket_before: Option<(f64, f64)>,
    pub best_before: Point,
    pub phase_after: Phase,
    pub bracket_after: Option<(f64, f64)>,
    pub best_after: Point,
    pub after: Step,
    /// For an `x` request the point offered.
    pub point: Option<Point>,
}

/// A replay of one recorded run.
#[derive(Clone, Debug)]
pub struct Trace {
    pub id: String,
    pub rows: Vec<TraceRow>,
    pub term: Termination,
    /// Largest relative difference between the steps the port asked for and the recorded ones.
    pub max_alpha_err: f64,
}

/// Feed the recorded values of `case` (the requests of the core) into [`Zoom`] with the run's
/// configuration. At each step the requested kind must equal the recorded one and the step must
/// equal the recorded step within [`STEP_TOL`]; after the last recorded request the search must be
/// done. Returns the trace, or a message that names the case and the first difference.
pub fn replay_case(case: &Case) -> Result<Trace, String> {
    let cfg = case.config();
    let (mut zoom, mut step) = Zoom::start(&cfg, case.phi0, case.dphi0, case.alpha1)
        .map_err(|e| format!("{}: start refused: {e:?}", case.id))?;
    let n = case.core_reqs().count();
    let mut rows = Vec::with_capacity(n);
    let mut max_err = 0.0f64;
    for (k, rec) in case.core_reqs().enumerate() {
        let (kind, asked, point) = match step {
            Step::Phi { alpha } => ('f', alpha, None),
            Step::Dphi { alpha } => ('g', alpha, None),
            Step::ExtraCondition { point } => ('x', point.alpha, Some(point)),
            Step::Done(t) => {
                return Err(format!(
                    "{}: finished ({:?}) after {k} requests, SciPy made {n}",
                    case.id, t.reason
                ));
            }
        };
        if kind != rec.kind {
            return Err(format!(
                "{}: request {k}: asked for {kind}, SciPy asked for {} (max step error so far {max_err:e})",
                case.id, rec.kind
            ));
        }
        let err = rel_err(asked, rec.alpha);
        max_err = max_err.max(err);
        if err > STEP_TOL {
            return Err(format!(
                "{}: request {k} ({kind}): step {asked:e}, SciPy {:e}, relative error {err:e} > {STEP_TOL:e}",
                case.id, rec.alpha
            ));
        }
        let (phase_before, bracket_before, best_before) =
            (zoom.phase(), zoom.bracket(), zoom.best());
        step = match kind {
            'f' => zoom.tell_phi(&cfg, rec.value),
            'g' => zoom.tell_dphi(&cfg, rec.value),
            _ => zoom.tell_extra(&cfg, rec.value == 1.0),
        };
        rows.push(TraceRow {
            rec: rec.clone(),
            kind,
            asked,
            phase_before,
            bracket_before,
            best_before,
            phase_after: zoom.phase(),
            bracket_after: zoom.bracket(),
            best_after: zoom.best(),
            after: step,
            point,
        });
    }
    match step {
        Step::Done(term) => Ok(Trace {
            id: case.id.clone(),
            rows,
            term,
            max_alpha_err: max_err,
        }),
        other => Err(format!(
            "{}: not finished after the {n} recorded requests, the port asks for {other:?}",
            case.id
        )),
    }
}

/// Replay every case of the given parity classes; panics with the first failure.
pub fn replay_all(parities: &[&str]) -> Vec<(Case, Trace)> {
    load_cases()
        .into_iter()
        .filter(|c| parities.contains(&c.parity.as_str()))
        .map(|c| {
            let t = replay_case(&c).unwrap_or_else(|e| panic!("{e}"));
            (c, t)
        })
        .collect()
}

/// The strong-Wolfe inequalities of SciPy's `assert_wolfe`, with the run's `c1`, `c2`.
pub fn strong_wolfe(
    c1: f64,
    c2: f64,
    phi0: f64,
    dphi0: f64,
    alpha: f64,
    phi: f64,
    dphi: f64,
) -> bool {
    phi <= phi0 + c1 * alpha * dphi0 && dphi.abs() <= -c2 * dphi0
}
