//! Bracketed scalar root algorithms.
//!
//! The bisection, Brent, and Ridder steps follow SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/Zeros/{bisect,brentq,brenth,ridder}.c`. TOMS 748 follows
//! `scipy/optimize/_zeros_py.py` (`TOMS748Solver`, `_secant`,
//! `_compute_divided_differences`, `_inverse_poly_zero`, and
//! `_newton_quadratic`). These are derived translations; SciPy's BSD-3-Clause
//! text is included as `LICENSE-BSD-3-Clause-scipy`.

use super::config::{RootMethod, RootScalarConfig};
use super::state::{close, done, request, Action, EvaluationKind, RootRequest, RootTermination};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BracketPhase {
    EndpointA,
    EndpointB,
    Iterate,
}

#[derive(Clone, Debug)]
pub(crate) struct BracketEngine {
    method: RootMethod,
    a: f64,
    b: f64,
    fa: Option<f64>,
    fb: Option<f64>,
    phase: BracketPhase,
    algorithm: Option<BracketAlgorithm>,
}

impl BracketEngine {
    pub(crate) fn new(method: RootMethod, a: f64, b: f64) -> Self {
        Self {
            method,
            a,
            b,
            fa: None,
            fb: None,
            phase: BracketPhase::EndpointA,
            algorithm: None,
        }
    }

    pub(crate) fn first_request(&self) -> RootRequest {
        RootRequest {
            x: self.a,
            kind: EvaluationKind::Function,
        }
    }

    pub(crate) fn tell(
        &mut self,
        config: &RootScalarConfig,
        asked: RootRequest,
        value: f64,
        iterations: &mut usize,
    ) -> Action {
        if !value.is_finite() {
            return done(asked.x, Some(value), RootTermination::NonFiniteValue);
        }
        match self.phase {
            BracketPhase::EndpointA => {
                self.fa = Some(value);
                if value == 0.0 && self.method == RootMethod::Toms748 {
                    return done(self.a, Some(value), RootTermination::Converged);
                }
                self.phase = BracketPhase::EndpointB;
                request(self.b, EvaluationKind::Function)
            }
            BracketPhase::EndpointB => {
                self.fb = Some(value);
                let fa = self.fa.unwrap_or(value);
                if fa == 0.0 {
                    return done(self.a, Some(fa), RootTermination::Converged);
                }
                if value == 0.0 {
                    return done(self.b, Some(value), RootTermination::Converged);
                }
                if fa.is_sign_negative() == value.is_sign_negative() {
                    return done(0.0, None, RootTermination::SignError);
                }
                self.phase = BracketPhase::Iterate;
                let (algorithm, action) = match self.method {
                    RootMethod::Bisect => {
                        let mut state = BisectState::new(self.a, self.b, fa);
                        let action = state.start(config, iterations);
                        (BracketAlgorithm::Bisect(state), action)
                    }
                    RootMethod::Brentq | RootMethod::Brenth => {
                        let mut state = BrentState::new(self.method, self.a, self.b, fa, value);
                        let action = state.start(config, iterations);
                        (BracketAlgorithm::Brent(state), action)
                    }
                    RootMethod::Ridder => {
                        let mut state = RidderState::new(self.a, self.b, fa, value, config);
                        let action = state.start(config, iterations);
                        (BracketAlgorithm::Ridder(state), action)
                    }
                    RootMethod::Toms748 => {
                        let mut state = TomsState::new(self.a, self.b, fa, value, config.k());
                        let action = state.start(config, iterations);
                        (BracketAlgorithm::Toms748(state), action)
                    }
                    _ => return done(0.0, None, RootTermination::SignError),
                };
                self.algorithm = Some(algorithm);
                action
            }
            BracketPhase::Iterate => match self.algorithm.as_mut() {
                Some(BracketAlgorithm::Bisect(state)) => {
                    state.tell(config, asked.x, value, iterations)
                }
                Some(BracketAlgorithm::Brent(state)) => state.tell(config, value, iterations),
                Some(BracketAlgorithm::Ridder(state)) => {
                    state.tell(config, asked.x, value, iterations)
                }
                Some(BracketAlgorithm::Toms748(state)) => {
                    state.tell(config, asked.x, value, iterations)
                }
                None => done(asked.x, Some(value), RootTermination::NonFiniteValue),
            },
        }
    }
}

#[derive(Clone, Debug)]
enum BracketAlgorithm {
    Bisect(BisectState),
    Brent(BrentState),
    Ridder(RidderState),
    Toms748(TomsState),
}

#[derive(Clone, Debug)]
struct BisectState {
    a: f64,
    fa: f64,
    dm: f64,
    first_step: bool,
    dm_is_half_width: bool,
}

impl BisectState {
    fn new(a: f64, b: f64, fa: f64) -> Self {
        let width = b - a;
        let (dm, dm_is_half_width) = if width.is_finite() {
            (width, false)
        } else {
            (half_difference(a, b), true)
        };
        Self {
            a,
            fa,
            dm,
            first_step: true,
            dm_is_half_width,
        }
    }

    fn start(&mut self, config: &RootScalarConfig, iterations: &mut usize) -> Action {
        if config.maxiter() == 0 {
            return done(self.a, Some(self.fa), RootTermination::MaxIter);
        }
        self.next(config, iterations)
    }

    fn next(&mut self, _config: &RootScalarConfig, iterations: &mut usize) -> Action {
        *iterations += 1;
        if self.first_step {
            if !self.dm_is_half_width {
                self.dm *= 0.5;
            }
            self.first_step = false;
        } else {
            self.dm *= 0.5;
        }
        let midpoint = self.a + self.dm;
        request(midpoint, EvaluationKind::Function)
    }

    fn tell(
        &mut self,
        config: &RootScalarConfig,
        point: f64,
        fm: f64,
        iterations: &mut usize,
    ) -> Action {
        if fm.is_sign_negative() == self.fa.is_sign_negative() {
            self.a = point;
            self.fa = fm;
        }
        if fm == 0.0 || self.dm.abs() < config.xtol() + config.rtol() * point.abs() {
            return done(point, Some(fm), RootTermination::Converged);
        }
        if *iterations >= config.maxiter() {
            return done(self.a, Some(self.fa), RootTermination::MaxIter);
        }
        self.next(config, iterations)
    }
}

#[derive(Clone, Debug)]
struct BrentState {
    method: RootMethod,
    xpre: f64,
    xcur: f64,
    xblk: f64,
    fpre: f64,
    fcur: f64,
    fblk: f64,
    spre: f64,
    scur: f64,
}

impl BrentState {
    fn new(method: RootMethod, a: f64, b: f64, fa: f64, fb: f64) -> Self {
        Self {
            method,
            xpre: a,
            xcur: b,
            xblk: 0.0,
            fpre: fa,
            fcur: fb,
            fblk: 0.0,
            spre: 0.0,
            scur: 0.0,
        }
    }

    fn start(&mut self, config: &RootScalarConfig, iterations: &mut usize) -> Action {
        self.next(config, iterations)
    }

    fn tell(&mut self, config: &RootScalarConfig, fcur: f64, iterations: &mut usize) -> Action {
        self.fcur = fcur;
        // SciPy does not check the last trial after the loop limit is exhausted.
        if *iterations >= config.maxiter() {
            return done(self.xcur, Some(self.fcur), RootTermination::MaxIter);
        }
        self.next(config, iterations)
    }

    fn next(&mut self, config: &RootScalarConfig, iterations: &mut usize) -> Action {
        if *iterations >= config.maxiter() {
            return done(self.xcur, Some(self.fcur), RootTermination::MaxIter);
        }
        *iterations += 1;
        if self.fpre != 0.0
            && self.fcur != 0.0
            && (self.fpre.is_sign_negative() != self.fcur.is_sign_negative())
        {
            self.xblk = self.xpre;
            self.fblk = self.fpre;
            self.spre = self.xcur - self.xpre;
            self.scur = self.spre;
        }
        if self.fblk.abs() < self.fcur.abs() {
            self.xpre = self.xcur;
            self.xcur = self.xblk;
            self.xblk = self.xpre;
            self.fpre = self.fcur;
            self.fcur = self.fblk;
            self.fblk = self.fpre;
        }
        let delta = (config.xtol() + config.rtol() * self.xcur.abs()) / 2.0;
        let sbis = half_difference(self.xcur, self.xblk);
        if self.fcur == 0.0 || sbis.abs() < delta {
            return done(self.xcur, Some(self.fcur), RootTermination::Converged);
        }

        let stry = if self.spre.abs() > delta && self.fcur.abs() < self.fpre.abs() {
            if self.xpre == self.xblk {
                -self.fcur * (self.xcur - self.xpre) / (self.fcur - self.fpre)
            } else {
                let dpre = (self.fpre - self.fcur) / (self.xpre - self.xcur);
                let dblk = (self.fblk - self.fcur) / (self.xblk - self.xcur);
                if self.method == RootMethod::Brentq {
                    -self.fcur * (self.fblk * dblk - self.fpre * dpre)
                        / (dblk * dpre * (self.fblk - self.fpre))
                } else {
                    -self.fcur * (self.fblk - self.fpre) / (self.fblk * dpre - self.fpre * dblk)
                }
            }
        } else {
            sbis
        };
        if self.spre.abs() > delta
            && self.fcur.abs() < self.fpre.abs()
            && 2.0 * stry.abs() < self.spre.abs().min(3.0 * sbis.abs() - delta)
        {
            self.spre = self.scur;
            self.scur = stry;
        } else {
            self.spre = sbis;
            self.scur = sbis;
        }
        self.xpre = self.xcur;
        self.fpre = self.fcur;
        self.xcur += if self.scur.abs() > delta {
            self.scur
        } else if sbis > 0.0 {
            delta
        } else {
            -delta
        };
        if !self.xcur.is_finite() {
            return done(self.xcur, None, RootTermination::NonFiniteValue);
        }
        request(self.xcur, EvaluationKind::Function)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RidderPhase {
    Midpoint,
    RidderPoint,
}

#[derive(Clone, Debug)]
struct RidderState {
    a: f64,
    b: f64,
    fa: f64,
    fb: f64,
    tolerance: f64,
    phase: RidderPhase,
    dm: f64,
    midpoint: f64,
    fm: f64,
    xn: f64,
}

impl RidderState {
    fn new(a: f64, b: f64, fa: f64, fb: f64, config: &RootScalarConfig) -> Self {
        let tolerance = config.xtol() + config.rtol() * a.abs().min(b.abs());
        Self {
            a,
            b,
            fa,
            fb,
            tolerance,
            phase: RidderPhase::Midpoint,
            dm: 0.0,
            midpoint: 0.0,
            fm: 0.0,
            xn: 0.0,
        }
    }

    fn start(&mut self, config: &RootScalarConfig, iterations: &mut usize) -> Action {
        self.next(config, iterations)
    }

    fn next(&mut self, config: &RootScalarConfig, iterations: &mut usize) -> Action {
        if *iterations >= config.maxiter() {
            return done(0.0, None, RootTermination::MaxIter);
        }
        *iterations += 1;
        self.dm = half_difference(self.a, self.b);
        self.midpoint = self.a + self.dm;
        self.phase = RidderPhase::Midpoint;
        request(self.midpoint, EvaluationKind::Function)
    }

    fn tell(
        &mut self,
        config: &RootScalarConfig,
        _x: f64,
        value: f64,
        iterations: &mut usize,
    ) -> Action {
        match self.phase {
            RidderPhase::Midpoint => {
                self.fm = value;
                let dn = ridder_correction(self.dm, self.fa, self.fb, value);
                self.xn =
                    self.midpoint - sign_c(dn) * dn.abs().min(self.dm.abs() - 0.5 * self.tolerance);
                if !self.xn.is_finite() {
                    return done(self.xn, None, RootTermination::NonFiniteValue);
                }
                let bracket_lo = self.a.min(self.b);
                let bracket_hi = self.a.max(self.b);
                if self.xn <= bracket_lo || self.xn >= bracket_hi {
                    // The correction rounded onto a point already represented by
                    // this bracket. Use the evaluated midpoint to shrink it; do
                    // not manufacture a zero-width bracket from an unverified
                    // rounded candidate.
                    self.xn = self.midpoint;
                    if self.midpoint <= bracket_lo || self.midpoint >= bracket_hi {
                        return done(self.midpoint, Some(self.fm), RootTermination::Converged);
                    }
                    return self.finish_ridder_point(config, self.fm, iterations);
                }
                self.phase = RidderPhase::RidderPoint;
                request(self.xn, EvaluationKind::Function)
            }
            RidderPhase::RidderPoint => self.finish_ridder_point(config, value, iterations),
        }
    }

    fn finish_ridder_point(
        &mut self,
        config: &RootScalarConfig,
        fn_value: f64,
        iterations: &mut usize,
    ) -> Action {
        if fn_value.is_sign_negative() != self.fm.is_sign_negative() {
            self.a = self.xn;
            self.fa = fn_value;
            self.b = self.midpoint;
            self.fb = self.fm;
        } else if fn_value.is_sign_negative() != self.fa.is_sign_negative() {
            self.b = self.xn;
            self.fb = fn_value;
        } else {
            self.a = self.xn;
            self.fa = fn_value;
        }
        self.tolerance = config.xtol() + config.rtol() * self.xn.abs();
        if fn_value == 0.0 || (self.b - self.a).abs() < self.tolerance {
            return done(self.xn, Some(fn_value), RootTermination::Converged);
        }
        if *iterations >= config.maxiter() {
            return done(self.xn, Some(fn_value), RootTermination::MaxIter);
        }
        self.next(config, iterations)
    }
}

fn ridder_correction(dm: f64, fa: f64, fb: f64, fm: f64) -> f64 {
    let residual_scale = fa.abs().max(fb.abs()).max(fm.abs());
    let denominator = (fm * fm - fa * fb).sqrt();
    let numerator = sign_c(fb - fa) * dm * fm;
    let correction = numerator / denominator;

    // Keep SciPy's operation order in its well-scaled range so ordinary
    // request replays remain bit-for-bit stable. Outside that range, the
    // geometric mean and `hypot` form the denominator without squaring or
    // multiplying the endpoint residuals directly.
    if residual_scale >= f64::MIN_POSITIVE.sqrt()
        && residual_scale <= f64::MAX.sqrt()
        && denominator.is_finite()
        && denominator > 0.0
        && numerator.is_finite()
        && correction.is_finite()
    {
        return correction;
    }

    let cross_term = fa.abs().sqrt() * fb.abs().sqrt();
    let denominator = fm.hypot(cross_term);
    let ratio = if denominator.is_finite() {
        fm / denominator
    } else {
        let scale = fm.abs().max(cross_term);
        let scaled_fm = fm / scale;
        let scaled_cross_term = cross_term / scale;
        scaled_fm / scaled_fm.hypot(scaled_cross_term)
    };
    let sign = if fb > fa { 1.0 } else { -1.0 };
    dm * (sign * ratio)
}

fn sign_c(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// Computes `(b - a) / 2` with SciPy's operation order when subtraction is
/// finite, and halves the endpoints first only when the direct difference
/// overflows.
fn half_difference(a: f64, b: f64) -> f64 {
    let difference = b - a;
    if difference.is_finite() {
        difference * 0.5
    } else {
        b * 0.5 - a * 0.5
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TomsPhase {
    FirstSecant,
    NewtonStep,
    QuadraticStep,
    Midpoint,
}

#[derive(Clone, Debug)]
struct TomsState {
    a: f64,
    b: f64,
    fa: f64,
    fb: f64,
    d: Option<f64>,
    fd: Option<f64>,
    e: Option<f64>,
    fe: Option<f64>,
    k: usize,
    phase: TomsPhase,
    nstep: usize,
    previous_width: f64,
    c: f64,
}

impl TomsState {
    fn new(a: f64, b: f64, fa: f64, fb: f64, k: usize) -> Self {
        Self {
            a,
            b,
            fa,
            fb,
            d: None,
            fd: None,
            e: None,
            fe: None,
            k: k.clamp(1, 100),
            phase: TomsPhase::FirstSecant,
            nstep: 0,
            previous_width: b - a,
            c: f64::NAN,
        }
    }

    fn start(&mut self, _config: &RootScalarConfig, _iterations: &mut usize) -> Action {
        let mut c = secant_point(self.a, self.b, self.fa, self.fb);
        if !(self.a < c && c < self.b) {
            c = (self.a + self.b) / 2.0;
        }
        self.c = c;
        self.phase = TomsPhase::FirstSecant;
        request(c, EvaluationKind::Function)
    }

    fn tell(
        &mut self,
        config: &RootScalarConfig,
        _x: f64,
        value: f64,
        iterations: &mut usize,
    ) -> Action {
        if value == 0.0 {
            return done(self.c, Some(value), RootTermination::Converged);
        }
        match self.phase {
            TomsPhase::FirstSecant => {
                let (x, fx) = self.update_bracket(self.c, value);
                self.d = Some(x);
                self.fd = Some(fx);
                self.e = None;
                self.fe = None;
                *iterations += 1;
                self.begin_iteration(iterations)
            }
            TomsPhase::NewtonStep => {
                let d = self.d.unwrap_or(self.a);
                let fd = self.fd.unwrap_or(self.fa);
                self.e = Some(d);
                self.fe = Some(fd);
                let (discarded, discarded_value) = self.update_bracket(self.c, value);
                self.d = Some(discarded);
                self.fd = Some(discarded_value);
                if self.nstep < self.k + 1 {
                    self.nstep += 1;
                    self.newton_request(iterations)
                } else {
                    self.quadratic_request(config)
                }
            }
            TomsPhase::QuadraticStep => {
                let d = self.d.unwrap_or(self.a);
                let fd = self.fd.unwrap_or(self.fa);
                self.e = Some(d);
                self.fe = Some(fd);
                let (discarded, discarded_value) = self.update_bracket(self.c, value);
                self.d = Some(discarded);
                self.fd = Some(discarded_value);
                if self.b - self.a > 0.5 * self.previous_width {
                    self.e = self.d;
                    self.fe = self.fd;
                    self.c = (self.a + self.b) / 2.0;
                    self.phase = TomsPhase::Midpoint;
                    request(self.c, EvaluationKind::Function)
                } else {
                    self.finish_iteration(config, iterations)
                }
            }
            TomsPhase::Midpoint => {
                let (discarded, discarded_value) = self.update_bracket(self.c, value);
                self.d = Some(discarded);
                self.fd = Some(discarded_value);
                self.finish_iteration(config, iterations)
            }
        }
    }

    fn begin_iteration(&mut self, iterations: &mut usize) -> Action {
        *iterations += 1;
        self.previous_width = self.b - self.a;
        self.nstep = 2;
        self.newton_request(iterations)
    }

    fn newton_request(&mut self, _iterations: &mut usize) -> Action {
        let d = self.d.unwrap_or(self.a);
        let fd = self.fd.unwrap_or(self.fa);
        let c = if let (Some(e), Some(fe)) = (self.e, self.fe) {
            if values_separated(&[self.fa, self.fb, fd, fe]) {
                let candidate =
                    inverse_poly_zero([self.fa, self.fb, fd, fe], [self.a, self.b, d, e]);
                // Preserve a repeated evaluation if a valid inverse-interpolation
                // point rounds onto a bracket endpoint. In SciPy this can instead
                // be a one-ulp interior point after its preceding arithmetic.
                if self.a <= candidate && candidate <= self.b {
                    candidate
                } else {
                    newton_quadratic(self.a, self.b, self.fa, self.fb, d, fd, self.nstep)
                }
            } else {
                newton_quadratic(self.a, self.b, self.fa, self.fb, d, fd, self.nstep)
            }
        } else {
            newton_quadratic(self.a, self.b, self.fa, self.fb, d, fd, self.nstep)
        };
        self.c = c;
        self.phase = TomsPhase::NewtonStep;
        request(c, EvaluationKind::Function)
    }

    fn quadratic_request(&mut self, config: &RootScalarConfig) -> Action {
        let (uix, u, fu) = if self.fa.abs() < self.fb.abs() {
            (0usize, self.a, self.fa)
        } else {
            (1usize, self.b, self.fb)
        };
        let slope = (self.fb - self.fa) / (self.b - self.a);
        let mut c = u - 2.0 * fu / slope;
        if (c - u).abs() > 0.5 * (self.b - self.a) {
            c = (self.a + self.b) / 2.0;
        } else if close(c, u, 0.0, f64::EPSILON) {
            let exponent_a = self.fa.abs().log2().floor();
            let exponent_b = self.fb.abs().log2().floor();
            if if uix == 0 {
                exponent_a < exponent_b - 50.0
            } else {
                exponent_b < exponent_a - 50.0
            } {
                c = (31.0 * if uix == 0 { self.a } else { self.b }
                    + if uix == 0 { self.b } else { self.a })
                    / 32.0;
            } else {
                let direction = if uix == 0 { 1.0 } else { -1.0 };
                let adjustment = direction * c.abs() * config.rtol() + direction * config.xtol();
                c = u + adjustment;
            }
            if !(self.a < c && c < self.b) {
                c = (self.a + self.b) / 2.0;
            }
        }
        self.c = c;
        self.phase = TomsPhase::QuadraticStep;
        request(c, EvaluationKind::Function)
    }

    fn finish_iteration(&mut self, config: &RootScalarConfig, iterations: &mut usize) -> Action {
        let midpoint = (self.a + self.b) / 2.0;
        if close(self.a, self.b, config.xtol(), config.rtol()) {
            return done(midpoint, None, RootTermination::Converged);
        }
        if *iterations >= config.maxiter() {
            return done(midpoint, None, RootTermination::MaxIter);
        }
        self.begin_iteration(iterations)
    }

    fn update_bracket(&mut self, c: f64, fc: f64) -> (f64, f64) {
        let discard_left = sign(self.fa) * sign(fc) > 0.0;
        if discard_left {
            let old = (self.a, self.fa);
            self.a = c;
            self.fa = fc;
            old
        } else {
            let old = (self.b, self.fb);
            self.b = c;
            self.fb = fc;
            old
        }
    }
}

fn sign(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn secant_point(x0: f64, x1: f64, f0: f64, f1: f64) -> f64 {
    if f0 == f1 {
        return f64::NAN;
    }
    if f1.abs() > f0.abs() {
        (-f0 / f1 * x1 + x0) / (1.0 - f0 / f1)
    } else {
        (-f1 / f0 * x0 + x1) / (1.0 - f1 / f0)
    }
}

fn values_separated(values: &[f64]) -> bool {
    if values
        .iter()
        .any(|value| !value.is_finite() || *value == 0.0)
    {
        return false;
    }
    let tol = 32.0 * f64::EPSILON;
    for i in 0..values.len() {
        for j in (i + 1)..values.len() {
            if (values[i] - values[j]).abs() <= tol {
                return false;
            }
        }
    }
    true
}

fn inverse_poly_zero(x: [f64; 4], y: [f64; 4]) -> f64 {
    let mut q = [[0.0; 4]; 4];
    let mut dd = [[0.0; 4]; 4];
    for i in 0..4 {
        q[i][0] = y[i];
        dd[i][0] = y[i];
    }
    for k in 1..4 {
        for i in k..4 {
            let alpha = dd[i][k - 1] - q[i - 1][k - 1];
            let diff = x[i - k] - x[i];
            q[i][k] = x[i] / diff * alpha;
            dd[i][k] = x[i - k] / diff * alpha;
        }
    }
    q[3][0] + q[3][1] + q[3][2] + q[3][3]
}

fn newton_quadratic(a: f64, b: f64, fa: f64, fb: f64, d: f64, fd: f64, k: usize) -> f64 {
    let divided_ab = (fb - fa) / (b - a);
    let divided_bd = (fd - fb) / (d - b);
    let second = (divided_bd - divided_ab) / (d - a);
    if second == 0.0 {
        return a - fa / divided_ab;
    }
    let mut r = if sign(second) * sign(fa) > 0.0 { a } else { b };
    for _ in 0..k {
        let polynomial = (second * (r - b) + divided_ab) * (r - a) + fa;
        let derivative = divided_ab + second * (2.0 * r - a - b);
        let next = r - polynomial / derivative;
        if !(a < next && next < b) {
            if a < r && r < b {
                return r;
            }
            return (a + b) / 2.0;
        }
        r = next;
    }
    r
}
