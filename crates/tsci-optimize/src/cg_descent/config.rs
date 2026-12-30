//! Validated settings for Hager–Zhang CG_DESCENT.

use crate::linesearch::HagerZhangConfig;

/// Wolfe policy used by [`CgDescentConfig`](super::CgDescentConfig).
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentMode};
/// let cfg = CgDescentConfig::default().with_mode(CgDescentMode::V3);
/// assert_eq!(cfg.mode(), CgDescentMode::V3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgDescentMode {
    /// Use the approximate Wolfe Hager–Zhang search (V2) on every outer iteration.
    V2,
    /// Start with strong Wolfe (V3), then switch permanently to V2 when equation (25) holds.
    V3,
}

/// Why a [`CgDescentConfig`] update was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentConfigError};
/// assert_eq!(
///     CgDescentConfig::default().with_max_iterations(0),
///     Err(CgDescentConfigError::ZeroMaxIterations)
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CgDescentConfigError {
    /// A floating-point tolerance or initial step is not finite.
    #[error("CG_DESCENT tolerances and initial step must be finite")]
    NonFinite,
    /// A gradient tolerance is negative.
    #[error("gradient tolerances must be nonnegative")]
    NegativeGradientTolerance,
    /// An initial step is not positive.
    #[error("the initial step must be positive")]
    InvalidInitialStep,
    /// The outer iteration limit is zero.
    #[error("the outer iteration limit must be at least one")]
    ZeroMaxIterations,
    /// A CG_DESCENT scalar parameter is outside its valid range.
    #[error("a CG_DESCENT scalar parameter is outside its valid range")]
    InvalidParameter,
}

/// Configuration of the Hager–Zhang nonlinear conjugate-gradient optimizer.
///
/// Defaults follow Hager and Zhang (2005), equations (7)–(9), and Hager and Zhang (2006),
/// §3–§4: V2, `epsilon=1e-6`, `Delta=0.7`, `omega=1e-3`, `eta=0.01`, `psi0=0.01`,
/// `psi1=0.1`, `psi2=2`, and `QuadStep=true`. Convergence uses
/// `||g||∞ <= max(1e-6, 1e-12 ||g0||∞)`. The default outer iteration limit is 1000.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentMode};
/// let cfg = CgDescentConfig::default()
///     .with_mode(CgDescentMode::V3)
///     .with_quad_step(false)
///     .with_max_iterations(500)?;
/// assert_eq!(cfg.mode(), CgDescentMode::V3);
/// assert!(!cfg.quad_step());
/// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgDescentConfig {
    pub(super) line_search: HagerZhangConfig,
    pub(super) epsilon: f64,
    pub(super) history_decay: f64,
    pub(super) omega: f64,
    pub(super) eta: f64,
    pub(super) psi0: f64,
    pub(super) psi1: f64,
    pub(super) psi2: f64,
    pub(super) quad_step: bool,
    pub(super) mode: CgDescentMode,
    pub(super) gradient_atol: f64,
    pub(super) gradient_rtol: f64,
    pub(super) max_iterations: usize,
    pub(super) initial_step: Option<f64>,
}

impl Default for CgDescentConfig {
    fn default() -> Self {
        Self {
            line_search: HagerZhangConfig::default(),
            epsilon: 1e-6,
            history_decay: 0.7,
            omega: 1e-3,
            eta: 0.01,
            psi0: 0.01,
            psi1: 0.1,
            psi2: 2.0,
            quad_step: true,
            mode: CgDescentMode::V2,
            gradient_atol: 1e-6,
            gradient_rtol: 1e-12,
            max_iterations: 1000,
            initial_step: None,
        }
    }
}

impl CgDescentConfig {
    /// Returns a copy using the requested Wolfe policy.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentMode};
    /// let cfg = CgDescentConfig::default().with_mode(CgDescentMode::V3);
    /// assert_eq!(cfg.mode(), CgDescentMode::V3);
    /// ```
    pub fn with_mode(mut self, mode: CgDescentMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns a copy with or without the I1 quadratic initial-step probe.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert!(!CgDescentConfig::default().with_quad_step(false).quad_step());
    /// ```
    pub fn with_quad_step(mut self, enabled: bool) -> Self {
        self.quad_step = enabled;
        self
    }

    /// Returns whether I1's quadratic initial-step probe is enabled.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert!(CgDescentConfig::default().quad_step());
    /// ```
    pub fn quad_step(&self) -> bool {
        self.quad_step
    }

    /// Returns the selected V2 or V3 search policy.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentMode};
    /// assert_eq!(CgDescentConfig::default().mode(), CgDescentMode::V2);
    /// ```
    pub fn mode(&self) -> CgDescentMode {
        self.mode
    }

    /// Returns a copy with another validated Hager–Zhang scalar-search configuration.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// # use tsci_optimize::linesearch::HagerZhangConfig;
    /// let line = HagerZhangConfig::default().with_max_evaluations(20)?;
    /// let cfg = CgDescentConfig::default().with_line_search(line);
    /// assert_eq!(cfg.line_search_config().max_evaluations(), 20);
    /// # Ok::<(), tsci_optimize::linesearch::HagerZhangConfigError>(())
    /// ```
    pub fn with_line_search(mut self, line_search: HagerZhangConfig) -> Self {
        self.line_search = line_search;
        self
    }

    /// Returns a copy with another nonnegative approximate-Wolfe value-error multiplier ε.
    ///
    /// The current accepted-objective history scales the allowance as `epsilon * C_k`.
    ///
    /// # Errors
    ///
    /// - [`CgDescentConfigError::NonFinite`] if `epsilon` is not finite,
    /// - [`CgDescentConfigError::InvalidParameter`] if `epsilon` is negative.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// let cfg = CgDescentConfig::default().with_epsilon(1e-5)?;
    /// assert_eq!(cfg.epsilon(), 1e-5);
    /// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
    /// ```
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, CgDescentConfigError> {
        if !epsilon.is_finite() {
            return Err(CgDescentConfigError::NonFinite);
        }
        if epsilon < 0.0 {
            return Err(CgDescentConfigError::InvalidParameter);
        }
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns the multiplier ε in the `epsilon * C_k` approximate-Wolfe allowance.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().epsilon(), 1e-6);
    /// ```
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns a copy using another history decay Δ, with `0 <= delta <= 1`.
    ///
    /// # Errors
    ///
    /// - [`CgDescentConfigError::NonFinite`] if `delta` is not finite,
    /// - [`CgDescentConfigError::InvalidParameter`] unless `0 <= delta <= 1`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// let cfg = CgDescentConfig::default().with_history_decay(0.5)?;
    /// assert_eq!(cfg.history_decay(), 0.5);
    /// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
    /// ```
    pub fn with_history_decay(mut self, delta: f64) -> Result<Self, CgDescentConfigError> {
        if !delta.is_finite() {
            return Err(CgDescentConfigError::NonFinite);
        }
        if !(0.0 <= delta && delta <= 1.0) {
            return Err(CgDescentConfigError::InvalidParameter);
        }
        self.history_decay = delta;
        Ok(self)
    }

    /// Returns the objective-history decay Δ.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().history_decay(), 0.7);
    /// ```
    pub fn history_decay(&self) -> f64 {
        self.history_decay
    }

    /// Returns a copy with another V3-to-V2 switch multiplier ω in `[0, 1]`.
    ///
    /// V3 switches permanently to V2 when the accepted objective change is no larger than
    /// `omega * C_k`.
    ///
    /// # Errors
    ///
    /// - [`CgDescentConfigError::NonFinite`] if `omega` is not finite,
    /// - [`CgDescentConfigError::InvalidParameter`] unless `0 <= omega <= 1`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// let cfg = CgDescentConfig::default().with_switch_tolerance(0.01)?;
    /// assert_eq!(cfg.switch_tolerance(), 0.01);
    /// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
    /// ```
    pub fn with_switch_tolerance(mut self, omega: f64) -> Result<Self, CgDescentConfigError> {
        if !omega.is_finite() {
            return Err(CgDescentConfigError::NonFinite);
        }
        if !(0.0 <= omega && omega <= 1.0) {
            return Err(CgDescentConfigError::InvalidParameter);
        }
        self.omega = omega;
        Ok(self)
    }

    /// Returns the V3-to-V2 switch multiplier ω.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().switch_tolerance(), 1e-3);
    /// ```
    pub fn switch_tolerance(&self) -> f64 {
        self.omega
    }

    /// Returns a copy with another positive Hager–Zhang direction safeguard η.
    ///
    /// # Errors
    ///
    /// - [`CgDescentConfigError::NonFinite`] if `eta` is not finite,
    /// - [`CgDescentConfigError::InvalidParameter`] unless `eta` is positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// let cfg = CgDescentConfig::default().with_direction_eta(0.02)?;
    /// assert_eq!(cfg.direction_eta(), 0.02);
    /// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
    /// ```
    pub fn with_direction_eta(mut self, eta: f64) -> Result<Self, CgDescentConfigError> {
        if !eta.is_finite() {
            return Err(CgDescentConfigError::NonFinite);
        }
        if eta <= 0.0 {
            return Err(CgDescentConfigError::InvalidParameter);
        }
        self.eta = eta;
        Ok(self)
    }

    /// Returns the direction safeguard parameter η.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().direction_eta(), 0.01);
    /// ```
    pub fn direction_eta(&self) -> f64 {
        self.eta
    }

    /// Returns a copy with I0/I1/I2 initial-step parameters in their paper ranges:
    /// `0 < psi0 < 1`, `0 < psi1 < 1`, and `psi2 > 1`.
    ///
    /// # Errors
    ///
    /// - [`CgDescentConfigError::NonFinite`] if any parameter is not finite,
    /// - [`CgDescentConfigError::InvalidParameter`] unless the parameters are in the ranges above.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// let cfg = CgDescentConfig::default().with_initial_step_parameters(0.02, 0.2, 3.0)?;
    /// assert_eq!(cfg.initial_step_parameters(), (0.02, 0.2, 3.0));
    /// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
    /// ```
    pub fn with_initial_step_parameters(
        mut self,
        psi0: f64,
        psi1: f64,
        psi2: f64,
    ) -> Result<Self, CgDescentConfigError> {
        if !(psi0.is_finite() && psi1.is_finite() && psi2.is_finite()) {
            return Err(CgDescentConfigError::NonFinite);
        }
        if !(0.0 < psi0 && psi0 < 1.0 && 0.0 < psi1 && psi1 < 1.0 && psi2 > 1.0) {
            return Err(CgDescentConfigError::InvalidParameter);
        }
        self.psi0 = psi0;
        self.psi1 = psi1;
        self.psi2 = psi2;
        Ok(self)
    }

    /// Returns the I0/I1/I2 initial-step parameters ψ₀, ψ₁, and ψ₂.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().initial_step_parameters(), (0.01, 0.1, 2.0));
    /// ```
    pub fn initial_step_parameters(&self) -> (f64, f64, f64) {
        (self.psi0, self.psi1, self.psi2)
    }

    /// Returns a copy with another positive outer iteration limit.
    ///
    /// # Errors
    ///
    /// Returns [`CgDescentConfigError::ZeroMaxIterations`] if `max_iterations` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().with_max_iterations(25)?.max_iterations(), 25);
    /// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
    /// ```
    pub fn with_max_iterations(
        mut self,
        max_iterations: usize,
    ) -> Result<Self, CgDescentConfigError> {
        if max_iterations == 0 {
            return Err(CgDescentConfigError::ZeroMaxIterations);
        }
        self.max_iterations = max_iterations;
        Ok(self)
    }

    /// Returns the outer iteration limit.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().max_iterations(), 1000);
    /// ```
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Returns a copy with absolute and relative infinity-norm gradient tolerances.
    ///
    /// The stop test is `||g||∞ <= max(atol, rtol * ||g0||∞)`.
    ///
    /// # Errors
    ///
    /// - [`CgDescentConfigError::NonFinite`] if either tolerance is not finite,
    /// - [`CgDescentConfigError::NegativeGradientTolerance`] if either is negative.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// let cfg = CgDescentConfig::default().with_gradient_tolerances(1e-7, 1e-10)?;
    /// assert_eq!(cfg.gradient_tolerances(), (1e-7, 1e-10));
    /// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
    /// ```
    pub fn with_gradient_tolerances(
        mut self,
        atol: f64,
        rtol: f64,
    ) -> Result<Self, CgDescentConfigError> {
        if !(atol.is_finite() && rtol.is_finite()) {
            return Err(CgDescentConfigError::NonFinite);
        }
        if atol < 0.0 || rtol < 0.0 {
            return Err(CgDescentConfigError::NegativeGradientTolerance);
        }
        self.gradient_atol = atol;
        self.gradient_rtol = rtol;
        Ok(self)
    }

    /// Returns the absolute and relative gradient tolerances.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().gradient_tolerances(), (1e-6, 1e-12));
    /// ```
    pub fn gradient_tolerances(&self) -> (f64, f64) {
        (self.gradient_atol, self.gradient_rtol)
    }

    /// Returns a copy with an optional positive initial trial for the first line search.
    ///
    /// Later line searches use I1 or I2. Pass `None` to use I0's formula.
    ///
    /// # Errors
    ///
    /// - [`CgDescentConfigError::NonFinite`] if `initial_step` is not finite,
    /// - [`CgDescentConfigError::InvalidInitialStep`] if it is not positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// let cfg = CgDescentConfig::default().with_initial_step(Some(0.25))?;
    /// assert_eq!(cfg.initial_step(), Some(0.25));
    /// # Ok::<(), tsci_optimize::cg_descent::CgDescentConfigError>(())
    /// ```
    pub fn with_initial_step(
        mut self,
        initial_step: Option<f64>,
    ) -> Result<Self, CgDescentConfigError> {
        if let Some(alpha) = initial_step {
            if !alpha.is_finite() {
                return Err(CgDescentConfigError::NonFinite);
            }
            if alpha <= 0.0 {
                return Err(CgDescentConfigError::InvalidInitialStep);
            }
        }
        self.initial_step = initial_step;
        Ok(self)
    }

    /// Returns the user-supplied initial trial, if present.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().initial_step(), None);
    /// ```
    pub fn initial_step(&self) -> Option<f64> {
        self.initial_step
    }

    /// Returns the configured scalar Hager–Zhang search settings.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg_descent::CgDescentConfig;
    /// assert_eq!(CgDescentConfig::default().line_search_config().delta(), 0.1);
    /// ```
    pub fn line_search_config(&self) -> &HagerZhangConfig {
        &self.line_search
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paper_parameters_are_defaults_and_builder_values_are_validated() {
        let cfg = CgDescentConfig::default();
        assert_eq!(cfg.epsilon(), 1e-6);
        assert_eq!(cfg.history_decay(), 0.7);
        assert_eq!(cfg.switch_tolerance(), 1e-3);
        assert_eq!(cfg.direction_eta(), 0.01);
        assert_eq!(cfg.initial_step_parameters(), (0.01, 0.1, 2.0));

        assert_eq!(
            cfg.with_epsilon(-1.0),
            Err(CgDescentConfigError::InvalidParameter)
        );
        assert_eq!(
            cfg.with_history_decay(1.1),
            Err(CgDescentConfigError::InvalidParameter)
        );
        assert_eq!(
            cfg.with_direction_eta(0.0),
            Err(CgDescentConfigError::InvalidParameter)
        );
        assert_eq!(
            cfg.with_initial_step_parameters(0.01, 0.0, 2.0),
            Err(CgDescentConfigError::InvalidParameter)
        );
    }
}
