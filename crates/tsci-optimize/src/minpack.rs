//! Shared dense MINPACK-style kernels for nonlinear least squares and root finding.
//!
//! Algorithm and driver behavior follow SciPy v1.16.3, `scipy/optimize/__minpack.c`
//! (`lmdif`, `lmder`, `hybrd`, `hybrj`, `dogleg`) and its Python wrappers at
//! commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`. The implementation is
//! written in Rust around colmat's QR decompositions and solves; the packed
//! MINPACK `qrfac`/`qrsolv` representation is not copied. The solver state
//! reuses these residual, Jacobian, norm and trust-region helpers.
//!
//! MINPACK's notice is in `LICENSE-NOTICE-minpack`; SciPy's BSD-3-Clause text
//! is in `LICENSE-BSD-3-Clause-scipy`.

use colmat::linalg::jacobi::JacobiRotation;
use colmat::linalg::matmul::matmul;
use colmat::linalg::solvers::{ColPivQr, SolveLstsq};
use colmat::mat::{Mat, MatMut, MatRef};
use colmat::prelude::ReborrowMut;
use colmat::{Accum, Par};

use crate::least_squares::{Error, LeastSquaresStatus, Options, Report, XScale};

const EPS: f64 = f64::EPSILON;
pub(crate) type JacobianCallback<'a> = &'a mut dyn FnMut(&[f64]) -> Vec<f64>;

#[derive(Clone, Copy)]
pub(crate) enum Api {
    LeastSquares,
    Leastsq,
}

pub(crate) fn lm<F>(
    fun: &mut F,
    jac_fun: Option<JacobianCallback<'_>>,
    x0: &[f64],
    options: &Options,
    api: Api,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    lm_with_diag(fun, jac_fun, x0, options, api, None)
}

pub(crate) fn lm_with_final_jacobian<F>(
    fun: &mut F,
    jac_fun: Option<JacobianCallback<'_>>,
    x0: &[f64],
    options: &Options,
    api: Api,
) -> Result<(Report, Option<Vec<f64>>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    lm_with_diag_and_jacobian(fun, jac_fun, x0, options, api, None)
}

pub(crate) fn finite_difference_jacobian_at<F>(
    fun: &mut F,
    x: &[f64],
    f0: &[f64],
    epsfcn: f64,
) -> Result<Vec<f64>, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let sqrt_eps = epsfcn.max(EPS).sqrt();
    let mut dummy_evals = 0usize;
    match finite_difference_jacobian(
        fun,
        x,
        f0,
        sqrt_eps,
        Api::LeastSquares,
        &mut dummy_evals,
        None,
    )? {
        Some(jac) => Ok(jac),
        None => Err(Error::NonFiniteResult),
    }
}

pub(crate) fn lm_with_diag<F>(
    fun: &mut F,
    jac_fun: Option<JacobianCallback<'_>>,
    x0: &[f64],
    options: &Options,
    api: Api,
    minpack_diag: Option<&[f64]>,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    lm_with_diag_and_jacobian(fun, jac_fun, x0, options, api, minpack_diag).map(|(rep, _)| rep)
}

fn lm_with_diag_and_jacobian<F>(
    fun: &mut F,
    mut jac_fun: Option<JacobianCallback<'_>>,
    x0: &[f64],
    options: &Options,
    api: Api,
    minpack_diag: Option<&[f64]>,
) -> Result<(Report, Option<Vec<f64>>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let analytic_jac = jac_fun.is_some();
    validate_options(x0, options, analytic_jac, api)?;
    if minpack_diag.is_some_and(|diag| {
        diag.len() != x0.len() || diag.iter().any(|value| !value.is_finite() || *value <= 0.0)
    }) {
        return Err(Error::InvalidOption(
            "diag must contain n positive finite scales",
        ));
    }

    let mut x = x0.to_vec();
    let mut residual = eval_residual(fun, &x, None)?;
    let m = residual.len();
    let n = x.len();
    if m < n {
        return Err(Error::TooFewResiduals {
            residuals: m,
            variables: n,
        });
    }

    let mut function_evaluations = 1usize;
    let mut nfev = 1usize;
    let mut njev = 0usize;
    let mut total_jacobians = 0usize;
    let mut damping = 0.0;
    let mut scales = minpack_diag
        .map(<[f64]>::to_vec)
        .or_else(|| match &options.x_scale {
            XScale::Fixed(scale) => Some(scale.iter().map(|v| 1.0 / v).collect::<Vec<_>>()),
            XScale::Default | XScale::Jacobian => None,
        });
    let mut delta = 0.0;
    let mut xnorm = 0.0;
    let max_nfev = options.max_nfev.unwrap_or_else(|| match api {
        Api::LeastSquares => 100 * n.max(1),
        Api::Leastsq if analytic_jac => 100 * (n + 1),
        Api::Leastsq => 200 * (n + 1),
    });
    let max_uses_total = matches!(api, Api::Leastsq);
    let epsfcn = options.epsfcn.max(EPS);
    let sqrt_eps = epsfcn.sqrt();
    let mut fnorm = norm2(&residual);

    // A zero residual is stationary for every finite Jacobian, so an explicit
    // callback budget of one can still report a completed solution.
    if options.max_nfev.is_some() && fnorm == 0.0 {
        return Ok((
            report(
                x,
                residual,
                Some(0.0),
                api,
                EvaluationCounts {
                    nfev,
                    njev,
                    function_evaluations,
                    jacobian_evaluations: total_jacobians,
                },
                LeastSquaresStatus::Gtol,
            )?,
            None,
        ));
    }

    loop {
        let jac = if let Some(jac_fn) = jac_fun.as_deref_mut() {
            njev += 1;
            let values = jac_fn(&x);
            validate_jacobian(values, m, n)?
        } else {
            match finite_difference_jacobian(
                fun,
                &x,
                &residual,
                sqrt_eps,
                api,
                &mut function_evaluations,
                options.max_nfev,
            )? {
                Some(jac) => jac,
                None => {
                    return Ok((
                        report(
                            x,
                            residual,
                            None,
                            api,
                            EvaluationCounts {
                                nfev,
                                njev,
                                function_evaluations,
                                jacobian_evaluations: total_jacobians,
                            },
                            LeastSquaresStatus::MaxNfev,
                        )?,
                        None,
                    ));
                }
            }
        };
        total_jacobians += 1;

        let factor = factor_jacobian(&jac, m, n, &residual);
        let column_norms = factor.column_norms.clone();
        if let Some(scale) = scales.as_mut() {
            if matches!(options.x_scale, XScale::Default | XScale::Jacobian)
                && minpack_diag.is_none()
            {
                // Only the initial scale replaces a zero norm by one (below).
                for j in 0..n {
                    scale[j] = scale[j].max(column_norms[j]);
                }
            }
        } else {
            scales = Some(
                column_norms
                    .iter()
                    .map(|&v| if v == 0.0 { 1.0 } else { v })
                    .collect(),
            );
        }
        let diag = scales.as_deref().unwrap_or(&[]);
        if total_jacobians == 1 {
            xnorm = scaled_norm(&x, diag);
            delta = options.factor * xnorm;
            if delta == 0.0 {
                delta = options.factor;
            }
        }

        let gnorm = factor.gradient_norm(fnorm);
        if !gnorm.is_finite() {
            return Err(Error::NonFiniteResult);
        }
        let gradient = transpose_matvec(&jac, m, n, &residual);
        let optimality = norm_inf(&gradient);
        if gnorm <= options.gtol {
            return Ok((
                report(
                    x,
                    residual,
                    Some(optimality),
                    api,
                    EvaluationCounts {
                        nfev,
                        njev,
                        function_evaluations,
                        jacobian_evaluations: total_jacobians,
                    },
                    LeastSquaresStatus::Gtol,
                )?,
                Some(jac),
            ));
        }

        loop {
            if options
                .max_nfev
                .is_some_and(|max_nfev| function_evaluations >= max_nfev)
            {
                return Ok((
                    report(
                        x,
                        residual,
                        Some(optimality),
                        api,
                        EvaluationCounts {
                            nfev,
                            njev,
                            function_evaluations,
                            jacobian_evaluations: total_jacobians,
                        },
                        LeastSquaresStatus::MaxNfev,
                    )?,
                    Some(jac),
                ));
            }

            let step = lmpar_step(&factor, diag, delta, damping)?;
            damping = step.damping;
            let p = step.p;
            let pnorm = scaled_norm(&p, diag);
            // MINPACK's `iter == 1`: every trial before the first accepted step.
            if total_jacobians == 1 {
                delta = delta.min(pnorm);
            }

            let mut candidate = x.clone();
            for j in 0..n {
                candidate[j] += p[j];
            }
            let new_residual = eval_residual(fun, &candidate, Some(m))?;
            function_evaluations += 1;
            nfev += 1;
            let new_norm = norm2(&new_residual);
            let actred = if 0.1 * new_norm < fnorm {
                1.0 - (new_norm / fnorm).powi(2)
            } else {
                -1.0
            };

            let jp = matvec(&jac, m, n, &p);
            let temp1 = norm2(&jp) / fnorm;
            let temp2 = damping.sqrt() * pnorm / fnorm;
            let prered = temp1 * temp1 + temp2 * temp2 / 0.5;
            let dirder = -(temp1 * temp1 + temp2 * temp2);
            let ratio = if prered != 0.0 { actred / prered } else { 0.0 };
            if ratio <= 0.25 {
                let mut shrink = if actred < 0.0 {
                    (0.5 * dirder) / (dirder + 0.5 * actred)
                } else {
                    0.5
                };
                if 0.1 * new_norm >= fnorm || shrink < 0.1 {
                    shrink = 0.1;
                }
                delta = shrink * delta.min(pnorm / 0.1);
                damping /= shrink;
            } else if damping == 0.0 || ratio >= 0.75 {
                delta = pnorm / 0.5;
                damping *= 0.5;
            }

            let accepted = ratio >= 1e-4;
            if accepted {
                x = candidate;
                residual = new_residual;
                fnorm = new_norm;
                xnorm = scaled_norm(&x, diag);
            }

            // This exact test establishes stationarity without requiring a
            // new Jacobian or spending another residual callback.
            if options.max_nfev.is_some() && accepted && fnorm == 0.0 {
                return Ok((
                    report(
                        x,
                        residual,
                        Some(0.0),
                        api,
                        EvaluationCounts {
                            nfev,
                            njev,
                            function_evaluations,
                            jacobian_evaluations: total_jacobians,
                        },
                        LeastSquaresStatus::Gtol,
                    )?,
                    None,
                ));
            }

            let ftol_satisfied =
                actred.abs() <= options.ftol && prered <= options.ftol && 0.5 * ratio <= 1.0;
            let xtol_satisfied = delta <= options.xtol * xnorm;
            let step_status = match (ftol_satisfied, xtol_satisfied) {
                (true, true) => Some(LeastSquaresStatus::FtolAndXtol),
                (true, false) => Some(LeastSquaresStatus::Ftol),
                (false, true) => Some(LeastSquaresStatus::Xtol),
                (false, false) => None,
            };
            let count = if max_uses_total {
                function_evaluations
            } else {
                nfev
            };
            let precision_status =
                precision_limited_status(actred, prered, ratio, delta, xnorm, gnorm);
            // `lmdif`/`lmder` set code 5 first and let 6, 7 and 8 override it.
            // An explicit limit also counts finite-difference probes.
            let budget_spent =
                count >= max_nfev || options.max_nfev.is_some() && function_evaluations >= max_nfev;
            let status = step_status
                .or(precision_status)
                .or_else(|| budget_spent.then_some(LeastSquaresStatus::MaxNfev));
            if let Some(status) = status {
                let (final_optimality, final_jac) = if accepted && matches!(api, Api::LeastSquares)
                {
                    result_optimality(
                        fun,
                        &mut jac_fun,
                        &x,
                        &residual,
                        sqrt_eps,
                        &mut function_evaluations,
                        options.max_nfev,
                    )?
                } else if !accepted {
                    (Some(optimality), Some(jac))
                } else {
                    (Some(optimality), None)
                };
                return Ok((
                    report(
                        x,
                        residual,
                        final_optimality,
                        api,
                        EvaluationCounts {
                            nfev,
                            njev,
                            function_evaluations,
                            jacobian_evaluations: total_jacobians,
                        },
                        status,
                    )?,
                    final_jac,
                ));
            }
            if ratio >= 1e-4 {
                break;
            }
        }
    }
}

fn validate_options(
    x0: &[f64],
    options: &Options,
    analytic_jac: bool,
    api: Api,
) -> Result<(), Error> {
    if x0.is_empty() {
        return Err(Error::EmptyX0);
    }
    for (i, &v) in x0.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonFiniteInput { index: i });
        }
    }
    for (name, value) in [
        ("ftol", options.ftol),
        ("xtol", options.xtol),
        ("gtol", options.gtol),
        ("epsfcn", options.epsfcn),
        ("factor", options.factor),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(Error::InvalidOption(name));
        }
    }
    if options.factor == 0.0 {
        return Err(Error::InvalidOption("factor"));
    }
    if options.max_nfev == Some(0) {
        return Err(Error::InvalidOption("max_nfev"));
    }
    if matches!(api, Api::LeastSquares)
        && (options.ftol < EPS || options.xtol < EPS || options.gtol < EPS)
    {
        return Err(Error::InvalidOption(
            "least_squares tolerances must exceed machine epsilon",
        ));
    }
    if let XScale::Fixed(scale) = &options.x_scale {
        if scale.len() != x0.len() {
            return Err(Error::InvalidOption("x_scale length"));
        }
        if scale.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(Error::InvalidOption(
                "x_scale entries must be positive and finite",
            ));
        }
    }
    let _ = analytic_jac;
    Ok(())
}

fn eval_residual<F>(fun: &mut F, x: &[f64], expected: Option<usize>) -> Result<Vec<f64>, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    if let Some(index) = x.iter().position(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput { index });
    }
    validate_residual(fun(x), expected, x.len())
}

fn validate_residual(
    residual: Vec<f64>,
    expected: Option<usize>,
    variables: usize,
) -> Result<Vec<f64>, Error> {
    if let Some(expected) = expected
        && residual.len() != expected
    {
        return Err(Error::ResidualDimension {
            expected,
            actual: residual.len(),
        });
    }
    if residual.is_empty() {
        return Err(Error::TooFewResiduals {
            residuals: 0,
            variables,
        });
    }
    if let Some(index) = residual.iter().position(|v| !v.is_finite()) {
        return Err(Error::NonFiniteResidual { index });
    }
    Ok(residual)
}

fn validate_jacobian(jac: Vec<f64>, rows: usize, cols: usize) -> Result<Vec<f64>, Error> {
    let expected = rows * cols;
    if jac.len() != expected {
        return Err(Error::JacobianDimension {
            expected,
            actual: jac.len(),
        });
    }
    if let Some(index) = jac.iter().position(|v| !v.is_finite()) {
        return Err(Error::NonFiniteJacobian { index });
    }
    Ok(jac)
}

fn finite_difference_jacobian<F>(
    fun: &mut F,
    x: &[f64],
    f0: &[f64],
    sqrt_eps: f64,
    api: Api,
    function_evaluations: &mut usize,
    max_function_evaluations: Option<usize>,
) -> Result<Option<Vec<f64>>, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let (m, n) = (f0.len(), x.len());
    if max_function_evaluations.is_some_and(|max| n > max.saturating_sub(*function_evaluations)) {
        return Ok(None);
    }
    let mut jac = vec![0.0; m * n];
    let mut perturbed = x.to_vec();
    for j in 0..n {
        let h = match api {
            Api::LeastSquares => {
                let sign = if x[j] < 0.0 { -1.0 } else { 1.0 };
                sqrt_eps * sign * x[j].abs().max(1.0)
            }
            Api::Leastsq => {
                let step = sqrt_eps * x[j].abs();
                if step == 0.0 {
                    sqrt_eps
                } else {
                    step
                }
            }
        };
        perturbed[j] = x[j] + h;
        let denominator = match api {
            Api::LeastSquares => perturbed[j] - x[j],
            Api::Leastsq => h,
        };
        if denominator == 0.0 {
            return Err(Error::InvalidOption(
                "finite-difference probe rounded to the input value",
            ));
        }
        let values = eval_residual(fun, &perturbed, Some(m))?;
        *function_evaluations += 1;
        for i in 0..m {
            jac[i + j * m] = (values[i] - f0[i]) / denominator;
        }
        perturbed[j] = x[j];
    }
    Ok(Some(validate_jacobian(jac, m, n)?))
}

fn precision_limited_status(
    actred: f64,
    prered: f64,
    ratio: f64,
    delta: f64,
    xnorm: f64,
    gradient_norm: f64,
) -> Option<LeastSquaresStatus> {
    let mut status = None;
    if actred.abs() <= EPS && prered <= EPS && 0.5 * ratio <= 1.0 {
        status = Some(LeastSquaresStatus::FtolTooSmall);
    }
    if delta <= EPS * xnorm {
        status = Some(LeastSquaresStatus::XtolTooSmall);
    }
    if gradient_norm <= EPS {
        status = Some(LeastSquaresStatus::GtolTooSmall);
    }
    status
}

fn result_optimality<F>(
    fun: &mut F,
    jac_fun: &mut Option<JacobianCallback<'_>>,
    x: &[f64],
    residual: &[f64],
    sqrt_eps: f64,
    function_evaluations: &mut usize,
    max_function_evaluations: Option<usize>,
) -> Result<(Option<f64>, Option<Vec<f64>>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    if max_function_evaluations.is_some() && norm2(residual) == 0.0 {
        return Ok((Some(0.0), None));
    }
    let m = residual.len();
    let n = x.len();
    let jac = if let Some(jac_fun) = jac_fun.as_mut() {
        validate_jacobian(jac_fun(x), m, n)?
    } else {
        match finite_difference_jacobian(
            fun,
            x,
            residual,
            sqrt_eps,
            Api::LeastSquares,
            function_evaluations,
            max_function_evaluations,
        )? {
            Some(jac) => jac,
            None => return Ok((None, None)),
        }
    };
    let opt = norm_inf(&transpose_matvec(&jac, m, n, residual));
    Ok((Some(opt), Some(jac)))
}

struct LmFactor {
    /// Upper triangle of the pivoted QR factorization, with `J[:, permutation] = Q R`.
    r: Mat<f64>,
    /// `Qᵀ f` for the first `n` rows of the transformed residual.
    qtf: Vec<f64>,
    /// MINPACK-style pivot order: pivot position to original variable index.
    permutation: Vec<usize>,
    /// Original Jacobian column norms.
    column_norms: Vec<f64>,
}

/// Splits a positive finite nonzero `f64` into `(mantissa, exp)` with
/// `mantissa in [1.0, 2.0)` and `x == mantissa * 2^exp` exactly.
fn split_exp2(x: f64) -> (f64, i32) {
    debug_assert!(x.is_finite() && x > 0.0);
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if raw_exp != 0 {
        let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
        (mantissa, raw_exp - 1023)
    } else {
        // Normalize subnormals bit-exactly by multiplying by 2^54.
        let normalized = x * f64::from_bits((1023u64 + 54) << 52);
        let nbits = normalized.to_bits();
        let nexp = ((nbits >> 52) & 0x7ff) as i32;
        let mantissa = f64::from_bits((nbits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
        (mantissa, nexp - 1023 - 54)
    }
}

/// Multiplies `x` by `2^exp` without intermediate overflow, underflow, or
/// subnormal double-rounding.
fn scale_exp2(mut x: f64, mut exp: i32) -> f64 {
    if !x.is_finite() || x == 0.0 || exp == 0 {
        return x;
    }
    let pow2_pos_512 = f64::from_bits((1023u64 + 512) << 52);
    let pow2_neg_512 = f64::from_bits((1023u64 - 512) << 52);
    while exp > 1023 {
        x *= pow2_pos_512;
        exp -= 512;
        if !x.is_finite() {
            return x;
        }
    }
    while exp < -1022 {
        x *= pow2_neg_512;
        exp += 512;
        if x == 0.0 {
            return x;
        }
    }
    x * f64::from_bits(((exp + 1023) as u64) << 52)
}

impl LmFactor {
    /// Computes `(R D⁻¹)ᵀ rhs` via `colmat::linalg::matmul`, where `D = diag(col_scales)`.
    ///
    /// Normalizing each nonzero `rhs[i]` and each active column of upper-triangular
    /// `R` by exact powers of two before multiplying avoids intermediate overflow or
    /// underflow in both `Rᵀ rhs` and `R D⁻¹` across arbitrary scale combinations,
    /// while preserving IEEE-754 non-finite propagation. Columns with a zero scale
    /// map to zero.
    fn scaled_r_transpose_mul(&self, col_scales: &[f64], rhs: &[f64]) -> Vec<f64> {
        let n = self.permutation.len();
        let all_finite = rhs.iter().all(|v| v.is_finite())
            && col_scales.iter().enumerate().all(|(j, &scale)| {
                scale == 0.0
                    || (scale.is_finite()
                        && scale > 0.0
                        && (0..=j).all(|i| self.r[(i, j)].is_finite()))
            });

        let mut scaled_r = Mat::<f64>::zeros(n, n);
        let mut scaled_rhs = vec![0.0; n];
        let mut col_post_scale: Vec<Option<(f64, i32)>> = vec![None; n];

        if !all_finite {
            scaled_rhs.copy_from_slice(rhs);
            for (j, &scale) in col_scales.iter().enumerate() {
                if scale == 0.0 {
                    continue;
                }
                for i in 0..=j {
                    scaled_r[(i, j)] = self.r[(i, j)] / scale;
                }
            }
        } else {
            let mut rhs_exp = vec![0i32; n];
            for i in 0..n {
                if rhs[i] != 0.0 {
                    let (mantissa, exp) = split_exp2(rhs[i].abs());
                    scaled_rhs[i] = mantissa.copysign(rhs[i]);
                    rhs_exp[i] = exp;
                }
            }
            for (j, &scale) in col_scales.iter().enumerate() {
                if scale == 0.0 {
                    continue;
                }
                let mut max_prod_exp: Option<i32> = None;
                for i in 0..=j {
                    let entry = self.r[(i, j)];
                    if entry != 0.0 && rhs[i] != 0.0 {
                        let (_, entry_exp) = split_exp2(entry.abs());
                        let prod_exp = entry_exp + rhs_exp[i];
                        max_prod_exp = Some(max_prod_exp.map_or(prod_exp, |m| m.max(prod_exp)));
                    }
                }
                if let Some(pivot_exp) = max_prod_exp {
                    for i in 0..=j {
                        let entry = self.r[(i, j)];
                        if entry != 0.0 && rhs[i] != 0.0 {
                            scaled_r[(i, j)] = scale_exp2(entry, rhs_exp[i] - pivot_exp);
                        }
                    }
                    let (scale_mantissa, scale_exp) = split_exp2(scale);
                    col_post_scale[j] = Some((scale_mantissa, pivot_exp - scale_exp));
                }
            }
        }

        let mut product = vec![0.0; n];
        matmul(
            MatMut::from_column_major_slice_mut(&mut product, n, 1),
            Accum::Replace,
            scaled_r.as_ref().transpose(),
            MatRef::from_column_major_slice(&scaled_rhs, n, 1),
            1.0,
            Par::Seq,
        );
        for (entry, post) in product.iter_mut().zip(col_post_scale) {
            if let Some((scale_mantissa, net_exp)) = post {
                *entry = scale_exp2(*entry / scale_mantissa, net_exp);
            }
        }
        product
    }

    fn gradient_norm(&self, fnorm: f64) -> f64 {
        if fnorm == 0.0 {
            return 0.0;
        }
        if !fnorm.is_finite() {
            return f64::NAN;
        }
        let mut col_scales = Vec::with_capacity(self.permutation.len());
        for &column in &self.permutation {
            let colnorm = self.column_norms[column];
            if !colnorm.is_finite() {
                return f64::NAN;
            }
            col_scales.push(colnorm);
        }
        let scaled_qtf: Vec<f64> = self.qtf.iter().map(|&q| q / fnorm).collect();
        norm_inf(&self.scaled_r_transpose_mul(&col_scales, &scaled_qtf))
    }
}

fn factor_jacobian(jac: &[f64], m: usize, n: usize, residual: &[f64]) -> LmFactor {
    let a = MatRef::from_column_major_slice(jac, m, n);
    let qr = a.col_piv_qr(Par::Seq);
    let q = qr.compute_thin_Q(Par::Seq);
    let r = qr.thin_R().to_owned();
    let mut qtf = vec![0.0; n];
    matmul(
        MatMut::from_column_major_slice_mut(&mut qtf, n, 1),
        Accum::Replace,
        q.as_ref().transpose(),
        MatRef::from_column_major_slice(residual, m, 1),
        1.0,
        Par::Seq,
    );
    let permutation = qr.P().arrays().0.to_vec();
    LmFactor {
        r,
        qtf,
        permutation,
        column_norms: column_norms(jac, m, n),
    }
}

struct LmStep {
    /// The negative LM solution, ready to add to `x`.
    p: Vec<f64>,
    damping: f64,
}

/// The damped linear least-squares problem `min ||[R; D] y - [qtf; 0]||` with
/// `D = diag(damping_rows)`, everything in the pivoted variable order.
///
/// The damping may be many orders larger or smaller than `R`. Householder QR
/// keeps the small rows only with column pivoting and the rows in decreasing
/// order of size (Cox and Higham, 1998); with large damping rows below `R` it
/// rounds `R` away (#307).
struct DampedSolve {
    y: Vec<f64>,
    qr: ColPivQr<f64>,
}

impl DampedSolve {
    fn new(r: MatRef<'_, f64>, damping_rows: &[f64], qtf: &[f64]) -> Self {
        let n = damping_rows.len();
        // Rows below `n` are the damping rows. Size is the largest entry; rows of
        // equal size keep `R` first.
        let size: Vec<f64> = (0..n)
            .map(|i| (i..n).fold(0.0, |max, j| f64::max(max, r[(i, j)].abs())))
            .chain(damping_rows.iter().map(|d| d.abs()))
            .collect();
        let mut order: Vec<usize> = (0..2 * n).collect();
        order.sort_by(|&a, &b| size[b].total_cmp(&size[a]));

        let mut augmented = Mat::<f64>::zeros(2 * n, n);
        let mut rhs = vec![0.0; 2 * n];
        for (row, &source) in order.iter().enumerate() {
            if source < n {
                for j in source..n {
                    augmented[(row, j)] = r[(source, j)];
                }
                rhs[row] = qtf[source];
            } else {
                augmented[(row, source - n)] = damping_rows[source - n];
            }
        }
        let qr = augmented.col_piv_qr(Par::Seq);
        let mut rhs_matrix = MatMut::from_column_major_slice_mut(&mut rhs, 2 * n, 1);
        qr.solve_lstsq_in_place(&mut rhs_matrix, Par::Seq);
        // `SolveLstsq` applies the inverse pivot internally, so the leading rows are
        // already in the column order of the augmented matrix.
        rhs.truncate(n);
        Self { y: rhs, qr }
    }

    /// `sqrt(cᵀ (RᵀR + D²)⁻¹ c)`, the norm in MINPACK's Newton correction of `par`.
    fn inverse_norm(&self, c: &[f64]) -> f64 {
        // The pivoted factor has SᵀS = Pᵀ (RᵀR + D²) P, so solve Sᵀ w = Pᵀ c.
        let mut w: Vec<f64> = self.qr.P().arrays().0.iter().map(|&j| c[j]).collect();
        let n = w.len();
        let mut w_matrix = MatMut::from_column_major_slice_mut(&mut w, n, 1);
        self.qr
            .thin_R()
            .transpose()
            .solve_lower_triangular_in_place(&mut w_matrix, Par::Seq);
        norm2(&w)
    }
}

/// MINPACK's `lmpar` bracket, acceptance test and Newton correction. The QR factors and each
/// damped least-squares solve use colmat; the `qrsolv`-equivalent damping factor is the upper
/// triangle of [`DampedSolve`]'s pivoted QR of `[R; sqrt(par) D P]`.
fn lmpar_step(
    factor: &LmFactor,
    diag: &[f64],
    delta: f64,
    current_damping: f64,
) -> Result<LmStep, Error> {
    let n = factor.permutation.len();
    let r = &factor.r;
    let perm = &factor.permutation;

    // Solve the leading nonsingular triangular block, as MINPACK does for rank deficiency.
    let nsing = (0..n).find(|&j| r[(j, j)] == 0.0).unwrap_or(n);
    let mut pivoted_gn = vec![0.0; n];
    if nsing > 0 {
        pivoted_gn[..nsing].copy_from_slice(&factor.qtf[..nsing]);
        let upper = r.as_ref().submatrix(0, 0, nsing, nsing);
        let mut rhs = MatMut::from_column_major_slice_mut(&mut pivoted_gn[..nsing], nsing, 1);
        upper.solve_upper_triangular_in_place(&mut rhs, Par::Seq);
    }
    let mut gn = vec![0.0; n];
    for j in 0..n {
        gn[perm[j]] = pivoted_gn[j];
    }
    let mut dx = vec![0.0; n];
    for i in 0..n {
        dx[i] = diag[i] * gn[i];
    }
    let dxnorm = norm2(&dx);
    let mut fp = dxnorm - delta;
    if fp <= 0.1 * delta {
        if !gn.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFiniteResult);
        }
        return Ok(LmStep {
            p: gn.into_iter().map(|x| -x).collect(),
            damping: 0.0,
        });
    }

    let mut parl = 0.0;
    let mut scaled = vec![0.0; n];
    if nsing == n {
        // MINPACK's lower bound: ||R⁻ᵀ D² x / ||Dx||||⁻² * fp/delta.
        for j in 0..n {
            let original = perm[j];
            scaled[j] = diag[original] * (dx[original] / dxnorm);
        }
        let mut rhs = MatMut::from_column_major_slice_mut(&mut scaled, n, 1);
        r.as_ref()
            .transpose()
            .solve_lower_triangular_in_place(&mut rhs, Par::Seq);
        let temp_norm = norm2(&scaled);
        if temp_norm != 0.0 {
            parl = ((fp / delta) / temp_norm) / temp_norm;
        }
    }

    // MINPACK's upper bound ||(R D⁻¹)ᵀ qtf|| / delta.
    let perm_diag: Vec<f64> = perm.iter().map(|&j| diag[j]).collect();
    let scaled = factor.scaled_r_transpose_mul(&perm_diag, &factor.qtf);
    let gnorm = norm2(&scaled);
    let mut paru = gnorm / delta;
    if paru == 0.0 {
        paru = f64::MIN_POSITIVE / delta.min(0.1);
    }
    let mut par = current_damping.max(parl).min(paru);
    if par == 0.0 {
        par = gnorm / dxnorm;
    }

    let mut best_p = vec![0.0; n];
    for iter in 1..=10 {
        if par == 0.0 {
            par = (f64::MIN_POSITIVE).max(paru * 0.001);
        }
        let sqrt_par = par.sqrt();
        let damping_rows: Vec<f64> = (0..n).map(|j| sqrt_par * diag[perm[j]]).collect();
        if !par.is_finite() || !damping_rows.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFiniteResult);
        }
        let damped = DampedSolve::new(r.as_ref(), &damping_rows, &factor.qtf);
        if !damped.y.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFiniteResult);
        }
        let mut gn_damped = vec![0.0; n];
        for j in 0..n {
            gn_damped[perm[j]] = damped.y[j];
        }
        best_p = gn_damped.iter().map(|&x| -x).collect();
        for i in 0..n {
            dx[i] = diag[i] * gn_damped[i];
        }
        let new_dxnorm = norm2(&dx);
        let old_fp = fp;
        fp = new_dxnorm - delta;
        if fp.abs() <= 0.1 * delta || (parl == 0.0 && fp <= old_fp && old_fp < 0.0) || iter == 10 {
            return Ok(LmStep {
                p: best_p,
                damping: par,
            });
        }

        let mut correction = vec![0.0; n];
        if new_dxnorm != 0.0 {
            for j in 0..n {
                let original = perm[j];
                correction[j] = diag[original] * (dx[original] / new_dxnorm);
            }
        }
        let temp_norm = damped.inverse_norm(&correction);
        if temp_norm == 0.0 {
            return Ok(LmStep {
                p: best_p,
                damping: par,
            });
        }
        let parc = ((fp / delta) / temp_norm) / temp_norm;
        if fp > 0.0 {
            parl = parl.max(par);
        } else {
            paru = paru.min(par);
        }
        par = parl.max(par + parc);
    }
    Ok(LmStep {
        p: best_p,
        damping: par,
    })
}

fn matvec(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows];
    matmul(
        MatMut::from_column_major_slice_mut(&mut out, rows, 1),
        Accum::Replace,
        MatRef::from_column_major_slice(a, rows, cols),
        MatRef::from_column_major_slice(x, cols, 1),
        1.0,
        Par::Seq,
    );
    out
}

fn transpose_matvec(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; cols];
    matmul(
        MatMut::from_column_major_slice_mut(&mut out, cols, 1),
        Accum::Replace,
        MatRef::from_column_major_slice(a, rows, cols).transpose(),
        MatRef::from_column_major_slice(x, rows, 1),
        1.0,
        Par::Seq,
    );
    out
}

fn column_norms(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols)
        .map(|j| norm2(&a[j * rows..(j + 1) * rows]))
        .collect()
}

fn scaled_norm(x: &[f64], scale: &[f64]) -> f64 {
    norm2_iter(x.iter().zip(scale).map(|(&xi, &di)| xi * di))
}

fn norm2(x: &[f64]) -> f64 {
    norm2_iter(x.iter().copied())
}

fn norm2_iter(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut scale = 0.0;
    let mut sum = 1.0;
    for value in values {
        let a = value.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a == 0.0 {
            continue;
        }
        if a.is_infinite() {
            scale = f64::INFINITY;
            continue;
        }
        if scale < a {
            let r = scale / a;
            sum = 1.0 + sum * r * r;
            scale = a;
        } else if scale.is_finite() {
            let r = a / scale;
            sum += r * r;
        }
    }
    scale * sum.sqrt()
}

fn norm_inf(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |max, value| {
        let absolute = value.abs();
        if max.is_nan() || absolute.is_nan() {
            f64::NAN
        } else {
            max.max(absolute)
        }
    })
}

struct EvaluationCounts {
    nfev: usize,
    njev: usize,
    function_evaluations: usize,
    jacobian_evaluations: usize,
}

fn report(
    x: Vec<f64>,
    fun: Vec<f64>,
    optimality: Option<f64>,
    api: Api,
    counts: EvaluationCounts,
    status: LeastSquaresStatus,
) -> Result<Report, Error> {
    let norm = norm2(&fun);
    let cost = 0.5 * norm * norm;
    let optimality = match optimality {
        Some(optimality) if optimality.is_finite() => optimality,
        None => f64::NAN,
        _ => return Err(Error::NonFiniteResult),
    };
    if !cost.is_finite() {
        return Err(Error::NonFiniteResult);
    }
    Ok(Report {
        x,
        fun,
        cost,
        optimality,
        status,
        nfev: match api {
            Api::LeastSquares => counts.nfev,
            Api::Leastsq => counts.function_evaluations,
        },
        njev: (matches!(api, Api::LeastSquares) && counts.njev > 0).then_some(counts.njev),
        function_evaluations: counts.function_evaluations,
        jacobian_evaluations: counts.jacobian_evaluations,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HybridInfo {
    Converged,
    MaxEvaluations,
    XtolTooSmall,
    SlowJacobianProgress,
    SlowIterationProgress,
}

pub(crate) struct HybridOptions<'a> {
    pub xtol: f64,
    pub max_nfev: Option<usize>,
    pub epsfcn: f64,
    pub factor: f64,
    pub diag: Option<&'a [f64]>,
}

pub(crate) struct HybridReport {
    pub x: Vec<f64>,
    pub fun: Vec<f64>,
    pub info: HybridInfo,
    pub nfev: usize,
    pub njev: usize,
    pub function_evaluations: usize,
}

struct HybridFactor {
    q: Mat<f64>,
    r: Mat<f64>,
    qtf: Vec<f64>,
    column_norms: Vec<f64>,
}

fn factor_hybrid_jacobian(jac: &[f64], n: usize, residual: &[f64]) -> HybridFactor {
    let a = MatRef::from_column_major_slice(jac, n, n);
    let qr = a.qr(Par::Seq);
    let q = qr.compute_thin_Q(Par::Seq);
    let r = qr.thin_R().to_owned();
    let mut qtf = vec![0.0; n];
    matmul(
        MatMut::from_column_major_slice_mut(&mut qtf, n, 1),
        Accum::Replace,
        q.as_ref().transpose(),
        MatRef::from_column_major_slice(residual, n, 1),
        1.0,
        Par::Seq,
    );
    HybridFactor {
        q,
        r,
        qtf,
        column_norms: column_norms(jac, n, n),
    }
}

/// MINPACK's `r1updt` update for the lower-triangular transpose of R.
///
/// The work vector `w`, together with the mutated `v`, encodes the two
/// Givens-rotation families consumed by `r1mpyq`. The lower-triangular matrix
/// is represented in-place as the upper triangle of R, matching MINPACK's
/// packed transpose without allocating a second matrix.
fn minpack_r1updt(r: &mut Mat<f64>, u: &[f64], v: &mut [f64], w: &mut [f64]) {
    let n = r.nrows();
    let last = n - 1;
    w[last] = r[(last, last)];

    // Rotate v into a multiple of the last unit vector while introducing a
    // spike into the last column of S.
    for j in (0..last).rev() {
        w[j] = 0.0;
        if v[j] != 0.0 {
            let (cos, sin, tau) = if v[last].abs() < v[j].abs() {
                let ccotan = v[last] / v[j];
                let sin = 0.5 / (0.25 + 0.25 * ccotan * ccotan).sqrt();
                let cos = sin * ccotan;
                let tau = if cos.abs() * f64::MAX > 1.0 {
                    1.0 / cos
                } else {
                    1.0
                };
                (cos, sin, tau)
            } else {
                let ttan = v[j] / v[last];
                let cos = 0.5 / (0.25 + 0.25 * ttan * ttan).sqrt();
                let sin = cos * ttan;
                (cos, sin, sin)
            };
            v[last] = sin * v[j] + cos * v[last];
            v[j] = tau;
            for row in j..n {
                let sij = r[(j, row)];
                let temp = cos * sij - sin * w[row];
                w[row] = sin * sij + cos * w[row];
                r[(j, row)] = temp;
            }
        }
    }

    for row in 0..n {
        w[row] += v[last] * u[row];
    }

    // Eliminate the spike and store the second Givens family in w.
    for j in 0..last {
        if w[j] != 0.0 {
            let (cos, sin, tau) = if r[(j, j)].abs() < w[j].abs() {
                let ccotan = r[(j, j)] / w[j];
                let sin = 0.5 / (0.25 + 0.25 * ccotan.powi(2)).sqrt();
                let cos = sin * ccotan;
                let tau = if cos.abs() * f64::MAX > 1.0 {
                    1.0 / cos
                } else {
                    1.0
                };
                (cos, sin, tau)
            } else {
                let ttan = w[j] / r[(j, j)];
                let cos = 0.5 / (0.25 + 0.25 * ttan.powi(2)).sqrt();
                let sin = cos * ttan;
                (cos, sin, sin)
            };
            for row in j..n {
                let sij = r[(j, row)];
                let temp = cos * sij + sin * w[row];
                w[row] = -sin * sij + cos * w[row];
                r[(j, row)] = temp;
            }
            w[j] = tau;
        }
    }

    r[(last, last)] = w[last];
}

fn minpack_rotation(encoded: f64) -> JacobiRotation<f64> {
    if encoded.abs() > 1.0 {
        let cos = 1.0 / encoded;
        JacobiRotation {
            c: cos,
            s: (1.0 - cos * cos).sqrt(),
        }
    } else {
        JacobiRotation {
            c: (1.0 - encoded * encoded).sqrt(),
            s: encoded,
        }
    }
}

/// Applies the Givens transformations encoded by `r1updt` to A from the right.
fn minpack_r1mpyq_matrix(a: &mut Mat<f64>, v: &[f64], w: &[f64]) {
    let n = a.ncols();
    if n < 2 {
        return;
    }
    for (j, &encoded) in v.iter().take(n - 1).enumerate().rev() {
        minpack_rotation(encoded)
            .transpose()
            .apply_on_the_right_in_place(a.rb_mut().two_cols_mut(j, n - 1));
    }
    for (j, &encoded) in w.iter().take(n - 1).enumerate() {
        minpack_rotation(encoded).apply_on_the_right_in_place(a.rb_mut().two_cols_mut(j, n - 1));
    }
}

fn minpack_r1mpyq_vector(a: &mut [f64], v: &[f64], w: &[f64]) {
    let n = a.len();
    if n < 2 {
        return;
    }
    for (j, &encoded) in v.iter().take(n - 1).enumerate().rev() {
        let JacobiRotation { c, s } = minpack_rotation(encoded);
        let first = a[j];
        let last = a[n - 1];
        a[j] = c * first - s * last;
        a[n - 1] = s * first + c * last;
    }
    for (j, &encoded) in w.iter().take(n - 1).enumerate() {
        let JacobiRotation { c, s } = minpack_rotation(encoded);
        let first = a[j];
        let last = a[n - 1];
        a[j] = c * first + s * last;
        a[n - 1] = -s * first + c * last;
    }
}

fn update_hybrid_factor(
    factor: &mut HybridFactor,
    r1_u: &[f64],
    r1_v: &mut [f64],
    accepted_qtf: Option<&[f64]>,
    rotations: &mut [f64],
) {
    minpack_r1updt(&mut factor.r, r1_u, r1_v, rotations);
    if let Some(qtf) = accepted_qtf {
        factor.qtf.copy_from_slice(qtf);
    }
    minpack_r1mpyq_matrix(&mut factor.q, r1_v, rotations);
    minpack_r1mpyq_vector(&mut factor.qtf, r1_v, rotations);
}

fn matref_vecmul(a: MatRef<'_, f64>, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.nrows()];
    matmul(
        MatMut::from_column_major_slice_mut(&mut out, a.nrows(), 1),
        Accum::Replace,
        a,
        MatRef::from_column_major_slice(x, x.len(), 1),
        1.0,
        Par::Seq,
    );
    out
}

/// MINPACK's dogleg construction with colmat triangular solves and products.
fn dogleg(factor: &HybridFactor, diag: &[f64], delta: f64) -> Vec<f64> {
    let n = diag.len();
    let mut regularized_r = None;
    for j in 0..n {
        if factor.r[(j, j)] == 0.0 {
            let r = regularized_r.get_or_insert_with(|| factor.r.clone());
            let mut largest = 0.0_f64;
            for i in 0..=j {
                largest = largest.max(r[(i, j)].abs());
            }
            let replacement = EPS * largest;
            r[(j, j)] = if replacement == 0.0 { EPS } else { replacement };
        }
    }
    let mut gn = factor.qtf.clone();
    let mut gn_rhs = MatMut::from_column_major_slice_mut(&mut gn, n, 1);
    let r = regularized_r.as_ref().unwrap_or(&factor.r);
    r.as_ref()
        .solve_upper_triangular_in_place(&mut gn_rhs, Par::Seq);
    let qnorm = scaled_norm(&gn, diag);
    if qnorm <= delta {
        return gn;
    }

    let mut scaled_gradient = matref_vecmul(factor.r.as_ref().transpose(), &factor.qtf);
    for j in 0..n {
        scaled_gradient[j] /= diag[j];
    }
    let gradient_norm = norm2(&scaled_gradient);
    let mut scaled_gradient_norm = 0.0;
    let mut direction = vec![0.0; n];
    let mut alpha = if qnorm == 0.0 { 0.0 } else { delta / qnorm };
    if gradient_norm != 0.0 {
        for j in 0..n {
            direction[j] = scaled_gradient[j] / gradient_norm / diag[j];
        }
        let r_direction = matref_vecmul(factor.r.as_ref(), &direction);
        let r_direction_norm = norm2(&r_direction);
        if r_direction_norm != 0.0 {
            scaled_gradient_norm = (gradient_norm / r_direction_norm) / r_direction_norm;
        }
        alpha = 0.0;
        if scaled_gradient_norm < delta && qnorm != 0.0 {
            let bnorm = norm2(&factor.qtf);
            let delta_ratio = delta / qnorm;
            let gradient_ratio = scaled_gradient_norm / delta;
            let t1 = (bnorm / gradient_norm) * (bnorm / qnorm) * gradient_ratio;
            let t2 = t1 - delta_ratio * gradient_ratio.powi(2)
                + ((t1 - delta_ratio).powi(2)
                    + (1.0 - delta_ratio.powi(2)) * (1.0 - gradient_ratio.powi(2)))
                .max(0.0)
                .sqrt();
            if t2 != 0.0 {
                alpha = delta_ratio * (1.0 - gradient_ratio.powi(2)) / t2;
            }
        }
    }
    let gradient_weight = (1.0 - alpha) * scaled_gradient_norm.min(delta);
    for j in 0..n {
        gn[j] = gradient_weight * direction[j] + alpha * gn[j];
    }
    gn
}

/// The `hybrd`/`hybrj` stop tests after a trial step; several can hold at once.
struct HybridStopTests {
    converged: bool,
    max_evaluations: bool,
    xtol_too_small: bool,
    slow_jacobian: bool,
    slow_iteration: bool,
}

fn hybrid_stop_info(tests: &HybridStopTests) -> Option<HybridInfo> {
    // MINPACK returns on convergence (1) before the other tests. It then assigns
    // `info` in increasing order, so the highest code that holds wins.
    if tests.converged {
        Some(HybridInfo::Converged)
    } else if tests.slow_iteration {
        Some(HybridInfo::SlowIterationProgress)
    } else if tests.slow_jacobian {
        Some(HybridInfo::SlowJacobianProgress)
    } else if tests.xtol_too_small {
        Some(HybridInfo::XtolTooSmall)
    } else if tests.max_evaluations {
        Some(HybridInfo::MaxEvaluations)
    } else {
        None
    }
}

/// MINPACK's `hybrd`/`hybrj` Powell hybrid driver, with colmat QR refreshes and
/// Broyden rank-one Jacobian updates between refreshes.
pub(crate) fn hybrid<F>(
    fun: &mut F,
    mut jac_fun: Option<JacobianCallback<'_>>,
    x0: &[f64],
    options: &HybridOptions<'_>,
) -> Result<HybridReport, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let n = x0.len();
    if n == 0 {
        return Err(Error::EmptyX0);
    }
    if let Some(index) = x0.iter().position(|v| !v.is_finite()) {
        return Err(Error::NonFiniteInput { index });
    }
    if !options.xtol.is_finite() || options.xtol < 0.0 {
        return Err(Error::InvalidOption("xtol"));
    }
    if !options.factor.is_finite() || options.factor <= 0.0 {
        return Err(Error::InvalidOption("factor"));
    }
    if !options.epsfcn.is_finite() || options.epsfcn < 0.0 {
        return Err(Error::InvalidOption("epsfcn"));
    }
    if options.max_nfev == Some(0) {
        return Err(Error::InvalidOption("max_nfev"));
    }
    if let Some(diag) = options.diag
        && (diag.len() != n || diag.iter().any(|v| !v.is_finite() || *v <= 0.0))
    {
        return Err(Error::InvalidOption(
            "diag must contain n positive finite scales",
        ));
    }

    let analytic_jac = jac_fun.is_some();
    let max_nfev = options.max_nfev.unwrap_or_else(|| {
        if analytic_jac {
            100usize.saturating_mul(n.saturating_add(1))
        } else {
            200usize.saturating_mul(n.saturating_add(1))
        }
    });
    let mut x = x0.to_vec();
    let mut residual = eval_residual(fun, &x, Some(n))?;
    let mut function_evaluations = 1usize;
    let mut nfev = 1usize;
    let mut njev = 0usize;
    let mut iter = 1usize;
    let mut ncsuc = 0usize;
    let mut ncfail = 0usize;
    let mut nslow1 = 0usize;
    let mut nslow2 = 0usize;
    let mut scales = options.diag.map(<[f64]>::to_vec);
    let mut delta = 0.0;
    let mut xnorm = 0.0;
    let mut fnorm = norm2(&residual);

    // A zero residual is already a root and avoids spending the explicit
    // callback budget on a Jacobian that cannot change that conclusion.
    if options.max_nfev.is_some() && fnorm == 0.0 {
        return Ok(HybridReport {
            x,
            fun: residual,
            info: HybridInfo::Converged,
            nfev,
            njev,
            function_evaluations,
        });
    }

    // Step and rank-one update buffers, reused by every iteration.
    let mut candidate = vec![0.0; n];
    let mut predicted = vec![0.0; n];
    let mut projected_new = vec![0.0; n];
    let mut r1_u = vec![0.0; n];
    let mut r1_v = vec![0.0; n];
    let mut rotations = vec![0.0; n];

    loop {
        let jac = if let Some(jac_fn) = jac_fun.as_deref_mut() {
            njev += 1;
            validate_jacobian(jac_fn(&x), n, n)?
        } else {
            if options
                .max_nfev
                .is_some_and(|max| n > max.saturating_sub(function_evaluations))
            {
                return Ok(HybridReport {
                    x,
                    fun: residual,
                    info: HybridInfo::MaxEvaluations,
                    nfev,
                    njev,
                    function_evaluations,
                });
            }
            let mut values = vec![0.0; n * n];
            let step_size = options.epsfcn.max(EPS).sqrt();
            let mut perturbed = x.clone();
            for j in 0..n {
                let mut h = step_size * x[j].abs();
                if h == 0.0 {
                    h = step_size;
                }
                perturbed[j] = x[j] + h;
                let shifted = eval_residual(fun, &perturbed, Some(n))?;
                function_evaluations += 1;
                nfev += 1;
                for i in 0..n {
                    values[i + j * n] = (shifted[i] - residual[i]) / h;
                }
                perturbed[j] = x[j];
            }
            validate_jacobian(values, n, n)?
        };

        let mut factor = factor_hybrid_jacobian(&jac, n, &residual);
        let diag = scales.get_or_insert_with(|| {
            factor
                .column_norms
                .iter()
                .map(|&v| if v == 0.0 { 1.0 } else { v })
                .collect()
        });
        if iter == 1 {
            xnorm = scaled_norm(&x, diag);
            delta = options.factor * xnorm;
            if delta == 0.0 {
                delta = options.factor;
            }
        }
        // A zero column counts as one only when `diag` is initialised above;
        // the later updates use the plain norm, as MINPACK does.
        if options.diag.is_none() {
            for (d, &colnorm) in diag.iter_mut().zip(&factor.column_norms) {
                *d = d.max(colnorm);
            }
        }

        let mut jeval = true;
        loop {
            if options
                .max_nfev
                .is_some_and(|max| function_evaluations >= max)
            {
                return Ok(HybridReport {
                    x,
                    fun: residual,
                    info: HybridInfo::MaxEvaluations,
                    nfev,
                    njev,
                    function_evaluations,
                });
            }
            let mut p = dogleg(&factor, diag, delta);
            for v in &mut p {
                *v = -*v;
            }
            let pnorm = scaled_norm(&p, diag);
            for j in 0..n {
                candidate[j] = x[j] + p[j];
            }
            if iter == 1 {
                delta = delta.min(pnorm);
            }
            let new_residual = eval_residual(fun, &candidate, Some(n))?;
            function_evaluations += 1;
            nfev += 1;
            let new_norm = norm2(&new_residual);
            let actred = if new_norm < fnorm {
                1.0 - (new_norm / fnorm).powi(2)
            } else {
                -1.0
            };
            matmul(
                MatMut::from_column_major_slice_mut(&mut predicted, n, 1),
                Accum::Replace,
                factor.r.as_ref(),
                MatRef::from_column_major_slice(&p, n, 1),
                1.0,
                Par::Seq,
            );
            for (jp, f) in predicted.iter_mut().zip(&factor.qtf) {
                *jp += f;
            }
            let predicted_norm = norm2(&predicted);
            let prered = if predicted_norm < fnorm {
                1.0 - (predicted_norm / fnorm).powi(2)
            } else {
                0.0
            };
            let ratio = if prered > 0.0 { actred / prered } else { 0.0 };

            if ratio < 0.1 {
                ncsuc = 0;
                ncfail += 1;
                delta *= 0.5;
            } else {
                ncfail = 0;
                ncsuc += 1;
                if ratio >= 0.5 || ncsuc > 1 {
                    delta = delta.max(pnorm / 0.5);
                }
                if (ratio - 1.0).abs() <= 0.1 {
                    delta = pnorm / 0.5;
                }
            }

            let accepted = ratio >= 1e-4;
            if accepted {
                x.copy_from_slice(&candidate);
                residual.copy_from_slice(&new_residual);
                fnorm = new_norm;
                xnorm = scaled_norm(&x, diag);
                iter += 1;
            }

            nslow1 += 1;
            if actred >= 0.001 {
                nslow1 = 0;
            }
            if jeval {
                nslow2 += 1;
            }
            if actred >= 0.1 {
                nslow2 = 0;
            }

            let info = hybrid_stop_info(&HybridStopTests {
                converged: delta <= options.xtol * xnorm || fnorm == 0.0,
                max_evaluations: nfev >= max_nfev,
                xtol_too_small: 0.1 * (0.1 * delta).max(pnorm) <= EPS * xnorm,
                slow_jacobian: nslow2 == 5,
                slow_iteration: nslow1 == 10,
            });
            if let Some(info) = info {
                return Ok(HybridReport {
                    x,
                    fun: residual,
                    info,
                    nfev,
                    njev,
                    function_evaluations,
                });
            }

            if ncfail == 2 {
                break;
            }
            if pnorm == 0.0 {
                // No finite rank-one update can be formed; a fresh Jacobian is
                // the MINPACK recovery path after repeated failed trials.
                ncfail = 2;
                break;
            }

            // MINPACK forms the rank-one update in Q coordinates. Keeping the
            // same r1updt/r1mpyq rotation order is significant for singular
            // Jacobians, where a different valid QR factor can select a
            // different trust-region step.
            matmul(
                MatMut::from_column_major_slice_mut(&mut projected_new, n, 1),
                Accum::Replace,
                factor.q.as_ref().transpose(),
                MatRef::from_column_major_slice(&new_residual, n, 1),
                1.0,
                Par::Seq,
            );
            for j in 0..n {
                r1_u[j] = diag[j] * ((diag[j] * p[j]) / pnorm);
                r1_v[j] = (projected_new[j] - predicted[j]) / pnorm;
            }
            let accepted_qtf = accepted.then_some(projected_new.as_slice());
            update_hybrid_factor(&mut factor, &r1_u, &mut r1_v, accepted_qtf, &mut rotations);
            jeval = false;
        }
    }
}

#[cfg(test)]
mod damped_solve_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_rank_one_update_preserves_qr_and_transformed_residual() {
        let n = 3;
        let jac = vec![2.0, -1.0, 0.5, 0.25, 3.0, -2.0, 1.5, 0.75, 4.0];
        let u = [0.2, -0.5, 0.7];
        let v = [0.4, 0.1, -0.3];
        let residual = [0.8, -0.25, 1.2];
        let mut expected_jac = jac.clone();
        matmul(
            MatMut::from_column_major_slice_mut(&mut expected_jac, n, n),
            Accum::Add,
            MatRef::from_column_major_slice(&u, n, 1),
            MatRef::from_column_major_slice(&v, n, 1).transpose(),
            1.0,
            Par::Seq,
        );

        let mut factor = factor_hybrid_jacobian(&jac, n, &residual);
        let mut projected_u = vec![0.0; n];
        matmul(
            MatMut::from_column_major_slice_mut(&mut projected_u, n, 1),
            Accum::Replace,
            factor.q.as_ref().transpose(),
            MatRef::from_column_major_slice(&u, n, 1),
            1.0,
            Par::Seq,
        );
        update_hybrid_factor(&mut factor, &v, &mut projected_u, None, &mut vec![0.0; n]);

        let mut reconstructed = vec![0.0; n * n];
        matmul(
            MatMut::from_column_major_slice_mut(&mut reconstructed, n, n),
            Accum::Replace,
            factor.q.as_ref(),
            factor.r.as_ref(),
            1.0,
            Par::Seq,
        );
        for (index, (&actual, &expected)) in reconstructed.iter().zip(&expected_jac).enumerate() {
            let tolerance = 64.0 * EPS * actual.abs().max(expected.abs()).max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "updated QR entry {index}: {actual} vs {expected}"
            );
        }

        let mut expected_qtf = vec![0.0; n];
        matmul(
            MatMut::from_column_major_slice_mut(&mut expected_qtf, n, 1),
            Accum::Replace,
            factor.q.as_ref().transpose(),
            MatRef::from_column_major_slice(&residual, n, 1),
            1.0,
            Par::Seq,
        );
        for (index, (&actual, &expected)) in factor.qtf.iter().zip(&expected_qtf).enumerate() {
            let tolerance = 64.0 * EPS * actual.abs().max(expected.abs()).max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "updated qtf entry {index}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn least_squares_finite_difference_uses_rounded_probe_delta_but_leastsq_uses_h() {
        let x = [0.3];
        let f0 = [x[0] * x[0]];
        let sqrt_eps = 0.1;
        let mut fun = |x: &[f64]| vec![x[0] * x[0]];

        let mut least_squares_calls = 0;
        let least_squares_jac = finite_difference_jacobian(
            &mut fun,
            &x,
            &f0,
            sqrt_eps,
            Api::LeastSquares,
            &mut least_squares_calls,
            None,
        )
        .unwrap()
        .unwrap();
        let least_squares_probe = x[0] + sqrt_eps;
        let actual_dx = least_squares_probe - x[0];
        assert_ne!(actual_dx, sqrt_eps);
        let expected_least_squares =
            (least_squares_probe * least_squares_probe - f0[0]) / actual_dx;
        let nominal_h_result = (least_squares_probe * least_squares_probe - f0[0]) / sqrt_eps;
        assert_ne!(expected_least_squares, nominal_h_result);
        assert_eq!(least_squares_jac[0], expected_least_squares);
        assert_eq!(least_squares_calls, 1);

        let mut legacy_calls = 0;
        let legacy_h = sqrt_eps * x[0].abs();
        let legacy_probe = x[0] + legacy_h;
        let legacy_jac = finite_difference_jacobian(
            &mut fun,
            &x,
            &f0,
            sqrt_eps,
            Api::Leastsq,
            &mut legacy_calls,
            None,
        )
        .unwrap()
        .unwrap();
        let expected_legacy = (legacy_probe * legacy_probe - f0[0]) / legacy_h;
        assert_eq!(legacy_jac[0], expected_legacy);
        assert_eq!(legacy_calls, 1);
    }

    #[test]
    fn hybrid_stop_info_uses_minpack_sequential_priority() {
        use HybridInfo::*;
        let order = [
            MaxEvaluations,
            XtolTooSmall,
            SlowJacobianProgress,
            SlowIterationProgress,
        ];
        // Every combination of the five tests: convergence returns at once, and
        // otherwise the last MINPACK assignment (code 5 over 4 over 3 over 2) wins.
        for mask in 0..32u32 {
            let holds = |bit: u32| mask & (1 << bit) != 0;
            let tests = HybridStopTests {
                converged: holds(0),
                max_evaluations: holds(1),
                xtol_too_small: holds(2),
                slow_jacobian: holds(3),
                slow_iteration: holds(4),
            };
            let expected = if holds(0) {
                Some(Converged)
            } else {
                (1..5)
                    .rev()
                    .find(|&bit| holds(bit))
                    .map(|bit| order[bit as usize - 1])
            };
            assert_eq!(hybrid_stop_info(&tests), expected, "mask {mask:05b}");
        }
    }

    #[test]
    fn precision_limited_info_checks_use_minpack_sequential_priority() {
        assert_eq!(
            precision_limited_status(0.0, 0.0, 0.0, 2.0 * EPS, 1.0, 2.0 * EPS),
            Some(LeastSquaresStatus::FtolTooSmall)
        );
        assert_eq!(
            precision_limited_status(0.0, 0.0, 0.0, EPS, 1.0, 2.0 * EPS),
            Some(LeastSquaresStatus::XtolTooSmall)
        );
        assert_eq!(
            precision_limited_status(0.0, 0.0, 0.0, EPS, 1.0, EPS),
            Some(LeastSquaresStatus::GtolTooSmall)
        );
    }

    #[test]
    fn lm_solves_tiny_scale_linear_problem_without_gnorm_underflow() {
        let scale = 1e-200;
        let mut fun = |x: &[f64]| vec![scale * (x[0] - 10.0)];
        let mut jac = |_x: &[f64]| vec![scale];
        let report = lm(
            &mut fun,
            Some(&mut jac),
            &[0.0],
            &Options::default(),
            Api::LeastSquares,
        )
        .expect("finite tiny-scale linear problem should succeed");
        assert!(
            (report.x[0] - 10.0).abs() < 1e-12,
            "expected x ≈ 10.0, got x = {:?}, status = {:?}",
            report.x,
            report.status
        );

        // Constrained trust-region radius at tiny scale exercises `lmpar_step` scaling too.
        let mut fun_tr = |x: &[f64]| vec![scale * (x[0] - 10.0)];
        let mut jac_tr = |_x: &[f64]| vec![scale];
        let opts_tr = Options {
            factor: 1e-200,
            ..Options::default()
        };
        let report_tr = lm(
            &mut fun_tr,
            Some(&mut jac_tr),
            &[0.0],
            &opts_tr,
            Api::LeastSquares,
        )
        .expect("constrained tiny-scale linear problem should succeed");
        assert!(
            (report_tr.x[0] - 10.0).abs() < 1e-12,
            "expected constrained tiny-scale x ≈ 10.0, got x = {:?}, status = {:?}",
            report_tr.x,
            report_tr.status
        );

        // Two-variable tiny-scale linear system: x0 + 2*x1 = 5, 3*x0 - x1 = 1 -> (1, 2).
        let mut fun2 = |x: &[f64]| {
            vec![
                scale * (x[0] + 2.0 * x[1] - 5.0),
                scale * (3.0 * x[0] - x[1] - 1.0),
            ]
        };
        let mut jac2 = |_x: &[f64]| vec![scale, 3.0 * scale, 2.0 * scale, -scale];
        let report2 = lm(
            &mut fun2,
            Some(&mut jac2),
            &[0.0, 0.0],
            &Options::default(),
            Api::LeastSquares,
        )
        .expect("2D tiny-scale linear problem should succeed");
        assert!(
            (report2.x[0] - 1.0).abs() < 1e-12 && (report2.x[1] - 2.0).abs() < 1e-12,
            "expected x ≈ [1.0, 2.0], got x = {:?}, status = {:?}",
            report2.x,
            report2.status
        );
    }

    #[test]
    fn lm_rejects_nan_gradient_instead_of_reporting_zero_optimality() {
        // At x = [0.0], residual = [-1e150, 1e150] (cost = 1e300 is finite) and
        // J = [1e200, 1e200], so J^T r = (-inf) + (+inf) = NaN.
        let mut fun = |x: &[f64]| vec![1e150 * (1e50 * x[0] - 1.0), 1e150 * (1e50 * x[0] + 1.0)];
        let mut jac = |_x: &[f64]| vec![1e200, 1e200];
        let err = lm(
            &mut fun,
            Some(&mut jac),
            &[0.0],
            &Options::default(),
            Api::LeastSquares,
        )
        .expect_err("NaN gradient must not be masked as optimality == 0.0");
        assert!(
            matches!(err, Error::NonFiniteResult),
            "expected Error::NonFiniteResult, got {err:?}"
        );
    }

    #[test]
    fn minpack_norms_propagate_nan_and_handle_multiple_infinities() {
        assert!(norm_inf(&[1.0, f64::NAN, 2.0]).is_nan());
        assert!(norm_inf(&[f64::NAN, 1.0]).is_nan());
        assert!(norm_inf(&[f64::INFINITY, f64::NAN]).is_nan());
        assert!(norm_inf(&[f64::NAN, f64::NEG_INFINITY]).is_nan());

        assert_eq!(norm2(&[f64::INFINITY, f64::INFINITY]), f64::INFINITY);
        assert_eq!(norm2(&[f64::NEG_INFINITY, f64::INFINITY]), f64::INFINITY);
        assert!(norm2(&[f64::INFINITY, f64::NAN]).is_nan());
        assert!(norm2(&[f64::NAN, f64::INFINITY]).is_nan());
        assert!(norm2(&[1.0, f64::NAN]).is_nan());
    }

    #[test]
    fn lm_factor_gradient_norm_avoids_overflow_and_propagates_nan() {
        let mut r = Mat::<f64>::zeros(2, 2);
        r[(0, 0)] = 1e200;
        r[(0, 1)] = 1e200;
        r[(1, 1)] = 1e200;
        let factor = LmFactor {
            r,
            qtf: vec![1e200, -1e200],
            permutation: vec![0, 1],
            column_norms: vec![1e200, 2.0_f64.sqrt() * 1e200],
        };
        let fnorm = 2.0_f64.sqrt() * 1e200;
        let gnorm = factor.gradient_norm(fnorm);
        let expected = 1.0 / 2.0_f64.sqrt();
        assert!(
            (gnorm - expected).abs() <= 4.0 * EPS,
            "expected {expected}, got {gnorm}"
        );

        let nan_factor = LmFactor {
            r: Mat::<f64>::from_fn(1, 1, |_, _| 1.0),
            qtf: vec![f64::NAN],
            permutation: vec![0],
            column_norms: vec![1.0],
        };
        assert!(nan_factor.gradient_norm(1.0).is_nan());
        assert!(factor.gradient_norm(f64::INFINITY).is_nan());
    }

    #[test]
    fn lm_returns_non_finite_result_when_residual_or_jacobian_norm_overflows() {
        // Case 1: finite residual whose L2 norm overflows, symmetric Jacobian.
        let mut calls1 = 0usize;
        let mut fun1 = |x: &[f64]| {
            calls1 += 1;
            vec![1.5e308 + x[0], 1.5e308 + x[0]]
        };
        let mut jac1 = |_x: &[f64]| vec![1.0, 1.0];
        let err1 = lm(
            &mut fun1,
            Some(&mut jac1),
            &[1.0],
            &Options::default(),
            Api::LeastSquares,
        )
        .expect_err("overflowing residual norm must return NonFiniteResult");
        assert!(
            matches!(err1, Error::NonFiniteResult),
            "case 1: expected NonFiniteResult, got {err1:?}"
        );
        assert_eq!(calls1, 1, "case 1 should stop after the initial evaluation");

        // Case 2: finite residual whose L2 norm overflows, partial Jacobian.
        let mut calls2 = 0usize;
        let mut fun2 = |x: &[f64]| {
            calls2 += 1;
            vec![1.5e308 + x[0], 1.5e308]
        };
        let mut jac2 = |_x: &[f64]| vec![1.0, 0.0];
        let err2 = lm(
            &mut fun2,
            Some(&mut jac2),
            &[1.0],
            &Options::default(),
            Api::LeastSquares,
        )
        .expect_err("overflowing residual norm (partial J) must return NonFiniteResult");
        assert!(
            matches!(err2, Error::NonFiniteResult),
            "case 2: expected NonFiniteResult, got {err2:?}"
        );
        assert_eq!(calls2, 1, "case 2 should stop after the initial evaluation");

        // Case 3: finite residual with finite norm, Jacobian column norm overflows.
        let mut calls3 = 0usize;
        let mut fun3 = |x: &[f64]| {
            calls3 += 1;
            vec![1.5e308 * x[0] - 1.0, 1.5e308 * x[0] - 1.0]
        };
        let mut jac3 = |_x: &[f64]| vec![1.5e308, 1.5e308];
        let err3 = lm(
            &mut fun3,
            Some(&mut jac3),
            &[1e-300],
            &Options::default(),
            Api::LeastSquares,
        )
        .expect_err("overflowing Jacobian column norm must return NonFiniteResult");
        assert!(
            matches!(err3, Error::NonFiniteResult),
            "case 3: expected NonFiniteResult, got {err3:?}"
        );
        assert_eq!(calls3, 1, "case 3 should stop after the initial evaluation");
    }

    #[test]
    fn lmpar_step_preserves_trust_region_bound_across_extreme_scales() {
        for &scale in &[1.0, 1e-200, 1e200] {
            // Rank-deficient 2x2: nsing = 1 < n = 2 forces parl = 0 so the step depends
            // directly on paru = ||(R D^-1)^T qtf|| / delta = 10.0 and par = gnorm / dxnorm = 1.0.
            let jac_rank1 = vec![scale, 0.0, 0.0, 0.0];
            let residual_rank1 = vec![-10.0 * scale, 0.0];
            let factor_rank1 = factor_jacobian(&jac_rank1, 2, 2, &residual_rank1);
            let diag_rank1 = [scale, scale];
            let delta = scale;
            let step_rank1 = lmpar_step(&factor_rank1, &diag_rank1, delta, 0.0)
                .expect("rank-deficient scaled lmpar_step should succeed");
            assert!(
                (step_rank1.p[0] - 1.0).abs() <= 1e-12 && step_rank1.p[1].abs() <= 1e-12,
                "scale={scale:e}: expected p ≈ [1.0, 0.0], got {:?}",
                step_rank1.p
            );
            assert!(
                (step_rank1.damping - 9.0).abs() <= 1e-12,
                "scale={scale:e}: expected damping ≈ 9.0, got {}",
                step_rank1.damping
            );
            let pnorm = scaled_norm(&step_rank1.p, &diag_rank1);
            assert!(
                (pnorm - delta).abs() <= 1e-12 * delta,
                "scale={scale:e}: step norm {pnorm:e} escaped trust region {delta:e}"
            );

            // Full-rank 1x1: exercises both parl and the Newton correction alongside paru.
            let jac_full = vec![scale];
            let residual_full = vec![-10.0 * scale];
            let factor_full = factor_jacobian(&jac_full, 1, 1, &residual_full);
            let diag_full = [scale];
            let step_full = lmpar_step(&factor_full, &diag_full, delta, 0.0)
                .expect("full-rank scaled lmpar_step should succeed");
            assert!(
                (step_full.p[0] - 1.0).abs() <= 1e-12,
                "scale={scale:e}: expected full-rank p ≈ [1.0], got {:?}",
                step_full.p
            );
            assert!(
                (step_full.damping - 9.0).abs() <= 1e-12,
                "scale={scale:e}: expected full-rank damping ≈ 9.0, got {}",
                step_full.damping
            );
        }
    }

    #[test]
    fn scaled_r_transpose_mul_and_lmpar_handle_fixed_xscale_without_r_over_diag_overflow() {
        // Rank-deficient Jacobian with XScale::Fixed([1e200, 1, 1]) -> diag = [1e-200, 1, 1].
        // Forming R / diag directly overflows (1e200 / 1e-200 = inf) even though (R^T qtf) / diag
        // is finite: (-1e200, -1e3, 0).
        let x0 = [0.0, 0.0, 0.0];
        let residual = [-1e-200, -1e3, 0.0];
        let jac = vec![1e200, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let diag = [1e-200, 1.0, 1.0];
        let factor = factor_jacobian(&jac, 3, 3, &residual);
        let perm_diag: Vec<f64> = factor.permutation.iter().map(|&j| diag[j]).collect();
        let scaled = factor.scaled_r_transpose_mul(&perm_diag, &factor.qtf);
        let expected_orig: [f64; 3] = [-1e200, -1e3, 0.0];
        for (piv, &orig) in factor.permutation.iter().enumerate() {
            let expected = expected_orig[orig];
            let tol = 4.0 * EPS * expected.abs();
            assert!(
                scaled[piv].is_finite() && (scaled[piv] - expected).abs() <= tol,
                "pivot {piv} (orig {orig}): expected {expected:e}, got {:e}",
                scaled[piv]
            );
        }

        let step = lmpar_step(&factor, &diag, 100.0, 0.0)
            .expect("lmpar_step should remain finite with XScale::Fixed");
        assert!(step.damping.is_finite(), "damping should be finite");
        assert!(
            step.p.iter().all(|v| v.is_finite()),
            "step should be finite, got {:?}",
            step.p
        );

        let mut fun = |x: &[f64]| vec![1e200 * x[0] - 1e-200, x[1] - 1e3, 0.0];
        let mut jac_fn = |_x: &[f64]| jac.clone();
        let opts = Options {
            x_scale: XScale::Fixed(vec![1e200, 1.0, 1.0]),
            ..Options::default()
        };
        let report = lm(&mut fun, Some(&mut jac_fn), &x0, &opts, Api::LeastSquares)
            .expect("XScale::Fixed rank-deficient problem should not fail with NonFiniteInput");
        assert!(
            report.x.iter().all(|v| v.is_finite())
                && report.fun.iter().all(|v| v.is_finite())
                && report.cost.is_finite()
                && report.optimality.is_finite(),
            "report should be finite: {report:?}"
        );

        // Mixed-scale columns and rhs: col 0 would underflow R/d (1e-200 / 1e200),
        // col 1 would overflow R/d (1e200 / 1e-200), and global rhs scaling would
        // underflow qtf[1] = -1e-200 against qtf[0] = 1e200.
        let mut r_mixed = Mat::<f64>::zeros(2, 2);
        r_mixed[(0, 0)] = 1e-200;
        r_mixed[(1, 1)] = 1e200;
        let mixed = LmFactor {
            r: r_mixed,
            qtf: vec![1e200, -1e-200],
            permutation: vec![0, 1],
            column_norms: vec![1e-200, 1e200],
        };
        let mixed_scaled = mixed.scaled_r_transpose_mul(&[1e200, 1e-200], &mixed.qtf);
        assert!((mixed_scaled[0] - 1e-200).abs() <= 4.0 * EPS * 1e-200);
        assert!((mixed_scaled[1] + 1e200).abs() <= 4.0 * EPS * 1e200);

        // Genuine overflow of ||(R D^-1)^T qtf|| (> f64::MAX) inside a constrained
        // lmpar_step must return NonFiniteResult rather than leaking a NaN step into
        // eval_residual. Here gn = [-1, 0], dxnorm = 1e-200 > 1.1 * delta = 1.1e-202,
        // and |(R D^-1)^T qtf| = 1e600 overflows f64::MAX.
        let mut r_ovf = Mat::<f64>::zeros(2, 2);
        r_ovf[(0, 0)] = 1e200;
        let ovf = LmFactor {
            r: r_ovf,
            qtf: vec![-1e200, 0.0],
            permutation: vec![0, 1],
            column_norms: vec![1e200, 0.0],
        };
        let err = match lmpar_step(&ovf, &[1e-200, 1.0], 1e-202, 0.0) {
            Err(err) => err,
            Ok(step) => panic!(
                "truly overflowing damping parameter should return NonFiniteResult, got p={:?}, damping={}",
                step.p, step.damping
            ),
        };
        assert!(
            matches!(err, Error::NonFiniteResult),
            "expected NonFiniteResult, got {err:?}"
        );

        // Subnormal inputs to split_exp2 / scale_exp2 round-trip bit-exactly.
        for &val in &[
            f64::from_bits(1),
            f64::MIN_POSITIVE * 0.5,
            f64::MIN_POSITIVE,
            1.5,
            f64::MAX,
        ] {
            let (m, e) = split_exp2(val);
            assert!((1.0..2.0).contains(&m));
            assert_eq!(scale_exp2(m, e), val);
        }
    }
}
