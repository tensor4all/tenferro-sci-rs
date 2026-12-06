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

use colmat::linalg::matmul::matmul;
use colmat::linalg::solvers::SolveLstsq;
use colmat::mat::{Mat, MatMut, MatRef};
use colmat::{Accum, Par};

use crate::least_squares::{Error, LeastSquaresStatus, Options, Report};

const EPS: f64 = f64::EPSILON;
type JacobianCallback<'a> = &'a mut dyn FnMut(&[f64]) -> Vec<f64>;

#[derive(Clone, Copy)]
pub(crate) enum Api {
    LeastSquares,
    Leastsq,
}

pub(crate) fn lm<F>(
    fun: &mut F,
    mut jac_fun: Option<JacobianCallback<'_>>,
    x0: &[f64],
    options: &Options,
    api: Api,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let analytic_jac = jac_fun.is_some();
    validate_options(x0, options, analytic_jac, api)?;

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
    let mut scales = options
        .x_scale
        .as_ref()
        .map(|scale| scale.iter().map(|v| 1.0 / v).collect::<Vec<_>>());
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

    loop {
        let jac = if let Some(jac_fn) = jac_fun.as_deref_mut() {
            njev += 1;
            let values = jac_fn(&x);
            validate_jacobian(values, m, n)?
        } else {
            finite_difference_jacobian(
                fun,
                &x,
                &residual,
                sqrt_eps,
                api,
                &mut function_evaluations,
            )?
        };
        total_jacobians += 1;

        let factor = factor_jacobian(&jac, m, n, &residual);
        let column_norms = factor.column_norms.clone();
        if let Some(scale) = scales.as_mut() {
            if options.x_scale.is_none() {
                for j in 0..n {
                    scale[j] = scale[j].max(if column_norms[j] == 0.0 {
                        1.0
                    } else {
                        column_norms[j]
                    });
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
        let gradient = transpose_matvec(&jac, m, n, &residual);
        let optimality = norm_inf(&gradient);
        if gnorm <= options.gtol {
            return Ok(report(
                x,
                residual,
                optimality,
                api,
                EvaluationCounts {
                    nfev,
                    njev,
                    function_evaluations,
                    jacobian_evaluations: total_jacobians,
                },
                LeastSquaresStatus::Gtol,
            ));
        }

        loop {
            let step = lmpar_step(&factor, diag, delta, damping)?;
            damping = step.damping;
            let p = step.p;
            let pnorm = scaled_norm(&p, diag);
            if total_jacobians == 1 && nfev == 1 {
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

            let ftol_satisfied =
                actred.abs() <= options.ftol && prered <= options.ftol && 0.5 * ratio <= 1.0;
            let xtol_satisfied = delta <= options.xtol * xnorm;
            let status = match (ftol_satisfied, xtol_satisfied) {
                (true, true) => Some(LeastSquaresStatus::FtolAndXtol),
                (true, false) => Some(LeastSquaresStatus::Ftol),
                (false, true) => Some(LeastSquaresStatus::Xtol),
                (false, false) => None,
            };
            if let Some(status) = status {
                let final_optimality = if accepted && matches!(api, Api::LeastSquares) {
                    result_optimality(
                        fun,
                        &mut jac_fun,
                        &x,
                        &residual,
                        sqrt_eps,
                        api,
                        &mut function_evaluations,
                    )?
                } else {
                    optimality
                };
                return Ok(report(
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
                ));
            }

            let count = if max_uses_total {
                function_evaluations
            } else {
                nfev
            };
            if count >= max_nfev {
                let final_optimality = if accepted && matches!(api, Api::LeastSquares) {
                    result_optimality(
                        fun,
                        &mut jac_fun,
                        &x,
                        &residual,
                        sqrt_eps,
                        api,
                        &mut function_evaluations,
                    )?
                } else {
                    optimality
                };
                return Ok(report(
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
                    LeastSquaresStatus::MaxNfev,
                ));
            }
            let precision_status = if actred.abs() <= EPS && prered <= EPS && 0.5 * ratio <= 1.0 {
                Some(LeastSquaresStatus::FtolTooSmall)
            } else if delta <= EPS * xnorm {
                Some(LeastSquaresStatus::XtolTooSmall)
            } else if gnorm <= EPS {
                Some(LeastSquaresStatus::GtolTooSmall)
            } else {
                None
            };
            if let Some(status) = precision_status {
                let final_optimality = if accepted && matches!(api, Api::LeastSquares) {
                    result_optimality(
                        fun,
                        &mut jac_fun,
                        &x,
                        &residual,
                        sqrt_eps,
                        api,
                        &mut function_evaluations,
                    )?
                } else {
                    optimality
                };
                return Ok(report(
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
    if let Some(scale) = &options.x_scale {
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
    let residual = fun(x);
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
            variables: x.len(),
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
) -> Result<Vec<f64>, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let (m, n) = (f0.len(), x.len());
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
        let values = eval_residual(fun, &perturbed, Some(m))?;
        *function_evaluations += 1;
        for i in 0..m {
            jac[i + j * m] = (values[i] - f0[i]) / h;
        }
        perturbed[j] = x[j];
    }
    validate_jacobian(jac, m, n)
}

fn result_optimality<F>(
    fun: &mut F,
    jac_fun: &mut Option<JacobianCallback<'_>>,
    x: &[f64],
    residual: &[f64],
    sqrt_eps: f64,
    api: Api,
    function_evaluations: &mut usize,
) -> Result<f64, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let m = residual.len();
    let n = x.len();
    let jac = if let Some(jac_fun) = jac_fun.as_mut() {
        validate_jacobian(jac_fun(x), m, n)?
    } else {
        finite_difference_jacobian(fun, x, residual, sqrt_eps, api, function_evaluations)?
    };
    Ok(norm_inf(&transpose_matvec(&jac, m, n, residual)))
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

impl LmFactor {
    fn gradient_norm(&self, fnorm: f64) -> f64 {
        if fnorm == 0.0 {
            return 0.0;
        }
        let n = self.permutation.len();
        let mut max = 0.0_f64;
        for j in 0..n {
            let colnorm = self.column_norms[self.permutation[j]];
            if colnorm == 0.0 {
                continue;
            }
            let mut sum = 0.0;
            for i in 0..=j {
                sum += self.r[(i, j)] * self.qtf[i];
            }
            max = max.max((sum / fnorm / colnorm).abs());
        }
        max
    }
}

fn factor_jacobian(jac: &[f64], m: usize, n: usize, residual: &[f64]) -> LmFactor {
    let a = MatRef::from_column_major_slice(jac, m, n).to_owned();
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

/// MINPACK's `lmpar` bracket, acceptance test and Newton correction. The QR factors and each
/// damped least-squares solve use colmat; the `qrsolv`-equivalent damping factor is the upper
/// triangle from a colmat QR of `[R; sqrt(par) D P]`.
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
        let upper = r.as_ref().submatrix(0, 0, nsing, nsing).to_owned();
        let mut rhs = Mat::zeros(nsing, 1);
        for i in 0..nsing {
            rhs[(i, 0)] = factor.qtf[i];
        }
        upper.solve_upper_triangular_in_place(&mut rhs, Par::Seq);
        for i in 0..nsing {
            pivoted_gn[i] = rhs[(i, 0)];
        }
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
        return Ok(LmStep {
            p: gn.into_iter().map(|x| -x).collect(),
            damping: 0.0,
        });
    }

    let mut parl = 0.0;
    if nsing == n {
        // MINPACK's lower bound: ||R⁻ᵀ D² x / ||Dx||||⁻² * fp/delta.
        let mut rhs = Mat::zeros(n, 1);
        for j in 0..n {
            let original = perm[j];
            rhs[(j, 0)] = diag[original] * dx[original] / dxnorm;
        }
        let rt = r.transpose().to_owned();
        rt.solve_lower_triangular_in_place(&mut rhs, Par::Seq);
        let temp: Vec<_> = (0..n).map(|j| rhs[(j, 0)]).collect();
        let temp_norm = norm2(&temp);
        if temp_norm != 0.0 {
            parl = ((fp / delta) / temp_norm) / temp_norm;
        }
    }

    // MINPACK's upper bound ||Rᵀ qtf / D|| / delta.
    let mut r_t_qtf = vec![0.0; n];
    matmul(
        MatMut::from_column_major_slice_mut(&mut r_t_qtf, n, 1),
        Accum::Replace,
        r.as_ref().transpose(),
        MatRef::from_column_major_slice(&factor.qtf, n, 1),
        1.0,
        Par::Seq,
    );
    let mut scaled = vec![0.0; n];
    for j in 0..n {
        scaled[j] = r_t_qtf[j] / diag[perm[j]];
    }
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
        let mut augmented = Mat::<f64>::zeros(2 * n, n);
        for j in 0..n {
            for i in 0..n {
                augmented[(i, j)] = r[(i, j)];
            }
            augmented[(n + j, j)] = sqrt_par * diag[perm[j]];
        }
        let mut rhs = Mat::<f64>::zeros(2 * n, 1);
        for i in 0..n {
            rhs[(i, 0)] = factor.qtf[i];
        }
        let damped_qr = augmented.col_piv_qr(Par::Seq);
        damped_qr.solve_lstsq_in_place(&mut rhs, Par::Seq);
        // `SolveLstsq` applies the inverse pivot internally, so rows are already in
        // the augmented matrix's original (MINPACK pivoted-Jacobian) variable order.
        let mut pivoted = vec![0.0; n];
        for j in 0..n {
            pivoted[j] = rhs[(j, 0)];
        }
        let mut gn_damped = vec![0.0; n];
        for j in 0..n {
            gn_damped[perm[j]] = pivoted[j];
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

        // A QR of the augmented factor gives S such that SᵀS=RᵀR+par*D².
        let s_qr = augmented.qr(Par::Seq);
        let s = s_qr.thin_R().to_owned();
        let mut correction = Mat::zeros(n, 1);
        for j in 0..n {
            let original = perm[j];
            correction[(j, 0)] = diag[original] * dx[original] / new_dxnorm;
        }
        let st = s.transpose().to_owned();
        st.solve_lower_triangular_in_place(&mut correction, Par::Seq);
        let temp: Vec<_> = (0..n).map(|j| correction[(j, 0)]).collect();
        let temp_norm = norm2(&temp);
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
    let mut values = Vec::with_capacity(x.len());
    for (&xi, &di) in x.iter().zip(scale) {
        values.push(xi * di);
    }
    norm2(&values)
}

fn norm2(x: &[f64]) -> f64 {
    let mut scale = 0.0;
    let mut sum = 1.0;
    for &value in x {
        let a = value.abs();
        if a == 0.0 {
            continue;
        }
        if scale < a {
            let r = scale / a;
            sum = 1.0 + sum * r * r;
            scale = a;
        } else {
            let r = a / scale;
            sum += r * r;
        }
    }
    scale * sum.sqrt()
}

fn norm_inf(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |max, value| max.max(value.abs()))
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
    optimality: f64,
    api: Api,
    counts: EvaluationCounts,
    status: LeastSquaresStatus,
) -> Report {
    let norm = norm2(&fun);
    Report {
        x,
        fun,
        cost: 0.5 * norm * norm,
        optimality,
        status,
        nfev: match api {
            Api::LeastSquares => counts.nfev,
            Api::Leastsq => counts.function_evaluations,
        },
        njev: (matches!(api, Api::LeastSquares) && counts.njev > 0).then_some(counts.njev),
        function_evaluations: counts.function_evaluations,
        jacobian_evaluations: counts.jacobian_evaluations,
    }
}
