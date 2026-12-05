//! SciPy 1.16.3 convenience-function references.
//!
//! Values come from `scripts/gen_specials_convenience_reference.py`; the
//! mathematical column is evaluated with two-precision mpmath checks.
//! Upstream sources: SciPy commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`,
//! `special/_logsumexp.py`, `special/_basic.py`, `special/_comb.pyx`,
//! `special/_convex_analysis.pxd`, and `special/boost_special_functions.h`.

use tsci_specials::{
    comb, comb_exact, diric, entr, factorial, factorial2, factorial2_exact, factorial_exact,
    factorialk, factorialk_exact, huber, kl_div, log_softmax, logsumexp, logsumexp_with_sign,
    logsumexp_with_weights, perm, perm_exact, powm1, pseudo_huber, rel_entr, softmax, softplus,
    ConvenienceError,
};

#[derive(Debug)]
struct Row {
    id: String,
    function: String,
    args: Vec<String>,
    weights: Vec<f64>,
    option: String,
    kind: String,
    scipy: String,
    mpmath: String,
    math_rtol: f64,
    math_atol: f64,
    scipy_rtol: f64,
    scipy_atol: f64,
    status: String,
}

fn rows() -> Vec<Row> {
    include_str!("data/convenience.csv")
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.starts_with('#') && !line.trim().is_empty())
        .skip(1)
        .map(|(line_number, line)| {
            let fields: Vec<_> = line.split(',').collect();
            assert_eq!(fields.len(), 13, "line {}: {line}", line_number + 1);
            Row {
                id: fields[0].to_owned(),
                function: fields[1].to_owned(),
                args: if fields[2].is_empty() {
                    Vec::new()
                } else {
                    fields[2].split(';').map(str::to_owned).collect()
                },
                weights: parse_vector(fields[3]),
                option: fields[4].to_owned(),
                kind: fields[5].to_owned(),
                scipy: fields[6].to_owned(),
                mpmath: fields[7].to_owned(),
                math_rtol: fields[8].parse().unwrap(),
                math_atol: fields[9].parse().unwrap(),
                scipy_rtol: fields[10].parse().unwrap(),
                scipy_atol: fields[11].parse().unwrap(),
                status: fields[12].to_owned(),
            }
        })
        .collect()
}

fn parse_vector(input: &str) -> Vec<f64> {
    if input.is_empty() {
        Vec::new()
    } else {
        input.split(';').map(|cell| cell.parse().unwrap()).collect()
    }
}

fn arg(row: &Row, index: usize) -> f64 {
    row.args[index].parse().unwrap()
}

fn flag(row: &Row, index: usize) -> bool {
    row.args[index].parse().unwrap()
}

fn floats(cell: &str) -> Vec<f64> {
    if cell.is_empty() {
        Vec::new()
    } else {
        cell.split(';')
            .map(|value| value.parse().unwrap())
            .collect()
    }
}

fn assert_close(label: &str, got: f64, want: f64, rtol: f64, atol: f64) {
    if want.is_nan() {
        assert!(
            got.is_nan(),
            "{label}: got {got:?}, expected NaN (rtol={rtol:e}, atol={atol:e})"
        );
    } else if want.is_infinite() {
        assert_eq!(
            got, want,
            "{label}: infinity classification (rtol={rtol:e}, atol={atol:e})"
        );
    } else {
        let error = (got - want).abs();
        let bound = atol + rtol * want.abs();
        assert!(
            error <= bound,
            "{label}: got {got:.17e}, expected {want:.17e}, error {error:.3e}, tolerance {atol:.3e} + {rtol:.3e} * |expected| = {bound:.3e}"
        );
    }
}

fn assert_vector_close(label: &str, got: &[f64], want: &[f64], rtol: f64, atol: f64) {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: vector length; rtol={rtol:e}, atol={atol:e}"
    );
    for (index, (&actual, &expected)) in got.iter().zip(want).enumerate() {
        assert_close(&format!("{label}[{index}]"), actual, expected, rtol, atol);
    }
}

fn evaluate(row: &Row) -> Result<Vec<f64>, ConvenienceError> {
    let values = if matches!(
        row.function.as_str(),
        "logsumexp" | "softmax" | "log_softmax"
    ) {
        floats(&row.args.join(";"))
    } else {
        Vec::new()
    };
    let result = match row.function.as_str() {
        "logsumexp" => match row.option.as_str() {
            "plain" => vec![logsumexp(&values)],
            "weighted" => vec![logsumexp_with_weights(&values, &row.weights)?],
            "sign" => {
                let weights = (!row.weights.is_empty()).then_some(row.weights.as_slice());
                let (log, sign) = logsumexp_with_sign(&values, weights)?;
                vec![log, sign]
            }
            _ => unreachable!("unknown logsumexp option: {}", row.option),
        },
        "softmax" => softmax(&values),
        "log_softmax" => log_softmax(&values),
        "softplus" => vec![softplus(arg(row, 0))],
        "comb" => vec![comb(arg(row, 0), arg(row, 1), flag(row, 2))],
        "comb_exact" => {
            vec![comb_exact(arg(row, 0) as i64, arg(row, 1) as i64, flag(row, 2))? as f64]
        }
        "perm" => vec![perm(arg(row, 0), arg(row, 1))],
        "perm_exact" => vec![perm_exact(arg(row, 0) as i64, arg(row, 1) as i64)? as f64],
        "factorial" => vec![factorial(arg(row, 0))],
        "factorial_exact" => vec![factorial_exact(arg(row, 0) as i64)? as f64],
        "factorial2" => vec![factorial2(arg(row, 0))?],
        "factorial2_exact" => vec![factorial2_exact(arg(row, 0) as i64)? as f64],
        "factorialk" => vec![factorialk(arg(row, 0), arg(row, 1) as i64)?],
        "factorialk_exact" => {
            vec![factorialk_exact(arg(row, 0) as i64, arg(row, 1) as i64)? as f64]
        }
        "entr" => vec![entr(arg(row, 0))],
        "rel_entr" => vec![rel_entr(arg(row, 0), arg(row, 1))],
        "kl_div" => vec![kl_div(arg(row, 0), arg(row, 1))],
        "huber" => vec![huber(arg(row, 0), arg(row, 1))],
        "pseudo_huber" => vec![pseudo_huber(arg(row, 0), arg(row, 1))],
        "powm1" => vec![powm1(arg(row, 0), arg(row, 1))],
        "diric" => vec![diric(arg(row, 0), arg(row, 1))],
        _ => unreachable!("unknown function: {}", row.function),
    };
    Ok(result)
}

fn parse_exact(cell: &str) -> u128 {
    cell.parse().unwrap()
}

#[test]
fn convenience_functions_match_mpmath_and_scipy_references() {
    for row in rows() {
        if row.kind == "error" {
            let error = evaluate(&row).expect_err(&row.id);
            if row.id.ends_with("step") {
                assert!(
                    matches!(error, ConvenienceError::InvalidStep { .. }),
                    "{}: {error:?}",
                    row.id
                );
            } else {
                assert!(
                    matches!(error, ConvenienceError::NonIntegralInput { .. }),
                    "{}: {error:?}",
                    row.id
                );
            }
            assert_eq!(
                row.scipy, "raises:ValueError",
                "{}: SciPy error category",
                row.id
            );
            assert_eq!(
                row.mpmath, "",
                "{}: no numeric value for rejected arguments",
                row.id
            );
            continue;
        }

        if row.status == "overflow" {
            let error = evaluate(&row).expect_err(&row.id);
            assert!(
                matches!(error, ConvenienceError::Overflow { .. }),
                "{}: expected typed u128 overflow, got {error:?}; exact reference is {}",
                row.id,
                row.mpmath
            );
            assert_eq!(
                row.scipy, row.mpmath,
                "{}: exact integer oracle agreement",
                row.id
            );
            continue;
        }

        if row.kind == "empty" {
            let got = evaluate(&row).expect(&row.id);
            assert!(
                got.is_empty(),
                "{}: empty slice returns an empty result exactly",
                row.id
            );
            assert_eq!(row.mpmath, "", "{}: empty mathematical reference", row.id);
            assert_eq!(
                row.scipy, "raises:ValueError",
                "{}: recorded SciPy empty-input behavior",
                row.id
            );
            continue;
        }

        let got =
            evaluate(&row).unwrap_or_else(|error| panic!("{}: unexpected error: {error}", row.id));
        if row.kind == "exact" {
            let expected = parse_exact(&row.mpmath);
            let exact = match row.function.as_str() {
                "comb_exact" => comb_exact(arg(&row, 0) as i64, arg(&row, 1) as i64, flag(&row, 2)),
                "perm_exact" => perm_exact(arg(&row, 0) as i64, arg(&row, 1) as i64),
                "factorial_exact" => factorial_exact(arg(&row, 0) as i64),
                "factorial2_exact" => factorial2_exact(arg(&row, 0) as i64),
                "factorialk_exact" => factorialk_exact(arg(&row, 0) as i64, arg(&row, 1) as i64),
                _ => unreachable!(),
            }
            .unwrap_or_else(|error| panic!("{}: unexpected exact error: {error}", row.id));
            assert_eq!(exact, expected, "{}: exact integer reference", row.id);
            assert_eq!(
                row.scipy, row.mpmath,
                "{}: SciPy exact integer parity",
                row.id
            );
            continue;
        }

        if row.kind != "sign_divergence" {
            assert_vector_close(
                &format!("{} mathematical", row.id),
                &got,
                &floats(&row.mpmath),
                row.math_rtol,
                row.math_atol,
            );
        }
        if row.kind == "parity_divergence" {
            let scipy_value = match row.function.as_str() {
                "diric" => "1.0",
                "kl_div" => "0.0",
                _ => panic!("{}: unexpected SciPy parity divergence", row.id),
            };
            assert_eq!(
                row.scipy, scipy_value,
                "{}: recorded SciPy divergence",
                row.id
            );
            continue;
        }
        if row.kind == "sign_divergence" {
            let math = floats(&row.mpmath);
            assert_close(
                &format!("{} mathematical log magnitude", row.id),
                got[0],
                math[0],
                row.math_rtol,
                row.math_atol,
            );
            match row.id.as_str() {
                "lse_sign_empty" => {
                    assert_eq!(math[1], 0.0, "empty mathematical sum has zero sign");
                    assert_eq!(got[1], -1.0, "preserve SciPy's empty signed-sum convention");
                    assert_eq!(
                        row.scipy, "-inf;-1.0",
                        "SciPy 1.16.3 empty signed-sum behavior"
                    );
                }
                "lse_sign_pos_inf" => {
                    assert_eq!(
                        math[1], 1.0,
                        "positive infinite terms have positive mathematical sign"
                    );
                    assert!(
                        got[1].is_nan(),
                        "preserve SciPy's infinite signed-sum convention"
                    );
                    assert_eq!(
                        row.scipy, "inf;nan",
                        "SciPy 1.16.3 infinite signed-sum behavior"
                    );
                }
                _ => unreachable!("unknown documented logsumexp divergence: {}", row.id),
            }
            continue;
        }
        assert_vector_close(
            &format!("{} SciPy parity", row.id),
            &got,
            &floats(&row.scipy),
            row.scipy_rtol,
            row.scipy_atol,
        );
    }
}

#[test]
fn mismatched_weights_and_nonpositive_factorial_step_are_typed_errors() {
    assert!(matches!(
        logsumexp_with_weights(&[0.0, 1.0], &[1.0]),
        Err(ConvenienceError::WeightLengthMismatch { .. })
    ));
    assert!(matches!(
        factorialk(5.0, 0),
        Err(ConvenienceError::InvalidStep { step: 0 })
    ));
    assert!(matches!(
        factorialk_exact(5, -1),
        Err(ConvenienceError::InvalidStep { step: -1 })
    ));
}
