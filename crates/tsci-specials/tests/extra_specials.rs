//! Scalar extra special functions (#74): mathematical references are mpmath
//! 1.3.0 at two precisions; SciPy 1.16.3 parity is checked separately.

use tsci_specials::{bernoulli, euler, multigammaln, polygamma, wrightomega, SpecialFunctionError};

fn rows(text: &str) -> impl Iterator<Item = Vec<&str>> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .skip(1)
        .map(|line| line.split(',').collect())
}

fn number(cell: &str) -> f64 {
    match cell {
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        "nan" => f64::NAN,
        _ => cell.parse::<f64>().unwrap(),
    }
}

fn assert_close(
    name: &str,
    input: &str,
    got: f64,
    want: f64,
    relative_tolerance: f64,
    absolute_tolerance: f64,
) {
    if want.is_nan() {
        assert!(got.is_nan(), "{name}({input}): got {got:?}, expected NaN");
    } else if want.is_infinite() {
        assert_eq!(
            got, want,
            "{name}({input}) must match infinity classification and sign"
        );
    } else if want.abs() < f64::MIN_POSITIVE {
        let bound = absolute_tolerance + 2.0 * f64::from_bits(1);
        assert!(
            got.is_finite() && (got - want).abs() <= bound,
            "{name}({input}): got {got:e}, expected {want:e}; absolute tolerance {bound:e} (two minimum-subnormal units)",
        );
        if want != 0.0 {
            assert_eq!(
                got.is_sign_negative(),
                want.is_sign_negative(),
                "{name}({input}) lost a subnormal sign"
            );
        }
    } else {
        let bound = absolute_tolerance + relative_tolerance * want.abs();
        assert!(
            got.is_finite() && (got - want).abs() <= bound,
            "{name}({input}): got {got:e}, expected {want:e}; relative tolerance {relative_tolerance:e}, absolute tolerance {absolute_tolerance:e}, error {:e}",
            (got - want).abs(),
        );
    }
}

#[test]
fn polygamma_matches_mpmath_and_scipy_separately() {
    let rows: Vec<_> = rows(include_str!("data/polygamma.csv")).collect();
    assert!(
        rows.len() >= 380,
        "only {} requested polygamma cases",
        rows.len()
    );
    let mut orders = [false; 21];
    let mut negative_and_positive = [[false; 2]; 21];
    for row in rows {
        let (n, x, want) = (
            row[1].parse::<usize>().unwrap(),
            number(row[2]),
            number(row[3]),
        );
        assert!(n <= 20 || [170, 171, 200].contains(&n));
        let got = polygamma(n, x);
        let rtol = number(row[5]);
        let atol = number(row[6]);
        assert_close(
            "polygamma/mpmath",
            &format!("n={n}, x={x:?}"),
            got,
            want,
            rtol,
            atol,
        );
        if n <= 20 {
            orders[n] = true;
            negative_and_positive[n][usize::from(x > 0.0)] = true;
        }
        // SciPy 1.16.3 loses the distance to the pole for `digamma(x)` just
        // above a negative integer (1.4e-9 relative at x = -9.99999999); the
        // mpmath value above is met (`docs/upstream-issues.md`).
        let scipy_at_pole = n == 0 && x < 0.0 && x.fract() < -0.9375 && x.fract() > -1.0;
        if row[7] == "checked" && !scipy_at_pole {
            assert_close(
                "polygamma/SciPy",
                &format!("n={n}, x={x:?}"),
                got,
                number(row[4]),
                3e-12,
                4.0 * f64::from_bits(1),
            );
        }
    }
    assert!(
        orders.into_iter().all(|seen| seen),
        "each order 0 through 20 is checked"
    );
    assert!(
        negative_and_positive
            .into_iter()
            .all(|sides| sides == [true, true]),
        "each order 0 through 20 is checked on both sides of zero"
    );
}

#[test]
fn polygamma_poles_and_infinities_follow_the_documented_convention() {
    for n in 2..=20 {
        let expected = if n % 2 == 0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        for pole in [0.0, -1.0, -2.0] {
            assert_eq!(
                polygamma(n, pole),
                expected,
                "exact SciPy pole convention, n={n}, x={pole}"
            );
        }
    }
    assert!(
        polygamma(0, -1.0).is_nan(),
        "digamma keeps its NaN convention at negative integer poles"
    );
    assert_eq!(
        polygamma(0, f64::INFINITY),
        f64::INFINITY,
        "n=0 delegates to digamma at positive infinity"
    );
    assert_eq!(
        polygamma(1, f64::INFINITY),
        0.0,
        "n=1 delegates to trigamma at positive infinity"
    );
    assert_eq!(
        polygamma(2, f64::INFINITY).to_bits(),
        (-0.0_f64).to_bits(),
        "positive infinity returns the parity-signed zero"
    );
    assert_eq!(
        polygamma(3, f64::INFINITY).to_bits(),
        0.0_f64.to_bits(),
        "positive infinity returns the parity-signed zero"
    );
    assert!(
        polygamma(20, f64::NEG_INFINITY).is_nan(),
        "negative infinity has no real limit"
    );
    assert!(polygamma(20, f64::NAN).is_nan(), "NaN input returns NaN");
}

#[test]
fn multigammaln_matches_mpmath_and_scipy_separately() {
    let data: Vec<_> = rows(include_str!("data/multigammaln.csv")).collect();
    assert_eq!(
        data.len(),
        14,
        "all requested dimensions and domain-edge cases are present"
    );
    for row in data {
        let (a, d) = (number(row[1]), row[2].parse::<usize>().unwrap());
        let got = multigammaln(a, d).unwrap();
        assert_close(
            "multigammaln/mpmath",
            &format!("a={a:?}, d={d}"),
            got,
            number(row[3]),
            number(row[5]),
            number(row[6]),
        );
        assert_close(
            "multigammaln/SciPy",
            &format!("a={a:?}, d={d}"),
            got,
            number(row[4]),
            3e-12,
            2e-15,
        );
    }
    assert!(matches!(
        multigammaln(1.0, 0),
        Err(SpecialFunctionError::InvalidDimension(0))
    ));
    assert!(matches!(
        multigammaln(0.5, 2),
        Err(SpecialFunctionError::MultigammalnDomain(..))
    ));
    assert!(
        multigammaln(f64::NAN, 1).unwrap().is_nan(),
        "NaN input is propagated"
    );
    assert_eq!(
        multigammaln(f64::INFINITY, 1).unwrap(),
        f64::INFINITY,
        "positive infinity is propagated"
    );
}

#[test]
fn bernoulli_and_euler_match_exact_rational_references_rounded_by_mpmath() {
    let bernoulli_rows: Vec<_> = rows(include_str!("data/bernoulli.csv")).collect();
    let euler_rows: Vec<_> = rows(include_str!("data/euler.csv")).collect();
    assert_eq!(
        bernoulli_rows.len(),
        301,
        "Bernoulli fixture spans orders 0 through 300"
    );
    assert_eq!(
        euler_rows.len(),
        301,
        "Euler fixture spans orders 0 through 300"
    );
    let bernoulli_values = bernoulli(300).unwrap();
    let euler_values = euler(300).unwrap();
    assert_eq!(bernoulli_values.len(), 301);
    assert_eq!(euler_values.len(), 301);

    for (row, got) in bernoulli_rows.into_iter().zip(bernoulli_values) {
        let n = row[1].parse::<usize>().unwrap();
        let want = number(row[2]);
        assert_close(
            "bernoulli/mpmath exact rational",
            &format!("n={n}"),
            got,
            want,
            number(row[4]),
            number(row[5]),
        );
        if !row[3].is_empty() {
            assert_close(
                "bernoulli/SciPy",
                &format!("n={n}"),
                got,
                number(row[3]),
                3e-12,
                0.0,
            );
        }
    }
    for (row, got) in euler_rows.into_iter().zip(euler_values) {
        let n = row[1].parse::<usize>().unwrap();
        let want = number(row[2]);
        assert_close(
            "euler/mpmath exact integer",
            &format!("n={n}"),
            got,
            want,
            number(row[4]),
            number(row[5]),
        );
        if !row[3].is_empty() {
            assert_close(
                "euler/SciPy",
                &format!("n={n}"),
                got,
                number(row[3]),
                3e-12,
                0.0,
            );
        }
    }
    assert!(matches!(
        bernoulli(usize::MAX),
        Err(SpecialFunctionError::SequenceLengthOverflow(..))
    ));
    assert!(matches!(
        euler(usize::MAX / core::mem::size_of::<f64>()),
        Err(SpecialFunctionError::SequenceAllocation(..))
    ));
}

#[test]
fn wrightomega_matches_mpmath_and_scipy_separately() {
    let data: Vec<_> = rows(include_str!("data/wrightomega.csv")).collect();
    assert!(
        data.len() >= 20,
        "range and subnormal boundaries are covered"
    );
    for row in data {
        let x = number(row[1]);
        let got = wrightomega(x);
        assert_close(
            "wrightomega/mpmath",
            &format!("x={x:?}"),
            got,
            number(row[2]),
            number(row[4]),
            number(row[5]),
        );
        assert_close(
            "wrightomega/SciPy",
            &format!("x={x:?}"),
            got,
            number(row[3]),
            3e-12,
            2.0 * f64::from_bits(1),
        );
    }
    assert_eq!(wrightomega(f64::INFINITY), f64::INFINITY);
    assert_eq!(wrightomega(f64::NEG_INFINITY).to_bits(), 0.0_f64.to_bits());
    assert!(wrightomega(f64::NAN).is_nan());
}
