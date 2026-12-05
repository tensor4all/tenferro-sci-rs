//! E₁ and Ei against mpmath on the switches of the double-double tables (every half binade of
//! `[1, 128)`, `x = 1`, `80` and `128`, with pairs whose low word puts them on either side) and
//! at random points of `[0.01, 700]`. The fixture is written by `scripts/gen_expint_df64.py`.

/// `(x hi, x lo, E₁ (hi, lo), Ei (hi, lo) or None above 716)`.
type Row = (f64, f64, (f64, f64), Option<(f64, f64)>);

fn rows() -> Vec<Row> {
    let word = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    include_str!("data/expint_df64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let f: Vec<_> = line.split(',').collect();
            let ei = (!f[4].is_empty()).then(|| (word(f[4]), word(f[5])));
            (word(f[0]), word(f[1]), (word(f[2]), word(f[3])), ei)
        })
        .collect()
}

#[test]
fn f64_exp1_and_expi_match_mpmath_on_the_double_double_switches() {
    // f64 inputs only (low word 0); E1 within 2 ULP and Ei within 4 (xsf's asymptotic switch
    // at 40 and the overflow tail are within 4, `expi_f64.rs`).
    let mut failures = Vec::new();
    for (hi, lo, e1, ei) in rows() {
        if lo != 0.0 {
            continue;
        }
        let got = tsci_specials::exp1(hi);
        if got.to_bits().abs_diff((e1.0 + e1.1).to_bits()) > 2 {
            failures.push(format!("exp1({hi:?}) = {got:?}, want {:?}", e1.0 + e1.1));
        }
        if let Some(ei) = ei {
            let got = tsci_specials::expi(hi);
            if got.to_bits().abs_diff((ei.0 + ei.1).to_bits()) > 4 {
                failures.push(format!("expi({hi:?}) = {got:?}, want {:?}", ei.0 + ei.1));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[cfg(feature = "xprec")]
#[test]
fn df64_exp1_and_expi_within_1e_29() {
    use xprec::Df64;
    // The documented tolerance; E1 below about 1e-292 has a subnormal low word (x > 670).
    let relative = |got: Df64, want: (f64, f64)| {
        let want = Df64::new_full(want.0, want.1);
        ((got - want) / want).abs().hi()
    };
    let mut failures = Vec::new();
    for (hi, lo, e1, ei) in rows() {
        let x = Df64::new_full(hi, lo);
        if hi < 670.0 {
            let error = relative(tsci_specials::exp1(x), e1);
            if error.is_nan() || error > 1e-29 {
                failures.push(format!("exp1({hi:?} + {lo:?}): {error:e}"));
            }
        }
        if let Some(ei) = ei {
            let error = relative(tsci_specials::expi(x), ei);
            if error.is_nan() || error > 1e-29 {
                failures.push(format!("expi({hi:?} + {lo:?}): {error:e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
