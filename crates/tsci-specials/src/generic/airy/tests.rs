use super::ai;
use crate::Real;
fn check<T: Real>(wide: bool) {
    let mut count = 0;
    for line in include_str!("../../../tests/data/airy_transition.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let fields: Vec<_> = line.split(',').collect();
        let a: Vec<f64> = fields[..6].iter().map(|s| s.parse().unwrap()).collect();
        if !wide && a[1] != 0. {
            continue;
        }
        let t = T::from_dd(a[0], a[1]);
        let (v, d) = ai(t);
        for (got, (h, l)) in [(v, (a[2], a[3])), (d, (a[4], a[5]))] {
            let want = T::from_dd(h, l);
            let amplitude = if a[0] >= 0. { h.abs() } else { h.abs().max(1.) };
            let error = (got - want).abs().approx_f64();
            let bound = if wide { 3e-29 } else { 2e-14 } * amplitude;
            assert!(
                got.is_finite() && error <= bound,
                "{line}: {got:?}, error {error:e}, bound {bound:e}"
            );
        }
        count += 1;
    }
    assert!(count > 200);
}
#[test]
fn f64_transition_matches_independent_airy() {
    check::<f64>(false);
}
#[cfg(feature = "xprec")]
#[test]
fn df64_transition_matches_independent_airy() {
    check::<xprec::Df64>(true);
}

#[test]
fn private_transition_rejects_out_of_range_inputs() {
    for t in [-30_f64.next_up(), 30_f64.next_up(), f64::INFINITY, f64::NAN] {
        assert!(ai(t).0.is_nan());
    }
}
