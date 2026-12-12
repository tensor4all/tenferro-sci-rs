use tsci_optimize::nelder_mead::{minimize, NelderMeadConfig, NelderMeadOptions, Termination};

fn shrink_objective(x: &[f64]) -> f64 {
    match x {
        [0.0, 0.0] => 0.0,
        [2.0, 0.0] => 4.0,
        [0.0, 2.0] => 5.0,
        [2.0, -2.0] => 9.0,
        [0.5, 1.0] => 9.0,
        [1.0, 0.0] => 1.0,
        [0.0, 1.0] => 2.0,
        _ => 10.0,
    }
}

#[test]
fn maxfev_shrink_keeps_each_returned_vertex_with_its_evaluated_value() {
    let initial_simplex = vec![vec![0.0, 0.0], vec![2.0, 0.0], vec![0.0, 2.0]];

    for maxfev in [5, 6, 7] {
        let config = NelderMeadConfig::new(NelderMeadOptions {
            maxfev: Some(maxfev),
            initial_simplex: Some(initial_simplex.clone()),
            ..NelderMeadOptions::default()
        })
        .unwrap();
        let report = minimize(
            |_, x: &Vec<f64>| shrink_objective(x),
            vec![0.0, 0.0],
            &config,
            &mut (),
        )
        .unwrap();

        assert_eq!(report.termination, Termination::MaxEvaluations);
        assert_eq!(report.evaluations, maxfev);
        for (x, f) in &report.final_simplex {
            assert_eq!(
                *f,
                shrink_objective(x),
                "maxfev={maxfev}: stale value for vertex {x:?}"
            );
        }
    }
}
