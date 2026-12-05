//! Shared helpers of the `tsci_interpolate::aaa` integration tests: the reader of the SciPy reference data
//! (`tests/data/aaa/cases.csv`, written by `scripts/gen_interpolate_aaa_reference.py`) and the comparison helpers.
//!
//! Source of the data: SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34), `scipy/interpolate/_bary_rational.py`.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;

use tsci_interpolate::{Complex, Scalar};

pub type C = Complex<f64>;

/// One row of `cases.csv`.
pub struct Row(pub HashMap<String, String>);

impl Row {
    pub fn s(&self, key: &str) -> &str {
        &self.0[key]
    }

    pub fn opt_f64(&self, key: &str) -> Option<f64> {
        match self.s(key) {
            "none" | "" => None,
            v => Some(v.parse().unwrap_or_else(|_| panic!("{key}: {v}"))),
        }
    }

    pub fn f64s(&self, key: &str) -> Vec<f64> {
        self.s(key)
            .split(';')
            .filter(|v| !v.is_empty())
            .map(|v| v.parse().unwrap_or_else(|_| panic!("{key}: {v}")))
            .collect()
    }

    /// A complex vector stored as the columns `<name>_re` and `<name>_im`.
    pub fn c64s(&self, name: &str) -> Vec<C> {
        let (re, im) = (
            self.f64s(&format!("{name}_re")),
            self.f64s(&format!("{name}_im")),
        );
        assert_eq!(re.len(), im.len(), "{name}");
        re.into_iter()
            .zip(im)
            .map(|(r, i)| Complex::new(r, i))
            .collect()
    }

    pub fn flag(&self, key: &str) -> bool {
        self.s(key) == "true"
    }

    pub fn usize(&self, key: &str) -> usize {
        self.s(key)
            .parse()
            .unwrap_or_else(|_| panic!("{key}: {}", self.s(key)))
    }

    pub fn id(&self) -> &str {
        self.s("id")
    }

    pub fn is_complex(&self) -> bool {
        self.s("dtype") == "complex"
    }
}

pub fn rows() -> Vec<Row> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/aaa/cases.csv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines.next().expect("header").split(',').collect();
    lines
        .map(|l| {
            let cells: Vec<&str> = l.split(',').collect();
            assert_eq!(
                cells.len(),
                header.len(),
                "ragged row: {}",
                &l[..l.len().min(60)]
            );
            Row(header
                .iter()
                .zip(cells)
                .map(|(h, c)| (h.to_string(), c.to_string()))
                .collect())
        })
        .collect()
}

pub fn row(id: &str) -> Row {
    rows()
        .into_iter()
        .find(|r| r.id() == id)
        .unwrap_or_else(|| panic!("no case {id}"))
}

/// Conversion of the (always complex) reference columns to the scalar type of a case.
pub trait Conv: Scalar {
    fn from_c(c: C) -> Self;
}

impl Conv for f64 {
    fn from_c(c: C) -> f64 {
        assert!(
            c.im == 0.0 || c.im.is_nan(),
            "a real case has a non-zero imaginary part"
        );
        c.re
    }
}

impl Conv for C {
    fn from_c(c: C) -> C {
        c
    }
}

pub fn to_scalar<T: Conv>(v: &[C]) -> Vec<T> {
    v.iter().map(|&c| T::from_c(c)).collect()
}

/// Pairs the entries of `got` with those of `want` greedily by distance (smallest distance first); the multisets of poles and
/// roots have no order. Returns `pairs[i] = index into got` for `want[i]`.
pub fn match_nearest(want: &[C], got: &[C]) -> Vec<usize> {
    assert_eq!(want.len(), got.len());
    let mut d: Vec<(f64, usize, usize)> = Vec::new();
    for (i, w) in want.iter().enumerate() {
        for (j, g) in got.iter().enumerate() {
            d.push(((w - g).norm(), i, j));
        }
    }
    d.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut used_w, mut used_g) = (vec![false; want.len()], vec![false; got.len()]);
    let mut pairs = vec![usize::MAX; want.len()];
    for (_, i, j) in d {
        if !used_w[i] && !used_g[j] {
            used_w[i] = true;
            used_g[j] = true;
            pairs[i] = j;
        }
    }
    pairs
}

/// The deviation of `w` from `c * w_ref` after the best complex factor `c` is fitted, relative to `max |w_ref|`: the weights
/// are defined up to a scalar (a sign for real data, a phase for complex data).
pub fn weight_deviation(w: &[C], w_ref: &[C]) -> f64 {
    let num: C = w_ref.iter().zip(w).map(|(r, x)| r.conj() * x).sum();
    let den: f64 = w_ref.iter().map(|r| r.norm_sqr()).sum();
    let c = num / den;
    let scale = w_ref.iter().map(|r| r.norm()).fold(0.0, f64::max);
    w.iter()
        .zip(w_ref)
        .map(|(x, r)| (x - c * r).norm())
        .fold(0.0, f64::max)
        / scale
}
