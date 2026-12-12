//! Shared helpers of the `tenferro-krylov` integration tests: the problem generator mirrored
//! from `scripts/gen_krylov_reference.py`, the reader of its CSVs, and small tensor helpers.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;

use num_complex::Complex64;
use tenferro_krylov::{Context, KrylovScalar, TensorVec};
use tenferro_tensor::{DotGeneralConfig, Tensor, TensorRead};

// ---------------------------------------------------------------------------------------------
// Problem generator (mirrors `Lcg`, `matrix` and `vector` of the script)
// ---------------------------------------------------------------------------------------------

/// The script's 64-bit LCG; `unit()` is an exact dyadic rational `k/1024`, `k ∈ [-1024, 1024]`.
pub struct Lcg(u64);

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn draw(&mut self) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % 2049) as i64 - 1024
    }
    pub fn unit(&mut self) -> f64 {
        self.draw() as f64 / 1024.0
    }
}

/// `f64` or `Complex64`, as the tests need them.
pub trait TestScalar:
    KrylovScalar + tenferro_krylov::Scalar<Real = f64> + Copy + std::fmt::Debug
{
    const COMPLEX: bool;
    fn from_c(z: Complex64) -> Self;
    fn to_c(self) -> Complex64;
}

impl TestScalar for f64 {
    const COMPLEX: bool = false;
    fn from_c(z: Complex64) -> Self {
        z.re
    }
    fn to_c(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }
}

impl TestScalar for Complex64 {
    const COMPLEX: bool = true;
    fn from_c(z: Complex64) -> Self {
        z
    }
    fn to_c(self) -> Complex64 {
        self
    }
}

fn draws<S: TestScalar>(seed: u64, count: usize) -> Vec<Complex64> {
    let mut g = Lcg::new(seed);
    (0..count)
        .map(|_| {
            let re = g.unit();
            let im = if <S as TestScalar>::COMPLEX {
                g.unit()
            } else {
                0.0
            };
            Complex64::new(re, im)
        })
        .collect()
}

/// The script's `matrix(generator, n, seed)`, column-major.
pub fn matrix<S: TestScalar>(generator: &str, n: usize, seed: u64) -> Vec<S> {
    let b = draws::<S>(seed, n * n);
    let at = |i: usize, j: usize| b[i + j * n];
    let mut a = vec![Complex64::new(0.0, 0.0); n * n];
    for j in 0..n {
        for i in 0..n {
            a[i + j * n] = match generator {
                "sym" | "herm" | "spd" | "hpd" => (at(i, j) + at(j, i).conj()) / 16.0,
                "nonsym" | "nonherm" => at(i, j) / 8.0,
                other => panic!("unknown generator {other}"),
            };
        }
        let d = match generator {
            "sym" | "herm" => j as f64 - 20.25,
            _ => 2.0 + j as f64 / 4.0,
        };
        a[j + j * n] += d;
    }
    a.into_iter().map(S::from_c).collect()
}

/// The script's `vector(n, seed)`.
pub fn vector<S: TestScalar>(n: usize, seed: u64) -> Vec<S> {
    draws::<S>(seed, n).into_iter().map(S::from_c).collect()
}

// ---------------------------------------------------------------------------------------------
// Tensors
// ---------------------------------------------------------------------------------------------

pub fn tensor<S: TestScalar>(shape: Vec<usize>, data: Vec<S>) -> Tensor {
    Tensor::from_vec_col_major(shape, data).unwrap()
}

pub fn tvec<S: TestScalar>(data: Vec<S>) -> TensorVec<S> {
    let n = data.len();
    TensorVec::new(tensor(vec![n], data)).unwrap()
}

/// The elements of a vector, on the host.
pub fn host<S: TestScalar>(v: &TensorVec<S>) -> Vec<Complex64> {
    v.as_tensor()
        .as_slice::<S>()
        .unwrap()
        .iter()
        .map(|x| x.to_c())
        .collect()
}

/// `A·x` (contract axis 1 of `A` with axis 0 of `x`).
pub fn matvec_config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    }
}

/// The dense map `y ← A·x` as a closure, the `LinearOperator` of these tests.
pub fn dense_map<S: TestScalar>(
    a: &Tensor,
) -> impl FnMut(&mut Context, &TensorVec<S>, &mut TensorVec<S>) -> Result<(), tenferro_krylov::Error> + '_
{
    let config = matvec_config();
    move |cx: &mut Context, x: &TensorVec<S>, y: &mut TensorVec<S>| {
        cx.dot_general_read_into(TensorRead::from_tensor(a), x.read(), &config, y.write())?;
        Ok(())
    }
}

pub fn norm(v: &[Complex64]) -> f64 {
    v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

pub fn diff_norm(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// `⟨a, b⟩`, conjugate-linear in `a`.
pub fn vdot(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    a.iter().zip(b).map(|(x, y)| x.conj() * y).sum()
}

// ---------------------------------------------------------------------------------------------
// Reference data
// ---------------------------------------------------------------------------------------------

pub fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn rows(file: &str) -> Vec<HashMap<String, String>> {
    let text = std::fs::read_to_string(data_dir().join(file)).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<String> = lines
        .next()
        .unwrap()
        .split(',')
        .map(str::to_owned)
        .collect();
    lines
        .map(|l| {
            let fields: Vec<&str> = l.split(',').collect();
            assert_eq!(fields.len(), header.len(), "{file}: malformed row {l:?}");
            header
                .iter()
                .cloned()
                .zip(fields.into_iter().map(str::to_owned))
                .collect()
        })
        .collect()
}

/// One row of `cases.csv`.
#[derive(Clone, Debug)]
pub struct Case {
    pub case: String,
    pub kind: String,
    pub dtype: String,
    pub generator: String,
    pub n: usize,
    pub seed_a: u64,
    pub seed_b: u64,
    pub a0: Complex64,
    pub a1: Complex64,
    pub which: String,
    pub howmany: usize,
    pub krylovdim: usize,
    pub maxiter: usize,
    pub tol: f64,
    pub scipy_outcome: String,
}

fn f(r: &HashMap<String, String>, k: &str) -> f64 {
    r[k].parse().unwrap()
}

pub fn cases() -> Vec<Case> {
    rows("cases.csv")
        .into_iter()
        .map(|r| Case {
            case: r["case"].clone(),
            kind: r["kind"].clone(),
            dtype: r["dtype"].clone(),
            generator: r["generator"].clone(),
            n: r["n"].parse().unwrap(),
            seed_a: r["seed_a"].parse().unwrap(),
            seed_b: r["seed_b"].parse().unwrap(),
            a0: Complex64::new(f(&r, "a0_re"), f(&r, "a0_im")),
            a1: Complex64::new(f(&r, "a1_re"), f(&r, "a1_im")),
            which: r["which"].clone(),
            howmany: r["howmany"].parse().unwrap(),
            krylovdim: r["krylovdim"].parse().unwrap(),
            maxiter: r["maxiter"].parse().unwrap(),
            tol: f(&r, "tol"),
            scipy_outcome: r["scipy_outcome"].clone(),
        })
        .collect()
}

/// `values.csv`, keyed by `(case, quantity)`, each an index-ordered list.
pub struct Values(HashMap<(String, String), Vec<Complex64>>);

impl Values {
    pub fn load() -> Self {
        let mut map: HashMap<(String, String), Vec<(usize, Complex64)>> = HashMap::new();
        for r in rows("values.csv") {
            map.entry((r["case"].clone(), r["quantity"].clone()))
                .or_default()
                .push((
                    r["index"].parse().unwrap(),
                    Complex64::new(f(&r, "re"), f(&r, "im")),
                ));
        }
        Self(
            map.into_iter()
                .map(|(k, mut v)| {
                    v.sort_by_key(|&(i, _)| i);
                    assert!(v.iter().enumerate().all(|(j, &(i, _))| i == j));
                    (k, v.into_iter().map(|(_, z)| z).collect())
                })
                .collect(),
        )
    }

    pub fn get(&self, case: &str, quantity: &str) -> &[Complex64] {
        self.0
            .get(&(case.to_owned(), quantity.to_owned()))
            .unwrap_or_else(|| panic!("no {quantity} for {case}"))
    }

    pub fn has(&self, case: &str, quantity: &str) -> bool {
        self.0.contains_key(&(case.to_owned(), quantity.to_owned()))
    }
}
