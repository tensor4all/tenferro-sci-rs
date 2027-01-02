//! Mathieu functions: the public functions over `xsf::mathieu`.

use crate::xsf::mathieu as kernel;
use crate::xsf::mathieu::Radial;
use crate::{k64, Real};

fn pair<T: Real>((value, derivative): (f64, f64)) -> (T, T) {
    (k64(value), k64(derivative))
}

/// a
pub fn mathieu_a<T: Real>(m: T, q: T) -> T {
    k64(kernel::cem_cva(m.approx_f64(), q.approx_f64()))
}

/// b
pub fn mathieu_b<T: Real>(m: T, q: T) -> T {
    k64(kernel::sem_cva(m.approx_f64(), q.approx_f64()))
}

/// cem
pub fn mathieu_cem<T: Real>(m: T, q: T, x: T) -> (T, T) {
    pair(kernel::cem(m.approx_f64(), q.approx_f64(), x.approx_f64()))
}

/// sem
pub fn mathieu_sem<T: Real>(m: T, q: T, x: T) -> (T, T) {
    pair(kernel::sem(m.approx_f64(), q.approx_f64(), x.approx_f64()))
}

/// mc1
pub fn mathieu_modcem1<T: Real>(m: T, q: T, x: T) -> (T, T) {
    let (m, q, x) = (m.approx_f64(), q.approx_f64(), x.approx_f64());
    pair(kernel::mcm(Radial::First, m, q, x))
}

/// mc2
pub fn mathieu_modcem2<T: Real>(m: T, q: T, x: T) -> (T, T) {
    let (m, q, x) = (m.approx_f64(), q.approx_f64(), x.approx_f64());
    pair(kernel::mcm(Radial::Second, m, q, x))
}

/// ms1
pub fn mathieu_modsem1<T: Real>(m: T, q: T, x: T) -> (T, T) {
    let (m, q, x) = (m.approx_f64(), q.approx_f64(), x.approx_f64());
    pair(kernel::msm(Radial::First, m, q, x))
}

/// ms2
pub fn mathieu_modsem2<T: Real>(m: T, q: T, x: T) -> (T, T) {
    let (m, q, x) = (m.approx_f64(), q.approx_f64(), x.approx_f64());
    pair(kernel::msm(Radial::Second, m, q, x))
}
