//! `2F1(a, b; c; z)` by analytic continuation along a path in `z` (#353), for the points where the
//! terms of every transformation cancel and neither `z` nor `z / (z - 1)` is well inside the unit
//! disk, as around `exp(±iπ/3)`. Not in xsf; written from DLMF 15.2.1 and 15.10.1.
//!
//! The Gauss series gives `F` and `F'` at a first point, and Taylor series of the solution of the
//! hypergeometric equation carry both to `z`. No Gamma function appears. The arithmetic is
//! `astro-float-num`; the whole path is run at two precisions, and the value is returned only
//! where they agree: rounding and truncation errors of the second are smaller by the difference.
use astro_float_num::{BigFloat as B, RoundingMode as R};
use num_complex::Complex;

use super::{exact, WideComplex, ONE};

/// Working precisions in bits; each is accepted by comparison with the one before.
const PRECISIONS: [usize; 5] = [192, 320, 640, 1_280, 2_560];
/// Agreement of two precisions, relative: `2^-60`.
const AGREE: i32 = 60;
/// Largest parameter: the terms of a step can grow over about this many indices.
const MAX_PARAMETER: f64 = 2_000.0;
/// Steps of a path. Each at most halves the distance to 0 or 1, or grows `|z|` by a half.
const MAX_STEPS: usize = 80;
const MAX_TERMS: usize = 20_000;
const RM: R = R::ToEven;

fn sub(u: &WideComplex, v: &WideComplex, p: usize) -> WideComplex {
    WideComplex {
        re: u.re.sub(&v.re, p, RM),
        im: u.im.sub(&v.im, p, RM),
    }
}

/// The path to `z`: `f64` points, the first in the disk where the Gauss series is summed. A target
/// next to or on the cut `[1, ∞)` is reached past `1 ± i`, on the cut from the side that the sign of
/// the zero imaginary part names, as the powers and logarithms of the transformations do.
fn path(z: Complex<f64>) -> Option<Vec<Complex<f64>>> {
    let mut targets = Vec::new();
    if z.re > 1.0 && z.im.abs() < 0.5 {
        targets.push(Complex::new(1.0, 1.0_f64.copysign(z.im)));
    }
    targets.push(z);
    let first = targets[0];
    let mut w = first * (0.5 / first.norm()).min(1.0);
    let mut points = vec![w];
    for target in targets {
        while w != target {
            let reach = w.norm().min((w - 1.0).norm());
            let d = target - w;
            w = if d.norm() <= 0.6 * reach {
                target
            } else {
                w + d * (0.5 * reach / d.norm())
            };
            points.push(w);
            if points.len() > MAX_STEPS {
                return None;
            }
        }
    }
    Some(points)
}

/// The sums `Σ t_n` and `Σ n t_n` of terms that `next(n)` returns in order from `n = 0`. Ended where
/// eight terms in a row, past the indices over which they can still grow, are below `2^-p` of the
/// larger sum.
fn sums(
    settled: usize,
    p: usize,
    mut next: impl FnMut(usize) -> WideComplex,
) -> Option<(WideComplex, WideComplex)> {
    let mut value = WideComplex::new(super::ZERO, p);
    let mut slope = value.clone();
    let mut small = 0;
    for n in 0..MAX_TERMS {
        let t = next(n);
        if t.re.is_nan() || t.im.is_nan() || t.re.is_inf() || t.im.is_inf() {
            return None;
        }
        let nt = t.scale(&B::from_f64(n as f64, p), p);
        value = value.add(&t, p);
        slope = slope.add(&nt, p);
        let negligible = i64::from(nt.exponent().max(t.exponent())) + (p as i64)
            < i64::from(value.exponent().max(slope.exponent()));
        small = if negligible { small + 1 } else { 0 };
        if small >= 8 && n > settled {
            return Some((value, slope));
        }
    }
    None
}

/// `F` at the end of `points` with `p` bits.
fn run(a: f64, b: f64, c: f64, points: &[Complex<f64>], p: usize) -> Option<WideComplex> {
    let real = |v: f64| exact(v, p);
    let (aa, bb, cc, one) = (real(a), real(b), real(c), real(1.0));
    let settled = (a.abs() + b.abs() + c.abs()) as usize + 2;
    let start = WideComplex::new(*points.first()?, p);
    // (n + a)(n + b)
    let quadratic = |n: usize| {
        let n = real(n as f64);
        aa.add(&n, p, RM).mul(&bb.add(&n, p, RM), p, RM)
    };
    // The Gauss series: `z F' = Σ n t_n`.
    let mut term = WideComplex::new(ONE, p);
    let (mut f, slope) = sums(settled, p, |n| {
        if n > 0 {
            let k = n - 1;
            let den = cc.add(&real(k as f64), p, RM).mul(&real(n as f64), p, RM);
            term = term.mul(&start, p).scale(&quadratic(k).div(&den, p, RM), p);
        }
        term.clone()
    })?;
    let mut df = slope.div(&start, p);
    let unit = WideComplex::new(ONE, p);
    // a + b + 1
    let s = aa.add(&bb, p, RM).add(&one, p, RM);
    for pair in points.windows(2) {
        let w = WideComplex::new(pair[0], p);
        let h = sub(&WideComplex::new(pair[1], p), &w, p);
        // DLMF 15.10.1 for `F(w + h) = Σ t_n`, `t_n = F^(n)(w) h^n / n!`:
        // `(n+2)(n+1) t_(n+2) = (n+a)(n+b) P t_n - (n+1)(n Q + S) t_(n+1)`.
        let over = h.div(&w.mul(&sub(&unit, &w, p), p), p);
        let pp = over.mul(&h, p);
        let two_w = w.scale(&real(2.0), p);
        let qq = over.mul(&sub(&unit, &two_w, p), p);
        let mut linear = w.scale(&s, p);
        linear = sub(
            &WideComplex {
                re: cc.clone(),
                im: real(0.0),
            },
            &linear,
            p,
        );
        let ss = over.mul(&linear, p);
        let mut previous = f.clone();
        let mut current = df.mul(&h, p);
        let (value, slope) = sums(settled, p, |n| {
            if n == 0 {
                return previous.clone();
            }
            if n >= 2 {
                let k = n - 2;
                let (kf, nf) = (real(k as f64), real(n as f64));
                let den = nf.mul(&real((k + 1) as f64), p, RM);
                let first = previous
                    .mul(&pp, p)
                    .scale(&quadratic(k).div(&den, p, RM), p);
                let factor = qq.scale(&kf, p).add(&ss, p);
                let second = current.mul(&factor, p).scale(&one.div(&nf, p, RM), p);
                previous = std::mem::replace(&mut current, sub(&first, &second, p));
            }
            current.clone()
        })?;
        f = value;
        df = slope.div(&h, p);
    }
    Some(f)
}

/// `2F1(a, b; c; z)` for `c` not a non-positive integer and finite `z` other than 0 and 1. `None` for
/// parameters above [`MAX_PARAMETER`], a path of more than [`MAX_STEPS`] steps (`|z|` above about
/// `1e13`, `|1 - z|` below about `1e-22`), or no two precisions that agree.
pub(super) fn continued(a: f64, b: f64, c: f64, z: Complex<f64>) -> Option<Complex<f64>> {
    // A NaN parameter has been answered before.
    if a.abs().max(b.abs()).max(c.abs()) > MAX_PARAMETER
        || super::is_nonpos_int(c)
        || !(z.re.is_finite() && z.im.is_finite())
        || z == super::ZERO
        || z == ONE
    {
        return None;
    }
    let points = path(z)?;
    let mut last = run(a, b, c, &points, PRECISIONS[0])?;
    for p in PRECISIONS.into_iter().skip(1) {
        let value = run(a, b, c, &points, p)?;
        if sub(&value, &last, p).exponent().saturating_add(AGREE) <= value.exponent() {
            return Some(value.value());
        }
        last = value;
    }
    None
}
