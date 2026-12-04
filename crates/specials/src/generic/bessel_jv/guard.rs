//! Guard arithmetic for the binary64 real-order recurrence. Independently
//! evaluates DLMF 10.2.2, 10.4.2, 10.6.1 and 10.17 with astro-float-num.
//! Df64 never enters this path. Coefficients retain both generated words.
use astro_float_num::{BigFloat as B, Consts, Radix, RoundingMode as R, Sign};
struct Work {
    p: usize,
    cc: Consts,
}
impl Work {
    fn k(&self, x: f64) -> B {
        B::from_f64(x, self.p)
    }
    fn add(&self, a: &B, b: &B) -> B {
        a.add(b, self.p, R::ToEven)
    }
    fn sub(&self, a: &B, b: &B) -> B {
        a.sub(b, self.p, R::ToEven)
    }
    fn mul(&self, a: &B, b: &B) -> B {
        a.mul(b, self.p, R::ToEven)
    }
    fn div(&self, a: &B, b: &B) -> B {
        a.div(b, self.p, R::ToEven)
    }
    fn tiny(&self, x: &B) -> bool {
        x.is_zero() || x.exponent().is_some_and(|e| e < -170)
    }
    fn rgamma(&self, z: &B) -> B {
        let mut r = self.k(0.);
        for &(h, l) in super::tables::RGAMMA.iter().rev() {
            r = self.add(&self.mul(&r, z), &self.add(&self.k(h), &self.k(l)));
        }
        r
    }
    fn series(&self, nu: &B, x: &B, pref: &B) -> B {
        let z = self.div(&self.mul(x, x).neg(), &self.k(4.));
        let mut term = self.k(1.);
        let mut sum = term.clone();
        for n in 1..500 {
            let nf = self.k(n as f64);
            term = self.mul(&term, &self.div(&z, &self.mul(&nf, &self.add(nu, &nf))));
            sum = self.add(&sum, &term);
            if self.tiny(&self.div(&term, &sum)) {
                break;
            }
        }
        self.mul(pref, &sum)
    }
    fn pair_series(&mut self, mu: &B, x: &B) -> (B, B) {
        let half = self.div(x, &self.k(2.));
        let log = half.ln(self.p, R::ToEven, &mut self.cc);
        let power = self.mul(mu, &log).exp(self.p, R::ToEven, &mut self.cc);
        let pref = self.mul(&power, &self.rgamma(mu));
        let j = self.series(mu, x, &pref);
        let next = self.add(mu, &self.k(1.));
        let j1 = self.series(&next, x, &self.div(&self.mul(&pref, &half), &next));
        (j, j1)
    }
    fn hankel(&mut self, nu: &B, x: &B) -> (B, B) {
        let pi = self.cc.pi(self.p, R::ToEven);
        let phase = self.sub(
            &self.sub(x, &self.div(&self.mul(nu, &pi), &self.k(2.))),
            &self.div(&pi, &self.k(4.)),
        );
        let sn = phase.sin(self.p, R::ToEven, &mut self.cc);
        let cs = phase.cos(self.p, R::ToEven, &mut self.cc);
        let mut a = self.k(1.);
        let mut p = self.k(1.);
        let mut q = self.k(0.);
        for n in 1..200 {
            let odd = self.k((2 * n - 1) as f64);
            let num = self.sub(
                &self.mul(&self.k(4.), &self.mul(nu, nu)),
                &self.mul(&odd, &odd),
            );
            let next = self.mul(&a, &self.div(&num, &self.mul(&self.k((8 * n) as f64), x)));
            if next.abs().cmp(&a.abs()).is_some_and(|o| o > 0) {
                break;
            }
            a = next;
            match n % 4 {
                0 => p = self.add(&p, &a),
                1 => q = self.add(&q, &a),
                2 => p = self.sub(&p, &a),
                _ => q = self.sub(&q, &a),
            }
            if self.tiny(&a) {
                break;
            }
        }
        let amp = self
            .div(&self.k(2.), &self.mul(&pi, x))
            .sqrt(self.p, R::ToEven);
        (
            self.mul(&amp, &self.sub(&self.mul(&cs, &p), &self.mul(&sn, &q))),
            self.mul(&amp, &self.add(&self.mul(&sn, &p), &self.mul(&cs, &q))),
        )
    }
    fn base(&mut self, mu: &B, x: &B, need_y: bool) -> (B, B, B, B) {
        if x.cmp(&self.k(32.)) != Some(-1) {
            let (j, y) = self.hankel(mu, x);
            let (j1, y1) = self.hankel(&self.add(mu, &self.k(1.)), x);
            return (j, j1, y, y1);
        }
        let (j, j1) = self.pair_series(mu, x);
        if !need_y {
            return (j, j1, self.k(0.), self.k(0.));
        }
        let (jm, jm1) = self.pair_series(&mu.neg(), x);
        let pi = self.cc.pi(self.p, R::ToEven);
        let angle = self.mul(mu, &pi);
        let cs = angle.cos(self.p, R::ToEven, &mut self.cc);
        let sn = angle.sin(self.p, R::ToEven, &mut self.cc);
        let y = self.div(&self.sub(&self.mul(&cs, &j), &jm), &sn);
        let y1 = self.div(
            &self.sub(
                &self.sub(
                    &self.mul(&cs, &j1),
                    &self.div(&self.mul(&self.mul(&self.k(2.), mu), &jm), x),
                ),
                &jm1,
            ),
            &sn,
        );
        (j, j1, y, y1)
    }
    fn recur(&self, mu: &B, x: &B, n: usize, a: &B, b: &B) -> B {
        if n == 0 {
            return a.clone();
        }
        let (mut a, mut b) = (a.clone(), b.clone());
        for r in 1..n {
            let next = self.sub(
                &self.div(
                    &self.mul(&self.mul(&self.k(2.), &self.add(mu, &self.k(r as f64))), &b),
                    x,
                ),
                &a,
            );
            a = b;
            b = next;
        }
        b
    }
    fn miller(&self, mu: &B, x: &B, n: usize, j0: &B, j1: &B) -> B {
        let mut old = self.k(0.);
        for extra in [32, 64, 128, 256, 512, 1024, 2048, 4096] {
            let mut cur = self.k(1.);
            let mut next = self.k(0.);
            let mut target = self.k(0.);
            for r in (1..=n + extra).rev() {
                if r == n {
                    target = cur.clone();
                }
                let prev = self.sub(
                    &self.div(
                        &self.mul(
                            &self.mul(&self.k(2.), &self.add(mu, &self.k(r as f64))),
                            &cur,
                        ),
                        x,
                    ),
                    &next,
                );
                next = cur;
                cur = prev;
            }
            let out = if j0.abs().cmp(&j1.abs()).is_some_and(|o| o > 0) {
                self.mul(&self.div(&target, &cur), j0)
            } else {
                self.mul(&self.div(&target, &next), j1)
            };
            if self.tiny(&self.div(&self.sub(&out, &old), &out)) {
                return out;
            }
            old = out;
        }
        B::from_f64(f64::NAN, self.p)
    }
    fn round(&mut self, x: &B) -> f64 {
        let Ok((sign, d, e)) = x.convert_to_radix(Radix::Bin, R::ToEven, &mut self.cc) else {
            return f64::NAN;
        };
        let sg = if sign == Sign::Neg { -1. } else { 1. };
        if x.is_zero() || e < -1074 {
            return 0_f64.copysign(sg);
        }
        if e > 1024 {
            return f64::INFINITY.copysign(sg);
        }
        let take = 53.min((e + 1074) as usize);
        let mut n = d
            .iter()
            .take(take)
            .fold(0_u64, |a, &b| (a << 1) | u64::from(b));
        if d.get(take) == Some(&1) && (n % 2 == 1 || d.iter().skip(take + 1).any(|&b| b != 0)) {
            n += 1;
        }
        super::super::ldexp(n as f64, e - take as i32).copysign(sg)
    }
}
/// Inputs are finite, abs(v)<16384 and abs(x)>2; domain checked by caller.
pub(super) fn jv(v: f64, x: f64) -> f64 {
    let n = v.abs().round() as usize;
    let mu = v.abs() - n as f64;
    let need_y = v < 0. && mu != 0.;
    let extra = if need_y {
        (-mu.abs().log2()).max(0.) as usize
    } else {
        0
    };
    let p = 256 + extra.max(x.abs().log2().max(0.) as usize);
    let Ok(cc) = Consts::new() else {
        return f64::NAN;
    };
    let mut w = Work { p, cc };
    let m = w.k(mu);
    let xx = w.k(x.abs());
    let (a, b, y0, y1) = w.base(&m, &xx, need_y);
    let j = if n == 0 {
        a
    } else if x.abs() > v.abs() + 16. {
        w.recur(&m, &xx, n, &a, &b)
    } else {
        w.miller(&m, &xx, n, &a, &b)
    };
    let mut out = if need_y {
        let y = w.recur(&m, &xx, n, &y0, &y1);
        let pi = w.cc.pi(p, R::ToEven);
        let angle = w.mul(&m, &pi);
        let cs = angle.cos(p, R::ToEven, &mut w.cc);
        let sn = angle.sin(p, R::ToEven, &mut w.cc);
        let z = w.sub(&w.mul(&cs, &j), &w.mul(&sn, &y));
        if n % 2 == 1 {
            z.neg()
        } else {
            z
        }
    } else if v < 0. && n % 2 == 1 {
        j.neg()
    } else {
        j
    };
    if x < 0. && n % 2 == 1 {
        out = out.neg();
    }
    w.round(&out)
}
