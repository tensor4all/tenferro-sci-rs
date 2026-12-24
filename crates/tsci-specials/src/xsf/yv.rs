//! Real-order `Y_v` for a real argument, for `f64`.
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d`: `include/xsf/cpu/bessel.h`
//! (`cyl_bessel_y` and `cyl_bessel_ye` for real `T`), `include/xsf/cephes/yv.h`
//! (`yv`), `include/xsf/cephes/jv.h` (`jv` and its `detail` helpers, which
//! `yv` needs) and `include/xsf/cephes/airy.h` (`airy`).
//! Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987, 1989,
//! 1992, 2000 by Stephen L. Moshier; C++ translation and the wrappers
//! Copyright (C) 2024 SciPy developers. BSD-3-Clause
//! (`LICENSE-BSD-3-Clause-xsf`, `LICENSE-BSD-3-Clause-cephes`).
//!
//! The AMOS route is [`super::bessel_complex`]. SciPy 1.16.3 carries xsf
//! `33768a09623689efdf7bcaf0afa167341dda0758`, whose route is the same; it
//! differs in the sign of an overflowed `yve` (`+inf` there, `-inf` here and in
//! the mathematics), in the Airy phase of `cephes::airy` and in the recurrence
//! overflow of `cephes::jv`.
//!
//! Deviations from upstream:
//!
//! * Where AMOS overflows `Y_abs(v)(x)` at `x > 0` (`abs(Y)` above about
//!   `1e304`, and every `x` below about `2.2e-305`), xsf returns `-inf` also for
//!   finite values (`yv(0, 1e-307)` is `-450.1`) and reflects that infinity into
//!   wrong values (`yv(-0.5, 1e-310)` is `-4.9e138` for `8.0e-156`). This port
//!   evaluates those inputs with the crate's real-order recurrence.
//! * At `x = 0` a negative half-integer order gives the limit `(-1)^n 0` of
//!   `(-1)^n J_(n+1/2)`; xsf gives an infinity, from the rounding of
//!   `cos(pi v)`.
//! * `cephes::j0`, `j1` and `yn` are the crate's kernels (bounded work), and
//!   `cbrt` is libm's.
//! * NaN and infinities instead of `sf_error`.

use num_complex::Complex;

use super::bessel_complex as amos;
use super::consts::{MACHEP, MAXGAM, MAXLOG, SQRT1OPI};
use super::dd_real::{frexp_f64, DD};
use super::gamma::{lgam_sgn, rgamma};
use super::j0::j0;
use super::j1::j1;
use super::polevl::{p1evl, polevl};
use super::yn::yn;
use super::{cospi, sinpi};
use crate::generic::bessel_jv::second_kind;

/// Whether AMOS overflows the non-negative order at a positive argument, for
/// finite `v` (the module's first deviation).
fn overflows(v: f64, x: f64, ye: bool) -> bool {
    if !(x > 0.0 && x.is_finite() && v.is_finite()) {
        return false;
    }
    let z = Complex::new(x, 0.0);
    let y = if ye {
        amos::cyl_bessel_ye(v.abs(), z)
    } else {
        amos::cyl_bessel_y(v.abs(), z)
    };
    y.re == f64::NEG_INFINITY
}

/// `cyl_bessel_y(double v, double x)`.
pub(crate) fn cyl_bessel_y(v: f64, x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 && v < 0.0 && v.is_finite() && v != v.floor() && cospi(v) == 0.0 {
        return 0.0_f64.copysign(sinpi(-v));
    }
    if overflows(v, x, false) {
        return second_kind::positive_argument(v, x);
    }
    let y = amos::cyl_bessel_y(v, Complex::new(x, 0.0)).re;
    if y.is_nan() {
        return yv(v, x);
    }
    y
}

/// `cyl_bessel_ye(double v, double x)`: the scale `exp(-abs(Im x))` is 1.
pub(crate) fn cyl_bessel_ye(v: f64, x: f64) -> f64 {
    // SciPy's value at 0 for every order (AMOS rejects `z = 0`; xsf's
    // half-integer reflection would drop that NaN).
    if x < 0.0 || x == 0.0 {
        return f64::NAN;
    }
    if overflows(v, x, true) {
        return second_kind::positive_argument(v, x);
    }
    amos::cyl_bessel_ye(v, Complex::new(x, 0.0)).re
}

/// `cephes::yv`.
fn yv(v: f64, x: f64) -> f64 {
    if v == v.floor() && v.abs() <= f64::from(i32::MAX) {
        return yn(v as i64, x);
    } else if v == v.floor() {
        // Zero in denominator.
        return f64::NAN;
    }
    let t = core::f64::consts::PI * v;
    let y = (t.cos() * jv(v, x) - jv(-v, x)) / t.sin();
    if y.is_infinite() {
        if v > 0.0 {
            return f64::NEG_INFINITY;
        } else if v < -1e10 {
            // Whether it is +inf or -inf is numerically ill-defined.
            return f64::NAN;
        }
    }
    y
}

const BIG: f64 = 1.44115188075855872E+17;

/// `detail::jv_recur`: reduce the order by backward recurrence (AMS55 9.1.27
/// and 9.1.73). Returns the value and stores the order reached in `newn`.
fn jv_recur(n: &mut f64, x: f64, newn: &mut f64, cancel: bool) -> f64 {
    const MAXITER: i32 = 22000;
    let mut miniter = (x.abs() - n.abs()) as i32;
    if miniter < 1 {
        miniter = 1;
    }
    let mut nflag = if *n < 0.0 { 1 } else { 0 };
    let mut ans;
    loop {
        let mut pkm2 = 0.0;
        let mut qkm2 = 1.0;
        let mut pkm1 = x;
        let mut qkm1 = *n + *n;
        let xk = -x * x;
        let mut yk = qkm1;
        ans = 0.0;
        let mut ctr: i32 = 0;
        loop {
            yk += 2.0;
            let pk = pkm1 * yk + pkm2 * xk;
            let qk = qkm1 * yk + qkm2 * xk;
            pkm2 = pkm1;
            pkm1 = pk;
            qkm2 = qkm1;
            qkm1 = qk;
            let r = if qk != 0.0 && ctr > miniter {
                pk / qk
            } else {
                0.0
            };
            let t = if r != 0.0 {
                let t = ((ans - r) / r).abs();
                ans = r;
                t
            } else {
                1.0
            };
            ctr += 1;
            if ctr > MAXITER || t < MACHEP {
                break;
            }
            if pk.abs() > BIG {
                pkm2 /= BIG;
                pkm1 /= BIG;
                qkm2 /= BIG;
                qkm1 /= BIG;
            }
            // `while (t > MACHEP)`: a NaN ends the loop.
            if t.is_nan() || t <= MACHEP {
                break;
            }
        }
        if ans == 0.0 {
            ans = 1.0;
        }
        // Change n to n-1 if n < 0 and the continued fraction is small.
        if nflag > 0 && ans.abs() < 0.125 {
            nflag = -1;
            *n -= 1.0;
            continue;
        }
        break;
    }
    let kf = *newn;
    // Backward recurrence J_(k-1) = (2k/x) J_k - J_(k+1).
    let mut pk = 1.0;
    let mut pkm1 = 1.0 / ans;
    let mut k = *n - 1.0;
    let mut r = 2.0 * k;
    let mut pkm2;
    loop {
        pkm2 = (pkm1 * r - pk * x) / x;
        pk = pkm1;
        pkm1 = pkm2;
        r -= 2.0;
        k -= 1.0;
        // `while (k > kf + 0.5)`: a NaN ends the loop.
        if k.is_nan() || k <= kf + 0.5 {
            break;
        }
    }
    // Take the larger of the last two iterates.
    if cancel && kf >= 0.0 && pk.abs() > pkm1.abs() {
        k += 1.0;
        pkm2 = pk;
    }
    *newn = k;
    pkm2
}

/// `detail::jv_jvs`: the ascending power series (AMS55 9.1.10).
fn jv_jvs(n: f64, x: f64) -> f64 {
    let z = -x * x / 4.0;
    let mut u = 1.0;
    let mut y = u;
    let mut k = 1.0;
    let mut t = 1.0;
    while t > MACHEP {
        u *= z / (k * (n + k));
        y += u;
        k += 1.0;
        if y != 0.0 {
            t = (u / y).abs();
        }
    }
    let (_, ex) = frexp_f64(0.5 * x);
    let ex = (f64::from(ex) * n) as i32;
    if ex > -1023 && ex < 1023 && n > 0.0 && n < MAXGAM - 1.0 {
        y * ((0.5 * x).powf(n) * rgamma(n + 1.0))
    } else {
        let (lg, mut sgngam) = lgam_sgn(n + 1.0);
        let mut t = n * (0.5 * x).ln() - lg;
        if y < 0.0 {
            sgngam = -sgngam;
            y = -y;
        }
        t += y.ln();
        if t < -MAXLOG {
            return 0.0;
        }
        if t > MAXLOG {
            return sgngam * f64::INFINITY;
        }
        sgngam * t.exp()
    }
}

/// `detail::jv_hankel`: Hankel's asymptotic expansion (AMS55 9.2.5).
fn jv_hankel(n: f64, x: f64) -> f64 {
    let m = 4.0 * n * n;
    let mut j = 1.0;
    let z = 8.0 * x;
    let mut k = 1.0;
    let mut p = 1.0;
    let mut u = (m - 1.0) / z;
    let mut q = u;
    let mut sign = 1.0;
    let mut conv = 1.0;
    let mut flag = false;
    let mut t = 1.0;
    let mut pp = 1.0e38;
    let mut qq = 1.0e38;
    while t > MACHEP {
        k += 2.0;
        j += 1.0;
        sign = -sign;
        u *= (m - k * k) / (j * z);
        p += sign * u;
        k += 2.0;
        j += 1.0;
        u *= (m - k * k) / (j * z);
        q += sign * u;
        t = (u / p).abs();
        if t < conv {
            conv = t;
            qq = q;
            pp = p;
            flag = true;
        }
        // Stop if the terms start getting larger.
        if flag && t > conv {
            break;
        }
    }
    let u = x - (0.5 * n + 0.25) * core::f64::consts::PI;
    (2.0 / (core::f64::consts::PI * x)).sqrt() * (pp * u.cos() - qq * u.sin())
}

const PF2: [f64; 2] = [-9.0000000000000000000e-2, 8.5714285714285714286e-2];
const PF3: [f64; 3] = [
    1.3671428571428571429e-1,
    -5.4920634920634920635e-2,
    -4.4444444444444444444e-3,
];
const PF4: [f64; 4] = [
    1.3500000000000000000e-3,
    -1.6036054421768707483e-1,
    4.2590187590187590188e-2,
    2.7330447330447330447e-3,
];
const PG1: [f64; 2] = [-2.4285714285714285714e-1, 1.4285714285714285714e-2];
const PG2: [f64; 3] = [
    -9.0000000000000000000e-3,
    1.9396825396825396825e-1,
    -1.1746031746031746032e-2,
];
const PG3: [f64; 3] = [
    1.9607142857142857143e-2,
    -1.5983694083694083694e-1,
    6.3838383838383838384e-3,
];

/// `detail::jv_jnt`: the expansion for the transition region (AMS55 9.3.23).
fn jv_jnt(n: f64, x: f64) -> f64 {
    let cbn = n.cbrt();
    let z = (x - n) / cbn;
    let cbtwo = 2.0_f64.cbrt();
    let (ai, aip, _, _) = airy(-cbtwo * z);
    let zz = z * z;
    let z3 = zz * z;
    let f = [
        1.0,
        -z / 5.0,
        polevl(z3, &PF2) * zz,
        polevl(z3, &PF3),
        polevl(z3, &PF4) * z,
    ];
    let g = [
        0.3 * zz,
        polevl(z3, &PG1),
        polevl(z3, &PG2) * z,
        polevl(z3, &PG3) * zz,
    ];
    let mut pp = 0.0;
    let mut qq = 0.0;
    let mut nk = 1.0;
    let n23 = (n * n).cbrt();
    for k in 0..=4 {
        pp += f[k] * nk;
        if k != 4 {
            qq += g[k] * nk;
        }
        nk /= n23;
    }
    cbtwo * ai * pp / cbn + 4.0_f64.cbrt() * aip * qq / n
}

#[allow(clippy::excessive_precision)]
const LAMBDA: [f64; 11] = [
    1.0,
    1.041666666666666666666667E-1,
    8.355034722222222222222222E-2,
    1.282265745563271604938272E-1,
    2.918490264641404642489712E-1,
    8.816272674437576524187671E-1,
    3.321408281862767544702647E+0,
    1.499576298686255465867237E+1,
    7.892301301158651813848139E+1,
    4.744515388682643231611949E+2,
    3.207490090890661934704328E+3,
];
#[allow(clippy::excessive_precision)]
const MU: [f64; 11] = [
    1.0,
    -1.458333333333333333333333E-1,
    -9.874131944444444444444444E-2,
    -1.433120539158950617283951E-1,
    -3.172272026784135480967078E-1,
    -9.424291479571202491373028E-1,
    -3.511203040826354261542798E+0,
    -1.572726362036804512982712E+1,
    -8.228143909718594444224656E+1,
    -4.923553705236705240352022E+2,
    -3.316218568547972508762102E+3,
];
#[allow(clippy::excessive_precision)]
const P1: [f64; 2] = [
    -2.083333333333333333333333E-1,
    1.250000000000000000000000E-1,
];
#[allow(clippy::excessive_precision)]
const P2: [f64; 3] = [
    3.342013888888888888888889E-1,
    -4.010416666666666666666667E-1,
    7.031250000000000000000000E-2,
];
#[allow(clippy::excessive_precision)]
const P3: [f64; 4] = [
    -1.025812596450617283950617E+0,
    1.846462673611111111111111E+0,
    -8.912109375000000000000000E-1,
    7.324218750000000000000000E-2,
];
#[allow(clippy::excessive_precision)]
const P4: [f64; 5] = [
    4.669584423426247427983539E+0,
    -1.120700261622299382716049E+1,
    8.789123535156250000000000E+0,
    -2.364086914062500000000000E+0,
    1.121520996093750000000000E-1,
];
#[allow(clippy::excessive_precision)]
const P5: [f64; 6] = [
    -2.8212072558200244877E1,
    8.4636217674600734632E1,
    -9.1818241543240017361E1,
    4.2534998745388454861E1,
    -7.3687943594796316964E0,
    2.27108001708984375E-1,
];
#[allow(clippy::excessive_precision)]
const P6: [f64; 7] = [
    2.1257013003921712286E2,
    -7.6525246814118164230E2,
    1.0599904525279998779E3,
    -6.9957962737613254123E2,
    2.1819051174421159048E2,
    -2.6491430486951555525E1,
    5.7250142097473144531E-1,
];
#[allow(clippy::excessive_precision)]
const P7: [f64; 8] = [
    -1.9194576623184069963E3,
    8.0617221817373093845E3,
    -1.3586550006434137439E4,
    1.1655393336864533248E4,
    -5.3056469786134031084E3,
    1.2009029132163524628E3,
    -1.0809091978839465550E2,
    1.7277275025844573975E0,
];

/// `detail::jv_jnx`: the uniform expansion for large `n` (AMS55 9.3.35).
fn jv_jnx(n: f64, x: f64) -> f64 {
    // Transition region if x is very close to n.
    let cbn = n.cbrt();
    let z = (x - n) / cbn;
    if z.abs() <= 0.7 {
        return jv_jnt(n, x);
    }
    let z = x / n;
    let zz = 1.0 - z * z;
    if zz == 0.0 {
        return 0.0;
    }
    let (sz, t, zeta, nflg);
    if zz > 0.0 {
        sz = zz.sqrt();
        t = 1.5 * (((1.0 + sz) / z).ln() - sz); // zeta^(3/2)
        zeta = (t * t).cbrt();
        nflg = 1.0;
    } else {
        sz = (-zz).sqrt();
        t = 1.5 * (sz - (1.0 / z).acos());
        zeta = -(t * t).cbrt();
        nflg = -1.0;
    }
    let z32i = (1.0 / t).abs();
    let sqz = t.cbrt();
    let n23 = (n * n).cbrt();
    let (ai, aip, _, _) = airy(n23 * zeta);

    let zzi = 1.0 / zz;
    let mut u = [0.0; 8];
    u[0] = 1.0;
    u[1] = polevl(zzi, &P1) / sz;
    u[2] = polevl(zzi, &P2) / zz;
    u[3] = polevl(zzi, &P3) / (sz * zz);
    let mut pp = zz * zz;
    u[4] = polevl(zzi, &P4) / pp;
    u[5] = polevl(zzi, &P5) / (pp * sz);
    pp *= zz;
    u[6] = polevl(zzi, &P6) / pp;
    u[7] = polevl(zzi, &P7) / (pp * sz);

    let mut pp = 0.0;
    let mut qq = 0.0;
    let mut np = 1.0;
    // Flags to stop when the terms get larger.
    let mut doa = true;
    let mut dob = true;
    let mut akl = f64::INFINITY;
    let mut bkl = f64::INFINITY;
    for k in 0..=3_usize {
        let tk = 2 * k;
        let tkp1 = tk + 1;
        let mut zp = 1.0;
        let mut ak = 0.0;
        let mut bk = 0.0;
        for s in 0..=tk {
            if doa {
                let sign = if (s & 3) > 1 { nflg } else { 1.0 };
                ak += sign * MU[s] * zp * u[tk - s];
            }
            if dob {
                let m = tkp1 - s;
                let sign = if ((m + 1) & 3) > 1 { nflg } else { 1.0 };
                bk += sign * LAMBDA[s] * zp * u[m];
            }
            zp *= z32i;
        }
        if doa {
            ak *= np;
            let t = ak.abs();
            if t < akl {
                akl = t;
                pp += ak;
            } else {
                doa = false;
            }
        }
        if dob {
            bk += LAMBDA[tkp1] * zp * u[0];
            bk *= -np / sqz;
            let t = bk.abs();
            if t < bkl {
                bkl = t;
                qq += bk;
            } else {
                dob = false;
            }
        }
        if np < MACHEP {
            break;
        }
        np /= n * n;
    }
    // Normalizing factor (4 zeta/(1 - z^2))^(1/4).
    let t = (4.0 * zeta / zz).sqrt().sqrt();
    t * (ai * pp / n.cbrt() + aip * qq / (n23 * n))
}

/// `cephes::jv`.
fn jv(mut n: f64, mut x: f64) -> f64 {
    let mut nint = false; // integer n
    let mut sign = 1.0;
    let an = n.abs();
    let y = an.floor();
    if y == an {
        nint = true;
        let i = (an - 16384.0 * (an / 16384.0).floor()) as i32;
        if n < 0.0 {
            if i & 1 != 0 {
                sign = -sign;
            }
            n = an;
        }
        if x < 0.0 {
            if i & 1 != 0 {
                sign = -sign;
            }
            x = -x;
        }
        if n == 0.0 {
            return j0(x);
        }
        if n == 1.0 {
            return sign * j1(x);
        }
    }
    if x < 0.0 && y != an {
        return sign * f64::NAN;
    }
    if x == 0.0 && n < 0.0 && !nint {
        return f64::INFINITY * rgamma(n + 1.0);
    }
    let mut y = x.abs();
    if y * y < (n + 1.0).abs() * MACHEP {
        return (0.5 * x).powf(n) * rgamma(n + 1.0);
    }
    let mut k = 3.6 * y.sqrt();
    let t = 3.6 * an.sqrt();
    if y < t && an > 21.0 {
        return sign * jv_jvs(n, x);
    }
    if an < k && y > 21.0 {
        return sign * jv_hankel(n, x);
    }

    if an < 500.0 {
        // If x is too large the continued fraction fails; the Hankel
        // expansion is used then.
        let mut q;
        if nint {
            k = 0.0;
            q = jv_recur(&mut n, x, &mut k, true);
            if !q.is_finite() {
                // J_k/J_n overflowed: J_n is tiny and x small relative to n.
                return sign * jv_jvs(n, x);
            }
            if k == 0.0 {
                return sign * (j0(x) / q);
            }
            if k == 1.0 {
                return sign * (j1(x) / q);
            }
        }
        if an > 2.0 * y || ((0.0..20.0).contains(&n) && y > 6.0 && y < 20.0) {
            // Recur backwards from a larger value of n.
            k = n;
            y = y + an + 1.0;
            if y < 30.0 {
                y = 30.0;
            }
            y = n + (y - n).floor();
            q = jv_recur(&mut y, x, &mut k, false);
            return sign * (jv_jvs(y, x) * q);
        }
        if k <= 30.0 {
            k = 2.0;
        } else if k < 90.0 {
            k = (3.0 * k) / 4.0;
        }
        if an > k + 3.0 {
            if n < 0.0 {
                k = -k;
            }
            let frac = n - n.floor();
            k = k.floor() + frac;
            if n > 0.0 {
                q = jv_recur(&mut n, x, &mut k, true);
            } else {
                let mut t = k;
                k = n;
                q = jv_recur(&mut t, x, &mut k, true);
                k = t;
            }
            if q == 0.0 {
                return sign * 0.0;
            }
        } else {
            k = n;
            q = 1.0;
        }
        // Boundary between the power series and the Hankel expansion.
        y = k.abs();
        let t = if y < 26.0 {
            (0.0083 * y + 0.09) * y + 12.9
        } else {
            0.9 * y
        };
        y = if x > t { jv_hankel(k, x) } else { jv_jvs(k, x) };
        if n > 0.0 {
            y /= q;
        } else {
            y *= q;
        }
    } else {
        // Large n: the uniform or transitional expansion, or for x of the
        // order of n^2, where they may blow up, the Hankel expansion.
        if n < 0.0 {
            return sign * f64::NAN;
        }
        let t = x / n / n;
        y = if t > 0.3 {
            jv_hankel(n, x)
        } else {
            jv_jnx(n, x)
        };
    }
    sign * y
}

const AIRY_C1: f64 = 0.35502805388781723926;
const AIRY_C2: f64 = 0.258819403792806798405;
const MAXAIRY: f64 = 103.892;
#[allow(clippy::excessive_precision)]
const AN: [f64; 8] = [
    3.46538101525629032477E-1,
    1.20075952739645805542E1,
    7.62796053615234516538E1,
    1.68089224934630576269E2,
    1.59756391350164413639E2,
    7.05360906840444183113E1,
    1.40264691163389668864E1,
    9.99999999999999995305E-1,
];
#[allow(clippy::excessive_precision)]
const AD: [f64; 8] = [
    5.67594532638770212846E-1,
    1.47562562584847203173E1,
    8.45138970141474626562E1,
    1.77318088145400459522E2,
    1.64234692871529701831E2,
    7.14778400825575695274E1,
    1.40959135607834029598E1,
    1.00000000000000000470E0,
];
#[allow(clippy::excessive_precision)]
const APN: [f64; 8] = [
    6.13759184814035759225E-1,
    1.47454670787755323881E1,
    8.20584123476060982430E1,
    1.71184781360976385540E2,
    1.59317847137141783523E2,
    6.99778599330103016170E1,
    1.39470856980481566958E1,
    1.00000000000000000550E0,
];
#[allow(clippy::excessive_precision)]
const APD: [f64; 8] = [
    3.34203677749736953049E-1,
    1.11810297306158156705E1,
    7.11727352147859965283E1,
    1.58778084372838313640E2,
    1.53206427475809220834E2,
    6.86752304592780337944E1,
    1.38498634758259442477E1,
    9.99999999999999994502E-1,
];
#[allow(clippy::excessive_precision)]
const BN16: [f64; 5] = [
    -2.53240795869364152689E-1,
    5.75285167332467384228E-1,
    -3.29907036873225371650E-1,
    6.44404068948199951727E-2,
    -3.82519546641336734394E-3,
];
#[allow(clippy::excessive_precision)]
const BD16: [f64; 5] = [
    -7.15685095054035237902E0,
    1.06039580715664694291E1,
    -5.23246636471251500874E0,
    9.57395864378383833152E-1,
    -5.50828147163549611107E-2,
];
#[allow(clippy::excessive_precision)]
const BPPN: [f64; 5] = [
    4.65461162774651610328E-1,
    -1.08992173800493920734E0,
    6.38800117371827987759E-1,
    -1.26844349553102907034E-1,
    7.62487844342109852105E-3,
];
#[allow(clippy::excessive_precision)]
const BPPD: [f64; 5] = [
    -8.70622787633159124240E0,
    1.38993162704553213172E1,
    -7.14116144616431159572E0,
    1.34008595960680518666E0,
    -7.84273211323341930448E-2,
];
#[allow(clippy::excessive_precision)]
const AFN: [f64; 9] = [
    -1.31696323418331795333E-1,
    -6.26456544431912369773E-1,
    -6.93158036036933542233E-1,
    -2.79779981545119124951E-1,
    -4.91900132609500318020E-2,
    -4.06265923594885404393E-3,
    -1.59276496239262096340E-4,
    -2.77649108155232920844E-6,
    -1.67787698489114633780E-8,
];
#[allow(clippy::excessive_precision)]
const AFD: [f64; 9] = [
    1.33560420706553243746E1,
    3.26825032795224613948E1,
    2.67367040941499554804E1,
    9.18707402907259625840E0,
    1.47529146771666414581E0,
    1.15687173795188044134E-1,
    4.40291641615211203805E-3,
    7.54720348287414296618E-5,
    4.51850092970580378464E-7,
];
#[allow(clippy::excessive_precision)]
const AGN: [f64; 11] = [
    1.97339932091685679179E-2,
    3.91103029615688277255E-1,
    1.06579897599595591108E0,
    9.39169229816650230044E-1,
    3.51465656105547619242E-1,
    6.33888919628925490927E-2,
    5.85804113048388458567E-3,
    2.82851600836737019778E-4,
    6.98793669997260967291E-6,
    8.11789239554389293311E-8,
    3.41551784765923618484E-10,
];
#[allow(clippy::excessive_precision)]
const AGD: [f64; 10] = [
    9.30892908077441974853E0,
    1.98352928718312140417E1,
    1.55646628932864612953E1,
    5.47686069422975497931E0,
    9.54293611618961883998E-1,
    8.64580826352392193095E-2,
    4.12656523824222607191E-3,
    1.01259085116509135510E-4,
    1.17166733214413521882E-6,
    4.91834570062930015649E-9,
];
#[allow(clippy::excessive_precision)]
const APFN: [f64; 9] = [
    1.85365624022535566142E-1,
    8.86712188052584095637E-1,
    9.87391981747398547272E-1,
    4.01241082318003734092E-1,
    7.10304926289631174579E-2,
    5.90618657995661810071E-3,
    2.33051409401776799569E-4,
    4.08718778289035454598E-6,
    2.48379932900442457853E-8,
];
#[allow(clippy::excessive_precision)]
const APFD: [f64; 9] = [
    1.47345854687502542552E1,
    3.75423933435489594466E1,
    3.14657751203046424330E1,
    1.09969125207298778536E1,
    1.78885054766999417817E0,
    1.41733275753662636873E-1,
    5.44066067017226003627E-3,
    9.39421290654511171663E-5,
    5.65978713036027009243E-7,
];
#[allow(clippy::excessive_precision)]
const APGN: [f64; 11] = [
    -3.55615429033082288335E-2,
    -6.37311518129435504426E-1,
    -1.70856738884312371053E0,
    -1.50221872117316635393E0,
    -5.63606665822102676611E-1,
    -1.02101031120216891789E-1,
    -9.48396695961445269093E-3,
    -4.60325307486780994357E-4,
    -1.14300836484517375919E-5,
    -1.33415518685547420648E-7,
    -5.63803833958893494476E-10,
];
#[allow(clippy::excessive_precision)]
const APGD: [f64; 10] = [
    9.85865801696130355144E0,
    2.16401867356585941885E1,
    1.73130776389749389525E1,
    6.17872175280828766327E0,
    1.08848694396321495475E0,
    9.95005543440888479402E-2,
    4.78468199683886610842E-3,
    1.18159633322838625562E-4,
    1.37480673554219441465E-6,
    5.79912514929147598821E-9,
];

/// `cephes::airy`: `(Ai, Ai', Bi, Bi')`.
fn airy(x: f64) -> (f64, f64, f64, f64) {
    if x > MAXAIRY {
        return (0.0, 0.0, f64::INFINITY, f64::INFINITY);
    }
    if x < -2.09 {
        let t = (-x).sqrt();
        let zeta = -2.0 * x * t / 3.0;
        // theta = zeta + pi/4 in double-double, with
        // sqrt(-x) = t + (-x - t^2)/(2 t).
        let tt = t * t;
        let e = t.mul_add(t, -tt);
        let th = DD::new(t, ((-x - tt) - e) / (2.0 * t)) * (-x) * (DD::from(2.0) / 3.0)
            + 0.25 * core::f64::consts::PI;
        let f = th.hi.sin() * th.lo.cos() + th.hi.cos() * th.lo.sin();
        let g = th.hi.cos() * th.lo.cos() - th.hi.sin() * th.lo.sin();
        let t = t.sqrt();
        let k = SQRT1OPI / t;
        let z = 1.0 / zeta;
        let zz = z * z;
        let uf = 1.0 + zz * polevl(zz, &AFN) / p1evl(zz, &AFD);
        let ug = z * polevl(zz, &AGN) / p1evl(zz, &AGD);
        let ai = k * (f * uf - g * ug);
        let bi = k * (g * uf + f * ug);
        let uf = 1.0 + zz * polevl(zz, &APFN) / p1evl(zz, &APFD);
        let ug = z * polevl(zz, &APGN) / p1evl(zz, &APGD);
        let k = SQRT1OPI * t;
        let aip = -k * (g * uf + f * ug);
        let bip = k * (f * uf - g * ug);
        return (ai, aip, bi, bip);
    }

    let (mut ai, mut aip) = (0.0, 0.0);
    let mut large = false; // x >= 2.09: Ai and Ai' are done
    if x >= 2.09 {
        large = true;
        let t = x.sqrt();
        let zeta = 2.0 * x * t / 3.0;
        let g = zeta.exp();
        let t = t.sqrt();
        let k = 2.0 * t * g;
        let z = 1.0 / zeta;
        let f = polevl(z, &AN) / polevl(z, &AD);
        ai = SQRT1OPI * f / k;
        let k = -0.5 * SQRT1OPI * t / g;
        let f = polevl(z, &APN) / polevl(z, &APD);
        aip = f * k;
        if x > 8.3203353 {
            // zeta > 16
            let f = z * polevl(z, &BN16) / p1evl(z, &BD16);
            let k = SQRT1OPI * g;
            let bi = k * (1.0 + f) / t;
            let f = z * polevl(z, &BPPN) / p1evl(z, &BPPD);
            let bip = k * t * (1.0 + f);
            return (ai, aip, bi, bip);
        }
    }

    let sqrt3 = 3.0_f64.sqrt();
    let mut f = 1.0;
    let mut g = x;
    let mut t = 1.0;
    let mut uf = 1.0;
    let mut ug = x;
    let mut k = 1.0;
    let z = x * x * x;
    while t > MACHEP {
        uf *= z;
        k += 1.0;
        uf /= k;
        ug *= z;
        k += 1.0;
        ug /= k;
        uf /= k;
        f += uf;
        k += 1.0;
        ug /= k;
        g += ug;
        t = (uf / f).abs();
    }
    uf = AIRY_C1 * f;
    ug = AIRY_C2 * g;
    if !large {
        ai = uf - ug;
    }
    let bi = sqrt3 * (uf + ug);

    // The derivative.
    k = 4.0;
    uf = x * x / 2.0;
    ug = z / 3.0;
    f = uf;
    g = 1.0 + ug;
    uf /= 3.0;
    t = 1.0;
    while t > MACHEP {
        uf *= z;
        ug /= k;
        k += 1.0;
        ug *= z;
        uf /= k;
        f += uf;
        k += 1.0;
        ug /= k;
        uf /= k;
        g += ug;
        k += 1.0;
        t = (ug / g).abs();
    }
    uf = AIRY_C1 * f;
    ug = AIRY_C2 * g;
    if !large {
        aip = uf - ug;
    }
    let bip = sqrt3 * (uf + ug);
    (ai, aip, bi, bip)
}
