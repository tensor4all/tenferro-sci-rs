//! The hyperbolic sine and cosine integrals Shi and Chi for real `x`, for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/shichi.h` (`shichi`, `detail::hyp3f0`) at
//! commit `31177fd9a458539cf05c04d215341245d0245e53`; xsf's public real
//! overload `shichi(double, double&, double&)` of `include/xsf/sici.h` only
//! calls it (the complex overloads of that header are not ported).
//! Cephes Math Library Release 2.0, Copyright 1984, 1987 by Stephen L.
//! Moshier; C++ translation by SciPy developers (2024); the asymptotic
//! expansions for `x > 88` (`hyp3f0`) are a SciPy change.
//!
//! Deviation from upstream: for `710.48 < |x| < 717.05`, where xsf's `cosh(x)` and `sinh(x)`
//! overflow and it returns `±inf` although `Shi` and `Chi` (about `e^x/(2x)`) are finite, the
//! asymptotic expansion is scaled by `e^x/2` in two halves (`docs/upstream-issues.md`).
//!
//! Deviation from upstream: for `|x|` in `[0.4375, 0.625]`, about Chi's positive zero 0.5238,
//! Chi is evaluated as the distance to the zero times a polynomial, generated independently
//! from DLMF 6.2.16 by `scripts/gen_chi_f64.py`. xsf's `gamma + ln(x) + c` is accurate there
//! in absolute terms only (`docs/upstream-issues.md`).
//!
//! Everywhere else the result is xsf's bit for bit.

use super::consts::{MACHEP, SCIPY_EULER};
use super::polevl::{chbevl, polevl};

mod chi_coefficients;

const SHICHI_S1: [f64; 22] = [
    1.83889230173399459482E-17,
    -9.55485532279655569575E-17,
    2.04326105980879882648E-16,
    1.09896949074905343022E-15,
    -1.31313534344092599234E-14,
    5.93976226264314278932E-14,
    -3.47197010497749154755E-14,
    -1.40059764613117131000E-12,
    9.49044626224223543299E-12,
    -1.61596181145435454033E-11,
    -1.77899784436430310321E-10,
    1.35455469767246947469E-9,
    -1.03257121792819495123E-9,
    -3.56699611114982536845E-8,
    1.44818877384267342057E-7,
    7.82018215184051295296E-7,
    -5.39919118403805073710E-6,
    -3.12458202168959833422E-5,
    8.90136741950727517826E-5,
    2.02558474743846862168E-3,
    2.96064440855633256972E-2,
    1.11847751047257036625E0,
];

const SHICHI_S2: [f64; 23] = [
    -1.05311574154850938805E-17,
    2.62446095596355225821E-17,
    8.82090135625368160657E-17,
    -3.38459811878103047136E-16,
    -8.30608026366935789136E-16,
    3.93397875437050071776E-15,
    1.01765565969729044505E-14,
    -4.21128170307640802703E-14,
    -1.60818204519802480035E-13,
    3.34714954175994481761E-13,
    2.72600352129153073807E-12,
    1.66894954752839083608E-12,
    -3.49278141024730899554E-11,
    -1.58580661666482709598E-10,
    -1.79289437183355633342E-10,
    1.76281629144264523277E-9,
    1.69050228879421288846E-8,
    1.25391771228487041649E-7,
    1.16229947068677338732E-6,
    1.61038260117376323993E-5,
    3.49810375601053973070E-4,
    1.28478065259647610779E-2,
    1.03665722588798326712E0,
];

const SHICHI_C1: [f64; 23] = [
    -8.12435385225864036372E-18,
    2.17586413290339214377E-17,
    5.22624394924072204667E-17,
    -9.48812110591690559363E-16,
    5.35546311647465209166E-15,
    -1.21009970113732918701E-14,
    -6.00865178553447437951E-14,
    7.16339649156028587775E-13,
    -2.93496072607599856104E-12,
    -1.40359438136491256904E-12,
    8.76302288609054966081E-11,
    -4.40092476213282340617E-10,
    -1.87992075640569295479E-10,
    1.31458150989474594064E-8,
    -4.75513930924765465590E-8,
    -2.21775018801848880741E-7,
    1.94635531373272490962E-6,
    4.33505889257316408893E-6,
    -6.13387001076494349496E-5,
    -3.13085477492997465138E-4,
    4.97164789823116062801E-4,
    2.64347496031374526641E-2,
    1.11446150876699213025E0,
];

const SHICHI_C2: [f64; 24] = [
    8.06913408255155572081E-18,
    -2.08074168180148170312E-17,
    -5.98111329658272336816E-17,
    2.68533951085945765591E-16,
    4.52313941698904694774E-16,
    -3.10734917335299464535E-15,
    -4.42823207332531972288E-15,
    3.49639695410806959872E-14,
    6.63406731718911586609E-14,
    -3.71902448093119218395E-13,
    -1.27135418132338309016E-12,
    2.74851141935315395333E-12,
    2.33781843985453438400E-11,
    2.71436006377612442764E-11,
    -2.56600180000355990529E-10,
    -1.61021375163803438552E-9,
    -4.72543064876271773512E-9,
    -3.00095178028681682282E-9,
    7.79387474390914922337E-8,
    1.06942765566401507066E-6,
    1.59503164802313196374E-5,
    3.49592575153777996871E-4,
    1.28475387530065247392E-2,
    1.03665693917934275131E0,
];

/// Evaluate 3F0(a1, a2, a3; z).
///
/// The series is only asymptotic, so this requires z large enough.
fn hyp3f0(a1: f64, a2: f64, a3: f64, z: f64) -> f64 {
    let m = z.powf(-1.0 / 3.0);
    let maxiter = if m < 50.0 { m as i32 } else { 50 };

    let mut term = 1.0;
    let mut sum = term;
    for n in 0..maxiter {
        let n = f64::from(n);
        term *= (a1 + n) * (a2 + n) * (a3 + n) * z / (n + 1.0);
        sum += term;
        if term.abs() < 1e-13 * sum.abs() || term == 0.0 {
            break;
        }
    }

    let err = term.abs();

    if err > 1e-13 * sum.abs() {
        return f64::NAN;
    }

    sum
}

/// `(Shi(x), Chi(x))`; for `x < 0` the second value is the real part `Chi(|x|)`.
pub(crate) fn shichi(x: f64) -> (f64, f64) {
    let (sign, x) = if x < 0.0 { (true, -x) } else { (false, x) };

    if x == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }

    let (mut s, c);
    if x >= 8.0 {
        // Chebyshev series expansions
        if x < 18.0 {
            let a = (576.0 / x - 52.0) / 10.0;
            let k = x.exp() / x;
            s = k * chbevl(a, &SHICHI_S1);
            c = k * chbevl(a, &SHICHI_C1);
        } else if x <= 88.0 {
            let a = (6336.0 / x - 212.0) / 70.0;
            let k = x.exp() / x;
            s = k * chbevl(a, &SHICHI_S2);
            c = k * chbevl(a, &SHICHI_C2);
        } else {
            // Asymptotic expansions
            // http://functions.wolfram.com/GammaBetaErf/CoshIntegral/06/02/
            // http://functions.wolfram.com/GammaBetaErf/SinhIntegral/06/02/0001/
            let (si, ci) = if x > 1000.0 {
                (f64::INFINITY, f64::INFINITY)
            } else {
                let a = hyp3f0(0.5, 1.0, 1.0, 4.0 / (x * x));
                let b = hyp3f0(1.0, 1.0, 1.5, 4.0 / (x * x));
                let (ch, sh) = (x.cosh(), x.sinh());
                if ch.is_infinite() || sh.is_infinite() {
                    // Not in xsf: cosh and sinh overflow from 710.48, Shi and Chi only from
                    // 717.05. Here cosh x = sinh x = e^x/2 (to 1e-617), applied in two halves.
                    let h = (0.5 * x).exp();
                    let v = h * (h * (0.5 * (a / x + b / (x * x))));
                    (v, v)
                } else {
                    (ch / x * a + sh / (x * x) * b, sh / x * a + ch / (x * x) * b)
                }
            };
            return (if sign { -si } else { si }, ci);
        }
    } else {
        let z = x * x;

        // Direct power series expansion
        let mut a = 1.0;
        s = 1.0;
        let mut c_ = 0.0;
        let mut k = 2.0;

        loop {
            a *= z / k;
            c_ += a / k;
            k += 1.0;
            a /= k;
            s += a / k;
            k += 1.0;
            // `while (fabs(a / s) > MACHEP)` of the C++ loop: a NaN ends it.
            let again = (a / s).abs() > MACHEP;
            if !again {
                break;
            }
        }

        s *= x;
        // Nonnegative binary64 values are ordered by their bits, so one unsigned
        // comparison tests x in [0.4375, 0.625].
        const START: u64 = 0.4375_f64.to_bits();
        const WIDTH: u64 = 0.625_f64.to_bits() - START;
        if x.to_bits().wrapping_sub(START) <= WIDTH {
            return (if sign { -s } else { s }, chi_near_zero(x));
        }
        c = c_;
    }

    if sign {
        s = -s;
    }
    (s, SCIPY_EULER + x.ln() + c)
}

/// Chi for `x` in `[0.4375, 0.625]`, about its positive zero 0.5238.
///
/// `gamma + ln(x) + c` cancels to a few ULP of absolute error near the zero; the
/// local approximation factors out the distance to the zero instead.
#[inline(never)]
fn chi_near_zero(x: f64) -> f64 {
    use chi_coefficients::{NEAR_ZERO, ZERO_HI, ZERO_LO};
    // The subtraction of ZERO_HI is exact for x in [0.26, 1.05] (Sterbenz).
    let d = (x - ZERO_HI) - ZERO_LO;
    d * polevl(d, &NEAR_ZERO)
}
