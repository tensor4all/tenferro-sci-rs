//! The real branches `W₀` and `W₋₁` of the Lambert W function for `f64`.
//!
//! Two parts, both from xsf `include/xsf/lambertw.h` at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`:
//!
//! * [`lambertw_real`] keeps the structure of xsf's real-argument
//!   `lambertw(double z, long k, double tol)` and, for `W₀` outside its tables, Fukushima's
//!   piecewise minimax rational approximation ("Precise and fast computation of Lambert W
//!   function by piecewise minimax rational function approximation with variable
//!   transformation", 2020) as the start of a Newton step. `tol` is unused there and is not a
//!   parameter here.
//! * [`lambertw0_neg`] is the part `stirling2` needs, taken from the
//!   complex-argument path (`lambertw_branchpt`, `lambertw_pade0` as the starting
//!   guess, then Halley's method; see 5.9 in Corless et al., "On the Lambert W
//!   function", 1996), specialised to real arguments in `(-1/e, 0]`. It is xsf's as it is.
//!
//! Original Lambert W code: Copyright Yosef Meller, 2009, distributed under
//! the same license as SciPy (BSD-3-Clause); the real version is a SciPy
//! addition of the same license.
//!
//! Deviations of [`lambertw_real`] from upstream (#10):
//!
//! * xsf's value is up to 24 ulp off (Arb: 9.5 on `[-0.3, 100]`, 24 next to `|z| = 0.055`, 6.7
//!   for `W₋₁`): its rationals are within about 1.3 ulp of `W` in exact arithmetic but lose 2 to
//!   3.5 ulp to their evaluation (a quotient of two degree-7 polynomials), and the variable
//!   `sqrt(z + 1/e)` carries the rounding of `z + 1/e` into `W` with a factor of up to 15 near
//!   `z = 0`. In their place, written independently from DLMF 4.13, most of both ranges is
//!   covered by tables (`lambertw/tables.rs`, `scripts/gen_lambertw_kernel_f64.py`), one row per
//!   quarter binade of a variable `v`: with the centre `c` of the quarter (`v - c` is exact),
//!   `W = hi + (lo + s P(s))`, `s = v - c`, `W(c) = hi + lo` in two words and `P` of degree 12.
//!   The tail `s P(s)` is a few percent of `W`, so the value carries about one rounding. The
//!   variable is `z` itself for `W₀` with `-1/4 < z < 2^20` and `W₋₁` with `-1/4 < z <= -2^-10`,
//!   `z - Z0` (exact; `W₀` is analytic in it away from the branch point) for `W₀` with
//!   `2^-12 <= z - Z0` and `z <= -1/4`, `sqrt(z + 1/e)` for `W₋₁` with `z <= -1/4` (where
//!   `W₋₁ <= -2.15` damps the rounding of the variable) and `ln(-z)` for `W₋₁` with
//!   `-2^-10 < z < 0`.
//!   Single polynomials cover `W₀` for `|z| < 2^-10` (`z + z² Q(z)`) and both branches for
//!   `s < 2^-6` (`-1 ± s P(±s)`). The generator's check bounds each path by 0.5 to 1 ulp.
//! * For `z >= 2^20`, where the tables do not reach, xsf's value is the start of one Newton step
//!   on `f(w) = w - z e^-w` (DLMF 4.13.1). The step is quadratic, so xsf's error leaves about
//!   1e-29; what remains is the rounding of the step.
//! * Both together are within 2 ulp of the correctly rounded value everywhere
//!   (`tests/lambertw_spence_f64.rs`). xsf's `W₋₁` rationals and its `W₀` rationals and series
//!   below `z = 2^20` are not used.
//! * The remaining rationals are evaluated by Estrin's scheme in the variable itself (xsf:
//!   Horner's rule in `1/x` for `|x| > 1`); this changes the start value in the last bits
//!   only, which the Newton step removes.
//! * Next to the branch point the variable `sqrt(z + 1/e)` takes `-1/e` in two words (xsf's
//!   single word is 1.24e-17 off, which made `W₀(next_up(Z0))` wrong by 1.9e7 ulp;
//!   `docs/upstream-issues.md`).
//! * At `z = Z0` both branches return the documented `-1` (xsf: `-0.9999999999999999`
//!   for `W₀`).

mod tables;

use tables::{
    BRANCH_END, SMALL_END, W0_BRANCH, W0_D, W0_D_FIRST, W0_NEG, W0_NEG_FIRST, W0_POS, W0_POS_FIRST,
    W0_SMALL, WM1_BRANCH, WM1_L, WM1_L_FIRST, WM1_S, WM1_S_FIRST, WM1_Z, WM1_Z_FIRST,
};

/// `W₀` takes the tables up to here (`2^20`) and xsf's approximation with a Newton step above.
const TABLE_END: f64 = 1048576.0;

/// exp(-1)
const EXPN1: f64 = 0.36787944117144232159553;

/// The branch point `-1/e` of xsf's real path (`detail::lambertw_real::z0`).
const Z0: f64 = -0.36787944117144232160;

/// `-1/e - Z0` (mpmath, 300 bits): `Z0` is the `f64` nearest `-1/e`, 1.24e-17 below it.
const Z0_LO: f64 = 1.2428753672788363e-17;

/// `W₀(z)` for `-1/e < z <= 0` (NaN for NaN).
pub(crate) fn lambertw0_neg(z: f64, tol: f64) -> f64 {
    if z.is_nan() {
        return z;
    }
    if z == 0.0 {
        return z;
    }
    if z <= -EXPN1 {
        // The branch point.
        return -1.0;
    }
    // Initial guess for Halley's method.
    let mut w = if (z + EXPN1).abs() < 0.3 {
        // Series around the branch point; see 4.22 in Corless et al.
        let p = (2.0 * (core::f64::consts::E * z + 1.0)).sqrt();
        (-1.0 / 3.0 * p + 1.0) * p - 1.0
    } else {
        // (3, 2) Padé approximation around 0.
        let num = (1.0 * z + 12.34042553191489361902) * z + 12.85106382978723404255;
        let den = (1.0 * z + 14.34042553191489361702) * z + 32.53191489361702127660;
        z * num / den
    };
    // W₀ < 0 here, so the form without the exp(-w) rearrangement applies.
    for _ in 0..100 {
        let ew = w.exp();
        let wew = w * ew;
        let wewz = wew - z;
        let wn = w - wewz / (wew + ew - (w + 2.0) * wewz / (2.0 * w + 2.0));
        if (wn - w).abs() <= tol * wn.abs() {
            return wn;
        }
        w = wn;
    }
    f64::NAN
}

const P6: [f64; 8] = [
    3.7052997281721724439E-19,
    9.7650889714265294606E-15,
    4.9819638764354682359E-11,
    7.8146828180529864981E-8,
    4.2889742253257920541E-5,
    7.9885540140685028937E-3,
    3.9919594286484275605E-1,
    1.7221104439937710112,
];

const P7: [f64; 8] = [
    3.8232862205660283978E-23,
    3.9433033758391036653E-18,
    7.8328040770275474410E-14,
    4.7853247675930066150E-10,
    1.0271609235969979059E-6,
    7.5663140675900784505E-4,
    1.5491342690357806525E-1,
    3.7529314023434544256,
];

const P8: [f64; 8] = [
    3.3768973150742552802E-27,
    1.3780424091017898301E-21,
    1.0779198161801527308E-16,
    2.5927988937033061070E-12,
    2.1969090100095967485E-8,
    6.4340849275316501519E-5,
    5.3496672841797864762E-2,
    6.0196542055606555577,
];

const P9: [f64; 8] = [
    2.6422433422088187549E-31,
    4.3101698455492225750E-25,
    1.3419106769745885927E-19,
    1.2841017145645583385E-14,
    4.3354903691832581802E-10,
    5.0836620669829321508E-6,
    1.7155758546279713315E-2,
    8.4280268500989701597,
];

const P10: [f64; 8] = [
    1.8665089270660122398E-35,
    1.2288944126268109432E-28,
    1.5382020359533028724E-22,
    5.9139785627090605866E-17,
    8.0305793533410355824E-12,
    3.7996105711810129682E-7,
    5.2224234540245532982E-3,
    1.0931063230472498189E+1,
];

const P11: [f64; 8] = [
    1.2054662641251783155E-39,
    3.2324944691435843553E-32,
    1.6421293724425337463E-25,
    2.5605734311219728461E-19,
    1.4110394051242161772E-13,
    2.7156967358262346166E-8,
    1.5284636506346264572E-3,
    1.3502943080893871412E+1,
];

const P12: [f64; 8] = [
    7.1845890343701668760E-44,
    7.9138276083474522931E-36,
    1.6461927573606764263E-28,
    1.0503191826963154893E-21,
    2.3691795766901486045E-15,
    1.8696403871820916466E-9,
    4.3360385176467069131E-4,
    1.6128076167439014775E+1,
];

const P13: [f64; 8] = [
    3.9807997764326166245E-48,
    1.8157173553077986962E-39,
    1.5595231456048464246E-31,
    4.1055693930252083265E-24,
    3.8219456858010368172E-17,
    1.2463377528676863250E-10,
    1.1989443339646469157E-4,
    1.8796301105534486604E+1,
];

const P14: [f64; 8] = [
    2.0629086382257737517E-52,
    3.9259872712305770430E-43,
    1.4033231297002386995E-34,
    1.5364106187215861531E-26,
    5.9488445506122883523E-19,
    8.0764963416837559148E-12,
    3.2441943237735273768E-5,
    2.1500582830667332906E+1,
];

const P15: [f64; 8] = [
    1.0049140812146492611E-56,
    8.0372997176526840184E-47,
    1.2045072724050605792E-37,
    5.5254364181097420777E-29,
    8.9642393665849638164E-21,
    5.1033431561868273692E-13,
    8.6161505995776802509E-6,
    2.4235812532416977267E+1,
];

const P16: [f64; 8] = [
    4.6216193040664872606E-61,
    1.5640423898448433548E-50,
    9.8967003053444799163E-41,
    1.9156784033962366146E-31,
    1.3114035719790631541E-22,
    3.1521230759866963941E-14,
    2.2512257767572285866E-6,
    2.6998134347987436511E+1,
];

const P17: [f64; 8] = [
    2.0141870458566179853E-65,
    2.9029638696956315654E-54,
    7.8076624650818968559E-44,
    6.4200510953370940075E-34,
    1.8668700870858763312E-24,
    1.9069872792601950808E-15,
    5.7971764392171329944E-7,
    2.9784546702831970770E+1,
];

const P18: [f64; 8] = [
    9.0194147766309957537E-12,
    1.2363066058921706716E-8,
    4.3574693568319975996E-6,
    5.1872377264705907577E-4,
    2.1450457095960295520E-2,
    2.6012564166773416170E-1,
    4.1403243618005911160E-1,
    7.4413499460126776143E-1,
];

const P19: [f64; 8] = [
    9.8419790334279711453E-16,
    7.0890325988973812656E-12,
    1.2891647546699435229E-8,
    7.7349901878176351162E-6,
    1.5644941483989379249E-3,
    8.9685353704585808963E-2,
    6.7979310133630936580E-1,
    -6.1514412812729761526E-1,
];

const Q6: [f64; 8] = [
    1.8149869335981225316E-20,
    6.0836159560266041168E-16,
    3.6834356707639492021E-12,
    6.7822912316371041570E-9,
    4.4360858035727508506E-6,
    1.0333501506697740545E-3,
    7.4007438118020543008E-2,
    1.0,
];

const Q7: [f64; 8] = [
    1.6642985671260582515E-24,
    2.1223373626834634178E-19,
    4.8866259139690957899E-15,
    3.4182424130376911762E-11,
    8.4800598003693837469E-8,
    7.4712286154830141768E-5,
    2.0112985338854443555E-2,
    1.0,
];

const Q8: [f64; 8] = [
    1.3205080139213406071E-28,
    6.5133170770320780259E-23,
    5.7992041238911878361E-18,
    1.5677706636413188379E-13,
    1.5018312292270832103E-9,
    5.1020501219389558082E-6,
    5.2809683704233371675E-3,
    1.0,
];

const Q9: [f64; 8] = [
    9.3662030058136796889E-33,
    1.8128167400013774194E-26,
    6.3324226680854686574E-21,
    6.7136226273060530496E-16,
    2.5206969246421264128E-11,
    3.3535243481426203694E-7,
    1.3572006754595300315E-3,
    1.0,
];

const Q10: [f64; 8] = [
    6.0442024367299387616E-37,
    4.6494613785888987942E-30,
    6.4538986638355490894E-24,
    2.7181424315335710420E-18,
    4.0524170186631594159E-13,
    2.1395351518538844476E-8,
    3.4328702551197577797E-4,
    1.0,
];

const Q11: [f64; 8] = [
    3.5897381128308962590E-41,
    1.1101567860340917294E-33,
    6.1943499966249160886E-27,
    1.0483788152252204824E-20,
    6.2788924440385347269E-15,
    1.3311244435752691563E-9,
    8.5701512879089462255E-5,
    1.0,
];

const Q12: [f64; 8] = [
    1.9788304737427787405E-45,
    2.4860951084210029191E-37,
    5.6344651115570565066E-30,
    3.8725127902295302254E-23,
    9.4155986022169905738E-17,
    8.1006115442323280538E-11,
    2.1154255263102938752E-5,
    1.0,
];

const Q13: [f64; 8] = [
    1.0192119593134756440E-49,
    5.2518641828170201894E-41,
    4.8811882975661805184E-33,
    1.3754560850024480337E-25,
    1.3707888746916928107E-18,
    4.8325571823313711932E-12,
    5.1691031988359922329E-6,
    1.0,
];

const Q14: [f64; 8] = [
    4.9316490935436927307E-54,
    1.0515141443831187271E-44,
    4.0433347391839945960E-36,
    4.7128616004157359714E-28,
    1.9423666416123637998E-20,
    2.8310314214817074806E-13,
    1.2515317642433850197E-6,
    1.0,
];

const Q15: [f64; 8] = [
    2.2520274554676331938E-58,
    2.0032396245307684134E-48,
    3.2131689030397984274E-39,
    1.5619672632458881195E-30,
    2.6842271030298931329E-22,
    1.6309104270855463223E-14,
    3.0046761844749477987E-7,
    1.0,
];

const Q16: [f64; 8] = [
    9.7432490640155346004E-63,
    3.6435658433991660284E-52,
    2.4565861988218069039E-42,
    5.0187712493800424118E-33,
    3.6239819582787573031E-24,
    9.2500506091115760826E-16,
    7.1572676370907573898E-8,
    1.0,
];

const Q17: [f64; 8] = [
    4.0072964025244397967E-67,
    6.3454150289495419529E-56,
    1.8113137982381331398E-45,
    1.5664405832545149368E-35,
    4.7871532721560069095E-26,
    5.1703934311254540111E-17,
    1.6924463180469706372E-8,
    1.0,
];

const Q18: [f64; 8] = [
    -4.2057836270109716654E-19,
    9.0225825867631852215E-12,
    1.2436585497668099330E-8,
    4.4378980052579623037E-6,
    5.4225633008907735160E-4,
    2.3756834394570626395E-2,
    3.3487811067467010907E-1,
    1.0,
];

const Q19: [f64; 8] = [
    -1.5960147252606055352E-24,
    9.8426285042227044979E-16,
    7.0986911219342827130E-12,
    1.2949261308971345209E-8,
    7.8247741003077000012E-6,
    1.6103672748442058651E-3,
    9.7300263710401439315E-2,
    1.0,
];

/// `c[0] t^7 + ... + c[7]` by Estrin's scheme, with `t2 = t^2` and `t4 = t^4`.
#[inline(always)]
fn estrin8(c: &[f64; 8], t: f64, t2: f64, t4: f64) -> f64 {
    let a = c[6] * t + c[7];
    let b = c[4] * t + c[5];
    let cc = c[2] * t + c[3];
    let d = c[0] * t + c[1];
    (d * t2 + cc) * t4 + (b * t2 + a)
}

/// `P(t)/Q(t)` for the degree-7 tables.
#[inline(always)]
fn rational(p: &[f64; 8], q: &[f64; 8], t: f64) -> f64 {
    let t2 = t * t;
    let t4 = t2 * t2;
    estrin8(p, t, t2, t4) / estrin8(q, t, t2, t4)
}

/// `sqrt(z + 1/e)` for `z > Z0`: `z - Z0` is exact (Sterbenz, `z <= Z0/2`), less the low word.
#[inline(always)]
fn branch_sqrt(z: f64) -> f64 {
    ((z - Z0) - Z0_LO).sqrt()
}

/// xsf's approximation of `W₀(z)` for `2^20 <= z < ∞` (from `P6/Q6` on), where the tables
/// do not reach.
#[inline(always)]
fn start0(z: f64) -> f64 {
    if z < 3.9685392198344016155E+19 {
        let t = (z - Z0).sqrt();
        let (p, q) = if z < 1.5870426133287885398E+6 {
            (&P6, &Q6)
        } else if z < 2.3414708033996018338E+7 {
            (&P7, &Q7)
        } else if z < 3.5576474271222021108E+8 {
            (&P8, &Q8)
        } else if z < 5.5501716292484833443E+9 {
            (&P9, &Q9)
        } else if z < 8.8674704839289895890E+10 {
            (&P10, &Q10)
        } else if z < 1.4477791865269224022E+12 {
            (&P11, &Q11)
        } else if z < 2.4111458632511484051E+13 {
            (&P12, &Q12)
        } else if z < 4.0897036442600808776E+14 {
            (&P13, &Q13)
        } else if z < 7.0555901476789968723E+15 {
            (&P14, &Q14)
        } else if z < 1.2366607557976727250E+17 {
            (&P15, &Q15)
        } else if z < 2.1999373487930999771E+18 {
            (&P16, &Q16)
        } else {
            (&P17, &Q17)
        };
        return rational(p, q, t);
    }
    let l = z.ln();
    if z < 1.4127075145274652069E+104 {
        rational(&P18, &Q18, l)
    } else {
        rational(&P19, &Q19, l)
    }
}

/// One Newton step on `f(w) = w - z e^-w` (`f'(w) = 1 + w` at the root): the plain form.
/// `f` has an absolute error of about `|w|` ulp from `e^-w`, divided by `1 + w`.
#[inline(always)]
fn newton(z: f64, w: f64) -> f64 {
    let r = 1.0 / (1.0 + w);
    w - (w - z * (-w).exp()) * r
}

/// `p[0] + p[1] s + ... + p[12] s^12` by Estrin's scheme.
#[inline(always)]
fn estrin13(p: &[f64; 13], s: f64) -> f64 {
    let s2 = s * s;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let q0 = (p[0] + p[1] * s) + (p[2] + p[3] * s) * s2;
    let q1 = (p[4] + p[5] * s) + (p[6] + p[7] * s) * s2;
    let q2 = (p[8] + p[9] * s) + (p[10] + p[11] * s) * s2;
    (q0 + q1 * s4) + (q2 + p[12] * s4) * s8
}

/// `W` from the row of `table` for the quarter binade of `|v|` (rows from `|v| = 2^first`):
/// with the centre `c` of the quarter, `s = v - c` (exact), `hi + (lo + s P(s))`.
#[inline(always)]
fn quarter_row(table: &[[f64; 15]], first: i32, v: f64) -> f64 {
    const SIGN: u64 = 1 << 63;
    const LOW: u64 = (1 << 50) - 1;
    let b = v.to_bits();
    let row = &table[((b & !SIGN) >> 50) as usize - ((1023 + first) * 4) as usize];
    let s = v - f64::from_bits((b & !LOW) | (1 << 49));
    let &[hi, lo, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12] = row;
    let p = [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12];
    hi + (lo + s * estrin13(&p, s))
}

/// `W_k(z)` for real `z` and `k = 0` or `-1`: NaN for `z` below `-1/e` (the `f64` `Z0`), NaN,
/// other `k`, `k = -1` and `z > 0`. `W₀(+∞) = +∞`, `W₀(±0) = +0`.
pub(crate) fn lambertw_real(z: f64, k: i64) -> f64 {
    if z.is_nan() || z < Z0 {
        return f64::NAN;
    }
    if z == Z0 && (k == 0 || k == -1) {
        // The documented value: Z0 is 1.24e-17 below -1/e, where the exact value is complex
        // with a real part that rounds to -1 (xsf's approximation gives -0.9999999999999999
        // for k = 0; SciPy's complex path gives NaN, scipy/scipy#24770).
        return -1.0;
    }

    if k == 0 {
        if z.abs() < SMALL_END {
            if z == 0.0 {
                return 0.0;
            }
            return z + z * (z * estrin13(&W0_SMALL, z));
        }
        if z > 0.0 {
            if z < TABLE_END {
                return quarter_row(&W0_POS, W0_POS_FIRST, z);
            }
            if z == f64::INFINITY {
                return z;
            }
            return newton(z, start0(z));
        }
        if z > -0.25 {
            return quarter_row(&W0_NEG, W0_NEG_FIRST, z);
        }
        // `d = z - Z0` is exact; `W₀` is analytic in it away from the branch point.
        let d = z - Z0;
        if d < BRANCH_END * BRANCH_END {
            let s = (d - Z0_LO).sqrt();
            return -1.0 + s * estrin13(&W0_BRANCH, s);
        }
        quarter_row(&W0_D, W0_D_FIRST, d)
    } else if k == -1 {
        if z >= 0.0 {
            return f64::NAN; // z > 0; z = 0 is the limit -inf of `lambertw`
        }
        if z <= -0.25 {
            let s = branch_sqrt(z);
            if s < BRANCH_END {
                return -1.0 - s * estrin13(&WM1_BRANCH, -s);
            }
            return quarter_row(&WM1_S, WM1_S_FIRST, s);
        }
        if z <= -SMALL_END {
            return quarter_row(&WM1_Z, WM1_Z_FIRST, z);
        }
        quarter_row(&WM1_L, WM1_L_FIRST, (-z).ln())
    } else {
        f64::NAN
    }
}

/// SciPy's `lambertw` restricted to the real branches: `lambertw_real`, plus the
/// limit `W_{-1}(0) = -inf` that the complex path of xsf returns for `z = 0`, `k != 0`.
pub(crate) fn lambertw(z: f64, k: i64) -> f64 {
    if k == -1 && z == 0.0 {
        return f64::NEG_INFINITY;
    }
    lambertw_real(z, k)
}
