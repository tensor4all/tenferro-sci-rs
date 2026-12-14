//! QUADPACK routines `dqagse`, `dqagie`, `dqagpe` and their support routines (`dqk21`, `dqk15i`,
//! `dqelg`, `dqpsrt`).
//!
//! Translated from SciPy's C translation of QUADPACK, `scipy/integrate/__quadpack.c`, in SciPy v1.16.3
//! (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`). QUADPACK is by R. Piessens,
//! E. de Doncker-Kapenga, C. Ueberhuber and D. Kahaner (<https://www.netlib.org/quadpack/>;
//! Springer, 1983, <https://doi.org/10.1007/978-3-642-61786-7>). SciPy's BSD-3-Clause license and the
//! QUADPACK notice ship with the crate (`LICENSE-BSD-3-Clause-scipy`, `LICENSE-NOTICE-quadpack`).
//!
//! The control flow follows the C source line by line (including its `goto`s, written as labelled
//! phases), so the same bisection and extrapolation decisions are taken and `neval`, `last` and `ier`
//! agree with SciPy. The only structural difference: a rule application is handed to the caller as
//! one batch of its nodes (21 for the Gauss-Kronrod 21 rule, 15 or 30 for the transformed 15-point
//! rule) instead of one call per node. Integrand values are requested in the order SciPy requests
//! them.
//!
//! The Gauss-Kronrod sums are scalar 21- and 15-term accumulations fused with the `|f|` sums that
//! QUADPACK's error estimate needs, and QUADPACK contains no matrix products, solves or
//! decompositions; those loops carry `contraction-kernel-ok` annotations.

// A line-by-line port keeps QUADPACK's shape on purpose, so later fixes in SciPy's translation can be
// diffed against it: the 33-digit node and weight constants stay verbatim, `!(a > b)` keeps the C
// semantics for NaN, indexed loops mirror the C loops, and the long argument lists are the ones of
// `dqagse`/`dqagpe`.
#![allow(
    clippy::excessive_precision,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::int_plus_one,
    clippy::mut_range_bound,
    clippy::too_many_arguments,
    clippy::if_same_then_else,
    clippy::explicit_counter_loop,
    clippy::needless_range_loop,
    clippy::manual_range_contains,
    clippy::manual_memcpy,
    clippy::type_complexity
)]

use crate::quad::Integrand;

const UFLOW: f64 = 2.2250738585072014e-308;
const OFLOW: f64 = 1.7976931348623157e+308;
const EPMACH: f64 = 2.220446049250313e-016;

/// Output of a rule application (`result`, `abserr`, `resabs`, `resasc` of `dqk21` / `dqk15i`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rule {
    pub result: f64,
    pub abserr: f64,
    pub resabs: f64,
    pub resasc: f64,
}

/// Raw output of the adaptive drivers (full-length work arrays).
#[derive(Debug)]
pub(crate) struct Raw {
    pub result: f64,
    pub abserr: f64,
    pub neval: usize,
    pub ier: i32,
    pub last: usize,
    pub alist: Vec<f64>,
    pub blist: Vec<f64>,
    pub rlist: Vec<f64>,
    pub elist: Vec<f64>,
    pub iord: Vec<usize>,
}

/// 21-point Gauss-Kronrod rule on `(a, b)` (`dqk21`). One batch of 21 nodes.
pub(crate) fn qk21<F: Integrand + ?Sized>(f: &mut F, a: f64, b: f64) -> Rule {
    const WG: [f64; 5] = [
        0.066671344308688137593568809893332,
        0.149451349150580593145776339657697,
        0.219086362515982043995534934228163,
        0.269266719309996355091226921569469,
        0.295524224714752870173892994651338,
    ];
    const XGK: [f64; 11] = [
        0.995657163025808080735527280689003,
        0.973906528517171720077964012084452,
        0.930157491355708226001207180059508,
        0.865063366688984510732096688423493,
        0.780817726586416897063717578345042,
        0.679409568299024406234327365114874,
        0.562757134668604683339000099272694,
        0.433395394129247190799265943165784,
        0.294392862701460198131126603103866,
        0.148874338981631210884826001129720,
        0.000000000000000000000000000000000,
    ];
    const WGK: [f64; 11] = [
        0.011694638867371874278064396062192,
        0.032558162307964727478818972459390,
        0.054755896574351996031381300244580,
        0.075039674810919952767043140916190,
        0.093125454583697605535065465083366,
        0.109387158802297641899210590325805,
        0.123491976262065851077958109831074,
        0.134709217311473325928054001771707,
        0.142775938577060080797094273138717,
        0.147739104901338491374841515972068,
        0.149445554002916905664936468389821,
    ];

    let centr = 0.5 * (a + b);
    let hlgth = 0.5 * (b - a);
    let dhlgth = hlgth.abs();

    // Nodes in SciPy's call order: centre, then the odd-index Gauss nodes, then the rest.
    let mut x = [0.0f64; 21];
    x[0] = centr;
    for j in 0..5 {
        let absc = hlgth * XGK[2 * j + 1];
        x[1 + 2 * j] = centr - absc;
        x[2 + 2 * j] = centr + absc;
    }
    for j in 0..5 {
        let absc = hlgth * XGK[2 * j];
        x[11 + 2 * j] = centr - absc;
        x[12 + 2 * j] = centr + absc;
    }
    let mut v = [0.0f64; 21];
    f.eval(&x, &mut v);

    let fc = v[0];
    let mut resg = 0.0;
    let mut resk = WGK[10] * fc;
    let mut resabs = resk.abs();
    let mut fv1 = [0.0f64; 10];
    let mut fv2 = [0.0f64; 10];
    // contraction-kernel-ok: 21-point Gauss-Kronrod sum fused with the |f| sum of QUADPACK's error estimate; no linear algebra.
    for j in 0..5 {
        let jtw = 2 * j + 1;
        let fval1 = v[1 + 2 * j];
        let fval2 = v[2 + 2 * j];
        fv1[jtw] = fval1;
        fv2[jtw] = fval2;
        let fsum = fval1 + fval2;
        resg += WG[j] * fsum;
        resk += WGK[jtw] * fsum;
        resabs += WGK[jtw] * (fval1.abs() + fval2.abs());
    }
    // contraction-kernel-ok: second half of the same Gauss-Kronrod accumulation.
    for j in 0..5 {
        let jtwm1 = 2 * j;
        let fval1 = v[11 + 2 * j];
        let fval2 = v[12 + 2 * j];
        fv1[jtwm1] = fval1;
        fv2[jtwm1] = fval2;
        let fsum = fval1 + fval2;
        resk += WGK[jtwm1] * fsum;
        resabs += WGK[jtwm1] * (fval1.abs() + fval2.abs());
    }
    let reskh = resk * 0.5;
    let mut resasc = WGK[10] * (fc - reskh).abs();
    // contraction-kernel-ok: weighted deviation sum of the error estimate.
    for j in 0..10 {
        resasc += WGK[j] * ((fv1[j] - reskh).abs() + (fv2[j] - reskh).abs());
    }
    let result = resk * hlgth;
    resabs *= dhlgth;
    resasc *= dhlgth;
    let mut abserr = ((resk - resg) * hlgth).abs();
    if resasc != 0.0 && abserr != 0.0 {
        abserr = resasc * f64::min(1.0, (200.0 * abserr / resasc).powf(1.5));
    }
    if resabs > UFLOW / (50.0 * EPMACH) {
        abserr = f64::max(EPMACH * 50.0 * resabs, abserr);
    }
    Rule {
        result,
        abserr,
        resabs,
        resasc,
    }
}

/// 15-point transformed Gauss-Kronrod rule for (semi-)infinite ranges (`dqk15i`).
///
/// One batch of 15 nodes, or 30 (the 15 nodes followed by their negatives) when `inf == 2`.
pub(crate) fn qk15i<F: Integrand + ?Sized>(f: &mut F, boun: f64, inf: i32, a: f64, b: f64) -> Rule {
    const WG: [f64; 8] = [
        0.000000000000000000000000000000000,
        0.129484966168869693270611432679082,
        0.000000000000000000000000000000000,
        0.279705391489276667901467771423780,
        0.000000000000000000000000000000000,
        0.381830050505118944950369775488975,
        0.000000000000000000000000000000000,
        0.417959183673469387755102040816327,
    ];
    const XGK: [f64; 8] = [
        0.991455371120812639206854697526329,
        0.949107912342758524526189684047851,
        0.864864423359769072789712788640926,
        0.741531185599394439863864773280788,
        0.586087235467691130294144838258730,
        0.405845151377397166906606412076961,
        0.207784955007898467600689403773245,
        0.000000000000000000000000000000000,
    ];
    const WGK: [f64; 8] = [
        0.022935322010529224963732008058970,
        0.063092092629978553290700663189204,
        0.104790010322250183839876322541518,
        0.140653259715525918745189590510238,
        0.169004726639267902826583426598550,
        0.190350578064785409913256402421014,
        0.204432940075298892414161999234649,
        0.209482141084727828012999174891714,
    ];

    let dinf = f64::from(inf.min(1));
    let centr = 0.5 * (a + b);
    let hlgth = 0.5 * (b - a);

    // Transformed nodes: centre, then (absc1, absc2) for each j.
    let mut absc1s = [0.0f64; 7];
    let mut absc2s = [0.0f64; 7];
    let mut x = [0.0f64; 30];
    x[0] = boun + dinf * (1.0 - centr) / centr;
    for j in 0..7 {
        let absc = hlgth * XGK[j];
        absc1s[j] = centr - absc;
        absc2s[j] = centr + absc;
        x[1 + 2 * j] = boun + dinf * (1.0 - absc1s[j]) / absc1s[j];
        x[2 + 2 * j] = boun + dinf * (1.0 - absc2s[j]) / absc2s[j];
    }
    let n = if inf == 2 {
        for i in 0..15 {
            x[15 + i] = -x[i];
        }
        30
    } else {
        15
    };
    let mut v = [0.0f64; 30];
    f.eval(&x[..n], &mut v[..n]);
    if inf == 2 {
        for i in 0..15 {
            v[i] += v[15 + i];
        }
    }

    let fc = (v[0] / centr) / centr;
    let mut resg = fc * WG[7];
    let mut resk = fc * WGK[7];
    let mut resabs = resk.abs();
    let mut fv1 = [0.0f64; 7];
    let mut fv2 = [0.0f64; 7];
    // contraction-kernel-ok: 15-point Gauss-Kronrod sum fused with the |f| sum of QUADPACK's error estimate; no linear algebra.
    for j in 0..7 {
        let fval1 = (v[1 + 2 * j] / absc1s[j]) / absc1s[j];
        let fval2 = (v[2 + 2 * j] / absc2s[j]) / absc2s[j];
        fv1[j] = fval1;
        fv2[j] = fval2;
        let fsum = fval1 + fval2;
        resg += WG[j] * fsum;
        resk += WGK[j] * fsum;
        resabs += WGK[j] * (fval1.abs() + fval2.abs());
    }
    let reskh = resk * 0.5;
    let mut resasc = WGK[7] * (fc - reskh).abs();
    // contraction-kernel-ok: weighted deviation sum of the error estimate.
    for j in 0..7 {
        resasc += WGK[j] * ((fv1[j] - reskh).abs() + (fv2[j] - reskh).abs());
    }
    let result = resk * hlgth;
    resabs *= hlgth;
    resasc *= hlgth;
    let mut abserr = ((resk - resg) * hlgth).abs();
    if resasc != 0.0 && abserr != 0.0 {
        abserr = resasc * f64::min(1.0, (200.0 * abserr / resasc).powf(1.5));
    }
    if resabs > UFLOW / (50.0 * EPMACH) {
        abserr = f64::max(EPMACH * 50.0 * resabs, abserr);
    }
    Rule {
        result,
        abserr,
        resabs,
        resasc,
    }
}

/// Epsilon algorithm (`dqelg`). `epstab` has 52 entries; `n` is the index of the last element.
fn qelg(
    n: &mut usize,
    epstab: &mut [f64; 52],
    result: &mut f64,
    abserr: &mut f64,
    res3la: &mut [f64; 3],
    nres: &mut usize,
) {
    let starting_n = *n;
    *nres += 1;
    *abserr = OFLOW;
    *result = epstab[*n];
    if *n < 2 {
        *abserr = f64::max(*abserr, 5.0 * EPMACH * result.abs());
        return;
    }
    let limexp = 49usize;
    epstab[*n + 2] = epstab[*n];
    let newelm = *n / 2;
    epstab[*n] = OFLOW;
    let mut k1 = *n;
    for i in 0..newelm {
        let k2 = k1 - 1;
        let k3 = k1 - 2;
        let mut res = epstab[k1 + 2];
        let e0 = epstab[k3];
        let e1 = epstab[k2];
        let e2 = res;
        let e1abs = e1.abs();
        let delta2 = e2 - e1;
        let err2 = delta2.abs();
        let tol2 = f64::max(e2.abs(), e1abs) * EPMACH;
        let delta3 = e1 - e0;
        let err3 = delta3.abs();
        let tol3 = f64::max(e1abs, e0.abs()) * EPMACH;
        if !((err2 > tol2) || (err3 > tol3)) {
            *result = res;
            *abserr = err2 + err3;
            *abserr = f64::max(*abserr, 5.0 * EPMACH * result.abs());
            return;
        }
        let e3 = epstab[k1];
        epstab[k1] = e1;
        let delta1 = e1 - e3;
        let err1 = delta1.abs();
        let tol1 = f64::max(e1abs, e3.abs()) * EPMACH;
        if (err1 <= tol1) || (err2 <= tol2) || (err3 <= tol3) {
            *n = i + i;
            break;
        }
        let ss = 1.0 / delta1 + 1.0 / delta2 - 1.0 / delta3;
        let epsinf = (ss * e1).abs();
        if !(epsinf > 1e-4) {
            *n = i + i;
            break;
        }
        res = e1 + 1.0 / ss;
        epstab[k1] = res;
        k1 -= 2;
        let error = err2 + (res - e2).abs() + err3;
        if !(error > *abserr) {
            *abserr = error;
            *result = res;
        }
    }
    if *n == limexp {
        *n = 2 * (limexp / 2);
    }
    let n2_rem = starting_n % 2;
    for i in 0..=newelm {
        epstab[2 * i + n2_rem] = epstab[2 * i + 2 + n2_rem];
    }
    if *n != starting_n {
        let mut indx = starting_n - *n;
        for i in 0..=*n {
            epstab[i] = epstab[indx];
            indx += 1;
        }
    }
    if *nres < 4 {
        res3la[*nres - 1] = *result;
        *abserr = OFLOW;
    } else {
        *abserr =
            (*result - res3la[2]).abs() + (*result - res3la[1]).abs() + (*result - res3la[0]).abs();
        res3la[0] = res3la[1];
        res3la[1] = res3la[2];
        res3la[2] = *result;
    }
    *abserr = f64::max(*abserr, 5.0 * EPMACH * result.abs());
}

/// Maintain the descending ordering of error estimates (`dqpsrt`).
fn qpsrt(
    limit: usize,
    last: usize,
    maxerr: &mut usize,
    ermax: &mut f64,
    elist: &[f64],
    iord: &mut [usize],
    nrmax: &mut usize,
) {
    if last <= 2 {
        iord[0] = 0;
        iord[1] = 1;
        *maxerr = iord[*nrmax];
        *ermax = elist[*maxerr];
        return;
    }
    let errmax = elist[*maxerr];
    while *nrmax > 0 && errmax > elist[iord[*nrmax - 1]] {
        iord[*nrmax] = iord[*nrmax - 1];
        *nrmax -= 1;
    }
    let jupbn = if last > limit / 2 + 2 {
        limit - last + 2
    } else {
        last - 1
    };
    let errmin = elist[last - 1];
    let jbnd = jupbn - 1;
    let ibeg = *nrmax + 1;
    let mut found = None;
    if ibeg <= jbnd {
        for i in ibeg..=jbnd {
            if errmax >= elist[iord[i]] {
                found = Some(i);
                break;
            }
            iord[i - 1] = iord[i];
        }
    }
    match found {
        None => {
            iord[jbnd] = *maxerr;
            iord[jupbn] = last - 1;
        }
        Some(i) => {
            iord[i - 1] = *maxerr;
            let mut k = jbnd;
            for _j in i..=jbnd {
                if errmin < elist[iord[k]] {
                    break;
                }
                iord[k + 1] = iord[k];
                k -= 1;
            }
            if errmin < elist[iord[k]] {
                iord[k + 1] = last - 1;
            } else {
                iord[i] = last - 1;
            }
        }
    }
    *maxerr = iord[*nrmax];
    *ermax = elist[*maxerr];
}

/// Where the C code's `goto`s lead after the main loop.
#[derive(PartialEq)]
enum Exit {
    /// Fall out of the loop (`break` or exhaustion): run the final tests.
    Tests,
    /// `goto LINE115`: sum the interval results.
    Sum,
}

/// Shared body of `dqagse` and `dqagie`: the two routines differ only in the rule, the initial
/// interval (`(a, b)` or `(0, 1)`), `>=` against `>` in the `ksgn` test, and `neval`.
pub(crate) fn adaptive(
    rule: &mut dyn FnMut(f64, f64) -> Rule,
    lo: f64,
    hi: f64,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
    ksgn_ge: bool,
    neval_of: &dyn Fn(usize) -> usize,
) -> Raw {
    let mut alist = vec![0.0; limit];
    let mut blist = vec![0.0; limit];
    let mut rlist = vec![0.0; limit];
    let mut elist = vec![0.0; limit];
    let mut iord = vec![0usize; limit];
    let raw = |ier: i32,
               last: usize,
               neval: usize,
               result: f64,
               abserr: f64,
               alist: Vec<f64>,
               blist: Vec<f64>,
               rlist: Vec<f64>,
               elist: Vec<f64>,
               iord: Vec<usize>| Raw {
        result,
        abserr,
        neval,
        ier,
        last,
        alist,
        blist,
        rlist,
        elist,
        iord,
    };

    let mut small = 0.0;
    let mut ier = 0;
    let mut last;
    alist[0] = lo;
    blist[0] = hi;
    let mut ierror = 0;
    let mut erlarg = 0.0;
    let mut ertest = 0.0;
    let mut correc = 0.0;
    if epsabs <= 0.0 && epsrel < f64::max(50.0 * EPMACH, 0.5e-28) {
        return raw(6, 0, 0, 0.0, 0.0, alist, blist, rlist, elist, iord);
    }

    // First approximation to the integral.
    let first = rule(lo, hi);
    let mut result = first.result;
    let mut abserr = first.abserr;
    let defabs = first.resabs;
    let resabs = first.resasc;
    let dres = result.abs();
    let mut errbnd = f64::max(epsabs, epsrel * dres);
    last = 1;
    rlist[0] = result;
    elist[0] = abserr;
    iord[0] = 0;
    if abserr <= 100.0 * EPMACH * defabs && abserr > errbnd {
        ier = 2;
    }
    if limit == 1 {
        ier = 1;
    }
    if ier != 0 || (abserr <= errbnd && abserr != resabs) || abserr == 0.0 {
        let neval = neval_of(last);
        return raw(
            ier, last, neval, result, abserr, alist, blist, rlist, elist, iord,
        );
    }

    let mut rlist2 = [0.0f64; 52];
    let mut res3la = [0.0f64; 3];
    rlist2[0] = result;
    let mut errmax = abserr;
    let mut maxerr = 0usize;
    let mut area = result;
    let mut errsum = abserr;
    abserr = OFLOW;
    let mut nrmax = 0usize;
    let mut nres = 0usize;
    let mut numrl2 = 1usize;
    let mut ktmin = 0;
    let mut extrap = false;
    let mut noext = false;
    let mut iroff1 = 0;
    let mut iroff2 = 0;
    let mut iroff3 = 0;
    let ksgn: i32 = if (ksgn_ge && dres >= (1.0 - 50.0 * EPMACH) * defabs)
        || (!ksgn_ge && dres > (1.0 - 50.0 * EPMACH) * defabs)
    {
        1
    } else {
        -1
    };
    let mut exit = Exit::Tests;
    let mut lcur = limit; // C's loop variable after the loop

    'main: for l in 1..limit {
        lcur = l;
        last = l + 1;
        // Bisect the subinterval with the nrmax-th largest error estimate.
        let a1 = alist[maxerr];
        let b1 = 0.5 * (alist[maxerr] + blist[maxerr]);
        let a2 = b1;
        let b2 = blist[maxerr];
        let erlast = errmax;
        let r1 = rule(a1, b1);
        let r2 = rule(a2, b2);
        let (area1, error1, defab1) = (r1.result, r1.abserr, r1.resasc);
        let (area2, error2, defab2) = (r2.result, r2.abserr, r2.resasc);
        let area12 = area1 + area2;
        let error12 = error1 + error2;
        errsum = errsum + error12 - errmax;
        area = area + area12 - rlist[maxerr];
        if defab1 != error1 && defab2 != error2 {
            if !((rlist[maxerr] - area12).abs() > 1.0e-5 * area12.abs() || error12 < 0.99 * errmax)
            {
                if extrap {
                    iroff2 += 1;
                } else {
                    iroff1 += 1;
                }
            }
            if l > 9 && error12 > errmax {
                iroff3 += 1;
            }
        }
        rlist[maxerr] = area1;
        rlist[l] = area2;
        errbnd = f64::max(epsabs, epsrel * area.abs());
        if (iroff1 + iroff2) >= 10 || iroff3 >= 20 {
            ier = 2;
        }
        if iroff2 >= 5 {
            ierror = 3;
        }
        if last == limit {
            ier = 1;
        }
        if f64::max(a1.abs(), b2.abs()) <= (1.0 + 100.0 * EPMACH) * (a2.abs() + 1000.0 * UFLOW) {
            ier = 4;
        }
        if !(error2 > error1) {
            alist[l] = a2;
            blist[maxerr] = b1;
            blist[l] = b2;
            elist[maxerr] = error1;
            elist[l] = error2;
        } else {
            alist[maxerr] = a2;
            alist[l] = a1;
            blist[l] = b1;
            rlist[maxerr] = area2;
            rlist[l] = area1;
            elist[maxerr] = error2;
            elist[l] = error1;
        }
        qpsrt(
            limit,
            last,
            &mut maxerr,
            &mut errmax,
            &elist,
            &mut iord,
            &mut nrmax,
        );
        if errsum <= errbnd {
            exit = Exit::Sum;
            break 'main;
        }
        if ier != 0 {
            break 'main;
        }
        if l == 1 {
            // LINE80
            small = (hi - lo).abs() * 0.375;
            erlarg = errsum;
            ertest = errbnd;
            rlist2[1] = area;
            continue 'main;
        }
        if noext {
            continue 'main;
        }
        erlarg -= erlast;
        if (b1 - a1).abs() > small {
            erlarg += error12;
        }
        if !extrap {
            // Is the interval to be bisected next the smallest one?
            if (blist[maxerr] - alist[maxerr]).abs() > small {
                continue 'main;
            }
            extrap = true;
            nrmax = 1;
        }
        // LINE40
        if !(ierror == 3 || erlarg <= ertest) {
            // The smallest interval has the largest error: decrease the sum of the errors over the
            // larger intervals (erlarg) before extrapolating.
            let jupbnd = if last > 2 + limit / 2 {
                limit + 3 - last
            } else {
                last
            };
            let mut larger_found = false;
            for _k in nrmax..jupbnd {
                maxerr = iord[nrmax];
                errmax = elist[maxerr];
                if (blist[maxerr] - alist[maxerr]).abs() > small {
                    larger_found = true;
                    break;
                }
                nrmax += 1;
            }
            if larger_found {
                continue 'main; // LINE90
            }
        }
        // LINE60: perform extrapolation.
        numrl2 += 1;
        rlist2[numrl2] = area;
        let (mut reseps, mut abseps) = (0.0, 0.0);
        qelg(
            &mut numrl2,
            &mut rlist2,
            &mut reseps,
            &mut abseps,
            &mut res3la,
            &mut nres,
        );
        ktmin += 1;
        if ktmin > 5 && abserr < 1.0e-3 * errsum {
            ier = 5;
        }
        if abseps < abserr {
            ktmin = 0;
            abserr = abseps;
            result = reseps;
            correc = erlarg;
            ertest = f64::max(epsabs, epsrel * reseps.abs());
            if abserr <= ertest {
                break 'main;
            }
        }
        // LINE70: prepare bisection of the smallest interval.
        if numrl2 == 0 {
            noext = true;
        }
        if ier == 5 {
            break 'main;
        }
        maxerr = iord[0];
        errmax = elist[maxerr];
        nrmax = 0;
        extrap = false;
        small *= 0.5;
        erlarg = errsum;
    }

    // Set the final result and error estimate.
    #[derive(PartialEq)]
    enum Line {
        L110,
        L115,
        L130,
    }
    let next = if exit == Exit::Sum {
        Line::L115
    } else if abserr == OFLOW {
        Line::L115
    } else if ier + ierror == 0 {
        Line::L110
    } else {
        if ierror == 3 {
            abserr += correc;
        }
        if ier == 0 {
            ier = 3;
        }
        if result != 0.0 && area != 0.0 {
            if abserr / result.abs() > errsum / area.abs() {
                Line::L115
            } else {
                Line::L110
            }
        } else if abserr > errsum {
            Line::L115
        } else if area == 0.0 {
            Line::L130
        } else {
            Line::L110
        }
    };
    let next = if next == Line::L110 {
        // Test on divergence.
        if ksgn == -1 && f64::max(result.abs(), area.abs()) <= defabs * 0.01 {
            Line::L130
        } else {
            if 0.01 > result / area || result / area > 100.0 || errsum > area.abs() {
                ier = 6;
            }
            Line::L130
        }
    } else {
        next
    };
    if next == Line::L115 {
        // Compute the global integral sum.
        result = 0.0;
        // contraction-kernel-ok: plain sum of the subinterval estimates in QUADPACK's order (rounding parity with SciPy); no linear algebra.
        for k in 0..=lcur.min(limit - 1) {
            result += rlist[k];
        }
        abserr = errsum;
    }
    if ier > 2 {
        ier -= 1;
    }
    let neval = neval_of(last);
    raw(
        ier, last, neval, result, abserr, alist, blist, rlist, elist, iord,
    )
}

/// `dqagse`: finite interval, 21-point rule.
pub(crate) fn qagse<F: Integrand + ?Sized>(
    f: &mut F,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
) -> Raw {
    adaptive(
        &mut |lo, hi| qk21(f, lo, hi),
        a,
        b,
        epsabs,
        epsrel,
        limit,
        true,
        &|last| 42 * last - 21,
    )
}

/// `dqagie`: infinite range mapped onto `(0, 1)`, 15-point rule. `inf` is 1, -1 or 2.
pub(crate) fn qagie<F: Integrand + ?Sized>(
    f: &mut F,
    bound: f64,
    inf: i32,
    epsabs: f64,
    epsrel: f64,
    limit: usize,
) -> Raw {
    let boun = if inf == 2 { 0.0 } else { bound };
    adaptive(
        &mut |lo, hi| qk15i(f, boun, inf, lo, hi),
        0.0,
        1.0,
        epsabs,
        epsrel,
        limit,
        false,
        &|last| {
            let n = 30 * last - 15;
            if inf == 2 {
                2 * n
            } else {
                n
            }
        },
    )
}

/// `dqagpe`: finite interval with break points. `points` holds the `npts` interior break points
/// (SciPy passes them after `np.unique` and clipping to `(a, b)`; `a < b`).
pub(crate) fn qagpe<F: Integrand + ?Sized>(
    f: &mut F,
    a: f64,
    b: f64,
    points: &[f64],
    epsabs: f64,
    epsrel: f64,
    limit: usize,
) -> Raw {
    let npts = points.len();
    let npts2 = npts + 2;
    // C's arrays have `limit` entries and rely on limit > npts; one spare slot keeps the loop-free
    // `limit == npts + 1`, `npts == 0` corner of the C code (which reads `rlist[1]`) in bounds.
    let cap = limit.max(npts2) + 1;
    let mut alist = vec![0.0; cap];
    let mut blist = vec![0.0; cap];
    let mut rlist = vec![0.0; cap];
    let mut elist = vec![0.0; cap];
    let mut iord = vec![0usize; cap];
    let mut level = vec![0usize; cap];
    let mut ndin = vec![0usize; npts2];
    let mut pts = vec![0.0f64; npts2];
    alist[0] = a;
    blist[0] = b;
    let mut correc = 0.0;
    let mut ier = 6;
    let mut neval = 0usize;
    let mut last = 0usize;
    let mut result = 0.0;
    let mut abserr = 0.0;
    let mut k = 0usize;
    let finish = |ier,
                  last,
                  neval,
                  result,
                  abserr,
                  alist: Vec<f64>,
                  blist: Vec<f64>,
                  rlist: Vec<f64>,
                  elist: Vec<f64>,
                  iord: Vec<usize>| Raw {
        result,
        abserr,
        neval,
        ier,
        last,
        alist,
        blist,
        rlist,
        elist,
        iord,
    };
    if limit <= npts || (epsabs <= 0.0 && epsrel < f64::max(50.0 * EPMACH, 0.5e-28)) {
        return finish(
            ier, last, neval, result, abserr, alist, blist, rlist, elist, iord,
        );
    }
    ier = 0;
    let sign = if a > b { -1.0 } else { 1.0 };
    pts[0] = f64::min(a, b);
    for i in 0..npts {
        pts[i + 1] = points[i];
    }
    pts[npts + 1] = f64::max(a, b);
    let nint = npts + 1;
    let mut a1 = pts[0];
    if npts != 0 {
        for i in 0..nint {
            for j in (i + 1)..(nint + 1) {
                if pts[i] <= pts[j] {
                    continue;
                }
                pts.swap(i, j);
            }
        }
        if pts[0] != f64::min(a, b) || pts[nint] != f64::max(a, b) {
            return finish(
                6, last, neval, result, abserr, alist, blist, rlist, elist, iord,
            );
        }
    }
    let mut resabs = 0.0;
    for i in 0..nint {
        let b1 = pts[i + 1];
        let r = qk21(f, a1, b1);
        let (area1, error1, defabs, resa) = (r.result, r.abserr, r.resabs, r.resasc);
        abserr += error1;
        result += area1;
        ndin[i] = 0;
        if error1 == resa && error1 != 0.0 {
            ndin[i] = 1;
        }
        resabs += defabs;
        level[i] = 0;
        elist[i] = error1;
        alist[i] = a1;
        blist[i] = b1;
        rlist[i] = area1;
        iord[i] = i;
        a1 = b1;
    }
    let mut errsum = 0.0;
    for i in 0..nint {
        if ndin[i] == 1 {
            elist[i] = abserr;
        }
        errsum += elist[i];
    }
    last = nint;
    neval = 21 * nint;
    let dres = result.abs();
    let mut errbnd = f64::max(epsabs, epsrel * dres);
    if abserr <= 100.0 * EPMACH * resabs && abserr > errbnd {
        ier = 2;
    }
    if nint != 1 {
        for i in 0..npts {
            let jlow = i + 1;
            let mut ind1 = iord[i];
            for j in jlow..nint {
                let ind2 = iord[j];
                if elist[ind1] > elist[ind2] {
                    continue;
                }
                ind1 = ind2;
                k = j;
            }
            if ind1 == iord[i] {
                continue;
            }
            iord[k] = iord[i];
            iord[i] = ind1;
        }
        if limit < npts2 {
            ier = 1;
        }
    }
    // LINE210 target for the early exit.
    if ier != 0 || abserr <= errbnd {
        if ier > 2 {
            ier -= 1;
        }
        result *= sign;
        return finish(
            ier, last, neval, result, abserr, alist, blist, rlist, elist, iord,
        );
    }

    let mut rlist2 = [0.0f64; 52];
    let mut res3la = [0.0f64; 3];
    rlist2[0] = result;
    let mut maxerr = iord[0];
    let mut errmax = elist[maxerr];
    let mut area = result;
    let mut nrmax = 0usize;
    let mut nres = 0usize;
    let mut numrl2 = 0usize;
    let mut ktmin = 0;
    let mut extrap = false;
    let mut noext = false;
    let mut erlarg = errsum;
    let mut ertest = errbnd;
    let mut levmax = 1usize;
    let mut iroff1 = 0;
    let mut iroff2 = 0;
    let mut iroff3 = 0;
    let mut ierror = 0;
    abserr = OFLOW;
    let ksgn: i32 = if dres >= (1.0 - 50.0 * EPMACH) * resabs {
        1
    } else {
        -1
    };
    let mut sum_exit = false;
    let mut lcur = npts2 - 1;

    'main: for l in (npts2 - 1)..limit {
        lcur = l;
        last = l + 1;
        let levcur = level[maxerr] + 1;
        let a1 = alist[maxerr];
        let b1 = 0.5 * (alist[maxerr] + blist[maxerr]);
        let a2 = b1;
        let b2 = blist[maxerr];
        let erlast = errmax;
        let r1 = qk21(f, a1, b1);
        let r2 = qk21(f, a2, b2);
        let (area1, error1, defab1) = (r1.result, r1.abserr, r1.resasc);
        let (area2, error2, defab2) = (r2.result, r2.abserr, r2.resasc);
        neval += 42;
        let area12 = area1 + area2;
        let error12 = error1 + error2;
        errsum = errsum + error12 - errmax;
        area = area + area12 - rlist[maxerr];
        if defab1 != error1 && defab2 != error2 {
            if !((rlist[maxerr] - area12).abs() > 1.0e-5 * area12.abs() || error12 < 0.99 * errmax)
            {
                if extrap {
                    iroff2 += 1;
                } else {
                    iroff1 += 1;
                }
            }
            if l > 9 && error12 > errmax {
                iroff3 += 1;
            }
        }
        level[maxerr] = levcur;
        level[l] = levcur;
        rlist[maxerr] = area1;
        rlist[l] = area2;
        errbnd = f64::max(epsabs, epsrel * area.abs());
        if (iroff1 + iroff2) >= 10 || iroff3 >= 20 {
            ier = 2;
        }
        if iroff2 >= 5 {
            ierror = 3;
        }
        if last == limit {
            ier = 1;
        }
        if f64::max(a1.abs(), b2.abs()) <= (1.0 + 100.0 * EPMACH) * (a2.abs() + 1000.0 * UFLOW) {
            ier = 4;
        }
        if !(error2 > error1) {
            alist[l] = a2;
            blist[maxerr] = b1;
            blist[l] = b2;
            elist[maxerr] = error1;
            elist[l] = error2;
        } else {
            alist[maxerr] = a2;
            alist[l] = a1;
            blist[l] = b1;
            rlist[maxerr] = area2;
            rlist[l] = area1;
            elist[maxerr] = error2;
            elist[l] = error1;
        }
        qpsrt(
            limit,
            last,
            &mut maxerr,
            &mut errmax,
            &elist,
            &mut iord,
            &mut nrmax,
        );
        if errsum <= errbnd {
            sum_exit = true;
            break 'main;
        }
        if ier != 0 {
            break 'main;
        }
        if noext {
            continue 'main;
        }
        erlarg -= erlast;
        if levcur + 1 <= levmax {
            erlarg += error12;
        }
        if !extrap {
            if level[maxerr] + 1 <= levmax {
                continue 'main;
            }
            extrap = true;
            nrmax = 1;
        }
        if ierror != 3 && !(erlarg <= ertest) {
            let jupbnd = if last > 2 + limit / 2 {
                limit + 3 - last
            } else {
                last
            };
            let mut larger_found = false;
            for _k in nrmax..jupbnd {
                maxerr = iord[nrmax];
                errmax = elist[maxerr];
                if level[maxerr] + 1 <= levmax {
                    larger_found = true;
                    break;
                }
                nrmax += 1;
            }
            if larger_found {
                continue 'main; // LINE160
            }
        }
        numrl2 += 1;
        rlist2[numrl2] = area;
        if numrl2 > 1 {
            let (mut reseps, mut abseps) = (0.0, 0.0);
            qelg(
                &mut numrl2,
                &mut rlist2,
                &mut reseps,
                &mut abseps,
                &mut res3la,
                &mut nres,
            );
            ktmin += 1;
            if ktmin > 5 && abserr < 1.0e-3 * errsum {
                ier = 5;
            }
            if abseps < abserr {
                ktmin = 0;
                abserr = abseps;
                result = reseps;
                correc = erlarg;
                ertest = f64::max(epsabs, epsrel * reseps.abs());
                if abserr < ertest {
                    break 'main;
                }
            }
            // LINE150
            if numrl2 == 0 {
                noext = true;
            }
            if ier >= 5 {
                break 'main;
            }
        }
        // LINE155
        maxerr = iord[0];
        errmax = elist[maxerr];
        nrmax = 0;
        extrap = false;
        levmax += 1;
        erlarg = errsum;
    }

    #[derive(PartialEq)]
    enum Line {
        L180,
        L190,
        L210,
    }
    let next = if sum_exit || abserr == OFLOW {
        Line::L190
    } else if ier + ierror == 0 {
        Line::L180
    } else {
        if ierror == 3 {
            abserr += correc;
        }
        if ier == 0 {
            ier = 3;
        }
        if result != 0.0 && area != 0.0 {
            if abserr / result.abs() > errsum / area.abs() {
                Line::L190
            } else {
                Line::L180
            }
        } else if abserr > errsum {
            Line::L190
        } else if area == 0.0 {
            Line::L210
        } else {
            Line::L180
        }
    };
    let next = if next == Line::L180 {
        if ksgn == -1 && f64::max(result.abs(), area.abs()) <= resabs * 0.01 {
            Line::L210
        } else {
            if 0.01 > result / area || result / area > 100.0 || errsum > area.abs() {
                ier = 6;
            }
            Line::L210
        }
    } else {
        next
    };
    if next == Line::L190 {
        result = 0.0;
        // contraction-kernel-ok: plain sum of the subinterval estimates in QUADPACK's order (rounding parity with SciPy); no linear algebra.
        for kk in 0..=lcur {
            result += rlist[kk];
        }
        abserr = errsum;
    }
    if ier > 2 {
        ier -= 1;
    }
    result *= sign;
    finish(
        ier, last, neval, result, abserr, alist, blist, rlist, elist, iord,
    )
}
