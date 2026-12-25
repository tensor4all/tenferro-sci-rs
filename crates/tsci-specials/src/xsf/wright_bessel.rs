//! Wright's generalized Bessel function `Φ(a, b; x)` for `f64`, `a, b, x >= 0`.
//!
//! Ported from xsf `include/xsf/wright_bessel.h` at
//! `scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`wb_series`,
//! `wb_log_series`, `wb_large_a`, `wb_small_a`, `wb_asymptotic`,
//! `wright_bessel_t`), BSD-3-Clause, see `LICENSE-BSD-3-Clause-xsf`.
//! Copyright of the original: Christian Lorentzen.
//!
//! The regions of xsf in which a branch is inaccurate are left to the series
//! of [`crate::generic::wright_bessel`]; see `docs/upstream-issues.md`.
//! In particular xsf's fifth branch, Luchko's integral representation with a
//! fitted contour radius, is not ported: `direct_series`, the defining series
//! summed from its first term, covers the moderate part of its region, and the
//! series around the largest term covers the rest.

use std::f64::consts::PI;

use crate::generic::wright_bessel::{non_finite, peak_sum};

use super::gamma::{gammaln, lgam_sgn, loggamma, rgamma};
use super::lanczos::{lanczos_sum_expg_scaled, LANCZOS_G};
use super::polevl::polevl;
use super::psi::digamma;
use super::zeta::zeta;

/// Smallest `x` with `rgamma(x) == 0` for large `x`.
const RGAMMA_ZERO: f64 = 178.472_411_158_866_37;

/// `ln Γ(x)` (Cephes `lgam`).
fn lgam(x: f64) -> f64 {
    lgam_sgn(x).0
}

/// `factor · exp(x) / Γ(y)` through the Lanczos approximation, also where the
/// numerator of that form leaves the range although the result does not: for
/// `y < 1/2` it is larger than `exp(x) / Γ(y)`.
fn exp_rgamma(x: f64, y: f64, factor: f64) -> f64 {
    let exponent = x + (1.0 - (y + LANCZOS_G - 0.5).ln()) * (y - 0.5);
    let sum = lanczos_sum_expg_scaled(y);
    if (-690.0..700.0).contains(&exponent) {
        factor * (exponent.exp() / sum)
    } else {
        // In two halves, so that only the result can overflow, or round to the
        // subnormal grid.
        let half = (0.5 * exponent).exp();
        half / sum * factor * half
    }
}

/// 1. Taylor series in `x`, the terms `nstart..nstop`.
fn wb_series(a: f64, b: f64, x: f64, nstart: u32, mut nstop: u32) -> f64 {
    let mut xk_k = x.powi(nstart as i32) * rgamma(f64::from(nstart + 1));
    let mut res = xk_k * rgamma(f64::from(nstart) * a + b);
    if nstop > nstart {
        // Terms up to a k + b <= RGAMMA_ZERO. xsf stops one term earlier and so
        // returns 0 for, e.g., a = 135, b = 0, where the only term is k = 1.
        let k_max = ((RGAMMA_ZERO - b) / a).floor() + 1.0;
        if f64::from(nstop) > k_max {
            nstop = k_max as u32;
        }
        for k in nstart + 1..nstop {
            xk_k *= x / f64::from(k);
            res += xk_k * rgamma(a * f64::from(k) + b);
        }
    }
    res
}

/// `ln Φ` from [`wb_series`], with the `k = 0` term split off.
fn wb_log_series(a: f64, b: f64, x: f64, nstop: u32) -> f64 {
    let t0 = rgamma(b);
    let tail = wb_series(a, b, x, 1, nstop);
    if tail < t0 {
        return -loggamma(b) + (tail / t0).ln_1p();
    }
    (t0 + tail).ln()
}

/// 2. Taylor series around the largest term, for large `a`.
fn wb_large_a(log_wb: bool, a: f64, b: f64, x: f64, n: i32) -> f64 {
    let k_max = (a.powf(-a) * x).powf(1.0 / (1.0 + a)) as i32;
    let nstart = (k_max - n / 2).max(0);

    let mut res = 0.0;
    let lnx = x.ln();
    // Factor out the largest term, if it is larger than one.
    let mut max_exponent = f64::max(
        0.0,
        f64::from(k_max) * lnx - lgam(f64::from(k_max + 1)) - lgam(a * f64::from(k_max) + b),
    );
    let mut kstart = nstart;
    if log_wb && nstart == 0 && b > 0.0 {
        // For the logarithm, factor out the k = 0 term if it is the largest.
        let lgam_b = loggamma(b);
        if lnx - lgam(a + b) <= -lgam_b {
            max_exponent = -lgam_b;
            kstart = 1;
        }
    }
    for k in kstart..nstart + n {
        let k = f64::from(k);
        res += (k * lnx - lgam(k + 1.0) - lgam(a * k + b) - max_exponent).exp();
    }

    if !log_wb {
        res * max_exponent.exp()
    } else if kstart > nstart {
        max_exponent + res.ln_1p()
    } else {
        max_exponent + res.ln()
    }
}

/// 3. Taylor series in `a = 0` up to order 5, for tiny `a`.
fn wb_small_a(log_wb: bool, a: f64, b: f64, x: f64, mut order: usize) -> f64 {
    let mut pa = [0.0; 6]; // coefficients of a^k
    let mut pb = [0.0; 6]; // powers of b^k/k!, or polygamma terms
    const C: [f64; 5] = [
        1.0,
        1.154_431_329_803_065_7,
        -3.935_268_429_121_523,
        -1.008_063_240_818_285_7,
        19.984_633_365_874_98,
    ];
    let px = [
        1.0,
        x,
        x * (x + 1.0),
        x * (x * (x + 3.0) + 1.0),
        x * (x * (x * (x + 6.0) + 7.0) + 1.0),
        x * (x * (x * (x * (x + 10.0) + 25.0) + 15.0) + 1.0),
    ];
    if b <= 1e-3 {
        // Series in both a and b.
        pb[0] = 1.0;
        for k in 1..5 {
            pb[k] = b / k as f64 * pb[k - 1];
        }
        pa[5] = rgamma(b);
        pa[4] = px[1] * (C[0] + C[1] * b + C[2] * pb[2] + C[3] * pb[3] + C[4] * pb[4]);
        pa[3] = px[2] / 2.0 * (C[1] + C[2] * b + C[3] * pb[2] + C[4] * pb[3]);
        pa[2] = px[3] / 6.0 * (C[2] + C[3] * b + C[4] * pb[2]);
        pa[1] = px[4] / 24.0 * (C[3] + C[4] * b);
        pa[0] = px[5] / 120.0 * C[4];
        // Where the sum, about b + a x, comes close to the subnormal range,
        // `polevl` would round to its grid before exp(x) scales the error up:
        // the sum is then formed times 2^600.
        let lift = if pa[5] + a * x < 1e-200 { 600 } else { 0 };
        let scale = 2.0_f64.powi(lift);
        for c in &mut pa {
            *c *= scale;
        }
        if !log_wb {
            x.exp() * polevl(a, &pa) / scale
        } else {
            x + polevl(a, &pa).ln() - f64::from(lift) * std::f64::consts::LN_2
        }
    } else {
        let dg = digamma(b);
        let pg1 = zeta(2.0, b); // polygamma(1, b)
        let lead = if log_wb { 0.0 } else { 1.0 }; // left out for log1p
        let mut res = if order <= 2 {
            lead + a * x * (-dg + 0.5 * a * (1.0 + x) * (dg * dg - pg1))
        } else {
            order = order.min(5);
            let pg2 = -2.0 * zeta(3.0, b);
            pb[0] = 1.0;
            pb[1] = -dg;
            pb[2] = dg * dg - pg1;
            pb[3] = (-dg * dg + 3.0 * pg1) * dg - pg2;
            pa[order] = lead;
            pa[order - 1] = px[1] * pb[1];
            pa[order - 2] = px[2] * pb[2] / 2.0;
            pa[order - 3] = px[3] * pb[3] / 6.0;
            if order >= 4 {
                let pg3 = 6.0 * zeta(4.0, b);
                pb[4] = ((dg * dg - 6.0 * pg1) * dg + 4.0 * pg2) * dg + 3.0 * pg1 * pg1 - pg3;
                pa[order - 4] = px[4] * pb[4] / 24.0;
                if order >= 5 {
                    let pg4 = -24.0 * zeta(5.0, b);
                    pb[5] = (((-dg * dg + 10.0 * pg1) * dg - 10.0 * pg2) * dg - 15.0 * pg1 * pg1
                        + 5.0 * pg3)
                        * dg
                        + 10.0 * pg1 * pg2
                        - pg4;
                    pa[order - 5] = px[5] * pb[5] / 120.0;
                }
            }
            polevl(a, &pa[..=order])
        };
        if !log_wb {
            res = exp_rgamma(x, b, res);
        } else {
            res = x - loggamma(b) + res.ln_1p();
        }
        res
    }
}

/// The coefficients of the asymptotic series.
#[rustfmt::skip]
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
fn asymptotic_coefficients(a: f64, b: f64) -> [f64; 9] {
    let mut pa = [1.0; 15]; // powers of a
    let mut pb = [1.0; 17]; // powers of b
    let mut ap1 = [1.0; 9]; // powers of 1 + a
    let mut c = [0.0; 9];
    for k in 1..15 {
        pa[k] = pa[k - 1] * a;
    }
    for k in 1..17 {
        pb[k] = pb[k - 1] * b;
    }
    for k in 1..9 {
        ap1[k] = ap1[k - 1] * (1.0 + a);
    }

    c[0] = 1.0 / (2.0 * PI * ap1[1]).sqrt();

    c[1] = c[0] / (24.0 * ap1[1]);
    c[1] *= (2.0 * a + 1.0) * (2.0 + a) - 12.0 * b * (1.0 + a - b);

    c[2] = c[0] / (1152.0 * ap1[2]);
    c[2] *=
        144.0 * pb[4] - 96.0 * pb[3] * (5.0 * a + 1.0) + 24.0 * pb[2] * (20.0 * pa[2] + 5.0 * a - 4.0) -
         24.0 * b * ap1[1] * (6.0 * pa[2] - 7.0 * a - 2.0) + (a + 2.0) * (2.0 * a + 1.0) * (2.0 * pa[2] - 19.0 * a + 2.0);

    c[3] = c[0] / (414720.0 * ap1[3]);
    c[3] *=
        8640.0 * pb[6] - 8640.0 * pb[5] * (7.0 * a - 1.0) + 10800.0 * pb[4] * (14.0 * pa[2] - 7.0 * a - 2.0) -
         1440.0 * pb[3] * (112.0 * pa[3] - 147.0 * pa[2] - 63.0 * a + 8.0) +
         180.0 * pb[2] * (364.0 * pa[4] - 1288.0 * pa[3] - 567.0 * pa[2] + 392.0 * a + 76.0) -
         180.0 * b * ap1[1] * (20.0 * pa[4] - 516.0 * pa[3] + 417.0 * pa[2] + 172.0 * a - 12.0) -
         (a + 2.0) * (2.0 * a + 1.0) * (556.0 * pa[4] + 1628.0 * pa[3] - 9093.0 * pa[2] + 1628.0 * a + 556.0);

    c[4] = c[0] / (39813120.0 * ap1[4]);
    c[4] *=
        103680.0 * pb[8] - 414720.0 * pb[7] * (3.0 * a - 1.0) + 725760.0 * pb[6] * a * (8.0 * a - 7.0) -
         48384.0 * pb[5] * (274.0 * pa[3] - 489.0 * pa[2] + 39.0 * a + 26.0) +
         30240.0 * pb[4] * (500.0 * pa[4] - 1740.0 * pa[3] + 495.0 * pa[2] + 340.0 * a - 12.0) -
         2880.0 * pb[3] * (2588.0 * pa[5] - 19780.0 * pa[4] + 14453.0 * pa[3] + 9697.0 * pa[2] - 1892.0 * a - 404.0) +
         48.0 * pb[2] *
             (11488.0 * pa[6] - 547836.0 * pa[5] + 1007484.0 * pa[4] + 593353.0 * pa[3] - 411276.0 * pa[2] - 114396.0 * a + 4288.0) +
         48.0 * b * ap1[1] *
             (7784.0 * pa[6] + 48180.0 * pa[5] - 491202.0 * pa[4] + 336347.0 * pa[3] + 163734.0 * pa[2] - 28908.0 * a - 5560.0) -
         (a + 2.0) * (2.0 * a + 1.0) *
             (4568.0 * pa[6] - 226668.0 * pa[5] - 465702.0 * pa[4] + 2013479.0 * pa[3] - 465702.0 * pa[2] - 226668.0 * a + 4568.0);

    c[5] = c[0] / (6688604160.0 * ap1[5]);
    c[5] *=
        1741824.0 * pb[10] - 2903040.0 * pb[9] * (11.0 * a - 5.0) + 2177280.0 * pb[8] * (110.0 * pa[2] - 121.0 * a + 14.0) -
         580608.0 * pb[7] * (1628.0 * pa[3] - 3333.0 * pa[2] + 1023.0 * a + 52.0) +
         169344.0 * pb[6] * (12364.0 * pa[4] - 43648.0 * pa[3] + 26763.0 * pa[2] + 1232.0 * a - 788.0) -
         24192.0 * pb[5] * (104852.0 * pa[5] - 646624.0 * pa[4] + 721391.0 * pa[3] - 16841.0 * pa[2] - 74096.0 * a + 148.0) +
         2016.0 * pb[4] *
             (710248.0 * pa[6] - 8878716.0 * pa[5] + 17928834.0 * pa[4] - 3333407.0 * pa[3] - 4339566.0 * pa[2] + 287364.0 * a +
              89128.0) -
         1344.0 * pb[3] *
             (87824.0 * pa[7] - 7150220.0 * pa[6] + 29202756.0 * pa[5] - 15113527.0 * pa[4] - 14223011.0 * pa[3] + 3462492.0 * pa[2] +
              1137092.0 * a - 18896.0) -
         84.0 * pb[2] *
             (1690480.0 * pa[8] + 14139136.0 * pa[7] - 232575464.0 * pa[6] + 296712592.0 * pa[5] + 215856619.0 * pa[4] -
              152181392.0 * pa[3] - 47718440.0 * pa[2] + 5813632.0 * a + 943216.0) +
         84.0 * b * ap1[1] *
             (82224.0 * pa[8] - 5628896.0 * pa[7] - 26466520.0 * pa[6] + 168779208.0 * pa[5] - 104808005.0 * pa[4] -
              56259736.0 * pa[3] + 15879912.0 * pa[2] + 4020640.0 * a - 63952.0) +
         (a + 2.0) * (2.0 * a + 1.0) *
             (2622064.0 * pa[8] + 12598624.0 * pa[7] - 167685080.0 * pa[6] - 302008904.0 * pa[5] + 1115235367.0 * pa[4] -
              302008904.0 * pa[3] - 167685080.0 * pa[2] + 12598624.0 * a + 2622064.0);

    c[6] = c[0] / (4815794995200.0 * ap1[6]);
    c[6] *=
        104509440.0 * pb[12] - 209018880.0 * pb[11] * (13.0 * a - 7.0) + 574801920.0 * pb[10] * (52.0 * pa[2] - 65.0 * a + 12.0) -
         63866880.0 * pb[9] * (2834.0 * pa[3] - 6279.0 * pa[2] + 2769.0 * a - 134.0) +
         23950080.0 * pb[8] * (27404.0 * pa[4] - 98228.0 * pa[3] + 78663.0 * pa[2] - 10868.0 * a - 1012.0) -
         13685760.0 * pb[7] * (105612.0 * pa[5] - 599196.0 * pa[4] + 791843.0 * pa[3] - 224913.0 * pa[2] - 27612.0 * a + 4540.0) +
         2661120.0 * pb[6] *
             (693680.0 * pa[6] - 6473532.0 * pa[5] + 13736424.0 * pa[4] - 7047469.0 * pa[3] - 723840.0 * pa[2] + 471588.0 * a +
              7376.0) -
         2661120.0 * pb[5] *
             (432536.0 * pa[7] - 7850804.0 * pa[6] + 27531114.0 * pa[5] - 24234457.0 * pa[4] - 703001.0 * pa[3] + 3633474.0 * pa[2] -
              36244.0 * a - 45128.0) +
         166320.0 * pb[4] *
             (548912.0 * pa[8] - 75660832.0 * pa[7] + 502902712.0 * pa[6] - 764807992.0 * pa[5] + 91248287.0 * pa[4] +
              217811464.0 * pa[3] - 20365384.0 * pa[2] - 9776416.0 * a + 37936.0) +
         10080.0 * pb[3] *
             (18759728.0 * pa[9] + 165932208.0 * pa[8] - 4710418440.0 * pa[7] + 13686052536.0 * pa[6] - 5456818809.0 * pa[5] -
              6834514245.0 * pa[4] + 1919299512.0 * pa[3] + 752176152.0 * pa[2] - 45661200.0 * a - 8616848.0) -
         360.0 * pb[2] *
             (32743360.0 * pa[10] - 3381871792.0 * pa[9] - 21488827776.0 * pa[8] + 200389923864.0 * pa[7] -
              198708005340.0 * pa[6] - 171633799779.0 * pa[5] + 123124874028.0 * pa[4] + 40072774872.0 * pa[3] -
              9137993280.0 * pa[2] - 1895843248.0 * a + 18929728.0) -
         360.0 * b * ap1[1] *
             (57685408.0 * pa[10] + 406929456.0 * pa[9] - 6125375760.0 * pa[8] - 27094918920.0 * pa[7] +
              128752249410.0 * pa[6] - 74866710561.0 * pa[5] - 42917416470.0 * pa[4] + 16256951352.0 * pa[3] +
              4375268400.0 * pa[2] - 316500688.0 * a - 47197152.0) +
         (a + 2.0) * (2.0 * a + 1.0) *
             (167898208.0 * pa[10] - 22774946512.0 * pa[9] - 88280004528.0 * pa[8] + 611863976472.0 * pa[7] +
              1041430242126.0 * pa[6] - 3446851131657.0 * pa[5] + 1041430242126.0 * pa[4] + 611863976472.0 * pa[3] -
              88280004528.0 * pa[2] - 22774946512.0 * a + 167898208.0);

    c[7] = c[0] / (115579079884800.0 * ap1[7]);
    c[7] *=
        179159040.0 * pb[14] - 1254113280.0 * pb[13] * (5.0 * a - 3.0) + 1358622720.0 * pb[12] * (70.0 * pa[2] - 95.0 * a + 22.0) -
         905748480.0 * pb[11] * (904.0 * pa[3] - 2109.0 * pa[2] + 1119.0 * a - 112.0) +
         1245404160.0 * pb[10] * (3532.0 * pa[4] - 12824.0 * pa[3] + 11829.0 * pa[2] - 2824.0 * a + 44.0) -
         59304960.0 * pb[9] * (256820.0 * pa[5] - 1397680.0 * pa[4] + 2025545.0 * pa[3] - 869495.0 * pa[2] + 52000.0 * a + 8788.0) +
         14826240.0 * pb[8] *
             (2274536.0 * pa[6] - 18601572.0 * pa[5] + 40698318.0 * pa[4] - 28230079.0 * pa[3] + 3916398.0 * pa[2] + 832668.0 * a -
              65176.0) -
         59304960.0 * pb[7] *
             (760224.0 * pa[7] - 9849164.0 * pa[6] + 32495784.0 * pa[5] - 34813869.0 * pa[4] + 9175207.0 * pa[3] + 1898688.0 * pa[2] -
              469788.0 * a - 13184.0) +
         25945920.0 * pb[6] *
             (1167504.0 * pa[8] - 28779840.0 * pa[7] + 149752856.0 * pa[6] - 246026112.0 * pa[5] + 111944073.0 * pa[4] +
              18341600.0 * pa[3] - 12131496.0 * pa[2] - 274368.0 * a + 102800.0) -
         157248.0 * pb[5] *
             (12341872.0 * pa[9] - 3122991216.0 * pa[8] + 29900054232.0 * pa[7] - 78024816720.0 * pa[6] +
              58914656739.0 * pa[5] + 4637150811.0 * pa[4] - 11523402480.0 * pa[3] + 236218968.0 * pa[2] + 337923216.0 * a +
              1592048.0) -
         28080.0 * pb[4] *
             (265154912.0 * pa[10] + 2276098704.0 * pa[9] - 105569461008.0 * pa[8] + 496560666360.0 * pa[7] -
              627891462858.0 * pa[6] + 41935358025.0 * pa[5] + 203913875814.0 * pa[4] - 23984801544.0 * pa[3] -
              13869306000.0 * pa[2] + 372786832.0 * a + 103532640.0) +
         1440.0 * pb[3] *
             (310292864.0 * pa[11] - 55169117872.0 * pa[10] - 358957020112.0 * pa[9] + 5714152556088.0 * pa[8] -
              13241597459352.0 * pa[7] + 4220720097141.0 * pa[6] + 6845418090249.0 * pa[5] - 2129559215808.0 * pa[4] -
              909225098472.0 * pa[3] + 107518582576.0 * pa[2] + 25619444368.0 * a - 113832704.0) +
         12.0 * pb[2] *
             (135319651136.0 * pa[12] + 1119107842176.0 * pa[11] - 22193518174320.0 * pa[10] - 133421793595520.0 * pa[9] +
              860103051087996.0 * pa[8] - 703353374803080.0 * pa[7] - 704240127687381.0 * pa[6] +
              513111704637960.0 * pa[5] + 166909061348316.0 * pa[4] - 57671564069120.0 * pa[3] - 12453426246000.0 * pa[2] +
              695901207936.0 * a + 93786157376.0) -
         12.0 * b * ap1[1] *
             (4365353408.0 * pa[12] - 720248637504.0 * pa[11] - 4222331152560.0 * pa[10] + 29413934270560.0 * pa[9] +
              132123980710980.0 * pa[8] - 511247376962820.0 * pa[7] + 283403639131779.0 * pa[6] +
              170415792320940.0 * pa[5] - 79274388426588.0 * pa[4] - 21009953050400.0 * pa[3] + 3284035340880.0 * pa[2] +
              589294339776.0 * a - 3693760576.0) -
         (a + 2.0) * (2.0 * a + 1.0) *
             (34221025984.0 * pa[12] + 226022948160.0 * pa[11] - 5067505612464.0 * pa[10] - 18868361443936.0 * pa[9] +
              86215425028308.0 * pa[8] + 143500920544692.0 * pa[7] - 437682618704613.0 * pa[6] + 143500920544692.0 * pa[5] +
              86215425028308.0 * pa[4] - 18868361443936.0 * pa[3] - 5067505612464.0 * pa[2] + 226022948160.0 * a +
              34221025984.0);

    c[8] = c[0] / (22191183337881600.0 * ap1[8]);
    c[8] *=
        2149908480.0 * pb[16] - 5733089280.0 * pb[15] * (17.0 * a - 11.0) +
         7166361600.0 * pb[14] * (272.0 * pa[2] - 391.0 * a + 104.0) -
         3344302080.0 * pb[13] * (6766.0 * pa[3] - 16371.0 * pa[2] + 9741.0 * a - 1306.0) +
         1811496960.0 * pb[12] * (93092.0 * pa[4] - 341564.0 * pa[3] + 344199.0 * pa[2] - 104924.0 * a + 6308.0) -
         517570560.0 * pb[11] *
             (1626220.0 * pa[5] - 8641508.0 * pa[4] + 13274773.0 * pa[3] - 6952303.0 * pa[2] + 1007420.0 * a + 5564.0) +
         284663808.0 * pb[10] *
             (9979136.0 * pa[6] - 75766892.0 * pa[5] + 169256148.0 * pa[4] - 136824959.0 * pa[3] + 35714348.0 * pa[2] -
              463692.0 * a - 293664.0) -
         1423319040.0 * pb[9] *
             (4466648.0 * pa[7] - 49231116.0 * pa[6] + 157507414.0 * pa[5] - 187114257.0 * pa[4] + 78372295.0 * pa[3] -
              4470082.0 * pa[2] - 1913996.0 * a + 82424.0) +
         266872320.0 * pb[8] *
             (33133136.0 * pa[8] - 564264544.0 * pa[7] + 2618606424.0 * pa[6] - 4491310104.0 * pa[5] + 2853943765.0 * pa[4] -
              374694552.0 * pa[3] - 135365288.0 * pa[2] + 17623968.0 * a + 696912.0) -
         2156544.0 * pb[7] *
             (2914256144.0 * pa[9] - 93491712432.0 * pa[8] + 664876176984.0 * pa[7] - 1661362937880.0 * pa[6] +
              1563719627313.0 * pa[5] - 382840842843.0 * pa[4] - 115399415640.0 * pa[3] + 34565562936.0 * pa[2] +
              1609337232.0 * a - 217321904.0) +
         179712.0 * pb[6] *
             (1266018560.0 * pa[10] - 789261834512.0 * pa[9] + 10186841596896.0 * pa[8] - 38877799073352.0 * pa[7] +
              54334425968952.0 * pa[6] - 22529574889533.0 * pa[5] - 5132942328000.0 * pa[4] + 3438377465592.0 * pa[3] +
              84287641248.0 * pa[2] - 72493479440.0 * a - 807415936.0) +
         13824.0 * pb[5] *
             (156356794976.0 * pa[11] + 1180898077328.0 * pa[10] - 90615270907936.0 * pa[9] + 609258947056248.0 * pa[8] -
              1312655191366722.0 * pa[7] + 885900509321745.0 * pa[6] + 112162151855265.0 * pa[5] -
              212803071513258.0 * pa[4] + 6805217831352.0 * pa[3] + 10051742651296.0 * pa[2] - 55035924848.0 * a -
              52946379296.0) -
         576.0 * pb[4] *
             (143943926464.0 * pa[12] - 60115486481856.0 * pa[11] - 376366989757200.0 * pa[10] +
              9534223075576160.0 * pa[9] - 35603777465262396.0 * pa[8] + 39375990156664980.0 * pa[7] -
              868175004137259.0 * pa[6] - 14279180718355020.0 * pa[5] + 1985747535239364.0 * pa[4] +
              1264001337603680.0 * pa[3] - 75972792514320.0 * pa[2] - 23855850572736.0 * a - 4996648256.0) -
         384.0 * pb[3] *
             (2038525473856.0 * pa[13] + 16057322146112.0 * pa[12] - 502133360559024.0 * pa[11] -
              2985686417468080.0 * pa[10] + 32418922182093292.0 * pa[9] - 63665380623022452.0 * pa[8] +
              16481208821092575.0 * pa[7] + 34161547357596099.0 * pa[6] - 11490298497454932.0 * pa[5] -
              5117272758337156.0 * pa[4] + 933703210750480.0 * pa[3] + 234855186762000.0 * pa[2] - 7860524600000.0 * a -
              1226607567040.0) +
         96.0 * pb[2] *
             (324439754752.0 * pa[14] - 77231415197120.0 * pa[13] - 539102931841856.0 * pa[12] +
              4618258299956336.0 * pa[11] + 28588485529469792.0 * pa[10] - 141383982651179428.0 * pa[9] +
              98783147840417772.0 * pa[8] + 112831723492305801.0 * pa[7] - 83329761150975036.0 * pa[6] -
              26553582937192900.0 * pa[5] + 12469117738765952.0 * pa[4] + 2587165396642160.0 * pa[3] -
              340406368038080.0 * pa[2] - 53659641606080.0 * a + 219671272960.0) +
         96.0 * b * ap1[1] *
             (1026630779520.0 * pa[14] + 8781958472768.0 * pa[13] - 210659786204384.0 * pa[12] -
              1222283505284208.0 * pa[11] + 5064251967491416.0 * pa[10] + 24013052207628140.0 * pa[9] -
              79710880160087370.0 * pa[8] + 42596558293213227.0 * pa[7] + 26570293386695790.0 * pa[6] -
              14407831324576884.0 * pa[5] - 3617322833922440.0 * pa[4] + 950664948554384.0 * pa[3] +
              172358006894496.0 * pa[2] - 7430887938496.0 * a - 889746675584.0) -
         (a + 2.0) * (2.0 * a + 1.0) *
             (573840801152.0 * pa[14] - 156998277198784.0 * pa[13] - 898376974770592.0 * pa[12] +
              8622589006459984.0 * pa[11] + 32874204024803560.0 * pa[10] - 111492707520083828.0 * pa[9] -
              184768503480287646.0 * pa[8] + 528612016938984183.0 * pa[7] - 184768503480287646.0 * pa[6] -
              111492707520083828.0 * pa[5] + 32874204024803560.0 * pa[4] + 8622589006459984.0 * pa[3] -
              898376974770592.0 * pa[2] - 156998277198784.0 * a + 573840801152.0);
    c
}

/// 4. Asymptotic expansion for large `x` up to order 8.
fn wb_asymptotic(log_wb: bool, a: f64, b: f64, x: f64) -> f64 {
    let c = asymptotic_coefficients(a, b);
    let ap1 = 1.0 + a;
    let mut z = (a * x).powf(1.0 / ap1);
    if z.is_infinite() {
        // a x overflowed, but Z does not.
        z = a.powf(1.0 / ap1) * x.powf(1.0 / ap1);
    }
    let mut zp = 1.0;
    let mut res = c[0];
    for (k, ck) in c.iter().enumerate().skip(1) {
        zp /= z;
        res += if k % 2 == 0 { *ck } else { -*ck } * zp;
    }
    const MAX_EXP: f64 = 700.0;
    if !log_wb && ap1 / a * z <= MAX_EXP {
        res * (z.powf(0.5 - b) * (ap1 / a * z).exp())
    } else {
        // Above MAX_EXP, pow and exp can over- or underflow separately.
        res = z.ln() * (0.5 - b) + ap1 / a * z + res.ln();
        if log_wb {
            res
        } else {
            res.exp()
        }
    }
}

/// Below this `ln Φ`, the terms of xsf's series are subnormal or zero.
const LN_TERMS_MIN: f64 = -640.0;

/// The largest position of the largest term for which the few terms of
/// [`wb_large_a`] give `f64` accuracy.
const LARGE_A_PEAK_MAX: f64 = 12.5;

/// How far beyond xsf's threshold in `Z` the asymptotic series is used.
const ASYMPTOTIC_MARGIN: f64 = 3.0;

/// `Φ` or `ln Φ` from the branch of xsf that covers the arguments, `None`
/// where the series is used instead. Arguments: finite, `a > 0`, `x > 0`.
fn wright_bessel_branch(log_wb: bool, a: f64, b: f64, x: f64) -> Option<f64> {
    let value = xsf_branch(log_wb, a, b, x)?;
    if log_wb && (value.is_nan() || value <= LN_TERMS_MIN) {
        return None;
    }
    Some(value)
}

/// `wright_bessel_t` of xsf with the regions narrowed to where the branch is
/// accurate.
fn xsf_branch(log_wb: bool, a: f64, b: f64, x: f64) -> Option<f64> {
    if a >= RGAMMA_ZERO || b >= RGAMMA_ZERO {
        return None;
    }
    const EXP_INF: f64 = 709.782_712_893_384;
    if (a <= 1e-3 && b <= 50.0 && x <= 9.0)
        || (a <= 1e-4 && b <= 70.0 && x <= 100.0)
        || (a <= 1e-5 && b <= 170.0 && (x < EXP_INF || (log_wb && x <= 1e3)))
    {
        // Taylor series in a = 0.
        let order = if a <= 1e-5 {
            if x <= 1.0 {
                2
            } else if x <= 10.0 {
                3
            } else if x <= 100.0 {
                4
            } else {
                5
            }
        } else if a <= 1e-4 {
            if x <= 1e-2 {
                2
            } else if x <= 1.0 {
                3
            } else if x <= 10.0 {
                4
            } else {
                5
            }
        } else if x <= 1e-1 {
            // xsf takes order 2 for x <= 1e-5, where ln Φ (about x) then has a
            // relative error above 2e-11.
            3
        } else if x <= 1.0 {
            4
        } else {
            5
        };
        return Some(wb_small_a(log_wb, a, b, x, order));
    }
    if x <= 2.0 {
        let nstop = if x <= 1.0 { 18 } else { 20 };
        return Some(if log_wb {
            wb_log_series(a, b, x, nstop)
        } else {
            wb_series(a, b, x, 0, nstop)
        });
    }
    if a >= 5.0 {
        // xsf has no bound here; its terms do not suffice for a peak far out.
        if ((x.ln() - a * a.ln()) / (1.0 + a)).exp() > LARGE_A_PEAK_MAX {
            return None;
        }
        let order = if a >= 10.0 {
            if x <= 1e11 {
                6
            } else {
                (x.log10() - 5.0 + b / 10.0).min(30.0) as i32
            }
        } else if x <= 1e4 {
            6
        } else if x <= 1e8 {
            (2.0 * x.log10()) as i32
        } else if x <= 1e10 {
            (4.0 * x.log10() - 16.0) as i32
        } else {
            (6.0 * x.log10() - 36.0).min(100.0) as i32
        };
        return Some(wb_large_a(log_wb, a, b, x, order));
    }
    if (a * x).powf(1.0 / (1.0 + a)) >= ASYMPTOTIC_MARGIN * (14.0 + b * b / (2.0 * (1.0 + a))) {
        return Some(wb_asymptotic(log_wb, a, b, x));
    }
    None
}

/// Where [`direct_series`] stops and gives the sum up.
const DIRECT_MAX_TERMS: u32 = 1500;

/// The exact sum `a + b` as a rounded value and its error.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bv = s - a;
    (s, (a - (s - bv)) + (b - bv))
}

/// `Φ` from the defining series summed from `k = 0`, for arguments at which
/// every term is a normal number. Not part of xsf; it takes the place of the
/// branch of xsf that is not ported. `x^k/k!` is carried in twice the
/// precision and the rounding of `a k + b` is corrected to first order, so the
/// error does not grow with the logarithms of the terms. `None` where a term or
/// the sum leaves the range of `f64`.
fn direct_series(a: f64, b: f64, x: f64) -> Option<f64> {
    // The terms are summed divided by 2^64, so that t x does not overflow below
    // the largest x.
    let scale = 2.0_f64.powi(64);
    let (mut t, mut tl) = (scale.recip(), 0.0_f64);
    let (mut sum, mut low) = (0.0_f64, 0.0_f64);
    let mut previous = 0.0;
    for k in 0..DIRECT_MAX_TERMS {
        let kf = f64::from(k);
        if k > 0 {
            let p = t * x;
            let pl = t.mul_add(x, -p) + tl * x;
            let q = p / kf;
            let ql = ((-q).mul_add(kf, p) + pl) / kf;
            (t, tl) = two_sum(q, ql);
        }
        let ak = a * kf;
        let (y, y_low) = two_sum(ak, b);
        let y_low = y_low + a.mul_add(kf, -ak);
        // Above y = 170, 1/Γ(y) comes close to the subnormal range.
        if !t.is_finite() || y > 170.0 {
            return None;
        }
        let mut g = rgamma(y);
        if y_low != 0.0 {
            g -= g * digamma(y) * y_low;
        }
        let term = t * g;
        let term_low = t.mul_add(g, -term) + tl * g;
        let (s, e) = two_sum(sum, term);
        sum = s;
        low += e + term_low;
        if !sum.is_finite() {
            return None;
        }
        // The terms are log-concave in k: past the largest they only decrease.
        if term < previous && term <= 1e-18 * sum {
            let value = (sum + low) * scale;
            return (value > 1e-280 && value.is_finite()).then_some(value);
        }
        previous = term;
    }
    None
}

/// `Φ` (`log_wb = false`) or `ln Φ` for `f64`, the wrapper `wright_bessel_t`
/// of xsf.
fn wright_bessel_t(log_wb: bool, a: f64, b: f64, x: f64) -> f64 {
    if let Some(v) = non_finite(a, b, x) {
        return v;
    }
    if x == 0.0 {
        // 1/Γ(b).
        return if log_wb {
            -gammaln(b.abs())
        } else {
            rgamma(b.abs())
        };
    }
    if a == 0.0 && b < RGAMMA_ZERO {
        // e^x / Γ(b).
        return match (log_wb, b == 0.0) {
            // 1/Γ(b) = b to f64 accuracy. The Lanczos form of xsf overflows
            // inside for subnormal b.
            (false, false) if b < 1e-17 => {
                if x < 700.0 {
                    b * x.exp()
                } else {
                    (x + b.ln()).exp()
                }
            }
            (false, false) => {
                let v = exp_rgamma(x, b, 1.0);
                // Towards the subnormal range the quotient rounds twice.
                if v < 1e-290 {
                    (x - gammaln(b)).exp()
                } else {
                    v
                }
            }
            (false, true) => 0.0,
            (true, _) => x - gammaln(b.abs()),
        };
    }
    if a > 0.0 {
        if let Some(v) = wright_bessel_branch(log_wb, a, b, x) {
            return v;
        }
        match direct_series(a, b, x) {
            // ln of a sum near one would lose relative accuracy.
            Some(v) if !log_wb => return v,
            Some(v) if !(0.5..=2.0).contains(&v) => return v.ln(),
            _ => {}
        }
        let sum = peak_sum(a, b, x);
        return if log_wb { sum.ln() } else { sum.value() };
    }
    // a = 0 and b beyond the range of xsf.
    if log_wb {
        crate::generic::wright_bessel::log_wright_bessel(a, b, x)
    } else {
        crate::generic::wright_bessel::wright_bessel(a, b, x)
    }
}

/// `Φ(a, b; x)`.
pub(crate) fn wright_bessel(a: f64, b: f64, x: f64) -> f64 {
    wright_bessel_t(false, a, b, x)
}

/// `ln Φ(a, b; x)`.
pub(crate) fn log_wright_bessel(a: f64, b: f64, x: f64) -> f64 {
    wright_bessel_t(true, a, b, x)
}
