# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0"]
# ///
"""Print the reference table of `crates/tsci-specials/tests/bessel_findings_3.rs`: `Df64` `yn(n, x)`
(tensor4all/tenferro-sci-rs#12) at the inputs where the third round of tenferro-sci-benchmark
findings (2026-11-29, workstream G) found it above its documented accuracy (2e-29 relative, no
absolute term), with the modulus `M_n(x) = sqrt(J_n(x)^2 + Y_n(x)^2)` (DLMF 10.18.1) that the
accuracy is now stated in.

Rows (`why`): for every order `n` of a dense grid (`n` = 2 to 5000: log-uniform `x` up to 1e300,
uniform `x` next to the transition `x = n`, and the doubles and double-double pairs next to the
zeros of `Y_n`), the point with the largest error in units of `2^-106 M_n` (`grid-M`), of
`2^-106 max(|Y_n|, sqrt(2/(pi x)))` (`grid-L`) and of `2^-106 |Y_n|` (`grid-rel`); for every order
of the campaign (`n` = 0 to 1000), the largest error over its sets R, B and W in units of
`2^-106 max(|Y_n|, sqrt(2/(pi x)))` (`campaign-L-<set>`) and of `2^-106 |Y_n|`
(`campaign-rel-<set>`). The points were selected by an evaluation of the `Df64` `yn` at
`cc2a483` against Arb (not committed); this script only computes their references.

Run from the repository root:

    uv run scripts/gen_bessel_findings_3.py > /tmp/rows.rs

`Y_n` for `n >= 2` is the upward recurrence from Arb's `Y_0`, `Y_1` in ball arithmetic (rigorous;
Arb's own `bessel_y` loses most of its precision at large order), `J_n` is Arb's `bessel_j`; the
precision starts at 320 bits and doubles until both balls are below `2^-120` of `M_n`. The check is
mpmath 1.3.0: `bessely(n, x)` for `n <= 200` and `x <= 1e4`, otherwise the upward recurrence from
mpmath's `Y_0`, `Y_1`, at `400 + log2(x)` bits; the two must agree to `1e-60 M_n`. Arguments are
double-double pairs `(hi, lo)` (`lo != 0`: a `Df64` input only). `Y_n` is printed as a
double-double pair `hi = fl(v)`, `lo = fl(v - hi)`, and `M_n` rounded to `f64`.
"""

from __future__ import annotations

import datetime
import math
import platform
import struct

import flint
import mpmath as mp
from flint import arb, ctx


def arb_values(n: int, hi: float, lo: float):
    p = 320
    while True:
        ctx.prec = p
        x = arb(hi) + arb(lo)
        m = abs(n)
        a, b = x.bessel_y(0), x.bessel_y(1)
        if m == 0:
            y = a
        else:
            for j in range(1, m):
                a, b = b, 2 * j / x * b - a
            y = b
        if n < 0 and m % 2:
            y = -y
        jn = x.bessel_j(m)
        mod = (jn * jn + y * y).sqrt()
        tol = abs(mod.mid()) * arb(2) ** -120
        if y.is_finite() and jn.is_finite() and y.rad() < tol and jn.rad() < tol:
            return y, mod
        p *= 2
        assert p <= 64000, (n, hi, lo)


def mpmath_value(n: int, hi: float, lo: float):
    mp.mp.prec = 400 + max(0, math.frexp(abs(hi))[1])
    x = mp.mpf(hi) + mp.mpf(lo)
    m = abs(n)
    if m <= 200 and x <= 1e4:
        v = mp.bessely(m, x)
    else:
        a, b = mp.bessely(0, x), mp.bessely(1, x)
        if m == 0:
            v = a
        else:
            for j in range(1, m):
                a, b = b, 2 * j / x * b - a
            v = b
    return -v if n < 0 and m % 2 else v


def dd(v) -> tuple[str, str]:
    mp.mp.prec = 600
    m = mp.mpf(v.mid().str(200, radius=False))
    hi = float(m)
    lo = float(m - mp.mpf(hi))
    return (repr(hi), repr(lo))


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


# (n, x hi, x lo, why)
POINTS = [
    (2, float.fromhex("0x1.1b65f7506b4e0p+5"), float.fromhex("0x1.a9ab1887d445ap-49"), "grid-M"),
    (2, float.fromhex("0x1.389fe86598424p+4"), float.fromhex("0x1.1a719d7aa116ap-50"), "grid-rel"),
    (3, float.fromhex("0x1.e7cab59c7187ep+4"), float.fromhex("0x1.ddbc9e938ec3ap-50"), "grid-M"),
    (3, float.fromhex("0x1.4ff4e0dbc092cp+4"), float.fromhex("0x1.d65cb3f154290p-51"), "grid-rel"),
    (5, float.fromhex("0x1.24998b2cd2d00p+5"), float.fromhex("0x1.f11b39e5d9504p-49"), "grid-M"),
    (5, float.fromhex("0x1.c114ec58a20ebp+3"), float.fromhex("0x1.dd6573d3fa5a0p-51"), "grid-rel"),
    (10, float.fromhex("0x1.e8e15ca9bf5aep+4"), float.fromhex("0x1.8d920d983bd32p-50"), "grid-M"),
    (10, float.fromhex("0x1.84202cfe4067cp+3"), float.fromhex("0x1.7b1c5fa1c0384p-51"), "grid-rel"),
    (20, float.fromhex("0x1.f6a6e0f07e328p+4"), float.fromhex("0x1.ba19ca88c9bb6p-50"), "grid-M"),
    (20, float.fromhex("0x1.bc9d788bb477dp+4"), float.fromhex("0x1.a294d906ba450p-50"), "grid-rel"),
    (31, float.fromhex("0x1.0d3447b235ea8p-20"), float.fromhex("0x1.da2ca084db726p-74"), "grid-M"),
    (31, float.fromhex("0x1.8535671faa5efp+5"), float.fromhex("0x1.046be8718a658p-49"), "grid-rel"),
    (32, float.fromhex("0x1.2ed6b80ec5befp-4"), float.fromhex("-0x1.9229b98c9b9e4p-58"), "grid-M"),
    (32, float.fromhex("0x1.1851c820d3bacp+5"), float.fromhex("0x1.d0c4f81a7a986p-49"), "grid-rel"),
    (50, float.fromhex("0x1.5767b9f088f83p+4"), float.fromhex("0x1.c7f99290a266ep-50"), "grid-M"),
    (50, float.fromhex("0x1.0544c0a641cb5p+6"), float.fromhex("0x1.2e01747d938c0p-48"), "grid-rel"),
    (51, float.fromhex("0x1.293c74ceb5f44p+4"), float.fromhex("0x1.e4e1bcb1a47fap-50"), "grid-M"),
    (51, float.fromhex("0x1.aceca26f0f42dp+5"), float.fromhex("0x1.9af8469a75d22p-49"), "grid-L"),
    (51, float.fromhex("0x1.e960adf895afap+5"), float.fromhex("0x1.1ee6f9ed0a880p-55"), "grid-rel"),
    (100, float.fromhex("0x1.ff0abc7b7abd6p-2"), float.fromhex("-0x1.3da0a0b6873a2p-56"), "grid-M"),
    (100, float.fromhex("0x1.a12a2cbbfd9dap+6"), float.fromhex("0x1.63a25210bed9ep-48"), "grid-L"),
    (100, float.fromhex("0x1.84b49f8f67309p+7"), float.fromhex("0x0.0p+0"), "grid-rel"),
    (200, float.fromhex("0x1.f1bc00f3d8227p+5"), float.fromhex("-0x1.f42774eb042eap-49"), "grid-M"),
    (200, float.fromhex("0x1.9afc255b4dc88p+7"), float.fromhex("-0x1.af18e11a9e5bep-47"), "grid-L"),
    (200, float.fromhex("0x1.af0ea8a94242ap+7"), float.fromhex("0x1.60db3c5ecf6a0p-51"), "grid-rel"),
    (500, float.fromhex("0x1.fbe6761e2d653p+6"), float.fromhex("-0x1.d479a3a947b8cp-48"), "grid-M"),
    (500, float.fromhex("0x1.fa9d610011bf6p+8"), float.fromhex("0x1.f1cef7bb11b74p-46"), "grid-L"),
    (500, float.fromhex("0x1.436faf7475504p+9"), float.fromhex("-0x1.464ea5eba6700p-49"), "grid-rel"),
    (1000, float.fromhex("0x1.d92f3ceaaed49p+8"), float.fromhex("-0x1.82318db3d6c1ep-46"), "grid-M"),
    (1000, float.fromhex("0x1.f88442c8c3f75p+9"), float.fromhex("0x0.0p+0"), "grid-L"),
    (1000, float.fromhex("0x1.f8abc0980681ep+9"), float.fromhex("0x1.3b2ebd082e154p-45"), "grid-rel"),
    (2000, float.fromhex("0x1.ffc0cde0d4398p+10"), float.fromhex("-0x1.d89fc16c7dcd8p-44"), "grid-M"),
    (2000, float.fromhex("0x1.f6fe5432822e1p+10"), float.fromhex("0x1.d6f77e878d33cp-44"), "grid-L"),
    (2000, float.fromhex("0x1.1fe936df37b6dp+11"), float.fromhex("0x1.afe067c82c2b0p-43"), "grid-rel"),
    (5000, float.fromhex("0x1.3dc288ee241f5p+12"), float.fromhex("0x1.e29ae16842d22p-42"), "grid-M"),
    (5000, float.fromhex("0x1.39898fa70062ap+12"), float.fromhex("0x1.f1079dfdd33b0p-42"), "grid-L"),
    (5000, float.fromhex("0x1.4dfc154bf4e25p+12"), float.fromhex("0x1.99273f025225ap-42"), "grid-rel"),
    (0, float.fromhex("0x1.020b8ca3ba794p+5"), float.fromhex("0x1.f4b2c205d46e2p-49"), "campaign-L-R"),
    (0, float.fromhex("0x1.f45416bea7443p+99"), float.fromhex("0x1.c8102d3df580ep+45"), "campaign-rel-R"),
    (1, float.fromhex("0x1.3d46905f1e760p+5"), float.fromhex("0x1.f785f584d7a0ep-49"), "campaign-L-R"),
    (1, float.fromhex("0x1.3a746b02bffb2p+903"), float.fromhex("-0x1.373e6087e1838p+849"), "campaign-rel-R"),
    (2, float.fromhex("0x1.304cd163ac18ap+5"), float.fromhex("0x1.7a31da19f9f3dp-49"), "campaign-L-R"),
    (2, float.fromhex("0x1.c7d5817195957p+303"), float.fromhex("0x1.986405814a60cp+247"), "campaign-rel-R"),
    (3, float.fromhex("0x1.264dc2b133aafp+5"), float.fromhex("0x1.703a3fd4107d7p-49"), "campaign-L-R"),
    (3, float.fromhex("0x1.5f6cab36c8069p+821"), float.fromhex("-0x1.838cf9b3503bfp+767"), "campaign-rel-W"),
    (5, float.fromhex("0x1.25546740ce0e0p+5"), float.fromhex("0x1.b84293429a6fap-49"), "campaign-L-R"),
    (5, float.fromhex("0x1.480c08ad7c7cfp+297"), float.fromhex("0x1.973bcf7d92f00p+238"), "campaign-rel-R"),
    (10, float.fromhex("0x1.12aac49cc280ap+5"), float.fromhex("-0x1.c561dc05af5dap-49"), "campaign-L-R"),
    (10, float.fromhex("0x1.222a9b3cf2a06p+76"), float.fromhex("-0x1.38cdb63340d56p+21"), "campaign-rel-W"),
    (20, float.fromhex("0x1.04df0f32908edp+5"), float.fromhex("-0x1.ecfa5b8e08827p-49"), "campaign-L-R"),
    (20, float.fromhex("0x1.e736a1da154b1p+72"), float.fromhex("-0x1.d4f21d6b09a44p+16"), "campaign-rel-W"),
    (31, float.fromhex("0x1.1eda079b7ccfcp+2"), float.fromhex("0x1.f8f1072c1ebbbp-52"), "campaign-L-R"),
    (31, float.fromhex("0x1.4ace4184b099bp+79"), float.fromhex("0x1.08adf87cfb907p+25"), "campaign-rel-W"),
    (32, float.fromhex("0x1.e346e2b095346p-7"), float.fromhex("-0x1.f3b08f5a0fc49p-61"), "campaign-L-R"),
    (32, float.fromhex("0x1.d8a57fe73bd4ep+192"), float.fromhex("-0x1.48d8384b70a10p+138"), "campaign-rel-R"),
    (50, float.fromhex("0x1.da190a9e0d0e3p-16"), float.fromhex("0x1.a7d23f99088e6p-70"), "campaign-L-R"),
    (50, float.fromhex("0x1.cdc33abbbab6cp+72"), float.fromhex("0x1.891f658f5a256p+17"), "campaign-rel-W"),
    (51, float.fromhex("0x1.b0118b4231628p+5"), float.fromhex("0x1.bc2e53104922bp-49"), "campaign-L-W"),
    (51, float.fromhex("0x1.504ac51dc151ep+301"), float.fromhex("-0x1.121434ac2d8abp+247"), "campaign-rel-R"),
    (100, float.fromhex("0x1.1c3bc012a7b23p+3"), float.fromhex("-0x1.eb6dfa2950f9cp-51"), "campaign-L-R"),
    (100, float.fromhex("0x1.abb053e3502e4p+282"), float.fromhex("-0x1.7773354a93ea2p+228"), "campaign-rel-R"),
    (200, float.fromhex("0x1.9818164cd55fep+7"), float.fromhex("-0x1.e85a804f5d13cp-47"), "campaign-L-R"),
    (200, float.fromhex("0x1.32205d18fa717p+278"), float.fromhex("-0x1.5207626bf4567p+224"), "campaign-rel-R"),
    (500, float.fromhex("0x1.fb48dab7f63f5p+8"), float.fromhex("0x1.e4efdf4b3f27cp-48"), "campaign-L-W"),
    (500, float.fromhex("0x1.6961b0b063d31p+819"), float.fromhex("0x1.2261479966940p+761"), "campaign-rel-W"),
    (1000, float.fromhex("0x1.f7b108ac1ee73p+9"), float.fromhex("-0x1.282c2a4ccb6d2p-45"), "campaign-L-R"),
    (1000, float.fromhex("0x1.60bbc1233d932p+230"), float.fromhex("0x1.852b5d7db5535p+176"), "campaign-rel-R"),
]


def main() -> None:
    print(
        f"    // Generated by scripts/gen_bessel_findings_3.py on {datetime.date.today()}: "
        f"python-flint {flint.__version__} (FLINT {flint.__FLINT_VERSION__}), "
        f"mpmath {mp.__version__}, Python {platform.python_version()}."
    )
    for n, hi, lo, why in POINTS:
        assert hi + lo == hi, (hi, lo)  # a normalized pair
        v, mod = arb_values(n, hi, lo)
        w = mpmath_value(n, hi, lo)
        mp.mp.prec = 600
        m = mp.mpf(v.mid().str(200, radius=False))
        mm = mp.mpf(mod.mid().str(60, radius=False))
        assert abs(m - w) <= mm * mp.mpf(10) ** -60, (n, hi, lo, m, w)
        rh, rl = dd(v)
        print(
            f'    ({n}, f64::from_bits({hex(bits(hi))}), f64::from_bits({hex(bits(lo))}), '
            f'({rh}, {rl}), {float(mm)!r}, "{why}"), // x = {hi!r} + {lo!r}'
        )


if __name__ == "__main__":
    main()
