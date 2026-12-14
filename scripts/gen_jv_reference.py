# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "scipy==1.16.3", "pyarrow==22.0.0", "python-flint==0.9.0"]
# ///
"""Real-order Jv: original xsref inputs plus independent mathematical references.

Source inputs: scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d,
scipy_special_tests/cyl_bessel_j (BSD-3-Clause-xsref).
Use --import /path/to/xsref once; --check regenerates references without writing.
"""
import argparse, csv, datetime, math, platform, random, struct, subprocess
from pathlib import Path
import mpmath as mp
from mpmath.libmp.libhyper import NoConvergence
import scipy
from scipy.special import jv as sc_jv

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
mp.mp.prec = 256


def dd(v):
    h = float(v)
    return h, float(v - h) if h and math.isfinite(h) else 0.0


def import_inputs(root):
    import pyarrow.parquet as pq

    assert (
        subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip()
        == "c5fde949accb98bcad515b19af1cd64bed8cb19d"
    )
    p = Path(root) / "src/xsref/tables/scipy_special_tests/cyl_bessel_j"
    arrays = [
        pq.read_table(p / f"{n}_d_d-d{s}.parquet").to_pylist()
        for n, s in [
            ("In", ""),
            ("Out", ""),
            ("Err", "_gcc-linux-x86_64"),
            ("Err", "_clang-darwin-aarch64"),
        ]
    ]
    assert len({len(a) for a in arrays}) == 1
    assert len(arrays[0]) == 3416
    rows = [
        "# scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d; BSD-3-Clause-xsref\n",
        "# row,v,x,desired,fallback,tol_gcc,tol_darwin\n",
    ]
    for i, (a, o, g, d) in enumerate(zip(*arrays)):
        rows.append(
            f"{i},{a['in0']!r},{a['in1']!r},{o['out0']!r},{int(o['fallback'])},{g['err0']!r},{d['err0']!r}\n"
        )
    (DATA / "jv_xsref_inputs.csv").write_text("".join(rows))
    print("Imported", len(arrays[0]), "rows", flush=True)


def coeffs(bits):
    with mp.workprec(bits):
        log = [mp.mpf(0), mp.euler] + [
            (-1) ** (n + 1) * mp.zeta(n) / n for n in range(2, 81)
        ]
        out = [mp.mpf(1)]
        for n in range(1, 81):
            out.append(mp.fsum(k * log[k] * out[n - k] for k in range(1, n + 1)) / n)
        return out


def pair(x):
    return x if isinstance(x, tuple) else (float(x), 0.0)


def exact(x):
    return mp.mpf(pair(x)[0]) + mp.mpf(pair(x)[1])


def certified_arb(v, x):
    import flint

    def exact_arb(z):
        sign, mantissa, exponent, _ = z._mpf_
        a = flint.arb(mantissa) * flint.arb(2) ** exponent
        return -a if sign else a

    for bits in (2048, 8192, 32768, 65536, 262144, 524288, 1048576):
        with flint.ctx.workprec(bits):
            value = exact_arb(x).bessel_j(exact_arb(v))
            if value.is_finite() and value.rel_accuracy_bits() > 220:
                return mp.mpf(value.mid().str(220, radius=False))
    raise RuntimeError(("Arb failed to certify Jv", v, x))


def oracle(v, x):
    if mp.isnan(v) or mp.isnan(x) or mp.isinf(x):
        return mp.nan
    if mp.isinf(v):
        return mp.mpf(0)
    if x < 0 and v != mp.floor(v):
        return mp.nan
    if x == 0 and v < 0 and v != mp.floor(v):
        return mp.inf if mp.sinpi(-v) > 0 else -mp.inf
    if v > mp.mpf("1e50") and x > v / 2:
        # Leading DLMF 10.19.8 / 10.19.6. For these deliberately huge
        # orders, omitted relative corrections are <1e-60, well below
        # the 150-bit reference check and either public accuracy budget.
        c = mp.root(v, 3)
        if abs(x - v) < 10 * c:
            return mp.root(2, 3) * mp.airyai(-mp.root(2, 3) * (x - v) / c) / c
        if x >= 1.5 * v:
            w = mp.sqrt(x * x - v * v)
            phase = w - v * mp.acos(v / x) - mp.pi / 4
            other = w - v * mp.atan(w / v) - mp.pi / 4
            assert abs(phase - other) < mp.mpf(2) ** (-mp.mp.prec + 16) * x
            return mp.sqrt(2 / (mp.pi * w)) * mp.cos(phase)
    if v >= 8192 and x > 1000 and x > v / 10:
        return certified_arb(v, x)
    try:
        return mp.besselj(v, x)
    except NoConvergence:
        return certified_arb(v, x)


def cases():
    args = []
    for r in csv.reader(
        l
        for l in (DATA / "jv_xsref_inputs.csv").read_text().splitlines()
        if not l.startswith("#")
    ):
        args.append((float(r[1]), float(r[2])))
    args += [
        (v, x)
        for v in (
            0.0,
            0.1,
            0.5,
            1.0,
            1.5,
            2.25,
            10.0,
            30.5,
            100.25,
            -0.1,
            -0.5,
            -1.0,
            -1.25,
            -30.5,
        )
        for x in (math.ulp(0.0), 1e-300, 0.1, 1.0, 2.0, 8.0, 64.0, 100.0, 1e10)
    ]
    args += [
        ((v, sign * 1e-30), (x, sign * 1e-30))
        for v in (0.5, 1.0, 10.0, -0.5, -1.0, -10.0)
        for x in (2.0, 8.0, 64.0)
        for sign in (-1, 1)
    ]
    for v in (1000.25, 16383.5, 16384.0, 16384.5, 1e5 + 0.25):
        args += [
            (v, v + offset * v ** (1 / 3)) for offset in (-30.0, -1.0, 0.0, 1.0, 30.0)
        ]
    for v in (0.0, 1.0, -0.5, -1.5, math.inf, -math.inf, math.nan):
        args += [(v, x) for x in (-math.inf, -1.0, -0.0, 0.0, math.inf, math.nan)]
    # Every numerical dispatch surface: binary64 neighbors and sparse low
    # words crossing the same predicates without changing the high word.
    for v, x in (
        (0.5, 2.0),
        (0.5, 32.0),
        (0.5, 64.0),
        (10.25, 26.25),
        (16384.0, 16384.0),
    ):
        args += [(v, math.nextafter(x, d)) for d in (-math.inf, math.inf)] + [(v, x)]
        args += [(v, (x, s * 1e-30)) for s in (-1, 1)]
    args += [((16384.0, s * 1e-28), 16384.0) for s in (-1, 1)]
    args += [((v, s * 1e-30), 1e-20) for v in (-1.0, -10.0) for s in (-1, 1)]
    args += [
        (-123.57388919180612, 0.028605192190944706),
        (-124.68311766689978, 0.032989216721374115),
        (-1611.5, 200.0),
        (-10.001, 1e-30),
        (2.0**31, -1.0),
    ]
    for v in (1e100, 1e300):
        args += [(v, v), (v, (v, v ** (1 / 3))), (v, 2 * v), (v, (2 * v, 1.0))]
    with mp.workprec(256):
        nu = mp.mpf(16384)

        def airy_arg(x):
            if x < nu:
                z = mp.sqrt(1 - (x / nu) ** 2)
                return (mp.mpf("1.5") * nu * (mp.atanh(z) - z)) ** (mp.mpf(2) / 3)
            b = mp.acos(nu / x)
            return -((mp.mpf("1.5") * nu * (mp.tan(b) - b)) ** (mp.mpf(2) / 3))

        for target in (-30, 30):
            root = mp.findroot(
                lambda x: airy_arg(x) - target, nu - target * mp.root(nu / 2, 3)
            )
            h, l = dd(root)
            args += [
                (float(nu), math.nextafter(h, d)) for d in (-math.inf, math.inf)
            ] + [(float(nu), h)]
            args += [(float(nu), (h, l + s * 1e-27)) for s in (-1, 1)]
    args += [(v, 3.5) for v in (190.5, -190.5, 194.5, -194.5, 200.5, -200.5)]
    rng = random.Random(1304)
    for _ in range(8):
        v = rng.uniform(-20, 20)
        x = 10 ** rng.uniform(-1, 3)
        args.append(((v, math.ldexp(v, -70)), (x, -math.ldexp(x, -70))))
    fingerprint = 0xCBF29CE484222325
    for arg in args:
        for w in [w for a in arg for w in pair(a)]:
            for b in struct.pack("<d", w):
                fingerprint = ((fingerprint ^ b) * 0x100000001B3) & ((1 << 64) - 1)
    assert len(args) == 3713
    assert fingerprint == 0x47DC7043C5FC06C0, hex(fingerprint)
    return args


def stable(arg):
    extra = max(
        [0]
        + [
            int(abs(math.log2(abs(w))))
            for x in arg
            for w in pair(x)
            if w and math.isfinite(w)
        ]
    )
    exps = [
        math.frexp(abs(w))[1] for x in arg for w in pair(x) if w and math.isfinite(w)
    ]
    if exps:
        extra = max(extra, max(exps) - min(exps))
    values = []
    envelopes = []
    for bits in (256 + extra, 640 + extra):
        with mp.workprec(bits):
            v, x = map(exact, arg)
            value = oracle(v, x)
            values.append(value)
            if mp.isfinite(value) and x != 0:
                av = abs(v)
                ax = abs(x)
                if v < 0 and v != mp.floor(v):
                    env = abs(mp.cospi(av) * mp.besselj(av, ax)) + abs(
                        mp.sinpi(av) * mp.bessely(av, ax)
                    )
                else:
                    env = abs(value)
                if ax >= av:
                    env = max(
                        env,
                        (
                            (1 + av) ** (-mp.mpf(1) / 3)
                            if abs(ax - av) < 32 * (1 + av) ** (mp.mpf(1) / 3)
                            else 1 / mp.sqrt(ax)
                        ),
                    )
                envelopes.append(env)
            else:
                envelopes.append(abs(value))
    a, b = values
    assert (
        (mp.isnan(a) and mp.isnan(b))
        or a == b
        or (
            mp.isfinite(a)
            and mp.isfinite(b)
            and abs(a - b)
            <= max(abs(b), envelopes[-1], mp.mpf("1e-340")) * mp.mpf(2) ** -150
        )
    ), (arg, a, b)
    h, l = dd(b)
    # mpmath loses signed zeros; derive these from parity and the positive
    # first-lobe solution rather than copying AMOS underflow artifacts.
    if h == 0:
        v, x = map(exact, arg)
        if mp.isfinite(v) and v == mp.floor(v) and (x == 0 or abs(v) > abs(x)):
            odd = int(abs(v)) % 2 == 1
            h = math.copysign(0.0, -1 if odd and ((v < 0) != (x < 0)) else 1)
        elif x == 0 and v > 0:
            h = 0.0
    return h, l, float(envelopes[-1])


def generate():
    a, b = coeffs(256), coeffs(640)
    assert all(abs(x - y) < mp.mpf(2) ** -180 for x, y in zip(a, b))
    table = (
        "//! Reciprocal Gamma(1+z) Taylor coefficients; DLMF 5.7.3.\n//! scripts/gen_jv_reference.py, mpmath 1.4.1; independent 256/640-bit checks.\n#[rustfmt::skip]\npub(super) const RGAMMA: [(f64,f64);81] = [\n"
        + "".join(f"    {dd(x)!r},\n" for x in b)
        + "];\n"
    )
    rows = [
        f"# generated {datetime.date.today()}; scripts/gen_jv_reference.py\n# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; 256/640 bits plus guards\n# v_hi,v_lo,x_hi,x_lo,reference_hi,reference_lo,envelope,scipy\n"
    ]
    args = cases()
    for i, arg in enumerate(args):
        if i % 100 == 0:
            print("Jv", i, "/", len(args), arg, flush=True)
        h, l, e = stable(arg)
        parity = (
            repr(float(sc_jv(pair(arg[0])[0], pair(arg[1])[0])))
            if all(pair(a)[1] == 0 for a in arg)
            else ""
        )
        rows.append(
            ",".join(
                [
                    *(repr(w) for x in arg for w in pair(x)),
                    repr(h),
                    repr(l),
                    repr(e),
                    parity,
                ]
            )
            + "\n"
        )
    return {
        DATA.parent.parent / "src/generic/bessel_jv/tables.rs": table,
        DATA / "jv.csv": "".join(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--import", dest="import_path")
    p.add_argument("--check", action="store_true")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        with mp.workprec(640):
            for v, x in [
                (mp.mpf(".5"), mp.mpf(1)),
                (mp.mpf("100.25"), mp.mpf("100.3")),
                (mp.mpf("-10.001"), mp.mpf("1e-30")),
            ]:
                direct = mp.besselj(v, x)
                ball = certified_arb(v, x)
                assert abs(direct - ball) < abs(direct) * mp.mpf(2) ** -180
            assert (
                abs(mp.besselj(mp.mpf(".5"), 1) - mp.sqrt(2 / mp.pi) * mp.sin(1))
                < mp.mpf(2) ** -600
            )
            assert oracle(mp.mpf("-1.5"), mp.mpf(0)) == -mp.inf
        cases()
        print(
            "oracle selftest: Arb, half-order identity, pole signs, input manifest passed"
        )
        raise SystemExit(0)
    if a.import_path:
        import_inputs(a.import_path)
    for path, text in generate().items():
        if a.check:
            old = path.read_text().splitlines()
            new = text.splitlines()
            assert len(old) == len(new)
            for i, (u, v) in enumerate(zip(old, new)):
                if u.startswith("# generated"):
                    continue
                if u.startswith("# mpmath"):
                    assert u.split(", python")[0] == v.split(", python")[0]
                    continue
                if u == v:
                    continue
                x, y = u.split(","), v.split(",")
                # The final column is SciPy parity data. SciPy can differ
                # across Linux/macOS builds (including at huge orders); it is
                # not the mathematical oracle. Check inputs and mpmath values
                # here, while the Rust tests separately validate the frozen
                # parity samples against their mathematical references.
                assert x[:-1] == y[:-1], (path, i)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
