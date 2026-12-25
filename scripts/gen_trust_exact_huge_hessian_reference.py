# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Optimal model values of trust-region subproblems with a huge Hessian.

Run from the repository root:

    uv run scripts/gen_trust_exact_huge_hessian_reference.py
    uv run scripts/gen_trust_exact_huge_hessian_reference.py --check

Each problem is `min g.p + p.H.p/2` subject to `|p| <= radius`, with finite
binary64 entries and `norm(H, inf) > 2**960`: the row sums of some overflow,
those of the others are finite. The minimizer is computed with mpmath from the
eigenvalues of H (More & Sorensen, 1983): the Newton point if H is positive
definite and it lies inside the radius, else the solution of
`(H + lambda I) p = -g` with lambda by bisection on `|p(lambda)| = radius`, at
60 and at 120 digits, which must agree. SciPy is not used: it overflows here, or shares the intermediates that do.
Model values are stored divided by 2**600, since some are above f64::MAX.

The output is crates/tsci-optimize/tests/data/trust_exact/huge_hessian.csv.
"""

import platform
import sys
from pathlib import Path

from mpmath import eigsy, matrix, mp, mpf, sqrt

OUTPUT = Path("crates/tsci-optimize/tests/data/trust_exact/huge_hessian.csv")

# (name, n, radius, H in column-major order, g); H is symmetric.
PROBLEMS = [
    (
        "negative_definite_n3",
        3,
        "6.35617878384563e-05",
        "-8.948694727348892e+307 -9.0521250915657e+307 -9.836492657592429e+307 -9.0521250915657e+307 -3.47404073782313e+307 -8.930402430490772e+307 -9.836492657592429e+307 -8.930402430490772e+307 -8.085947574177561e+307",
        "-4.574109514038343e+301 3.0744599812682048e+301 4.613009606653202e+301",
    ),
    (
        "negative_definite_n4",
        4,
        "0.0002323967510409358",
        "-5.924710344397223e+307 3.594662093700488e+307 9.0924459217949e+307 3.197416767136844e+307 3.594662093700488e+307 -9.355148865151013e+307 1.7051114766803164e+307 -6.330936978398103e+307 9.0924459217949e+307 1.7051114766803164e+307 -8.861506392509735e+307 -1.1298729623446914e+308 3.197416767136844e+307 -6.330936978398103e+307 -1.1298729623446914e+308 -8.078079267501087e+307",
        "2.473191947260815e+296 -5.069386248850606e+295 -1.7539693346744314e+296 -4.403631032666201e+294",
    ),
    (
        "indefinite_n5",
        5,
        "0.0007033215190897016",
        "6.621564873768461e+307 -3.9173295457896744e+307 -4.0370625659065176e+307 -2.8915666694653465e+307 -1.6839987066552864e+307 -3.9173295457896744e+307 2.442605667059331e+307 -4.975337679796331e+307 -2.1850067915303657e+307 -1.7870595244603398e+307 -4.0370625659065176e+307 -4.975337679796331e+307 4.628294271507242e+307 -2.662474697678996e+307 -2.2947761774737216e+307 -2.8915666694653465e+307 -2.1850067915303657e+307 -2.662474697678996e+307 4.2071567208185135e+307 4.4091611077922424e+307 -1.6839987066552864e+307 -1.7870595244603398e+307 -2.2947761774737216e+307 4.4091611077922424e+307 5.569747109195218e+307",
        "-5.160548564571537e+295 -1.0895116596685456e+296 -1.8000182495091457e+296 4.295524681289189e+295 1.1191821274766715e+296",
    ),
    (
        "finite_rows_error_n2",
        2,
        "4.999090105110107e-1",
        "0e0 1.902410328996669e306 1.902410328996669e306 0e0",
        "3.1814314179494235e297 -4.832873035818163e298",
    ),
    (
        "finite_rows_error_n3",
        3,
        "4.6714656161742585e-2",
        "0e0 0e0 0e0 0e0 0e0 -2.9783578502465717e306 0e0 -2.9783578502465717e306 0e0",
        "-2.859118688931145e298 -1.4771905263670944e297 -1.4433028616546866e298",
    ),
    (
        "finite_rows_error_smallest_norm",
        3,
        "1.0677839516586339e1",
        "3.1155667922548224e293 3.1155667922548224e293 0e0 3.1155667922548224e293 3.1155667922548224e293 1.0385222640849407e293 0e0 1.0385222640849407e293 2.0770445281698815e293",
        "2.815978528015774e289 -7.127050385785994e289 -4.736173152837899e289",
    ),
    (
        "finite_rows_no_decrease_radius_749",
        4,
        "7.49101298136535e2",
        "1.3370253524438352e307 0e0 1.9864734391058815e307 0e0 0e0 1.9864734391058815e307 0e0 0e0 1.9864734391058815e307 0e0 3.972946878211763e307 0e0 0e0 0e0 0e0 0e0",
        "-3.85509417380142e301 2.018837966658119e300 5.811984515570178e301 -2.631626877656235e301",
    ),
    (
        "finite_rows_no_decrease_radius_413",
        4,
        "4.12962485529414e2",
        "-1.3643850223513602e305 -2.089478086266579e305 -1.0384080419259746e306 0e0 -2.089478086266579e305 -6.922720279506497e305 6.922720279506497e305 -3.4613601397532485e305 -1.0384080419259746e306 6.922720279506497e305 -1.0384080419259746e306 -1.8680639251141907e305 0e0 -3.4613601397532485e305 -1.8680639251141907e305 6.922720279506497e305",
        "-3.6063950824806225e304 3.3913393763568818e305 -6.505201829777046e305 9.463171641594044e303",
    ),
]


def optimum(n, radius, h, g, digits):
    with mp.workdps(digits):
        # float() first: the problem is the one of the rounded binary64 numbers.
        r = mpf(float(radius))
        entries = [mpf(float(t)) for t in h.split()]
        hess = matrix([[entries[i + j * n] for j in range(n)] for i in range(n)])
        grad = matrix([mpf(float(t)) for t in g.split()])
        assert max(sum(abs(hess[i, j]) for j in range(n)) for i in range(n)) > mpf(2) ** 960
        values, vectors = eigsy(hess)
        smallest = min(values)
        c = vectors.T * grad

        def norm(lam):
            return sqrt(sum((c[i] / (values[i] + lam)) ** 2 for i in range(n)))

        if smallest > 0 and norm(0) <= r:
            p = -(vectors * matrix([c[i] / values[i] for i in range(n)]))
        else:
            lower = max(-smallest, mpf(0)) + max(abs(e) for e in values) * mpf(10) ** -(digits - 15)
            assert norm(lower) > r, "hard case: not handled"
            upper = lower + sqrt(sum(x * x for x in c)) / r
            for _ in range(4 * digits):
                middle = (lower + upper) / 2
                if norm(middle) > r:
                    lower = middle
                else:
                    upper = middle
            p = -(vectors * matrix([c[i] / (values[i] + upper) for i in range(n)]))
            assert abs(sqrt(sum(x * x for x in p)) / r - 1) < mpf(10) ** -30
        return ((grad.T * p)[0] + (p.T * hess * p)[0] / 2) / mpf(2) ** 600


def rows():
    out = []
    for name, n, radius, h, g in PROBLEMS:
        low, high = optimum(n, radius, h, g, 60), optimum(n, radius, h, g, 120)
        with mp.workdps(120):
            assert abs(low / high - 1) < mpf(10) ** -30, name
        out.append(f"{name},{n},{radius},{float(high)!r},{h},{g}")
    return out


def main():
    data = rows()
    if "--check" in sys.argv[1:]:
        committed = [line for line in OUTPUT.read_text().splitlines() if not line.startswith("#")][1:]
        if committed != data:
            sys.exit(f"FAIL: {OUTPUT} differs from the generated rows")
        print(f"OK: {len(data)} rows match")
        return
    header = [
        f"# Generated by scripts/gen_trust_exact_huge_hessian_reference.py on {__import__('datetime').date.today()};",
        f"# mpmath 1.3.0 at 60 and 120 digits, Python {platform.python_version()}.",
        "name,n,radius,optimal_model_value_over_2_600,h,g",
    ]
    OUTPUT.write_text("\n".join(header + data) + "\n")
    print(f"wrote {len(data)} rows")


if __name__ == "__main__":
    main()
