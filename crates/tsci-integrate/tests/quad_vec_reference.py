# /// script
# requires-python = ">=3.11"
# dependencies = ["scipy==1.16.3", "mpmath==1.3.0"]
# ///
"""Generate or verify SciPy quad_vec fixtures for the Rust parity tests."""

import argparse
from datetime import date
import json
from pathlib import Path
import platform

import mpmath
import numpy as np
import scipy
from scipy.integrate import quad_vec

REFERENCE = Path(__file__).with_name("data") / "quad_vec.json"


def cases():
    for rule in ("gk21", "gk15", "trapezoid"):
        for norm in ("2", "max"):
            yield rule, norm, "polynomial", lambda x: np.array([x, x*x]), 0, 1, {
                "epsabs": 1e-5, "epsrel": 1e-5,
            }, [0.5, 1 / 3]
    yield "gk15", "2", "semi_infinite", lambda x: np.exp(-x) * np.array([1, x]), 0, np.inf, {}, [1, 1]
    yield "gk15", "max", "double_infinite", lambda x: np.exp(-x*x) * np.array([1, x*x]), -np.inf, np.inf, {}, [np.sqrt(np.pi), np.sqrt(np.pi) / 2]
    yield "gk21", "max", "breakpoint", lambda x: np.array([x, abs(x - 0.2)**0.25]), 0, 1, {"points": [0.2]}, [0.5, (0.2**1.25 + 0.8**1.25) / 1.25]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = []
    for rule, norm, name, f, a, b, options, exact in cases():
        value, error, info = quad_vec(f, a, b, norm=norm, quadrature=rule, full_output=True, **options)
        # Trapezoid's requested absolute tolerance is 1e-5. For GK,
        # allow 2e-9 absolute error against the analytic values.
        np.testing.assert_allclose(value, exact, atol=1e-5 if rule == "trapezoid" else 2e-9, rtol=0)
        rows.append(dict(rule=rule, norm=norm, name=name, value=value.tolist(), error=error,
                         neval=info.neval, status=info.status))
    if args.check:
        expected = json.loads(REFERENCE.read_text())["cases"]
        assert len(rows) == len(expected)
        for row, ref in zip(rows, expected):
            for key in ("rule", "norm", "name", "neval", "status"):
                assert row[key] == ref[key], (key, row, ref)
            np.testing.assert_allclose(row["value"], ref["value"], atol=2e-13, rtol=2e-13)
            np.testing.assert_allclose(row["error"], ref["error"], atol=2e-14, rtol=2e-7)
        print(f"{len(rows)} quad_vec reference cases verified")
    else:
        metadata = dict(date=date.today().isoformat(), python=platform.python_version(),
                        scipy=scipy.__version__, numpy=np.__version__, mpmath=mpmath.__version__)
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE.write_text(json.dumps(dict(metadata=metadata, cases=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
