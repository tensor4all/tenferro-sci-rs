# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Generate and check the f64 convenience-function references.

SciPy 1.16.3 is the parity oracle. mpmath 1.3.0 is evaluated with
scripts/reference_data.py's 256/640-bit (and, if needed, higher) agreement
check for mathematical references. Exact integer rows use Python's exact
integer arithmetic. Rust-specific overflow and error behavior is asserted in
tests/convenience.rs.
"""

# Semantic references: SciPy v1.16.3, b9105ccc2237f57acb1060202cd77f6dd264fb34,
# special/_logsumexp.py, special/_basic.py, special/_comb.pyx,
# special/_convex_analysis.pxd and special/boost_special_functions.h.
# powm1's implementation reference is Boost.Math (Boost Software License 1.0).

from __future__ import annotations

import argparse
import datetime
import math
import platform
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
import scipy
from scipy import special as sc

import reference_data


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "crates/tsci-specials/tests/data/convenience.csv"
GENERATOR = "scripts/gen_specials_convenience_reference.py"
COLUMNS = (
    "id",
    "function",
    "args",
    "weights",
    "option",
    "kind",
    "scipy",
    "mpmath",
    "math_rtol",
    "math_atol",
    "scipy_rtol",
    "scipy_atol",
    "rust_status",
)


# Tolerances are fixed before the Rust implementation is exercised. The broad
# f64 tolerances accommodate the platform libm used by SciPy and Rust; special
# values and exact integer outputs are compared by classification or equality.
TOLERANCES = {
    "logsumexp": (5e-15, 2e-15),
    "softmax": (5e-15, 2e-15),
    "log_softmax": (5e-15, 2e-15),
    "softplus": (3e-15, 2e-16),
    "comb": (8e-14, 2e-14),
    "comb_exact": (0.0, 0.0),
    "perm": (8e-14, 2e-14),
    "perm_exact": (0.0, 0.0),
    "factorial": (8e-15, 2e-15),
    "factorial_exact": (0.0, 0.0),
    "factorial2": (2e-14, 2e-14),
    "factorial2_exact": (0.0, 0.0),
    "factorialk": (2e-14, 2e-14),
    "factorialk_exact": (0.0, 0.0),
    "entr": (5e-15, 2e-15),
    "rel_entr": (8e-15, 2e-15),
    "kl_div": (8e-15, 2e-15),
    "huber": (5e-15, 2e-15),
    "pseudo_huber": (8e-15, 2e-15),
    "powm1": (8e-15, 2e-15),
    "diric": (5e-14, 2e-15),
}


def _case(
    case_id,
    function,
    args,
    *,
    weights=None,
    option="",
    kind="scalar",
    status="value",
    math_rtol=None,
    math_atol=None,
    scipy_rtol=None,
    scipy_atol=None,
):
    rtol, atol = TOLERANCES[function]
    return {
        "id": case_id,
        "function": function,
        "args": args,
        "weights": weights,
        "option": option,
        "kind": kind,
        "scipy": None,
        "mpmath": None,
        "math_rtol": rtol if math_rtol is None else math_rtol,
        "math_atol": atol if math_atol is None else math_atol,
        "scipy_rtol": rtol if scipy_rtol is None else scipy_rtol,
        "scipy_atol": atol if scipy_atol is None else scipy_atol,
        "rust_status": status,
    }


def _cases():
    cases = []

    for case_id, values in (
        ("lse_empty", []),
        ("lse_basic", [1.0, 2.0, 3.0]),
        ("lse_large_shift", [1000.0, 999.0, 998.0]),
        ("lse_equal_huge", [1e300, 1e300]),
        ("lse_all_neg_inf", [-math.inf, -math.inf]),
        ("lse_pos_inf", [math.inf, 0.0]),
        ("lse_nan", [math.nan, 0.0]),
    ):
        cases.append(_case(case_id, "logsumexp", values, option="plain"))
    cases.extend(
        [
            _case("lse_weighted", "logsumexp", [0.0, 1.0, 2.0], weights=[1.0, 2.0, 3.0], option="weighted"),
            _case("lse_weighted_negative", "logsumexp", [1.0, 2.0], weights=[1.0, -1.0], option="weighted"),
            _case("lse_zero_weight_masks_nan", "logsumexp", [math.nan, 0.0], weights=[0.0, 1.0], option="weighted"),
            _case("lse_sign_negative", "logsumexp", [1.0, 2.0], weights=[1.0, -1.0], option="sign", kind="sign"),
            _case("lse_sign_zero", "logsumexp", [0.0, 0.0], weights=[1.0, -1.0], option="sign", kind="sign"),
            _case("lse_sign_all_neg_inf", "logsumexp", [-math.inf, -math.inf], option="sign", kind="sign"),
            _case("lse_sign_pos_inf", "logsumexp", [math.inf, 0.0], option="sign", kind="sign_divergence"),
            _case("lse_sign_empty", "logsumexp", [], option="sign", kind="sign_divergence"),
        ]
    )

    for function in ("softmax", "log_softmax"):
        for case_id, values, kind, status in (
            (f"{function}_basic", [1.0, 2.0, 3.0], "vector", "value"),
            (f"{function}_large_shift", [1000.0, 999.0, 998.0], "vector", "value"),
            (f"{function}_wide", [0.0, -745.0, -746.0], "vector", "value"),
            (f"{function}_empty", [], "empty", "empty"),
            (f"{function}_all_neg_inf", [-math.inf, -math.inf], "vector", "value"),
            (f"{function}_pos_inf", [math.inf, 0.0], "vector", "value"),
            (f"{function}_nan", [math.nan, 0.0], "vector", "value"),
            (f"{function}_singleton", [0.0], "vector", "value"),
        ):
            cases.append(_case(case_id, function, values, kind=kind, status=status))

    for x in (0.0, -1000.0, 1000.0, -math.inf, math.inf, math.nan, 40.0):
        cases.append(_case(f"softplus_{len(cases)}", "softplus", [x]))

    for case_id, n, k, repetition in (
        ("comb_integer", 10.0, 3.0, False),
        ("comb_zero_k", 10.0, 0.0, False),
        ("comb_negative_k", 10.0, -1.0, False),
        ("comb_k_above_n", 4.0, 5.0, False),
        ("comb_noninteger_n", 4.5, 2.0, False),
        ("comb_noninteger_both", 4.5, 2.1, False),
        ("comb_nan_n", math.nan, 2.0, False),
        ("comb_repetition", 3.0, 2.0, True),
        ("comb_repetition_zero", 0.0, 0.0, True),
        ("comb_huge_n", 1e12, 3.0, False),
    ):
        cases.append(_case(case_id, "comb", [n, k, repetition]))

    for case_id, n, k, repetition, status in (
        ("comb_exact_integer", 10, 3, False, "value"),
        ("comb_exact_repetition", 3, 2, True, "value"),
        ("comb_exact_negative", -1, 0, False, "value"),
        ("comb_exact_outside", 4, 5, False, "value"),
        ("comb_exact_large_fits", 100, 50, False, "value"),
        ("comb_exact_repetition_zero", 0, 0, True, "value"),
        ("comb_exact_overflow", 300, 150, False, "overflow"),
    ):
        cases.append(
            _case(
                case_id,
                "comb_exact",
                [n, k, repetition],
                kind="overflow" if status == "overflow" else "exact",
                status=status,
            )
        )

    for case_id, n, k in (
        ("perm_integer", 10.0, 3.0),
        ("perm_zero_k", 10.0, 0.0),
        ("perm_negative_k", 10.0, -1.0),
        ("perm_k_above_n", 4.0, 5.0),
        ("perm_noninteger_n", 4.5, 2.0),
        ("perm_nan_n", math.nan, 2.0),
        ("perm_huge_n", 1e12, 3.0),
    ):
        cases.append(_case(case_id, "perm", [n, k]))

    for case_id, n, k, status in (
        ("perm_exact_integer", 10, 3, "value"),
        ("perm_exact_zero", 100, 0, "value"),
        ("perm_exact_negative", -1, 1, "value"),
        ("perm_exact_overflow", 100, 100, "overflow"),
    ):
        cases.append(
            _case(
                case_id,
                "perm_exact",
                [n, k],
                kind="overflow" if status == "overflow" else "exact",
                status=status,
            )
        )

    for n in (0.0, 0.5, 5.0, 170.0, 171.0, -1.0, -math.inf, math.inf, math.nan):
        cases.append(_case(f"factorial_{len(cases)}", "factorial", [n]))
    for n, status in ((0, "value"), (10, "value"), (-1, "value"), (34, "value"), (35, "overflow")):
        cases.append(
            _case(
                f"factorial_exact_{n}",
                "factorial_exact",
                [n],
                kind="overflow" if status == "overflow" else "exact",
                status=status,
            )
        )

    for n in (0, 1, 7, 100, 300, 301, -1):
        cases.append(_case(f"factorial2_{n}", "factorial2", [n]))
    for case_id, n in (
        ("factorial2_noninteger", 2.5),
        ("factorial2_nan", math.nan),
        ("factorial2_infinity", math.inf),
    ):
        cases.append(_case(case_id, "factorial2", [n], kind="error", status="error"))
    for n, status in ((0, "value"), (7, "value"), (100, "overflow"), (-1, "value"), (1000, "overflow")):
        cases.append(
            _case(
                f"factorial2_exact_{n}",
                "factorial2_exact",
                [n],
                kind="overflow" if status == "overflow" else "exact",
                status=status,
            )
        )

    for n, k in ((0, 3), (1, 3), (17, 4), (100, 3), (-2, 2)):
        cases.append(_case(f"factorialk_{n}_{k}", "factorialk", [n, k]))
    for case_id, n, k in (
        ("factorialk_noninteger", 3.5, 2),
        ("factorialk_infinity", math.inf, 2),
        ("factorialk_zero_step", 5.0, 0),
    ):
        cases.append(_case(case_id, "factorialk", [n, k], kind="error", status="error"))
    for n, k, status in ((0, 3, "value"), (17, 4, "value"), (25, 2, "value"), (-1, 3, "value"), (100, 3, "overflow")):
        cases.append(
            _case(
                f"factorialk_exact_{n}_{k}",
                "factorialk_exact",
                [n, k],
                kind="overflow" if status == "overflow" else "exact",
                status=status,
            )
        )

    for x in (0.0, 1.0, 2.0, -1.0, math.inf, math.nan):
        cases.append(_case(f"entr_{len(cases)}", "entr", [x]))
    for x, y in (
        (0.0, 0.0),
        (0.0, 1.0),
        (0.0, math.inf),
        (-1.0, 1.0),
        (1.0, -1.0),
        (1.0, 1.0),
        (2.0, 3.0),
        (1e-300, 1e300),
        (1e300, 1e-300),
        (1.0, math.inf),
        (math.inf, 1.0),
        (math.nan, 1.0),
    ):
        cases.append(_case(f"rel_entr_{len(cases)}", "rel_entr", [x, y]))
    for x, y in (
        (0.0, 0.0),
        (0.0, 1.0),
        (0.0, math.inf),
        (1.0, 0.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (1.0, 1.0),
        (2.0, 3.0),
        (1e-8, 1.0),
        (1.0, math.inf),
        (math.inf, 1.0),
        (math.nan, 1.0),
    ):
        cases.append(_case(f"kl_div_{len(cases)}", "kl_div", [x, y]))
    for case_id, delta in (
        ("kl_div_close_1e-8", 1e-8),
        ("kl_div_close_1e-10", 1e-10),
        ("kl_div_close_1e-12", 1e-12),
        ("kl_div_close_1e-14", 1e-14),
    ):
        cases.append(
            _case(
                case_id,
                "kl_div",
                [1.0 + delta, 1.0],
                kind="parity_divergence",
                math_rtol=8e-15,
                math_atol=0.0,
                scipy_rtol=8e-15,
                scipy_atol=0.0,
            )
        )
    for delta, residual in ((1.0, 0.5), (1.0, 2.0), (0.0, 2.0), (-1.0, 1.0), (1.0, math.inf), (1.0, math.nan)):
        cases.append(_case(f"huber_{len(cases)}", "huber", [delta, residual]))
    for delta, residual in (
        (1.0, 0.5),
        (1.0, 1e-8),
        (1.0, 2.0),
        (0.0, 2.0),
        (-1.0, 2.0),
        (1.0, math.inf),
        (math.inf, 1.0),
    ):
        cases.append(_case(f"pseudo_huber_{len(cases)}", "pseudo_huber", [delta, residual]))

    for x, y in (
        (1.0 + 1e-10, 1e4),
        (2.0, 0.1),
        (-1.0001, 2.0),
        (-2.0, 3.0),
        (-2.0, -3.0),
        (-2.0, 0.5),
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, 2.0),
        (1.0, math.nan),
        (math.nan, 0.0),
    ):
        cases.append(_case(f"powm1_{len(cases)}", "powm1", [x, y]))
    for case_id, x, y in (
        ("powm1_negative_even_above_minus_one", -0.9999999999, 4.0),
        ("powm1_negative_even_below_minus_one", -1.000000000001, 2.0),
    ):
        cases.append(
            _case(
                case_id,
                "powm1",
                [x, y],
                math_rtol=8e-15,
                math_atol=0.0,
                scipy_rtol=8e-15,
                scipy_atol=0.0,
            )
        )

    for case_id, x, n in (
        ("diric_zero", 0.0, 1),
        ("diric_pi", math.pi, 4),
        ("diric_two_pi_even", 2 * math.pi, 2),
        ("diric_two_pi_odd", 2 * math.pi, 3),
        ("diric_four_pi", 4 * math.pi, 2),
        ("diric_negative_two_pi", -2 * math.pi, 2),
        ("diric_half_pi", math.pi / 2, 4),
        ("diric_above_two_pi", 2 * math.pi + 1e-9, 4),
        ("diric_below_two_pi", 2 * math.pi - 1e-9, 4),
        ("diric_small_x_large_order_1", 2e-14, 1e14),
        ("diric_small_x_large_order_2", 1e-15, 1e16),
        ("diric_infinity", math.inf, 4),
        ("diric_nan", math.nan, 4),
        ("diric_zero_order", 0.3, 0),
        ("diric_negative_order", 0.3, -2),
        ("diric_noninteger_order", 0.3, 2.5),
        ("diric_infinite_order", 0.3, math.inf),
    ):
        kind = "parity_divergence" if case_id.startswith("diric_small_x_large_order") else "scalar"
        cases.append(_case(case_id, "diric", [x, n], kind=kind))

    return cases


def _numbers(values):
    return ";".join(reference_data.float_cell(value) for value in values)


def _mp_float(value):
    return mp.mpf(value)


def _mp_logsumexp(values, weights, signed):
    active = [(x, 1.0 if weights is None else b) for i, x in enumerate(values) for b in [None if weights is None else weights[i]] if b != 0]
    if any(math.isnan(x) for x, _ in active):
        return (mp.nan, mp.nan) if signed else mp.nan
    if any(math.isinf(b) and b != 0 for _, b in active):
        return (mp.inf, mp.nan) if signed else mp.inf
    if any(x == math.inf for x, _ in active):
        positive = any(x == math.inf and b > 0 for x, b in active)
        negative = any(x == math.inf and b < 0 for x, b in active)
        if positive and negative:
            return (mp.nan, mp.nan) if signed else mp.nan
        sign = -1.0 if negative else 1.0
        return (mp.inf, sign) if signed else mp.inf
    finite = [(mp.mpf(x), mp.mpf(b)) for x, b in active if x != -math.inf]
    if not finite:
        return (mp.ninf, mp.mpf(0)) if signed else mp.ninf
    maximum = max(x for x, _ in finite)
    scaled = mp.fsum(b * mp.exp(x - maximum) for x, b in finite)
    if scaled == 0:
        return (mp.ninf, mp.mpf(0)) if signed else mp.ninf
    if not signed and scaled < 0:
        return mp.nan
    sign = mp.sign(scaled)
    return (maximum + mp.log(abs(scaled)), sign) if signed else maximum + mp.log(scaled)


def _mp_vector(function, values):
    if not values:
        return []
    if any(math.isnan(x) for x in values):
        return [mp.nan for _ in values]
    maximum_f64 = max(values)
    if function == "softmax" and not math.isfinite(maximum_f64):
        return [mp.nan for _ in values]
    shift = maximum_f64 if math.isfinite(maximum_f64) else 0.0
    xs = [mp.mpf(x) if math.isfinite(x) else (mp.inf if x > 0 else mp.ninf) for x in values]
    maximum = mp.mpf(shift)
    exps = [mp.exp(x - maximum) for x in xs]
    total = mp.fsum(exps)
    if function == "softmax":
        return [value / total for value in exps]
    return [x - maximum - mp.log(total) for x in xs]


def _mp_value(row):
    function = row["function"]
    args = row["args"]
    if function == "logsumexp":
        weights = row["weights"]
        return _mp_logsumexp(args, weights, row["option"] == "sign")
    if function in ("softmax", "log_softmax"):
        return _mp_vector(function, args)
    if function == "softplus":
        x = args[0]
        if x == math.inf:
            return mp.inf
        if x == -math.inf:
            return mp.mpf(0)
        if math.isnan(x):
            return mp.nan
        return mp.log1p(mp.exp(mp.mpf(x)))
    if function == "comb":
        n, k, repetition = args
        if repetition:
            n = n + k - 1
        if math.isnan(n) or math.isnan(k) or n < 0 or k < 0 or k > n:
            return mp.mpf(0)
        return mp.binomial(mp.mpf(n), mp.mpf(k))
    if function == "comb_exact":
        n, k, repetition = args
        if repetition:
            n += k - 1
        if n < 0 or k < 0 or k > n:
            return 0
        return math.comb(n, k)
    if function == "perm":
        n, k = args
        if math.isnan(n) or math.isnan(k) or n < 0 or k < 0 or k > n:
            return mp.mpf(0)
        return mp.rf(mp.mpf(n) - mp.mpf(k) + 1, mp.mpf(k))
    if function == "perm_exact":
        n, k = args
        if n < 0 or k < 0 or k > n:
            return 0
        return math.perm(n, k)
    if function == "factorial":
        n = args[0]
        if math.isnan(n):
            return mp.nan
        if n < 0:
            return mp.mpf(0)
        return mp.gamma(mp.mpf(n) + 1)
    if function == "factorial_exact":
        n = args[0]
        return 0 if n < 0 else math.factorial(n)
    if function in ("factorial2", "factorial2_exact"):
        n = int(args[0])
        if n < 0:
            return 0
        result = math.prod(range(n, 0, -2))
        return result
    if function in ("factorialk", "factorialk_exact"):
        n, k = map(int, args)
        if n < 0:
            return 0
        return math.prod(range(n, 0, -k))
    if function == "entr":
        (x,) = args
        if math.isnan(x):
            return mp.nan
        if x > 0:
            return -mp.mpf(x) * mp.log(mp.mpf(x))
        if x == 0:
            return mp.mpf(0)
        return mp.ninf
    if function == "rel_entr":
        x, y = args
        if math.isnan(x) or math.isnan(y):
            return mp.nan
        if x <= 0 or y <= 0:
            return mp.mpf(0) if x == 0 and y >= 0 else mp.inf
        if math.isinf(x) or math.isinf(y):
            if x == y:
                return mp.nan
            if math.isinf(x):
                return mp.inf
            return mp.ninf
        return mp.mpf(x) * (mp.log(mp.mpf(x)) - mp.log(mp.mpf(y)))
    if function == "kl_div":
        x, y = args
        if math.isnan(x) or math.isnan(y):
            return mp.nan
        if x == 0 and y >= 0:
            return mp.mpf(y)
        # For infinite operands the defining expression contains indeterminate
        # `∞ - ∞` or `-∞ + ∞`; SciPy's real kernel returns NaN there as well.
        if math.isinf(x) or math.isinf(y):
            return mp.nan
        if x > 0 and y > 0:
            return mp.mpf(x) * (mp.log(mp.mpf(x)) - mp.log(mp.mpf(y))) - x + y
        return mp.inf
    if function == "huber":
        delta, residual = args
        if delta < 0:
            return mp.inf
        if math.isnan(delta) or math.isnan(residual):
            return mp.nan
        if abs(residual) <= delta:
            return mp.mpf("0.5") * residual * residual
        return delta * (abs(residual) - mp.mpf("0.5") * delta)
    if function == "pseudo_huber":
        delta, residual = args
        if delta < 0:
            return mp.inf
        if delta == 0 or residual == 0:
            return mp.mpf(0)
        if math.isnan(delta) or math.isnan(residual):
            return mp.nan
        ratio = mp.mpf(residual) / mp.mpf(delta)
        return mp.mpf(delta) ** 2 * mp.expm1(mp.mpf("0.5") * mp.log1p(ratio * ratio))
    if function == "powm1":
        x, y = args
        if y == 0 or x == 1:
            return mp.mpf(0)
        if x == 0:
            if y < 0:
                return mp.inf
            if y > 0:
                return mp.mpf(-1)
            return mp.nan
        if x < 0 and math.isfinite(y) and math.trunc(y) != y:
            return mp.nan
        if math.isnan(x) or math.isnan(y):
            return mp.nan
        if x < 0 and math.isfinite(y):
            power = mp.power(-mp.mpf(x), mp.mpf(y))
            return (-power if int(y) % 2 else power) - 1
        return mp.expm1(mp.mpf(y) * mp.log(mp.mpf(x)))
    if function == "diric":
        x, n = args
        if not math.isfinite(n) or n <= 0 or n != math.trunc(n) or not math.isfinite(x):
            return mp.nan
        if x == 0:
            return mp.mpf(1)
        xx = mp.mpf(x) / 2
        denominator = n * mp.sin(xx)
        if denominator == 0:
            # The exact removable-singularity limit at x = 2*pi*k.
            k = int(mp.nint(mp.mpf(x) / (2 * mp.pi)))
            return mp.mpf(-1 if (n % 2 == 0 and k % 2) else 1)
        return mp.sin(n * xx) / denominator
    raise ValueError(f"missing mpmath reference for {function}")


def _scipy_value(row):
    function = row["function"]
    args = row["args"]
    if function == "logsumexp":
        values = args
        weights = row["weights"]
        if row["option"] == "plain":
            return sc.logsumexp(values)
        if row["option"] == "weighted":
            return sc.logsumexp(values, b=weights)
        return sc.logsumexp(values, b=weights, return_sign=True)
    if function in ("softmax", "log_softmax"):
        if not args:
            return "raises:ValueError"
        function_impl = sc.softmax if function == "softmax" else sc.log_softmax
        return function_impl(np.asarray(args))
    if function == "softplus":
        return sc.softplus(args[0])
    if function == "comb":
        return sc.comb(*args[:2], exact=False, repetition=args[2])
    if function == "comb_exact":
        return sc.comb(*args[:2], exact=True, repetition=args[2])
    if function == "perm":
        return sc.perm(*args, exact=False)
    if function == "perm_exact":
        return sc.perm(*args, exact=True)
    if function == "factorial":
        return sc.factorial(args[0], exact=False)
    if function == "factorial_exact":
        return sc.factorial(args[0], exact=True)
    if function == "factorial2":
        try:
            return sc.factorial2(args[0], exact=False)
        except ValueError:
            return "raises:ValueError"
    if function == "factorial2_exact":
        return sc.factorial2(args[0], exact=True)
    if function == "factorialk":
        try:
            return sc.factorialk(*args, exact=False)
        except ValueError:
            return "raises:ValueError"
    if function == "factorialk_exact":
        return sc.factorialk(*args, exact=True)
    if function == "entr":
        return sc.entr(args[0])
    if function == "rel_entr":
        return sc.rel_entr(*args)
    if function == "kl_div":
        return sc.kl_div(*args)
    if function == "huber":
        return sc.huber(*args)
    if function == "pseudo_huber":
        return sc.pseudo_huber(*args)
    if function == "powm1":
        return sc.powm1(*args)
    if function == "diric":
        return sc.diric(*args)
    raise ValueError(f"missing SciPy evaluation for {function}")


def _reference_value(row):
    function = row["function"]
    if row["kind"] == "error":
        return ""
    if row["kind"] in ("exact", "overflow"):
        return str(_mp_value(row))
    if row["kind"] == "empty":
        return ""
    if function == "logsumexp" and row["kind"] in ("sign", "sign_divergence"):
        log_value = reference_data.stable(lambda: _mp_logsumexp(row["args"], row["weights"], True)[0])
        sign = reference_data.stable(lambda: _mp_logsumexp(row["args"], row["weights"], True)[1])
        return _numbers((float(log_value), float(sign)))
    if row["kind"] == "vector":
        values = _mp_vector(function, row["args"])
        return _numbers(float(reference_data.stable(lambda i=i: _mp_vector(function, row["args"])[i])) for i in range(len(values)))
    value = reference_data.stable(lambda: _mp_value(row))
    if isinstance(value, tuple):
        return _numbers(float(item) for item in value)
    if isinstance(value, list):
        return _numbers(float(item) for item in value)
    return reference_data.float_cell(float(value))


def _encode_args(row):
    args = row["args"]
    if row["function"].endswith("_exact"):
        fields = [str(x).lower() if isinstance(x, bool) else str(x) for x in args]
    else:
        fields = [reference_data.float_cell(x) if isinstance(x, float) else str(x).lower() for x in args]
    return ";".join(fields)


def _render():
    rows = []
    for row in _cases():
        scipy_value = _scipy_value(row)
        if isinstance(scipy_value, str) and scipy_value.startswith("raises:"):
            scipy_text = scipy_value
        elif isinstance(scipy_value, (tuple, list, np.ndarray)):
            if row["kind"] in ("sign", "sign_divergence"):
                scipy_text = _numbers(scipy_value)
            else:
                scipy_text = _numbers(np.asarray(scipy_value).ravel())
        elif row["kind"] in ("exact", "overflow"):
            scipy_text = str(scipy_value)
        else:
            scipy_text = reference_data.float_cell(scipy_value)

        try:
            mpmath_text = _reference_value(row)
        except Exception as error:
            raise RuntimeError(f"mpmath reference failed for {row['id']} ({row['function']} {row['args']}): {error}") from error
        weights = "" if row["weights"] is None else _numbers(row["weights"])
        rows.append(
            {
                "id": row["id"],
                "function": row["function"],
                "args": _encode_args(row),
                "weights": weights,
                "option": row["option"],
                "kind": row["kind"],
                "scipy": scipy_text,
                "mpmath": mpmath_text,
                "math_rtol": row["math_rtol"],
                "math_atol": row["math_atol"],
                "scipy_rtol": row["scipy_rtol"],
                "scipy_atol": row["scipy_atol"],
                "rust_status": row["rust_status"],
            }
        )
    preamble = reference_data.header(
        GENERATOR,
        scipy=scipy.__version__,
        numpy=np.__version__,
        mpmath=mp.__version__,
        python=platform.python_version(),
        date=datetime.date.today(),
    ) + (
        "# SciPy source: v1.16.3 b9105ccc2237f57acb1060202cd77f6dd264fb34; "
        "special/_logsumexp.py, special/_basic.py, special/_comb.pyx, "
        "special/_convex_analysis.pxd, special/boost_special_functions.h.\n"
        "# mpmath values pass two-precision agreement; exact integer values use "
        "Python arbitrary-precision integer identities.\n"
    )
    return reference_data.write_csv(None, COLUMNS, rows, preamble=preamble), rows


def _check(rows):
    if not DESTINATION.exists():
        raise SystemExit(f"missing committed reference data: {DESTINATION}")
    old_columns, old_rows = reference_data.read_csv(DESTINATION)
    if old_columns != list(COLUMNS):
        raise SystemExit(f"columns differ: committed={old_columns}, generated={list(COLUMNS)}")
    metadata = ("function", "args", "weights", "option", "kind", "math_rtol", "math_atol", "scipy_rtol", "scipy_atol", "rust_status")
    old_by_id = {row["id"]: row for row in old_rows}
    new_by_id = {row["id"]: row for row in rows}
    for case_id in old_by_id.keys() & new_by_id.keys():
        for column in metadata:
            generated = new_by_id[case_id][column]
            generated_text = "" if generated is None else str(generated)
            if old_by_id[case_id][column] != generated_text:
                raise SystemExit(f"{case_id}: {column} changed: {old_by_id[case_id][column]!r} -> {generated_text!r}")

    bad = reference_data.check(
        old_rows,
        rows,
        {"scipy": None, "mpmath": None},
        {"scipy": 1e-12, "mpmath": 0.0},
        {},
    )
    if bad:
        raise SystemExit(f"{bad} reference values changed beyond the --check bounds")
    for case_id, row in old_by_id.items():
        if row["kind"] in ("exact", "overflow") and row["id"] in new_by_id:
            if row["scipy"] != new_by_id[case_id]["scipy"] or row["mpmath"] != new_by_id[case_id]["mpmath"]:
                raise SystemExit(f"{case_id}: exact integer reference changed")
    print(f"checked {len(rows)} convenience reference rows (SciPy rtol 1e-12, mpmath exact; no files written)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare generated references with committed CSV data")
    args = parser.parse_args()
    rendered, rows = _render()
    if args.check:
        _check(rows)
    else:
        DESTINATION.write_text(rendered)
        print(f"wrote {len(rows)} rows to {DESTINATION.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
