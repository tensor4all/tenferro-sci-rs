# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Generate and check SciPy/MPMath references for Legendre and spherical APIs.

Run with ``uv run scripts/gen_legendre_spherical_reference.py`` to regenerate
the CSV, or ``uv run scripts/gen_legendre_spherical_reference.py --check`` to
recompute every row without writing. Mathematical values and derivatives are
checked with mpmath at 128 and 256 bits before being rounded to binary64;
SciPy is recorded separately as the parity columns.
"""

from __future__ import annotations

import argparse
import io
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
DATA = ROOT / "crates/tsci-specials/tests/data/legendre_spherical.csv"
GENERATOR = "scripts/gen_legendre_spherical_reference.py"
GENERATED_ON = "2026-12-05"
N_MAX = 2
M_MAX = 2
COLUMNS = (
    "api",
    "n_max",
    "m_max",
    "degree",
    "order",
    "branch_cut",
    "norm",
    "x",
    "theta",
    "phi",
    "diff_n",
    "derivative_component",
    "reference_real",
    "reference_imag",
    "scipy_real",
    "scipy_imag",
    "scipy_single_real",
    "scipy_single_imag",
)


def finite_complex(value: object) -> complex:
    """Convert a scalar NumPy/SciPy value to a Python complex number."""
    result = complex(np.asarray(value).item())
    if not (math.isfinite(result.real) and math.isfinite(result.imag)):
        raise RuntimeError(f"reference is non-finite: {result!r}")
    return result


def derivative_values(value: object, diff_n: int) -> list[complex]:
    """Normalize the single-index SciPy derivative result to a list."""
    if isinstance(value, tuple):
        values = [finite_complex(item) for item in value]
    else:
        array = np.asarray(value)
        if array.ndim == 0:
            values = [finite_complex(array)]
        elif array.shape[0] == diff_n + 1:
            values = [finite_complex(array[index]) for index in range(diff_n + 1)]
        else:
            raise RuntimeError(f"unexpected derivative result shape {array.shape}")
    if len(values) != diff_n + 1:
        raise RuntimeError(f"expected {diff_n + 1} derivatives, got {len(values)}")
    return values


def harmonic_all_components(value: object, diff_n: int, shape: tuple[int, int]):
    """Return SciPy harmonic all-output planes in partial-derivative order."""
    if diff_n == 0:
        return [[finite_complex(item) for item in all_array(value, shape).flat]]
    if not isinstance(value, tuple) or len(value) != diff_n + 1:
        raise RuntimeError(f"unexpected sph_harm_y_all derivative result: {type(value)}")
    components = [[finite_complex(item) for item in all_array(value[0], shape).flat]]
    for derivative in range(1, diff_n + 1):
        array = np.asarray(value[derivative])
        expected = shape + (2,) * derivative
        if array.shape != expected:
            raise RuntimeError(f"expected harmonic derivative shape {expected}, got {array.shape}")
        for component in np.ndindex((2,) * derivative):
            plane = array[(slice(None), slice(None), *component)]
            components.append([finite_complex(item) for item in plane.flat])
    return components


def harmonic_single_components(value: object, diff_n: int):
    """Return SciPy single harmonic partials in theta/phi lexicographic order."""
    if diff_n == 0:
        return [[finite_complex(value)]]
    if not isinstance(value, tuple) or len(value) != diff_n + 1:
        raise RuntimeError(f"unexpected sph_harm_y derivative result: {type(value)}")
    components = [[finite_complex(value[0])]]
    for derivative in range(1, diff_n + 1):
        array = np.asarray(value[derivative])
        expected = (2,) * derivative
        if array.shape != expected:
            raise RuntimeError(f"expected harmonic derivative shape {expected}, got {array.shape}")
        components.extend([[finite_complex(array[component])] for component in np.ndindex(expected)])
    return components


def all_array(value: object, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value)
    if shape[0] == 1 and array.shape == shape[1:]:
        array = array[np.newaxis, ...]
    if array.shape != shape:
        raise RuntimeError(f"expected SciPy output shape {shape}, got {array.shape}")
    return array


def scipy_order_index(order: int) -> int:
    """xsf stores columns as 0..m,-m..-1; the Rust API uses sorted -m..m."""
    return order if order >= 0 else 2 * M_MAX + 1 + order


def stable_mp(function) -> complex:
    """Require two-precision agreement, then return the rounded binary64 value."""
    values = []
    for precision in (128, 256):
        with mp.workprec(precision):
            value = function()
            if isinstance(value, (mp.mpf, mp.mpc)):
                values.append(+value)
            else:
                values.append(mp.mpf(value))
    low, high = values
    error = abs(high - low)
    scale = max(mp.mpf(1), abs(high), abs(low))
    if error > scale * mp.mpf(2) ** -90:
        raise RuntimeError(f"mpmath 128/256-bit disagreement: {low!r} vs {high!r}")
    rounded = complex(high)
    if not (math.isfinite(rounded.real) and math.isfinite(rounded.imag)):
        raise RuntimeError(f"mathematical reference is not finite: {high!r}")
    return rounded


def legendre_derivative(degree: int, x, derivative: int):
    """Evaluate an integer-degree Legendre derivative by its finite sum."""
    if derivative > degree:
        return mp.mpf(0)
    result = mp.mpf(0)
    for k in range(degree // 2 + 1):
        power = degree - 2 * k
        if power < derivative:
            continue
        coefficient = (
            (-1) ** k
            * mp.factorial(2 * degree - 2 * k)
            / (
                mp.power(2, degree)
                * mp.factorial(k)
                * mp.factorial(degree - k)
                * mp.factorial(power)
            )
        )
        result += coefficient * mp.factorial(power) / mp.factorial(power - derivative) * x ** (
            power - derivative
        )
    return result


def jet_add(left, right):
    return tuple(a + b for a, b in zip(left, right))


def jet_mul(left, right):
    a, da, dda = left
    b, db, ddb = right
    return a * b, da * b + a * db, dda * b + 2 * da * db + a * ddb


def jet_scale(value, factor):
    return tuple(item * factor for item in value)


def jet_power(value, exponent):
    if exponent == 0:
        return mp.mpf(1), mp.mpf(0), mp.mpf(0)
    if exponent == 1:
        return value
    base, first, second = value
    result = base**exponent
    derivative = exponent * base ** (exponent - 1)
    second_derivative = exponent * (exponent - 1) * base ** (exponent - 2)
    return (
        result,
        derivative * first,
        second_derivative * first * first + derivative * second,
    )


def legendre_value(degree: int, x: float, derivative: int) -> complex:
    def evaluate():
        z = mp.mpf(x)
        if derivative == 0:
            return mp.legenp(degree, 0, z, type=2)
        return legendre_derivative(degree, z, derivative)

    return stable_mp(evaluate)


def associated_legendre_formula(degree: int, order: int, x, branch_cut: int, norm: bool):
    if abs(order) > degree:
        return mp.mpf(0)
    m = abs(order)
    derivative = legendre_derivative(degree, x, m)
    if branch_cut == 2:
        value = (-1) ** m * (1 - x * x) ** (mp.mpf(m) / 2) * derivative
        if order < 0:
            value *= (-1) ** m * mp.gamma(degree - m + 1) / mp.gamma(degree + m + 1)
    else:
        value = (x * x - 1) ** (mp.mpf(m) / 2) * derivative
        if order < 0:
            value *= mp.gamma(degree - m + 1) / mp.gamma(degree + m + 1)
    if norm:
        value *= mp.sqrt(
            mp.mpf(2 * degree + 1)
            * mp.gamma(degree - order + 1)
            / (2 * mp.gamma(degree + order + 1))
        )
    return value


def associated_legendre_jets(degree: int, order: int, x, branch_cut: int, norm: bool):
    """Return value and first two x derivatives via forward differentiation."""
    if abs(order) > degree:
        return mp.mpf(0), mp.mpf(0), mp.mpf(0)
    m = abs(order)
    polynomial = tuple(legendre_derivative(degree, x, m + d) for d in range(3))
    base = (1 - x * x, -2 * x, mp.mpf(-2)) if branch_cut == 2 else (
        x * x - 1,
        2 * x,
        mp.mpf(2),
    )
    factor = jet_power(base, mp.mpf(m) / 2)
    sign = (-1) ** m if branch_cut == 2 else 1
    value = jet_scale(jet_mul(factor, polynomial), sign)
    if order < 0:
        ratio = mp.gamma(degree - m + 1) / mp.gamma(degree + m + 1)
        if branch_cut == 2:
            ratio *= (-1) ** m
        value = jet_scale(value, ratio)
    if norm:
        value = jet_scale(
            value,
            mp.sqrt(
                mp.mpf(2 * degree + 1)
                * mp.gamma(degree - order + 1)
                / (2 * mp.gamma(degree + order + 1))
            ),
        )
    return value


def assoc_legendre_value(
    degree: int,
    order: int,
    x: float,
    branch_cut: int,
    norm: bool,
    derivative: int,
) -> complex:
    def evaluate():
        z = mp.mpf(x)
        value = associated_legendre_jets(degree, order, z, branch_cut, norm)[derivative]
        if derivative == 0 and abs(order) <= degree and x not in (-1, 1):
            # Direct high precision mpmath.legenp is the value oracle for both
            # branch choices away from the endpoints. mpmath 1.3.0 returns
            # infinity for some finite Ferrers endpoint values (see
            # docs/upstream-issues.md), so those use the integer-degree formula.
            direct = mp.legenp(degree, order, z, type=branch_cut)
            if norm:
                direct *= mp.sqrt(
                    mp.mpf(2 * degree + 1)
                    * mp.gamma(degree - order + 1)
                    / (2 * mp.gamma(degree + order + 1))
                )
            if abs(value - direct) > max(mp.mpf(1), abs(value), abs(direct)) * mp.mpf(2) ** -90:
                raise RuntimeError(f"mpmath.legenp disagrees with integer formula: {value}, {direct}")
        return value

    return stable_mp(evaluate)


def spherical_legendre_formula(degree: int, order: int, theta):
    if abs(order) > degree:
        return mp.mpf(0)
    factor = mp.sqrt(
        mp.mpf(2 * degree + 1)
        * mp.gamma(degree - order + 1)
        / (4 * mp.pi * mp.gamma(degree + order + 1))
    )
    return factor * associated_legendre_formula(degree, order, mp.cos(theta), 2, False)


def spherical_legendre_value(degree: int, order: int, theta: float, derivative: int) -> complex:
    def evaluate():
        return spherical_legendre_mp(degree, order, theta, derivative)

    return stable_mp(evaluate)


def spherical_legendre_mp(degree: int, order: int, theta: float, derivative: int):
    if abs(order) > degree:
        return mp.mpf(0)
    return spherical_legendre_jet(degree, order, mp.mpf(theta))[derivative]


def spherical_legendre_jet(degree: int, order: int, angle):
    """Evaluate value and theta derivatives through the normalized recurrence."""
    if abs(order) > degree:
        return mp.mpf(0), mp.mpf(0), mp.mpf(0)

    sine = mp.sin(angle)
    cosine = mp.cos(angle)
    sine_jet = (sine, cosine, -sine)
    cosine_jet = (cosine, -sine, -cosine)
    absolute_sine = jet_scale(sine_jet, -1 if sine < 0 else 1)

    root_two_pi = mp.sqrt(2 * mp.pi)
    r0 = (1 / (2 * mp.sqrt(mp.pi)), mp.mpf(0), mp.mpf(0))
    r1 = jet_scale(absolute_sine, -mp.sqrt(3) / (2 * root_two_pi))
    if order < 0:
        r1 = jet_scale(r1, -1)

    abs_order = abs(order)
    if abs_order == 0:
        diagonal = r0
    else:
        for k in range(2, abs_order + 1):
            k_mp = mp.mpf(k)
            factor = mp.sqrt((2 * k_mp + 1) * (2 * k_mp - 1) / (4 * k_mp * (k_mp - 1)))
            next_value = jet_scale(jet_mul(jet_mul(sine_jet, sine_jet), r0), factor)
            r0, r1 = r1, next_value
        diagonal = r1

    if degree == abs_order:
        return diagonal

    previous = diagonal
    current = jet_scale(jet_mul(cosine_jet, diagonal), mp.sqrt(2 * abs_order + 3))
    if degree == abs_order + 1:
        return current

    mf = mp.mpf(order)
    for j in range(abs_order + 2, degree + 1):
        j_mp = mp.mpf(j)
        factor0 = -mp.sqrt(
            (2 * j_mp + 1) * ((j_mp - 1) ** 2 - mf**2)
            / ((2 * j_mp - 3) * (j_mp**2 - mf**2))
        )
        factor1 = mp.sqrt(
            (2 * j_mp + 1) * (4 * (j_mp - 1) ** 2 - 1)
            / ((2 * j_mp - 3) * (j_mp**2 - mf**2))
        )
        next_value = jet_add(
            jet_scale(previous, factor0),
            jet_scale(jet_mul(cosine_jet, current), factor1),
        )
        previous, current = current, next_value
    return current


def spherical_harmonic_value(
    degree: int,
    order: int,
    theta: float,
    phi: float,
    derivative: int,
    derivative_component: int,
) -> complex:
    def evaluate():
        if abs(order) > degree:
            return mp.mpc(0)
        if derivative == 0:
            return mp.spherharm(degree, order, mp.mpf(theta), mp.mpf(phi))
        component = np.unravel_index(derivative_component, (2,) * derivative)
        phi_derivatives = sum(component)
        theta_derivatives = derivative - phi_derivatives
        return (
            spherical_legendre_mp(degree, order, theta, theta_derivatives)
            * (mp.j * order) ** phi_derivatives
            * mp.exp(mp.j * order * mp.mpf(phi))
        )

    return stable_mp(evaluate)


def laguerre_value(degree: int, alpha: float, x: float) -> complex:
    return stable_mp(lambda: mp.laguerre(degree, mp.mpf(alpha), mp.mpf(x)))


def row(api, degree, order, diff_n, reference, scipy_value, scipy_single, *, n_max=N_MAX,
        m_max=M_MAX, branch_cut=0, norm=False, x=0.0, theta=0.0, phi=0.0,
        derivative_component=0):
    return {
        "api": api,
        "n_max": n_max,
        "m_max": m_max,
        "degree": degree,
        "order": order,
        "branch_cut": branch_cut,
        "norm": str(norm).lower(),
        "x": x,
        "theta": theta,
        "phi": phi,
        "diff_n": diff_n,
        "derivative_component": derivative_component,
        "reference_real": reference.real,
        "reference_imag": reference.imag,
        "scipy_real": scipy_value.real,
        "scipy_imag": scipy_value.imag,
        "scipy_single_real": scipy_single.real,
        "scipy_single_imag": scipy_single.imag,
    }


def check_scipy_pair(api: str, all_value: complex, single_value: complex) -> None:
    error = abs(all_value - single_value)
    tolerance = 8e-13 * max(1.0, abs(all_value), abs(single_value))
    if error > tolerance:
        raise RuntimeError(
            f"{api}: SciPy all/single mismatch {all_value!r} vs {single_value!r}; "
            f"error {error:g} > {tolerance:g}"
        )


def generate_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for x in (-0.85, 0.3):
        scipy_all = all_array(
            sc.legendre_p_all(N_MAX, x, diff_n=2), (3, N_MAX + 1)
        )
        for degree in range(N_MAX + 1):
            single = derivative_values(sc.legendre_p(degree, x, diff_n=2), 2)
            for derivative, scalar in enumerate(single):
                value = finite_complex(scipy_all[derivative, degree])
                check_scipy_pair("legendre_p_all", value, scalar)
                rows.append(
                    row(
                        "legendre_p_all",
                        degree,
                        0,
                        derivative,
                        legendre_value(degree, x, derivative),
                        value,
                        scalar,
                        x=x,
                    )
                )

    assoc_cases = ((2, -0.85), (3, 1.2))
    for branch_cut, x in assoc_cases:
        for norm in (False, True):
            scipy_all = all_array(
                sc.assoc_legendre_p_all(
                    N_MAX, M_MAX, x, branch_cut=branch_cut, norm=norm, diff_n=2
                ),
                (3, N_MAX + 1, 2 * M_MAX + 1),
            )
            for degree in range(N_MAX + 1):
                for order in range(-M_MAX, M_MAX + 1):
                    single = derivative_values(
                        sc.assoc_legendre_p(
                            degree,
                            order,
                            x,
                            branch_cut=branch_cut,
                            norm=norm,
                            diff_n=2,
                        ),
                        2,
                    )
                    for derivative, scalar in enumerate(single):
                        value = finite_complex(
                            scipy_all[derivative, degree, scipy_order_index(order)]
                        )
                        check_scipy_pair(
                            f"assoc_legendre_p_all ({degree=}, {order=}, {derivative=}, "
                            f"{branch_cut=}, {norm=}, {x=})",
                            value,
                            scalar,
                        )
                        rows.append(
                            row(
                                "assoc_legendre_p_all",
                                degree,
                                order,
                                derivative,
                                assoc_legendre_value(
                                    degree, order, x, branch_cut, norm, derivative
                                ),
                                value,
                                scalar,
                                branch_cut=branch_cut,
                                norm=norm,
                                x=x,
                            )
                        )

    for theta in (0.25, 2.4):
        scipy_all = all_array(
            sc.sph_legendre_p_all(N_MAX, M_MAX, theta, diff_n=2),
            (3, N_MAX + 1, 2 * M_MAX + 1),
        )
        for degree in range(N_MAX + 1):
            for order in range(-M_MAX, M_MAX + 1):
                single = derivative_values(
                    sc.sph_legendre_p(degree, order, theta, diff_n=2), 2
                )
                for derivative, scalar in enumerate(single):
                    value = finite_complex(
                        scipy_all[derivative, degree, scipy_order_index(order)]
                    )
                    check_scipy_pair(
                        f"sph_legendre_p_all ({degree=}, {order=}, {derivative=}, {theta=})",
                        value,
                        scalar,
                    )
                    rows.append(
                        row(
                            "sph_legendre_p_all",
                            degree,
                            order,
                            derivative,
                            spherical_legendre_value(degree, order, theta, derivative),
                            value,
                            scalar,
                            theta=theta,
                        )
                    )

    for theta, phi in ((0.25, 0.1), (2.4, 4.4)):
        diff_n = 2
        scipy_all = harmonic_all_components(
            sc.sph_harm_y_all(N_MAX, M_MAX, theta, phi, diff_n=diff_n),
            diff_n,
            (N_MAX + 1, 2 * M_MAX + 1),
        )
        cursor = 0
        single_cache = {
            (degree, order): harmonic_single_components(
                sc.sph_harm_y(degree, order, theta, phi, diff_n=diff_n), diff_n
            )
            for degree in range(N_MAX + 1)
            for order in range(-M_MAX, M_MAX + 1)
        }
        for derivative in range(diff_n + 1):
            for component in range(2**derivative):
                component_index = cursor
                all_plane = scipy_all[component_index]
                cursor += 1
                for degree in range(N_MAX + 1):
                    for order in range(-M_MAX, M_MAX + 1):
                        scalar = single_cache[(degree, order)][component_index][0]
                        value = all_plane[
                            degree * (2 * M_MAX + 1) + scipy_order_index(order)
                        ]
                        check_scipy_pair(
                            f"sph_harm_y_all ({degree=}, {order=}, {derivative=}, "
                            f"{component=}, {theta=}, {phi=})",
                            value,
                            scalar,
                        )
                        rows.append(
                            row(
                                "sph_harm_y_all",
                                degree,
                                order,
                                derivative,
                                spherical_harmonic_value(
                                    degree,
                                    order,
                                    theta,
                                    phi,
                                    derivative,
                                    component,
                                ),
                                value,
                                scalar,
                                theta=theta,
                                phi=phi,
                                derivative_component=component,
                            )
                        )

    for degree in range(6):
        for alpha in (-0.4, 1.5):
            for x in (-2.0, 0.4):
                value = finite_complex(sc.assoc_laguerre(x, degree, alpha))
                rows.append(
                    row(
                        "assoc_laguerre",
                        degree,
                        0,
                        0,
                        laguerre_value(degree, alpha, x),
                        value,
                        value,
                        n_max=degree,
                        m_max=0,
                        x=x,
                        theta=alpha,
                    )
                )
    rows.extend(generate_pole_rows())
    return rows


def generate_pole_rows() -> list[dict[str, object]]:
    """Record finite endpoint values and derivatives at z = ±1 and θ = 0, π."""
    rows: list[dict[str, object]] = []

    for x in (-1.0, 1.0):
        scipy_all = all_array(sc.legendre_p_all(N_MAX, x, diff_n=2), (3, N_MAX + 1))
        for degree in range(N_MAX + 1):
            single = derivative_values(sc.legendre_p(degree, x, diff_n=2), 2)
            for derivative, scalar in enumerate(single):
                value = finite_complex(scipy_all[derivative, degree])
                check_scipy_pair("legendre_p_all pole", value, scalar)
                rows.append(
                    row(
                        "legendre_p_all",
                        degree,
                        0,
                        derivative,
                        legendre_value(degree, x, derivative),
                        value,
                        scalar,
                        x=x,
                    )
                )

        for norm in (False, True):
            scipy_all = all_array(
                sc.assoc_legendre_p_all(
                    N_MAX, M_MAX, x, branch_cut=2, norm=norm, diff_n=2
                ),
                (3, N_MAX + 1, 2 * M_MAX + 1),
            )
            for degree, order in ((2, -2), (2, 2)):
                single = derivative_values(
                    sc.assoc_legendre_p(
                        degree, order, x, branch_cut=2, norm=norm, diff_n=2
                    ),
                    2,
                )
                for derivative, scalar in enumerate(single):
                    value = finite_complex(
                        scipy_all[derivative, degree, scipy_order_index(order)]
                    )
                    check_scipy_pair(
                        f"assoc_legendre_p_all pole ({degree=}, {order=}, {derivative=}, {norm=})",
                        value,
                        scalar,
                    )
                    rows.append(
                        row(
                            "assoc_legendre_p_all",
                            degree,
                            order,
                            derivative,
                            assoc_legendre_value(degree, order, x, 2, norm, derivative),
                            value,
                            scalar,
                            branch_cut=2,
                            norm=norm,
                            x=x,
                        )
                    )

    pole_indices = ((1, -1), (1, 1), (2, -2), (2, 2))
    pole_angles = (0.0, math.pi)
    for theta in pole_angles:
        scipy_all = all_array(
            sc.sph_legendre_p_all(N_MAX, M_MAX, theta, diff_n=2),
            (3, N_MAX + 1, 2 * M_MAX + 1),
        )
        for degree, order in pole_indices:
            single = derivative_values(
                sc.sph_legendre_p(degree, order, theta, diff_n=2), 2
            )
            for derivative, scalar in enumerate(single):
                value = finite_complex(
                    scipy_all[derivative, degree, scipy_order_index(order)]
                )
                check_scipy_pair(
                    f"sph_legendre_p_all pole ({degree=}, {order=}, {derivative=}, {theta=})",
                    value,
                    scalar,
                )
                rows.append(
                    row(
                        "sph_legendre_p_all",
                        degree,
                        order,
                        derivative,
                        spherical_legendre_value(degree, order, theta, derivative),
                        value,
                        scalar,
                        theta=theta,
                    )
                )

        phi = 0.37
        diff_n = 2
        scipy_all = harmonic_all_components(
            sc.sph_harm_y_all(N_MAX, M_MAX, theta, phi, diff_n=diff_n),
            diff_n,
            (N_MAX + 1, 2 * M_MAX + 1),
        )
        single_cache = {
            (degree, order): harmonic_single_components(
                sc.sph_harm_y(degree, order, theta, phi, diff_n=diff_n), diff_n
            )
            for degree, order in pole_indices
        }
        cursor = 0
        for derivative in range(diff_n + 1):
            for component in range(2**derivative):
                all_plane = scipy_all[cursor]
                for degree, order in pole_indices:
                    scalar = single_cache[(degree, order)][cursor][0]
                    value = all_plane[
                        degree * (2 * M_MAX + 1) + scipy_order_index(order)
                    ]
                    check_scipy_pair(
                        f"sph_harm_y_all pole ({degree=}, {order=}, {derivative=}, "
                        f"{component=}, {theta=}, {phi=})",
                        value,
                        scalar,
                    )
                    rows.append(
                        row(
                            "sph_harm_y_all",
                            degree,
                            order,
                            derivative,
                            spherical_harmonic_value(
                                degree, order, theta, phi, derivative, component
                            ),
                            value,
                            scalar,
                            theta=theta,
                            phi=phi,
                            derivative_component=component,
                        )
                    )
                cursor += 1

    return rows


def header() -> str:
    return reference_data.header(
        GENERATOR,
        scipy=scipy.__version__,
        numpy=np.__version__,
        mpmath=mp.__version__,
        python=platform.python_version(),
        date=GENERATED_ON,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare with the committed CSV")
    parser.add_argument("--data", type=Path, default=DATA, help="CSV path for --check")
    args = parser.parse_args()

    rows = generate_rows()
    generated = reference_data.write_csv(None, COLUMNS, rows, preamble=header())
    if args.check:
        try:
            committed_columns, committed_rows = reference_data.read_csv(args.data)
        except FileNotFoundError:
            print(f"missing reference data: {args.data}", file=sys.stderr)
            return 1
        generated_columns, generated_rows = reference_data.read_csv(io.StringIO(generated))
        if tuple(committed_columns) != COLUMNS or tuple(generated_columns) != COLUMNS:
            print(f"reference data columns differ from the generator: {args.data}", file=sys.stderr)
            return 1
        identity_columns = COLUMNS[:12]
        for table in (committed_rows, generated_rows):
            for item in table:
                item["_reference_id"] = "\x1f".join(item[column] for column in identity_columns)

        def scaled_error(column: str):
            def compare(old: dict[str, str], new: dict[str, str]) -> float:
                left, right = float(old[column]), float(new[column])
                if left == right:
                    return 0.0
                if not (math.isfinite(left) and math.isfinite(right)):
                    return math.inf
                return abs(left - right) / max(1.0, abs(left), abs(right))

            return compare

        comparisons = {
            column: scaled_error(column)
            for column in COLUMNS[12:]
        }
        bad = reference_data.check(
            committed_rows,
            generated_rows,
            comparisons,
            8e-13,
            {},
            row_key="_reference_id",
        )
        if bad:
            print(f"reference data check failed: {args.data}", file=sys.stderr)
            return 1
        print(f"reference data check passed: {len(rows)} rows")
        return 0

    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(generated)
    print(f"wrote {len(rows)} rows to {DATA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
