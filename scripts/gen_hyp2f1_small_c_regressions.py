#!/usr/bin/env python3
"""Print the fixed rows for small_c_negative_numerators_keep_original_accuracy.

Run with mpmath and SciPy installed. Inputs are reconstructed from binary64.
The bound is 64 * 2^-52 * (1 + kappa + recurrence_steps).
"""
import datetime
import platform

import mpmath as mp
import scipy
from scipy.special import hyp2f1

CASES = [
    (-14.2746, 12.8641, -5.804065879971913e-18, 0.8715),
    (-16.02536124083801, 19.51850671944829, -1.9221018406169816e-16, 0.7016779337837118),
    (-18.530589431451283, 14.750200543520517, -1.8148920046239397e-20, 0.8943431141132758),
    (-7.808699729804372, 6.50421967375339, 5.131348580999156e-18, 0.8938523639233558),
]

print(f"Python {platform.python_version()}, mpmath {mp.__version__}, "
      f"SciPy {scipy.__version__}, {datetime.date.today()}")
for case in CASES:
    with mp.workdps(100):
        p = list(map(mp.mpf, case))
        reference = mp.hyp2f1(*p)
        kappa = sum(abs(p[j] * mp.diff(
            lambda t: mp.hyp2f1(*(p[:j] + [t] + p[j + 1:])), p[j]
        ) / reference) for j in range(4))
        a, b, c, _ = p
        steps = max(0, -a, -b, a - c, b - c)
        bound = 64 * mp.mpf(2) ** -52 * (1 + kappa + steps)
    with mp.workdps(150):
        assert abs(mp.hyp2f1(*map(mp.mpf, case)) / reference - 1) < mp.mpf('1e-95')
    print(f"({case!r}, {float(reference)!r}, {float(bound)!r}),")
    print(f"  SciPy relative error: {float(abs((hyp2f1(*case) - reference) / reference)):.8e}")
