"""Regenerate the references in hypergeometric.rs::hyp2f1_small_c_intermediate_range.

Run with Python, mpmath 1.3.0 and SciPy installed. SciPy values are parity
observations only; mpmath at the exact binary64 inputs is the accuracy oracle.
"""

import datetime
import platform

import mpmath as mp
import scipy
from scipy.special import hyp2f1

CASES = [
    (20.0, 20.0, 1e-300, -1e16),
    (250.0, 250.0, 1e-200, -20.0),
    (300.0, 300.0, 1e-250, -10.0),
    (1e-100, 20.0, 0.1, 1.0 - 2.0**-52),
    (1e-300, 160.0, 0.2, 0.99),
    (1e-100, 350.0, 0.1, 0.9),
]

print(f"date={datetime.date.today()} Python={platform.python_version()} "
      f"mpmath={mp.__version__} SciPy={scipy.__version__}")
for args in CASES:
    with mp.workprec(500):
        reference = mp.hyp2f1(*(mp.mpf(x) for x in args))
    with mp.workprec(750):
        checked = mp.hyp2f1(*(mp.mpf(x) for x in args))
        assert abs((reference - checked) / checked) < mp.mpf("1e-100")
    print(f"{args}: mpmath={float(reference):.17e}, SciPy={hyp2f1(*args):.17e}")
