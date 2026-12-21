# /// script
# dependencies = ["numpy==2.3.5"]
# ///
"""Generate small double-precision fixtures: uv run fft_extension_reference.py."""
import numpy as np

print(f"// NumPy {np.__version__}, generated 2026-12-21 by fft_extension_reference.py.")
print('#[allow(clippy::approx_constant, reason = "preserve the NumPy reference values")]')
print("const CASES: &[Case] = &[")
x = np.array([[1, 2], [2+3j, 1-2j], [4-1j, -1j]])
y = np.array([[1., 2.], [2., 1.], [4., -1.]])
for n in (2, 3, 4, 6):
    for norm in ("backward", "forward", "ortho"):
        h = np.fft.hfft(x, n=n, axis=0, norm=norm).flatten(order="F").tolist()
        ih = [(float(z.real), float(z.imag)) for z in np.fft.ihfft(y, n=n, axis=0, norm=norm).flatten(order="F")]
        print(f"    ({n}, FftNorm::{norm.title()}, &{h!r}, &{ih!r}),")
print("];")
