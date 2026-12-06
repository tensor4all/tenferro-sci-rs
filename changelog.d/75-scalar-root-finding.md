`tsci-optimize` now provides resumable scalar root solvers for bisection,
Brent's `brentq` and `brenth`, Ridder, TOMS 748, Newton, secant, Halley, and
fixed-point iteration. Each solver has an ask/tell state and a closure driver;
`root_scalar` dispatches from a typed configuration. SciPy 1.16.3 callback
fixtures and an independent two-precision mpmath root validate the methods.
Endpoint callback counts follow SciPy's C solvers, and finite symmetric
extreme brackets are bisected without overflowing the first midpoint.
