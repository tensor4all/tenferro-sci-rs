Add `ChebyshevSeriesNd` to `tsci-interpolate` for multi-dimensional fixed-degree tensor-product Chebyshev interpolation on
a box with combined value and gradient evaluation (ported from `FastChebInterp.jl`'s `Jevaluate`), fix an intermediate
overflow in `ChebyshevSeries::derivative` before halving `c'_0`, and reject Chebyshev grid, batch, output and work
buffers whose byte size exceeds `isize::MAX` before sampling or allocating.
