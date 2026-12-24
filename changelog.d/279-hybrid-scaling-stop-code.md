`tsci-optimize`: the MINPACK hybrid solver (`fsolve`, `root` with `hybr`) now follows MINPACK in two places.
A Jacobian column that becomes zero after the first Jacobian no longer raises its variable scale to 1, so such
runs can take a different path and end with a different `x`, call count, status and `success`. When several stop
tests hold at once, the highest code is reported (5 over 4 over 3 over 2) instead of the lowest.
