`tsci-optimize`: the MINPACK hybrid solver (`fsolve`, `root` with `hybr`) reuses its step and rank-one update
buffers instead of allocating them in every iteration. Small systems solve faster; results are unchanged.
