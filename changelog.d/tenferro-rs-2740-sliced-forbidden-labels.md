`tenferro-einsum`: require omeco 0.2.7 and pass a sliced einsum's output labels
to its slicer as forbidden slices, replacing the rerun on a network without
output labels under a lowered memory target. Plans for networks where that
rerun happened may slice different labels; the slicer's tie breaking is now
deterministic.
