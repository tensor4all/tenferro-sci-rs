`tenferro-krylov`: add `KrylovOperator::record`, which records a linear operator `A(θ)·x` written
with tenferro traced operations once, with symbolic shapes, and `KrylovOperator::check_inputs`,
which checks concrete inputs against the recording. No solver takes a recorded operator yet (#3).
