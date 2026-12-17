#!/usr/bin/env bash
# Prepare execution dependencies on the hosted runner before GPU allocation.
#
# Ported from tensor4all/tenferro-rs scripts/ci/prepare_gpu_execution_payload.sh
# (commit 0409858e3). tenferro-sci-rs runs no cuTENSOR or PJRT test, so the
# cuTENSOR redistributable and the jax/cuDNN/nvcc wheels are dropped: the
# payload is cargo, cargo-nextest and the CUDA 12.6/12.8 runtime trees (which
# carry cuFFT).
set -euo pipefail
payload="$PWD/runtime-payload"
mkdir -p "$payload/bin"
cp "$(rustup which cargo)" "$payload/bin/cargo"
cp "$(command -v cargo-nextest)" "$payload/bin/cargo-nextest"
cuda_tree_ready() {
  local root="$1" lib
  test -f "$root/.seed-complete" || return 1
  for lib in nvrtc cublas cusolver cusparse cufft; do
    local candidates=("$root"/lib64/lib"${lib}".so*)
    test -s "${candidates[0]}" || return 1
  done
  python3 scripts/ci/check_cuda_headers.py --cuda-root "$root"
}
for runtime in 12.6 12.8; do
  sdk_root="$TENFERRO_CI_CACHE_ROOT/cuda-runtime-$runtime"
  if ! cuda_tree_ready "$sdk_root"; then
    bash scripts/ci/install_cuda_runtime_tree.sh "$runtime" "$sdk_root"
    cuda_tree_ready "$sdk_root"
  fi
  transfer="$PWD/runtime-sdk-$runtime"
  mkdir -p "$transfer"
  tar --zstd -cf "$transfer/sdk.tar.zst" -C "$sdk_root" .
  (cd "$transfer"; sha256sum sdk.tar.zst > sdk.sha256; split -n 5 -d -a 2 sdk.tar.zst sdk.part; rm sdk.tar.zst)
  for part in 00 01 02 03 04; do
    mkdir "$transfer/$part"
    mv "$transfer/sdk.part$part" "$transfer/$part/"
  done
  mv "$transfer/sdk.sha256" "$transfer/00/"
done
transfer="$PWD/runtime-common"
mkdir -p "$transfer"
tar --zstd -cf "$transfer/runtime.tar.zst" -C "$payload" .
(cd "$transfer"; sha256sum runtime.tar.zst > runtime.sha256; split -n 5 -d -a 2 runtime.tar.zst runtime.part; rm runtime.tar.zst)
for part in 00 01 02 03 04; do
  mkdir "$transfer/$part"
  mv "$transfer/runtime.part$part" "$transfer/$part/"
done
mv "$transfer/runtime.sha256" "$transfer/00/"
