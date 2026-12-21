#!/usr/bin/env python3
"""Check a length-4 in-place cuFFT on CUDA ordinal 0; emit one JSON record on pass."""

import ctypes as c
import json
import math
import os
import subprocess


def check(api, *args):
    status = api(*args)
    if status != 0:
        raise RuntimeError(f"{api.__name__} failed with status {status}")


def main():
    driver = c.CDLL("libcuda.so.1")
    runtime = c.CDLL("libcudart.so.12")
    fft = c.CDLL("libcufft.so.11")
    check(driver.cuInit, 0)
    device, driver_version, cufft_version = c.c_int(), c.c_int(), c.c_int()
    check(driver.cuDeviceGet, c.byref(device), 0)
    name = c.create_string_buffer(256)
    check(driver.cuDeviceGetName, name, len(name), device)
    check(driver.cuDriverGetVersion, c.byref(driver_version))
    check(fft.cufftGetVersion, c.byref(cufft_version))
    check(runtime.cudaSetDevice, 0)

    # Interleaved complex f32: DFT([1, 2, 3, 4]) = [10, -2+2i, -2, -2-2i].
    data = (c.c_float * 8)(1, 0, 2, 0, 3, 0, 4, 0)
    expected = (10, 0, -2, 2, -2, 0, -2, -2)
    buffer = c.c_void_p()
    size = c.c_size_t(c.sizeof(data))
    check(runtime.cudaMalloc, c.byref(buffer), size)
    try:
        plan = c.c_int()
        check(fft.cufftPlan1d, c.byref(plan), 4, 0x29, 1)  # CUFFT_C2C
        try:
            check(runtime.cudaMemcpy, buffer, data, size, 1)  # host to device
            check(fft.cufftExecC2C, plan, buffer, buffer, -1)  # CUFFT_FORWARD
            check(runtime.cudaMemcpy, data, buffer, size, 2)  # device to host (blocking)
        finally:
            check(fft.cufftDestroy, plan)
    finally:
        check(runtime.cudaFree, buffer)

    tolerance = 1e-6
    errors = [abs(a - b) for a, b in zip(data, expected)]
    if not all(math.isfinite(e) and e <= tolerance for e in errors):
        raise ValueError(f"cuFFT mismatch: {list(data)} != {expected}")
    record = {
        "schema": "cufft-device-smoke-v1",
        "host": os.getenv("CUFFT_SMOKE_HOST_LABEL") or "gpu-host",
        "gpu": name.value.decode(),
        "driver_api_version": driver_version.value,
        "cufft_version": cufft_version.value,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "max_abs_error": max(errors),
        "abs_tolerance": tolerance,
    }
    run_label = os.getenv("CUFFT_SMOKE_RUN_LABEL")
    if run_label:
        record["run_label"] = run_label
    print(json.dumps(record))


if __name__ == "__main__":
    main()
