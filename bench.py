"""GROVE: self-contained CPU benchmark for local Python and hosted notebooks."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np


def samples(start, count):
    i = np.arange(count, dtype=np.uint32) + np.uint32(start)
    a = i * np.uint32(1664525) + np.uint32(1013904223)
    return (((a ^ (a >> 16)) * np.uint32(2246822519)) >> 28).astype(np.int8) - 8


def problem(n):
    x = samples(0, n * 64).reshape(-1, 16)
    w = samples(0x80000000, 128).reshape(16, 8)
    ref = np.einsum("ik,kj->ij", x, w, dtype=np.int64)
    if ref[0, 0] != -131:
        raise ValueError("unexpected test vector")
    return x, w, ref.astype("<i4")


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


C_SOURCE = """
#include <stdint.h>
void dense(const int8_t *restrict x, const int8_t *restrict w,
           int32_t *restrict y, int rows, int threads) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
#endif
    for (int i=0; i<rows; ++i) {
        int32_t a[8] = {0};
        for (int k=0; k<16; ++k)
            for (int j=0; j<8; ++j)
                a[j] += x[i*16+k] * w[k*8+j];
        for (int j=0; j<8; ++j) y[i*8+j] = a[j];
    }
}
"""


def native(folder):
    lib = Path(folder) / "dense.so"
    flags = ["cc", "-O3", "-march=native", "-std=c11", "-shared", "-fPIC"]
    if platform.system() == "Linux":
        flags.append("-fopenmp")
    subprocess.run(flags + ["-x", "c", "-", "-o", str(lib)],
                   input=C_SOURCE, text=True, check=True)
    fn = ct.CDLL(str(lib)).dense
    fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_int]
    fn.restype = None
    return fn, flags


def cpu_info():
    if platform.system() == "Linux":
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        props = dict(line.split(":", 1) for line in lines if ":" in line)
        model = next((v.strip() for k, v in props.items() if k.strip() == "model name"), platform.machine())
        features = next((v.split() for k, v in props.items() if k.strip() in ("flags", "Features")), [])
        return model, features
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(), []
    return platform.machine(), []


def measure(batch, trials, fn, threads, gpu):
    x, w, ref = problem(batch)
    y = np.empty_like(ref)
    ptrs = (x.ctypes.data, w.ctypes.data, y.ctypes.data, len(x))
    xf, wf, yf = x.astype(np.float32), w.astype(np.float32), np.empty(y.shape, dtype=np.float32)
    # Each entry has a callable, a reset and a readback, only the callable is timed.
    methods = {
        "numpy_i8_i32": (lambda: np.matmul(x, w, dtype=np.int32, out=y), y.fill, lambda: y),
        "numpy_f32": (lambda: np.matmul(xf, wf, out=yf), yf.fill, lambda: yf),
    }
    for t in threads:
        methods[f"c_i8_i32_t{t}"] = (lambda t=t: fn(*ptrs, t), y.fill, lambda: y)
    if gpu:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        a, b = torch.from_numpy(xf).cuda(), torch.from_numpy(wf).cuda()
        out = torch.empty(y.shape, device="cuda", dtype=torch.float32)

        def reset(value):
            out.fill_(value)
            torch.cuda.synchronize()

        def launch():
            torch.mm(a, b, out=out)
            torch.cuda.synchronize()

        methods["cuda_f32_resident"] = (launch, reset, lambda: out.cpu().numpy())
    times = {key: [] for key in methods}
    keys = list(methods)
    for i in range(-4, trials):
        for j in range(len(keys)):
            name = keys[(i + j) % len(keys)]
            run, reset, read = methods[name]
            check = i in (-4, trials - 1)
            if check:
                reset(-999999)
            start = time.perf_counter_ns()
            run()
            elapsed = time.perf_counter_ns() - start
            if check:
                np.testing.assert_array_equal(read(), ref, err_msg=name)
            if i >= 0:
                times[name].append(elapsed)
    result = {"batch": batch, "outputs": ref.size, "x_sha256": digest(x),
              "w_sha256": digest(w), "y_sha256": digest(ref), "methods": {}}
    for name, values in times.items():
        p50, p95, p99 = np.percentile(values, [50, 95, 99]) / 1000
        print(f"{batch:>6}  {name:<20} {p50:10.2f} {p95:10.2f} {p99:10.2f}  PASS")
        result["methods"][name] = dict(p50_us=float(p50), p95_us=float(p95),
                                        p99_us=float(p99), ns=values)
    return result


def benchmark(sizes=(1, 10, 100, 1000, 10000, 100000), trials=31, gpu=False):
    if not sizes or not all(1 <= n <= 100000 for n in sizes) or trials < 1:
        raise ValueError("sizes 1..100000 and positive trials required")
    cpu, features = cpu_info()
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    with tempfile.TemporaryDirectory() as folder:
        fn, flags = native(folder)
        threads = [1]
        if "-fopenmp" in flags and available > 1:
            threads.append(min(available, 8))
        info = dict(cpu=cpu, features=features, available_cpus=available, os=platform.system(),
                    cc=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
                    flags=flags, python=platform.python_version(), numpy=np.__version__,
                    trials=trials, warmups=4, dataset="grove-v1", timer="host call to ready, resident inputs")
        if gpu:
            import torch
            info.update(cuda=torch.cuda.get_device_name(), torch=torch.__version__)
        print(cpu, flags)
        print(" batch  implementation           p50 μs     p95 μs     p99 μs")
        rows = [measure(n, trials, fn, threads, gpu) for n in sizes]
        return {"environment": info, "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = benchmark(gpu=args.cuda)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
