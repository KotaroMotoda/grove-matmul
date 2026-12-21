"""INT8 matrix products on CPU, CUDA or a local/remote GROVE board."""
import ctypes as ct
import hashlib
import io
import re
import shlex
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from bench import C_SOURCE, problem, cpu_info, native
from fpga.uart import multiply
from fpga.colab import InboxPort, pi3_client


TIMER = """
#include <time.h>
static int64_t ticks(void) {
    struct timespec v;
#ifdef __APPLE__
    clock_gettime(CLOCK_MONOTONIC_RAW, &v);
#else
    clock_gettime(CLOCK_MONOTONIC, &v);
#endif
    return (int64_t)v.tv_sec * 1000000000 + v.tv_nsec;
}
int64_t timed(const int8_t *x, const int8_t *w, int32_t *y, int rows, int threads) {
    int64_t t=ticks();
    dense(x,w,y,rows,threads);
    return ticks()-t;
}
"""


def _cpu(x, w, ref, trials, requested=None):
    """Paired nanoseconds per invocation. Alternate thread counts each round."""
    flags = ["cc", "-O3", "-march=native", "-std=c11", "-shared", "-fPIC"]
    threads = [1]
    if platform.system() == "Linux":
        flags.append("-fopenmp")
        if len(os.sched_getaffinity(0)) >= 2:
            threads.append(2)
    if requested is not None:
        if type(requested) is not int or requested not in threads:
            raise ValueError(f"Available CPU thread counts: {threads}")
        threads = [requested]
    with tempfile.TemporaryDirectory() as folder:
        lib = str(Path(folder) / "timer.so")
        subprocess.run(flags + ["-x", "c", "-", "-o", lib], input=C_SOURCE + TIMER,
                       text=True, check=True)
        fn = ct.CDLL(lib).timed
        fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2
        fn.restype = ct.c_int64
        y = np.empty_like(ref)
        ptrs = (x.ctypes.data, w.ctypes.data, y.ctypes.data, len(x))
        times = {t: [] for t in threads}
        for i in range(-4, trials):
            for t in (threads if i % 2 == 0 else threads[::-1]):
                y.fill(-999999)
                start = time.perf_counter_ns()
                ns = fn(*ptrs, t)
                wall = time.perf_counter_ns() - start
                if ns < 0:
                    raise RuntimeError("Invalid CPU clock")
                if not np.array_equal(y, ref):
                    raise ValueError(f"CPU verification failed at {t} threads, trial {i}")
                if i >= 0:
                    times[t].append((ns, wall))
    return y, times


def cpu_trials(x, w, ref):
    return _cpu(x, w, ref, 31)[1]


def board_trials(port, x, w, ref):
    return _board(port, x, w, ref, 5)[1]


# The remote Pi only relays a single binary frame. No benchmark inputs or
# expected results are installed on the host, and no shell interprets the data.
RELAY = """
import serial, sys
request = sys.stdin.buffer.read()
with serial.Serial(sys.argv[1], 1000000, timeout=5, write_timeout=5, exclusive=True) as port:
    port.reset_input_buffer()
    if port.write(request) != len(request):
        raise IOError("short serial write")
    first = port.read(1)
    if first == b'G':
        first += port.read(6 + 128 * int.from_bytes(request[4:6], 'little'))
    sys.stdout.buffer.write(first)
"""


class SSHPort:
    """OpenSSH alias (pre-authenticated) plus the remote USB UART path."""

    def __init__(self, host, port):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host):
            raise ValueError("Use an SSH config alias only")
        if not re.fullmatch(r"/dev/tty(?:USB|ACM)[0-9]+", port):
            raise ValueError("Specify the remote /dev/ttyUSBn or /dev/ttyACMn")
        self.command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                        "-o", "ForwardAgent=no", "-o", "ConnectTimeout=8"]
        if os.getenv("GROVE_SSH_CONFIG"):
            self.command += ["-F", os.environ["GROVE_SSH_CONFIG"]]
        self.command += [host, shlex.join(["python3", "-c", RELAY, port])]

    def write(self, data):
        proc = subprocess.run(self.command, input=data, stdout=subprocess.PIPE,
                              timeout=25, check=True)
        if len(proc.stdout) not in (1, 7 + 128 * int.from_bytes(data[4:6], "little")):
            raise IOError("Unexpected SSH response. Check the board image and serial port.")
        self.response = io.BytesIO(proc.stdout)
        return len(data)

    def read(self, size):
        return self.response.read(size)


def _operands(x, w):
    x, w = np.asarray(x), np.asarray(w)
    if x.dtype != np.int8 or w.dtype != np.int8:
        raise TypeError("X and W must be signed int8")
    if x.ndim != 2 or x.shape[1] != 16 or w.shape != (16, 8):
        raise ValueError("Expected X[m,16] and W[16,8]")
    if not 4 <= len(x) <= 4000 or len(x) % 4:
        raise ValueError("Use 1..1000 groups of 4 rows")
    return np.ascontiguousarray(x), np.ascontiguousarray(w)


def _check(y, expected):
    if y.shape != expected.shape or y.dtype != np.int32 or not np.array_equal(y, expected):
        raise ValueError("Output verification failed")


def _board(port, x, w, expected, trials, details=None):
    if details is None:
        details = {}
    cycles = []
    xb, wb = x.tobytes(), w.tobytes()
    for _ in range(trials):
        raw, count, _ = multiply(port, xb, wb, details=details)
        if not count:
            raise ValueError("Invalid FPGA counter")
        y = np.frombuffer(raw, dtype="<i4").reshape(-1, 8).copy()
        _check(y, expected)
        cycles.append(count)
    return y, cycles


CUDA_SOURCE = """
extern "C" __global__ void dense(const signed char *x, const signed char *w,
                                int *y, int outputs) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= outputs) return;
    int sum = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k)
        sum += (int)x[(i / 8) * 16 + k] * (int)w[k * 8 + (i % 8)];
    y[i] = sum;
}
"""


def _gpu(x, w, expected, trials):
    import cupy as cp
    a, b = cp.asarray(x), cp.asarray(w)
    out = cp.empty(expected.shape, dtype=cp.int32)
    kernel = cp.RawKernel(CUDA_SOURCE, "dense")
    args = (a, b, out, np.int32(out.size))
    grid = ((out.size + 127) // 128,)
    start, end = cp.cuda.Event(), cp.cuda.Event()
    samples = []
    for i in range(-4, trials):
        out.fill(-999999)
        start.record()
        kernel(grid, (128,), args)
        end.record()
        end.synchronize()
        us = cp.cuda.get_elapsed_time(start, end) * 1000
        y = out.get()
        _check(y, expected)
        if i >= 0:
            samples.append(us)
    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return y, samples, name.decode() if isinstance(name, bytes) else str(name)


def matmul(x, w, device="CPU", *, port="", ssh_host="", threads=1, trials=1, report=None):
    """Return the actual INT32 scores. All setup, copies and checks are outside the device timer."""
    if report is not None:
        report.clear()
    x, w = _operands(x, w)
    if type(trials) is not int or not 1 <= trials <= 100:
        raise ValueError("trials must be 1..100")
    expected = (x.astype(np.int64) @ w).astype(np.int32)
    extra = {}
    if device == "CPU":
        y, times = _cpu(x, w, expected, trials, threads)
        samples = [ns / 1000 for ns, _ in times[threads]]
        try:
            model = cpu_info()[0]
        except (OSError, subprocess.CalledProcessError):
            model = platform.machine()
        name = f"{model} / C, {threads} thread(s)"
        timer = ("CLOCK_MONOTONIC_RAW" if platform.system() == "Darwin"
                 else "CLOCK_MONOTONIC") + " / dense"
    elif device == "GPU":
        y, samples, name = _gpu(x, w, expected, trials)
        timer = "CUDA events / INT8 dense"
    elif device == "GROVE":
        if not port:
            raise ValueError("GROVE requires a serial port")
        if ssh_host == "grove-colab":
            with pi3_client() as client, client.open_sftp() as files:
                y, cycles = _board(InboxPort(files, port), x, w, expected, trials, extra)
        elif ssh_host:
            y, cycles = _board(SSHPort(ssh_host, port), x, w, expected, trials, extra)
        else:
            import serial
            with serial.Serial(port, 1000000, timeout=5, write_timeout=5) as link:
                link.reset_input_buffer()
                y, cycles = _board(link, x, w, expected, trials, extra)
        mhz = extra["clock_mhz"]
        samples = [count / mhz for count in cycles]
        extra["cycles"] = cycles
        name = f"GROVE / {extra['engine']}"
        timer = f"FPGA RUN / {mhz} MHz"
    else:
        raise ValueError("Select CPU, GPU or GROVE")
    if report is not None:
        hashes = {k + "_sha256": hashlib.sha256(a.tobytes()).hexdigest()
                  for k, a in zip("xwy", (x, w, y))}
        report.update(device=device, hardware=name, timer=timer, batch=len(x)//4,
                      outputs=y.size, samples_us=samples, median_us=float(np.median(samples)),
                      **hashes, **extra)
    return y


def run_device(target, port_name=""):
    x, w, ref = problem(1000)
    if target == "CPU":
        print(cpu_info()[0])
        data = cpu_trials(x, w, ref)
        for t, values in data.items():
            print(f"C / {t} thread(s)   {np.median(values, axis=0)[0]/1000:.3f} µs   n={len(values)}")
    elif target == "GROVE":
        if not port_name:
            raise ValueError("Set PORT on the host connected to the board. No cached result will be substituted.")
        import serial
        with serial.Serial(port_name, 1000000, timeout=5, write_timeout=5) as port:
            port.reset_input_buffer()
            info = {}
            _, data = _board(port, x, w, ref, 5, info)
        print(f"{info['engine']}   {np.median(data)/info['clock_mhz']:.3f} µs @ {info['clock_mhz']} MHz   n={len(data)}")
    else:
        raise ValueError("Choose CPU or GROVE")
    print("PASS", ref.size, "outputs", hashlib.sha256(ref.tobytes()).hexdigest())
    return data


def software_trials(x, w):
    """Measure Python-call times for NumPy and C on the same CPU."""
    x, w = _operands(x, w)
    expected = (x.astype(np.int64) @ w).astype(np.int32)
    y = np.empty_like(expected)
    with tempfile.TemporaryDirectory() as folder:
        fn, flags = native(folder)
        ptrs = (x.ctypes.data, w.ctypes.data, y.ctypes.data, len(x))
        methods = {"NumPy INT32": lambda: np.matmul(x, w, dtype=np.int32, out=y),
                   "C 1 thread": lambda: fn(*ptrs, 1)}
        if "-fopenmp" in flags and len(os.sched_getaffinity(0)) >= 2:
            methods["C 2 threads"] = lambda: fn(*ptrs, 2)
        times = {key: [] for key in methods}
        names = list(methods)
        for i in range(-4, 31):
            for j in range(len(names)):
                name = names[(i+j) % len(names)]
                run = methods[name]
                y.fill(-999999)
                start = time.perf_counter_ns()
                run()
                ns = time.perf_counter_ns() - start
                _check(y, expected)
                if i >= 0:
                    times[name].append(ns)
    return times
