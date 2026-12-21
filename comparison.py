"""Generate the optional, self-contained comparison cell for Device.ipynb."""
import hashlib
import inspect
import json
from pathlib import Path
import subprocess

import numpy as np


def compare_devices(matmul, x, w, threads, port, ssh_host):
    expected = (x.astype(np.int64) @ w).astype(np.int32)
    hashes = {k + "_sha256": hashlib.sha256(a.tobytes()).hexdigest()
              for k, a in zip("xwy", (x, w, expected))}
    reports = {}
    for target, trials in (("CPU", 31), ("GPU", 31), ("GROVE", 5)):
        if target == "GROVE" and not port:
            print("GROVE skipped (PORT unset)")
            continue
        report = {}
        print(f"{target} running...", flush=True)
        try:
            y = matmul(x, w, device=target, threads=threads, port=port,
                       ssh_host=ssh_host, trials=trials, report=report)
        except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            hints = {"CPU": "C compiler", "GPU": "CUDA and CuPy",
                     "GROVE": "bitstream, port and connection"}
            print(f"{target} failed ({type(exc).__name__}). Check {hints[target]}")
            continue
        # The device checks every trial. Independently check the result and
        # the recorded input, weight and output digests across devices.
        if (y.dtype != np.int32 or not np.array_equal(y, expected)
                or any(report[k] != v for k, v in hashes.items())):
            raise ValueError(f"{target} input or output mismatch")
        reports[target] = report

    if not reports:
        raise RuntimeError("No successful measurements")
    print(f"\nLive results {len(x)//4:,} batches  {expected.size:,} verified scores, first {expected[0,0]}")
    print("Median compute time excluding transfers and checks")
    longest = max(r["median_us"] for r in reports.values())
    for target, row in reports.items():
        us = row["median_us"]
        duration = f"{us:9.3f} µs" if us else "below resolution"
        bar = "━" * max(1, round(28 * us / longest)) if us else ""
        print(f"{target:5} {duration}  {len(row['samples_us']):2} trials  {bar}")
        print(f"      {row['hardware']}  |  {row['timer']}")
        if target == "GROVE":
            print("      Board cycles", row["cycles"])
    print("Output SHA-256", hashes["y_sha256"])
    return reports


def gpu_reference(reports, cuda_source, save_to="", read_from=""):
    """Explicit handoff between notebooks. Never merge a reference into live results."""
    signature = hashlib.sha256(cuda_source.encode()).hexdigest()
    if save_to:
        if "GPU" not in reports:
            raise ValueError("No live GPU result to save")
        with Path(save_to).open("x", encoding="utf-8") as out:
            json.dump(dict(kernel_sha256=signature, report=reports["GPU"]), out, indent=2)
        print("Saved GPU result", save_to)
    if read_from:
        data = json.loads(Path(read_from).read_text(encoding="utf-8"))
        row = data["report"]
        live = next(iter(reports.values()))
        keys = ("x_sha256", "w_sha256", "y_sha256", "batch", "outputs")
        if (data["kernel_sha256"] != signature or row["device"] != "GPU"
                or row["timer"] != "CUDA events / INT8 dense"
                or any(row[k] != live[k] for k in keys)):
            raise ValueError("GPU record does not match the workload")
        samples = row["samples_us"]
        if (len(samples) != 31 or not all(type(n) in (float, int) and np.isfinite(n)
                                          and n >= 0 for n in samples)
                or np.median(samples) != row["median_us"]):
            raise ValueError("Invalid GPU trial count, measurement or median")
        print(f"\nArchived reference {row['hardware']} CUDA events"
              f" 31-trial median {row['median_us']:.3f} µs")


def cell():
    return '''#@title B2 Compare available backends
RUN_COMPARISON = False #@param {type:"boolean"}
SAVE_GPU_TO = "" #@param {type:"string"}
GPU_REFERENCE = "" #@param {type:"string"}
import json

''' + inspect.getsource(compare_devices) + "\n" + inspect.getsource(gpu_reference) + '''
comparison_reports = {}
if RUN_COMPARISON:
    comparison_reports = compare_devices(matmul, x, w, THREADS, PORT, SSH_HOST)
    gpu_reference(comparison_reports, CUDA_SOURCE, SAVE_GPU_TO, GPU_REFERENCE)
'''
