# Timing boundaries in heterogeneous matrix multiplication

[![Verify](https://github.com/KotaroMotoda/grove-matmul/actions/workflows/verify.yml/badge.svg)](https://github.com/KotaroMotoda/grove-matmul/actions/workflows/verify.yml) · [Cite this software](CITATION.cff) · [Japanese guide](README.ja.md)

One Python function dispatches the same integer matrix product to a compiled C loop, a CUDA kernel or an external FPGA. It checks every output against a wider integer reference and records the clock used by each backend. Two additional FP32 experiments isolate API choice and the cost of waiting for GPU completion.

## Backend contract

```python
import numpy as np
from device import matmul

x = np.arange(64, dtype=np.int8).reshape(4, 16)
w = np.ones((16, 8), dtype=np.int8)
report = {}
y = matmul(x, w, device="CPU", threads=1, trials=7, report=report)
print(y.shape, report["timer"], report["median_us"])
```

[matmul](device.py) takes 4–4,000 rows in multiples of four and a shared 16 × 8 matrix. Both operands must be signed INT8. Results are INT32. A report contains hardware identification, individual samples, median time and input/output digests. Backend failures surface as errors.

| Device | Measured interval | Additional requirement |
|---|---|---|
| CPU | Around the native dense loop | C compiler with OpenMP on Linux |
| GPU | Between CUDA events | CUDA-capable NVIDIA GPU and matching CuPy |
| GROVE | On-board execution cycles divided by the configured clock | [FPGA image](https://github.com/KotaroMotoda/grove-fpga), pyserial and a local port |

These measurements exclude setup, host transfers and verification. They compare implementations, including their execution strategies. They cannot predict application response time on their own.

## Two FP32 controls

On an Apple M4, [the paired Metal implementation](paired.m) uses the same 16-term dot product source on one CPU thread and one GPU thread per output. Shared buffers are already populated and the command buffer is encoded before the clock starts.

| Groups of four rows | CPU loop | GPU execution | GPU commit through completion |
|---:|---:|---:|---:|
| 1,000 | 227.333 µs | 17.375 µs | 360.375 µs |
| 100,000 | 23,031.584 µs | 886.875 µs | 1,447.750 µs |

At 1,000 groups, including the host wait reverses the ranking. The GPU intervals overlap. [Individual trials](results/paired.json) follow four warmups and alternate execution order across 31 trials.

A separate [NumPy control](p5_control.py) uses the same 4,000 × 16 and 16 × 8 FP32 arrays with preallocated output. On M4 with NumPy 2.5.5 and Accelerate, the [median Python call](results/p5_control.json) took 17.916 µs for matmul and 322.125 µs for einsum with optimization disabled. The caller selected these APIs. This comparison does not isolate the library's internal dispatch decisions.

## Run the checks

Use Python 3.12 and a native C compiler. [Open the self-contained notebook in Colab](https://colab.research.google.com/github/KotaroMotoda/grove-matmul/blob/main/Device.ipynb) or run locally.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python p5_control.py
```

On Apple Silicon with Metal and the Command Line Tools installed, reproduce the paired experiment separately.

```sh
clang -O3 -fobjc-arc -framework Foundation -framework Metal paired.m -o /tmp/paired
/tmp/paired
```

Keep raw samples and record the CPU model, numerical library, power state and thread settings. CI checks correctness on CPU. GPU and FPGA measurements require their respective hardware.

## Independent evaluation

[Report a reproduction](https://github.com/KotaroMotoda/grove-matmul/issues/new?template=reproduction.md) with backend, timer, input shape and dtype, thread count, warmups and all trial times. Results that disagree with the baseline are welcome. Include the commit ID and the exact command so that others can repeat the comparison.

[Contribution guide](CONTRIBUTING.md) · [MIT license](LICENSE) for the original code · [Software citation](CITATION.cff) by Kotaro Motoda

## Matched dtype experiment

[Japanese notebook](https://colab.research.google.com/github/KotaroMotoda/grove-matmul/blob/main/Device.ja.ipynb) · [Raw timings](results/dtype_control.json)

Run `python dtype_control.py` to compare INT32 and FP32 using the same NumPy matmul call, values, shapes and C order. Each path gets four warmups and 31 trials in alternating order, with conversion and output allocation outside the timer. Every trial checks 32,000 values against an INT64 reference. The small integral inputs make the results exactly representable in FP32. The timings include NumPy dispatch and depend on the CPU and library build.
