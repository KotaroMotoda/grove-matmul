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
            print("GROVE　未測定（PORT 未設定）")
            continue
        report = {}
        print(f"{target}　測定中…", flush=True)
        try:
            y = matmul(x, w, device=target, threads=threads, port=port,
                       ssh_host=ssh_host, trials=trials, report=report)
        except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            hints = {"CPU": "Cコンパイラ", "GPU": "CUDAとCuPy",
                     "GROVE": "回路、ポートと接続"}
            print(f"{target}　測定失敗（{type(exc).__name__}）{hints[target]}を確認")
            continue
        # The device checks every trial. Independently check the result and
        # the recorded input, weight and output digests across devices.
        if (y.dtype != np.int32 or not np.array_equal(y, expected)
                or any(report[k] != v for k, v in hashes.items())):
            raise ValueError(f"{target} 入出力の照合に失敗しました")
        reports[target] = report

    if not reports:
        raise RuntimeError("測定できた実行先がありません")
    print(f"\n今回の実測　{len(x)//4:,}件　{expected.size:,}得点すべて一致　先頭 {expected[0,0]}")
    print("計算区間の中央値（通信と検算を除く。棒が短いほど短時間）")
    longest = max(r["median_us"] for r in reports.values())
    for target, row in reports.items():
        us = row["median_us"]
        duration = f"{us:9.3f} µs" if us else "分解能未満"
        bar = "━" * max(1, round(28 * us / longest)) if us else ""
        print(f"{target:5} {duration}  {len(row['samples_us']):2}回  {bar}")
        print(f"      {row['hardware']}  |  {row['timer']}")
        if target == "GROVE":
            print("      基板内サイクル", row["cycles"])
    print("共通の出力 SHA-256", hashes["y_sha256"])
    return reports


def gpu_reference(reports, cuda_source, save_to="", read_from=""):
    """Explicit handoff between notebooks. Never merge a reference into live results."""
    signature = hashlib.sha256(cuda_source.encode()).hexdigest()
    if save_to:
        if "GPU" not in reports:
            raise ValueError("今回のGPU測定値がないため保存できません")
        with Path(save_to).open("x", encoding="utf-8") as out:
            json.dump(dict(kernel_sha256=signature, report=reports["GPU"]), out, indent=2)
        print("今回のGPU実測を保存", save_to)
    if read_from:
        data = json.loads(Path(read_from).read_text(encoding="utf-8"))
        row = data["report"]
        live = next(iter(reports.values()))
        keys = ("x_sha256", "w_sha256", "y_sha256", "batch", "outputs")
        if (data["kernel_sha256"] != signature or row["device"] != "GPU"
                or row["timer"] != "CUDA events / INT8 dense"
                or any(row[k] != live[k] for k in keys)):
            raise ValueError("GPU参考記録の計算条件または入出力が異なります")
        samples = row["samples_us"]
        if (len(samples) != 31 or not all(type(n) in (float, int) and np.isfinite(n)
                                          and n >= 0 for n in samples)
                or np.median(samples) != row["median_us"]):
            raise ValueError("GPU参考記録の試行数、測定値または中央値が不正です")
        print(f"\n別枠の参考記録（保存済み）　{row['hardware']}　CUDAイベント"
              f"　31回の中央値 {row['median_us']:.3f} µs")


def cell():
    return '''#@title B2　実行できる機械を続けて測る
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
