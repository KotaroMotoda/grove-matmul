# PythonからCPU・GPU・FPGAで行列積

Community GROVE「工学史から追うプログラミング言語設計」 — 元田 浩太郎

[Colab で開く](https://colab.research.google.com/github/KotaroMotoda/grove-matmul/blob/main/Device.ipynb) → 準備 → 設定でCPU → Bセル。CPUはCコンパイラが必要です。GPUはCUDAとCuPyが使える環境、GROVEは[別途用意する実機](https://github.com/KotaroMotoda/grove-fpga)が必要です。BATCH=1000、FIRST=-6 で32,000出力、先頭−131です。

## 同じCPU上の2種類の書き方

```sh
uv run --python 3.12 --with numpy python p5_control.py
```

matmul と einsum は呼び手が指定します。FP32の同じ行列で出力領域を事前確保し、両方を交互に31回計測します。各回とも全出力を照合します。

## Apple SiliconでCPUとMetalを比較

```sh
clang -O3 -fobjc-arc -framework Foundation -framework Metal paired.m -o /tmp/grove-paired
/tmp/grove-paired
```

同じ16項の積和。表示はCPUループ、GPU内のコマンド、GPU送信から完了待ちまでの順で単位はµs。計時区間の違いに注目してください。

## 手元で試す

参加者の方は自由にダウンロードして実行してください。GitHub の Code → Download ZIP で展開するか、次のコマンドで取得し、このフォルダで上記の手順を実行します。

```sh
git clone https://github.com/KotaroMotoda/grove-matmul.git
cd grove-matmul
```

記載のシェルコマンドは macOS・Linux・Windows の WSL 用です。Python の実験では [uv](https://docs.astral.sh/uv/) を使うと依存パッケージを一時環境に用意できます。
