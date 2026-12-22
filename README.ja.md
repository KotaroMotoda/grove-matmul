# PythonからCPU・GPU・FPGAで行列積

[English](README.md) · 日本語の実行ガイド

[Colab で開く](https://colab.research.google.com/github/KotaroMotoda/grove-matmul/blob/main/Device.ja.ipynb) → **TARGET を選ぶ → 同じセルの左の ▶**。最初は CPU のままで実行できます。初回の実行確認が出たら内容を確認してください。

- CPU・GPU 単体では各試行のグラフ、CPUとGPU では中央値と時間比を表示します。GPUには「ランタイム」→「ランタイムのタイプを変更」→「T4 GPU」が必要です。
- NumPyの型比較は独立した選択肢です。どのモードも 4,000×16 と 16×8 の行列を掛け、全32,000要素を検算します。
- [発表用](https://colab.research.google.com/github/KotaroMotoda/grove-matmul/blob/main/Live.ja.ipynb) は GROVE・全機種を選ぶと[外部FPGA](https://github.com/KotaroMotoda/grove-fpga)の受付IDを非表示で入力します。[詳細設定版](https://colab.research.google.com/github/KotaroMotoda/grove-matmul/blob/main/Advanced.ja.ipynb) は入力条件やポートを個別に指定する場合に使います。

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

自由にダウンロードして実行してください。GitHub の Code → Download ZIP で展開するか、次のコマンドで取得し、このフォルダで上記の手順を実行します。

```sh
git clone https://github.com/KotaroMotoda/grove-matmul.git
cd grove-matmul
```

記載のシェルコマンドは macOS・Linux・Windows の WSL 用です。Python の実験では [uv](https://docs.astral.sh/uv/) を使うと依存パッケージを一時環境に用意できます。

## 同じ行列積で要素型を変更

TARGET の「NumPyの型比較」、または `python dtype_control.py` で再現できます。形状、値、配置、呼び出しを固定し、INT32とFP32を交互に各31回測定。変換と正解照合は計時外です。[Apple M4の記録](results/dtype_control.json)では中央値は300.250 µsと17.625 µsでした。ライブラリやCPUで結果は変わります。今回の整数範囲で各回32,000要素がINT64の参照値と一致しました。
