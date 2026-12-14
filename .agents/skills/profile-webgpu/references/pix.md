# PIX の 1 dispatch とルーフライン

[共通設定](../SKILL.md) の変数を使う。Windows の性能ログ収集権限を確認し、別のベンチやプロファイラを停止してから測定する。

## プローブを準備する

[同梱の Rust パッケージ](../assets/probe/Cargo.toml) を `target/<計測名>/probe` にコピーする。相対パスで現在の checkout の vanity-core を参照するので、この深さを守る。PIX の版が違う場合はコピー先の src/main.rs で WinPixGpuCapturer.dll の絶対パスを合わせる。キャプチャ DLL は D3D12 デバイス作成前にロードする。

```powershell
Copy-Item -LiteralPath "$skill\assets\probe" -Destination "$out\probe" -Recurse
cargo build --locked --release --manifest-path "$out\probe\Cargo.toml" --target-dir target
if ($LASTEXITCODE) { throw 'probe build failed' }
Copy-Item target\release\pixcap.exe,target\release\stream.exe -Destination $out
& "$out\stream.exe" | Tee-Object "$out\stream.log"
$env:VANITY_BATCH = "$batch"
$rounds = if ($env:WGPU_ADAPTER_NAME -eq 'intel') { 1 } else { [Math]::Round(640 / $batch) }
& "$out\pixcap.exe" "$out\search.wpix" $pattern $threads $rounds 1
if ($LASTEXITCODE -or !(Test-Path "$out\search.wpix")) { throw 'capture failed' }
foreach ($pass in 1,2) {
    & "$pix\pixtool.exe" open-capture "$out\search.wpix" save-event-list "$out\events-$pass.csv" '--counters=*'
    if ($LASTEXITCODE) { Write-Warning "PIX replay $pass failed" }
}
```

更新で依存関係が変わった場合はコピー先だけでロックファイルを更新し、両版での依存差を確認する。プローブは Search::with_batch を固定入力で 5 回進め、次の 1 dispatch を囲む。RTX の rounds は batch 32 / 64 / 96 / 128 で 20 / 10 / 7 / 5、Intel は 1。通常の bench の自動調整値と区別する。

## カウンタの検算

- ログで GPU と DX12、begin / end の成功を確認する。CSV のコンマ後の空白を処理し、Name が Dispatch の行が 1 件で CS Invocations が threads と一致することを確認する。
- 両版で同じ再生回を採用し、再生間の揺れや欠測を記録する。UHD 770 の 65,536 threads では CS Threads Dispatched = 4,096、GTI の両方向、EU Active と EU FPU Pipe Active の整合を確認する。GTI が両方 0 の場合は欠測として再生し直す。GPU Core Clocks ÷ 周波数と GPU Time Elapsed を照合し、別パスの TOP to EOP を代用しない。
- RTX は warp 命令/鍵、ローカルメモリ、レジスタ割当、占有率も見る。PIX の stall / selected は比で、PC サンプルの百分率とは分母が違う。占有率だけで spill と断定しない。

## 計算

`K = threads × rounds × 3 × (2 × batch − 1)` が現在の 1 dispatch の鍵数。探索の実装が変わったら鍵数の定義も確認する。stream は 64 MiB のバッファ 2 本を交互に読み書きし、128 MiB × 64 dispatch を測る。run 0 を除く 8 回の GB/s の中央値 B を実効帯域の目安にする。これは論理転送量でキャッシュの影響を受ける。

| 量 | RTX 4080 | UHD 770 |
|---|---|---|
| 時間 t (ns) | `gpu__time_duration.sum` | GPU Time Elapsed (µs) × 1000 |
| バイト数 D | `dram__bytes.sum` | GTI Read Throughput と Write Throughput の合計（この版の PIX のバイト数） |
| 仕事量 W | `sm__inst_executed_pipe_fmaheavy.sum` | 32 × GPU Core Clocks × EU Active / 100 |
| 同じ時間内の上限 H | 2 × `sm__cycles_elapsed.sum` | 32 × GPU Core Clocks |

- 横軸は `W / D`、縦軸は `W / t`（Gwork/s）。上限は `min(H / t, B × W / D)`、折れ点は `(H / t) / B`。計算側の利用率 `W / H`、帯域比 `D / t / B`、`D / K`、`W / K` も併記する。
- RTX の係数 2 は Ada の FMA Heavy の peak_sustained と PIX のパイプ稼働率で照合する。warp 命令/鍵は `smsp__inst_executed.sum / K`。パイプ名だけから浮動小数点演算とは判断しない。
- UHD の 32 は EU 数。稼働 EU サイクルは整数命令数の代用で、計算側の利用率は定義上 EU Active に等しい。GTI には共有キャッシュの影響もある。両 GPU の仕事量は単位が違うため、GPU ごとに解釈する。
