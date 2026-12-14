---
name: profile-webgpu
description: Windows 上の vanity-mining-webgpu で GPU 探索性能を調べる。RTX 4080 と UHD 770 の DX12 ベンチ、PIX、Nsight Graphics CLI、instruction mix、PC サンプリング、ルーフライン分析、最適化前後の比較に使う。
---

# WebGPU 探索のプロファイリング

リポジトリ直下の PowerShell で作業する。固定入力の `bench` と同梱の PIX 用プローブを使う。プローブの開始値は bench と同じ公開の固定値から計算する。探索結果を実運用の鍵に使わない。実際の鍵やユーザー入力をキャプチャしない。結果は `target/` 配下に置く。このリポジトリでは、明示的な依頼がなければレポート・CSV・トレースを push しない。PR が依頼されたときは前後の比較表を本文に入れ、コミット対象をパスで限定する。

## 条件を固定する

基準と変更後の SHA、未コミット差分、GPU、ドライバ、ツールの版、コンパイラ、クロック状態を記録する。ベンチとプローブは各版でビルドし直す。次は RTX 4080 の prefix を測る例。版・条件ごとに別の出力先を作る。

```powershell
$skill = "$PWD\.agents\skills\profile-webgpu"
$pix = 'C:\Program Files\Microsoft PIX\2612.02'
$ngDir = 'C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.1\host\windows-desktop-nomad-x64'
$ng = "$ngDir\ngfx.exe"
$env:WGPU_BACKEND = 'dx12'
$env:WGPU_DX12_COMPILER = "$pix\AgilitySDK\dxcompiler.dll"
$env:WGPU_ADAPTER_NAME = 'nvidia'
$threads = 262144
$warmup = 1.5
$batch = 64
$pattern = 'prefix:zzzzzzzz'
$out = "$PWD\target\profile-$(git rev-parse --short HEAD)-$(Get-Date -Format yyyyMMdd-HHmmss-fff)"
New-Item -ItemType Directory -Path $out -ErrorAction Stop
cargo build --locked --release -p vanity-core --example bench
if ($LASTEXITCODE) { throw 'bench build failed' }
$bench = "$out\bench.exe"
Copy-Item target\release\examples\bench.exe $bench
& $bench --threads $threads --batch $batch --pattern $pattern --max-round-ms 900 --warmup $warmup --seconds 1 --repeat 3 2>&1 | Tee-Object "$out\bench.log"
```

- UHD 770 は `intel`、65536 threads、warmup 2 に切り替える。パスとバージョンは実機で確認する。ログの GPU 名とバックエンドが一致することを確認する。Vulkan の確認は別集計とする。
- batch 64 を軸に `prefix:zzzzzzzz`、`suffix:zzzzzz`、`contains:zzzzzzzz`、`suffix:zszzzzzz` を個別に試す。batch の影響は prefix を 32 / 64 / 96 / 128 で比較。長い dispatch は小さい負荷から試す。
- 通常実行、ビルド、プロファイラを重ねず直列で測る。自動調整後の rounds と全試行を保存し、Mkeys/s の中央値と範囲を比較する。小差は順序を変えて再試行する。周波数固定と動的クロックは分ける。

## 目的別の手順

- [PIX とルーフライン](references/pix.md) で 1 dispatch の実行カウンタと帯域を測る。Intel は EU Active、EU Stall、GTI、NVIDIA は warp 命令数、FMA Heavy、DRAM を軸にする。
- [Nsight Graphics](references/nsight.md) で NVIDIA の連続実行、静的命令構成、ワープ状態を取得する。`--real-time-shader-profiler` の実効設定と PC サンプル数の両方を確認する。

## 結果のまとめ方

速度の変化率は `100 × (変更後 / 基準 − 1)`。プロファイラの再生時間は別表にする。割合の変化はポイントで示す。クロック、計測窓、欠測、再生エラー、悪化した条件を併記する。静的命令数、実行命令数/鍵、サンプル比率を混同しない。観測で言える範囲と未検証の原因を分ける。実装を変えた場合、対象 GPU ごとに `VANITY_REQUIRE_GPU=1` で field・search テストと生成 WGSL の一致を確認する。
