# Nsight Graphics で RTX 4080 を測る

[共通設定](../SKILL.md) の NVIDIA 用変数を使う。版とアーキテクチャを確認し、各収集に新しい出力先を使う。PIX のキャプチャとは別プロセスで行う。

## 連続負荷

```powershell
New-Item -ItemType Directory "$out\ng" -ErrorAction Stop
& $ng --activity 'GPU Trace Profiler' --exe $bench --dir "$PWD" `
  --args "--threads $threads --pattern $pattern --batch $batch --dispatch-ms 50 --warmup 1 --seconds 3 --repeat 1" `
  --env "WGPU_ADAPTER_NAME=nvidia;WGPU_BACKEND=dx12;WGPU_DX12_COMPILER=$env:WGPU_DX12_COMPILER;" `
  --output-dir "$out\ng" --start-after-submits 16 --max-duration-ms 300 `
  --architecture Ada --metric-set-id 1 --set-gpu-clocks unaltered `
  --real-time-shader-profiler --collect-screenshot 0 --auto-export --trace-timeout 45
```

Present のない bench は submit を起点にする。Throughput Metrics の `BASE_UNLOCKED/GPUTRACE_FRAME.xls` はタブ区切り。SM、FMA Heavy、DRAM、占有率などを確認する。計測窓全体に他の GPU 処理が混じり得るため、行から鍵数を逆算しない。対象終了時の接続エラーはログに残し、保存されたトレース、指標と対象 dispatch の有無を個別に確認する。

## 命令構成と PC サンプル

1. `REPRO_INFO.xls` で Real-Time Shader Profiler の実効値を確認する。2026.4.1 では CLI の指定後も Disabled の場合があった。自動エクスポートに命令構成がなくても保存済みトレースの静的情報は下表の手順で照会できる。
2. 同梱の `ngfx-mcp.exe --profile native --transport stdio --tool-discovery flat-detailed` を MCP クライアントから使う。2026.4.1 のプロトコルは 2026-07-28。対応する操作と引数は server/discover と tools/list で確認する。
3. 動的なサンプルが必要で無効または 0 件なら、次の例で `gpu_trace.launch_session` を実行する。絶対パス、GPU、条件は共通設定に合わせる。前後で同じ開始 submit、期間、サンプル間隔を使う。

```json
{
  "executable": "<bench.exe>",
  "arguments": ["--threads","262144","--pattern","prefix:zzzzzzzz","--batch","64","--dispatch-ms","50","--warmup","1","--seconds","4","--repeat","1"],
  "environment": {
    "WGPU_BACKEND": "dx12",
    "WGPU_ADAPTER_NAME": "nvidia",
    "WGPU_DX12_COMPILER": "C:\\Program Files\\Microsoft PIX\\2612.02\\AgilitySDK\\dxcompiler.dll"
  },
  "hide_console": true,
  "output_dir": "<output_dir>",
  "timeout_ms": 45000,
  "trace_configuration": {
    "trigger": {"type":"submit","submit":20},
    "limit_submits": 2,
    "duration_ms": 85,
    "architectures": [{"architecture":"Ada","metric_set":"Top-Level Triage","real_time_shader_profiler":true}]
  }
}
```

| 順番 | gpu_trace の操作 | 引数と確認箇所 |
|---|---|---|
| 1 | open_trace | path に .ngfx-gputrace、以後は返された trace_id を使用 |
| 2 | get_shader_catalog | device_index 0、query = shaders。type が compute、name が search の shader_index を選ぶ |
| 3 | get_shader_analysis | device_index 0、kind = shader、shader_index を指定、query = instruction_mix。records の count を合算 |
| 4 | get_shader_profile | 同じシェーダーに query = performance。sample_count が正か確認し stall_reasons を取り出す |
| 5 | get_shader_catalog | device_index 0、query = stall_reason_types。type_index で名前を照合 |
| 6 | close_trace | trace_id で閉じる |

- 静的構成は records の count 合計が正で `instruction_mix.total_instruction_count` と一致することを確認。名称が空なら family / operation / pipe の ID の組で比較する。category_index は版をまたぐキーにしない。
- 実効設定の `real_time_shader_profiler`、PC sampling interval、`performance.sample_count`、`periodic_data_dropped` 警告を記録する。sample_count が 0 なら待ち状態は欠測。Math Pipe Throttle、Wait などの比率は Selected を含む全サンプルが分母。欠落時は小差から原因を断定しない。
- 収集の前後で `nvidia-smi --query-gpu=clocks.gr,power.draw --format=csv` を使い、アイドル時と負荷時を確認する。native 収集後に 2,205 MHz に留まった実例がある。元が動的設定と確認できる場合に限り、通常の GPU Trace を `--set-gpu-clocks base` で一度実行して終了後に再確認する方法がある。既存の固定設定を上書きしない。元の状態を確認するまで通常実行の比較を混ぜない。
