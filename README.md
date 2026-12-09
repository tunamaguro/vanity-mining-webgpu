# vanity-mining-webgpu

WebGPU (wgpu + WGSL) で、指定したパターンに一致する Nostr の鍵を探すツールです (作成中)。

## 構成

- `crates/vanity-core`: CLI と Web で共有するコア (wgpu、WGSL、エラー型)
- `crates/vanity-cli`: コマンドライン版 `nostr-vanity`。今は wgpu から見える GPU を表示するだけです

## 開発環境

```sh
nix develop            # direnv なら `direnv allow`
cargo run -p vanity-cli
cargo test
naga crates/vanity-core/tests/smoke.wgsl   # WGSL の検証 (出力ファイルを渡すと SPIR-V / HLSL / MSL に変換)
```

devshell には Rust ツールチェーン、`naga` (wgpu と同じ版の WGSL コンパイラ)、`wgsl-analyzer` (LSP)、`vulkaninfo` が入っています。
Vulkan ドライバも nixpkgs の Mesa を使うので、ホストに Vulkan を入れる必要はありません。

アダプタは wgpu の環境変数で切り替えられます。

| 変数 | 例 |
| --- | --- |
| `WGPU_ADAPTER_NAME` | `nvidia`, `intel`, `llvmpipe` (名前の一部) |
| `WGPU_BACKEND` | `vulkan`, `gl` |
| `WGPU_POWER_PREF` | `low` (既定は `high` = 外付け GPU 優先) |
| `RUST_LOG` | `wgpu_hal=debug` (アダプタが見えないときの調査に) |

### WSL2

WSL2 には NVIDIA の Vulkan ドライバがありません。そのため Mesa の Dozen (Vulkan を Direct3D 12 に変換するドライバ) を通して Windows 側の GPU ドライバを使います。devshell は `/dev/dxg` があると次の設定を入れます。

- `VK_DRIVER_FILES`: Dozen と lavapipe (CPU)
- `LD_LIBRARY_PATH` に `/usr/lib/wsl/lib`: Dozen が読む `libd3d12.so` などの置き場所
- `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1`: Dozen は Vulkan の適合テストに通っていないため、wgpu は既定でこれを隠します

`libd3d12core.so` は、Vulkan インスタンスを破棄すると一緒にアンロードされます。その後で GPU を使ったスレッドが終了すると、このライブラリが残した pthread キーのデストラクタが呼ばれて SIGSEGV になります。これを避けるため、`vanity_core::gpu::instance()` は wgpu の `Instance` をプロセスで 1 つだけ作り、最後まで破棄しません。

### Nix のチェック

`nix flake check` はサンドボックス内で GPU のテストを lavapipe (CPU 実装の Vulkan) で実行します。
