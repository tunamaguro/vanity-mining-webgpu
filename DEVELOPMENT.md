# 開発

## 構成

- `crates/vanity-core`: CLI と Web 版が共有するコア (wgpu での探索、WGSL、パターン)
- `crates/vanity-cli`: コマンドライン版 `nostr-vanity`
- `crates/vanity-web`: Web 版。Rust 側は wasm-bindgen の薄いラッパーで、画面は `www/` の HTML・JavaScript・CSS

## 開発環境

```sh
nix develop            # direnv を使うなら `direnv allow`
cargo test
nix fmt
```

devshell には Rust ツールチェーン、`naga` (wgpu と同じ版の WGSL コンパイラ)、`wgsl-analyzer`、`wasm-bindgen` が入っています。Linux では Vulkan ドライバも nixpkgs の Mesa を使い、CPU 実装の lavapipe が必ず加わるので、ホストに Vulkan が無くても GPU のテストを動かせます。

使う GPU は wgpu の環境変数で切り替えます。

| 変数 | 例 |
| --- | --- |
| `WGPU_ADAPTER_NAME` | `nvidia`, `intel`, `llvmpipe` (名前の一部) |
| `WGPU_BACKEND` | `vulkan`, `gl` |
| `RUST_LOG` | `wgpu_hal=debug` (アダプタが見えないときの調査に) |
| `VANITY_REQUIRE_GPU` | `1` (GPU が無いときにテストを飛ばさず失敗させる) |

WSL2 には NVIDIA の Vulkan ドライバが無いので、devshell は `/dev/dxg` を見つけると、Vulkan を Direct3D 12 に変換する Mesa の Dozen を使う設定を入れます。Dozen の都合で、`vanity_core::gpu::instance()` は wgpu の `Instance` をプロセスの終了まで破棄しません。破棄すると、終了するスレッドがアンロード済みの `libd3d12core.so` を呼んで SIGSEGV になるためです。

## 生成するファイル

`crates/vanity-core/src/shaders/` の `field_limbs.wgsl`、`field_mul.wgsl`、`field_mul_int64.wgsl` は `tests/fieldgen/` の生成器が出力したファイルで、手で編集しません。生成器を変えたら `VANITY_REGENERATE=1 cargo test --test codegen` で書き直します。ふだんの `cargo test` は、コミットされたファイルが生成器の出力と一致することを確かめます。

## 速さの計測

```sh
cargo run --release -p vanity-core --example bench -- --sweep
```

オプションは `examples/bench.rs` の先頭にあります。

## Web 版

```sh
nix build .#web   # 静的サイトを result/ に作る
nix run .#serve   # http://localhost:8000/ で配信する
```

WebGPU は https:// か localhost のページでしか動かないので、ファイルを直接開かずにサーバー経由で確かめます。

wasm-bindgen のクレートは、JavaScript を生成する wasm-bindgen CLI と版が一致している必要があるため、`=0.2.127` に固定しています。上げるときは `nix/web.nix` の CLI の版とハッシュも更新します。

main に push すると、`.github/workflows/pages.yml` が GitHub Pages に公開します。

## CI

CI は `nix flake check` を実行します。ビルド、lavapipe を使ったテスト、clippy、`cargo audit`、`cargo deny`、フォーマット、Web 版のビルドが含まれます。ブラウザでの動作確認は含まれないので、Web 版の画面を変えたら `nix run .#serve` で開いて確かめます。

## リリース

`.github/workflows/release.yml` を main で手動実行します (`gh workflow run release.yml --ref main`)。各 OS 向けの CLI と Web 版をビルドし、`SHA256SUMS` と来歴の attestation を付けて、`yyyy.mm.dd.N` (日本時間の日付、N は同じ日の 0, 1, …) のタグで GitHub Release を作ります。タグを手で付ける必要はありません。
