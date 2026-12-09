# vanity-mining-webgpu

WebGPU (wgpu + WGSL) で、指定したパターンに一致する Nostr の鍵を探すツールです (作成中)。

## 構成

- `crates/vanity-core`: CLI と Web で共有するコア (wgpu、WGSL、パターン、エラー型)
- `crates/vanity-cli`: コマンドライン版 `nostr-vanity`
- `crates/vanity-web`: ブラウザ版。Rust 側は wasm-bindgen の薄いラッパーで、画面は `www/` の HTML/JS/CSS

## 使い方

```sh
cargo run --release -p vanity-cli -- --prefix zap
cargo run --release -p vanity-cli -- --pattern prefix:zap,suffix:xyz --pattern contains:sats -n 3
cargo run --release -p vanity-cli -- --suffix 7 --format hex
```

- パターンは npub の `npub1` より後ろの 58 文字に当てます。`--pattern` の中はカンマ区切りの AND で、`--pattern` を複数並べると OR になります。`--prefix` / `--suffix` / `--contains` は条件 1 つだけの `--pattern` の省略形です
- 使える文字は bech32 の `qpzry9x8gf2tvdw0s3jn54khce6mua7l` だけです (`1`・`b`・`i`・`o` は npub に現れません)。大文字は小文字として扱います
- 見つかった鍵は stdout に出ます (`--format npub` なら npub/nsec、`--format hex` なら公開鍵/秘密鍵の hex)。進捗などは stderr です
- `-n` で複数の鍵を探すと、鍵ごとに新しい乱数から探し直します。同じ出発点から見つかった鍵どうしは差が 2^85 未満で、片方が漏れるともう片方も現実的な計算量で求まってしまうためです
- 速度の目安 (WSL2 + Dozen): RTX 4080 で約 600 万鍵/秒、Intel の内蔵 GPU で約 24 万鍵/秒。まだ高速化 (バッチ逆元など) をしていない素朴な実装です
- WSL2 ではドライバの設定が devshell に入っているので、`nix develop` の中で実行してください

## Web 版

```sh
nix build .#web   # 静的サイトを result/ に作る (wasm、wasm-bindgen が生成する JS、www/ の中身)
nix run .#serve   # それを http://localhost:8000/ で配信 (ポートは引数で変えられます)
```

- WebGPU を使うので、最近の Chrome・Edge・Safari で開いてください。WebGPU は https:// か localhost のページでしか使えません
- パターンの考え方は CLI と同じです (グループの中は AND、グループどうしは OR)。パターンと設定は URL のクエリに入るので、そのままブックマークや共有ができます
- Rust (wasm) が受け持つのは、GPU での探索、パターンの検査、npub/nsec の符号化だけです。画面、探索ループと時間の計測、乱数 (`crypto.getRandomValues`)、hex の表示は JavaScript (`crates/vanity-web/www/app.js`) です。そのため wasm 版の vanity-core は `os-rng` feature を切っていて、getrandom を含みません
- 鍵はブラウザの中だけで作られ、どこにも送られません。CLI と同じく、鍵ごとに新しい乱数から探し直します
- 速度の目安: RTX 4080 で約 540 万鍵/秒 (CLI の約 9 割)
- wasm-bindgen のクレートは `=0.2.127` に固定しています。JS を生成する wasm-bindgen CLI と版が一致している必要があるためです。`nix/web.nix` は Cargo.lock の版に合う `wasm-bindgen-cli_*` を nixpkgs から選び、無ければその旨のエラーで止まります

Nix を通さずに試すときは、devshell の中で次のようにします (`www/pkg` は .gitignore 済み)。

```sh
cargo build --release -p vanity-web --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir crates/vanity-web/www/pkg \
  target/wasm32-unknown-unknown/release/vanity_web.wasm
python3 -m http.server -d crates/vanity-web/www 8000
```

### GitHub Pages

`.github/workflows/pages.yml` は main への push (または手動実行) で `nix build .#web` を実行し、できたサイトを GitHub Pages に公開します。
有効にするには、リポジトリの Settings → Pages で Source を「GitHub Actions」にしておく必要があります。
公開先は `https://<ユーザー名>.github.io/<リポジトリ名>/` で、ページ内のパスはすべて相対なのでこのサブディレクトリでもそのまま動きます。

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
Web 版のビルド (`web`) と wasm32 向けの clippy (`clippy-web`) もここに含まれます。ブラウザでの動作確認は含まれません。
