# 開発

## 構成

- `crates/vanity-core`: CLI と Web で共有するコア (wgpu、WGSL、パターン、エラー型)
- `crates/vanity-cli`: コマンドライン版 `nostr-vanity`
- `crates/vanity-web`: ブラウザ版。Rust 側は wasm-bindgen の薄いラッパーで、画面は `www/` の HTML/JS/CSS

## 開発環境

```sh
nix develop            # direnv なら `direnv allow`
cargo run -p vanity-cli
cargo test
naga crates/vanity-core/tests/smoke.wgsl   # WGSL の検証 (出力ファイルを渡すと SPIR-V / HLSL / MSL に変換)
```

`crates/vanity-core/src/shaders/field_limbs.wgsl` (体の元の 13bit limb 表現と、その加減乗算・逆元・変換) は `tests/fieldgen/` が生成したファイルです (`mod.rs` が加減乗算と変換、`inv.rs` が safegcd の逆元)。生成器を変えたら `VANITY_REGENERATE=1 cargo test --test codegen` で書き直します (ふだんの `cargo test` は、コミットされたファイルが生成器の出力と一致するかを確かめます)。生成器は各値の上限を追って 32bit を超えないことを確かめ、`tests/field.rs` はその上限いっぱいの limb でも試します。`inv.rs` は同じ逆元の手順を CPU でも動かし、WGSL が頼る範囲 (i32 に収まるなど) を assert で確かめます (`inv_steps`)。

速さは `cargo run --release -p vanity-core --example bench -- --sweep` で測ります (`--batch`、`--threads`、`--pattern` などは `examples/bench.rs` の先頭を参照)。CLI と Web が長い探索でバッチサイズを選ぶ手順は `src/tune.rs` にあり、`tests/tune.rs` が速さを模擬した端末で確かめます。`--example fieldbench` は体の乗算だけの速さを比べるためのものです。

devshell には Rust ツールチェーン、`naga` (wgpu と同じ版の WGSL コンパイラ)、`wgsl-analyzer` (LSP)、`vulkaninfo`、`wasm-bindgen` が入っています。
Vulkan ドライバも nixpkgs の Mesa を使うので、ホストに Vulkan を入れる必要はありません。

アダプタは wgpu の環境変数で切り替えられます。

| 変数 | 例 |
| --- | --- |
| `WGPU_ADAPTER_NAME` | `nvidia`, `intel`, `llvmpipe` (名前の一部) |
| `WGPU_BACKEND` | `vulkan`, `gl` |
| `WGPU_POWER_PREF` | `low` (既定は `high` = 外付け GPU 優先) |
| `RUST_LOG` | `wgpu_hal=debug` (アダプタが見えないときの調査に) |
| `VANITY_REQUIRE_GPU` | `1` (GPU が無いときにテストを飛ばさず失敗させる) |

## Web 版

```sh
nix build .#web   # 静的サイトを result/ に作る (wasm、wasm-bindgen が生成する JS、www/ の中身)
nix run .#serve   # それを http://localhost:8000/ で配信 (ポートは引数で変えられます)
```

- WebGPU は https:// か localhost のページでしか使えません
- Rust (wasm) が受け持つのは、GPU での探索、パターンの検査、npub/nsec の符号化だけです。画面、探索ループと時間の計測、乱数 (`crypto.getRandomValues`)、hex の表示は JavaScript (`crates/vanity-web/www/app.js`) です。そのため wasm 版の vanity-core は `os-rng` feature を切っていて、getrandom を含みません
- wasm-bindgen のクレートは `=0.2.127` に固定しています。JS を生成する wasm-bindgen CLI と版が一致している必要があるためです。`nix/web.nix` は Cargo.lock の版に合う `wasm-bindgen-cli_*` を nixpkgs から選び、無ければその旨のエラーで止まります
- main に push すると `.github/workflows/pages.yml` が GitHub Pages に公開します

Nix を通さずに試すときは、devshell の中で次のようにします (`www/pkg` は .gitignore 済み)。

```sh
cargo build --release -p vanity-web --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir crates/vanity-web/www/pkg \
  target/wasm32-unknown-unknown/release/vanity_web.wasm
python3 -m http.server -d crates/vanity-web/www 8000
```

## リリース

Actions タブの「Release」ワークフローを「Run workflow」で手動実行すると、各 OS 向けの CLI (`nostr-vanity-<target>.tar.gz` / `.zip`) と Web 版の静的サイト (`nostr-vanity-web.zip` / `.tar.gz`)、`SHA256SUMS` をビルドし、`yyyy.mm.dd.N` (日本時間の日付。同じ日の 2 回目以降は N が 1, 2, … と増える) のタグで GitHub Release を作ります。実行するブランチは main を選んでください。ほかのブランチで実行すると全ジョブがスキップされます。タグは実行時点の main の最新コミットに付きます。全成果物には署名付きのビルド来歴 (attestation) を付けます。

公開の権限はリポジトリ設定で絞ります。

- Settings > Environments の `release` (初回実行で自動作成されます。先に作っても構いません) で Deployment branches and tags を「Selected branches and tags」にして `main` だけを許可する。必要なら Required reviewers に自分を入れて、公開前に承認を挟む。
- Settings > Rules > Rulesets でタグ向けのルールセットを作り、対象を `*.*.*.*` にして Restrict updates と Restrict deletions を有効にする (Bypass list は空のまま)。
- Settings > General の Releases にある Enable release immutability を有効にし、公開後のタグや添付ファイルを差し替えられないようにする。

## WSL2

WSL2 には NVIDIA の Vulkan ドライバがありません。そのため Mesa の Dozen (Vulkan を Direct3D 12 に変換するドライバ) を通して Windows 側の GPU ドライバを使います。devshell は `/dev/dxg` があると次の設定を入れます。

- `VK_DRIVER_FILES`: Dozen と lavapipe (CPU)
- `LD_LIBRARY_PATH` に `/usr/lib/wsl/lib`: Dozen が読む `libd3d12.so` などの置き場所
- `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1`: Dozen は Vulkan の適合テストに通っていないため、wgpu は既定でこれを隠します

`libd3d12core.so` は、Vulkan インスタンスを破棄すると一緒にアンロードされます。その後で GPU を使ったスレッドが終了すると、このライブラリが残した pthread キーのデストラクタが呼ばれて SIGSEGV になります。これを避けるため、`vanity_core::gpu::instance()` は wgpu の `Instance` をプロセスで 1 つだけ作り、最後まで破棄しません。

## Nix のチェック

`nix flake check` はサンドボックス内で GPU のテストを lavapipe (CPU 実装の Vulkan) で実行します。
Web 版のビルド (`web`) と wasm32 向けの clippy (`clippy-web`) もここに含まれます。ブラウザでの動作確認は含まれません。
