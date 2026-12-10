# 開発

## 構成

Cargo のワークスペースで、クレートは 3 つです。

- `crates/vanity-core`: CLI と Web 版が共有するコア。wgpu での探索、WGSL のシェーダ、パターン、エラー型を持ちます
- `crates/vanity-cli`: コマンドライン版 `nostr-vanity`
- `crates/vanity-web`: Web 版。Rust 側は wasm-bindgen の薄いラッパーで、画面は `www/` の HTML・JavaScript・CSS です

## 開発環境

開発環境は Nix の devshell で揃えます。

```sh
nix develop            # direnv を使うなら `direnv allow`
cargo run -p vanity-cli -- --prefix zap
cargo test
```

devshell には、Rust ツールチェーン、`naga` (wgpu と同じ版の WGSL コンパイラ)、`wgsl-analyzer` (LSP)、`wasm-bindgen`、Linux では `vulkaninfo` が入っています。Linux では Vulkan ドライバも nixpkgs の Mesa を使い、CPU で動く lavapipe が必ず加わるので、ホストに Vulkan を入れなくても GPU のテストを動かせます。

WGSL は、`naga crates/vanity-core/tests/smoke.wgsl` のように単体で検証できます。出力ファイルも渡すと、SPIR-V・HLSL・MSL に変換した結果を見られます。

## GPU の選び方

使うアダプタは wgpu の環境変数で切り替えます。

| 変数 | 例 |
| --- | --- |
| `WGPU_ADAPTER_NAME` | `nvidia`, `intel`, `llvmpipe` (名前の一部) |
| `WGPU_BACKEND` | `vulkan`, `gl` |
| `WGPU_POWER_PREF` | `low` (既定は `high` = 外付け GPU 優先) |
| `RUST_LOG` | `wgpu_hal=debug` (アダプタが見えないときの調査に) |
| `VANITY_REQUIRE_GPU` | `1` (GPU が無いときにテストを飛ばさず失敗させる) |

GPU が見つからない環境では、GPU を使うテストは失敗せずに飛ばされます。CI のように GPU のテストを必ず通したい場面では、`VANITY_REQUIRE_GPU=1` を付けます。

## 有限体の演算を生成する WGSL

`crates/vanity-core/src/shaders/field_limbs.wgsl` は手で書いたファイルではなく、`tests/fieldgen/` の生成器が出力したものです。WGSL には 64bit 整数が無いので、体の元を 13bit の limb に分けて持ち、加減乗算・逆元・表現の変換をすべて 32bit の演算で組み立てています。このとき、どの演算の途中でも値が 32bit を超えないようにしなければなりません。超えても上位ビットが黙って落ちるだけで、結果が少しずれるまで誰も気付かないので、この条件を手書きのコードで保ち続けるわけにはいきません。

生成器は、各 limb の値が取りうる上限を追いかけて、32bit に収まることを確かめながらコードを出します。`fieldgen/mod.rs` が加減乗算と変換を、`fieldgen/inv.rs` が safegcd による逆元を受け持ちます。`inv.rs` は同じ逆元の手順を CPU でも動かし、WGSL 側が前提にしている範囲 (i32 に収まるなど) を assert で確かめます (`inv_steps`)。`tests/field.rs` は、上限いっぱいの limb を入力にしたときの結果も検証します。

生成器を変えたら、`VANITY_REGENERATE=1 cargo test --test codegen` でファイルを書き直します。ふだんの `cargo test` は、コミットされたファイルが生成器の出力と一致することだけを確かめます。

## 速さの計測

探索の速さは `cargo run --release -p vanity-core --example bench -- --sweep` で測ります。`--sweep` はスレッド数を 2^12 から倍にしながら測ります。`--batch`、`--threads`、`--pattern` などのオプションは `examples/bench.rs` の先頭に書いてあります。体の乗算だけの速さを比べたいときは `--example fieldbench` を使います。

一番速いバッチサイズは GPU によって違います。RTX 4080 では 128 が 32 より 15% ほど速い一方、Intel UHD 770 では 32 が一番速いので、名前から決め打ちはせず、探索中に実測して選びます。この手順は `src/tune.rs` にあり、CLI と Web 版の両方が使います。`tests/tune.rs` は、速さを模擬した端末でこの選び方を検証します。

## Web 版

```sh
nix build .#web   # 静的サイトを result/ に作る (wasm、wasm-bindgen が生成する JS、www/ の中身)
nix run .#serve   # それを http://localhost:8000/ で配信する (ポートは引数で変えられる)
```

WebGPU は https:// か localhost のページでしか使えないので、ファイルを直接開くのではなく、このようにサーバー経由で開きます。

Rust (wasm) が受け持つのは、GPU での探索、パターンの検査、npub と nsec の符号化だけです。画面、探索ループと時間の計測、乱数 (`crypto.getRandomValues`)、hex の表示は JavaScript (`crates/vanity-web/www/app.js`) で書いています。乱数をブラウザ側で用意するので、wasm 版の vanity-core は `os-rng` feature を外してビルドし、getrandom を含みません。

wasm-bindgen のクレートは `=0.2.127` に固定しています。JavaScript のグルーコードを生成する wasm-bindgen CLI と、クレートの版が一致していないと動かないためです。`nix/web.nix` は Cargo.lock の版に合う `wasm-bindgen-cli_*` を nixpkgs から選び、見つからなければその旨のエラーで止まります。wasm-bindgen を上げるときは、`nix/web.nix` の CLI の版とハッシュも合わせて更新します。

Nix のビルドを通さずに試すときは、devshell の中で次のようにします (`www/pkg` は .gitignore 済み)。

```sh
cargo build --release -p vanity-web --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir crates/vanity-web/www/pkg \
  target/wasm32-unknown-unknown/release/vanity_web.wasm
python3 -m http.server -d crates/vanity-web/www 8000
```

main に push すると、`.github/workflows/pages.yml` が `nix build .#web` の結果を GitHub Pages に公開します。

## WSL2

WSL2 には NVIDIA の Vulkan ドライバがありません。そこで、Vulkan を Direct3D 12 に変換する Mesa のドライバ Dozen を通して、Windows 側の GPU ドライバを使います。devshell は `/dev/dxg` があるとき、次の設定を入れます。

- `VK_DRIVER_FILES`: Dozen と lavapipe (CPU)。ディストリビューションのドライバはホストの glibc 向けにビルドされていて、Nix でビルドしたプロセスに読み込めないことがあるので使いません
- `LD_LIBRARY_PATH` に `/usr/lib/wsl/lib`: Dozen が読む `libd3d12.so` などは、Windows がここにマウントします
- `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1`: Dozen は Vulkan の適合テストに通っていないため、wgpu は既定でこれを隠します

この構成には、プロセスの終わり際に落ちる問題が 1 つあります。`libd3d12core.so` は Vulkan インスタンスを破棄すると一緒にアンロードされますが、このライブラリは pthread キーのデストラクタを残していきます。そのため、インスタンスを破棄したあとで GPU を使ったスレッドが終了すると、もう存在しないコードが呼ばれて SIGSEGV になります。これを避けるため、`vanity_core::gpu::instance()` は wgpu の `Instance` をプロセスで 1 つだけ作り、最後まで破棄しません。

## CI とチェック

`nix flake check` が CI で実行するチェックの全体です。Rust のビルドとテスト、clippy (警告はエラー扱い)、`cargo audit` と `cargo deny`、フォーマット (rustfmt・mdformat・taplo・nixfmt)、Web 版のビルド (`web`) と wasm32 向けの clippy (`clippy-web`) が含まれます。テストはサンドボックスの中で lavapipe を使って GPU の部分まで動かし、`VANITY_REQUIRE_GPU=1` で GPU のテストが飛ばされないようにしています。ブラウザでの動作確認は含まれないので、Web 版の画面を変えたら `nix run .#serve` で開いて確かめます。

フォーマットは `nix fmt` で揃えられます。

## リリース

リリースは `.github/workflows/release.yml` を手動で実行して作ります。Actions タブから実行するか、GitHub CLI で `gh workflow run release.yml --ref main` とします。タグを手で付ける必要はありません。

ワークフローは次の順に進みます。

1. 各 OS 向けの CLI をビルドし、`nostr-vanity-<target>.tar.gz` (Windows は `.zip`) にまとめます。アーカイブには README.md も入ります
1. Web 版の静的サイトを `nix build .#web` でビルドし、`nostr-vanity-web.zip` と `.tar.gz` にまとめます
1. 期待したファイルがそろっていて、それ以外が混ざっていないことを確かめてから、`SHA256SUMS` を作ります
1. `SHA256SUMS` に載ったすべてのファイルに、`actions/attest` で署名付きの来歴 (SLSA build provenance) を付けます
1. `yyyy.mm.dd.N` のタグで GitHub Release を作ります。日付は日本時間で、N はその日の最初のリリースが 0、2 回目以降は 1、2、… と増えます。タグは実行時点の main のコミットに付きます

main 以外のブランチから実行すると、すべてのジョブが飛ばされます。公開するジョブ (`release`) は GitHub の environment `release` の中で動くので、公開の可否はその environment の保護ルールにも従います。

リリースのビルドは、CLI も Web 版もキャッシュを使わずに一からビルドします。Nix はキャッシュから復元したストアの中身を署名の確認なしに信用するので、キャッシュが汚染されると、それがそのままリリースに入りうるためです。同時に 2 つ実行すると同じタグを選びうるので、2 つめは 1 つめが終わるまで待ちます。

利用者がダウンロードしたファイルを確かめる方法は、README の「ダウンロードしたファイルの確認」に書いてあります。
