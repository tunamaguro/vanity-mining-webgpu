# vanity-mining-webgpu

WebGPU で Nostr の鍵 (npub / nsec) から、指定したパターンに一致するものを探すツールです。
同じ Rust コアと WGSL シェーダを、コマンドライン版 (Vulkan / Metal / DX12) とブラウザ版 (WebGPU) の両方で使います。

- 対象: npub (bech32) または hex の x-only 公開鍵
- 一致方法: 前方一致・後方一致・部分一致。複数指定するとすべてを満たす鍵を探します
- 出力: npub / nsec / hex 公開鍵 / hex 秘密鍵
- GPU が見つけた鍵は毎回 CPU (k256) で再計算して確認してから表示します

## CLI

```sh
cargo run --release -p vanity-cli -- --prefix abc            # npub1abc... を探す
cargo run --release -p vanity-cli -- --suffix xyz -n 3       # 末尾が xyz の鍵を 3 つ
cargo run --release -p vanity-cli -- --prefix ab --contains nostr
cargo run --release -p vanity-cli -- --format hex --prefix 0000 --json
```

`nix build` でも `result/bin/nostr-vanity` が作られます。主なオプションは次の通りです (`--help` で全一覧)。

| オプション | 説明 |
| --- | --- |
| `-p, --prefix` | 前方一致。npub では `npub1` の後ろから比較します (`npub1` を付けても構いません) |
| `-s, --suffix` | 後方一致。npub ではチェックサム 6 文字を含む末尾と比較します |
| `-c, --contains` | 部分一致 |
| `-f, --format` | `npub` (既定) または `hex` |
| `-n, --count` | 見つける件数 (既定 1) |
| `--threads`, `--batch` | GPU の並列度とバッチ幅の調整 |
| `--json` | 結果を JSON Lines で出力 |

npub に使える文字は `023456789acdefghjklmnpqrstuvwxyz` だけです (`1`, `b`, `i`, `o` は bech32 に存在しません)。
1 文字増えるごとに探索量は npub で 32 倍、hex で 16 倍になります。

## Web

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <Cargo.lock の wasm-bindgen と同じ版>
./web/build.sh
python3 -m http.server -d web 8080   # http://localhost:8080 を WebGPU 対応ブラウザで開く
```

Nix では `nix build .#web` で、そのまま配信できるサイト一式が `result/` にできます。
`main` への push で `.github/workflows/pages.yml` が同じものを GitHub Pages にデプロイします (リポジトリの Settings → Pages で Source を「GitHub Actions」にしておく必要があります)。鍵はブラウザ内でのみ生成され、外部には送信されません。

## 仕組み

1. CPU が安全な乱数で基点となる秘密鍵 `k` を選び、GPU の各スレッドに `k + t·2^64` の公開鍵を配ります。
1. 各スレッドは中心点 `P` から `P ± jG` (`j = 1..batch`) を、モンゴメリのバッチ逆元で逆元 1 回にまとめて計算します。
1. GLV 自己準同型 `(x, y) → (βx, y) = λ·(x, y)` を使い、乗算 1 回ずつで別の鍵 2 つ分の x 座標も調べます。
1. x 座標を bech32 (必要な場合はチェックサムまで) または hex に変換して GPU 上で比較し、ヒットしたスレッド番号とオフセットだけを CPU に返します。
1. CPU が秘密鍵を復元し、公開鍵を計算し直してパターンを再確認します。

## 開発

```sh
cargo test --release          # GPU が無い環境では GPU テストはスキップされます
cargo clippy --all-targets -- -D warnings
cargo clippy -p vanity-web --target wasm32-unknown-unknown -- -D warnings
```

`crates/vanity-core/tests/gpu.rs` は、GPU が調べたのと同じ鍵の集合を CPU で列挙し、ヒットした鍵の集合が完全に一致することを確かめます。
GPU の無い Linux では Mesa の lavapipe (`mesa-vulkan-drivers`) で実行できます。

## 構成

- `crates/vanity-core`: パターン、bech32、鍵、wgpu を使った探索と WGSL シェーダ (`src/search.wgsl`)
- `crates/vanity-cli`: コマンドライン版 (`nostr-vanity`)
- `crates/vanity-web`: wasm-bindgen によるブラウザ向けバインディング
- `web/`: ブラウザ版の UI
