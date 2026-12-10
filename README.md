# vanity-mining-webgpu

指定した文字列を npub に含む Nostr の鍵を、GPU で探すツールです。ブラウザ版とコマンドライン版があります。

## ブラウザ版

https://tunamaguro.github.io/vanity-mining-webgpu/

- WebGPU に対応したブラウザ (最近の Chrome・Edge・Safari など) で開いてください
- 鍵はブラウザの中だけで作られ、どこにも送られません

## コマンドライン版

```sh
nix run github:tunamaguro/vanity-mining-webgpu#release -- --prefix zap
```

ビルド済みのバイナリ (Linux・macOS・Windows の x86_64 / aarch64) は [Releases](https://github.com/tunamaguro/vanity-mining-webgpu/releases) からダウンロードできます。Linux で動かすには Vulkan ドライバ (Mesa など) が要ります。

各ファイルがこのリポジトリのリリース用ワークフローでビルドされたものかは、`gh attestation verify nostr-vanity-x86_64-unknown-linux-gnu.tar.gz -R tunamaguro/vanity-mining-webgpu` のように GitHub CLI で確かめられます。

Nix もバイナリも使わない場合は、このリポジトリで `cargo run --release -p vanity-cli -- --prefix zap` のように実行します。

```sh
nostr-vanity --prefix zap
nostr-vanity --pattern prefix:zap,suffix:xyz --pattern contains:sats -n 3
nostr-vanity --suffix 7 --format hex
```

- 見つかった鍵は stdout に出ます (`--format npub` なら npub/nsec、`--format hex` なら公開鍵/秘密鍵の hex)。進捗は stderr です
- `-n` で探す鍵の数を指定します
- 5 分以上かかりそうな探索では、最初の 10〜20 秒で、その GPU で一番速いバッチサイズを測って選びます (stderr に `batch 128 (timed ...)` のように出ます)。`--batch 32` のように指定すると、その値に固定します
- GPU は `WGPU_ADAPTER_NAME=nvidia` のように名前の一部で選べます。使える GPU は `--list-adapters` で一覧できます
- WSL2 では GPU ドライバの設定が要るので、このリポジトリで `nix develop` に入ってから実行してください
- すべてのオプションは `nostr-vanity --help` で確認できます

## パターン

- パターンは npub の `npub1` より後ろの 58 文字に当てます
- 使える文字は bech32 の `qpzry9x8gf2tvdw0s3jn54khce6mua7l` だけです (`1`・`b`・`i`・`o` は npub に現れません)。大文字は小文字として扱います
- `npub1` から数えて 52 文字目は必ず `q` か `s` なので、そこに別の文字を置くパターンは受け付けません
- 条件は組み合わせられます。グループの中の条件はすべて満たす必要があり (AND)、どれか 1 つのグループに当てはまれば一致です (OR)。コマンドラインでは `--pattern` の中がカンマ区切りの AND で、`--pattern` を複数並べると OR になります。`--prefix` / `--suffix` / `--contains` は条件 1 つだけの `--pattern` の省略形です

## 安全性

- 見つかった鍵は、表示する前に CPU で確かめ直しています
- 複数の鍵を探すときは、鍵ごとに新しい乱数から探し直します。同じ出発点から見つかった鍵どうしは、それぞれに決まった数 (1、λ、λ² のどれか) を掛けると差が 2^85 未満になる関係なので、片方が漏れるともう片方も現実的な計算量で求まってしまうためです

## 開発

開発者向けの情報は [DEVELOPMENT.md](DEVELOPMENT.md) にあります。
