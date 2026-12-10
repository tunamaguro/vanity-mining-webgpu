# vanity-mining-webgpu

npub に好きな文字列を含む Nostr の鍵を、GPU で探すツールです。ブラウザで動く Web 版と、コマンドライン版 (`nostr-vanity`) があります。

## Web 版

https://tunamaguro.github.io/vanity-mining-webgpu/

WebGPU に対応したブラウザ (最近の Chrome・Edge・Safari など) で開けば、そのまま探索を始められます。鍵はブラウザの中で作られ、外部には送られません。ページを閉じると秘密鍵は残らないので、見つかった鍵は閉じる前に安全な場所へ控えてください。

## コマンドライン版

### 入手

ビルド済みのバイナリは [Releases](https://github.com/tunamaguro/vanity-mining-webgpu/releases) にあります。対象は Linux・macOS・Windows の x86_64 と aarch64 です。Linux で動かすには Vulkan ドライバ (Mesa など) が必要です。

Nix があれば、ダウンロードせずに実行できます。

```sh
nix run github:tunamaguro/vanity-mining-webgpu#release -- --prefix zap
```

Nix もバイナリも使わない場合は、このリポジトリを clone して `cargo run --release -p vanity-cli -- --prefix zap` のように実行します。

### ダウンロードしたファイルの確認

Releases の各ファイルには、このリポジトリのリリース用ワークフローでビルドされたことを示す署名付きの来歴 (attestation) が付いています。GitHub CLI で次のように確かめられます。

```sh
gh attestation verify nostr-vanity-x86_64-unknown-linux-gnu.tar.gz -R tunamaguro/vanity-mining-webgpu
```

ファイルが壊れていないかだけを見るなら、同じリリースの `SHA256SUMS` と突き合わせます (`sha256sum -c SHA256SUMS --ignore-missing`)。

### 使い方

`nostr-vanity --help` の出力です。

```text
Search for Nostr keys whose npub matches patterns, on the GPU

Usage: nostr-vanity [OPTIONS]

Patterns:
  -p, --pattern <GROUP>  Conditions that must all hold, as kind:text joined by commas.
                         The kinds are prefix, suffix and contains. Repeat --pattern to
                         accept a key that matches any one of the groups
      --prefix <TEXT>    Same as --pattern prefix:TEXT
      --suffix <TEXT>    Same as --pattern suffix:TEXT
      --contains <TEXT>  Same as --pattern contains:TEXT

Options:
  -f, --format <FORMAT>  npub: npub and nsec (default); hex: public and secret key in hex
  -n, --count <N>        Stop after N keys (default 1)
      --threads <N>      GPU threads, each walking its own run of keys (default 65536)
      --batch <N>        Batch size of the GPU search, 1 to 1024. A larger batch takes fewer
                         operations per key but more GPU memory per thread. Without this
                         option the search uses 32, and if it is expected to take more than
                         five minutes, it tries larger batches and keeps the fastest
      --list-adapters    List the GPUs that wgpu can see, and exit
  -h, --help             Print this help
  -V, --version          Print the version

Patterns look at the 58 characters after npub1. They can only use the bech32 characters
qpzry9x8gf2tvdw0s3jn54khce6mua7l (no 1, b, i or o). Upper case is allowed.

The GPU is picked with wgpu's variables, e.g. WGPU_ADAPTER_NAME=nvidia.

Examples:
  nostr-vanity --prefix zap
  nostr-vanity --pattern prefix:zap,suffix:xyz --pattern contains:sats -n 3
  nostr-vanity --suffix 7 --format hex
```

見つかった鍵は stdout に、進捗は stderr に出ます。WSL2 では GPU ドライバの設定が別に要るので、このリポジトリで `nix develop` に入ってから実行してください (詳しくは [DEVELOPMENT.md](DEVELOPMENT.md#wsl2))。

## パターンの書き方

パターンは、npub のうち `npub1` より後ろの 58 文字に当てます。使える文字は bech32 の `qpzry9x8gf2tvdw0s3jn54khce6mua7l` だけで、`1`・`b`・`i`・`o` は npub に現れません。大文字は小文字として扱います。

1 か所だけ例外があります。`npub1` から数えて 52 文字目は公開鍵の最後のビットとそれに続く 0 のビットから決まるので、必ず `q` か `s` になります。そのため、この位置に別の文字を置くことになる `prefix` や `suffix` は、探索を始める前にエラーにします。

条件は AND と OR で組み合わせられます。コマンドラインでは、1 つの `--pattern` の中にカンマ区切りで並べた条件がすべて成り立つ必要があり (AND)、`--pattern` を複数並べると、どれか 1 つに当てはまれば一致です (OR)。`--prefix`・`--suffix`・`--contains` は、条件を 1 つだけ持つ `--pattern` の省略形です。Web 版でも、グループの中が AND、グループ同士が OR という同じ規則です。

## 鍵の安全性

見つかった鍵は、表示する前に CPU で計算し直して、パターンに一致することを確かめています。

複数の鍵を探すとき、1 つ見つけるたびに新しい乱数から探し直します。同じ出発点から探し続けたほうが速そうに見えますが、そうして見つかった鍵どうしは近すぎます。同じ出発点 k から見つかる鍵はどれも λ^a·(k + d) の形 (a は 0・1・2 のどれか、λ は secp256k1 の自己準同型に対応する定数) をしていて、2 つの鍵の d の差は 2^85 未満だからです。片方の秘密鍵が漏れると、もう片方は約 3×2^43 回の計算で求まってしまいます。

## 開発

ビルド、テスト、リリースの手順は [DEVELOPMENT.md](DEVELOPMENT.md) にあります。
