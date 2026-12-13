# vanity-mining-webgpu

[English](README.md) | 日本語

npub に好きな文字列を含む Nostr の鍵を、GPU で探すツールです。ブラウザで動く Web 版と、コマンドライン版 (`nostr-vanity`) があります。

## Web 版

https://tunamaguro.github.io/vanity-mining-webgpu/

WebGPU に対応したブラウザ (最近の Chrome・Edge・Safari など) で開けば、そのまま探索を始められます。鍵はブラウザの中で作られ、外部には送られません。ページを閉じると秘密鍵は残らないので、見つかった鍵は閉じる前に安全な場所へ控えてください。

画面は英語と日本語に対応し、ブラウザの言語に合わせて表示します。設定にはスマホ・普通・強力のプリセットがあり、開いた端末に合わせてどれかを選びます。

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
      --batch <N>        Batch size of the GPU search, 1 to 512. A larger batch takes fewer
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

見つかった鍵は stdout に、進捗は stderr に出ます。

## パターンの書き方

パターンは、npub のうち `npub1` より後ろの 58 文字に当てます。使える文字は bech32 の `qpzry9x8gf2tvdw0s3jn54khce6mua7l` だけで、`1`・`b`・`i`・`o` は npub に現れません。大文字は小文字として扱います。

1 か所だけ例外があります。`npub1` から数えて 52 文字目は公開鍵の最後のビットとそれに続く 0 のビットから決まるので、必ず `q` か `s` になります。そのため、この位置に別の文字を置くことになる `prefix` や `suffix` は、探索を始める前にエラーにします。

条件は AND と OR で組み合わせられます。コマンドラインでは、1 つの `--pattern` の中にカンマ区切りで並べた条件がすべて成り立つ必要があり (AND)、`--pattern` を複数並べると、どれか 1 つに当てはまれば一致です (OR)。`--prefix`・`--suffix`・`--contains` は、条件を 1 つだけ持つ `--pattern` の省略形です。Web 版でも、グループの中が AND、グループ同士が OR という同じ規則です。

## 速さ

同じ PC (RTX 4080、Intel UHD 770、Core i7-13700K、Windows 11 の WSL2) で、npub を探すほかのツールと比べました。2026-12-13 に 1 回ずつ測った値で、どのツールも自分で表示する 1 秒あたりの鍵の数 (起動からの累積) です。nostr-vanity は既定の設定のまま 60 秒動かした値、ほかのツールは約 30 秒ずつ動かし、試した設定のうち最も速かった値です。

| ツール | 使ったハード | prefix | suffix | contains |
|---|---|---|---|---|
| nostr-vanity | RTX 4080 (Vulkan、Direct3D 12 経由) | 24.2 G | 20.7 G | 16.5 G |
| nostr-vanity | Intel UHD 770 (Vulkan、Direct3D 12 経由) | 196.0 M | 126.6 M | 189.3 M |
| nostr-vanity | Core i7-13700K (Vulkan、llvmpipe) | 596.2 M | 477.5 M | 431.5 M |
| [rummage](https://github.com/rossbates/rummage) (7cc3f73) | RTX 4080 (CUDA) | 180.1 M | 177.4 M | — |
| [rana](https://github.com/grunch/rana) 0.5.5 | Core i7-13700K (24 スレッド) | 0.814 M | 0.831 M | — |

単位は keys/s で、— はそのツールが対応していないパターンです。パターンは prefix `zzzzzzzzz`、suffix `zszzzzzz`、contains `zzzzzzzz` を使いました。rana は一致したときにしか速さを表示しないので、prefix `zzzzz` と suffix `zzzz` で測りました。rummage はブロック数を 512 (既定) と 1520 (ドキュメントが勧める SM 数の 20 倍) の 2 通りでビルドしました。速かったのは prefix では 1520、suffix では 512 です。

## 鍵の安全性

見つかった鍵は、表示する前に CPU で計算し直して、パターンに一致することを確かめています。

複数の鍵を探すとき、1 つ見つけるたびに新しい乱数から探し直します。同じ出発点から探し続けたほうが速そうに見えますが、そうして見つかった鍵どうしは近すぎます。同じ出発点 k から見つかる鍵はどれも λ^a·(k + d) の形 (a は 0・1・2 のどれか、λ は secp256k1 の自己準同型に対応する定数) をしていて、2 つの鍵の d の差は 2^85 未満だからです。片方の秘密鍵が漏れると、もう片方は約 3×2^43 回の計算で求まってしまいます。

## 開発

ビルド、テスト、リリースの手順は [DEVELOPMENT.md](DEVELOPMENT.md) にあります。
