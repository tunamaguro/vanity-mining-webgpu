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

```sh
nostr-vanity --prefix zap
nostr-vanity --pattern prefix:zap,suffix:xyz --pattern contains:sats -n 3
nostr-vanity --suffix 7 --format hex
```

見つかった鍵は stdout に出ます。`--format npub` (既定) なら npub と nsec、`--format hex` なら公開鍵と秘密鍵の hex です。進捗は stderr に出るので、鍵だけをファイルへ保存できます。`-n` で探す鍵の数を指定します (既定は 1)。

バッチサイズ (GPU の 1 スレッドが 1 回の逆元計算をまとめる鍵の数) は、ふつうは 32 で探します。ただし 5 分以上かかりそうな探索では、序盤にバッチサイズを倍にしながら速さを測り、その GPU で一番速かった値に切り替えます。測っている間も探索は続いているので、その時間は無駄になりません。選んだ結果は stderr に `batch 128 (timed ...)` のように出ます。`--batch 32` のように指定すれば、その値に固定されます。

GPU が複数ある環境では、`WGPU_ADAPTER_NAME=nvidia` のように名前の一部で使う GPU を選べます。見えている GPU は `--list-adapters` で一覧できます。WSL2 では GPU ドライバの設定が別に要るので、このリポジトリで `nix develop` に入ってから実行してください (詳しくは [DEVELOPMENT.md](DEVELOPMENT.md#wsl2))。

ほかのオプションは `nostr-vanity --help` で確認できます。

## パターンの書き方

パターンは、npub のうち `npub1` より後ろの 58 文字に当てます。使える文字は bech32 の `qpzry9x8gf2tvdw0s3jn54khce6mua7l` だけで、`1`・`b`・`i`・`o` は npub に現れません。大文字は小文字として扱います。

1 か所だけ例外があります。`npub1` から数えて 52 文字目は公開鍵の最後のビットとそれに続く 0 のビットから決まるので、必ず `q` か `s` になります。そのため、この位置に別の文字を置くことになる `prefix` や `suffix` は、探索を始める前にエラーにします。

条件は AND と OR で組み合わせられます。コマンドラインでは、1 つの `--pattern` の中にカンマ区切りで並べた条件がすべて成り立つ必要があり (AND)、`--pattern` を複数並べると、どれか 1 つに当てはまれば一致です (OR)。`--prefix`・`--suffix`・`--contains` は、条件を 1 つだけ持つ `--pattern` の省略形です。Web 版でも、グループの中が AND、グループ同士が OR という同じ規則です。

## 鍵の安全性

見つかった鍵は、表示する前に CPU で計算し直して、パターンに一致することを確かめています。

複数の鍵を探すとき、1 つ見つけるたびに新しい乱数から探し直します。同じ出発点から探し続けたほうが速そうに見えますが、そうして見つかった鍵どうしは近すぎます。同じ出発点 k から見つかる鍵はどれも λ^a·(k + d) の形 (a は 0・1・2 のどれか、λ は secp256k1 の自己準同型に対応する定数) をしていて、2 つの鍵の d の差は 2^85 未満だからです。片方の秘密鍵が漏れると、もう片方は約 3×2^43 回の計算で求まってしまいます。

## 開発

ビルド、テスト、リリースの手順は [DEVELOPMENT.md](DEVELOPMENT.md) にあります。
