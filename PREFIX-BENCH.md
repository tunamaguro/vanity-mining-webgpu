# prefix 探索の高速化実験

基準は `29ab53e`。各コミットに切り替え、同じ GPU・バックエンド・パラメータで既存の `bench` を走らせる。各行はそのコミットで有効な変更の全体を示す。

| 実験 | 実装と狙い |
| --- | --- |
| 1. 逆順ループの縮小 | [#40 の 5c](https://github.com/tunamaguro/vanity-mining-webgpu/pull/40#issuecomment-7814255430)。逆元の取り出しと更新、正負の傾きの乗算を 4 パスで 1 か所にまとめ、展開後のコードを小さくする。 |
| 2. 逆順ループの縮小と K30 | 実験 1 に実験 3 を加え、両者が同時に効くか調べる。 |
| 3. K30 | [#36](https://github.com/tunamaguro/vanity-mining-webgpu/pull/36) の中間差共有。Karatsuba の下位積と上位積の差を 2 列に逆符号で使い、体乗算 1 回につき加減算を 9 回減らす。 |
| 4. 二乗の列で判定 | [#39](https://github.com/tunamaguro/vanity-mining-webgpu/pull/39) の区間判定。傾きの二乗を剰余計算の前に調べ、候補が残ったときだけ通常の二乗と照合を行う。 |
| 5. x の下位 8 語の計算を遅延 | 二乗の剰余と表の補正値から x、βx、β²x の上位語の範囲を求める。粗判定の通過後に x 全体を計算する。 |

実験 5 では、桁上げ前の各桁で `x = s + D − P − Q` が成立する。s は傾きの二乗の剰余、D は `fe_sub2_raw` のオフセット、P と Q は中心と表の x 座標。`fe_beta_top_words` の丸め済み係数との内積 S は mod 2³² で線形なので、`S(x) = S(s) + S(D − P) − S(Q)` と分けられる。D の寄与を残すことで判定区間は従来と一致する。次の中心は常に計算する。

## 計測

```sh
cargo run --locked --release -p vanity-core --example bench -- --pattern prefix:zzzzzzzz --threads 262144 --batch 64 --rounds 50 --warmup 2 --seconds 1 --repeat 3 --max-round-ms 900
```

上は RTX 4080 の例。UHD 770 は `--threads 65536 --batch 64 --rounds 2`。過去の DX12 では実験 1 が UHD 770 で +11.53%、RTX 4080 で −7.87% と逆転した。標準 WGSL の `u32` で、複数の GPU とバックエンドで繰り返し改善する方式を優先する。
