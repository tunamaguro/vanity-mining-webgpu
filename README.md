# vanity-mining-webgpu

English | [日本語](README.ja.md)

A tool that searches on the GPU for Nostr keys whose npub contains text of your choice. It comes as a web version that runs in the browser and a command-line version (`nostr-vanity`).

## Web version

https://tunamaguro.github.io/vanity-mining-webgpu/

Open it in a browser that supports WebGPU (recent Chrome, Edge, Safari and others) and start searching. Keys are made inside the browser and never sent anywhere. The secret key is not kept once the page is closed, so copy any key you find somewhere safe before closing it.

The page is in English and Japanese, following the browser's language. Its settings come in presets for a phone, a standard device and a powerful GPU, and the page picks one from the device it is opened on.

## Command-line version

### Getting it

Prebuilt binaries are on the [Releases](https://github.com/tunamaguro/vanity-mining-webgpu/releases) page, for x86_64 and aarch64 on Linux, macOS and Windows. On Linux it needs a Vulkan driver (such as Mesa).

With Nix, you can run it without downloading anything:

```sh
nix run github:tunamaguro/vanity-mining-webgpu#release -- --prefix zap
```

Without Nix or a binary, clone this repository and run it with `cargo run --release -p vanity-cli -- --prefix zap`.

### Verifying a download

Every file on the Releases page has a signed provenance attestation showing that it was built by this repository's release workflow. Check it with the GitHub CLI:

```sh
gh attestation verify nostr-vanity-x86_64-unknown-linux-gnu.tar.gz -R tunamaguro/vanity-mining-webgpu
```

To check only that a file is intact, compare it with the `SHA256SUMS` of the same release (`sha256sum -c SHA256SUMS --ignore-missing`).

### Usage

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
      --threads <N>      GPU threads, each walking its own run of keys. Without this option
                         the search starts at 65536, and if it is expected to take more than
                         five minutes, it also tries more threads and keeps the fastest
      --batch <N>        Batch size of the GPU search, 1 to 512. A larger batch takes fewer
                         operations per key but more GPU memory per thread. Without this
                         option the search uses 64, and if it is expected to take more than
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

Found keys go to stdout, progress to stderr.

## Patterns

Patterns are matched against the 58 characters after `npub1`. Only the bech32 characters `qpzry9x8gf2tvdw0s3jn54khce6mua7l` can appear there (no `1`, `b`, `i` or `o`). Upper case is treated as lower case.

There is one exception. The 52nd character after `npub1` comes from the last bit of the public key followed by zero bits, so it is always `q` or `s`. A `prefix` or `suffix` that would put any other character there is rejected before the search starts.

Conditions can be combined with AND and OR. On the command line, all conditions inside one `--pattern`, separated by commas, must hold (AND), and with several `--pattern` options a key matches if it satisfies any one of them (OR). `--prefix`, `--suffix` and `--contains` are shorthands for a `--pattern` with a single condition. The web version follows the same rule: AND within a group, OR between groups.

## Performance benchmark

Speed comparison when run on WSL2. The patterns were prefix `zzzzzzzzz`, suffix `zszzzzzz` and contains `zzzzzzzz`.

| Tool | Hardware | prefix [keys/s] | suffix [keys/s] | contains [keys/s] |
|---|---|---|---|---|
| nostr-vanity | RTX 4080 (Vulkan, Dozen) | 24.2 G | 20.7 G | 16.5 G |
| nostr-vanity | Intel UHD 770 (Vulkan, Dozen) | 196.0 M | 126.6 M | 189.3 M |
| nostr-vanity | Core i7-13700K (Vulkan, llvmpipe) | 596.2 M | 477.5 M | 431.5 M |
| [rummage](https://github.com/rossbates/rummage) (7cc3f73) | RTX 4080 (CUDA) | 180.1 M | 177.4 M | — |
| [rana](https://github.com/grunch/rana) 0.5.5 | Core i7-13700K | 0.814 M | 0.831 M | — |

## Development

Build, test and release instructions are in [DEVELOPMENT.md](DEVELOPMENT.md) (Japanese).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](./LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](./LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

## Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
