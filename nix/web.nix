# Static site for the browser version: index.html, main.js, style.css and
# pkg/ (the wasm module plus wasm-bindgen's JS glue). Serve the output as-is.
{
  lib,
  crane,
  rustToolchainFor,
  buildWasmBindgenCli,
  fetchCrate,
  rustPlatform,
}:
let
  craneLib = crane.overrideToolchain rustToolchainFor;
  root = ../.;
  src = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      (craneLib.fileset.commonCargoSources root)
      (lib.fileset.fileFilter (file: file.hasExt "wgsl") root)
    ];
  };
  assets = lib.fileset.toSource {
    root = ../web;
    fileset = lib.fileset.fileFilter (
      file: file.hasExt "html" || file.hasExt "js" || file.hasExt "css"
    ) ../web;
  };

  # Must match the wasm-bindgen version in Cargo.lock.
  wasm-bindgen-cli = buildWasmBindgenCli rec {
    src = fetchCrate {
      pname = "wasm-bindgen-cli";
      version = "0.2.130";
      hash = "sha256-9Og1O/6/VC3sc5hBjoIWBErmLW2UHGMsTQO+6+m/dng=";
    };
    cargoDeps = rustPlatform.fetchCargoVendor {
      inherit src;
      inherit (src) pname version;
      hash = "sha256-j81sUf1m5yXU4FJfGj7GV+hdqVCV8mRmNb0QIsMCjqw=";
    };
  };

  commonArgs = {
    inherit src;
    pname = "vanity-web";
    version = "0.1.0";
    strictDeps = true;
    CARGO_BUILD_TARGET = "wasm32-unknown-unknown";
    cargoExtraArgs = "--locked -p vanity-web";
    doCheck = false;
  };

  cargoArtifacts = craneLib.buildDepsOnly commonArgs;
in
craneLib.mkCargoDerivation (
  commonArgs
  // {
    inherit cargoArtifacts;
    nativeBuildInputs = [ wasm-bindgen-cli ];

    buildPhaseCargoCommand = "cargo build --release $cargoExtraArgs";

    installPhaseCommand = ''
      mkdir -p $out
      cp -r ${assets}/. $out/
      wasm-bindgen --target web --no-typescript --out-dir $out/pkg \
        target/wasm32-unknown-unknown/release/vanity_web.wasm
    '';

    passthru = { inherit wasm-bindgen-cli; };
  }
)
