{
  lib,
  pkgs,
  stdenv,
  vulkan-loader,
  crane,
  rustToolchainFor,
  profile ? "release",
  dontStrip ? false,
}:
let
  craneLib = crane.overrideToolchain rustToolchainFor;
  rustToolchain = rustToolchainFor pkgs;
  root = ../.;
  src = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      (craneLib.fileset.commonCargoSources root)
      # WGSL shaders are pulled in with include_str!.
      (lib.fileset.fileFilter (file: file.hasExt "wgsl") root)
    ];
  };

  commonArgs = {
    inherit src;
    pname = "vanity-mining-webgpu";
    version = "0.1.0";
    strictDeps = true;
    buildInputs = [ ];
    nativeBuildInputs = [ ];

    env.CARGO_PROFILE = profile;
  };

  cargoArtifacts = craneLib.buildDepsOnly commonArgs;

  mainProgram = "nostr-vanity";
in
craneLib.buildPackage (
  commonArgs
  // {
    inherit cargoArtifacts dontStrip;

    # Tests run explicitly via `checks.test`, not on every package build.
    doCheck = false;

    # wgpu dlopens libvulkan at runtime; make it findable from the Nix store.
    postFixup = lib.optionalString stdenv.hostPlatform.isLinux ''
      patchelf --add-rpath ${lib.makeLibraryPath [ vulkan-loader ]} $out/bin/nostr-vanity
    '';

    passthru = {
      inherit
        cargoArtifacts
        commonArgs
        craneLib
        rustToolchain
        ;
    };

    meta = { inherit mainProgram; };
  }
)
