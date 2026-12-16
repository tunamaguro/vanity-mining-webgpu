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
      # Shaders are pulled in with include_str! / include_wgsl!.
      (lib.fileset.fileFilter (file: file.hasExt "wgsl") root)
      # The orbit benchmark table is pulled in with include!.
      ../crates/vanity-core/src/orbit_table.in
    ];
  };

  commonArgs = {
    inherit src;
    pname = "vanity-mining-webgpu";
    inherit ((lib.importTOML ../Cargo.toml).workspace.package) version;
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

    # Not the default members, which include fieldgen: its binary is for development only.
    cargoExtraArgs = "--locked -p vanity-cli";

    # Tests run explicitly via `checks.test`, not on every package build.
    doCheck = false;

    # wgpu dlopens libvulkan at run time; make it findable from the Nix store.
    postFixup = lib.optionalString stdenv.hostPlatform.isLinux ''
      patchelf --add-rpath ${lib.makeLibraryPath [ vulkan-loader ]} $out/bin/${mainProgram}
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
