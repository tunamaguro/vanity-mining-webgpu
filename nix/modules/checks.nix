{ inputs, ... }:
{
  perSystem =
    {
      config,
      pkgs,
      lib,
      ...
    }:
    let
      package = config.packages.debug;
      inherit (package.passthru) commonArgs cargoArtifacts craneLib;
      src = commonArgs.src;
      checkArgs = commonArgs // {
        inherit cargoArtifacts;
      };
      vulkan = pkgs.callPackage ../vulkan.nix { };
    in
    {
      checks = {
        build = config.packages.default;
        web = config.packages.web;

        clippy-web =
          let
            inherit (config.packages.web.passthru) webArgs cargoArtifacts;
          in
          craneLib.cargoClippy (
            webArgs
            // {
              inherit cargoArtifacts;
              pname = "vanity-web-clippy";
              cargoClippyExtraArgs = "--all-targets -- --deny warnings";
            }
          );

        clippy = craneLib.cargoClippy (
          checkArgs
          // {
            cargoClippyExtraArgs = "--all-targets -- --deny warnings";
          }
        );

        # The sandbox has no GPU, so GPU tests run on Mesa's CPU Vulkan driver (lavapipe).
        test = craneLib.cargoTest (
          checkArgs
          // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            env = checkArgs.env // {
              LD_LIBRARY_PATH = vulkan.libraryPath;
              VK_DRIVER_FILES = vulkan.lavapipe;
              MESA_SHADER_CACHE_DISABLE = "true";
              # Fail instead of skipping if the driver cannot be loaded.
              VANITY_REQUIRE_GPU = "1";
            };
          }
        );

        audit = craneLib.cargoAudit {
          inherit src;
          inherit (commonArgs) pname version;
          advisory-db = inputs.advisory-db;
        };

        deny = craneLib.cargoDeny {
          inherit src;
          inherit (commonArgs) pname version;
        };
      };
    };
}
