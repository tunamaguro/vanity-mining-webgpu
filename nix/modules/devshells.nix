{
  perSystem =
    {
      config,
      pkgs,
      lib,
      ...
    }:
    let
      app = config.packages.release;
      naga-cli = pkgs.callPackage ../naga-cli.nix { };
      vulkan = pkgs.callPackage ../vulkan.nix { };
    in
    {
      devShells.default = app.passthru.craneLib.devShell (
        {
          checks = config.checks;
          inputsFrom = [ app ];
          packages = [
            config.treefmt.build.wrapper
            pkgs.cargo-flamegraph
            naga-cli
            pkgs.wgsl-analyzer
            # For trying the web front end without a full `nix build .#web`.
            config.packages.web.passthru.wasmBindgenCli
          ]
          ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux [
            pkgs.vulkan-tools # vulkaninfo
          ];
        }
        // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          shellHook = ''
            export LD_LIBRARY_PATH="${vulkan.libraryPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

            if [ -e /dev/dxg ]; then
              # WSL2: Dozen loads libd3d12.so / libdxcore.so, which Windows mounts here.
              export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/usr/lib/wsl/lib"
              # Use only the Nix drivers: an ICD from the distro is built against
              # the host glibc and may not load into a Nix-built process.
              export VK_DRIVER_FILES="${vulkan.dzn}:${vulkan.lavapipe}"
              # Dozen has not passed the Vulkan conformance tests, so wgpu hides it
              # unless told otherwise, and Mesa prints a warning on every instance.
              export WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1
              export MESA_VK_IGNORE_CONFORMANCE_WARNING=1
            else
              # Keep the system drivers (e.g. /run/opengl-driver on NixOS) and add the CPU one.
              export VK_ADD_DRIVER_FILES="${vulkan.lavapipe}''${VK_ADD_DRIVER_FILES:+:$VK_ADD_DRIVER_FILES}"
            fi
          '';
        }
      );
    };
}
