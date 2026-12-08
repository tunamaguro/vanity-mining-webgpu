{ inputs, ... }:
{
  perSystem =
    { pkgs, ... }:
    let
      mkPackage = import ../toolchain.nix { inherit inputs; };
      app = mkPackage ../build.nix pkgs;
      web = mkPackage ../web.nix pkgs;
      release = app.override {
        profile = "release";
        dontStrip = false;
      };

      debug = app.override {
        profile = "dev";
        dontStrip = true;
      };
    in
    {
      packages = {
        default = debug;
        inherit debug release web;
      };
    };
}
