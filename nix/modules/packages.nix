{ inputs, ... }:
{
  perSystem =
    { pkgs, lib, ... }:
    let
      mkPackage = import ../toolchain.nix { inherit inputs; };
      app = mkPackage pkgs;
      release = app.override {
        profile = "release";
        dontStrip = false;
      };

      debug = app.override {
        profile = "dev";
        dontStrip = true;
      };

      # The static site for browsers (WebGPU).
      web = pkgs.callPackage ../web.nix { app = release; };

      serve = pkgs.writeShellApplication {
        name = "serve-web";
        runtimeInputs = [ pkgs.python3 ];
        text = ''
          port="''${1:-8000}"
          echo "Serving ${web} on http://localhost:$port/ (Ctrl-C to stop)"
          exec python3 -m http.server "$port" --bind 127.0.0.1 --directory ${web}
        '';
      };
    in
    {
      packages = {
        default = debug;
        inherit debug release web;
      };

      apps.serve = {
        type = "app";
        program = lib.getExe serve;
        meta.description = "Serve the web front end on http://localhost:8000/";
      };
    };
}
