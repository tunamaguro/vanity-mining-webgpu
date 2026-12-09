# `naga`: validates WGSL and translates it to SPIR-V / HLSL / MSL / GLSL.
# naga is the shader compiler inside wgpu, so keep this version in step with
# the wgpu version in Cargo.toml to get the same diagnostics.
{
  lib,
  rustPlatform,
  fetchCrate,
}:
rustPlatform.buildRustPackage rec {
  pname = "naga-cli";
  version = "31.0.1";

  src = fetchCrate {
    inherit pname version;
    hash = "sha256-4n5mJuVOGh6Oc0TL6MyW+CaLWI1tgs+U+vfbj9rIuQI=";
  };

  cargoHash = "sha256-irXNMQCdrHHhoUfWdv0bZRxW32RyPtjDa934Herrmfg=";

  meta = {
    description = "Shader translator and validator from the wgpu project";
    homepage = "https://github.com/gfx-rs/wgpu/tree/trunk/naga-cli";
    license = with lib.licenses; [
      mit
      asl20
    ];
    mainProgram = "naga";
  };
}
