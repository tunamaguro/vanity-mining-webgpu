# Vulkan pieces for running wgpu on Linux without system-wide drivers.
# Everything comes from nixpkgs, so it matches the glibc the Rust binaries use.
{
  lib,
  stdenv,
  mesa,
  vulkan-loader,
}:
let
  icd = name: "${mesa}/share/vulkan/icd.d/${name}_icd.${stdenv.hostPlatform.uname.processor}.json";
in
{
  # wgpu dlopens libvulkan.so.1 at run time.
  libraryPath = lib.makeLibraryPath [ vulkan-loader ];

  # Mesa "Dozen": Vulkan on top of Direct3D 12. On WSL2 this reaches the
  # Windows GPU driver (NVIDIA, Intel, AMD), which has no native Vulkan driver there.
  dzn = icd "dzn";

  # Mesa lavapipe: Vulkan on the CPU (llvmpipe). Works anywhere, including the Nix sandbox.
  lavapipe = icd "lvp";
}
