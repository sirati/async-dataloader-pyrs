# High-level derivation for async-dataloader.
#
# Unlike the HDLs in torch-bin (which resolve version matrices of pre-built
# wheels), this HDL builds from local source via maturin.  It participates
# in the concretise protocol so that it receives the correct torch derivation
# from the resolved dependency set.
#
# The caller must supply `rustPlatform` and `src` at HDL-construction time
# (before passing the HDL to concretise), since those come from the flake's
# rust-overlay, not from concretise.
{
  rustPlatform,
  src,
  version ? "0.1.0",
}:

{ packageName, torch, hldHelpers }:

{
  originType = "github-releases";
  srcOwner = "sirati";
  srcRepo = "async-dataloader-pyrs";

  highLevelDeps = { inherit torch; };

  # Not a wheel matrix — we always have exactly one "version" (our local source).
  getVersions = _cudaLabel: _pyVer: [ version ];

  # No pre-built wheels.
  canBuildBin = _: false;
  buildBin = throw "async-dataloader: no pre-built wheels; use buildSource";

  buildSource =
    {
      pkgs,
      resolvedDeps,
      version,
      ...
    }:
    pkgs.python3Packages.callPackage ./package.nix {
      inherit rustPlatform src;
      torch = resolvedDeps.torch;
    };

  # The package links against libtorch via tch-rs, so it is NOT torch-agnostic.
  torchAgnostic = false;
  cudaAgnostic = false;
}
