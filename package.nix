{
  lib,
  rustPlatform,
  buildPythonPackage,
  torch,
  src,
}:

buildPythonPackage {
  pname = "async-dataloader";
  version = "0.1.0";
  pyproject = true;

  inherit src;

  cargoDeps = rustPlatform.fetchCargoVendor {
    inherit src;
    hash = lib.fakeHash;
  };

  nativeBuildInputs = [
    rustPlatform.cargoSetupHook
    rustPlatform.maturinBuildHook
  ];

  dependencies = [ torch ];

  env.LIBTORCH_USE_PYTORCH = "1";

  doCheck = false;
}
