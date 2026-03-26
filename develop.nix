{
  pkgs,
  mlEnv,
  rustToolchain,
}:

pkgs.mkShell {
  packages = [
    mlEnv
    rustToolchain
    pkgs.maturin
    pkgs.pkg-config
  ];

  LIBTORCH_USE_PYTORCH = "1";

  shellHook = ''
    echo "async-dataloader dev shell"
    echo "  Python: $(python --version)"
    echo "  Rust:   $(rustc --version)"
    echo "  Build:  maturin develop --release"
  '';
}
