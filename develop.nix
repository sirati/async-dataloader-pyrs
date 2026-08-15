{
  pkgs,
  mlEnv,
  rustToolchain,
  # kache-nix's lib. `withKache` adds the kache package, points RUSTC_WRAPPER at
  # it, and emits a shellHook writing a gitignored .kache.toml. The store goes to
  # .kache-store at the root of this checkout, which keeps it on the same
  # filesystem as target/ -- a reflink cannot cross one, and a store on the wrong
  # filesystem turns every zero-copy restore into a full copy without reporting
  # anything.
  #
  # The rust half of this project is compiled by maturin, which drives cargo, so
  # it goes through the wrapper like any other cargo build.
  kacheLib,
}:

pkgs.mkShell (kacheLib.withKache {inherit (pkgs) kache;} {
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
})
