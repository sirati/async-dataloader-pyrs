{
  description = "async-dataloader: Rust-powered PyTorch dataloader via pyo3";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    torch-bin = {
      url = "github:sirati/nix-torch-bin-pascal/feature-py-version-resolve";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # Content-addressed compilation cache, wired as RUSTC_WRAPPER in
    # develop.nix. `follows` so kache is built against this flake's nixpkgs
    # rather than a second copy of it.
    kache = {
      url = "github:sirati/nix-drv-kache";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
      torch-bin,
      kache,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;

      torchPackages = torch-bin.pytorch-packages;

      pkgsFor =
        system:
        import nixpkgs {
          inherit system;
          overlays = [
            rust-overlay.overlays.default
            kache.overlays.default
          ];
          config.allowUnfree = true;
        };

      rustToolchainFor =
        system:
        let
          pkgs = pkgsFor system;
        in
        pkgs.rust-bin.stable.latest.default.override {
          extensions = [
            "rust-src"
            "rust-analyzer"
            "clippy"
          ];
        };

      rustPlatformFor =
        system:
        let
          pkgs = pkgsFor system;
          toolchain = rustToolchainFor system;
        in
        pkgs.makeRustPlatform {
          cargo = toolchain;
          rustc = toolchain;
        };

      src = nixpkgs.lib.cleanSource ./.;

      # The HDL for this project, parameterised per-system with the
      # rust toolchain.  Pass this into concretise's mlPackages.
      hldFor =
        system:
        import ./high-level.nix {
          rustPlatform = rustPlatformFor system;
          inherit src;
        };

      mlResultFor =
        system:
        torchPackages.concretise {
          pkgs = pkgsFor system;
          mlPackages = [
            torchPackages.torch
            (hldFor system)
          ];
          python = "3.13";
          cuda = "12.8";
          torch = "2.10";
          pascal = false;
          allowBuildingFromSource = true;
        };
    in
    {
      packages = forAllSystems (
        system:
        let
          mlResult = mlResultFor system;
        in
        {
          python-package = mlResult.packages."async-dataloader";
          default = mlResult.packages."async-dataloader";
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
          mlResult = mlResultFor system;

          mlEnv = mlResult.extendEnv (
            ps: with ps; [
              pip
              ruff
            ]
          );
        in
        {
          default = import ./develop.nix {
            inherit pkgs mlEnv;
            rustToolchain = rustToolchainFor system;
            kacheLib = kache.lib;
          };
        }
      );

      # Untested: overlay for use with nixpkgs-native torch (source-built).
      # Consumers apply this overlay + rust-overlay to get async-dataloader
      # in their pythonPackages without depending on torch-bin.
      overlays.default = final: prev: {
        pythonPackagesExtensions = (prev.pythonPackagesExtensions or [ ]) ++ [
          (
            python-final: python-prev: {
              async-dataloader = python-final.callPackage ./package.nix {
                rustPlatform =
                  let
                    toolchain = final.rust-bin.stable.latest.default;
                  in
                  final.makeRustPlatform {
                    cargo = toolchain;
                    rustc = toolchain;
                  };
                inherit src;
              };
            }
          )
        ];
      };

      # Export the HDL factory so downstream flakes can include this
      # package in their own concretise calls.
      lib.mkHLD = import ./high-level.nix;
    };
}
