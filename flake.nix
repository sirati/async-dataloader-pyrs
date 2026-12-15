{
  description = "async-data-loader - bounded asynchronous preparation pool, Rust loader interface, and PyO3 bindings";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    let
      mkPythonPackage =
        {
          lib,
          python3Packages,
          rustPlatform,
        }:
        python3Packages.buildPythonPackage {
          pname = "async-data-loader";
          version = "0.1.0";
          pyproject = true;
          src = self;
          cargoDeps = rustPlatform.importCargoLock {
            lockFile = "${self}/Cargo.lock";
          };
          nativeBuildInputs = [
            rustPlatform.cargoSetupHook
            rustPlatform.maturinBuildHook
          ];
          dependencies = [ python3Packages.numpy ];
          nativeCheckInputs = [ python3Packages.pytest ];
          checkPhase = ''
            runHook preCheck
            cp -r python/async_ready_pool/tests $TMPDIR/arp-tests
            (cd $TMPDIR && CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider arp-tests)
            runHook postCheck
          '';
          pythonImportsCheck = [ "async_ready_pool" ];

          meta = {
            description = "Bounded asynchronous preparation pool, Rust data-loader interface, bridge IPC, and PyO3 bindings";
            homepage = "https://github.com/sirati/async-dataloader-pyrs";
            license = lib.licenses.asl20;
            platforms = lib.platforms.linux;
          };
        };

      overlay = final: prev: {
        pythonPackagesExtensions = (prev.pythonPackagesExtensions or [ ]) ++ [
          (
            pyFinal: _pyPrev:
            let
              pkg = mkPythonPackage {
                inherit (final) lib rustPlatform;
                python3Packages = pyFinal;
              };
            in
            {
              async-data-loader = pkg;
              async-ready-pool = pkg;
            }
          )
        ];
      };
    in
    {
      overlays.default = overlay;
      lib = {
        inherit mkPythonPackage;
      };
    }
    // flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };
        pythonPkg = mkPythonPackage {
          inherit (pkgs) lib python3Packages rustPlatform;
        };
      in
      {
        packages = {
          default = pythonPkg;
          async-data-loader = pythonPkg;
          async-ready-pool = pythonPkg;
          python = pythonPkg;
          wheel = pythonPkg.dist;
        };

        devShells.default = pkgs.mkShell {
          name = "async-data-loader-dev";
          nativeBuildInputs = with pkgs; [
            rustc
            cargo
            rustfmt
            clippy
            maturin
            pkg-config
          ];
          buildInputs = [
            (pkgs.python3.withPackages (ps: [
              ps.numpy
              ps.pytest
            ]))
          ];
        };
      }
    );
}
