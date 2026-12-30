{
  description = "A very basic flake";

  inputs = {
    nixpkgs.url = "https://channels.nixos.org/nixpkgs-unstable/nixexprs.tar.zst";
    self.submodules = true;
  };

  outputs = inputs: {
    packages = builtins.mapAttrs (
      system: pkgs:
      let
        dnest4 = pkgs.python3Packages.buildPythonPackage rec {
          pname = "dnest4";
          version = "0.2.4";
          src = pkgs.fetchPypi {
            inherit pname version;
            sha256 = "sha256-7BZFMkE1mcRZaa2MIKg+LJUEocqUO8Nsfpv7W2cTU4c=";
          };

          build-system = with pkgs.python3Packages; [
            setuptools
            cython
            numpy
          ];

          dependencies = with pkgs.python3Packages; [
            numpy
            matplotlib
          ];

          pyproject = true;

          postPatch = ''
            sed -i -E \
              -e 's/PyArray_(DATA|NDIM|DIM)\(([A-Za-z_][A-Za-z0-9_]*)([,)])/PyArray_\1((PyArrayObject*)\2\3/g' \
              -e 's/NPY_(IN|OUT|INOUT)_ARRAY/NPY_ARRAY_\1_ARRAY/g' \
              python/dnest4/PyModel.h
          '';
        };

        apps = {
          AMORPH = pkgs.stdenv.mkDerivation {
            pname = "AMORPH";
            version = "0.1.0";
            src = ./.;

            nativeBuildInputs = with pkgs; [
              cmake
            ];

            dontUseCmakeConfigure = true;

            preBuild = ''
              rm -rf dist
            '';

            buildPhase = ''
              runHook preBuild
              make
              runHook postBuild
            '';

            installPhase = ''
              install -Dm755 dist/AMORPH $out/bin/AMORPH
            '';
          };

          AMORPH-utils = pkgs.python3Packages.buildPythonPackage {
            pname = "pyamorph";
            version = "0.2.0";
            pyproject = true;
            src = ./.;

            build-system = [ pkgs.python3Packages.setuptools ];

            dependencies = with pkgs.python3Packages; [
              numpy
              matplotlib
              dnest4
              pandas
              pyyaml
            ];

            meta.mainProgram = "AMORPH-postprocess";

          };
        };

      in
      apps
      // {
        install = pkgs.symlinkJoin {
          name = "AMORPH-all-components";

          paths = builtins.attrValues apps;
        };
        default = apps.AMORPH;
      }
    ) inputs.nixpkgs.legacyPackages;

    devShells = builtins.mapAttrs (system: pkgs: {
      default = pkgs.mkShell {
        packages = with pkgs; [
          cmake
        ];
      };
    }) inputs.nixpkgs.legacyPackages;
  };
}
