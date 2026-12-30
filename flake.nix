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
        apps = {

          AMORPH = pkgs.stdenv.mkDerivation {
            pname = "AMORPH";
            version = "0.1.0";
            src = ./.;

            nativeBuildInputs = with pkgs; [
              cmake
            ];

            dontUseCmakeConfigure = true;

            buildPhase = ''
              runHook preBuild
              make
              runHook postBuild
            '';

            installPhase = ''
              install -Dm755 dist/AMORPH $out/bin/AMORPH
            '';
          };
        };

      in
      {
        AMORPH = AMORPH;
        default = AMORPH;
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
