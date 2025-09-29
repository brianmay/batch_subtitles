{
  description = "DVD Ripping";

  inputs.flake-utils.url = "github:numtide/flake-utils";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;
            # rocmSupport = true;
            cudaSupport = true;
          };
        };

      in
      {
        devShells.default = pkgs.mkShell {
          shellHook = ''
            echo ${pkgs.ctranslate2}
          '';
          packages = [
            pkgs.ffmpeg
            (pkgs.python312.withPackages (
              ps: with ps; [
                whisperx
                srt
              ]
            ))
          ];
        };
      }
    );
}
