{
  description = "CS521 project: Rocq SpaDA verification, SpaDA CSL lowering, Cerebras WSE simulator";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        # requireFile marks the tarball itself unfree as well.
        config.allowUnfreePredicate =
          pkg:
          builtins.elem (nixpkgs.lib.getName pkg) [
            "cerebras-sdk"
            "cerebras-sdk.tar.gz"
          ];
      };

      # verif/README.md: Rocq 9.1 + Stdlib (9.0.0 for 9.1); extraction is built
      # with the same OCaml Rocq uses.
      rocq = pkgs.rocqPackages_9_1;
      # spada_bridge.py + SpaDA backend (sibling ../spada checkout) deps;
      # 3.13+ for math.fma in the differential tests.
      python = pkgs.python313.withPackages (ps: [
        ps.lark
        ps.networkx
        ps.numpy
        ps.click
      ]);

      cerebras-sdk = pkgs.callPackage ./nix/cerebras-sdk.nix { };

      proofTools = [
        rocq.rocq-core
        rocq.stdlib
        rocq.rocq-core.ocamlPackages.ocaml
        python
        pkgs.uv
        pkgs.gnumake
      ];

      shellHook = ''
        # Full.mk defaults to .venv/bin/python; use the Nix interpreter instead.
        export PYTHON=${python}/bin/python3
      '';
    in
    {
      packages.${system} = {
        inherit cerebras-sdk;
        default = cerebras-sdk;
      };

      devShells.${system} = {
        # Proofs, extraction, lowering, tests, and cslc/cs_python simulation.
        default = pkgs.mkShell {
          packages = proofTools ++ [
            cerebras-sdk
            pkgs.apptainer
          ];
          shellHook = shellHook + ''
            export CSL_EXTRAS=${cerebras-sdk}/share/cerebras-sdk/csl-extras
          '';
        };
        # Without the EULA-gated SDK (no tarball in the store needed).
        proofs = pkgs.mkShell {
          packages = proofTools;
          inherit shellHook;
        };
      };
    };
}
