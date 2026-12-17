# Cerebras SDK (cslc, cs_python, simulator) from the EULA-gated release tarball.
# The tarball cannot be downloaded by Nix; register it once with:
#   nix-store --add-fixed sha256 /path/to/cerebras-sdk.tar.gz
{
  lib,
  stdenvNoCC,
  requireFile,
  makeWrapper,
  apptainer,
}:

stdenvNoCC.mkDerivation {
  pname = "cerebras-sdk";
  version = "2.10.1";

  src = requireFile {
    name = "cerebras-sdk.tar.gz";
    sha256 = "de96a68ef36c59138281f16b1a61d20762acf12c828f0d65ff7195d4ae086698";
    message = ''
      The Cerebras SDK must be downloaded manually (EULA) from
        https://www.cerebras.ai/developers/sdk-request
      then added to the Nix store with:
        nix-store --add-fixed sha256 /path/to/cerebras-sdk.tar.gz
    '';
  };

  nativeBuildInputs = [ makeWrapper ];

  # Flat tarball: wrappers, SIF and the csl-extras tarball at the top level.
  unpackPhase = ''
    runHook preUnpack
    mkdir sdk
    tar --no-same-owner -xzf "$src" -C sdk
    runHook postUnpack
  '';
  sourceRoot = "sdk";

  dontConfigure = true;
  dontBuild = true;
  # The SIF is an opaque container image; leave it untouched.
  dontStrip = true;
  dontPatchELF = true;

  installPhase = ''
    runHook preInstall
    sha256sum --check --quiet sha256sum.txt

    # The upstream wrappers locate the SIF next to themselves via BASH_SOURCE,
    # so they live together in libexec and bin/ holds exec wrappers.
    libexec=$out/libexec/cerebras-sdk
    install -Dm755 -t "$libexec" cslc cs_python csdb cs_readelf sdk_debug_shell
    install -Dm444 -t "$libexec" ./*.sif
    install -Dm444 -t "$out/share/doc/cerebras-sdk" cerebras-software-eula.pdf sdk-gui-LICENSE.txt
    mkdir -p "$out/share/cerebras-sdk"
    tar --no-same-owner -xzf csl-extras-*.tar.gz -C "$out/share/cerebras-sdk"
    ln -s "$out/share/cerebras-sdk"/csl-extras-* "$out/share/cerebras-sdk/csl-extras"

    for tool in cslc cs_python csdb cs_readelf sdk_debug_shell; do
      # sdk_debug_shell binds ''${TMPDIR}; an unset TMPDIR yields an empty --bind.
      makeWrapper "$libexec/$tool" "$out/bin/$tool" \
        --prefix PATH : ${lib.makeBinPath [ apptainer ]} \
        --set-default TMPDIR /tmp
    done
    runHook postInstall
  '';

  # A 3+ GB copy: never worth a substituter round trip.
  preferLocalBuild = true;
  allowSubstitutes = false;

  meta = {
    description = "Cerebras SDK: CSL compiler and WSE simulator (container-hosted)";
    homepage = "https://sdk.cerebras.net";
    license = lib.licenses.unfree;
    platforms = [ "x86_64-linux" ];
    mainProgram = "cslc";
  };
}
