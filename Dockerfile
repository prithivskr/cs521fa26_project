# syntax=docker/dockerfile:1
# nixos/nix:2.36.1
FROM docker.io/nixos/nix@sha256:c6d705b3a31501522d4492c4c136d785618a593ea0f30a6be1cbf3e5d8e0fc90 AS base
ENV NIX_CONFIG="experimental-features = nix-command flakes"
WORKDIR /opt/flake
COPY flake.nix flake.lock ./
COPY nix/cerebras-sdk.nix nix/
# Capture the actual dev shell (including setup hooks) once, not on every launch.
RUN nix print-dev-env .#proofs > /etc/compiler-env && \
    echo 'compiler:x:1000:1000:Compiler:/home/compiler:/bin/sh' >> /etc/passwd && \
    echo 'compiler:x:1000:' >> /etc/group
ENTRYPOINT ["/usr/bin/env", "bash", "-c", "source /etc/compiler-env && exec \"$@\"", "compiler"]
CMD ["/nix/var/nix/profiles/default/bin/bash"]

FROM base AS project
WORKDIR /home/compiler
COPY compiler/pyproject.toml compiler/uv.lock compiler/
RUN . /etc/compiler-env && uv sync --project compiler --locked --no-cache --python "$PYTHON"
COPY . .

# This target never consumes the licensed SDK context.
FROM base AS proofs
COPY --from=project --chown=1000:1000 /home/compiler /home/compiler
WORKDIR /home/compiler
ENV HOME=/home/compiler USER=compiler UV_OFFLINE=1
USER 1000:1000

# --build-context sdk=DIR overrides this empty stage. Without it BuildKit
# would interpret an undeclared "sdk" as docker.io/library/sdk:latest.
FROM scratch AS sdk

FROM base AS full
# Select only the archive, not every file in the client's SDK directory.
RUN --mount=type=bind,from=sdk,source=cerebras-sdk.tar.gz,target=/tmp/cerebras-sdk.tar.gz \
    archive=$(nix-store --add-fixed sha256 /tmp/cerebras-sdk.tar.gz) && \
    nix print-dev-env . > /etc/compiler-env && \
    nix-store --delete "$archive"
COPY --from=project --chown=1000:1000 /home/compiler /home/compiler
WORKDIR /home/compiler
ENV HOME=/home/compiler USER=compiler UV_OFFLINE=1
USER 1000:1000
