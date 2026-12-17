# Proof-gated kernel compilation for Cerebras WSE-3

Give the agentic compiler a Rocq specification of a computation and how its data
is distributed across processing elements (PEs). The agent proposes a SpaDA
kernel and a proof. Rocq checks the proof **before** the compiler lowers the
kernel to Cerebras Software Language (CSL), builds it and measures it on the
WSE-3 simulator.

The [four recorded runs](artifacts/README.md) include the specifications,
proofs, compiled programs, simulator measurements and unsuccessful candidates.
You can inspect or replay them without paying for another model run.

| Goal | Docker target | Model credentials |
| --- | --- | --- |
| [Recheck a saved kernel and proof](artifacts/README.md#recheck-a-saved-proof) | `proofs` | No |
| [Generate a new kernel and proof](#run-the-agentic-compiler) | `proofs` with `--proof-only` | Yes |
| [Generate, build and optimize for cycles](artifacts/README.md#run-a-new-search) | `full` | Yes |
| [Simulate a saved binary](artifacts/README.md#run-the-saved-binaries) or rebuild it | `full` | No |

## Docker

Run the **host** commands from the repository root on Linux x86-64 with Docker
and BuildKit. No host Nix installation or Cerebras hardware is required.
The [Dockerfile](Dockerfile) captures the pinned Nix environment and installs the
locked Python dependencies, including SpaDA, at build time. Choose one image.

### Proofs only

No SDK download, special devices or relaxed security settings are needed.

```bash
docker build --target proofs -t spada-compiler:proofs .
mkdir -p output/work
docker run --rm -it \
  -v "$PWD/artifacts:/home/compiler/artifacts:ro" \
  -v "$PWD/output:/home/compiler/output" \
  -v "$PWD/output/work:/home/compiler/compiler/.work" \
  spada-compiler:proofs
```

<details>
<summary>Publish your own SDK-free image</summary>

Set `DOCKERHUB_USER` to your Docker Hub username. These commands publish only
the `proofs` target built above.

```bash
docker login
docker tag spada-compiler:proofs "$DOCKERHUB_USER/spada-compiler:proofs"
docker push "$DOCKERHUB_USER/spada-compiler:proofs"
```

</details>

### Full SDK and simulator

If licensed to use the Cerebras SDK, pull the [prebuilt full image](https://hub.docker.com/r/adhiadhiadhi/slop-compiler):

```bash
image=adhiadhiadhi/slop-compiler:latest
docker pull "$image"
```

<details>
<summary>Build the full image locally instead</summary>

Request the [Cerebras SDK 2.10.1](https://www.cerebras.ai/developers/sdk-request).
Put the unopened archive in a directory **by itself** as `cerebras-sdk.tar.gz`.
Replace `/path/to/sdk-directory` with that directory, not the archive path.
BuildKit transfers the archive (about 3.4 GB) as a separate build context;
[Nix checks its hash](nix/cerebras-sdk.nix). No SDK mount is needed at runtime.

```bash
image=spada-compiler:full
docker build --target full --build-context sdk=/path/to/sdk-directory \
  -t "$image" .
```

</details>

Do not redistribute the full image without written permission from Cerebras.

The SDK launches Apptainer inside Docker. Use a trusted host and trusted inputs:
the simulator needs user namespaces, `/dev/fuse` and the relaxed sandbox settings
below. Omit the AppArmor option on hosts without AppArmor.

```bash
mkdir -p output/work
docker run --rm -it --device /dev/fuse \
  --security-opt seccomp=unconfined --security-opt systempaths=unconfined \
  --security-opt apparmor=unconfined \
  -v "$PWD/artifacts:/home/compiler/artifacts" \
  -v "$PWD/output:/home/compiler/output" \
  -v "$PWD/output/work:/home/compiler/compiler/.work" \
  "$image"
```

### Inside either container

Both commands open Bash in `/home/compiler` as UID/GID `1000:1000`, with Rocq,
OCaml, Python and `uv` ready. **Do not run `nix develop` inside Docker.**
You can also append a command after the image tag to run it instead of Bash.

- The image contains the compiler and its Rocq sources, not the entire checkout.
  [`.dockerignore`](.dockerignore) excludes `artifacts/`, `bench/` and `.env`.
  The first mount supplies the artifacts. The full image needs write access there
  for the standalone simulator's logs.
- `output/` on the host keeps the bundles. `output/work/` keeps the compiler's
  staging directories, logs and candidate archives after `--rm` removes the
  container. Make sure UID 1000 can write these directories.
- Rebuild after changing compiler sources. Do not mount the entire checkout over
  `/home/compiler`: that hides the Python environment installed in the image.

**First run, no credentials:** recheck the archived 8×8 matrix multiplication.

```bash
p=artifacts/Gemm8x8
./compiler/run compile "$p/spec.v" \
  --ir "$p/program/ir.json" --proof "$p/program/proof.ltac" \
  --proof-only -o output/gemm-check
```

Expect `PASS: program bundle written to …`. Inspect `output/gemm-check/evidence.json`
for the theorem, assumptions and hashes. Each `-o` must name a **new** directory.

## Run the agentic compiler

In the same shell, choose an OpenAI-compatible Chat Completions endpoint and a
model with native tool calling. Change the URL if using another provider.
Enter the key at the hidden prompt, never in the Dockerfile or a build argument.

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
read -rp 'Model ID: ' OPENAI_MODEL
read -rsp 'API key: ' OPENAI_API_KEY; echo
export OPENAI_MODEL OPENAI_API_KEY
```

Alternatively, export the variables on the host and add
`-e OPENAI_BASE_URL -e OPENAI_MODEL -e OPENAI_API_KEY` **before** the image tag
in `docker run`. For the Claude setup-token route used by the recorded runs, see
[provider options](artifacts/README.md#run-a-new-search).

Omit `--ir` and `--proof` to start a **new search** from just the specification:

```bash
./compiler/run compile artifacts/Gemm8x8/spec.v \
  --proof-only --tokens 500000 --seconds 1800 \
  -o output/gemm-search
```

`--proof-only` skips the SDK, **not** model calls. In the full image, replace
`--proof-only` with `--launches 10` to give the agent simulator feedback.
A search can exhaust its budget without finding a verified program. See the
[artifact guide](artifacts/README.md) for all four inputs, budgets and outputs.

## Native Nix alternative

From the repository root, `nix develop .#proofs` provides the SDK-free shell.
For the full shell, register the same licensed archive once:

```bash
nix-store --add-fixed sha256 /path/to/cerebras-sdk.tar.gz
nix develop
```

Run the same `./compiler/run` commands from the checkout. No Docker mounts are
needed; the work directories stay under `compiler/.work/`.

## What is proved?

For these artifacts, Rocq checks the kernel against the specification for all
inputs over **exact reals**, including completion, stream drainage, race freedom
and deadlock freedom in the model. This is not a bitwise `f32` guarantee or a
proof of the generated binary. Extraction, SpaDA lowering, `cslc` and the target
remain trusted. The compiler uses the simulator for performance, not as a
correctness oracle.

- [Compiler guide](compiler/README.md): write a specification, choose a provider and configure search.
- [Compiler design](compiler/DESIGN.md): proof gate, trust boundary and experiments.
- [Rocq framework](verif/README.md): semantics and hand-written kernels, including [SUMMA](verif/SUMMA.md) and [FFT](verif/FFT.md).
- [Benchmark driver](bench/run_all.sh): run the separate `bench/*.v` suite from a checkout.
