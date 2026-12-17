# Proof-Gated SpaDA Compiler for Cerebras WSE-3

Compile a standalone Rocq mathematical specification (`JobSpec.JOB_SPEC`) into a verified SpaDA kernel, CSL sources, and Cerebras WSE-3 ELFs.

The formal Rocq refinement proof over exact reals (`R`) is the **sole correctness guarantee**. SpaDA lowering and `cslc` are trusted; simulator runs populate host-to-device uploads with deterministic finite f32 values generated from `GridABI` strictly to measure whole-job cycles and profile execution.

See [`DESIGN.md`](DESIGN.md) for the full trust boundary, proof-gate invariants, and historical matmul experiment results.

---

## Docker shell (Linux x86-64)

From the repository root, use Docker with BuildKit. No host Nix install is needed.
Put the [Cerebras SDK 2.10.1](https://www.cerebras.ai/developers/sdk-request)
archive in a directory **by itself** as `cerebras-sdk.tar.gz`. Pass that directory
as the `sdk` build context, not your home directory, the repo, or `/nix/store`.
Expect about 3.43 GB for the initial SDK transfer. The default `full` image
installs the hash-pinned SDK and locked Python packages at build time. No archive
mount or dependency downloads are needed at launch.

```bash
docker build --build-context sdk=/path/to/sdk-directory -t spada-compiler:full .
mkdir -p output
docker run --rm -it --device /dev/fuse \
  --security-opt seccomp=unconfined --security-opt systempaths=unconfined \
  --security-opt apparmor=unconfined \
  -e OPENAI_BASE_URL -e OPENAI_API_KEY -e OPENAI_MODEL \
  -v "$PWD/output:/output" spada-compiler:full
```

This opens the default Nix development shell in `/home/compiler` as UID 1000.
Use the commands below without `nix develop`; write bundles to `-o /output/ping_out`
to keep them after exit. Pass model credentials only at runtime. The SDK runs
[Apptainer inside Docker](https://apptainer.org/docs/admin/main/installation.html#running-inside-docker),
which needs user namespaces, FUSE and relaxed isolation. Use a trusted host and
inputs. Omit the AppArmor flag on hosts without AppArmor.

For proofs without the SDK, no extra devices or security options are needed.
Passing a command runs it in the same environment instead of opening Bash:

```bash
docker build --target proofs -t spada-compiler:proofs .
docker run --rm spada-compiler:proofs ./compiler/run public --spec compiler/examples/PingDouble.v
```

### Publishing to Docker Hub

**Do not redistribute the full image without written permission from Cerebras.**
Set `DOCKERHUB_USER` to your Docker Hub username to publish the SDK-free image built above:

```bash
docker login
docker tag spada-compiler:proofs "$DOCKERHUB_USER/spada-compiler:proofs"
docker push "$DOCKERHUB_USER/spada-compiler:proofs"
```

## Quick Start: Compile a Math Spec

Enter the Nix shell from the repository root (`nix develop` for Rocq + Cerebras SDK; `nix develop .#proofs` for proof-only runs without the SDK):

```bash
nix develop

# Point at any OpenAI-compatible Chat Completions endpoint
export OPENAI_BASE_URL="https://your-provider.example/v1"
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="your-model-id"
# optional: export OPENAI_REASONING_EFFORT="low"   # low | medium | high | none

# Compile a Rocq spec with explicit job bounds -> standalone Cerebras bundle
./compiler/run compile compiler/examples/PingDouble.v \
  --tokens 200000 \
  --launches 10 \
  --seconds 1800 \
  -o ./ping_out
```

`./compiler/run` preserves your current working directory, so relative paths work from the repo root or `compiler/`.

### Output Bundle (`-o <dir>`)

| Artifact | Present when | Description |
| --- | --- | --- |
| `ir.json` | always | Checked canonical SpaDA IR re-exported from the proved Rocq term |
| `abi.json` | always | `GridABI` extracted directly from Rocq (`width`, `height`, external fields) |
| `proof.v` | agent/manual proof | Exact Rocq Ltac1 tactic script |
| `evidence.json` | always | Theorem statement, assumptions audit, IR/model/`.vo`/proof SHA-256 digests, PE schedule |
| `layout.csl`, `*.csl` | unless `--proof-only` | Lowered CSL emitted verbatim by SpaDA |
| `out/` | unless `--proof-only` | Compiled WSE-3 ELF binaries from `cslc` |
| `build.json`, `run.json` | unless `--proof-only` | Build manifest and simulator cycle/TSC metrics |

Full staging logs, workspaces, and candidate archives are recorded under `compiler/.work/compile-<timestamp>-<rand>/` (with `manifest.json`).

---

## Environment Variables & Job Bounds

### Model Endpoint

`--transport auto` (default) selects an endpoint from environment variables:

1. **OpenAI-compatible endpoint** (selected when `OPENAI_BASE_URL` is set):
   - `OPENAI_BASE_URL` — base URL (e.g. `https://api.openai.com/v1`, OpenRouter, LiteLLM, vLLM)
   - `OPENAI_API_KEY` — required whenever `OPENAI_BASE_URL` is set (Cloudflare tokens are never sent to custom URLs)
   - `OPENAI_MODEL` — model ID (overridden by `--model`)
   - `OPENAI_REASONING_EFFORT` — optional (`low`, `medium`, `high`, or `none`/`off` to omit)
2. **Cloudflare Workers AI REST** (selected when `CLOUDFLARE_API_TOKEN` is set without `OPENAI_BASE_URL`):
   - `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, optional `OPENAI_MODEL` (default `@cf/zai-org/glm-5.3`)
3. **Claude Code subscription** (`--transport claude`, or `CLAUDE_CODE_OAUTH_TOKEN` when neither API route above is configured).
4. **Cloudflare CLI** (`--transport cf`, or default when no other credentials are set):
   - Requires `bun` on `PATH`, prior `bunx cf auth login`, and `CLOUDFLARE_ACCOUNT_ID`

Credentials stay inside the inference client; proof, lowering, `cslc`, and simulator subprocesses run with a scrubbed allow-listed environment.

### Claude Code subscription

For accounts authorized to use subscription credentials with this compiler, generate a
[setup token](https://code.claude.com/docs/en/authentication#generate-a-long-lived-token)
once with `claude setup-token`. In Bash, paste it at the hidden prompt, not into a command:

```bash
read -rsp 'Claude setup token: ' CLAUDE_CODE_OAUTH_TOKEN; echo
export CLAUDE_CODE_OAUTH_TOKEN
./compiler/run compile compiler/examples/PingDouble.v \
  --transport claude --model claude-fable-5-2 \
  --tokens 200000 --launches 10 --seconds 1800 -o ./ping_claude
```

`--transport claude` on `compile` or `search` sends the compiler's native tools directly
to Anthropic Messages. It never uses a gateway or falls back to an API key, even if
other providers are configured. `--model` overrides `ANTHROPIC_MODEL` (default
`claude-fable-5-2`); `anthropic/claude-fable-5.2` also works. The search budget
counts input, cache writes, cache reads and output. Renew an expired or revoked
token with `claude setup-token`. For Docker, pass `-e CLAUDE_CODE_OAUTH_TOKEN` at runtime.

### Job Bounds (`compile`)

Every bound can be passed via CLI flag or `SPADA_*` environment variable (CLI flags always override env vars):

| Bound | CLI Flag | Env Var | Default (`compile`) | Allowed Range (`compile`) |
| --- | --- | --- | --- | --- |
| Total tokens per arm | `--tokens` | `SPADA_TOKENS` | `500000` | `1 .. 50000000` |
| Simulator launches per arm | `--launches` | `SPADA_LAUNCHES` | `50` | `0 .. 1000` |
| Wall-clock seconds per arm | `--seconds` | `SPADA_SECONDS` | `7200` | `1 .. 86400` |
| Concurrent workers | `--workers` | `SPADA_WORKERS` | `1` (`serial`) / `4` | `1 .. 16` |
| Search strategy | `--strategy` | — | `serial` | `serial`, `independent`, `shared` (comma-list) |
| Feedback level | `--feedback` | — | `deep` | `cycles`, `fast`, `deep` |
| Per-call HTTP timeout (s) | `--call-timeout` | `SPADA_CALL_TIMEOUT` | `600` | `1 .. 3600` |
| Max output tokens / call | `--max-output` | `SPADA_MAX_OUTPUT` | `16384` | `2048 .. 131072` |
| Context compaction threshold | `--context-tokens` | `SPADA_CONTEXT_TOKENS` | `32000` | `2048 .. 1000000` |
| Final verification repeats | `--repeats` | — | `1` (`3` on `search`) | `1 .. 20` |

### Direct Compilation Mode (No LLM)

If you already have a SpaDA IR JSON and Ltac1 proof script, compile directly without any model credentials:

```bash
./compiler/run compile compiler/examples/PingDouble.v \
  --ir path/to/kernel.json \
  --proof path/to/proof.ltac \
  -o ./ping_out              # add --proof-only to skip lowering/cslc/simulator
```

---

## CLI Reference

| Command | Purpose |
| --- | --- |
| `./compiler/run compile [SPEC.v] [-o DIR] [bounds]` | Synthesize (or directly certify with `--ir`/`--proof`), lower, build, simulate, and emit a program bundle |
| `./compiler/run public [--spec SPEC.v] [--feedback F]` | Print the exact system prompt and tool schemas sent to the model (no staging) |
| `./compiler/run search [--spec SPEC.v \| --tile MT,KT,NT] ...` | Run budgeted synthesis/optimization arms (`search` enforces pilot caps: 500k tokens, 50 launches, 7200s) |
| `./compiler/run replay SOURCE [--proof-only]` | Re-prove (and optionally rebuild/simulate) an archived candidate, directory, or IR JSON |
| `./compiler/run diagnose CANDIDATE [--region Q:TARGET]` | List region IDs, or run one `time:`/`exec:`/`wait:` deep hardware probe on a measured candidate |
| `./compiler/run validate ARM [--repeats N]` | Freshly re-prove, rebuild, and time an arm's winner outside search budget |
| `./compiler/run controls [--tile MT,KT,NT]` | Plugin experiment: run Matmul positive/negative proof controls (no SDK, no model) |
| `./compiler/run calibrate [--tile MT,KT,NT] [--proof-only]` | Plugin experiment: Matmul controls + private SUMMA reference baseline qualification |
| `./compiler/run scale [--repeats N] [--no-deep] [--write]` | Plugin experiment: Matmul workload qualification ladder (`compiler/qualify.py`) |

---

## Writing a New Job

### Option 1: Standalone Rocq `JOB_SPEC` (No Python Required)

Any standalone `.v` file implementing `JobSpec.JOB_SPEC` (defined in [`JobSpec.v`](JobSpec.v)) can be compiled directly with zero Python code.

#### Contract interface (`JobSpec.v`)

```coq
Module Type JOB_SPEC.
  Parameter grid : nat * nat.                 (* (width, height) PE rectangle *)
  Parameter abi : list external_field.        (* host-visible external 1-D arrays on every PE *)
  Parameter valid : kernel -> list pe -> Prop.(* correctness, termination, drainage, races, deadlock *)
End JOB_SPEC.
```

Each entry in `abi` is an `ExtField name length scalar role zero_init`, or
`ExtFieldAt name length scalar role zero_init upload download` to restrict the
host's copies to a PE rectangle (`Some (x, y, w, h)`; `None` = whole grid).
Cells outside the upload rectangle are scratch: specs built on
`SymRun.std_valid` already model this.

| Field | Values | Semantics |
| --- | --- | --- |
| `name` | `[A-Za-z][A-Za-z0-9_]*` | External `Place` array name (must not collide with `__benchmark_start`/`__benchmark_stop`) |
| `length` | `nat` ($\ge 1$) | Number of elements per PE (total words across all fields $\le 12288$) |
| `scalar` | `F32` | Device storage scalar type |
| `role` | `Input \| Output \| InOut` | `Input`/`InOut` uploaded before launch; `Output`/`InOut` downloaded after launch |
| `zero_init` | `bool` | If `true`, host uploads `+0.0f` before launch and field starts initialized in `ir_check`; if `false` on an `Output`, field starts **uninitialized** and must be written before read |

#### Minimal working spec (`examples/PingDouble.v`)

Wrap the human/agent-facing description in `(* BEGIN PUBLIC CONTRACT *)` ... `(* END PUBLIC CONTRACT *)` — that block is injected verbatim into the agent's prompt and `inspect("contract")`.

```coq
From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** 2x1 vector send-and-double over the exact reals.
    PE (0,0) holds input u[4] and sends it east to PE (1,0);
    PE (1,0) writes v[i] = 2 * u_00[i] for i in 0..3. *)

Definition grid : nat * nat := (2, 1).

Definition abi : list external_field := [
  ExtField "u"%string 4 F32 Input false;
  ExtField "v"%string 4 F32 Output false
].
(* END PUBLIC CONTRACT *)

Definition pes : list pe := grid_pes grid.

Definition init_cell (U : pe -> nat -> R) (S : pe -> identifier -> nat -> R)
  (p : pe) (f : identifier) (n : nat) : R :=
  if id_dec f (named "u"%string) then U p n else S p f n.

Definition initial (k : kernel) (U : pe -> nat -> R)
  (S : pe -> identifier -> nat -> R) : pe -> @memory R :=
  fun p f =>
    match field_len_at F32 k p f with
    | Some len => map (init_cell U S p f) (seq 0 len)
    | None => []
    end.

Definition expected_v (U : pe -> nat -> R) : list R :=
  map (fun i => (U (0%Z, 0%Z) i + U (0%Z, 0%Z) i)%R) (seq 0 4).

Definition valid (k : kernel) (sched : list pe) : Prop :=
  abi_shape grid abi k = true /\
  (forall U S, exists ms pc sto,
     @run_phased _ JobSpec.real_ops k sched (initial k U S) (fun _ => 0%nat) (fun _ => []) =
       Some (ms, pc, sto) /\
     (forall p, exists ts, @pe_program _ JobSpec.real_ops k p = Some ts /\ pc p = List.length ts) /\
     (forall d, sto d = []) /\
     ms (1%Z, 0%Z) (named "v"%string) = expected_v U) /\
  (forall p, ~ In p pes -> @pe_program _ JobSpec.real_ops k p = Some []) /\
  race_free k = true /\
  deadlock_free k.

End Spec.
```

#### Rules & checklist for a standalone spec

1. **Filename stem** must be a valid Rocq identifier (`[A-Za-z_][A-Za-z0-9_']*`) and not collide with base `SpatialCSL` modules (`SpadaIR`, `SpadaSemantics`, `SpadaArithmetic`, `ReduceSpec`, `SpadaDataflow`, `ChainReduce`, `ChainReduceVariant`, `SpadaRaces`, `SpadaDeadlock`, `JobSpec`).
2. **Module name** defaults to `Spec`; if named differently, pass `--spec-module MyModule`.
3. **Reuse `JobSpec` helpers**: `JobSpec.real_ops`, `JobSpec.grid_pes`, `JobSpec.field_len_at`, `JobSpec.abi_shape`, `JobSpec.deadlock_free`, and `JobSpec.deadlock_intro`.
4. **Verify before spending model tokens**:
   ```bash
   # Compiles your spec, runs `rocq check`, extracts GridABI via ExportABI, and prints the agent prompt
   ./compiler/run public --spec path/to/MySpec.v
   ```
5. **Compile**:
   ```bash
   ./compiler/run compile path/to/MySpec.v --tokens 200000 --launches 10 --seconds 1800 -o ./my_out
   ```

### Option 2: Python Job Plugin (Optional — Only for Built-in Baselines / Controls)

Only create a Python plugin under `compiler/agentic/jobs/<name>/` if your job needs benchmark infrastructure beyond compilation: reference baselines, an editable seed workspace, a private offline Rocq checker, or positive/negative proof controls.

Follow [`agentic/jobs/matmul/`](agentic/jobs/matmul/) as the template:

1. Build a `GridABI` (`FieldSpec`s) and `ProofSpec` (spec `.v` file, `goal_expr`, `header`, optional `OfflineCheckerSpec`, optional `forbidden_tactics`).
2. Attach optional experiment hooks via `BenchmarkSpec` (`seed_root`, `references_fn`, `seed_snapshot_fn`, `controls_fn`, `mismatch_diagnostic_fn`).
3. Assemble a `CompiledJob(name=..., abi=..., proof=..., contract_file=..., source_files=..., params=..., benchmark=...)`.
4. Register the plugin in [`agentic/jobs/__init__.py`](agentic/jobs/__init__.py) (`BUILTIN_JOBS`, `resolve_builtin`, `describe_job`, `manual_proof_fixture`).

Keep imports of `numpy` lazy inside plugin callbacks so lightweight CLI commands and drivers stay fast.

---

## Developer Instructions

### Architecture (4-Layer Separation of Concerns)

```text
Layer 1 — Spec & ABI Contract
  compiler/JobSpec.v                  JOB_SPEC module type, ExportABI, real_ops/grid/deadlock helpers
  compiler/agentic/job.py             FieldSpec, GridABI, timing_inputs, ProofSpec, CompiledJob, BenchmarkSpec

Layer 2 — Generic Compiler Core (zero matmul, benchmark, or oracle coupling)
  compiler/agentic/ir_syntax.py       Lossless Spada.export JSON <-> typed AST <-> closed Gallina
  compiler/agentic/ir_check.py        GridABI/structural subset validator, initialization & rendezvous check
  compiler/agentic/ir.py              reify(), validate(ir, abi), canonical_json()
  compiler/agentic/tactics.py         Ltac1 tactic renderer and forbidden-token filter
  compiler/agentic/proof.py           Model staging, rocq check, certify(), assumptions audit, OCaml re-export
  compiler/agentic/runner.py          Data-driven cs_python host loader (config.json uploads/downloads)
  compiler/agentic/target.py          SpaDA lowering, CSL interface check, cslc build, WSE-3 simulator runner
  compiler/agentic/profile*.py        ELF memory map, fast profile, and time/exec/wait trace diagnosis

Layer 3 — Search & Evaluation Harness (problem-agnostic)
  compiler/agentic/workspace*.py      Sandboxed allowlisted Gallina workspace
  compiler/agentic/search.py          Budgeted native tool-calling search loop & endpoint resolver
  compiler/agentic/session.py         Problem-agnostic prompt, tools, Campaign archive, replay()
  compiler/agentic/evaluate.py        Single-candidate gate, sealed compare(), generic prepare_seed()

Layer 4 — Plugins, CLI & Experiment Drivers
  compiler/agentic/jobs/              Plugin registry + jobs/matmul/ (SUMMA refs, seed, controls, IEEE witness)
  compiler/agentic/__main__.py        CLI dispatcher (generic commands + plugin experiment commands)
  compiler/qualify.py, benchmark.py   Matmul workload qualification and multi-arm benchmark drivers
```

### Environment Setup

Prerequisites:
- Nix with flakes enabled (`flake.nix` provides Rocq 9.1.1, Stdlib, OCaml, Python 3.13, and in the default shell Cerebras SDK 2.10.1 + Apptainer)
- Both Nix shells include `uv` (Python dependencies pinned in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock))
- `bun` on `PATH` only if using `--transport cf`

```bash
# Full shell (Rocq + Cerebras SDK: cslc, cs_python)
nix develop

# Proof-only shell (no Cerebras SDK tarball needed)
nix develop .#proofs
```

### Running Tests

Run from the repository root inside `nix develop` (or `nix develop .#proofs`, where SDK simulator tests skip cleanly):

```bash
# Full test suite (all 12 modules, including Rocq proofs and PingDouble WSE-3 E2E)
cd compiler
export LD_LIBRARY_PATH="$(dirname "$(c++ -print-file-name=libstdc++.so.6)")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run --locked --python "$PYTHON" python -B -m unittest discover -s tests -p "test_*.py" -v

# Fast unit tests only (no Rocq / no SDK, ~15s)
uv run --locked --python "$PYTHON" python -B -m unittest -v \
  tests/test_search.py tests/test_cli.py tests/test_qualify.py tests/test_benchmark.py

# Standalone Rocq spec E2E (JobSpec + PingDouble.v proof, CLI compile, real WSE-3 simulator)
uv run --locked --python "$PYTHON" python -B -m unittest -v tests/test_rocq_spec.py

# Proof gate, Matmul controls, and manual proof fixture (tests/fixtures/manual_proof_2x3x2.ltac)
uv run --locked --python "$PYTHON" python -B -m unittest -v tests/test_evidence.py
```

### Useful Smoke Checks

```bash
./compiler/run public --spec compiler/examples/PingDouble.v
./compiler/run controls                   # Matmul positive/negative proof controls (no SDK, no model)
./compiler/run calibrate --proof-only     # Controls + prove both SUMMA reference schedules
```
