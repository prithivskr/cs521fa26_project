# AGENTS.md

Guide for coding agents and developers working in this repository: formally verified spatial kernel development and proof-gated compilation for **Cerebras WSE-3** using **Rocq 9.1.1**, **SpaDA Spatial IR**, and the **Cerebras SDK 2.10.1**.

---

## 1. Repository Map

```text
.
├── verif/                      # Core Rocq formalization, semantics, hand-verified kernels & SpaDA bridge
│   ├── SpadaIR.v               # Embedded SpaDA Spatial IR (all 40 public nodes, 10 scalar types) + JSON export
│   ├── SpadaSemantics.v        # Small-step operational semantics (tasks, FIFOs, multicast, host I/O)
│   ├── SpadaArithmetic.v       # Modular ints + executable IEEE-754 binary f16/f32/f64 reference arithmetic
│   ├── SpadaElaboration.v      # Placements, MetaFor, scoped resolution, initial machine states
│   ├── SpadaEquivalence.v      # Trace/termination/deadlock/divergence equivalence & bisimulation
│   ├── SpadaRefinement.v       # Cross-network weak refinement certificates
│   ├── SpadaKernelProofs.v     # Elaborated communicating kernel equivalence
│   ├── SpadaRouting*.v         # Static XY/multicast routing, color allocation, CSL route snippets
│   ├── SpadaDeployment.v       # Automatic logical FIFO stream inference + route compilation
│   ├── SpadaDataflow.v         # Hardware-agnostic value/phase semantics (run, run_phased) used for kernel proofs
│   ├── SpadaRaces.v            # Static race-freedom checker (race_free)
│   ├── SpadaDeadlock.v         # Rendezvous deadlock checker (kernel_check, kernel_check_sound)
│   ├── SpadaExamples.v         # 8 small executable SpaDA IR examples
│   ├── ChainReduce*.v          # Verified chain reduction + receive-first variant
│   ├── Summa*.v                # Verified 2x2 SUMMA GEMM (baseline + acc-cached) & proofs
│   ├── Fft*.v                  # Verified 1D (N=4,8), 2D (4x4), and 128-PE batched Stockham FFTs & proofs
│   ├── spada_bridge.py         # Data-only JSON AST -> SpaDA IR -> CSL adapter (trusted)
│   ├── Full.mk / Makefile*     # Rocq build, extraction, lowering, and differential test targets
│   └── benchmarks/             # WSE-3 simulator scripts (chain_wse3.sh, summa_wse3.sh, fft_wse3.sh)
├── compiler/                   # Proof-gated generic SpaDA compiler (agentic & direct modes)
│   ├── README.md               # Compile quick start, Docker shell, env vars, JOB_SPEC & dev guide
│   ├── DESIGN.md               # Trust boundary, proof-gate invariants, matmul experiment record
│   ├── run                     # Cwd-preserving CLI wrapper (uv + Nix PYTHON + libstdc++ setup)
│   ├── JobSpec.v               # Standalone Rocq JOB_SPEC module type, ExportABI, real_ops/grid/deadlock helpers
│   ├── examples/PingDouble.v   # Minimal non-matmul standalone Rocq JOB_SPEC example (2x1 PE grid)
│   ├── Matmul.v, MatmulChecker.v, Exchange.v  # Built-in Matmul spec, offline checker, and shared helpers
│   ├── agentic/                # 4-layer compiler package (see Separation of Concerns below)
│   │   ├── job.py              # Layer 1: FieldSpec, GridABI, ProofSpec, CompiledJob, BenchmarkSpec
│   │   ├── ir*.py, tactics.py, proof.py, runner.py, target.py, profile*.py  # Layer 2: generic compiler core
│   │   ├── workspace*.py, search.py, session.py, evaluate.py                # Layer 3: search & eval harness
│   │   ├── __main__.py, jobs/  # Layer 4: CLI + problem plugins (jobs/matmul/)
│   ├── qualify.py, benchmark.py # Matmul workload qualification & multi-arm experiment drivers
│   └── tests/                  # 12 unittest modules (unit, Rocq proof-gate, PingDouble WSE-3 E2E)
├── flake.nix                   # Nix dev shells: default (Rocq + SDK + uv) and .#proofs (SDK-free)
├── nix/cerebras-sdk.nix        # Hash-pinned Cerebras SDK 2.10.1 derivation (EULA tarball)
└── Dockerfile                  # BuildKit targets: `proofs` (SDK-free) and `full` (--build-context sdk=...)
```

---

## 2. Trust Boundary & Core Invariants

1. **Formal Rocq proof is the sole correctness guarantee.**
   - All theorems and submitted proofs must close with zero `Admitted` and zero custom axioms (`Print Assumptions` reports `Closed under the global context`, or only Stdlib real axioms when proving over `R`).
   - In `compiler/`, there is **no device-output oracle** and **no NaN-canonicalization ABI shim**. The WSE-3 simulator executes proved kernels on deterministic finite `f32` inputs solely to measure whole-job cycles and gather hardware profiles.
2. **Trusted Computing Base (outside Rocq proofs):**
   - OCaml extraction, `verif/spada_bridge.py`, upstream SpaDA lowering/optimizations, `cslc`, and Cerebras SDK/hardware.
   - Because lowering is trusted, a proved kernel can still fail SpaDA lowering or `cslc` (see Section 5 for lowering constraints).
3. **Never silently alter shared Rocq model files.**
   - `verif/SpadaIR.v`, `SpadaSemantics.v`, `SpadaArithmetic.v`, `SpadaDataflow.v`, `SpadaRaces.v`, `SpadaDeadlock.v`, etc. are imported by both `verif/` proofs and `compiler/`. Treat them as stable kernel-model foundations unless the task explicitly calls for model changes.
4. **Strict 4-layer separation of concerns in `compiler/`.**
   - Layers 1–3 (`JobSpec.v`, `job.py`, `ir*.py`, `tactics.py`, `proof.py`, `runner.py`, `target.py`, `profile*.py`, `workspace*.py`, `search.py`, `session.py`, `evaluate.py`) MUST stay 100% problem-agnostic: no matmul/SUMMA references, no hardcoded `2x2` grid assumptions, no device-output comparison logic.
   - Problem-specific baselines, reference schedules, proof controls, or offline checkers belong strictly under `compiler/agentic/jobs/<name>/` via `BenchmarkSpec`.

---

## 3. Environment Setup & How to Work With This Repo

### Toolchains (Nix or Docker)

Always run Rocq, OCaml, Python, and SDK commands inside a Nix dev shell or Docker image — **do not use system `/usr/bin/rocq`** (`.vo` files depend on Nix's exact Rocq 9.1.1 + Stdlib 9.0.0 build).

```bash
# Full dev shell: Rocq 9.1.1, Stdlib 9.0.0, OCaml, Python 3.13, uv, gnumake, Apptainer, Cerebras SDK 2.10.1
nix develop

# Proof-only shell: no Cerebras SDK tarball required (SDK simulator tests skip cleanly)
nix develop .#proofs
```

- **Cerebras SDK (EULA-gated 2.10.1):** register the release tarball once in the Nix store before `nix develop`:
  ```bash
  nix-store --add-fixed sha256 /path/to/cerebras-sdk.tar.gz
  ```
- **Upstream SpaDA checkout (required for CSL lowering):** not vendored in this repo. Clone `https://github.com/spcl/spada` (tested at commit `984975f`) either inside the repo root (`./spada`) or as a sibling (`../spada`), or point `SPADA_ROOT=/path/to/spada`.
- **Docker alternative (Linux x86-64, no host Nix required):**
  - Proof-only image: `docker build --target proofs -t spada-compiler:proofs .`
  - Full SDK image: `docker build --build-context sdk=/dir/with/tarball -t spada-compiler:full .` (see `compiler/README.md` for runtime flags required by Apptainer).
- **Stale `.vo` recovery:** if `rocq check` reports `Inconsistent assumptions over module ...` after a flake update, rebuild `verif/`:
  ```bash
  rm -f verif/.Makefile.d && make -C verif -B
  ```

### Standard Verification Commands

#### `verif/` (Rocq framework & hand-verified kernels)
Run inside `nix develop` or `nix develop .#proofs`:

```bash
make -C verif check                       # Compile all Rocq modules + independent rocq check
make -C verif emit                        # Extract SpadaExamples & lower to CSL (needs SpaDA)
make -C verif full-test                   # Schema/bridge tests + extracted IEEE arithmetic differential tests

make -C verif -f Full.mk chain            # Prove, extract, and lower ChainReduce variants to WSE-3 CSL
make -C verif -f Full.mk summa summa-test # SUMMA proofs, extraction, CSL lowering, and tests
make -C verif -f Full.mk fft fft-test     # FFT proofs, extraction, WSE-3 CSL lowering, and tests
```

WSE-3 simulator benchmarks (inside `nix develop` with SDK):
```bash
bash verif/benchmarks/chain_wse3.sh
bash verif/benchmarks/summa_wse3.sh       # Regenerate timed CSL first with: make -C verif -f Full.mk summa-perf-sources
bash verif/benchmarks/fft_wse3.sh         # Regenerate timed CSL first with: make -C verif -f Full.mk fft-perf-sources
```

#### `compiler/` (Proof-gated compiler & tests)
`./compiler/run` preserves the caller's working directory (relative paths work from repo root or `compiler/`), sets `LD_LIBRARY_PATH` and `PYTHONPATH`, and runs via `uv run --locked --python "$PYTHON"`:

```bash
# Smoke checks (no SDK, no LLM)
./compiler/run public --spec compiler/examples/PingDouble.v
./compiler/run controls
./compiler/run calibrate --proof-only

# Running compiler unit & E2E tests (from repo root inside nix develop / .#proofs)
(
  cd compiler
  export LD_LIBRARY_PATH="$(dirname "$(c++ -print-file-name=libstdc++.so.6)")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  # Fast unit tests (~15s, no Rocq / no SDK)
  uv run --locked --python "$PYTHON" python -B -m unittest -v \
    tests/test_search.py tests/test_cli.py tests/test_qualify.py tests/test_benchmark.py

  # Standalone Rocq JOB_SPEC E2E (JobSpec + PingDouble.v proof, CLI compile, WSE-3 simulator)
  uv run --locked --python "$PYTHON" python -B -m unittest -v tests/test_rocq_spec.py

  # Proof-gate invariants, manual proof fixture, and Matmul controls
  uv run --locked --python "$PYTHON" python -B -m unittest -v tests/test_evidence.py

  # Full 12-module suite
  uv run --locked --python "$PYTHON" python -B -m unittest discover -s tests -p "test_*.py" -v
)
```

### Repo Hygiene
- Never commit API keys/tokens, `compiler/.work/`, `verif/generated-spada/`, `verif/_build/`, or compiled `.vo`/`.glob` artifacts.
- Keep `numpy` imports lazy inside `compiler/agentic/jobs/*` callbacks so lightweight CLI commands start fast.
- Do not modify `verif/Makefile` directly — put custom rules in `verif/Makefile.local` or `verif/Full.mk`, and list new `.v` files in `verif/_CoqProject`.

---

## 4. How to Use This Repo to Write Kernels

There are **two workflows** depending on whether you want the compiler to synthesize/certify from a mathematical spec (`compiler/`) or you want to author and prove a SpaDA kernel directly in Rocq (`verif/`).

### Workflow A: Compile From a Mathematical Spec (`compiler/`)

Use this when you want to specify a computation over exact reals (`R`) on any `W×H` PE grid and either:
- have an LLM synthesize, prove, and cycle-optimize a WSE-3 kernel against your spec, or
- supply a hand-written SpaDA IR JSON + Ltac1 proof script directly (`--ir` / `--proof`).

**Zero Python code is required.**

#### Step 1: Write a standalone Rocq `JOB_SPEC` file
Follow [`compiler/examples/PingDouble.v`](compiler/examples/PingDouble.v) and [`compiler/JobSpec.v`](compiler/JobSpec.v):

```coq
From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** Human- and agent-readable problem statement injected into the prompt. *)
Definition grid : nat * nat := (2, 1).   (* (width, height) PE rectangle *)

Definition abi : list external_field := [
  (* ExtField name length scalar role zero_init *)
  ExtField "u"%string 4 F32 Input false;
  ExtField "v"%string 4 F32 Output false
].
(* END PUBLIC CONTRACT *)

Definition valid (k : kernel) (sched : list pe) : Prop :=
  abi_shape grid abi k = true /\
  (* 1. run_phased succeeds for all arbitrary inputs + scratch over JobSpec.real_ops *)
  (* 2. Every PE finishes all phases, every stream drains to [] *)
  (* 3. Observed Output/InOut fields match the mathematical specification over R *)
  (* 4. No off-grid PEs have tasks *)
  race_free k = true /\
  deadlock_free k.

End Spec.
```

Rules for standalone specs:
- Filename stem must be a valid Rocq identifier (`[A-Za-z_][A-Za-z0-9_']*`) and not collide with base `SpatialCSL` modules (`SpadaIR`, `SpadaSemantics`, `SpadaArithmetic`, `ReduceSpec`, `SpadaDataflow`, `ChainReduce`, `ChainReduceVariant`, `SpadaRaces`, `SpadaDeadlock`, `JobSpec`).
- Module defaults to `Spec`; pass `--spec-module MyMod` otherwise.
- `ExtFieldAt name length scalar role zero_init upload download` restricts host transfers to PE rectangles `Some (x, y, w, h)` (`None` = whole grid); cells outside the upload rectangle are scratch (modeled by `SymRun.std_valid`).
- `ExtField` roles:
  - `Input` / `InOut`: uploaded by the host before launch.
  - `Output` / `InOut`: downloaded after launch (observed).
  - `zero_init = true`: host uploads `+0.0f` before launch and `ir_check` treats the field as initialized on entry; `zero_init = false` on an `Output` means it starts uninitialized and must be written before read.
- Reuse `JobSpec` helpers: `JobSpec.real_ops`, `JobSpec.grid_pes`, `JobSpec.field_len_at`, `JobSpec.abi_shape`, `JobSpec.deadlock_free`, `JobSpec.deadlock_intro`.

#### Step 2: Validate spec compilation & ABI extraction (free, no LLM)
```bash
./compiler/run public --spec path/to/MySpec.v
```
This compiles `MySpec.v`, runs `rocq check`, extracts `GridABI` via `JobSpec.ExportABI`, and prints the exact prompt/tool contract.

#### Step 3: Compile to a standalone Cerebras bundle

**Agentic synthesis mode** (point at any OpenAI-compatible Chat Completions endpoint, or Cloudflare Workers AI):
```bash
export OPENAI_BASE_URL="https://your-provider.example/v1"
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="your-model-id"
# optional: export OPENAI_REASONING_EFFORT="low"   # low | medium | high | none

./compiler/run compile path/to/MySpec.v \
  --tokens 200000 \
  --launches 10 \
  --seconds 1800 \
  -o ./my_out
```
- Bounds can also be set via env vars (`SPADA_TOKENS`, `SPADA_LAUNCHES`, `SPADA_SECONDS`, `SPADA_WORKERS`, `SPADA_CALL_TIMEOUT`, `SPADA_MAX_OUTPUT`, `SPADA_CONTEXT_TOKENS`); CLI flags override env vars.
- Add `--proof-only` to stop after Rocq certification (works inside `nix develop .#proofs` without the SDK).
- Add `--strategy serial,shared --feedback deep` to compare synthesis strategies or inspect hardware bottlenecks via `diagnose`.

**Direct certification mode** (no LLM — bring your own SpaDA IR JSON and Ltac1 tactic script):
```bash
./compiler/run compile path/to/MySpec.v \
  --ir path/to/kernel.json \
  --proof path/to/proof.ltac \
  -o ./my_out
```

The output bundle `-o ./my_out` contains `ir.json`, `abi.json`, `proof.v`, `evidence.json`, and (unless `--proof-only`) lowered `layout.csl`/`*.csl`, compiled WSE-3 ELFs under `out/`, `build.json`, and `run.json`.

#### Step 4 (Optional): Python Job Plugin
Only create `compiler/agentic/jobs/<name>/` if your job requires built-in reference baselines, an editable seed workspace, a private offline Rocq checker, or positive/negative proof controls. Follow [`compiler/agentic/jobs/matmul/`](compiler/agentic/jobs/matmul/) and register in [`compiler/agentic/jobs/__init__.py`](compiler/agentic/jobs/__init__.py).

---

### Workflow B: Hand-Authored Verified Kernels in Rocq (`verif/`)

Use this when authoring kernels directly as Rocq `Spada.kernel` terms — especially for:
- bit-exact IEEE-754 `f32` or abstract-arithmetic equivalence between baseline and optimized schedules (no real-number reassociation),
- parameterized multi-PE families (`ChainReduce.v`, `Summa.v`, `Fft.v`), or
- features outside `compiler/`'s structural subset (e.g., `Multicast`, `MetaFor`, host `Argument` streams, explicit `Route` hops/channels).

#### Step 1: Define the kernel in `verif/<Name>.v`
Import `SpadaIR` and build a `Spada.kernel` value directly (see `SpadaExamples.v`, `ChainReduce.v`, `Summa.v`, `Fft.v`):
- Top-level blocks: `Place` (external arrays + private scratch), `Dataflow` (`StreamDecl` with `Relative`/`Multicast`/`ExternalInput`/`ExternalOutput`), and ordered `Phase`s containing `Compute` blocks.
- Export the JSON AST string using `Definition my_kernel_json : string := Spada.export my_kernel.`

#### Step 2: Prove correctness, equivalence, and safety in `verif/<Name>Proofs.v`
Choose the semantic layer matching what you need to prove:
- **Hardware-agnostic functional + race + deadlock proofs** (`SpadaDataflow.v`, `SpadaRaces.v`, `SpadaDeadlock.v` — see `ChainReduceProof.v`, `SummaProof.v`):
  - Prove output equality under `run` or `run_phased` over an abstract `data_ops` instance (so results hold for any arithmetic, including exact IEEE `f32`, or specialize to `R`).
  - Prove `race_free k = true` and `SpadaDeadlock.kernel_check k = true` (giving `kernel_check_sound`).
- **Small-step / bisimulation / exact IEEE / routing proofs** (`SpadaSemantics.v`, `SpadaArithmetic.v`, `SpadaRefinement.v`, `SpadaDeployment.v` — see `SpadaKernelProofs.v`, `FftProofs.v`, `FftBatchProofs.v`, `FftReal.v`):
  - Instantiate `ReferenceArithmetic` for exact IEEE-754 binary32 semantics (no real reassociation).
  - Use `SpadaDeployment.compile_routes` to infer logical FIFOs and check static color allocation.
- Verify with `rocq check -Q . SpatialCSL SpatialCSL.<Name> SpatialCSL.<Name>Proofs` and confirm `Print Assumptions` has no `Admitted` or unexpected axioms.

#### Step 3: Extract JSON and lower to WSE-3 CSL
1. Add `<Name>Extract.v` and `<name>_emit.ml` (modeled on `ChainReduceExtract.v`/`chain_emit.ml` or `FftExtract.v`/`fft_emit.ml`) to write `verif/generated-spada/<name>.json`.
2. Add the `.v` files to `verif/_CoqProject` and add build/emit/lower/test targets to `verif/Full.mk` (and include proof modules in `verif/Makefile.local`'s `check` target).
3. Lower the extracted JSON AST to WSE-3 CSL via `spada_bridge.py`:
   ```bash
   $PYTHON verif/spada_bridge.py verif/generated-spada/<name>.json \
     --arch wse3 --output verif/generated-spada/<name>-wse3

   # Add --benchmarking to emit __benchmark_start / __benchmark_stop timing hooks for simulator runs
   $PYTHON verif/spada_bridge.py verif/generated-spada/<name>.json \
     --arch wse3 --benchmarking --output verif/generated-spada/<name>-perf-wse3
   ```

#### Step 4: Differential tests & WSE-3 simulation
- Add `verif/test_<name>.py` (see `test_summa.py`, `test_fft.py`) that decodes the extracted JSON via `spada_bridge.decode`, checks functional results (using Python 3.13 `math.fma` / `numpy`), and verifies lowered CSL properties.
- Add a simulator runner under `verif/benchmarks/` using `cslc` + `cs_python` (see `benchmarks/run_fft.py`, `benchmarks/fft_wse3.sh`) and keep simulator runners decoupled from Rocq/SpaDA generation.

---

## 5. Kernel-Authoring Rules & Gotchas (SpaDA IR, CSL Lowering, Rocq Proofs)

These constraints prevent the most common wasted cycles across both `compiler/` and `verif/`:

### SpaDA Lowering Gotchas (Backend Constraints Not Caught by Rocq Proofs)
1. **Array store destination indices:** SpaDA evaluates destination array indices during lowering.
   - **Works:** integer literal (`c[3]`), bare loop/map variable (`c[k]`), or arithmetic on literals only.
   - **Fails lowering even when proved:** arithmetic combining a variable or coordinate (`arr[i + 2*j]`, `arr[x*3 + k]`, `arr[k + 1]`). Coordinates `x`/`y` are not folded inside store indices, and `/` between literals can yield a non-integer index.
   - **Fix:** statically unroll indexed assignments in Gallina with concrete literal indices (as `Summa.v` and `Fft.v` do), or bind a clean loop index over `[0, N)`.
2. **Router switch stalls on WSE-3:**
   - Avoid ambiguous send/receive ordering on shared routes. Use receive-first relays (`ChainReduceVariant.v`) or deadlock-free pairwise matching rounds where `p < q` sends-then-receives and `q` receives-then-sends (`Fft.v`).
3. **Scalar FMA lowering note:**
   - In the tested SpaDA checkout, scalar `FusedMultiplyAdd` lowers to `acc + a * b`; CSL contraction to a hardware fused op is outside the proof boundary.

### `compiler/` Structural Subset (`compiler/agentic/ir_check.py`)
Kernels submitted through `compiler/` (agentic or direct `--ir`) must satisfy:
- **Top-level layout:** `parameters = []`, `arguments = []`; one `Place` covering the exact `W×H` grid from `(0, 0)`, followed by `Dataflow` and `Phase` blocks (no nested phases, no `MetaFor`).
- **Fields & SRAM:** `F32` scalars or 1-D `F32` arrays with integer-literal length; total ≤ **12,288 words/PE** (48 KiB SRAM). Names match `[A-Za-z][A-Za-z0-9_]*`, are unique, and must not collide with `__benchmark_start`/`__benchmark_stop`. External fields must match `GridABI` exactly.
- **Compute blocks:** integer-literal ranges within `[0, W) × [0, H)`; at most one `Compute` block per PE per `Phase`; no top-level `Compute`.
- **Streams:** `Relative` `F32` streams with static non-zero `(dx, dy)` staying inside the `Dataflow` grid; single sender and single receiver per stream; every value sent is received. No `Multicast`, `ExternStream`, or `Close`.
- **Statements & sync:** `Assign`, `Send` (whole array or single element), `Receive` (whole array), `For`/`Foreach`/`Map` (single `i32` index, bounded range), `Await`. No `Async` blocks; every `Send`/`Receive` completion is awaited by the immediately following statement. `Map` bodies must have form `dst[k] = f(src[k], constants)`.
- **Arithmetic & init:** finite `F32` literals; `Plus`/`Minus`/`Times`/`Divide`/`FusedMultiplyAdd`; `i32` index math without overflow; private scratch and `zero_init = false` outputs must be written before read.
- **Deadlock freedom:** rendezvous-safe under zero buffering (`SpadaDeadlock.kernel_check`). The controller derives the PE phase schedule automatically.

### Rocq Proof Performance & Tactics Rules
- **Avoid `vm_compute` inside `destruct` loops:** evaluate `run_phased` / `exec` **once** into a symbolic result list, then project indices from that result.
- **Always name hypotheses in `discriminate`:** write `discriminate H`, never bare `discriminate` when a large `run_phased` equation is in context (bare `discriminate` can stall for minutes).
- **Use the right tactic per obligation:** `vm_compute; reflexivity` for closed decidable booleans (`abi_shape`, `race_free`, `SpadaDeadlock.kernel_check`); `JobSpec.deadlock_intro` for `deadlock_free`; `ring` / `lra` / `field` for real-number equalities.
- **Floating-point vs real proofs:** never apply real-number associativity/distributivity when proving exact IEEE-754 `f32` equivalence (`SpadaArithmetic.ReferenceArithmetic`). In `compiler/` (`JobSpec.real_ops`), real-number algebraic rewrites (reassociation, fusion, distribution) are legal because the contract is over `R`.
- **`compiler/` proof scripts (`--proof` / `submit`):** ASCII Ltac1 tactics only, without `Proof.`/`Qed.`, period-terminated, no declarations/imports/`Admitted`/`Axiom`.

---

## 6. Further Reading

- [`compiler/README.md`](compiler/README.md) — full `compile` usage, Docker shell, OpenAI/Cloudflare env vars, bounds table, `JOB_SPEC` walkthrough, and developer test commands.
- [`compiler/DESIGN.md`](compiler/DESIGN.md) — trust boundary, proof-gate invariants, and matmul search experiments.
- [`verif/README.md`](verif/README.md) — complete `SpadaIR` feature table, semantics, routing, and `ChainReduce`.
- [`verif/SUMMA.md`](verif/SUMMA.md) & [`verif/FFT.md`](verif/FFT.md) — end-to-end verified kernel case studies with WSE-3 simulator methodology.
