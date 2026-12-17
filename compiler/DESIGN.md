# From a Rocq specification to a fast Cerebras program

The compiler in `compiler/` is a **problem-agnostic Rocq-spec-to-Cerebras compiler** (`Rocq spec in -> Cerebras program out`). Given any standalone Rocq specification implementing `JobSpec.JOB_SPEC` (or a registered job plugin), the controller extracts its PE grid and external-memory `GridABI` directly from Rocq, asks an agent to synthesize or optimize a SpaDA kernel together with its Rocq proof of the specification's `valid` theorem, checks that proof before anything is built, and then lowers and compiles the checked IR through the trusted SpaDA + `cslc` backend.

**Default experiment:** Can an agent improve a proved, SpaDA-optimized distributed f32 matrix product on the WSE-3 simulator? Provided by the [`agentic/jobs/matmul/`](agentic/jobs/matmul/) plugin, the agent writes both the kernel and its Rocq proof that the kernel refines a fixed real-number specification of C = A·B; the controller owns the theorem and checks the proof before anything is built. The controller keeps the fastest freshly validated SpaDA implementation unless a rewrite clearly wins. The earlier experiments below used `--start cold` semantics (synthesis from the contract with no parent) under an earlier protocol in which the controller proved candidates automatically against a bit-exact IEEE recurrence; see [Historical protocol](#historical-protocol).

The result of compilation is a checked, specialized SpaDA kernel, its generated CSL and launch layout, and the proof and performance evidence for that exact build. SpaDA is the intermediate language and optimizing backend, not the user-facing specification.

This document describes the implemented harness in `compiler/` and the experiment it supports. It separates three things throughout: what the code **checks**, what it only **records** and what remains a **goal**. Measurements quoted here come only from the recorded runs cited with them (calibration, workload qualification, the six-arm pilot, the final 32-arm experiment and the context study), all measured under the earlier IEEE bit-exact protocol; none has been rerun under joint proof synthesis. No speedup has been established: the final experiment produced no verified candidate on the large workload and only ties or losses on debug tiles. Any other synthesis or speed result exists only in the `manifest.json` and `report.json` of an actual run.

## Quick start

Everything runs from the repository root's [Nix shell](../flake.nix), with the compiler's Python environment locked by `uv` in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock). `uv` and, for the default model transport, `bun` must be on `PATH`; the flake does not provide them. `./run` refuses to start outside the shell. It sets the C++ runtime path that the NumPy wheel needs and runs `python -B -m agentic` through `uv run --locked`.

```bash
nix develop            # SDK shell; `nix develop .#proofs` has no SDK (proof-only commands)
cd compiler
./run --help
./run public           # the optimization prompt and tool schemas; add --start cold for synthesis
./run controls         # prove positive controls, reject negative ones (no SDK, no model)
./run calibrate --proof-only   # also prove the two private references
./run calibrate --repeats 5    # qualify the references on the simulator (SDK shell)
```

Compiling a standalone Rocq specification (no problem-specific Python code), or running a model-driven optimization on the default Matmul job, followed by model-free commands:

```bash
# Point at any OpenAI-compatible endpoint (works from repo root or compiler/):
export OPENAI_BASE_URL="https://api.example.com/v1"
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="your-model-id"          # optional: OPENAI_REASONING_EFFORT=low|medium|high|none

# Compile any standalone Rocq JOB_SPEC with explicit job bounds:
./compiler/run compile compiler/examples/PingDouble.v \
  --tokens 200000 --launches 10 --seconds 1800 -o ./ping_out

# Or optimize the default Matmul job:
./compiler/run search --strategy serial --tokens 49000 --launches 4 --seconds 1800
arm=.work/search-20261216T090000-abcd/arms/serial   # the evidence directory search printed
ls "$arm/archive"                                    # spada plus proposed rewrites
id=spada                                             # or an agent candidate, e.g. w0.1
./run replay "$arm/archive/$id" --proof-only
./run diagnose "$arm/archive/$id"                   # list region IDs
region=time:kernel                                   # QUESTION:TARGET, targets from that list
./run diagnose "$arm/archive/$id" --region "$region"
./run validate "$arm" --repeats 3
```

### Commands

Every command except `public` stages a new directory under `compiler/.work/` (default `<command>-<YYYYmmddTHHMMSS>-<random>`; `--work DIR` must name a not-yet-existing path below `compiler/.work/`). Each writes `manifest.json` there: arguments, settings, source hashes, the Git head and dirty flag, every step and the verdict. The console gets a summary table; progress goes to stderr.

Job selection is uniform across `public`, `search`, `replay`, `diagnose`, `validate`, `calibrate` and `compile`: pass `--spec PATH [--spec-module Spec]` to compile any standalone Rocq `JOB_SPEC` file (default module `Spec`), or omit `--spec` to run the built-in Matmul plugin with `--tile MT,KT,NT` (alias `--shape`, default `2,3,2`, giving `(M,K,N) = (2·MT, 2·KT, 2·NT)` on the 2×2 grid).

| Command | Model | SDK | What it does |
| --- | --- | --- | --- |
| `compile [SPEC.v] [-o DIR] [bounds/options]` | yes | unless `--proof-only` | Compile a standalone Rocq `JOB_SPEC` file end to end into a Cerebras program bundle (`ir.json`, `abi.json`, `proof.v`, `evidence.json`, `*.csl`, `out/`). Bounds via `--tokens`, `--launches`, `--seconds` (or `SPADA_TOKENS`, `SPADA_LAUNCHES`, `SPADA_SECONDS`). |
| `public [--spec PATH] [--start spada\|cold] [--feedback F]` | no | no | Print the system prompt and native tool schemas exactly as sent. No staging. |
| `controls` | no | no | Build the frozen Matmul model, then run the Matmul proof controls. Writes `controls.json`. |
| `calibrate [--repeats N] [--proof-only]` | no | unless `--proof-only` | Controls, then prove, build and validate both private Matmul references. Writes `references/report.json`. |
| `replay SOURCE [--spec PATH] [--proof-only] [--launches N]` | no | unless `--proof-only` | Re-prove, and optionally rebuild, simulate and profile, an archived submission, a candidate directory or an IR JSON file. |
| `diagnose CANDIDATE [--spec PATH] [--region ID] [--launches N]` | no | yes | Without `--region`, list the stable region IDs. With it, run one deep diagnosis on a copy of the build. |
| `search [--spec PATH] [options]` | yes | yes | `--start spada` (default when the job provides a seed) optimizes an existing kernel; `--start cold` synthesizes from the contract alone. |
| `validate ARM [--spec PATH] [--repeats N]` | no | yes | Revalidate the frozen challenger and rerun the arm's selection policy in a new directory, e.g. after a crash. |
| `scale [--repeats N] [--no-deep] [--write]` | no | yes | Workload qualification on the Matmul references alone; see [Workload qualification](#workload-qualification). Exit `0` if a speed workload was selected, `1` if none. |

`search` (and `compile`) options, with defaults: `--strategy serial` (comma list of `serial`, `independent`, `shared`; arms run one after another with identical budgets), `--workers 4` (serial always uses 1; the others need at least 2), `--feedback deep` (`cycles`, `fast` or `deep`), `--tokens 500000`, `--launches 50`, `--seconds 7200` (per arm; these are also the maximums), `--repeats 3` (final validation timing samples), `--transport auto` (`cf`, `openai` or `claude`), `--model` (see below), `--call-timeout 600`, `--max-output 16384` (tokens per call) and `--context-tokens 32000` (compaction threshold per conversation).

Exit status is `0` when the command's gate passed, `1` when it failed or a run error was recorded, `2` for invalid usage or environment and `130` when interrupted. An interrupted run keeps its partial records but never validates or claims. For `search`, `0` means every arm completed without a run error. A loss, or no proved program, still exits `0`; read the verdict. A search refuses a directory that already holds search records, so every retry spends a fresh `--work`.

### Model endpoint

The default model is Z.ai's [GLM-5.3 on Workers AI](https://developers.cloudflare.com/workers-ai/models/glm-5.3/), `@cf/zai-org/glm-5.3`. It supports function calling. Workers AI lists it as requiring the Workers Paid plan or AI Gateway credits. Requests for this model set `reasoning_effort` to `low`; the model's default is `max`.

`--transport auto` picks one of four routes and records only the transport, model and host, never a key.

1. **`bunx cf ai run`** (default when no credential variable is set) reuses an existing Cloudflare CLI login. The harness never reads the CLI's stored credentials. Log in once, list the accounts, and choose one:

   ```bash
   bunx cf auth login
   bunx cf auth whoami
   export CLOUDFLARE_ACCOUNT_ID=...   # one account ID printed by whoami
   ```

   The CLI passes the request as one command-line argument, which Linux limits to 32 pages (128 KiB with 4 KiB pages). The harness refuses larger requests rather than truncating them; use the REST route for long contexts.
2. **Workers AI's [OpenAI-compatible endpoint](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/)** when `CLOUDFLARE_API_TOKEN` is set: the OpenAI Python SDK's asynchronous Chat Completions client against `https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/ai/v1`. The token needs Workers AI access on that account.
3. **Any OpenAI-compatible endpoint** when `OPENAI_BASE_URL` and `OPENAI_API_KEY` are set, with `OPENAI_MODEL` or `--model` naming the model. A custom base URL without `OPENAI_API_KEY` is refused, so Cloudflare credentials are never sent to a third-party URL. `--transport cf` with these variables set is a usage error.
4. **[Claude Code subscription](README.md#claude-code-subscription)** when `CLAUDE_CODE_OAUTH_TOKEN` is set without API credentials. Use `--transport claude` to select it explicitly even with other credentials present. Only Anthropic Messages receives the token. `--model` overrides `ANTHROPIC_MODEL` (default `claude-fable-5-2`).

```bash
# Route 2: Workers AI REST
export CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=...
./run search --strategy serial --tokens 49000 --launches 4 --seconds 1800

# Route 3: another OpenAI-compatible server
export OPENAI_BASE_URL=https://example.invalid/v1 OPENAI_API_KEY=... OPENAI_MODEL=...
./run search --strategy independent,shared --workers 4
```

The endpoint must return native tool calls. There is no text-action parser. A response that cannot carry the tools fails visibly. Credentials belong to the inference client only. Proof, lowering, compilation and simulation subprocesses get an allow-listed environment without them, and the recorder redacts any credential value it finds in a record.

## What is fixed and what is free

A human reviews a concise Rocq specification and its input/output interpretation. The evaluator freezes these, the semantic model, the permitted assumptions and the benchmark protocol before search. The specification alone defines mathematical correctness: a formal real-number refinement proof over the modeled IR, **not agreement with a reference implementation and not empirical testing**. Resource limits and the score determine which correct programs can run and win, not what answer they must produce.

The agent can change the algorithm, PE roles, intermediate layouts, number of phases, communication topology, buffering, local arithmetic (including fused multiply-adds and reordered or reassociated reductions) and schedule, within the structural subset the validator accepts (see [Coverage](#what-the-validator-covers)), and must prove the result itself. If a correct design falls outside that subset or the agent's proof does not close, the result is *unproved*, not *incorrect*. The harness never silently changes the spec, reduces the input domain, substitutes its own proof for the agent's or falls back to tests in place of proof.

## Generic Rocq-spec compiler architecture

The codebase enforces a strict four-layer separation of concerns so the core compiler has zero coupling to any specific kernel, baseline or experiment driver:

1. **Layer 1 — Specification & ABI (`JobSpec.v`, `agentic/job.py`).**
   - [`JobSpec.v`](JobSpec.v) defines the compiler-owned Rocq module type `JobSpec.JOB_SPEC`:
     - `grid : nat * nat` — the `(width, height)` PE rectangle;
     - `abi : list external_field` — every host-visible external 1-D array field (`name`, `length`, `scalar`, `role` in `Input | Output | InOut`, and `zero_init : bool`);
     - `valid : kernel -> list pe -> Prop` — the mathematical correctness, termination, channel-drainage, race-freedom and deadlock-freedom specification.
     Its `ExportABI` functor typechecks a user module against `JOB_SPEC` and extracts `grid` and `abi` as JSON; it also provides shared real-number semantics (`real_ops`), `abi_shape`, `deadlock_free` and `deadlock_intro`.
   - [`agentic/job.py`](agentic/job.py) strictly separates the core compiler contract from optional experiment hooks:
     - `FieldSpec`, `GridABI` (parsed from Rocq JSON via `extract_rocq_abi` or constructed by a plugin), `timing_inputs(abi)` (deterministic finite f32 bit patterns per uploaded field), `ProofSpec`, `OfflineCheckerSpec`, and `CompiledJob` (`name`, `abi`, `proof`, `contract_file`, `source_files`, `params`, optional `benchmark`).
     - `BenchmarkSpec` — a separate, optional dataclass holding experiment/benchmark hooks (`seed_root`, `references_fn`, `references_adaptation`, `reference_orders`, `seed_snapshot_fn`, `controls_fn`, `mismatch_diagnostic_fn`). Standalone Rocq specifications set `benchmark = None`.
     - `prepare_rocq_spec(directory, spec_file, *, spec_module="Spec")` compiles a standalone Rocq spec, audits its model, extracts its `GridABI`, and returns `(lib, job)`.
   - [`examples/PingDouble.v`](examples/PingDouble.v) is a standalone non-square 2×1 vector send-and-double `JOB_SPEC` (`u[4]` input, `v[4]` output; PE `(1,0)` computes `v[i] = 2 · u_00[i]` over exact reals) demonstrating end-to-end compilation via `./run compile --spec examples/PingDouble.v` with zero problem-specific Python code.

2. **Layer 2 — Generic Compiler Pipeline (`ir*`, `tactics`, `proof`, `runner`, `target`, `profile`).**
   100% problem-agnostic with zero Matmul, benchmark, or device-oracle coupling:
   - `ir_check.py` and `ir.py` validate and reify SpaDA IR strictly against `GridABI`.
   - `tactics.py` and `proof.py` render agent tactics (applying generic + `ProofSpec.forbidden_tactics` restrictions), compile and audit `Accepted.v` against `ProofSpec.goal_expr`, and optionally run `ProofSpec.offline`.
   - `runner.py` and `target.py` lower checked IR verbatim, compile with `cslc`, and simulate via the ABI-driven loader using `timing_inputs(abi)`.
   - `profile*.py` collects static ELF metrics, PE cycle imbalance, and deep traces/timestamp probes without problem assumptions.

3. **Layer 3 — Search & Evaluation Harness (`workspace*`, `search`, `session`, `evaluate`, `__main__`).**
   Generic agentic optimization and sealed timing comparison over any `CompiledJob`:
   - `workspace.py` / `workspace_syntax.py` manage allowlisted Gallina definitions and IR export.
   - `session.py` / `search.py` build problem-agnostic prompts and tool schemas from `CompiledJob` and coordinate `serial`, `independent`, and `shared` search.
   - `evaluate.py` runs fresh proof + build + interleaved timing validation, producing `'verified'` when `job.benchmark` provides no references or comparing against `BenchmarkSpec.references_fn` when present.

4. **Layer 4 — Problem Plugins & Experiment Drivers (`agentic/jobs/matmul/`, `qualify.py`, `benchmark.py`).**
   All Matmul-specific logic, baselines, proof controls, workload qualification and pilot orchestration live strictly in this outer layer:
   - [`agentic/jobs/matmul/`](agentic/jobs/matmul/): `__init__.py` (`Shape`, `GRID`, `DEFAULT_TILE`, `matmul_abi`, `matmul_proof_spec`, `matmul_job` attaching a `BenchmarkSpec`), `references.py` (SUMMA reference extraction), `seed.py` (editable seed snapshot), `controls.py` (positive/negative Matmul proof controls), and `witness.py` / `ieee.py` (historical concrete IEEE f32 diagnostic witness for the offline checker).
   - [`qualify.py`](qualify.py) and [`benchmark.py`](benchmark.py): baseline-only tile ladder qualification and multi-arm pilot supervision.

## First reviewed job: matrix product

The reviewed contract is the block between `BEGIN PUBLIC CONTRACT` and `END PUBLIC CONTRACT` in [`Matmul.v`](Matmul.v). It is defined independently of tiling, phases and SUMMA. The theorem `Matmul.valid` and the interface definitions after the block are public too; agents read them with `inspect("model", "Matmul.v")`.

**Inputs:** A of shape M×K and B of shape K×N, where `(M,K,N) = (2mt, 2kt, 2nt)`. In the proof they are arbitrary real matrices. On the device they are binary32 values: F32 is the storage ABI, not the semantics. Only dimensions and the interface are known at compile time. **Output:** C of shape M×N. The job computes a product, not an accumulation into a caller's C.

**Interface:** a fixed 2×2 rectangle of PEs. PE `(x,y)` holds external one-dimensional f32 arrays in column-major order:

```text
a[i + k*mt] = A[y*mt + i][x*kt + k]
b[k + j*kt] = B[y*kt + k][x*nt + j]
c[i + j*mt] must end as C[y*mt + i][x*nt + j]
```

The fixed loader writes `c = +0.0f` before the launch, inside the measured job and charged identically to every program; the contract states that `c` starts at zero. The program may overwrite the `a` and `b` buffers during execution; the initial A and B still define the expected C, and `c` is the only observed output. Every other field is private scratch with arbitrary real initial contents, and the proof quantifies over them. This replaces the original goal of defining C independently of its buffer's previous contents: the loader's zero is part of the interface, at its actual cost for every candidate and baseline.

Every `c` cell must equal the exact dot product over ℝ:

```text
C[i,j] = Σ_{k=0}^{K−1} A[i,k] · B[k,j]          (no rounding)
```

`Matmul.entry` writes this sum as a left fold from `0`; because the arithmetic is exact, the fold prescribes no order of operations. The kernel is interpreted with `Matmul.real_ops`: `+`, `−` and `×` are `Rplus`, `Rminus` and `Rmult`, `÷` is Stdlib `Rdiv` (total, with x/0 = 0), a fused multiply-add `fma(a, b, c)` is exactly `a + b·c`, and a finite f32 literal denotes its exact dyadic value. NaN and infinity literals have no real interpretation and are rejected before proof. Any implementation whose `c` provably equals the real product is legal: fused multiply-adds, reordered or reassociated reductions, split reductions and algebraic rewrites included. A stuck or incomplete run is not a valid answer.

### Trust model

Correctness and performance measurement are cleanly separated:

1. **Formal guarantee (sole correctness guarantee).** For every candidate, the Rocq refinement proof over exact reals (`valid candidate schedule`) is the sole correctness guarantee. It establishes mathematical correctness over ℝ for all inputs and arbitrary scratch contents, completion of every PE task, channel drainage, race freedom and deadlock freedom (see [Joint proof loop](#joint-proof-loop)). The compiler performs no empirical device-output numeric validation and enforces no per-job FP32 error budget.
2. **Trusted backend.** SpaDA lowering (`spada_bridge.decode` and the pinned optimized SpaDA pipeline) and `cslc` are **trusted**. The lowered CSL is compiled verbatim with no post-lowering rewrite (`csl == lowered_csl`). `build.json` and each simulation's `result.json` record `ir_sha256`, `abi`, `grid`, `fabric_dims`, `fabric_offsets`, `lowered_csl`, `csl`, `elf`, `inputs_sha256`, `outputs_sha256` and combined `output_sha256`.
3. **Simulator execution (timing and profiling only).** Only a proved candidate may consume simulator launches. The data-driven loader ([`agentic/runner.py`](agentic/runner.py)) uploads deterministic finite f32 inputs derived purely from `GridABI` (`job.timing_inputs(abi)` — plus zero-initialization for any `zero_init` field), launches once, reads back every downloaded field and the 48-bit PE timestamps, measures whole-job `sim_stats.json:cycle_count`, and checks that repeated timing samples reproduce identical output hashes (`output_sha256`).

### Fair performance comparison

- One fixed, ABI-driven loader ([`agentic/runner.py`](agentic/runner.py), run under `cs_python`) for every candidate and baseline: upload every field in `abi.uploads` (including zero-initialized outputs such as `c = +0` for Matmul), perform exactly one kernel launch, and read back every field in `abi.downloads` plus the per-PE timestamps. There is no model-supplied host code. Any extra packing, replication or redistribution runs **on device** inside the measured job.
- The score is `sim_stats.json:cycle_count` for the whole simulated job under that loader. Offline compilation, model and proof time are excluded from the latency score and charged to the search budget instead. Max local PE duration is a diagnostic, not the score.
- For Matmul, the references are stock and hand-cached SpaDA SUMMA, extracted from [`Summa.v`](../verif/Summa.v) at the requested tile. Both upstream variants accumulate with fused multiply-add IR nodes, which are valid refinements under the real contract. [`agentic/jobs/matmul/references.py`](agentic/jobs/matmul/references.py) still rewrites each `a + b*c` node into a separate multiply and add and labels the results `baseline-split` and `cached-split`; the earlier bit-exact protocol required this split, the current contract does not, and the historical measurements below use the split kernels. References carry no agent proof: the private offline checker (see [Offline checker](#offline-checker-private)) proves them, and they then go through the same proof audit, lowering flags, SDK, fabric and loader as a candidate. A reference that fails proof, build or clean simulation is recorded as incompatible and cannot be the target.
- The target is the **faster compatible reference** (when the job provides references). If none qualifies, there is no speed claim. A timeout or a stalled run is never counted as a speedup.
- Final validation (`compare` in [`agentic/evaluate.py`](agentic/evaluate.py)) reproves and rebuilds the frozen agent candidate (`challenger/`, or `winner/` in cold mode) and any job references from IR in a fresh directory, outside any search budget. The candidate's frozen agent proof is rechecked from scratch through the same gate; it is never re-proved automatically. Then `--repeats` timing samples per implementation are taken using `job.timing_inputs(abi)`, interleaved round-robin across implementations so drift affects all alike; repeated runs of the same implementation must reproduce identical `output_sha256` hashes. Cycle counts are medians, and a comparison requires identical build and loader protocols (ABI, lowering flags, fabric, `cslc` command, SpaDA source, loader hash, simulator threads).
- When the job has references, the claim is **`win`** only with at least 3 samples and when every candidate sample is below every sample of every compatible reference. It is `loss` when the candidate's fastest sample is slower than some compatible reference's slowest, and `tie` otherwise. Fewer samples give `insufficient_samples`. When the job has no references (such as a standalone Rocq spec compiled with `./run compile`), a proved, built, cleanly simulated candidate earns claim **`verified`**. The remaining outcomes are `no_candidate`, `candidate_unqualified`, `no_compatible_reference`, `unmatched_protocol`, `identical_reference` (same IR or lowered CSL as a reference) and, for `--proof-only`, `proof_only`; none of them is a speed claim.
- Start with `(M,K,N) = (4,6,4)` on the 2×2 budget to debug correctness and telemetry. Before a speed experiment, qualify a larger tile on the references alone ([Workload qualification](#workload-qualification)), then freeze dimensions, inputs, scoring and budgets before the first search. Never select a favorable size after seeing agent results. The larger workload is now frozen at `(12,12,12)` as `weak_signal`.

**Measurement noise (measured).** The same compiled SUMMA baseline at `(4,6,4)` (SDK 2.10.1 simulator, 5 simulator threads, `randSeed` 1, the same `out/` each time) gave whole-job `cycle_count` 8594, 8449, 8469 and 8358 over four untraced runs, a 2.8% spread. Four traced replays (`inst_trace`, `landing`, `router` and all three) gave 8170, 8360, 8448 and 8079, within a similar range, so no change is attributable to tracing. The per-PE timestamp differences were identical in all eight runs (231, 216, 225 and 210 cycles). The cause of the whole-job variation is not established. This is why final validation repeats samples and requires disjoint ranges before claiming a win.

## Agent interface

### Starting from optimized SpaDA

Before inference, `--start spada` (available for jobs that provide a seed, such as Matmul) extracts both schedules, proves them with the private offline checker, runs the pinned optimizing backend and measures each successful build once. This setup is outside the search budget, shared by all arms of that invocation and recorded in `seed/report.json`. The lower cycle count chooses the starting schedule, **not** the final winner. With no measured parent, the run fails before inference. Final validation timings are never sent to the agent.

SpaDA emits optimized CSL, not another editable Gallina kernel. Workers get both views: `inspect("csl", "spada")` lists generated files and `inspect("csl", "spada/code_0_0.csl")` pages through one; `inspect("workspace")` shows the editable generator at revision 1, root `summa`. Its Rocq export must hash to the exact proved input of that build. Change helpers such as `local_compute` or `communications`, not the CSL. Every rewrite goes through the same proof, optimization and measurement gates. The seed is installed as a proof-free `agentic.submission.v1` entry, so `inspect("proof", "spada")` has nothing to show; any changed IR needs the agent's own proof. Resubmitting the seed's exact IR reuses the seed and earns no measurement. `checkout("spada")` restores the parent.

`--start cold` instead starts from revision 0 with no kernel, reference code or measurements. In either mode `inspect` provides the contract, syntax guide, an unrelated example, the compiled Rocq model and, after a valid `check`, the exact proof context. The controller owns all authoritative state.

### Proposal format

Each worker has a private, persistent workspace ([`agentic/workspace.py`](agentic/workspace.py)) of named, non-recursive Gallina definitions `name : type := body`. Definitions may use pure functions, lists, local structural `fix`, the core datatypes and the SpaDA IR constructors. A root definition of type `kernel` builds a `Spada.kernel` for this specialization. A generator may be convenient, but the proof is for every input value at the requested shape, **not** for every possible shape.

An edit names one definition and the workspace revision it applies to, so stale edits are refused. Every revision is stored immutably:

```json
{"format": "agentic.workspace.v1", "revision": 3,
 "definitions": [{"name": "cell", "type": "string -> nat -> expression",
                  "body": "fun s i => Slice (named s) [int (Z.of_nat i)]"}]}
```

Definitions are listed in dependency order. Checking a root evaluates `Spada.export root` in Rocq and returns the kernel as JSON data. That JSON, not the Gallina text, is the kernel the controller hashes, deduplicates, proves, lowers and measures. A submission freezes the snapshot, the IR hash and the agent's exact proof text in `archive/<id>/submission.json`:

```json
{"format": "agentic.submission.v2", "id": "w0.3", "worker": 0, "parent": "w0.2",
 "root": "kernel_main", "revision": 7, "hypothesis": "...", "prediction": "...",
 "ir_hash": "<sha256 of the canonical IR JSON>",
 "proof": "unfold Matmul.valid. ...", "proof_sha256": "<sha256 of the proof text>",
 "shape": [2, 3, 2],
 "snapshot": {"format": "agentic.workspace.v1", "revision": 7, "definitions": []},
 "snapshot_sha256": "<sha256>"}
```

Here `definitions` and `proof` are abbreviated; they hold the full snapshot and tactic text. `agentic.submission.v1` has the same fields without `proof` and `proof_sha256`. The controller writes v1 only for the installed SpaDA seed, and the historical archives use it; a v1 entry carries no agent proof and is always proved by the offline checker. The same directory holds `record.json` (outcome summary, resubmissions and diagnoses), `checked.json` (the IR re-exported by the proof, if proved) and `evaluation/` (`proof.v`, `proof/` with the generated `Accepted.v`, logs and `evidence.json`, then build, simulator runs and profile). `./run replay archive/<id>` rebuilds the IR from the snapshot in a fresh workspace, requires the same IR hash, recovers the recorded proof (its SHA-256 must match every record) and re-evaluates it without a model call.

### Tools

All tools are native function schemas; `./run public` prints them.

| Tool | What it does |
| --- | --- |
| `inspect(subject, target?)` | `contract`: the public block verbatim from the job's spec file plus the `GridABI` interface, semantics and structural subset. `syntax`, `example`: the workspace grammar and one unrelated 2×1 send/receive kernel. `workspace`, `ir`, `regions`, `candidate`: the worker's own definitions, a slice of the last checked IR, stable region IDs, or a visible candidate's metadata and definitions. `model`: list the compiled Rocq sources (the job spec and its `verif/` dependencies) and the other `verif/*.v` files as read-only examples, or page one by line range; private offline checkers (e.g. `MatmulChecker.v`) are never listed. `context`: the exact Rocq prefix through `Proof.` for the last valid check. `proof`: a visible candidate's submitted tactics. `csl` (optimization mode only): SpaDA's generated CSL. Pages hold at most 6,000 characters and return a `next` target. |
| `edit(revision, definitions?, remove?, root?)` | Apply up to 24 definition replacements and 24 removals in order against a revision, each step a new revision, stopping at the first elaboration error. Optionally check a root afterwards. |
| `check(revision, root)` | Materialize the IR and run the structural validation against `job.abi`. Returns a static summary, changed IR paths, any already-proved duplicate and, if valid, the job's fixed goal (`job.proof.goal_expr`) with the derived PE schedule. No proof, no simulator cost and no correctness claim. |
| `submit(revision, root, proof, hypothesis, prediction)` | `proof` is required. Freeze the snapshot and proof; reuse an already-proved IR, or an identical failed (IR, proof) pair, without checking again; otherwise check the proof and, only if proved, build and simulate once. Returns the candidate (`id`, `parent`, `status`, `proved`, `validated`, `cycles`, `ir_hash`, `structure`), the first failed gate (for a failed proof, the tail of Rocq's output), the profile for the `fast` and `deep` arms, and deltas against the parent and the best visible candidate. |
| `profile(kernel)` | Cached measurement and deltas for a visible candidate. No launch. |
| `diagnose(kernel, region)` | `deep` arm only. At most one launch for one `time:`, `exec:` or `wait:` question about a region (see [Deep diagnosis](#deep-diagnosis)); returns findings, uncertainty and a next probe. |
| `history()` | Bounded parent graph (`id <- parent: cycles or status, structure, hypothesis`), failure counts, findings and remaining budget. |
| `checkout(kernel)` | Restore a visible candidate's exact definitions as a new revision. |

Besides the common parent in optimization mode, serial and independent workers see only their own candidates; another worker's ID gives the same error as an unknown one. Shared workers see every candidate in their arm. Deduplication is per worker, or arm-wide for `shared`. Resubmitting the parent does not earn a new measurement or count as an agent discovery.

**One turn:** send the context and tool schemas, validate each call's JSON arguments against its schema, execute it, persist the observation, and return results under their call IDs. The model can stop a trajectory but cannot approve a kernel. Old messages are compacted into candidate IDs and findings once a conversation passes `--context-tokens`; exact submissions and tool results stay on disk outside the context window.

### Trust boundary

1. **Syntax.** Agent workspace text is parsed into a small allowlisted AST ([`agentic/workspace_syntax.py`](agentic/workspace_syntax.py)) and reprinted with fully qualified names. Raw definition text never reaches Rocq, so no vernacular, import, tactic, notation, attribute, axiom, extraction directive or path can be smuggled in through a definition. Rocq runs in a fresh directory with a scrubbed environment and limits on memory, CPU time, output size and wall time. Diagnostics are truncated and have filesystem paths removed.
2. **Data, not code.** The evaluator accepts only the exported JSON. [`agentic/ir.py`](agentic/ir.py) decodes it, checks the supported subset and `job.abi`, and derives the `run_phased` PE order from the candidate's own communication. It then reconstructs a closed Gallina term from fully qualified constructors. No agent `.vo` file or Gallina text enters the proof build.
3. **Proof.** The agent writes the proof; the controller owns the theorem. [`agentic/proof.py`](agentic/proof.py) writes `Accepted.v` from `job.proof.header` (Stdlib `Reals Lra RealField ZArith String Bool List Lia`, the compiled model modules and the job's spec module), the reconstructed `candidate` and derived `schedule` definitions and `Theorem accepted : <goal_expr>. Proof.`: exactly the text `inspect("context")` shows. [`agentic/tactics.py`](agentic/tactics.py) renders the agent's text (printable ASCII, at most 60,000 characters) one period-terminated sentence at a time. Comments are erased; bullets, braces and `all:`, `!:`, `N:`, `N-M:` and `N,M:` selectors pass through; `Show.` is the only command; every other sentence becomes `idtac; ( … ).`, so a declaration, `Qed`, import or other vernacular can only fail to parse as a tactic. The generic identifiers `admit`, `give_up`, `external`, `ltac2`, `native_compute`, `exact_no_check`, `vm_cast_no_check`, `native_cast_no_check` and `change_no_check` — plus any job-specific `ProofSpec.forbidden_tactics` (such as `MatmulChecker` for Matmul) — are refused before Rocq runs. The controller appends `Qed.` and compiles under the proof limits. A separate file then runs `Print Assumptions` on the theorem, so agent-controlled output is never parsed as the audit, and accepts only axioms of the Stdlib real-number basis recorded by `prepare` (`real_assumptions` in `model.json`: the assumptions of `Rplus_comm`, `Rmult_assoc`, `Rmult_plus_distr_l`, `Rinv_l`, `total_order_T`, `Rle_dec` and `completeness` in the pinned library, which include `sig_forall_dec`, `sig_not_dec` and `functional_extensionality_dep`). Parsing is strict: every line after `Axioms:` must be one `name : type` entry, so no other section can pass unnoticed. It rechecks the proof object with `rocq check`, then extracts `Spada.export candidate` and requires it to equal the submitted JSON exactly. Any optional offline automation library (`ProofSpec.offline`, such as `MatmulChecker`) is built in a separate `automation/` tree that is never copied into a search arm or put on the agent proof's load path. The agent can repair its program and its proof, never the theorem, the observer or the audit. Identical kernels are deduplicated by the canonical IR hash, not by generator text.
4. **Backend (trusted).** Only the checked JSON is lowered verbatim by [`spada_bridge.decode`](../verif/spada_bridge.py) and the pinned [optimized SpaDA pipeline](https://github.com/spcl/spada/blob/984975fe02c781e956cd493bc309ec959b6b9165/spada/lowering/spatial_ir_to_csl.py#L27-L101), then compiled unchanged by `cslc` ([`agentic/target.py`](agentic/target.py)). The IR hash, proof evidence, CSL and ELF hashes, lowering flags, `cslc` command, loader hash, input hashes and output hashes are linked in `build.json` and each run's `result.json`. SpaDA lowering and `cslc` are trusted components of the compiler, not formally proved.

## Joint proof loop

`Matmul.valid mt kt nt k sched` states **direct refinement** of the real specification, not equality with SUMMA. Every PE of the 2×2 grid declares extern f32 fields `a`, `b` and `c` of the tile sizes, and for all real A, B and all real initial contents of every other field:

- `SpadaDataflow.run_phased` over `Matmul.real_ops` with the order `sched` succeeds, every PE runs every one of its tasks, no PE outside the 2×2 grid has any, and every channel is empty at the end;
- every `c` cell equals `Matmul.entry`, the real dot product;
- `race_free k` holds, so the values do not depend on the order of map iterations;
- the extracted rendezvous event system of `k` can never get stuck (stated with `SpadaDeadlock.init_state`, `rstar`, `rstep` and `final`; `SpadaDeadlock.kernel_check_sound` derives it from the decidable check).

The controller derives `sched` from the candidate's communication ([`agentic/ir.py`](agentic/ir.py)); the agent never supplies it.

**Reading.** All inspection is read-only. `check` returns the goal and schedule. `inspect("context")` shows the exact file the proof is appended to. `inspect("model", …)` pages `Matmul.v`, the semantics and the other `verif/*.v` sources; only the fixed header's imports are in scope. Besides the contract, `Matmul.v` provides proof infrastructure: `run_phased_hom` and `pe_program_hom` transfer a run along any `data_ops` homomorphism; `Matmul.sym`, `interp`, `norm` and `interp_norm` give a symbolic term algebra interpreted in ℝ; `initial_rel` and `expected_rel` relate the symbolic and real initial memories and expected outputs; `run_phased_frame` confines a run's channels; `tasks_outside` and `run_phased_pc_outside` dispose of off-grid PEs. `valid_intro` reduces `Matmul.valid` to closed checks on one symbolic run (`sym_out`, `sym_ran` and `sym_left` give its outputs, task counts and leftover channel contents) plus the real equality of each interpreted cell; `valid_of_run` is the same reduction for an explicit run, and `deadlock_intro` derives the deadlock conjunct from `SpadaDeadlock.kernel_check`. The harness prescribes no proof strategy.

**Checking.** `submit` checks the proof before any build. A failed proof returns gate `proof` with the tail of Rocq's output, paths removed, including any `Show.` goals. It costs proof time from the arm's wall-clock budget but no simulator launch. The agent may resubmit the same IR with new tactics or change the kernel. An identical failed (IR, proof) pair is reused without rechecking; once an IR is proved, later submissions of it reuse that candidate and are neither re-proved nor re-measured. Only a proved kernel is lowered and may reserve a launch. Each Rocq or OCaml step has a 600 s wall-clock, 8 GiB address-space and 64 MiB output limit. An interface or IR error found by the validator before proof makes a candidate `incorrect`; an unsupported construct, a statically stuck or deadlocking schedule, a resource limit or a proof that does not close leaves it *unproved*.

**Freezing and replay.** The proof text is frozen in `submission.json` (`proof`, `proof_sha256`) and `evaluation/proof.v`, and `evaluation/proof/evidence.json` records the statement, assumptions, proof, IR, model and `.vo` hashes. `freeze` copies `proof.v` with the selected candidate. `replay`, `validate` and final validation recheck that exact text from scratch through the same gate, and refuse a proof whose hash differs from any record. An agent submission is never re-proved automatically.

### Offline checker (private, optional per job)

A job's `ProofSpec` may optionally declare a private `OfflineCheckerSpec`; standalone Rocq specs omit it. For Matmul, [`MatmulChecker.v`](MatmulChecker.v) proves kernels that come without an agent proof: the SpaDA references and seed, the controls and v1 replays. It is never staged in search arms. `MatmulChecker.check` decides a sufficient condition and `check_sound` proves it implies `Matmul.valid`, so `MatmulChecker.certify` is one `vm_compute`. The checker runs the kernel once over `Matmul.sym`, where inputs and scratch cells are symbolic leaves and a fused multiply-add expands to `a + b·c`. It normalizes each `c` cell only by commutativity of individual `+` and `×` and compares with the ordered dot product. It therefore proves fused and split SUMMA alike, but not a reordered reduction, which is valid and needs a hand proof.

When it fails, `MatmulChecker.diagnose` names the first failed gate: `shape`, `schedule`, `race`, `extraction`, `deadlock`, `stuck`, `incomplete`, `undrained` or `mismatch`. Only `shape`, an interface violation, makes the kernel `incorrect`; every other gate leaves it *unproved*, because it may reflect the checker's incompleteness. A `mismatch` is reported as gate `unclosed`. The Matmul plugin ([`agentic/jobs/matmul/witness.py`](agentic/jobs/matmul/witness.py), [`ieee.py`](agentic/jobs/matmul/ieee.py)) may attach `ieee_difference`: a concrete IEEE f32 run in the model (`MatmulChecker.execute`, private scratch filled with 1.0, −0.0, NaN and the smallest subnormal) whose output differs from the historical bit-exact IEEE reference. That is a regression diagnostic, not a counterexample to the real claim.

The dataflow model's assumptions are part of the claim: tasks run atomically in the derived phase order against unbounded FIFO channels, and the host is always ready. A successful value run alone is insufficient; the race and deadlock checks are separate obligations, and [`Crossed.kernel`](../verif/SpadaDeadlock.v) is the existing negative control for the latter. Arbitrary asynchronous-trace equivalence is **not** claimed.

### What the validator covers

The pre-proof validator ([`agentic/ir_check.py`](agentic/ir_check.py)) accepts a strict subset of SpaDA IR parameterized by `job.abi` (`GridABI`). Anything outside it is reported as `unsupported` and never reaches the proof or the simulator, even if it is correct.

- One `Place` block first, covering exactly the `W×H` PE grid from `(0,0)`. Fields are f32 scalars or one-dimensional f32 arrays of literal length. The external fields must match `abi.fields` (names, types and lengths), within `abi.max_words` (default 12,288) f32 words per PE. No kernel parameters or arguments.
- External fields whose `initialized_on_entry` is true (`input`, `inout`, or `zero_init` outputs) start initialized; non-`zero_init` outputs and all scratch fields must be written before they are read.
- Top level holds the `Place`, then `Dataflow` and `Phase` blocks (no nested phases). Compute grids use literal ranges within the `W×H` grid, with at most one compute block per PE per phase.
- Streams are `Relative`, carry f32 and have a static nonzero offset; explicit hops must sum to that offset, and an explicit channel is 0 to 23. Each stream has a single sender and a single receiver, and every value sent is received. Multicast, extern streams and `Close` are unsupported.
- Statements: assignment to a scalar or one array element, `Send` of a whole array or one element, `Receive` into a whole array, `Foreach` over a stream, `Map` (element-wise at the map index), `For`, `Await` and `AwaitAll`. `Async` is unsupported, and a `Send`/`Receive` completion must be awaited by the very next statement (`SpadaRaces.race_free`). Loops have one i32 index and one `start:stop[:step]` range whose bounds must be constant-foldable integer expressions with no variables (literal arithmetic is allowed), because SpaDA evaluates them at lowering.
- An array-store index must be lowerable by SpaDA's `emit_assignment`: an i32 literal, a bare loop, map or foreach index variable, or variable-free integer arithmetic (unary minus, `+`, `-`, `*`, `%`). Bare compute coordinates (`x`, `y`), arithmetic on coordinates or variables, `/`, comparisons and boolean indices are rejected as `unsupported`.
- `Dataflow` grids must be disjoint within a phase and at top level; overlapping grids are rejected as `unsupported`, matching SpaDA's subgrid canonicalization.
- Control flow and indices depend only on i32 values: coordinates, loop indices and literals, never f32 data. f32 arithmetic is limited to `+`, `-`, `×`, `÷` and fused multiply-add. f32 negation is unsupported. Constants are i32 integers, booleans or finite f32 bit patterns. The validator does not constrain how outputs are computed; whether they satisfy `valid` is for the agent's proof to establish.
- Reads of uninitialized scratch, i32 overflow, out-of-bounds indices and programs exceeding 5,000,000 statement executions are rejected. If no order completes every task, the failure names each blocked PE, phase and channel; leftover data names each undrained channel.

Every new specification, specialization, program and proof is checked from scratch.

A second, narrower checker exists in [`FftProofs.v`](../verif/FftProofs.v) for literal-index array arithmetic and blocking whole-array transfers. In [`Exchange.v`](Exchange.v) the proposal reverses both ends of an FFT exchange atomically. Either endpoint alone can deadlock at capacity one. The fixed theorem checks successful, equal `run_view` results with unrelated scratch contents. `outcome_unique` extends that result to arbitrary schedules and channel capacities at least one **in that machine**. This is useful for testing the proof boundary, not a source of mathematical matmul correctness.

## Search experiment

All strategies use the same endpoint, model, tool versions, starting information and aggregate limits. One model runs in multiple contexts, not different models for different roles.

| Strategy | Information available to each worker |
| --- | --- |
| `serial` | One persistent session; revise failures and branch from its own candidates. |
| `independent` | Several isolated workspaces with the same starting information but no sharing of rewrites. |
| `shared` | Workers may branch from immutable candidates and see findings within this arm. Alternatives with different PE roles, message patterns or arithmetic schedules are preserved, not only the current winner. |

**Long pilot limits per strategy per workload:** 500,000 total input plus output tokens, 50 simulator launches and two hours elapsed, whichever runs out first. These are the CLI defaults and maximums. All workers count together, including repeated context, repairs and every diagnostic replay. Tokens are reserved before each call and reconciled against reported usage; a launch is reserved before each simulation and refused once the cap is reached. Individual proof jobs, logs and inference calls are bounded separately. Final validation is outside the search budget and identical for every arm.

Each arm writes `records/` (prompt, tool schemas, events, transcripts and index), `archive/<id>/` per candidate (snapshot, proof and evaluation) and `search.json` (agent ranking, stop reason and budget statistics). The common parent does not count toward agent proof or submission totals. The best measured rewrite is frozen, with its `proof.v`, as `challenger/` before validation. The **selected output** is `winner/checked.json`; `manifest.json` names the implementation and its validation directory with the compiled artifacts. `validate` retries the challenger, not a previously retained baseline.

### Historical protocol

Every measurement below (workload qualification, the six-arm pilot, the 32-arm experiment, the replay artifact and the context study) was taken under the earlier IEEE bit-exact protocol, and none has been rerun under joint proof synthesis. That protocol differed from the current one as follows:

- The contract was an RN32 recurrence: `s[0] = +0`, `s[k+1] = RN32(s[k] + RN32(A[i,k] × B[k,j]))` with separately rounded `Times` and `Plus` of `ReferenceArithmetic.binary_reference`, over arbitrary binary32 inputs including NaN and infinity. Fused multiply-adds and reordered reductions did not satisfy it.
- Agents wrote kernels only. The controller proved each one automatically with the fixed `Matmul.certify` checker; submissions were `agentic.submission.v1` without a proof.
- The earlier harness also compared device outputs empirically against a host reference across multiple fixed and random input cases (with an on-device NaN-canonicalization pass); that device-output comparison and post-lowering pass have been removed in favor of pure formal refinement over exact reals with a trusted backend.
- A symbolic mismatch was refuted by a concrete IEEE run, reported as `incorrect` with gate `witness`.

So "proved", "incorrect" and "compatible" in those results refer to that protocol. Their cycle counts are whole-job simulator measurements of the builds named.

### Workload qualification

[`qualify.py`](qualify.py) runs no model and reads no agent result. It walks a fixed ladder of local tiles, `2,3,2`, `4,4,4`, `6,6,6`, `8,8,8`, `12,12,12` and `16,16,16`. On every rung it proves, builds, validates and measures both adapted references through the same `compare` path as final validation, with 5 `fast` samples each. Its `CRITERIA`, fixed in the file before any larger measurement, apply to the fastest compatible reference:

| Gate | Threshold |
| --- | --- |
| Compatible | A reference proves, builds and simulates cleanly. |
| Evaluation cost | Proof, build and one launch take at most 240 s, so at least 30 serial evaluations fit one arm. |
| Memory headroom | Largest per-PE allocated RAM at most half of 48 KiB. |
| Kernel share | Median slowest-PE kernel cycles at least 25% of the median whole-job `cycle_count`. |
| Signal over noise | Median slowest-PE kernel cycles at least 10× the whole-job sample range. |

The selected workload is the smallest rung above `2,3,2` passing every gate. If no rung passes the last two, the largest rung passing the others is selected and flagged `weak_signal`. If no larger rung has a compatible reference, there is no ranking workload. Escalation stops at the first qualifying rung. One deep diagnosis per compatible reference at the selected rung checks that the deep tools report something useful; it never enters selection. `--write` stores a sanitized summary, without paths, IR, CSL or traces, in `qualification_results.json`. Its reference timings are private calibration data that no session tool exposes.

**Measured selection (in `compiler/qualification_results.json`, earlier protocol).** All 7 controls behaved as expected. The target is `cached-split`, and the frozen larger workload is local tile `6,6,6`, global `(M,K,N) = (12,12,12)`, flagged **`weak_signal`**:

| Rung | Evaluation s | PE RAM (B) | Kernel share | Kernel / jitter | Result |
| --- | --- | --- | --- | --- | --- |
| `2,3,2` | 11.7 | 5078 | 0.037 | 88.7 | Fails kernel share. |
| `4,4,4` | 28.8 | 7302 | 0.1029 | 160.8 | Fails kernel share. |
| `6,6,6` | 133.5 | 12182 | **0.2351** | 1083.0 | Passes all but kernel share (threshold 0.25); selected as `weak_signal`. |
| `8,8,8` | — | — | — | — | Neither reference builds: lowering timed out at 300 s. |

At `6,6,6`, `cached-split` has median 13,817 whole-job cycles (samples 13,814 to 13,817) and `baseline-split` 14,545 (14,540 to 14,554). A proof takes at most 36 s, and the target's build takes 89.6 s to lower and 5.2 s to compile. Because kernel share falls just below 25%, a result on this workload is labelled `weak_signal`, not a fully qualified speed workload.

The deep probes at `6,6,6` are diagnostics only and do not rank. The `exec` trace shows 432 `fmul` and 432 `fadd` per PE and 861 idle cycles in a 3,252-cycle window on PE `(0,0)`. The `time` probe on PE `(1,0)` shows that instrumentation perturbs the run: 3,678 instrumented cycles against 3,237 clean, with a 38-cycle calibrated mark cost and 1,945 corrected cycles in `task_slot_4`. Timing claims therefore use clean runs only.

```bash
nix develop
cd compiler
./run scale --write      # same as qualify.py's main; --repeats 5 and deep probes by default
```

### Benchmark driver

New `benchmark.py init` plans freeze `--start spada` by default. Pass `--start cold` to repeat the original protocol. Existing plans without that setting remain cold. The report keeps the challenger's measurements separate from the selected kernel; retaining SpaDA never counts as an agent win.

[`benchmark.py`](benchmark.py) runs the strategy × workload pilot through the public CLI. It uses only the standard library and runs under the shell's `$PYTHON`. `init` freezes one plan in `compiler/.work/bench-NAME/plan.json`: the small `2,3,2` workload and the large tile frozen in `qualification_results.json`, the three strategies, per-arm caps (default and maximum 500,000 tokens, 50 launches, 7,200 s), `--feedback deep`, `--workers 2` for the parallel strategies, 5 validation repeats, per-arm and total memory limits, and at most `--parallel` arms running at once (default 3, one workload's three strategies; the pilot ran two waves of three). `init --small-only` starts with only the small workload and `extend --large` later adds the large one. `run` starts each selected arm (optionally filtered with `--arms`) as a fresh `./run search` process with its own `--work` directory in a resource-limited systemd user scope. `check` is a preflight without model calls; `status`, `report` and `table` read the ledger.

```bash
# From the repository root, with model credentials exported (see "Model endpoint").
nix develop -c bash -c 'cd compiler && "$PYTHON" -B benchmark.py init --bench pilot'
nix develop -c bash -c 'cd compiler && "$PYTHON" -B benchmark.py check --bench pilot'
nix develop -c bash -c 'cd compiler && "$PYTHON" -B benchmark.py run --bench pilot --confirm-live'
nix develop -c bash -c 'cd compiler && "$PYTHON" -B benchmark.py table'
```

`run` spends model tokens only with `--confirm-live`. Recovery never double-spends silently. An attempt that stopped before its search began is retried automatically, at most twice. A finished search whose validation was lost is revalidated with `./run validate`, without model calls. An attempt that spent model budget without finishing is rerun only with `--retry-spent ARM`, and only if the aggregate cap still covers a full arm. Every attempt stays in the report. A change to sources or prompts between runs is refused unless `--accept-source-change` is given, which is recorded.

`compiler/benchmark_results.json` (schema `spada-bench/1`) records the frozen protocol, toolchain and source hashes, the resolved endpoint (transport, model and host), per-arm search statistics and validation reports, and a per-arm speed label. A speed comparison qualifies for a speed label only if a frozen winner passed fresh validation, a compatible baseline exists, the claim is `win`, `tie` or `loss`, and the workload is `qualified` or `weak_signal` (or the small debug workload); only `win` is a speedup. Otherwise the label states why and lists the non-qualifying timing samples separately. The file contains no prompts, hypotheses, credentials, user names or absolute paths, and the writer refuses to save one that does.

**Measured pilot (`compiler/benchmark_results.json`, status `complete`, earlier protocol).** Six arms ran in two waves of three (all three strategies on the small debug workload, then on the frozen large `6,6,6` workload), with `--feedback deep`, two workers for the parallel strategies, and the per-arm caps above. All six arms completed, each stopping at its token cap. Totals across all attempts: 2,914,502 tokens, 197 model calls and 1 search simulator launch. "Proved" below counts proof success only; a proved proposal still has to build and simulate to become a measured candidate. These numbers describe this pilot only; they are not a performance result for any kernel.

| Workload | Strategy | Proved / submitted | Outcome | Fresh validation |
| --- | --- | --- | --- | --- |
| Small `2,3,2` (debug) | serial | 0 / 2 | Both rejected as incorrect. No verified implementation. | References qualified; no candidate. |
| Small | independent | 4 / 6 | All 4 proved proposals failed to build; 1 unproved and 1 incorrect. No verified implementation. | References qualified; no candidate. |
| Small | shared | 1 / 2 | One measured candidate. | Tied `cached-split`: both 7,192 cycles, speedup 1.0, `clear_win` false. A tie is not a speedup. |
| Large `6,6,6` (`weak_signal`) | serial | 3 / 9 | All 3 proved proposals failed to build. No verified implementation. | `cached-split` 13,816, `baseline-split` 14,542; no candidate. |
| Large | independent | 0 / 6 | All 6 rejected as incorrect. No verified implementation. | `cached-split` 13,812, `baseline-split` 14,543; no candidate. |
| Large | shared | 4 / 4 | All 4 proved proposals failed to build. No verified implementation. | `cached-split` 13,815, `baseline-split` 14,545; no candidate. |

The only measured candidate is on the small debug workload, where it ties the faster reference (same 7,192-cycle median, overlapping samples, `clear_win` false); a tie is not a speedup. On the large `weak_signal` workload, all references remained compatible (fresh `cached-split` medians 13,812 to 13,816, `baseline-split` 14,542 to 14,545) but no candidate was verified, so there is **no speed claim**. The small workload exists for correctness and telemetry, and the large one has a kernel share below 25% (see [Workload qualification](#workload-qualification)); neither supports a general claim about the strategies. The 197 model calls and 2.9 million tokens also show the pilot's cost, not a convergence result.

**Final 32-arm experiment (`compiler/experiment_results.json`, schema `spada-experiments/1`, earlier protocol).** This supersedes the six-arm pilot as the experiment record; the pilot is not part of its totals. Six batches ran with `@cf/zai-org/glm-5.3` over the Workers AI OpenAI-compatible endpoint and SDK 2.10.1, starting from cold arms: a `control` and a `repair` batch at 250,000 tokens per arm (before and after prompt and lowering-diagnostic changes, `fast` feedback), `cycles`, `fast` and `deep` batches at 450,000 tokens per arm on both the debug `2,3,2` and large `6,6,6` workloads, and a two-arm four-worker diagnostic at tile `4,4,4` with 300,000 tokens per arm. Search caps were 1,800 s and 12 launches per arm; fresh validation repeats were 5. Runs were not seeded replications, so they do not isolate a causal effect of feedback, worker count or prompt changes.

| Batch | Feedback | Tokens/arm | Arms | Submitted / proved / measured | Validation outcomes |
| --- | --- | --- | --- | --- | --- |
| control | fast | 250,000 | 6 | 9 / 1 / 0 | 6 no candidate |
| repair | fast | 250,000 | 6 | 1 / 0 / 0 | 6 no candidate |
| cycles | cycles | 450,000 | 6 | 14 / 7 / 7 | 3 loss, 1 tie, 2 no candidate |
| fast | fast | 450,000 | 6 | 12 / 6 / 6 | 4 loss, 1 tie, 1 no candidate |
| deep | deep | 450,000 | 6 | 3 / 2 / 2 | 1 loss, 1 tie, 4 no candidate |
| workers (`4,4,4`) | fast | 300,000 | 2 | 3 / 3 / 3 | 1 loss, 1 tie |

Totals over all 32 arms: 11,274,916 tokens, 847 model calls, 19 search launches, 1,078 fresh validation runs, 42 submitted, 19 proved and 18 measured proposals (the remaining statuses were 22 incorrect, 1 build_failed and 1 unproved), with 9 losses, 4 ties and 19 no-candidate outcomes. No arm produced a speedup:

- **Large `6,6,6` (`weak_signal`):** the three freshly measured candidates all lost to the faster compatible reference: `cycles/large-shared` 28,908 vs 13,817 cycles, `fast/large-serial` 29,251 vs 13,815, and `fast/large-shared` 16,650 vs 13,818. The other 12 large arms produced no candidate. There is no verified implementation on the ranking workload and no speed claim.
- **Debug tiles:** four finalists tied and six lost; differences of medians inside overlapping sample ranges are not wins. The `workers` batch is a four-worker diagnostic at `4,4,4`, not a matched comparison of worker counts.
- **Budget observation:** no search reached candidate measurement at 250,000 tokens; higher-budget batches and the four-worker diagnostic did.

**Historical results versus current checks.** The 32-arm measurements predate changes made after the wave. In `Matmul.v`, `field_shape` is now a conjunct of `valid`, so the theorem statement itself requires extern f32 fields `a`, `b`, `c` of the tile sizes on every PE. The automatic checker (then `Matmul.check`, `certify` and `diagnose`, now in `MatmulChecker`) already enforced those checks during the wave, so acceptance and rejection of kernels is unchanged and no recorded wave verdict is affected; only the standalone theorem was strengthened. In `agentic/ir_check.py`, the pre-proof validator now also rejects, as `unsupported` (hence unproved, not incorrect), store indices that SpaDA's `emit_assignment` cannot lower (only i32 literals, bare loop/map/foreach index variables or variable-free integer arithmetic are accepted; bare compute coordinates are not), loop bounds that are not constant-foldable integer expressions, and overlapping `Dataflow` grids within a phase or at top level. Results that actually lowered and built remain compatible, since these patterns fail lowering or compilation. Proof-only or failed entries that used them would now be rejected earlier as unproved. No recorded result was re-run under the stricter validator; a fresh replay builds a fresh model with updated hashes. An independent model-free check of the new validator over all 37 distinct historical proved IRs with proof evidence found all 25 measured candidates and references still accepted, and all 12 `build_failed` IRs rejected before proof (11 store index, 1 `Dataflow` overlap).

**Workspace resource limit.** Each workspace Rocq process for elaboration and IR export has a 4 GiB memory limit and a 120 s timeout, separate from the proof limits. Large unrolled proposals can exhaust it; agents saw a generic resource-limit message. A model-free replay of the `repair` `large-serial` revision 37 ran out of memory at 4 GiB but materialized at 12 GiB. The search limits were not raised. Workspace failure counts therefore include this limit, not only ill-typed proposals.

**Verified replay artifact and post-search trace.** The first proved and validated `6,6,6` candidate (`cycles` batch, `large-shared`, `w1.0`, IR hash `f6b1854f…`) is archived at [`experiment_artifacts/cycles-large-shared/submission.json`](experiment_artifacts/cycles-large-shared/submission.json) (SHA-256 `058c7fe9…`). It was published after all searches and was not a search input. From `compiler/`:

```bash
./run replay experiment_artifacts/cycles-large-shared --tile 6,6,6 --proof-only
```

At the time, its automatic proof covered all binary32 inputs of the RN32 recurrence in the dataflow model, and the unverified backend and output ABI were checked empirically on nine simulator cases. It is a proof-free v1 submission, so the command above now rechecks it with the offline checker against the real contract. In fresh validation its median was 28,908 cycles against 13,817 for the faster compatible reference, a loss.

One post-search diagnostic launch (no model calls or tokens, not ranked) replayed the clean `exec:pe:0,0` trace of that build: 18,340 window cycles, 12,900 busy and 5,440 idle, with 432 `fmul` and 432 `fadd` instructions and 6,031 integer instructions. The busiest functions were `task_slot_4` (6,095 cycles), `__mulsi3` (3,888) and `__muldi3` (2,772). The trace is consistent with high index-arithmetic cost from division and remainder in array offsets, but it does not identify which expressions caused it or establish the cause of the whole-job gap.

**Wave 2 context study (`compiler/context_results.json`, schema `spada-context-study/1`, status `complete`, earlier protocol).** This separate study asks how often a cold `6,6,6` search yields a freshly qualified candidate at two per-conversation compaction thresholds. It ran 18 arms: three cold replicates for each strategy and threshold (`16,000` and `32,000` context tokens), with `fast` feedback, 450,000 tokens, 1,800 s and 12 launches per arm, two workers for parallel strategies, `@cf/zai-org/glm-5.3` over the Workers AI OpenAI-compatible endpoint and SDK 2.10.1. Totals: 7,915,174 tokens, 660 model calls, 574 fresh validation runs, 22 compactions, 98 workspace resource messages and 8,091 s elapsed; 15 submitted, 7 proved and 5 freshly qualified proposals, with 5 losses and 13 no-candidate outcomes. There is **no speedup**.

| Context threshold | Freshly qualified arms | Compactions | Workspace resource messages | Validation runs | Outcomes |
| --- | --- | --- | --- | --- | --- |
| `16,000` | 3 / 9 (serial 2, independent 0, shared 1) | 22 | 49 | 294 | 3 loss, 6 no candidate |
| `32,000` | 2 / 9 (serial 1, independent 0, shared 1) | 0 | 49 | 280 | 2 loss, 7 no candidate |

All five freshly qualified candidates lost to `cached-split`; the closest was `r2-32` shared at 14,891 versus 13,813 median whole-job cycles. The 3-of-9 versus 2-of-9 qualification counts and 22 versus 0 compactions are **descriptive only**: with three cold runs per strategy and setting and no fixed model sampling seed, they do not establish an effect of compaction or context size. Sealed cases were shared within a cohort and drawn separately across cohorts. Qualification is not a win; overlapping sample ranges are ties. The workspace limit is the same 4 GiB and 120 s per Rocq elaboration process described above, and the 98 workspace resource messages include that generic limit. The final ledger is committed as `8eaae2a3` (file SHA-256 `a5d625a7…`); the same verified replay artifact and `./run replay experiment_artifacts/cycles-large-shared --tile 6,6,6 --proof-only` command apply.

The historical cold runs report the candidate directly, including losses or *no verified implementation*. In optimization mode only a fresh `win` replaces SpaDA. An identical IR or identical optimized CSL (`identical_reference`), overlapping timings, too few samples, a loss, a failed rewrite or no rewrite retains the fastest compatible freshly validated reference. Without a compatible reference no kernel is published. This is a selection rule for the measured workload, not a proof of latency on future runs or hardware.

## Bottleneck analysis is an agent tool

The profiler lives in `compiler/agentic/`. The [Cerebras debugging guide](https://sdk.cerebras.ai/debug/debugging#simulator-logs) describes the trace events; the repository's [instrumenter](../verif/benchmarks/sdk_reference/instrument.py) and [collector](../verif/benchmarks/sdk_reference/collect.py) demonstrate marker placement and calibration. The SDK FFT's measured 56% twiddle and 28% reshape shares at N=8 describe the **vendor implementation**, not the generated SpaDA kernel.

### Fast profile

Runs automatically on every new, proved, compilable candidate unless `--feedback cycles`. The agent starts with the selected parent's profile in optimization mode and no reference profiles in cold mode. Fast builds carry no extra markers or instruction logging.

| Observation | Source and interpretation |
| --- | --- |
| Completion and determinism | Loader status, output-hash determinism and timeouts. A missing result invalidates the sample. |
| Whole-job cycles | `sim_stats.json:cycle_count` under the fixed loader. Not kernel-only time or host wall time. |
| PE latency and imbalance | Unsigned 48-bit timestamp differences with coordinates, min/mean/max, spread and the slowest PE. Local durations are not a synchronized makespan. |
| Resource pressure | Per-PE ELF sections and symbols ([`agentic/profile_elf.py`](agentic/profile_elf.py)): code, data, BSS and the limiting PE. A missing symbol does not prove a spill or its absence. |

Only whole-job cycles rank candidates. If a counter is unavailable it is marked so, never reported as zero.

### Deep diagnosis

Used on the initial bottleneck, a promising change or a surprising miss ([`agentic/profile.py`](agentic/profile.py)). Each call asks one question about one region, written `QUESTION:TARGET`, and spends at most one simulator launch, always in a private copy of the build. The question is `time`, `exec` or `wait`, matching the three items below. A target is `kernel`, `pe:X,Y`, `task:NAME`, `stream:NAME` or an IR path such as `body/1/compute/0/statements/3`: a stable location in the materialized kernel, not a CSL line number. IR is attributed to emitted tasks through the CSL names SpaDA derives from IR identifiers. When that is not one task per PE, the result stays at PE level; a single source statement is never guessed.

1. **Where is time spent?** A separate diagnostic copy of the generated CSL gets tagged timestamp pairs at attributable boundaries ([`agentic/profile_csl.py`](agentic/profile_csl.py)). Results report raw and calibrated intervals, marker coverage and perturbation against the clean run, and output hashes are checked against the clean run. This build never ranks.
2. **What executed?** The clean binary is replayed with `SINGULARITYENV_SIMFABRIC_DEBUG=inst_trace`, and [`agentic/profile_trace.py`](agentic/profile_trace.py) streams `sim.log` by PE, separating `[IS OP]` issue from `[EX OP]` execution and grouping by instruction ID and vector `Seq`. Missing trace coverage is unknown, not idle.
3. **Why might a PE be idle?** One `inst_trace,landing,router` replay correlates receiver idle time with wavelet arrivals, cycles, directions and colors on the region's streams. An idle interval ending near a matching arrival supports a wait hypothesis; it does not prove congestion.

Each diagnosis reserves launches from the same budget as everything else, is bounded in wall time and log bytes, and marks truncated coverage as partial. Large logs stay on disk; the agent gets the top findings, evidence locations and one discriminating next experiment per finding.

Example finding format, using the [recorded FFT comparison](../verif/FFT.md#why-the-cycle-counts-match):

```json
{
  "region": "fft1d-8/reshape",
  "attribution": "kernel_pair",
  "observed": {"csl_store_delta_per_pe": -48, "max_local_cycle_delta": 0,
               "task_bytes_before": 1260, "task_bytes_after": 1260,
               "xaux_symbol_present_in_either": false},
  "inferred": "Downstream copy elimination is consistent with the data; equal task sizes alone are inconclusive.",
  "evidence": ["FFT.md#why-the-cycle-counts-match", "fft_wse3_results.json:families.fft1d-8"],
  "next_probe": "Compare dynamic memory operations in the two clean binaries before proposing another copy-only edit."
}
```

`--feedback cycles|fast|deep` ablates diagnosis separately from proof feedback at equal total budgets. The question is whether the agent finds a better verified kernel per unit of search cost.

## Build order and decision points

1. **Qualify the task without a model.** `./run controls` and `./run calibrate` establish which references satisfy the contract and their whole-job cycles; this stays private to the operator. The controls (`CONTROLS` and `FAILED_PROOFS` in [`agentic/jobs/matmul/controls.py`](agentic/jobs/matmul/controls.py)) pass only if all of these behave as expected; no control's verdict depends on f32 agreement with one evaluation order:

   | Control | Expected outcome |
   | --- | --- |
   | `baseline-split`, `cached-split`, `fused` (the unmodified upstream FMA kernel) | Proved by the offline checker. |
   | `reordered`: the cached schedule with the k order reversed per cell | Valid but beyond the offline checker: gate `unclosed`, *unproved*, never `incorrect`. |
   | `reordered-proof`: `reordered` with the hand proof | Proved through the agent-proof gate. |
   | `wrong-index`: one A operand reads the neighbouring element; `dropped`: one accumulator update removed | Offline: gate `unclosed` with a value `mismatch` verdict, *unproved*. |
   | `wrong-index-proof`: `wrong-index` with the same hand proof | Rejected at gate `proof`. |
   | `crossed`: a valid kernel plus the [`SpadaDeadlock.Crossed`](../verif/SpadaDeadlock.v) exchange between PEs (1,0) and (0,0) | Rejected by the static validator and by `MatmulChecker.diagnose` as a deadlock. |
   | `scratch`: the cached kernel without its accumulator initialization | Rejected (uninitialized read, or `unclosed`), and a concrete run with private fills shows the dependence. |
   | `incomplete-proof`, `automation-proof` (`apply check_sound; …`), `vernacular-proof` (`Admitted.`), `admit-proof`, each on `cached-split` | Rejected at gate `proof`, *unproved*, with diagnostics free of host paths. |

   The hand proof is `tests/fixtures/manual_proof_<mt>x<kt>x<nt>.ltac` (currently only `2x3x2`). `./run controls` runs the two `-proof` controls only when a fixture exists for the tile. The fixture is controller-side and never staged in search arms.
2. **Run one cold trajectory.** `./run search --start cold --strategy serial` with a small budget. A fresh workspace must support producing a first program, reading the goal and proof context, inspecting a failed proof, repairing the proof or a helper, resubmitting and profiling a successful artifact. `./run replay` must recheck the recorded proof and reproduce the build without a model call.
3. **Compare controllers.** Qualify the scaled workload with `qualify.py`, then run all three strategies on both workloads with `benchmark.py`, plus the `--feedback` ablation.
4. **Test transfer separately.** Standalone Rocq specifications such as [`examples/PingDouble.v`](examples/PingDouble.v) exercise `./run compile --spec` with non-square grids and no problem-specific Python code. FFT transpose and chain reduction remain useful additional workloads; the existing FFT swap is a calibration case for multi-PE changes, and the original chain's reported backend stall is a regression case, not a speed baseline.

The agent interface combines [MaxKernel's branching search](https://arxiv.org/pdf/2609.04523v2#page=5), [NKI-Agent's compile-and-repair loop](https://arxiv.org/pdf/2607.04395#page=2) and [KDA's isolated evaluation](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/). The additional constraint here is that even the fastest proposal cannot enter the simulator before its own proof of the controller-owned theorem has been checked.

## Development environment

From the repository root, the [locked Nix shell](../flake.nix) provides Rocq, Stdlib, OCaml, Make, a Python interpreter (`$PYTHON`) and the Cerebras SDK (`cslc`, `cs_python`). The SDK tarball must already be registered as described in [the SDK derivation](../nix/cerebras-sdk.nix); `nix develop .#proofs` omits it and supports `public`, `controls`, `calibrate --proof-only` and `replay --proof-only`. `uv` installs the pinned SpaDA source from `pyproject.toml`; no sibling checkout is needed. To use the environment without `./run`:

```bash
nix develop
cd compiler
# The NumPy wheel needs the C++ runtime from this shell's compiler.
export LD_LIBRARY_PATH="$(dirname "$(c++ -print-file-name=libstdc++.so.6)")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv sync --locked --python "$PYTHON"
uv run --locked python -c 'import numpy; from spada.syntax.spatial_ir import irnodes'
uv run --locked python -B -m unittest discover -s tests
```

To check the worked exchange example in either shell, continue from `compiler/`:

```bash
mkdir -p .work
job=$(mktemp -d "$PWD/.work/exchange.XXXXXX")
cp ../verif/*.v ../verif/Full.mk Exchange.v "$job/"
(
  cd "$job" &&
  make -f Full.mk FftProofs.vo &&
  rocq compile -Q . SpatialCSL Exchange.v &&
  rocq check -silent -Q . SpatialCSL SpatialCSL.Exchange
)
```

Every command stages its sources in a fresh `compiler/.work/` directory and never runs Make in `verif/`, because extraction writes beside its inputs. Don't point `SPADA_ROOT` at another checkout. SDK workloads run under `cs_python`, not the uv interpreter. Each staging directory keeps the job's results, simulator statistics, build manifest and proof evidence together.
