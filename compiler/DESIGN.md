# From a Rocq specification to a fast Cerebras program

**First experiment:** Can an agent given only a mathematical contract, input interface and machine description synthesize a distributed f32 matrix product that beats the faster of two optimized SpaDA implementations on the WSE-3 simulator?

The result of compilation is a checked, shape-specialized SpaDA kernel, its generated CSL and launch layout, and the proof and performance evidence for that exact build. SpaDA is the intermediate language and optimizing backend, not the user-facing specification.

This document describes the implemented harness in `compiler/` and the experiment it supports. It separates three things throughout: what the code **checks**, what it only **records** and what remains a **goal**. Measurements quoted here come only from the recorded runs cited with them (calibration, workload qualification, the six-arm pilot and the final 32-arm experiment). No speedup has been established: the final experiment produced no verified candidate on the large workload and only ties or losses on debug tiles. Any other synthesis or speed result exists only in the `manifest.json` and `report.json` of an actual run.

## Quick start

Everything runs from the repository root's [Nix shell](../flake.nix), with the compiler's Python environment locked by `uv` in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock). `uv` and, for the default model transport, `bun` must be on `PATH`; the flake does not provide them. `./run` refuses to start outside the shell. It sets the C++ runtime path that the NumPy wheel needs and runs `python -B -m agentic` through `uv run --locked`.

```bash
nix develop            # SDK shell; `nix develop .#proofs` has no SDK (proof-only commands)
cd compiler
./run --help
./run public           # the exact system prompt and tool schemas a cold agent receives
./run controls         # prove positive controls, reject negative ones (no SDK, no model)
./run calibrate --proof-only   # also prove the two private references
./run calibrate --repeats 5    # qualify the references on the simulator (SDK shell)
```

A model-driven synthesis run, then the follow-ups that need no model:

```bash
export CLOUDFLARE_ACCOUNT_ID=...   # see "Model endpoint"
./run search --strategy serial --tokens 49000 --launches 4 --seconds 1800
arm=.work/search-20261216T090000-abcd/arms/serial   # the evidence directory search printed
ls "$arm/archive"                                    # candidate IDs; search.json names the best
id=w0.1
./run replay "$arm/archive/$id" --proof-only
./run diagnose "$arm/archive/$id"                   # list region IDs
region=time:kernel                                   # QUESTION:TARGET, targets from that list
./run diagnose "$arm/archive/$id" --region "$region"
./run validate "$arm" --repeats 3
```

### Commands

Every command except `public` stages a new directory under `compiler/.work/` (default `<command>-<YYYYmmddTHHMMSS>-<random>`; `--work DIR` must name a not-yet-existing path below `compiler/.work/`). Each writes `manifest.json` there: arguments, settings, source hashes, the Git head and dirty flag, every step and the verdict. The console gets a summary table; progress goes to stderr. `--tile MT,KT,NT` (alias `--shape`) is the local tile per PE on the fixed 2×2 grid, so the global problem is `(M,K,N) = (2·MT, 2·KT, 2·NT)`. The default is `2,3,2`, i.e. `(4,6,4)`.

| Command | Model | SDK | What it does |
| --- | --- | --- | --- |
| `public [--feedback F]` | no | no | Print the system prompt and native tool schemas exactly as sent. No staging. |
| `controls` | no | no | Build the frozen model, then run the proof controls. Writes `controls.json`. |
| `calibrate [--repeats N] [--proof-only]` | no | unless `--proof-only` | Controls, then prove, build and validate both private references. Writes `references/report.json`. |
| `replay SOURCE [--proof-only] [--launches N]` | no | unless `--proof-only` | Re-prove, and optionally rebuild, simulate and profile, an archived submission, a candidate directory or an IR JSON file. |
| `diagnose CANDIDATE [--region ID] [--launches N]` | no | yes | Without `--region`, list the stable region IDs. With it, run one deep diagnosis on a copy of the build. |
| `search [options]` | yes | yes | Run one or more strategy arms, freeze each arm's best candidate, then validate it against the references in a fresh directory. |
| `validate ARM [--repeats N] [--cases FILE]` | no | yes | Re-freeze an arm's best candidate and rerun final validation in a new directory, e.g. after a crash. |
| `scale [--repeats N] [--no-deep] [--write]` | no | yes | Workload qualification on the references alone; see [Workload qualification](#workload-qualification). Exit `0` if a speed workload was selected, `1` if none. |

`search` options, with defaults: `--strategy serial` (comma list of `serial`, `independent`, `shared`; arms run one after another with identical budgets), `--workers 4` (serial always uses 1; the others need at least 2), `--feedback deep` (`cycles`, `fast` or `deep`), `--tokens 500000`, `--launches 50`, `--seconds 7200` (per arm; these are also the maximums), `--repeats 3` (final validation samples), `--transport auto` (`cf` or `openai`), `--model` (default `OPENAI_MODEL`, else `@cf/zai-org/glm-5.3`), `--call-timeout 600`, `--max-output 16384` (tokens per call), `--context-tokens 32000` (compaction threshold per conversation) and `--cases FILE` (sealed validation cases, below).

Exit status is `0` when the command's gate passed, `1` when it failed or a run error was recorded, `2` for invalid usage or environment and `130` when interrupted. An interrupted run keeps its partial records but never validates or claims. For `search`, `0` means every arm completed without a run error. A loss, or no proved program, still exits `0`; read the verdict. A search refuses a directory that already holds search records, so every retry spends a fresh `--work`.

### Model endpoint

The default model is Z.ai's [GLM-5.3 on Workers AI](https://developers.cloudflare.com/workers-ai/models/glm-5.3/), `@cf/zai-org/glm-5.3`. It supports function calling. Workers AI lists it as requiring the Workers Paid plan or AI Gateway credits. Requests for this model set `reasoning_effort` to `low`; the model's default is `max`.

`--transport auto` picks one of three routes and records only the transport, model and host, never a key.

1. **`bunx cf ai run`** (default when no credential variable is set) reuses an existing Cloudflare CLI login. The harness never reads the CLI's stored credentials. Log in once, list the accounts, and choose one:

   ```bash
   bunx cf auth login
   bunx cf auth whoami
   export CLOUDFLARE_ACCOUNT_ID=...   # one account ID printed by whoami
   ```

   The CLI passes the request as one command-line argument, which Linux limits to 32 pages (128 KiB with 4 KiB pages). The harness refuses larger requests rather than truncating them; use the REST route for long contexts.
2. **Workers AI's [OpenAI-compatible endpoint](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/)** when `CLOUDFLARE_API_TOKEN` is set: the OpenAI Python SDK's asynchronous Chat Completions client against `https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/ai/v1`. The token needs Workers AI access on that account.
3. **Any OpenAI-compatible endpoint** when `OPENAI_BASE_URL` and `OPENAI_API_KEY` are set, with `OPENAI_MODEL` or `--model` naming the model. A custom base URL without `OPENAI_API_KEY` is refused, so Cloudflare credentials are never sent to a third-party URL. `--transport cf` with these variables set is a usage error.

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

A human reviews a concise Rocq specification and its input/output interpretation. The evaluator freezes these, the semantic model, the permitted assumptions and the benchmark protocol before search. The specification alone defines mathematical correctness. There is **no implicit numerical policy or requirement to agree with a reference implementation**. Resource limits and the score determine which correct programs can run and win, not what answer they must produce.

The agent can change the algorithm, PE roles, intermediate layouts, number of phases, communication topology, buffering, local arithmetic and schedule, within the subset the checker covers (see [Coverage](#what-the-checker-covers)). If a correct design falls outside that coverage, the result is *unproved*, not *incorrect*. The harness never silently changes the spec, reduces the input domain or falls back to tests in place of proof.

## First reviewed job: matrix product

The reviewed contract is the block between `BEGIN PUBLIC CONTRACT` and `END PUBLIC CONTRACT` in [`Matmul.v`](Matmul.v). It is defined independently of tiling, phases and SUMMA.

**Inputs:** A of shape M×K and B of shape K×N with arbitrary binary32 entries, where `(M,K,N) = (2mt, 2kt, 2nt)`. Only dimensions and the interface are known at compile time. **Output:** C of shape M×N. The job computes a product, not an accumulation into a caller's C.

**Interface:** a fixed 2×2 rectangle of PEs. PE `(x,y)` holds external one-dimensional f32 arrays in column-major order:

```text
a[i + k*mt] = A[y*mt + i][x*kt + k]
b[k + j*kt] = B[y*kt + k][x*nt + j]
c[i + j*mt] must end as C[y*mt + i][x*nt + j]
```

The fixed loader writes `c = +0.0f` before the launch, inside the measured job and charged identically to every program. The program may overwrite the `a` and `b` buffers during execution; the initial A and B still define the expected C, and `c` is the only observed output. Every other field starts with arbitrary contents, and the proof quantifies over them. This replaces the original goal of defining C independently of its buffer's previous contents: the loader's zero is part of the interface, at its actual cost for every candidate and baseline.

For each `(i,j)`, the reference value is the following recurrence. `RN32` rounds to binary32, nearest with ties to even, including gradual underflow and IEEE special-value behavior. It is a separate `Times` and `Plus` application of [`ReferenceArithmetic.binary_reference`](../verif/SpadaArithmetic.v) on f32 atoms.

```text
s[0]   = +0.0f
p[k]   = RN32(A[i,k] × B[k,j])
s[k+1] = RN32(s[k] + p[k])             for k = 0, …, K−1
C[i,j] = s[K]
```

This describes an answer, not an instruction sequence. Any implementation that proves the same answer is legal. Neither reassociation nor replacing the two roundings with one fused operation is justified by a real-number identity. A failed operation is not a valid answer.

**Comparison policy**, owned by this job and not the compiler: result bits must be identical except for NaN payloads. The reference NaN is `0x7fc00000`; an accepted NaN has the same sign and quiet bit, i.e. `bits & 0xffc00000 == 0x7fc00000`. Signed zeros are distinct, subnormals and infinities count, and a NaN is never accepted in place of a number. Because `s[0] = +0`, the reference never produces `-0` in C. This comparator is strict and unchanged by the target boundary below.

### Output ABI: NaN canonicalization on device

WSE-3 f32 arithmetic propagates the sign and payload of an input NaN. Measured on the SDK 2.10.1 simulator, `0xffc00001` comes back as `0xffc00001`, while the reference arithmetic emits `0x7fc00000`, and the strict comparator requires the sign and quiet bit to match. Without a fix, a kernel that computes the right answer would fail on NaN inputs for a reason that belongs to the target, not to the program.

The harness therefore applies one fixed, trusted, **unverified** backend step, identical for every candidate and every reference ([`agentic/target.py`](agentic/target.py), `OUTPUT_ABI_VERSION = 1`). After lowering the proved IR unchanged, it inserts a scalar loop over every cell of `c` (`mt·nt` f32 values per PE) on every PE tile, immediately before the stop timestamp:

```text
if ((@bitcast(u32, c[i]) & 0x7fffffff) > 0x7f800000) c[i] = @bitcast(f32, @as(u32, 0x7fc00000));
```

It tests bits with a bitcast mask rather than a floating-point `!=`, which is false for NaN on WSE-3. It writes only when the magnitude bits exceed infinity, so finite values, subnormals, signed zeros and infinities pass through untouched. It runs inside the timed window, before the stop timestamp and the command-stream unblock, so its cost is charged to every program in both `pe_cycles` and `cycles`, and no readback can precede it. Insertion fails closed (the build is refused) if the stop anchor is not found, the stop branch contains async operations or more than one unblock, or the identifier prefix `__target_abi` collides.

`build.json` and `result.json` record `ir_sha256`, the verbatim lowered CSL under `lowered/`, the adaptation (`output_abi`: template hash, scope, anchor, cost and `verified: false`), the adapted CSL, the compiled CSL and ELF hashes, and `csl_modified`. The proof covers the lowered IR, **not** the inserted loop: the backend and the loop are unverified, and the evidence that they preserve the spec is empirical (the target-validation tests and simulator cases). The comparator is not loosened to accept non-canonical NaNs.

The trusted test oracle ([`agentic/oracle.py`](agentic/oracle.py)) transliterates `Times` and `Plus` to unbounded Python integers and is tested bit-for-bit against the extracted Rocq function. For speed it evaluates the recurrence one `k` step at a time with separate float32 NumPy multiply and add. Every call first probes the host's float32 arithmetic on special operands, then recomputes every cell exactly for small results, or a bounded sample otherwise. A disagreement raises an error. It does not use `numpy.matmul`, a tolerance or a baseline's output as the reference.

### Fair performance comparison

- One fixed loader ([`agentic/runner.py`](agentic/runner.py), run under `cs_python`) for every candidate and baseline: upload A and B, write `c = +0`, exactly one kernel launch, read back C and the per-PE timestamps. There is no model-supplied host code. Any extra packing, replication or redistribution runs **on device** inside the measured job.
- The score is `sim_stats.json:cycle_count` for the whole simulated job under that loader. Offline compilation, model and proof time are excluded from the latency score and charged to the search budget instead. Max local PE duration is a diagnostic, not the score.
- The references are stock and hand-cached SpaDA SUMMA, extracted from [`Summa.v`](../verif/Summa.v) at the requested tile and kept out of every search directory. Both upstream variants accumulate with fused multiply-add IR nodes. [`agentic/references.py`](agentic/references.py) rewrites each `a + b*c` node into a separate multiply and add and labels the results `baseline-split` and `cached-split`. They then go through the same proof, lowering flags, SDK, fabric, loader and oracle as a candidate. A reference that fails proof or validation is recorded as incompatible and cannot be the target.
- The target is the **faster compatible reference**. If none qualifies, there is no speed claim. A timeout or a stalled run is never counted as a speedup.
- Final validation (`compare` in [`agentic/evaluate.py`](agentic/evaluate.py)) reproves and rebuilds the frozen winner and both references from IR in a fresh directory, outside any search budget. Every implementation runs the sealed cases: `fast`, `cancel`, `subnormal`, `overflow`, `special`, `random:1` and `bits:2`, plus a newly drawn `random:<seed>` and `bits:<seed>`. The seeds are drawn once per `search` invocation and shared by all its arms, or fixed for a whole workload with `--cases FILE`, a JSON list that must include every fixed case. The list used is saved as `cases.json` and its hash recorded in the manifest. Then `--repeats` `fast` samples per implementation are taken, interleaved round-robin across implementations so drift affects all alike; a repeated run must reproduce the same output bits. Cycle counts are medians, and a comparison requires identical build and loader protocols (shape, lowering flags, fabric, `cslc` command, SpaDA source, loader hash, simulator threads).
- The claim is **`win`** only with at least 3 samples and when every candidate sample is below every sample of every compatible reference. It is `loss` when the candidate's fastest sample is slower than some compatible reference's slowest, and `tie` otherwise. Fewer samples give `insufficient_samples`. The remaining outcomes are `no_candidate`, `candidate_unqualified`, `no_compatible_reference`, `unmatched_protocol` and, for `--proof-only`, `proof_only`; none of them is a speed claim.
- Start with `(M,K,N) = (4,6,4)` on the 2×2 budget to debug correctness and telemetry. Before a speed experiment, qualify a larger tile on the references alone ([Workload qualification](#workload-qualification)), then freeze dimensions, inputs, scoring and budgets before the first search. Never select a favorable size after seeing agent results. The larger workload is now frozen at `(12,12,12)` as `weak_signal`.

**Measurement noise (measured).** The same compiled SUMMA baseline at `(4,6,4)` (SDK 2.10.1 simulator, 5 simulator threads, `randSeed` 1, the same `out/` each time) gave whole-job `cycle_count` 8594, 8449, 8469 and 8358 over four untraced runs, a 2.8% spread. Four traced replays (`inst_trace`, `landing`, `router` and all three) gave 8170, 8360, 8448 and 8079, within a similar range, so no change is attributable to tracing. The per-PE timestamp differences were identical in all eight runs (231, 216, 225 and 210 cycles). The cause of the whole-job variation is not established. This is why final validation repeats samples and requires disjoint ranges before claiming a win.

## Agent interface

### Cold synthesis, then improvement

Each job starts from **no parent kernel**. The system prompt, printed by `./run public`, states the goal (lowest whole-job cycles of a proved, target-validated program), the fixed 2×2 interface and layout, the reference recurrence and comparison policy, the checker's coverage limits, the workflow, what the arm's feedback measures and the budget rule. The verbatim Rocq contract, the workspace syntax guide with the allowed SpaDA IR constructor signatures and one unrelated example are available through `inspect`. Nothing exposes SUMMA or any other matmul kernel, helper definitions, solution-bearing imports, proof scripts, reference traces, reference cycle counts, previous job transcripts or learned lessons. Independent workers cannot read each other's workspaces or candidates. In the shared archive strategy, workers can inspect and branch from immutable candidates of the same arm only. The controller owns all authoritative state.

### Proposal format

Each worker has a private, persistent workspace ([`agentic/workspace.py`](agentic/workspace.py)) of named, non-recursive Gallina definitions `name : type := body`. Definitions may use pure functions, lists, local structural `fix`, the core datatypes and the SpaDA IR constructors. A root definition of type `kernel` builds a `Spada.kernel` for this specialization. A generator may be convenient, but the proof is for every input value at the requested shape, **not** for every possible shape.

An edit names one definition and the workspace revision it applies to, so stale edits are refused. Every revision is stored immutably:

```json
{"format": "agentic.workspace.v1", "revision": 3,
 "definitions": [{"name": "cell", "type": "string -> nat -> expression",
                  "body": "fun s i => Slice (named s) [int (Z.of_nat i)]"}]}
```

Definitions are listed in dependency order. Checking a root evaluates `Spada.export root` in Rocq and returns the kernel as JSON data. That JSON, not the Gallina text, is the proposal the controller hashes, deduplicates, proves, lowers and measures. A submission freezes both in `archive/<id>/submission.json`:

```json
{"format": "agentic.submission.v1", "id": "w0.3", "worker": 0, "parent": "w0.2",
 "root": "kernel_main", "revision": 7, "hypothesis": "...", "prediction": "...",
 "shape": [2, 3, 2], "ir_hash": "<sha256 of the canonical IR JSON>",
 "snapshot": {"format": "agentic.workspace.v1", "revision": 7, "definitions": []},
 "snapshot_sha256": "<sha256>"}
```

Here `definitions` is abbreviated; it holds the full snapshot. The same directory holds `record.json` (outcome summary, resubmissions and diagnoses), `checked.json` (the IR re-exported by the proof, if proved) and `evaluation/` (proof logs and evidence, build, simulator runs and profile). `./run replay archive/<id>` rebuilds the IR from the snapshot in a fresh workspace, requires the same IR hash and re-evaluates it without a model call.

### Tools

All tools are native function schemas; `./run public` prints them.

| Tool | What it does |
| --- | --- |
| `inspect(subject, target?)` | Read the contract (verbatim from `Matmul.v`), the workspace syntax guide, one unrelated 2×1 send/receive example, the worker's own definitions, a slice of the last checked IR, stable region IDs, or a visible candidate's metadata and definitions. |
| `edit(revision, definitions?, remove?, root?)` | Apply up to 24 definition replacements and 24 removals in order against a revision, each step a new revision, stopping at the first elaboration error. Optionally check a root afterwards. |
| `check(revision, root)` | Materialize the IR and run the structural and coverage validation. Returns a static summary, changed IR paths and any duplicate. No simulator cost and no correctness claim. |
| `submit(revision, root, hypothesis, prediction)` | Freeze the snapshot, deduplicate by IR hash, prove, and if proved build and simulate once. Returns the candidate (`id`, `parent`, `status`, `proved`, `validated`, `cycles`, `ir_hash`, `structure`), the first failed gate, the profile for the `fast` and `deep` arms, and deltas against the parent and the best visible candidate. |
| `profile(kernel)` | Cached measurement and deltas for a visible candidate. No launch. |
| `diagnose(kernel, region)` | `deep` arm only. At most one launch for one `time:`, `exec:` or `wait:` question about a region (see [Deep diagnosis](#deep-diagnosis)); returns findings, uncertainty and a next probe. |
| `history()` | Bounded parent graph (`id <- parent: cycles or status, structure, hypothesis`), failure counts, findings and remaining budget. |
| `checkout(kernel)` | Restore a visible candidate's exact definitions as a new revision. |

Serial and independent workers see only their own candidates; another worker's ID gives the same error as an unknown one. Shared workers see every candidate in their arm. Deduplication is per worker, or arm-wide for `shared`.

**One turn:** send the context and tool schemas, validate each call's JSON arguments against its schema, execute it, persist the observation, and return results under their call IDs. The model can stop a trajectory but cannot approve a kernel. Old messages are compacted into candidate IDs and findings once a conversation passes `--context-tokens`; exact submissions and tool results stay on disk outside the context window.

### Trust boundary

1. **Syntax.** Agent text is parsed into a small allowlisted AST ([`agentic/workspace_syntax.py`](agentic/workspace_syntax.py)) and reprinted with fully qualified names. Raw agent text never reaches Rocq, so no vernacular, import, tactic, notation, attribute, axiom, extraction directive or path can be smuggled in. Rocq runs in a fresh directory with a scrubbed environment and limits on memory, CPU time, output size and wall time. Diagnostics are truncated and have filesystem paths removed.
2. **Data, not code.** The evaluator accepts only the exported JSON. [`agentic/ir.py`](agentic/ir.py) decodes it, checks the supported subset and the loader's ABI, and derives the `run_phased` PE order from the candidate's own communication. It then reconstructs a closed Gallina term from fully qualified constructors. No agent `.vo` file or text enters the proof build.
3. **Proof.** [`agentic/proof.py`](agentic/proof.py) writes the fixed theorem `Matmul.valid mt kt nt candidate schedule`, proves it with the fixed tactic `Matmul.certify` and requires `Print Assumptions` to report it closed under the global context. It rechecks the proof object with `rocq check`, then extracts `Spada.export candidate` and requires it to equal the submitted JSON exactly. The agent can repair its program, never the theorem, the observer or the proof. Identical kernels are deduplicated by the canonical IR hash, not by generator text.
4. **Backend.** Only the checked JSON is lowered, by [`spada_bridge.decode`](../verif/spada_bridge.py) and the pinned [optimized SpaDA pipeline](https://github.com/spcl/spada/blob/984975fe02c781e956cd493bc309ec959b6b9165/spada/lowering/spatial_ir_to_csl.py#L27-L101), then compiled by `cslc` ([`agentic/target.py`](agentic/target.py)). The IR hash, proof evidence, CSL and ELF hashes, lowering flags, `cslc` command, loader hash, input hashes and simulator outputs are linked in `build.json` and each run's `result.json`. **The backend is not proved.**

## Automatic verification

`Matmul.valid mt kt nt k sched` states **direct refinement**, not equality with SUMMA. For all f32 inputs and all initial contents of every non-input field:

- `SpadaDataflow.run_phased` with the order `sched` succeeds, every PE runs every one of its tasks, no PE outside the 2×2 grid has any, and every channel is empty at the end;
- every `c` cell equals the reference `entry` above;
- `race_free k` holds, so the values do not depend on the order of map iterations;
- the extracted rendezvous event system of `k` can never get stuck, via `SpadaDeadlock.kernel_check`.

`Matmul.check` decides a sufficient condition, and `check_sound` proves it implies `valid`, so certification is one `vm_compute`. The checker runs the kernel once over a free term algebra. Inputs and scratch cells are symbolic leaves, and every `Times`, `Plus` and fused node stays a distinct constructor. Each `c` cell is normalized only by commutativity of a single `Times` or `Plus`, which is proved for the reference arithmetic, and compared with the ordered reference expression. A homomorphism lemma transfers the symbolic run to the reference f32 arithmetic for every input. A fused multiply-add never matches a split multiply and add.

When certification fails, the trusted `Matmul.diagnose` names the first failed gate: `shape`, `schedule`, `race`, `extraction`, `deadlock`, `stuck`, `incomplete`, `undrained` or `mismatch`. A symbolic mismatch is not itself a counterexample. The harness then executes the candidate concretely with the genuine f32 reference arithmetic on the `cancel` and `special` cases and fresh random and bit-pattern inputs, with private scratch filled with 1.0, −0.0, NaN and the smallest subnormal, and compares with the oracle. Only a disagreement reports the candidate `incorrect` with gate `witness` and the counterexample; otherwise it stays *unproved*. Each Rocq or OCaml step has a 600 s wall-clock, 8 GiB address-space and 64 MiB output limit. Feedback is built from verdict strings, never raw logs.

The dataflow model's assumptions are part of the claim: tasks run atomically in the derived phase order against unbounded FIFO channels, and the host is always ready. A successful value run alone is insufficient; the race and deadlock checks are separate obligations, and [`Crossed.kernel`](../verif/SpadaDeadlock.v) is the existing negative control for the latter. Arbitrary asynchronous-trace equivalence is **not** claimed.

### What the checker covers

The pre-proof validator ([`agentic/ir_check.py`](agentic/ir_check.py)) accepts a strict subset of SpaDA IR. Anything outside it is reported as `unsupported` and never reaches the simulator, even if it is correct.

- One `Place` block first, covering exactly the 2×2 grid from `(0,0)`. Fields are f32 scalars or one-dimensional f32 arrays of literal length. The only external fields are `a`, `b` and `c` of the interface lengths, at most 12,288 f32 words per PE. No kernel parameters or arguments.
- `a` and `b` may be overwritten. `c` is the only observed output. Other fields must be written before they are read.
- Streams are `Relative`, carry f32, have a nonzero offset and explicit hops summing to that offset, and use channels 0 to 23. Each channel has one consumer. `Close` is unsupported.
- Statements: assignment to a scalar or one array element, `Send`, `Receive` into a whole array, `Foreach` over a stream, `Map`, `For`, `Async`, `Await` and `AwaitAll`. Loops have one i32 index and one `start:stop[:step]` range whose bounds must be constant-foldable integer expressions with no variables (literal arithmetic is allowed), because SpaDA evaluates them at lowering.
- An array-store index must be lowerable by SpaDA's `emit_assignment`: an i32 literal, a bare loop, map or foreach index variable, or variable-free integer arithmetic (unary minus, `+`, `-`, `*`, `%`). Bare compute coordinates (`x`, `y`), arithmetic on coordinates or variables, `/`, comparisons and boolean indices are rejected as `unsupported`.
- `Dataflow` grids must be disjoint within a phase and at top level; overlapping grids are rejected as `unsupported`, matching SpaDA's subgrid canonicalization.
- Control flow and indices depend only on i32 values: coordinates, loop indices and literals, never f32 data. f32 arithmetic is limited to `+`, `-`, `×` and `÷` and fused multiply-add; only programs whose `c` reduces to the ordered `Times`/`Plus` expression prove. f32 negation is unsupported. Constants are i32 integers, booleans or f32 bit patterns.
- Reads of uninitialized scratch, i32 overflow, out-of-bounds indices and programs exceeding 5,000,000 statement executions are rejected. If no order completes every task, the failure names each blocked PE, phase and channel; leftover data names each undrained channel.

This is one checker for one job. A few successful specializations are not a universal pass theorem, and every new shape and program is rechecked.

A second, narrower checker exists in [`FftProofs.v`](../verif/FftProofs.v) for literal-index array arithmetic and blocking whole-array transfers. In [`Exchange.v`](Exchange.v) the proposal reverses both ends of an FFT exchange atomically. Either endpoint alone can deadlock at capacity one. The fixed theorem checks successful, equal `run_view` results with unrelated scratch contents. `outcome_unique` extends that result to arbitrary schedules and channel capacities at least one **in that machine**. This is useful for testing the proof boundary, not a source of mathematical matmul correctness.

### Target validation

Only a proved candidate may consume simulator launches. Every simulation compares the full device C with the oracle under the job policy, after the on-device output ABI above, and reports mismatches by kind: `value`, `signed_zero`, `infinity`, `nan_for_number` or `number_for_nan` (plus `nan_sign_or_quiet` for a NaN with the wrong sign or quiet bit). Input cases cover cancellation, double-rounding witnesses, overflow, signed zero, subnormals, infinities, NaNs and seeded random values and bit patterns. The [FFT rounding probe](../verif/FFT.md) observed two roundings for generated scalar arithmetic where a vendor vector FMA rounded once, so matmul is probed independently. If target behavior contradicts the spec, the build is rejected as `target_mismatch` and the mismatch recorded; the contract is never narrowed. The mathematical claim concerns the modeled IR. The target evidence is empirical: `tests/test_target.py` covers output-ABI insertion, anchors and fail-closed cases, and the output ABI was reported verified on 20 of 20 runs across the final cases on WSE-3 SDK 2.10.1.

## Search experiment

All strategies use the same endpoint, model, tool versions, starting information and aggregate limits. One model runs in multiple contexts, not different models for different roles.

| Strategy | Information available to each worker |
| --- | --- |
| `serial` | One persistent session; revise failures and branch from its own candidates. |
| `independent` | Several isolated cold starts with no solution sharing. The controller takes the best qualifying result. |
| `shared` | Workers may branch from immutable candidates and see findings within this arm. Alternatives with different PE roles, message patterns or arithmetic schedules are preserved, not only the current winner. |

**Long pilot limits per strategy per workload:** 500,000 total input plus output tokens, 50 simulator launches and two hours elapsed, whichever runs out first. These are the CLI defaults and maximums. All workers count together, including repeated context, repairs and every diagnostic replay. Tokens are reserved before each call and reconciled against reported usage; a launch is reserved before each simulation and refused once the cap is reached. Individual proof jobs, logs and inference calls are bounded separately. Final validation is outside the search budget and identical for every arm.

Each arm writes `records/` (configuration including the exact prompt and tool schemas, an event log, per-worker transcripts and the archive index), `archive/<id>/` per candidate, `search.json` (stop reason, best ID, ranking and budget statistics) and, if anything qualified, a read-only `winner/` copy whose IR hash is checked. Each attempt records its parent, hypothesis, predicted metric, exact snapshot, proof outcome, measurements, costs and failure reason. Slower but structurally distinct proved candidates stay in the archive. Records persist for audit, but each job starts with empty agent memory.

### Workload qualification

[`qualify.py`](qualify.py) runs no model and reads no agent result. It walks a fixed ladder of local tiles, `2,3,2`, `4,4,4`, `6,6,6`, `8,8,8`, `12,12,12` and `16,16,16`. On every rung it proves, builds, validates and measures both adapted references through the same `compare` path as final validation, with 5 `fast` samples each. Its `CRITERIA`, fixed in the file before any larger measurement, apply to the fastest compatible reference:

| Gate | Threshold |
| --- | --- |
| Compatible | A reference proves, builds and matches the oracle on every final case. |
| Evaluation cost | Proof, build and one launch take at most 240 s, so at least 30 serial evaluations fit one arm. |
| Memory headroom | Largest per-PE allocated RAM at most half of 48 KiB. |
| Kernel share | Median slowest-PE kernel cycles at least 25% of the median whole-job `cycle_count`. |
| Signal over noise | Median slowest-PE kernel cycles at least 10× the whole-job sample range. |

The selected workload is the smallest rung above `2,3,2` passing every gate. If no rung passes the last two, the largest rung passing the others is selected and flagged `weak_signal`. If no larger rung has a compatible reference, there is no ranking workload. Escalation stops at the first qualifying rung. One deep diagnosis per compatible reference at the selected rung checks that the deep tools report something useful; it never enters selection. `--write` stores a sanitized summary, without paths, IR, CSL or traces, in `qualification_results.json`. Its reference timings are private calibration data that no session tool exposes.

**Measured selection (in `compiler/qualification_results.json`).** All 7 controls behaved as expected. The target is `cached-split`, and the frozen larger workload is local tile `6,6,6`, global `(M,K,N) = (12,12,12)`, flagged **`weak_signal`**:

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

**Measured pilot (`compiler/benchmark_results.json`, status `complete`).** Six arms ran in two waves of three (all three strategies on the small debug workload, then on the frozen large `6,6,6` workload), with `--feedback deep`, two workers for the parallel strategies, and the per-arm caps above. All six arms completed, each stopping at its token cap. Totals across all attempts: 2,914,502 tokens, 197 model calls and 1 search simulator launch. "Proved" below counts proof success only; a proved proposal still has to build and simulate to become a measured candidate. These numbers describe this pilot only; they are not a performance result for any kernel.

| Workload | Strategy | Proved / submitted | Outcome | Fresh validation |
| --- | --- | --- | --- | --- |
| Small `2,3,2` (debug) | serial | 0 / 2 | Both rejected as incorrect. No verified implementation. | References qualified; no candidate. |
| Small | independent | 4 / 6 | All 4 proved proposals failed to build; 1 unproved and 1 incorrect. No verified implementation. | References qualified; no candidate. |
| Small | shared | 1 / 2 | One measured candidate. | Tied `cached-split`: both 7,192 cycles, speedup 1.0, `clear_win` false. A tie is not a speedup. |
| Large `6,6,6` (`weak_signal`) | serial | 3 / 9 | All 3 proved proposals failed to build. No verified implementation. | `cached-split` 13,816, `baseline-split` 14,542; no candidate. |
| Large | independent | 0 / 6 | All 6 rejected as incorrect. No verified implementation. | `cached-split` 13,812, `baseline-split` 14,543; no candidate. |
| Large | shared | 4 / 4 | All 4 proved proposals failed to build. No verified implementation. | `cached-split` 13,815, `baseline-split` 14,545; no candidate. |

The only measured candidate is on the small debug workload, where it ties the faster reference (same 7,192-cycle median, overlapping samples, `clear_win` false); a tie is not a speedup. On the large `weak_signal` workload, all references remained compatible (fresh `cached-split` medians 13,812 to 13,816, `baseline-split` 14,542 to 14,545) but no candidate was verified, so there is **no speed claim**. The small workload exists for correctness and telemetry, and the large one has a kernel share below 25% (see [Workload qualification](#workload-qualification)); neither supports a general claim about the strategies. The 197 model calls and 2.9 million tokens also show the pilot's cost, not a convergence result.

**Final 32-arm experiment (`compiler/experiment_results.json`, schema `spada-experiments/1`).** This supersedes the six-arm pilot as the experiment record; the pilot is not part of its totals. Six batches ran with `@cf/zai-org/glm-5.3` over the Workers AI OpenAI-compatible endpoint and SDK 2.10.1, starting from cold arms: a `control` and a `repair` batch at 250,000 tokens per arm (before and after prompt and lowering-diagnostic changes, `fast` feedback), `cycles`, `fast` and `deep` batches at 450,000 tokens per arm on both the debug `2,3,2` and large `6,6,6` workloads, and a two-arm four-worker diagnostic at tile `4,4,4` with 300,000 tokens per arm. Search caps were 1,800 s and 12 launches per arm; fresh validation repeats were 5. Runs were not seeded replications, so they do not isolate a causal effect of feedback, worker count or prompt changes.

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

**Historical results versus current checks.** The 32-arm measurements predate changes made after the wave. In `Matmul.v`, `field_shape` is now a conjunct of `valid`, so the theorem statement itself requires extern f32 fields `a`, `b`, `c` of the tile sizes on every PE. `Matmul.check`, `certify` and `diagnose` already enforced those checks during the wave, so acceptance and rejection of kernels is unchanged and no recorded wave verdict is affected; only the standalone theorem was strengthened. In `agentic/ir_check.py`, the pre-proof validator now also rejects, as `unsupported` (hence unproved, not incorrect), store indices that SpaDA's `emit_assignment` cannot lower (only i32 literals, bare loop/map/foreach index variables or variable-free integer arithmetic are accepted; bare compute coordinates are not), loop bounds that are not constant-foldable integer expressions, and overlapping `Dataflow` grids within a phase or at top level. Results that actually lowered and built remain compatible, since these patterns fail lowering or compilation. Proof-only or failed entries that used them would now be rejected earlier as unproved. No recorded result was re-run under the stricter validator; a fresh replay builds a fresh model with updated hashes. An independent model-free check of the new validator over all 37 distinct historical proved IRs with proof evidence found all 25 measured candidates and references still accepted, and all 12 `build_failed` IRs rejected before proof (11 store index, 1 `Dataflow` overlap).

**Workspace resource limit.** Each workspace Rocq process for elaboration and IR export has a 4 GiB memory limit and a 120 s timeout, separate from the proof limits. Large unrolled proposals can exhaust it; agents saw a generic resource-limit message. A model-free replay of the `repair` `large-serial` revision 37 ran out of memory at 4 GiB but materialized at 12 GiB. The search limits were not raised. Workspace failure counts therefore include this limit, not only ill-typed proposals.

**Verified replay artifact and post-search trace.** The first proved and validated `6,6,6` candidate (`cycles` batch, `large-shared`, `w1.0`, IR hash `f6b1854f…`) is archived at [`experiment_artifacts/cycles-large-shared/submission.json`](experiment_artifacts/cycles-large-shared/submission.json) (SHA-256 `058c7fe9…`). It was published after all searches and was not a search input. From `compiler/`:

```bash
./run replay experiment_artifacts/cycles-large-shared --tile 6,6,6 --proof-only
```

Its proof covers all inputs in the dataflow model; the unverified backend and output ABI were checked empirically on nine simulator cases. In fresh validation its median was 28,908 cycles against 13,817 for the faster compatible reference, a loss.

One post-search diagnostic launch (no model calls or tokens, not ranked) replayed the clean `exec:pe:0,0` trace of that build: 18,340 window cycles, 12,900 busy and 5,440 idle, with 432 `fmul` and 432 `fadd` instructions and 6,031 integer instructions. The busiest functions were `task_slot_4` (6,095 cycles), `__mulsi3` (3,888) and `__muldi3` (2,772). The trace is consistent with high index-arithmetic cost from division and remainder in array offsets, but it does not identify which expressions caused it or establish the cause of the whole-job gap.

**Wave 2 context study (`compiler/context_results.json`, schema `spada-context-study/1`, status `complete`).** This separate study asks how often a cold `6,6,6` search yields a freshly qualified candidate at two per-conversation compaction thresholds. It ran 18 arms: three cold replicates for each strategy and threshold (`16,000` and `32,000` context tokens), with `fast` feedback, 450,000 tokens, 1,800 s and 12 launches per arm, two workers for parallel strategies, `@cf/zai-org/glm-5.3` over the Workers AI OpenAI-compatible endpoint and SDK 2.10.1. Totals: 7,915,174 tokens, 660 model calls, 574 fresh validation runs, 22 compactions, 98 workspace resource messages and 8,091 s elapsed; 15 submitted, 7 proved and 5 freshly qualified proposals, with 5 losses and 13 no-candidate outcomes. There is **no speedup**.

| Context threshold | Freshly qualified arms | Compactions | Workspace resource messages | Validation runs | Outcomes |
| --- | --- | --- | --- | --- | --- |
| `16,000` | 3 / 9 (serial 2, independent 0, shared 1) | 22 | 49 | 294 | 3 loss, 6 no candidate |
| `32,000` | 2 / 9 (serial 1, independent 0, shared 1) | 0 | 49 | 280 | 2 loss, 7 no candidate |

All five freshly qualified candidates lost to `cached-split`; the closest was `r2-32` shared at 14,891 versus 13,813 median whole-job cycles. The 3-of-9 versus 2-of-9 qualification counts and 22 versus 0 compactions are **descriptive only**: with three cold runs per strategy and setting and no fixed model sampling seed, they do not establish an effect of compaction or context size. Sealed cases were shared within a cohort and drawn separately across cohorts. Qualification is not a win; overlapping sample ranges are ties. The workspace limit is the same 4 GiB and 120 s per Rocq elaboration process described above, and the 98 workspace resource messages include that generic limit. The final ledger is committed as `8eaae2a3` (file SHA-256 `a5d625a7…`); the same verified replay artifact and `./run replay experiment_artifacts/cycles-large-shared --tile 6,6,6 --proof-only` command apply.

After search, the controller freezes the fastest measured candidate and validates it and the references in a fresh directory as described above. The summary reports **speedup = fastest compatible reference cycles / candidate cycles** (medians), the claim defined [above](#fair-performance-comparison), proof rate, time to first proof and total search cost. If no program passes, the verdict is *no verified implementation*. A correct program that loses is reported as a loss. There is never a fallback to a reference.

## Bottleneck analysis is an agent tool

The profiler lives in `compiler/agentic/`. The [Cerebras debugging guide](https://sdk.cerebras.ai/debug/debugging#simulator-logs) describes the trace events; the repository's [instrumenter](../verif/benchmarks/sdk_reference/instrument.py) and [collector](../verif/benchmarks/sdk_reference/collect.py) demonstrate marker placement and calibration. The SDK FFT's measured 56% twiddle and 28% reshape shares at N=8 describe the **vendor implementation**, not the generated SpaDA kernel.

### Fast profile

Runs automatically on every new, proved, compilable candidate unless `--feedback cycles`. The first successful synthesis establishes the agent's own starting profile. Reference profiles stay private. Fast builds carry no extra markers or instruction logging.

| Observation | Source and interpretation |
| --- | --- |
| Correctness and completion | Loader status, comparison with the oracle and timeouts. A missing result invalidates the sample. |
| Whole-job cycles | `sim_stats.json:cycle_count` under the fixed loader. Not kernel-only time or host wall time. |
| PE latency and imbalance | Unsigned 48-bit timestamp differences with coordinates, min/mean/max, spread and the slowest PE. Local durations are not a synchronized makespan. |
| Resource pressure | Per-PE ELF sections and symbols ([`agentic/profile_elf.py`](agentic/profile_elf.py)): code, data, BSS and the limiting PE. A missing symbol does not prove a spill or its absence. |

Only whole-job cycles rank candidates. If a counter is unavailable it is marked so, never reported as zero.

### Deep diagnosis

Used on the initial bottleneck, a promising change or a surprising miss ([`agentic/profile.py`](agentic/profile.py)). Each call asks one question about one region, written `QUESTION:TARGET`, and spends at most one simulator launch, always in a private copy of the build. The question is `time`, `exec` or `wait`, matching the three items below. A target is `kernel`, `pe:X,Y`, `task:NAME`, `stream:NAME` or an IR path such as `body/1/compute/0/statements/3`: a stable location in the materialized kernel, not a CSL line number. IR is attributed to emitted tasks through the CSL names SpaDA derives from IR identifiers. When that is not one task per PE, the result stays at PE level; a single source statement is never guessed.

1. **Where is time spent?** A separate diagnostic copy of the generated CSL gets tagged timestamp pairs at attributable boundaries ([`agentic/profile_csl.py`](agentic/profile_csl.py)). Results report raw and calibrated intervals, marker coverage and perturbation against the clean run, and outputs are rechecked. This build never ranks.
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

1. **Qualify the task without a model.** `./run controls` and `./run calibrate` establish which references satisfy the contract and their whole-job cycles; this stays private to the operator. The controls ([`agentic/controls.py`](agentic/controls.py)) pass only if all of these behave as expected:

   | Control | Expected outcome |
   | --- | --- |
   | `baseline-split`, `cached-split` | Proved. |
   | `wrong-index`: one A operand reads the neighbouring element | Rejected with a concrete counterexample (`witness`). |
   | `fused`: the unmodified upstream fused multiply-add kernel | Rejected with a counterexample. |
   | `reordered`: the cached schedule with the k order reversed per cell | Rejected with a counterexample. |
   | `crossed`: a valid kernel plus the [`SpadaDeadlock.Crossed`](../verif/SpadaDeadlock.v) exchange between PEs (1,0) and (0,0) | Rejected by the static validator and by `Matmul.diagnose` as a deadlock. |
   | `scratch`: the cached kernel without its accumulator initialization | Rejected as an uninitialized read, and a concrete run with private fills produces a counterexample. |
2. **Run one cold trajectory.** `./run search --strategy serial` with a small budget. A fresh workspace must support producing a first program, inspecting a failed proof, changing a helper, resubmitting and profiling a successful artifact. `./run replay` must reproduce the proof and build without a model call.
3. **Compare controllers.** Qualify the scaled workload with `qualify.py`, then run all three strategies on both workloads with `benchmark.py`, plus the `--feedback` ablation.
4. **Test transfer separately.** FFT transpose and chain reduction remain useful additional workloads. The existing FFT swap is a calibration case for multi-PE changes; the original chain's reported backend stall is a regression case, not a speed baseline.

The agent interface combines [MaxKernel's branching search](https://arxiv.org/pdf/2609.04523v2#page=5), [NKI-Agent's compile-and-repair loop](https://arxiv.org/pdf/2607.04395#page=2) and [KDA's isolated evaluation](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/). The additional constraint here is that even the fastest proposal cannot enter the simulator before a compiler-owned proof succeeds.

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
