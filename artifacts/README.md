# WSE-3 kernel artifacts

Each directory contains a Rocq **input** (`spec.v`), the selected **output**
(`program/`) and a record of the agent's attempts (`intermediate/`). Choose
what you want to reproduce:

- [Run a new search](#run-a-new-search) from a specification. This calls a model.
- [Recheck a saved proof](#recheck-a-saved-proof) with Rocq, optionally rebuilding and measuring the same kernel. No model.
- [Run the saved binaries](#run-the-saved-binaries) and compare their outputs with NumPy. No model or compilation.

Start in the [Docker or Nix shell](../README.md#docker). Run commands from the
**repository root** (`/home/compiler` in Docker), not from this directory.
Docker needs the `artifacts/` mount shown in the root README.

| Problem and input spec | Computation | PE grid (width × height) | Search history |
| --- | --- | --- | --- |
| [Gemv](Gemv/spec.v) | 32×16 matrix-vector product plus bias | 4×4 | [Candidates](Gemv/intermediate/README.md) |
| [Gemm8x8](Gemm8x8/spec.v) | 8×8 matrix product, 2×2 tiles | 4×4 | [Candidates](Gemm8x8/intermediate/README.md) |
| [Stencil7pt](Stencil7pt/spec.v) | Seven-point stencil on a 5×5×5 volume | 5×5 | [Candidates](Stencil7pt/intermediate/README.md) |
| [ChainReduce16](ChainReduce16/spec.v) | Elementwise sum of 16 vectors at PE (0,0) | 16×1 | [Candidates](ChainReduce16/intermediate/README.md) |

## Run a new search

Set `problem` to any name in the table. This first command typechecks the
specification and prints the contract and tools the agent will see. It requires
neither credentials nor the SDK.

```bash
problem=Gemm8x8
./compiler/run public --spec "artifacts/$problem/spec.v"
```

Choose one provider in the shell where you will run the compiler:

- **OpenAI-compatible:** [set `OPENAI_BASE_URL`, `OPENAI_MODEL` and `OPENAI_API_KEY`](../README.md#run-the-agentic-compiler).
- **Claude Opus 5.5**, used for the recorded searches: if authorized for
  [Claude Code subscription use](../compiler/README.md#claude-code-subscription),
  generate a token with `claude setup-token` on the host. In a shell without
  OpenAI or Cloudflare API credentials, enter it at the hidden prompt:

  ```bash
  read -rsp 'Claude setup token: ' CLAUDE_CODE_OAUTH_TOKEN; echo
  export CLAUDE_CODE_OAUTH_TOKEN ANTHROPIC_MODEL=claude-opus-5-5
  ```

The compiler auto-selects the provider. If several are configured, add
`--transport claude` or `--transport openai` explicitly.

**With the SDK**, start a fresh search and give the agent cycle measurements:

```bash
./compiler/run compile "artifacts/$problem/spec.v" \
  --strategy serial --tokens 500000 --launches 10 --seconds 1800 \
  -o "output/$problem/program"
```

**Without the SDK**, ask for a proved kernel only:

```bash
./compiler/run compile "artifacts/$problem/spec.v" \
  --proof-only --tokens 500000 --seconds 1800 \
  -o "output/$problem/proof-only"
```

Neither command reads the archived solution as a starting point. The agent
writes both the kernel and the proof. These are example budgets, not the
original experiment settings. A fresh search may find a different kernel or
none at all. `--proof-only` still spends model tokens.

To search **all four** sequentially, the following runs four separately budgeted
jobs in the full shell. For proof-only searches, replace `--launches 10` with
`--proof-only`. Each `-o` path must be new; change `batch` for another run.

```bash
batch=output/batch-1
for problem in Gemv Gemm8x8 Stencil7pt ChainReduce16; do
  ./compiler/run compile "artifacts/$problem/spec.v" \
    --tokens 500000 --launches 10 --seconds 1800 \
    -o "$batch/$problem/program" || break
done
```

On `PASS`, open `evidence.json` in the [output bundle](../compiler/README.md#output-bundle)
for the theorem, assumptions and kernel digest. A full run also includes
`run.json`: `cycles` counts the whole job, and `max(pe_cycles)` is the slowest
PE's kernel time. On failure, follow the printed evidence path to `manifest.json`
and `arms/serial/archive/`. The Docker mounts persist this work under
`output/work/` on the host.

## Recheck a saved proof

`--ir` bypasses the model. `program/proof.v` contains the exact Ltac1 tactics
hashed in `evidence.json`, not a standalone Rocq module. This Bash function
restores the original spec filename before checking the proof. That matters
for `ChainReduce16`, whose script refers to `ChainReduce16.Spec` explicitly.

```bash
recheck() {
  local p="artifacts/$1" spec="output/specs/$2.v"
  mkdir -p output/specs && cp "$p/spec.v" "$spec" &&
    ./compiler/run compile "$spec" \
      --ir "$p/program/ir.json" --proof "$p/program/proof.v" \
      --proof-only -o "output/checked/$1"
}

recheck Gemm8x8 Gemm8x8
recheck Gemv GemvCollectives2d
recheck Stencil7pt Stencil7ptSpmv
recheck ChainReduce16 ChainReduce16
```

Run just the line you need after defining `recheck`. In proof-only mode,
`proved: yes` with `validated: no` means the device stage was skipped. To
regenerate CSL, build and measure, remove `--proof-only` in the full shell and
choose a fresh output directory.

To examine an earlier attempt, use that candidate's `kernel.json` and
`proof.ltac` instead. Its `outcome.json` records the original result. Some
submissions failed their proofs; others passed Rocq but failed lowering, SDK
compilation or simulation.

## Run the saved binaries

Use the **full** shell. [run_sim.py](run_sim.py) reads each program's `abi.json`
and `build.json` and launches the prebuilt ELFs in `program/out/`. Run from
`artifacts/` so the SDK can see the files. The subshell leaves you at the
repository root afterward.

```bash
(cd artifacts && cs_python run_sim.py Gemm8x8)
```

Replace `Gemm8x8` with `Gemv`, `Stencil7pt` or `ChainReduce16`. The runner prints
`result correct` or `MISMATCH` with the field and PE, then whole-job and kernel
cycles. It writes `sim.log`, `sim_stats.json` and `simfab_traces/` in the current
directory. Run one simulation there at a time.

To test a **new full search result** saved as `output/Gemm8x8/program/`, use the
same runner from the new bundle's parent tree:

```bash
cp artifacts/run_sim.py output/
(cd output && cs_python run_sim.py Gemm8x8)
```

This standalone smoke test compares one deterministic set of `f32` inputs
against NumPy. It is separate from the compiler's proof gate. The Rocq proofs
cover all real-valued inputs in the model, not bitwise floating-point execution.

### Rebuild from archived CSL only

To isolate `cslc` from the proof and lowering stages, build a separate copy.
This uses the GEMM command from [build.json](Gemm8x8/program/build.json) and
leaves the saved `out/` untouched.

```bash
mkdir -p output/csl/Gemm8x8/program
cp artifacts/run_sim.py output/csl/
cp artifacts/Gemm8x8/program/{*.csl,abi.json,build.json} output/csl/Gemm8x8/program/
(cd output/csl/Gemm8x8/program &&
  cslc --arch=wse3 layout.csl --fabric-dims=11,6 --fabric-offsets=4,1 \
    --memcpy --channels=1 -o out)
(cd output/csl && cs_python run_sim.py Gemm8x8)
```

## Recorded results

The [report figures](report_figures.tex) compare the agent's kernels with the
Cerebras SDK examples under matching host transfers. Times are WSE-3 simulator
cycles, not wall-clock time. Lower is better. Speedup is SDK cycles divided by
the agent's cycles.

| Problem | Whole job | SDK whole job | Speedup | Kernel | SDK kernel | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemv | 10,103 | 12,583 | 1.25× | 1,308 | 3,607 | 2.76× |
| Gemm8x8 | 7,205 | 9,628 | 1.34× | 630 | 2,844 | 4.51× |
| Stencil7pt | 7,650 | 9,340 | 1.22× | 291 | 1,828 | 6.28× |
| ChainReduce16 | 5,938 | — | — | 199 | — | — |

**Whole job** includes uploads, kernel execution and readbacks. **Kernel** is
the longest start-to-stop interval on any PE. Whole-job counts vary between
runs: for example, the [GEMM bundle](Gemm8x8/program/run.json) records 7,214
cycles, while the report uses 7,205. Both give 630 kernel cycles.

The three SDK comparisons use `gemv-collectives_2d`, `gemm-collectives_2d`
and `7pt-stencil-spmv`. Each `sdk_baseline/instrumentation.patch` records the
changes to the SDK example. [The baseline runner](../bench/sdk_baseline.sh)
reports the median whole-job time over three runs by default. ChainReduce16
has no matching SDK example.
