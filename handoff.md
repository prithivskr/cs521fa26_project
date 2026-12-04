# FFT Formalization & Verification Handoff

## 1. Goal & Scope

Formalize and verify the Cerebras SDK **1D and 2D radix-2 FFT** kernels (`../sdk-examples/benchmarks/fft-1d-2d/`) inside the existing Rocq SpaDA Spatial IR framework (`verif/`), **without modifying the existing Rocq computation/communication model** (`SpadaIR.v`, `SpadaSemantics.v`, `SpadaArithmetic.v`, `SpadaElaboration.v`, `SpadaEquivalence.v`, `SpadaRefinement.v`, `SpadaRouting.v`, `SpadaDeployment.v` are all untouched).

### Requested Deliverables
1. **Both 1D and 2D FFT kernels** formalized in `SpadaIR.v` (matching the `Summa.v` blueprint).
2. **Baseline vs. optimized (`Fused`) equivalence** proved exact over arbitrary abstract arithmetic and instantiated to exact IEEE-754 `f32` (`ReferenceArithmetic`), with zero `Admitted` and zero axioms (`Closed under the global context`).
3. **Mathematical DFT functional correctness** proved axiom-free against textbook 1D ($N=4, 8$) and 2D ($4\times 4$) DFT sums over an arbitrary commutative ring.
4. **Full codegen & verification pipeline**: Rocq extraction → JSON AST → `spada_bridge.py` → WSE-3 CSL generation + Python differential tests against `np.fft.fft` / `np.fft.fft2` + generated CSL store-count checks.
5. **Real WSE-3 simulator performance testing** using the Cerebras SDK (`cslc` + `cs_python`), including scaling to **≥ 100 PEs** for final performance numbers (per teammate note).

---

## 2. Environment & Toolchain Findings (Important!)

Everything needed is installed locally, with a few non-obvious paths:

- **Rocq 9.1.1 + Stdlib (use Nix, NOT `/usr/bin/rocq`)**:
  - System `/usr/bin/rocq` is Arch `rocq 9.3.0-1` **without** `rocq-stdlib`, so `From Stdlib Require Import ZArith` fails with `/usr/bin/rocq`.
  - Nix already fetched and cached a matched Rocq 9.1.1 + `rocq9.1-stdlib 9.0.0` (matching `verif/README.md`):
    ```bash
    export PATH="/nix/store/9czkb93gbfnxhwz53iqwi7cbrmmqidzb-rocq-9.1.1/bin:$PATH"
    export ROCQPATH="/nix/store/rqkrlxhvmx1ivv2q0csmb517vb060ac4-rocq9.1-stdlib-9.0.0/lib/coq/9.1/user-contrib"
    ```
  - All prerequisite `.vo` files (`SpadaIR.vo`, `SpadaSemantics.vo`, `SpadaExamples.vo`, `SpadaArithmetic.vo`, `SpadaEquivalence.vo`, `SpadaElaboration.vo`, `SpadaRefinement.vo`, `SpadaRouting.vo`, `SpadaKernelProofs.vo`, `SpadaDeployment.vo`, `Fft.vo`) are **already compiled** in `verif/`.
- **Python & SpaDA**:
  - Created `verif/.venv` (Python 3.13.1 with `lark==1.3.1`, `networkx==3.7`, `numpy==2.5.5`, gitignored).
  - Sibling SpaDA checkout is at `/home/adhi/school/cs521/spada` (`../../spada` from `verif/`).
  - **Bug/mismatch in `verif/spada_bridge.py` line 22**: It currently sets `SPADA_ROOT = Path(__file__).resolve().parents[1] / "spada"` (`cs521fa26_project/spada`), whereas the sibling checkout is at `parents[2] / "spada"` (`../spada`). Either pass `PYTHONPATH=../../spada` or update `spada_bridge.py` to check both `parents[1] / "spada"` and `parents[2] / "spada"`.
  - `spada_bridge.py` selects target architecture via `WSE_ARCH=wse3` env var (NOT a kwarg to `bridge.lower`).
- **Cerebras SDK & Simulator**:
  - Installed and unpacked at `/home/adhi/cerebras/cs_sdk/`:
    - `/home/adhi/cerebras/cs_sdk/cslc`
    - `/home/adhi/cerebras/cs_sdk/cs_python`
    - `/home/adhi/cerebras/cs_sdk/sdk-cbcore-2.10.1-sdk-202606181328-8faf87a26e.sif`
  - `/usr/bin/singularity` and `/usr/bin/apptainer` are both installed.
  - Reference SDK benchmark sources: `/home/adhi/school/cs521/sdk-examples/benchmarks/fft-1d-2d/` (`fft.csl`, `reshape.csl`, `ucode_1d.csl`, `ucode_2d.csl`, `layout.csl`, `run.py`).
  - Existing SUMMA simulator benchmark pattern: `verif/benchmarks/run_summa.py`, `verif/benchmarks/summa_wse3.sh`, `verif/benchmarks/compare_summa.py`.

---

## 3. What We Learned About the SDK FFT & Our Formalization Design

### Algorithm (`fft.csl` + `reshape.csl` + `run.py`)
- Natural-order **Stockham radix-2 FFT** (no bit-reversal at entry or exit) on interleaved complex `f32` array `x[2*N]` (`re = x[2*k]`, `im = x[2*k+1]`), preloaded twiddles `f_twiddle[N]` (`f_twiddle[2*k] = cos(2*pi*k/N)`, `f_twiddle[2*k+1] = sin(2*pi*k/N)`), and scratch `xaux[N]`.
- Each stage (`stride = N, N/2, ..., 2`, `sub = stride / 2`):
  1. **Twiddle multiply** on upper half `x[N..2N-1]` into `xaux[0..N-1]` using exact `fmul` + two `fmac`s:
     - `xaux[p]   = x[N+p] * cos;   xaux[p]   = FMA(xaux[p],   x[N+p+1],  sin)`
     - `xaux[p+1] = x[N+p+1] * cos; xaux[p+1] = FMA(xaux[p+1], x[N+p],   -sin)`
  2. **Even/Odd butterfly**: `x[N+i] = x[i] - xaux[i]`, `x[i] = x[i] + xaux[i]`.
  3. **Reshape** (when `sub > 1`): copies `x[N..2N-1] -> xaux[0..N-1]`, then 4 block-copy passes (`reshape.csl`) back into `x` (**3N copy stores per non-final stage**).
- Verified in Python against `np.fft.fft` (`N=2,4,8,16`) and `np.fft.fft2` (`4×4`): error `< 1e-15` in `f64`.

### Optimization (`Fused`)
- Fuses the butterfly outputs **directly into their post-reshape slots** when `m = N / stride <= 2` (covers all stages of `N=4` and `N=8`; falls back safely for larger `m`):
  1. Odd chunks write directly into `x[N..2N-1]` (disjoint from live `x[0..N-1]`).
  2. Even chunks run in reverse chunk order (`c = m-1 .. 0`), writing `diff` before `sum` so `x[src]` is never clobbered before being read.
- **Zero reshape copies**:
  - `N=4` (1D): `x` stores drop `24 → 16`, `xaux` stores drop `20 → 16` (`44 → 32` total).
  - `N=8` (1D): `x` stores drop `80 → 48`, `xaux` stores drop `64 → 48` (`144 → 96` total, 40% fewer `x` stores).
  - `4×4` (2D, per PE across both FFT phases): FFT `x` stores drop `48 → 32`, saving 24 stores/PE (96 across 4 PEs).
- Executes the **exact same floating-point ops on the exact same operands** (no IEEE reassociation).

### 2D FFT Distributed Transpose (`4×1` PEs)
- Factors the 6 off-diagonal PE swaps into **3 deadlock-free pairwise matching phases**:
  - Round 1: `(0 <-> 1)`, `(2 <-> 3)`
  - Round 2: `(0 <-> 2)`, `(1 <-> 3)`
  - Round 3: `(0 <-> 3)`, `(1 <-> 2)`
- In each pair `(p < q)`, PE `p` sends then receives while PE `q` receives then sends over bounded 2-float `Relative` streams using 2-float scratch fields `tx[2]`, `rx[2]`.
- Verified with a Python probe against `../spada`: both FFT arithmetic and the 3-round transpose lower cleanly to WSE-3 CSL (only **6 fabric colors**).
- Verified in Rocq `repl`: `SpadaDeployment.compile_routes` infers all 12 directed flows and allocates 12 conflict-free static routes in **0.021 s**.
- Note on host output orientation (matches `sdk-examples/benchmarks/fft-1d-2d/run.py` line 190): PE `r` initially holds row `r` of `M`; after Phase 1 (row/col FFT) → transpose → Phase 5, PE `kc` holds slot `kr = DFT2D(M)[kr, kc]`, so the host transposes the gathered 2D array to match `np.fft.fft2(M)`.

---

## 4. Files Created / Modified So Far

All changes are untracked new files in `verif/` (no existing tracked files modified yet):

| File | Status | Description |
|---|---|---|
| `verif/Fft.v` | **Compiled & verified** (`Fft.vo` built) | Formalizes 1D (`N=4, 8`) and 2D (`4×4`) `Baseline` & `Fused` `Spada.kernel`s, JSON export strings, and checked store-count theorems (`fft1d_4_store_reduction`, `fft1d_8_store_reduction`). |
| `verif/FftProofs.v` | **Written, needs compile-time speed fix** | Contains: (1) local statement interpreter + exact Baseline↔Fused equivalence (`N=4, 8`) + scratch irrelevance; (2) 2D pipeline equivalence + transpose correctness; (3) exact IEEE-754 `f32` corollaries; (4) axiom-free ring-based mathematical DFT proofs (`N=4`, `N=8` with `2s^2=1`, 2D `4×4`); (5) `SpadaDeployment.compile_routes` checks. |
| `verif/FftExtract.v` | **Written, not yet run** | Extracts all 6 JSON AST strings (`fft1d_4_*`, `fft1d_8_*`, `fft2d_*`) to `_build/fft_generated.ml`. |
| `verif/fft_emit.ml` | **Written, not yet run** | Writes extracted JSON ASTs to `generated-spada/fft*.json`. |

---

## 5. What Is Left To Be Done (Next Session Checklist)

### Step A: Make `verif/FftProofs.v` compile fast (< 5s) and pass `rocq check`
`FftProofs.v` timed out (> 1 min) on compilation because a couple of lemmas still expand large nested symbolic terms under `vm_compute`. Specifically fix:
1. **`fft2d_baseline_eq_fused` (around line 264)**: Currently does raw `intros ps; vm_compute; reflexivity` across all 5 phases! Replace with a 15-line compositional proof chaining `fft1d_4_baseline_eq_fused` (Phase 1) + `exec_rounds` congruence (Phases 2–4) + `fft1d_4_baseline_eq_fused` (Phase 5).
2. **`exec_stage_8_1_eq`, `exec_stage_8_2_eq`, `stage1_8_spec`, `stage2_8_spec`**: Currently run `vm_compute` *inside* `do 16 (destruct i ...)` or `do 8 (destruct k ...)` (recomputing `exec` 8–16 times!). Instead compute `exec` **once** (or prove equality of the 16-element output list in a single `vm_compute`), then project index `i`/`k` from that list!
3. **`stage3_8_spec`**: Check its timing in `rocq repl` (`Time ...`); if `ring` on `E0r..E7i` is slow, do `cbn` / `ring` per element or keep intermediate `stage2` variables abstract and prove `dft8_from_stage2 : dft8_stage3 (stage2_8_ref (stage1_8_ref xs)) = dft8 xs` as a separate tiny ring lemma.
4. Run `rocq compile` and `rocq check -Q . SpatialCSL SpatialCSL.Fft SpatialCSL.FftProofs`, and confirm every `Print Assumptions` prints `Closed under the global context`.

### Step B: Wire Extraction, SpaDA Bridge, Makefile, and Differential Tests
1. Fix `SPADA_ROOT` in `verif/spada_bridge.py` (check `parents[1] / "spada"` then `parents[2] / "spada"`) so `Full.mk` works without manual `PYTHONPATH`.
2. Add `Fft.v`, `FftProofs.v`, `FftExtract.v` targets (`fft-emit`, `fft`, `fft-test`, `fft-perf-sources`) to `verif/Full.mk` (and update `verif/_CoqProject` and `check` target).
3. Run extraction (`fft-emit`) and lower all 6 FFT kernels to WSE-3 CSL via `spada_bridge.py`.
4. Write `verif/test_fft.py` (modeled on `verif/test_summa.py`):
   - Decode all 6 extracted JSON ASTs with `spada_bridge.decode`.
   - Execute the decoded Spatial IR ASTs with IEEE `f32` (`math.fma` + `struct` `f32` rounding):
     - Assert **bit-for-bit equality** between `Baseline` and `Fused` for 1D `N=4`, 1D `N=8`, and 2D `4×4`.
     - Assert numerical agreement against **`np.fft.fft`** (1D) and **`np.fft.fft2`** (2D) across random complex inputs.
   - Lower all 6 kernels to WSE-3 CSL and verify generated PE store counts reflect the `Baseline → Fused` reduction.

### Step C: WSE-3 Simulator Correctness & Performance Benchmarking (including ≥ 100 PEs!)
1. Test `/home/adhi/cerebras/cs_sdk/cslc` and `/home/adhi/cerebras/cs_sdk/cs_python` (add `/home/adhi/cerebras/cs_sdk` to `PATH`) on our generated timing-enabled (`--benchmarking`) WSE-3 CSL for:
   - **1D FFT (`N=4` and `N=8`)** Baseline vs Fused (verify output against `np.fft.fft` on the real WSE-3 simulator and measure cycle counts!).
   - **2D FFT (`4×4` on `4×1` PEs)** Baseline vs Fused (verify output against `np.fft.fft2` on the real WSE-3 simulator and measure cycle counts!).
2. **≥ 100 PE scaling benchmark** (per teammate requirement: *"try to do at least 100 for the final perf numbers"*):
   - Add a parameterized/scaled benchmark kernel (e.g., **128-PE batched 1D FFT** on `16×8 = 128` PEs or `128×1` PEs, running `fft_1d_body 8 Baseline` vs `Fused` in parallel — every PE executes the exact Rocq-verified `fft_1d_body 8` kernel, needs 0 inter-PE colors, and scales cleanly to 128 PEs on WSE-3 simulator! — and/or check if larger tiled 2D FFT like `16×8` / `128`-PE batching compiles fast in `cslc` and simulates quickly).
   - Write `verif/benchmarks/run_fft.py` and `verif/benchmarks/fft_wse3.sh` (mirroring `run_summa.py` / `summa_wse3.sh`) and record measured WSE-3 cycle counts & speedups in `verif/FFT.md`.
3. Create `verif/FFT.md` documenting the formalization, proofs, explicit proof boundary, and simulator benchmark results (mirroring `verif/SUMMA.md`).
