# FFT example and fused reshape

This example follows the radix-2 Stockham FFT in the Cerebras SDK benchmark
`sdk-examples/benchmarks/fft-1d-2d` (`fft.csl`, `reshape.csl`, `ucode_2d.csl`,
`layout.csl`, and `run.py`). `Fft.v` builds complete Spatial IR kernels directly in
Rocq for a 1D FFT of length N=4 and N=8 on one PE, and for a 2D 4x4 FFT on a 4x1 row
of PEs. Each kernel has two variants. Baseline unrolls the SDK schedule, including
the reshape copies. Fused stores each butterfly result straight into its
post-reshape slot, so it has no reshape copies. Both variants apply the same
floating-point operations to the same operands.

`FftProofs.v` proves that Baseline and Fused give the host identical results for any
arithmetic, and therefore for IEEE binary32, under every schedule and every channel
capacity of at least 1. `FftReal.v` proves that the kernels compute the DFT over the
real numbers, from ring-level theorems in `FftProofs.v` and `FftBatchProofs.v`. None
of these files changes the existing model files (`SpadaIR.v`, `SpadaSemantics.v`,
`SpadaArithmetic.v`, `SpadaElaboration.v`, `SpadaEquivalence.v`, `SpadaRefinement.v`,
`SpadaRouting.v`, and `SpadaDeployment.v`).

## The SDK algorithm

### Data layout and twiddle table

A complex vector of length N is stored interleaved in `x : f32[2*N]`, with
`re(k) = x[2*k]` and `im(k) = x[2*k+1]`. The host preloads a twiddle table
`f_twiddle : f32[N]` that holds N/2 complex values. `run.py` builds it as
`f_twiddle[2*k] = cos(2*pi*k/N)` and `f_twiddle[2*k+1] = sin(2*pi*k/N)` for
`k = 0 .. N/2-1`. The private scratch array `xaux : f32[N]` holds the twiddled upper
half of `x` during a stage. The FFT works in natural order, with no bit reversal at
entry or exit.

### Stockham stages

`fft.csl` runs one stage per `(stride, sub)` pair, starting at `stride = N` and halving
until `sub = stride/2` reaches 1. `Fft.stages` computes the same list. For N=8 it is
`(8,4), (4,2), (2,1)`. Each stage has three steps.

1. **Twiddle multiply.** For each block at float offset `b*stride`, the SDK runs one
   `@fmuls` and two `@fmacs` DSD operations on the upper half `x[N .. 2N-1]` and writes
   the result to `xaux`. For one complex element `(sr, si)` and twiddle `(cos, sin)`,
   this computes `(sr*cos + si*sin, si*cos - sr*sin)`, which is the product with
   `cos - i*sin`. `twiddle_block` unrolls this into four scalar statements per complex
   element: `xaux[p] = x[N+p] * cos`, then `xaux[p] = fma(xaux[p], x[N+p+1], sin)`,
   then `xaux[p+1] = x[N+p+1] * cos`, then `xaux[p+1] = fma(xaux[p+1], x[N+p], -sin)`.
2. **Even/odd butterfly.** `x[N+i] = x[i] - xaux[i]`, then `x[i] = x[i] + xaux[i]`,
   for every `i < N` (`fft.csl` lines 98 and 99, `butterfly_baseline`).
3. **Reshape**, on every stage except the last (`sub > 1`). The SDK first copies
   `x[N .. 2N-1]` into `xaux` (N stores). Four `reshape.csl` passes then move the
   second half of every stride-length chunk of the sums in `x` and of the differences
   in `xaux` into `x[N .. 2N-1]`, and the first halves into `x[0 .. N-1]` (2N stores).
   The reshape costs 3N copy stores per non-final stage. `reshape_baseline` unrolls
   it.

The 2D FFT runs a 1D FFT on each PE's row, transposes the 4x4 matrix across the PE
row, and runs a second 1D FFT on each PE. PE `r` starts with row `r` of the matrix M.
At the end, slot `kr` of PE `kc` holds `DFT2D(M)[kr, kc]`, so the host transposes the
gathered array, as `run.py` line 190 does.

## Kernels in Fft.v

The kernels use statically unrolled scalar assignments with literal indices. The
SDK uses vector DSD operations.

| Kernel | Generator | Grid | Fields per PE | Phases |
|---|---|---|---|---:|
| `fft1d_4_baseline`, `fft1d_4_fused` | `fft1d_kernel 4 v` | 1x1 | `x[8]`, `f_twiddle[4]`, `xaux[4]` | 1 |
| `fft1d_8_baseline`, `fft1d_8_fused` | `fft1d_kernel 8 v` | 1x1 | `x[16]`, `f_twiddle[8]`, `xaux[8]` | 1 |
| `fft2d_baseline`, `fft2d_fused` | `fft2d_kernel v` | 4x1 | `x[8]`, `f_twiddle[4]`, `xaux[4]`, `tx[2]`, `rx[2]` | 5 |
| `fft1d_8_batch_baseline`, `fft1d_8_batch_fused` | `fft1d_batch_kernel 8 16 8 v` | 16x8 = 128 PEs | as `fft1d_8` | 1 |
| `fft2d_batch_baseline`, `fft2d_batch_fused` | `fft2d_batch_kernel 32 v` | 4x32 = 128 PEs | as `fft2d` | 5 |

All fields are `f32`. The host reads and writes `x` and `f_twiddle`. The fields
`xaux`, `tx`, and `rx` are private scratch. Each kernel exports a JSON AST
(`fft1d_4_baseline_json` and so on), which `fft_emit.ml` writes to
`generated-spada/<family>-<variant>.json`, for example
`generated-spada/fft2d-batch-fused.json`.

The 2D kernel (`fft2d_layout`) has five phases:

1. A local FFT, `fft_1d_body 4 v`, on every PE (`local_fft_phase`).
2. Three transpose phases, one per round of `transpose_rounds`: `(0,1), (2,3)`, then
   `(0,2), (1,3)`, then `(0,3), (1,2)`. In each pair `p < q`, the PEs exchange one
   complex value over two `Relative` streams, `tr_p_q` and `tr_q_p`, each with a
   2-float buffer. PE `p` sends and then receives. PE `q` receives and then sends. Each
   PE copies the value into `tx`, sends `tx`, receives into `rx`, and copies `rx` back
   into `x`.
3. A second local FFT on every PE.

### Batch kernels for 128 PEs

The two batch kernels exist for simulator runs on at least 100 PEs. They reuse the
verified bodies unchanged. Every PE of `fft1d_8_batch_*` runs `fft_1d_body 8 v` on its
own vector. Every row of `fft2d_batch_*` runs the `fft2d_kernel` schedule on its own
4x4 matrix. `fft2d_batch_kernel` replaces each single PE `x` of the 2D layout with the
column `x` of height 32. All transpose streams have `dy = 0`, so rows never exchange
data. `FftBatchProofs.v` proves the batch kernels' results, as described under "What
the proofs establish".

## Fused removes every reshape copy

`butterfly_fused` applies to a stage when `sub > 1` and `m = N/stride <= 2`. That
covers every non-final stage of N=4 and N=8. For other stages it falls back to the
Baseline butterfly and reshape. N=16 is the first length with such a stage. The final
stage (`sub = 1`) uses the Baseline butterfly in both variants, because it has no
reshape.

Fused computes each butterfly sum and difference with the same operation on the
same cells `x[src]` and `xaux[src]` as Baseline. It writes the result to the slot
where the Baseline reshape would later copy it:

- Results from the second half of each chunk (`src = sub + c*stride + r`) go to
  `x[N .. 2N-1]`. The butterfly no longer reads that range, because the twiddle step
  has already read it into `xaux`.
- Results from the first half of each chunk (`src = c*stride + r`) go to
  `x[0 .. N-1]`. Fused processes these chunks in reverse order, `c = m-1 .. 0`, and
  writes the difference before the sum. With that order, no statement overwrites a
  source cell that a later statement still reads.

The twiddle statements are the same in both variants (`fft_stage` shares
`twiddle_stage`). Fused only removes copies, so it needs no reassociation and no
algebraic identity. `fft1d_4_equivalent`, `fft1d_8_equivalent`, and `fft2d_equivalent`
prove the result for arbitrary arithmetic.

Stores per PE, counted on the emitted statements:

| Kernel | `x` Baseline | `xaux` Baseline | `x` Fused | `xaux` Fused | Copies removed |
|---|---:|---:|---:|---:|---:|
| 1D N=4 | 24 | 20 | 16 | 16 | 12 |
| 1D N=8 | 80 | 64 | 48 | 48 | 48 |
| 2D 4x4 | 54 | 40 | 38 | 32 | 24 |

The Rocq Examples `Fft.fft1d_4_store_reduction` and `Fft.fft1d_8_store_reduction`
prove the 1D rows by `vm_compute` on `count_stores_to`. The 2D row is two N=4 bodies
plus 2 `x` stores per transpose round, and both variants also store `tx` 6 times.
`test_fft.py` checks the 2D row on the extracted IR and in the generated CSL. The
number of arithmetic statements is the same in both variants: 32 for N=4, 96 for
N=8, and 64 per PE for 2D (`csl_counts` in `benchmarks/fft_wse3_results.json`).

## What the proofs establish

Every theorem in `FftProofs.v`, `FftBatchProofs.v`, and `FftReal.v` is about the exact
`Spada.kernel` values that `Fft.v` exports to JSON. There is no `Admitted`. For every
theorem and Example in `FftProofs.v` and `FftBatchProofs.v`, `Print Assumptions`
prints `Closed under the global context`. The real-number theorems in `FftReal.v` add
exactly the three axioms that Stdlib's real numbers rest on, and nothing else.
`FftProofs.v` compiles in about 18 s, `FftBatchProofs.v` in about 8 s, and `FftReal.v`
in about 1 s. Running `rocq check` on all four FFT files and their dependencies takes
about 20 s.

### Execution model

Section 1 of `FftProofs.v` defines a small-step machine. Arithmetic is a parameter
(`vadd`, `vsub`, `vmul`, `vfma`, and `vneg` over any type `V`). On every construct the
FFT kernels use, the machine runs a kernel the way `SpadaSemantics.v` and SpaDA's
lowering do:

- Each PE of the `Place` grid runs one sequential program: its statements of every
  phase, in phase order. There is no barrier between phases, as in SpaDA's
  `inline_phases` and in the per-PE task of `SpadaElaboration.v`.
- Each edge of a declared stream is a FIFO channel, identified by phase, stream,
  sending PE, and receiving PE. `Send` moves its array one element per step. An
  element waits while the channel holds `cap c` elements, or once the stream's
  declared extent is used up. `Receive` takes one element per step and waits while
  the channel is empty. An assignment is one step.
- Any enabled step of any PE may run next (`mstep`). `nsteps cap n s t` says that
  some schedule reaches `t` from `s` in `n` steps.

`run_view` runs the machine round-robin with capacity-1 channels. It returns every
external field on every PE, in field order and then PE order, which is `x` and then
`f_twiddle` here. It fails on a deadlock, on an element left in a channel, or on any
statement outside the supported fragment, such as an index that is not a literal.

Steps of different PEs commute (`mstep_diamond`). Each PE owns its memory. Only a
channel's sender can put to it, and only its receiver can take from it.

- `schedule_independent`: if some execution with capacity-1 channels finishes, then
  under any channel capacities of at least 1, every execution reaches the same final
  state in the same number of steps. No execution deadlocks, runs longer, or ends in
  another state.
- `outcome_unique`: if `run_view k f = Some r`, then every execution of `k` from `f`,
  under any schedule and any capacities of at least 1, gives the host `r`. Every
  theorem about `run_view` below therefore holds for every execution.
- `fft_kernels_succeed` and `fft_kernels_schedule_independent`: all six kernels finish
  from every initial memory, with any arithmetic, under every schedule and every
  capacity of at least 1.
- `fft1d_4_equivalent`, `fft1d_8_equivalent`, and `fft2d_equivalent`: for every
  initial memory and every arithmetic, Baseline and Fused give the same `run_view`.
  `fft_equivalent_any_schedule` extends this to any two executions.
- `fft1d_4_scratch_irrelevant`, `fft1d_8_scratch_irrelevant`, and
  `fft2d_scratch_irrelevant`: for both variants, replacing every non-external buffer
  (`xaux`, `tx`, and `rx`) with arbitrary contents does not change `run_view`.
- `fft2d_transpose_phases`: the three exchange phases of `fft2d_baseline`, run with
  only its `Place` block, transpose the 4x4 complex matrix. PE `p` ends with complex
  element `p` of every PE, in PE order.
- `send_first_deadlocks` and `send_first_capacity_2`: in a test kernel where both PEs
  of a pair send a 2-element message before receiving, capacity-1 channels deadlock
  and capacity-2 channels finish. The FFT kernels avoid this, because in each pair
  the lower PE sends first and the other PE receives first.

### IEEE binary32 corollaries

Section 2 instantiates the machine with `ReferenceArithmetic` from
`SpadaArithmetic.v`. Values are typed bit patterns (`atom`) inside `option`. An
operation that the reference semantics rejects gives `None`, and both sides must
then agree on `None`. No exceptional value is replaced by real-number algebra.
Finite results are rounded exactly, to nearest with ties to even. Every NaN result
is encoded as one canonical quiet NaN (`nan_bits`, `0x7fc00000` for f32), so NaN
payloads do not propagate. Each corollary covers two readings of FMA. `fused_fma`
uses `fma_reference`, which rounds `a + b*c` once. `split_fma` rounds `b*c` and then
the sum.

- `fft1d_4_f32_equivalent`, `fft1d_8_f32_equivalent`, and `fft2d_f32_equivalent`:
  with either FMA reading, Baseline and Fused give the same host view for every
  initial memory.

### DFT correctness over the reals

`FftReal.v` states the DFT theorems over Stdlib's real numbers. The host loads the
SDK twiddle table `sdk_twiddles N`, which holds `cos(2*pi*k/N)` and `sin(2*pi*k/N)`
for `k < N/2`, as `run.py` computes it. `dft N x k` is the sum over `j < N` of
`x[j] * e^(-2*pi*i*j*k/N)`, with complex numbers as pairs of reals, and `dft2` is the
2D sum. `interleave` lays complex numbers out as `x` does. Every operation is exact
real arithmetic, and FMA is `a + b*c`.

- `fft1d_dft`: for N=4 and N=8, for both variants, and from every initial memory,
  the host reads the DFT of the loaded vector and the unchanged table.
- `fft2d_dft`: PE `r` starts with row `r` of a matrix M. For both variants, PE `kc`
  ends with column `kc` of the 2D DFT of M, and every PE still holds the table.
- `fft1d_8_batch_dft`: every PE of the 128-PE 1D batch returns the DFT of its own
  vector.
- `fft2d_batch_dft`: every row `y` of the 4x32 batch returns the 2D DFT of its own 4x4
  matrix. PE `(kc, y)` ends with column `kc` of row `y`'s 2D DFT, and every PE still
  holds the table.
- `fft_dft_any_schedule`: every execution gives these results, under any schedule and
  any capacities of at least 1.

`Print Assumptions fft_dft_any_schedule` lists exactly three axioms:
`ClassicalDedekindReals.sig_not_dec`, `ClassicalDedekindReals.sig_forall_dec`, and
`FunctionalExtensionality.functional_extensionality_dep`. Stdlib builds its real
numbers on them. `Print Assumptions Rplus_comm` lists two of them, and `cos_PI4` lists
all three. The FFT theorems add no axiom of their own.

### DFT correctness over a commutative ring

Each real-number theorem instantiates one of the theorems below, which are closed.
`FftReal.v` proves that `sdk_twiddles` equals their tables at `s = 1/sqrt 2`, and that
`e^(-2*pi*i*t/N)` equals the power `t` of their root, from Stdlib's values of cos and
sin at multiples of `pi/4`.

Section 3 of `FftProofs.v` runs the kernels over any type `R` with a `ring_theory` for
`eq`, with `rfma a b c = a + b*c`. `load_twiddles tw f` writes the table `tw` into
`f_twiddle` on every PE and leaves the rest of the memory `f` arbitrary. The tables are
`twiddles4 = [1; 0; 0; 1]` and `twiddles8 = [1; 0; s; s; 0; 1; -s; s]`. They are the
(cos, sin) pairs of `2*pi*k/N` for `k < N/2`, which is the SDK formula with exact
values. For N=8 the only assumption is an `s` with `s*s + s*s = 1`, which stands for
`cos(pi/4) = sin(pi/4)`. `vec` reads the complex vector in `x`, and `mat f r c` is
element `c` of PE `r`. The DFT definitions use `W4 = -i` and `W8 = s - i*s`. In
`FftProofs.v` the `ring` tactic is used only in this section.

- `fft1d_4_computes_dft`: for both variants and every initial memory, the host
  reads `dft4_flat` of the input vector and the unchanged `twiddles4`.
- `fft1d_8_computes_dft`: the same for N=8 with `dft8_flat` and `twiddles8`.
- `fft2d_computes_dft2d`: for both variants, the host reads `dft2d_layout (mat f)`,
  in which PE `kc` holds column `kc` of the 2D DFT, followed by `twiddles4` from each
  of the four PEs.
- `fft1d_4_dft_any_schedule`, `fft1d_8_dft_any_schedule`, and
  `fft2d_dft2d_any_schedule`: every execution gives these results.

### Routing

Section 4 runs `SpadaDeployment.compile_routes` with fuel 16, FIFO capacity 1, and
the 12-color palette `fft_palette` (colors 2 to 13).

- `fft2d_baseline_routes_verified` and `fft2d_fused_routes_verified`: elaboration
  succeeds and infers 12 directed flows with 12 static routes. `checked_allocate`
  accepts a coloring only if `coloring_ok` holds, so any two routes that share a color
  have non-overlapping paths. `fft_no_reuse` grants no exceptions.
- `fft2d_same_deployed_network`: Baseline and Fused infer the same flow edges.

### Store counts

`Fft.fft1d_4_store_reduction` and `Fft.fft1d_8_store_reduction` prove the
`(x Baseline, xaux Baseline, x Fused, xaux Fused)` store counts `(24, 20, 16, 16)` and
`(80, 64, 48, 48)` for `fft_1d_body`.

### The 128-PE batch kernels

`FftBatchProofs.v` uses the same machine. No PE of `fft1d_8_batch_*` communicates, so
round-robin finishes every PE in its first sweep (`independent_run`). `batch_view`
reduces the 16x8 run to one program applied to each PE's own memory, and
`single_view_step` proves that the single-PE kernel runs the same program. For
`fft2d_batch_*`, every stream has `dy = 0`, so the 32 rows evolve independently
(`batch_rel_run_rows` and `run_with_of_finished`). `batch2d_view` reduces the 4x32 run
to 32 independent copies of `fft2d_kernel`. All batch results then follow from the
single-kernel theorems, without evaluating 128 copies.

- `fft1d_8_batch_equivalent` and `fft1d_8_batch_f32_equivalent`: Baseline and Fused
  give the same host view on all 128 PEs, for every arithmetic and for both f32 FMA
  readings.
- `fft1d_8_batch_computes_dft`: for both variants, every PE returns the 8-point DFT of
  its own vector, and all 128 twiddle tables come back unchanged.
- `fft2d_batch_equivalent` and `fft2d_batch_f32_equivalent`: Baseline and Fused give
  the same host view on all 128 PEs of the 4x32 grid, for every arithmetic and for
  both f32 FMA readings.
- `fft2d_batch_computes_dft2d`: for both variants, every row `y` of the 4x32 batch
  returns the 2D DFT of its own 4x4 matrix, and all 128 twiddle tables come back
  unchanged.
- `fft_batch_equivalent_any_schedule`: both equalities hold for any two executions.
  For the 2D batch, `fft2d_batch_succeeds` shows that the round-robin run finishes.
- `fft1d_8_batch_dft_any_schedule` and `fft2d_batch_dft_any_schedule`: every execution
  of either 128-PE batch gives the DFT result.

## Proof boundary

The machine in `FftProofs.v` is a separate model, like the local interpreter in
`SummaLocalProof.v`. No proof relates it to the asynchronous machine in
`SpadaSemantics.v`, and no `weak_certificate` does either. It matches that machine on
the points listed under "Execution model". Three differences remain:

- `SpadaSemantics.v` reads a sent array when the `Send` starts and writes a received
  array when the `Receive` ends. The machine reads and writes one element per step.
  Both block the PE until the transfer finishes, so the two give the same memories.
- Stream release and end of stream are not modelled. Each FFT stream carries one
  2-element message in one phase, and no kernel tests for end of stream.
- `SpadaSemantics.v` also takes steps to spawn, start, and finish a transfer. Those
  steps touch only their own PE. That they add no behaviour between PEs is an
  argument, not a proof.

CSL lowering by `spada_bridge.py` and SpaDA is trusted, and so is `cslc`. SpaDA prints
each scalar FMA in these kernels as `(a + b * c)`. No proof covers whether `cslc`
compiles that text to a fused FMA or to a multiply followed by an add, and the f32
corollaries cover both readings. The simulator settles the question empirically.
`benchmarks/fma_reading.py` replays the inputs of every simulator run through the
`test_fft.py` interpreter. All 3128 outputs per variant match the two-rounding reading
bit for bit. A single rounding would change 1 of the 16 `fft1d-8` outputs and 169 of
the 2048 `fft1d-8-batch` outputs. The kernels built on N=4 show no difference on these
inputs. So `split_fma` is the corollary that describes the simulated hardware. The
corollaries remain theorems about the reference semantics, not a bitwise guarantee
about CSL or hardware.

The SDK's twiddle step uses `@fmacs`, which rounds once. On a 1D N=8 input chosen so
that the two readings differ, the simulated vendor kernel matches the one-rounding
reading bit for bit, and our kernels match the two-rounding reading. Two of the 16
outputs differ by one unit in the last place. So SpaDA's printing of the IR FMA as
`(a + b * c)` does not preserve the IR's single rounding, and our kernels round the
twiddle step differently from the SDK. `benchmarks/rounding_probe.py` runs a compiled
kernel on that input, and `fma_reading.py` reports which reading each run matches.

The DFT theorems use exact twiddle values. The SDK table is rounded to f32. For
example, its `cos(pi/2)` entry is `6.123234e-17`, not 0. No theorem bounds the f32
error. `test_fft.py` and the simulator runs measure it.

`ReferenceArithmetic` is not bit-exact to the simulator on NaN results. It returns
the canonical NaN, while the simulator propagates the payload of an input NaN. In a
simulator run of `fft1d_4_baseline` with NaN inputs, outputs carried the input payload
`0xffc54321`. IEEE 754 leaves NaN payloads to the implementation. The Section 1
theorems hold for every arithmetic, so Baseline and Fused also agree under an
arithmetic that models the simulator's NaN rule. The bit-for-bit agreement that
`fma_reading.py` shows is for finite outputs, between the simulator and the
`test_fft.py` interpreter.

The routing Examples cover the logical network that `SpadaDeployment` infers. They
say nothing about the colors and routes in the generated CSL.

Baseline follows `fft.csl` and `reshape.csl` by construction, not by proof. Four
differences from the SDK are deliberate or come from the backend. The kernels use
scalar statements instead of DSD operations. The twiddle FMA rounds twice in the
generated CSL and once in the SDK, as described above. The 2D transpose uses three
pairwise exchange rounds, while `ucode_2d.csl` streams on two colors, `LR_color` and
`RL_color`, into a second buffer `X_transposed`. The 2D kernels use f32, while
`layout.csl` accepts 2D only with `FP == 1` (f16).

## What test_fft.py checks

`test_fft.py` decodes the ten extracted JSON ASTs with `spada_bridge.decode` and runs
them in its own f32 interpreter, written independently of the Rocq one. Its execution
model is the Rocq machine's. Each PE runs one program across all phases. A channel
for each (phase, stream, sender, receiver) moves one element per step, and a send
waits while its channel holds `capacity` elements. `execute` runs the PEs
round-robin, or in a seeded random order over the PEs that can step. It checks array
bounds and stream sizes, and it fails on a deadlock, naming each stuck PE, or on an
element left in a channel. It does not simulate CSL task scheduling or hardware.
Every binary operation rounds once to binary32. FMA has two modes. The `fused` mode
(`fma32`) rounds the exact rational `a + b*c` once, ties to even. The `unfused` mode
(`mac_unfused`) rounds `b*c` and then the sum. The twiddle tables come from the SDK
formula. The scratch fields `xaux`, `tx`, and `rx` start as random bit patterns.

The file has 26 tests in seven classes:

- `Fma32Tests` (4 tests) checks `fma32` against double-rounding counterexamples,
  overflow, underflow, signed zero, and non-finite inputs. It also checks agreement
  with `math.fma` wherever the f64 result is exact.
- `BaselineFusedBitwiseTests` (6 tests) checks that Baseline and Fused produce
  bit-identical `x` and leave `f_twiddle` unchanged. It runs all five families in
  both FMA modes for 30 seeds. Even seeds use uniform f32 inputs in [-1, 1], and odd
  seeds use random finite bit patterns. `test_special_inputs` adds 20 seeds per single
  kernel drawn from infinities, NaNs, signed zeros, subnormals, and `FLT_MAX`.
- `AccuracyTests` (4 tests) checks that the maximum absolute error against
  `np.fft.fft` or `np.fft.fft2` is below `1e-5`, in both modes for 30 seeds per single
  kernel. For the batch kernels, it checks the same error bound and that every PE
  group's output is bit-identical to the single kernel run on the same inputs, in both
  modes for 2 seeds.
- `ScheduleTests` (5 tests) runs both variants of all five families round-robin with
  capacities 2 and 64, and in 10 seeded random orders each with capacities 1 and 2,
  in unfused mode. Every field of every PE must be bit-identical to the round-robin
  run with capacity 1.
- `ExchangeOrderTests` (2 tests) reorders round 1 of `fft2d_baseline`. If both PEs of
  the first pair send first, the kernel deadlocks at capacity 1, with each of the two
  stuck sending `tx[1]`, and at capacity 2 its memory equals the unmodified kernel's.
  If both receive first, it deadlocks at capacities 1, 2, and 64. Each check runs
  round-robin and in 10 random orders, and compares the exact stuck state.
- `StructureTests` (2 tests) checks that each batch JSON equals its single kernel's
  JSON apart from the name and the subgrids. It also checks that every phase's compute
  blocks cover all 128 PEs.
- `StoreCountTests` (3 tests) checks the per-PE, per-phase `(x, xaux)` store counts on
  the IR against the Rocq values. It checks the per-PE Fused reductions: `(8, 4)` for
  N=4, `(32, 16)` for N=8, and `(16, 8)` for 2D. It also checks that the lowered WSE-3
  CSL keeps every store on every PE.

On this checkout, `.venv/bin/python -m unittest -v test_fft` reports
`Ran 26 tests in 14.415s` and `OK`.

## The store reduction does not change simulator cycles

All ten kernels ran on the WSE-3 simulator of Cerebras SDK 2.10.1 and matched NumPy.
Baseline and Fused have identical cycle counts on every PE.

### Method

`benchmarks/fft_wse3.sh` compiles each timing-enabled CSL directory
`generated-spada/<family>-<variant>-perf-wse3/` with `cslc --arch=wse3`, a fabric of
`(width+7) x (height+2)`, offsets `(4,1)`, memcpy enabled, and one channel. It then
runs `benchmarks/run_fft.py` once per kernel. One sample is one launch on a fresh
`SdkRuntime`. The runner uploads seeded uniform f32 inputs in [-1, 1] (seed 7, the
same for both variants) and the SDK twiddle table, launches the kernel, and reads
back `x`, `f_twiddle`, and the 48-bit `__benchmark_start` and `__benchmark_stop`
timestamps of every PE. The cycle count of a PE is the difference of its two
timestamps. It measures local PE duration, not a synchronized global makespan. A run
counts as correct only if the output matches `np.fft.fft` or `np.fft.fft2` in float64
from the exact f32 inputs within `1e-4`, and `f_twiddle` comes back unchanged on every
PE.

`fft1d-8-baseline` and `fft2d-batch-baseline` run a second time on a fresh runtime.
Both reruns give identical per-PE cycles and output bits. `benchmarks/compare_fft.py`
fails unless both variants received bit-identical inputs and produced bit-identical
outputs. It writes `benchmarks/fft_wse3_results.json`, which also records CSL
statement counts and SHA-256 hashes of the ASTs and CSL files.

### Results

From `benchmarks/fft_wse3_results.json`:

| Family | PEs | Baseline max cycles | Fused max cycles | Stores removed per PE | Max abs error | Output bits identical |
|---|---:|---:|---:|---:|---:|---|
| `fft1d-4` | 1 | 123 | 123 | 12 | 1.23e-7 | yes |
| `fft1d-8` | 1 | 398 | 398 | 48 | 1.92e-7 | yes |
| `fft2d` | 4 (4x1) | 384 | 384 | 24 | 5.27e-7 | yes |
| `fft1d-8-batch` | 128 (16x8) | 398 | 398 | 48 | 5.22e-7 | yes |
| `fft2d-batch` | 128 (4x32) | 384 | 384 | 24 | 5.73e-7 | yes |

The per-PE cycle arrays are identical between the two variants in every family. The
`fft2d` PEs take 381, 384, 372, and 361 cycles. Every `fft1d-8-batch` PE takes 398
cycles, the same as `fft1d-8`. The `fft2d-batch` PEs range from 361 to 384 cycles,
with a mean of 374.5, the same as `fft2d`. Each 128-PE launch took 3.2 s to 3.5 s of
host wall time.

### Why the cycle counts match

The generated CSL is straight-line scalar code in one task, `task_slot_0`, and `cslc`
optimizes the copies away. The ELF files in `out/bin/` show this:

- No ELF of any family has an `xaux` symbol, in either variant. Even Fused, which
  still stores to `xaux` 48 times in `fft1d-8`, keeps no `xaux` array in memory.
- In each of the 13 Baseline and Fused ELF pairs, `task_slot_0` and `.text` have the
  same size. In `fft1d-8`, `task_slot_0` is 1260 bytes in both binaries.
- The binaries are not byte-identical. In each pair, 2 to 4 of the 32-bit words in
  `.text` differ. In `fft1d-8`, the 4 differing words all lie inside `task_slot_0`.

To inspect a pair, run:

```sh
readelf -sW generated-spada/fft1d-8-baseline-perf-wse3/out/bin/out_0_0.elf
readelf -sW generated-spada/fft1d-8-fused-perf-wse3/out/bin/out_0_0.elf
```

No disassembly was done. The claim that `cslc` forwards values and drops the dead
copy stores is an inference from the symbol tables, the sizes, and the cycle counts.
In this lowering, the Fused store reduction did not change cycles.

## With SDK-style copies, Fused saves 13 to 21% of cycles

The SDK moves data with DSD operations, which `cslc` cannot remove.
`benchmarks/dsd_copy_probe.py` measures what Baseline's copies cost in that form. It
lowers each Baseline JSON with SpaDA and rewrites the generated CSL. Each run of two
or more consecutive scalar copies between disjoint ranges becomes one `@fmovs` on
`mem1d` DSDs, declared the way `fft.csl` declares them. Every arithmetic line stays
byte-identical. The probe compiles and runs each rewritten kernel with `run_fft.py`.
Every run matches NumPy and gives the same output bits as Fused. The rewritten CSL is
not verified. It is a measurement of copy cost, not a third kernel.

SpaDA cannot emit these copies itself. A slice assignment with a range index fails in
`spada/syntax/csl/statements.py`, because `RangeExpression` has no `eval`. A `map`
over the copy fails with multiple memory DSDs for `xaux`. Both tracebacks are in
`benchmarks/dsd_copy_results.json`.

| Family | PEs | Baseline, scalar copies | Baseline, DSD copies | Fused | Copied words per PE | `@fmovs` per PE |
|---|---:|---:|---:|---:|---:|---:|
| `fft1d-4` | 1 | 123 | 155 | 123 | 10 | 4 |
| `fft1d-8` | 1 | 398 | 455 | 398 | 42 | 12 |
| `fft2d` | 4 | 384 | 469 | 384 | 29 | 12 to 14 |
| `fft1d-8-batch` | 128 | 398 | 455 | 398 | 42 | 12 |
| `fft2d-batch` | 128 | 384 | 469 | 384 | 29 | 12 to 14 |

With the copies as DSD moves, Fused takes 21% (N=4), 13% (N=8), and 18% (2D) fewer
cycles than Baseline, at 1 PE and at 128 PEs alike. The butterfly stores are the same
lines in both versions, so the extra cycles are the moves themselves, 1.4 to 3.2
cycles per copied word. The fft1d-8 rerun gives identical cycles and output bits.

## The vendor kernel needs 2.8 to 3.8 times the cycles at N=4 and N=8

`benchmarks/sdk_reference/run.sh` measures the hand-written SDK kernel from
`sdk-examples/benchmarks/fft-1d-2d` with the same per-PE timestamps as our kernels.
For each configuration it copies the example into
`generated-spada/sdk-reference/<config>/`, and `instrument.py` patches the copy. The
start timestamp is taken on entry to the launched `f_fft`, and the stop timestamp
right before `@activate(EXIT)`. In 2D, `f_fft` runs twice, so start is taken on the
first entry and stop at the end of the second, after the transpose. Our kernels take
the start timestamp in the launch function, before `@activate` starts the compute
task, so our counts also include one task activation that the SDK counts exclude. The
difference works against our kernels. The script
compiles each copy as `commands_wse3.sh` does and runs it once on a fresh
`SdkRuntime`. It also runs the vendor's unmodified `run.py` check on the same binary.
`collect.py` writes `benchmarks/sdk_reference/results.json`.

Configurations that match one of our kernels:

| Configuration | PEs | Precision | SDK max cycles | Our Baseline | Our Fused | SDK max abs error |
|---|---:|---|---:|---:|---:|---:|
| 1D N=4 | 1 | f32 | 471 | 123 | 123 | 6.7e-8 |
| 1D N=8 | 1 | f32 | 1118 | 398 | 398 | 7.5e-8 |
| 2D 4x4 | 4 | SDK f16, ours f32 | 968 | 384 | 384 | 4.0e-3 |

SDK-only configurations, for precision and scale:

| Configuration | PEs | Precision | SDK max cycles | SDK max abs error |
|---|---:|---|---:|---:|
| 1D N=4 | 1 | f16 | 413 | 1.3e-3 |
| 1D N=8 | 1 | f16 | 989 | 1.6e-3 |
| 2D 16x16 | 16 | f16 | 4660 | 2.0e-2 |
| 2D 128x128 | 128 | f16 | 51693 | 3.5 |

In the 1D f32 rows, the SDK kernel takes 3.8 times (N=4) and 2.8 times (N=8) as many
cycles as ours. The SDK's 2D path accepts only f16, so the 2D row compares f16 with
f32. The f16 1D runs take about 12% fewer cycles than the f32 runs, so precision does
not explain the 2.5 times gap in 2D. The SDK's inputs are real values in [0, 1), and
ours are complex values in [-1, 1). Neither kernel branches on data values.

The 128x128 run fails the vendor's own elementwise check (`rtol=0.25`) on 1 of 16384
elements, whose reference value is near zero. Its largest error is 4.3e-4 of the
largest output magnitude. An uninstrumented copy, `2d-128-f16-pristine`, fails the
same check, so the timestamps do not cause the failure.

### Where the SDK kernel spends its cycles

Profile builds (`<config>-prof`) record extra tagged timestamps at each stage
boundary inside `fft.csl`. The marks add cycles, so only the headline builds give
cycle counts. The profile gives each step's share of the profiled time after
`collect.py` subtracts the measured cost of each mark. The corrected profile total is
within 10% of the headline count (518 against 471 at N=4, 1140 against 1118 at N=8,
1052 against 968 in 2D).

| Step | 1D N=4 f32 | 1D N=8 f32 | 2D 4x4 f16 |
|---|---:|---:|---:|
| Twiddle loop (one multiply and two multiply-adds per group) | 53% | 56% | 48% |
| Reshape (four `reshape` calls per stage) | 22% | 28% | 20% |
| Copy of `X_odd` into `Xaux` | 3% | 3% | 2% |
| Even/odd add and subtract | 7% | 6% | 5% |
| Transpose (fabric, local copy, second call) | 0% | 0% | 20% |
| Calls, stage setup, loop exit, timestamps | 16% | 7% | 6% |

The reshape and the `Xaux` copy are the steps that Fused removes. They take 25%, 31%,
and 22% of the profiled cycles. Each DSD operation in the twiddle loop and the
reshape costs 26 to 30 cycles and handles 2 to 3 elements on average, so the fixed
cost per operation dominates at these sizes. Our kernels use no DSD operations. They
average about 4 cycles per arithmetic statement (123 cycles for 32 statements at N=4,
398 for 96 at N=8).

The profile measures the SDK's code, not a fused version of it. It shows what the
reshape costs in a DSD implementation, which is the work Fused would save there. For
N=16 and larger, `butterfly_fused` fuses only the stages with `m <= 2`, so it would
remove only part of the reshape.

To rerun the required configurations (1D N=4 and N=8 in f32, 2D 4x4 in f16), run
`bash benchmarks/sdk_reference/run.sh` from `verif/` with the SDK on `PATH`.
`run.sh all` adds the optional configurations, the profile builds, and the pristine
128x128 build. The script reads the SDK example from a sibling `sdk-examples`
checkout, or from the directory in `SDK_FFT_SRC`.

## Reproduce

Requirements:

- Rocq 9.1 with Stdlib. The `rocq` binary must find Stdlib, for example through
  `ROCQPATH`. Set `ROCQ=` to choose the binary.
- OCaml (`ocamlc`).
- Python 3.13 or later with the packages in `requirements.txt`, installed in
  `.venv`. Set `PYTHON=` to use another interpreter. The tests use `math.fma`, which
  needs Python 3.13.
- A SpaDA checkout named `spada` in the repository root or next to the repository.
  `spada_bridge.py` looks in both places.
- For simulator runs, Cerebras SDK 2.10.1 with `cslc` and `cs_python` on `PATH`. The
  SDK wrappers run through Singularity.

From `verif/`:

```sh
make -f Full.mk fft               # extract all ten JSON ASTs and lower each to WSE-3 CSL
make -f Full.mk fft-test          # check the four FFT proof files; run the 26 tests in test_fft.py
make -f Full.mk check             # build and check every proof file, including the FFT ones
make -f Full.mk fft-perf-sources  # generate timing-enabled CSL for the simulator
```

`make -f Full.mk fft` writes untimed CSL to `generated-spada/<family>-<variant>-wse3/`.
`fft-perf-sources` writes timing-enabled CSL to
`generated-spada/<family>-<variant>-perf-wse3/`. Run `fft-perf-sources` on the
development host. The simulator runner does not call it.

To compile and simulate all ten timing-enabled directories, run from `verif/` with the
SDK on `PATH`:

```sh
bash benchmarks/fft_wse3.sh
```

The script checks that every directory has the timing exports and its launch
function before it compiles anything. It copies `run_fft.py` into each directory,
writes `result.json` there, and writes the combined report to
`benchmarks/fft_wse3_results.json`. To use CSL from another location, pass a
directory that contains the `<family>-<variant>-perf-wse3/` directories as the first
argument. To change the input seed, set `SEED` (the default is 7).

After `fft_wse3.sh`, `.venv/bin/python benchmarks/fma_reading.py` checks which FMA
rounding the simulator applied. It reads the saved results and needs no SDK. With the
SDK on `PATH`, `.venv/bin/python benchmarks/dsd_copy_probe.py` reruns the DSD-copy
probe, and `bash benchmarks/sdk_reference/run.sh` reruns the vendor comparison.

To rerun the rounding probe on our fft1d-8 Baseline build and on the SDK's 1D N=8
f32 build, run from `verif/` with the SDK on `PATH`, then rerun `fma_reading.py`:

```sh
d=generated-spada/fft1d-8-baseline-perf-wse3
cp benchmarks/rounding_probe.py $d/ && (cd $d && cs_python rounding_probe.py \
  --name out --kernel fft1d_8_baseline --result rounding_probe.json)
d=generated-spada/sdk-reference/1d-8-f32
cp benchmarks/rounding_probe.py $d/ && (cd $d && cs_python rounding_probe.py \
  --name out --kernel f_fft --symbol X --result rounding_probe.json)
```
