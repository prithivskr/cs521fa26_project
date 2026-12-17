# Gemm8x8: every candidate the agentic search submitted

Final program: `w0.2 (bench-20261216-212553)`. Each folder holds the candidate's kernel IR
(`kernel.json`), Rocq proof script (`proof.ltac`), outcome, generated CSL (if it
lowered) and simulator results (if it ran). Compiled ELFs and simulator traces
are omitted; rebuild a candidate from `csl/` with the cslc command in
`../program/build.json`.

| run | candidate | status | proved | whole job | kernel | first error line |
|---|---|---|---|---|---|---|
| 20261216-212553 | w0.0 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-212553 | w0.1 | build_failed | yes | - | - | lower: exit status 1: SyntaxError: Stream 'west' is declared with bound 4, but 12 element(s) are received from it. note: the bound of a stre |
| 20261216-212553 | w0.2 | measured | yes | 7205 | 630 |  |
| 20261216-212553 | w0.3 | build_failed | yes | - | - | lower: exit status 1: SyntaxError: Color 3 at PEs [0:1, 1:2] requires 5 switch positions, but a router holds at most 4 per color on wse3. no |
| 20261216-212553 | w0.4 | build_failed | yes | - | - | lower: exit status 1: SyntaxError: PEs [1:2, 1:2] would need 7 concurrent output queues (live groups ['channel 6', 'channel 1', 'channel 10' |
| 20261216-212553 | w0.5 | simulation_failed | yes | - | - | target run stall at stage readback:matC |
| 20261216-212553 | w0.6 | measured | yes | 7357 | 757 |  |
| 20261216-212553 | w0.7 | simulation_failed | yes | - | - | target run stall at stage readback:matC |
| 20261216-212553 | w0.8 | measured | yes | 7226 | 650 |  |
