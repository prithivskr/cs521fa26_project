# ChainReduce16: every candidate the agentic search submitted

Final program: `w1.4 (bench-20261216-201103)`. Each folder holds the candidate's kernel IR
(`kernel.json`), Rocq proof script (`proof.ltac`), outcome, generated CSL (if it
lowered) and simulator results (if it ran). Compiled ELFs and simulator traces
are omitted; rebuild a candidate from `csl/` with the cslc command in
`../program/build.json`.

| run | candidate | status | proved | whole job | kernel | first error line |
|---|---|---|---|---|---|---|
| 20261216-201103 | w0.0 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-201103 | w0.1 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-201103 | w0.2 | simulation_failed | yes | - | - | target run stall at stage readback:out |
| 20261216-201103 | w0.3 | measured | yes | 5972 | 256 |  |
| 20261216-201103 | w1.0 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-201103 | w1.1 | measured | yes | 5971 | 256 |  |
| 20261216-201103 | w1.2 | measured | yes | 5970 | 256 |  |
| 20261216-201103 | w1.3 | measured | yes | 6253 | 540 |  |
| 20261216-201103 | w1.4 | measured | yes | 5938 | 199 |  |
| 20261216-201103 | w28.0 | measured | yes | 6101 | 384 |  |
| 20261216-201103 | w4.0 | simulation_failed | yes | - | - | target run stall at stage readback:out |
| 20261216-201103 | w5.0 | measured | yes | 5938 | 199 |  |
