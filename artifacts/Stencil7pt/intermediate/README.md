# Stencil7pt: every candidate the agentic search submitted

Final program: `w0.1 (bench-20261216-211037)`. Each folder holds the candidate's kernel IR
(`kernel.json`), Rocq proof script (`proof.ltac`), outcome, generated CSL (if it
lowered) and simulator results (if it ran). Compiled ELFs and simulator traces
are omitted; rebuild a candidate from `csl/` with the cslc command in
`../program/build.json`.

| run | candidate | status | proved | whole job | kernel | first error line |
|---|---|---|---|---|---|---|
| 20261216-211037 | w0.0 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-211037 | w0.1 | measured | yes | 7646 | 291 |  |
| 20261216-211037 | w0.2 | measured | yes | 7652 | 289 |  |
