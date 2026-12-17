# Gemv: every candidate the agentic search submitted

Final program: `w12.0 (bench-20261216-193904)`. Each folder holds the candidate's kernel IR
(`kernel.json`), Rocq proof script (`proof.ltac`), outcome, generated CSL (if it
lowered) and simulator results (if it ran). Compiled ELFs and simulator traces
are omitted; rebuild a candidate from `csl/` with the cslc command in
`../program/build.json`.

| run | candidate | status | proved | whole job | kernel | first error line |
|---|---|---|---|---|---|---|
| 20261216-193904 | w0.0 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w0.1 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w0.2 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w1.0 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-193904 | w1.1 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-193904 | w1.2 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w1.3 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w1.4 | measured | yes | 13561 | 711 |  |
| 20261216-193904 | w1.5 | measured | yes | 13558 | 711 |  |
| 20261216-193904 | w1.6 | measured | yes | 13594 | 746 |  |
| 20261216-193904 | w11.0 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w12.0 | measured | yes | 13519 | 668 |  |
| 20261216-193904 | w13.0 | measured | yes | 13538 | 691 |  |
| 20261216-193904 | w2.0 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-193904 | w2.1 | build_failed | yes | - | - | lower: exit status 1: AssertionError: Expected up to two DSDs for key east, got ['east_out_dsd', 'east_out_dsd', 'east_out_dsd']. |
| 20261216-193904 | w2.2 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w2.3 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w2.4 | measured | yes | 13653 | 808 |  |
| 20261216-193904 | w2.5 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w3.0 | build_failed | yes | - | - | lower: exit status 1: SyntaxError: PEs [0:1, 0:1] would need 7 concurrent output queues (live groups ['channel 6', 'channel 0', 'channel 1', |
| 20261216-193904 | w3.1 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w3.2 | build_failed | yes | - | - | compile: exit status 1 |
| 20261216-193904 | w3.3 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w3.4 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-193904 | w4.0 | measured | yes | 13533 | 683 |  |
| 20261216-193904 | w5.0 | measured | yes | 13569 | 722 |  |
| 20261216-193904 | w6.0 | measured | yes | 13828 | 980 |  |
| 20261216-193904 | w7.0 | measured | yes | 13522 | 672 |  |
| 20261216-193904 | w8.0 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-201103 | w0.0 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-201103 | w0.1 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-201103 | w0.2 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-201103 | w0.3 | simulation_failed | yes | - | - | target run stall at stage readback_timestamps |
| 20261216-201103 | w0.4 | build_failed | yes | - | - | compile: exit status 1 |
| 20261216-201103 | w0.5 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-201103 | w1.0 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-201103 | w1.1 | unproved | no | - | - | proof: Rocq did not close the refinement proof |
| 20261216-201103 | w1.2 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-201103 | w1.3 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-201103 | w1.4 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
| 20261216-201103 | w1.5 | simulation_failed | yes | - | - | target run stall at stage readback:vecY |
