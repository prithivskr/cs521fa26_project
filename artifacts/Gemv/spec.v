From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec SymRun.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Cerebras SDK benchmarks/gemv-collectives_2d

    https://github.com/Cerebras/sdk-examples/tree/d19f2ca3e51285fc5904c78643b38819a2f26c44/benchmarks/gemv-collectives_2d
    WSE-3 commands (commands_wse3.sh):
      cslc --arch=wse3 ./layout.csl --fabric-dims=11,6 --fabric-offsets=4,1
        --params=kernel_rows:4,kernel_cols:4,matrix_rows:32,matrix_cols:16
        --memcpy --channels=1 -o out
      cs_python run.py --name out
    Device launches covered by this contract:
      main *)

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** Compute vecY = matA*vecX + vecB for a 32x16 matrix. PE (x,y) holds
    block row y, block column x as a row-major 8x4 tile. Both complete input vectors
    are at (0,0); return the complete result at (3,3). As in the SDK host, vecX and
    vecB are uploaded only to (0,0) and vecY is read only from (3,3); elsewhere
    these arrays start as arbitrary scratch.

    All arithmetic is exact over R. Inputs are arbitrary reals; every other
    field is private scratch with arbitrary initial contents. Every PE must
    complete all of its phases, every channel must drain, and the kernel must
    be race-free and deadlock-free. *)

Definition grid : nat * nat := (4, 4).

Definition abi : list external_field := [
  ExtField "matA"%string 32 F32 Input false;
  ExtFieldAt "vecX"%string 16 F32 Input false (Some (0, 0, 1, 1)) None;
  ExtFieldAt "vecB"%string 32 F32 Input false (Some (0, 0, 1, 1)) None;
  ExtFieldAt "vecY"%string 32 F32 Output false None (Some (3, 3, 1, 1))
].

Definition pes : list pe := grid_pes grid.
Definition inputs := pe -> string -> nat -> R.
Definition atPE (x y : nat) : pe := (Z.of_nat x, Z.of_nat y).
Definition cells (ms : pe -> @memory R) (p : pe) (f : string) : list R := ms p (named f).
Definition tab (n : nat) (f : nat -> R) : list R := map f (seq 0 n).
Definition rsum (n : nat) (f : nat -> R) : R := fold_right Rplus 0%R (tab n f).

Definition correct (u : inputs) (ms : pe -> @memory R) : Prop :=
  cells ms (atPE 3 3) "vecY"%string = tab 32 (fun i =>
    (u (atPE 0 0) "vecB"%string i + rsum 16 (fun j =>
      u (atPE (Nat.div j 4) (Nat.div i 8)) "matA"%string
        (4 * Nat.modulo i 8 + Nat.modulo j 4)%nat *
      u (atPE 0 0) "vecX"%string j))%R).

(** Standard obligations; prove them with [SymRun.std_valid_intro]. *)
Definition valid : kernel -> list pe -> Prop := SymRun.std_valid grid abi correct.
(* END PUBLIC CONTRACT *)

End Spec.
