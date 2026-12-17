From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec SymRun.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Cerebras SDK benchmarks/gemm-collectives_2d

    https://github.com/Cerebras/sdk-examples/tree/d19f2ca3e51285fc5904c78643b38819a2f26c44/benchmarks/gemm-collectives_2d
    WSE-3 commands (commands_wse3.sh):
      cslc --arch=wse3 ./layout.csl --fabric-dims=11,6 --fabric-offsets=4,1
        --params=P:4,Mt:14,Kt:14,Nt:14 --memcpy --channels=1 -o out
      cs_python run.py --name out
    Device launches covered by this contract:
      main *)

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** Compute matC = matA * matB for two 56x56 matrices. For all three matrices
    PE (x,y) holds block row y, block column x as a column-major 14x14 tile.

    All arithmetic is exact over R. Inputs are arbitrary reals; every other
    field is private scratch with arbitrary initial contents. Every PE must
    complete all of its phases, every channel must drain, and the kernel must
    be race-free and deadlock-free. *)

Definition grid : nat * nat := (4, 4).

Definition abi : list external_field := [
  ExtField "matA"%string 196 F32 Input false;
  ExtField "matB"%string 196 F32 Input false;
  ExtField "matC"%string 196 F32 Output false
].

Definition pes : list pe := grid_pes grid.
Definition inputs := pe -> string -> nat -> R.
Definition atPE (x y : nat) : pe := (Z.of_nat x, Z.of_nat y).
Definition cells (ms : pe -> @memory R) (p : pe) (f : string) : list R := ms p (named f).
Definition tab (n : nat) (f : nat -> R) : list R := map f (seq 0 n).
Definition rsum (n : nat) (f : nat -> R) : R := fold_right Rplus 0%R (tab n f).

Definition correct (u : inputs) (ms : pe -> @memory R) : Prop :=
  forall x y : nat, x < 4 -> y < 4 ->
    cells ms (atPE x y) "matC"%string = tab 196 (fun n =>
      let i := Nat.modulo n 14 in
      let j := Nat.div n 14 in
      rsum 4 (fun t => rsum 14 (fun k =>
        (u (atPE t y) "matA"%string (14 * k + i)%nat *
         u (atPE x t) "matB"%string (14 * j + k)%nat)%R))).

(** Standard obligations; prove them with [SymRun.std_valid_intro]. *)
Definition valid : kernel -> list pe -> Prop := SymRun.std_valid grid abi correct.
(* END PUBLIC CONTRACT *)

End Spec.
