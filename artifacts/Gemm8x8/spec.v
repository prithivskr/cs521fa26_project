From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec SymRun.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Cerebras SDK benchmarks/gemm-collectives_2d at 8x8 (2x2 tiles)

    https://github.com/Cerebras/sdk-examples/tree/d19f2ca3e51285fc5904c78643b38819a2f26c44/benchmarks/gemm-collectives_2d
    Built with --params=P:4,Mt:2,Kt:2,Nt:2 (the official size, 14x14 tiles,
    is too large to prove within the proof gate's time limit). *)

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** Compute matC = matA * matB for two 8x8 matrices on a 4x4 grid of PEs. For
    all three matrices PE (x,y) holds block row y, block column x as a
    column-major 2x2 tile: tile index 2*col + row.

    All arithmetic is exact over R. Inputs are arbitrary reals; every other
    field is private scratch with arbitrary initial contents. Every PE must
    complete all of its phases, every channel must drain, and the kernel must
    be race-free and deadlock-free. *)

Definition grid : nat * nat := (4, 4).

Definition abi : list external_field := [
  ExtField "matA"%string 4 F32 Input false;
  ExtField "matB"%string 4 F32 Input false;
  ExtField "matC"%string 4 F32 Output false
].

Definition pes : list pe := grid_pes grid.
Definition inputs := pe -> string -> nat -> R.
Definition atPE (x y : nat) : pe := (Z.of_nat x, Z.of_nat y).
Definition cells (ms : pe -> @memory R) (p : pe) (f : string) : list R := ms p (named f).
Definition tab (n : nat) (f : nat -> R) : list R := map f (seq 0 n).
Definition rsum (n : nat) (f : nat -> R) : R := fold_right Rplus 0%R (tab n f).

Definition correct (u : inputs) (ms : pe -> @memory R) : Prop :=
  forall x y : nat, x < 4 -> y < 4 ->
    cells ms (atPE x y) "matC"%string = tab 4 (fun n =>
      let i := Nat.modulo n 2 in
      let j := Nat.div n 2 in
      rsum 4 (fun t => rsum 2 (fun k =>
        (u (atPE t y) "matA"%string (2 * k + i)%nat *
         u (atPE x t) "matB"%string (2 * j + k)%nat)%R))).

(** Standard obligations; prove them with [SymRun.std_valid_intro]. *)
Definition valid : kernel -> list pe -> Prop := SymRun.std_valid grid abi correct.
(* END PUBLIC CONTRACT *)

End Spec.
