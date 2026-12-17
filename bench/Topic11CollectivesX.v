From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec SymRun.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Cerebras SDK tutorials/topic-11-collectives (x)

    https://github.com/Cerebras/sdk-examples/tree/d19f2ca3e51285fc5904c78643b38819a2f26c44/tutorials/topic-11-collectives
    WSE-3 commands (commands_wse3.sh):
      cslc --arch=wse3 ./layout.csl --fabric-dims=22,17 --fabric-offsets=4,1
        --params=Pw:15,Ph:15,chunk_size:3 -o out --memcpy --channels=1
        --width-west-buf=0 --width-east-buf=0
      cs_python run.py --name out
    Device launches covered by this contract:
      f_run_x *)

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** For each row of 15 PEs, broadcast the 45 f32 values at column 0 to the
    other 14 columns. The root's receive buffer stays zero. Reduce all receive
    buffers by elementwise addition back to column 0. Only f_run_x is
    measured; f_run_y is an independent integer scatter/gather.

    All arithmetic is exact over R. Inputs are arbitrary reals; every other
    field is private scratch with arbitrary initial contents. Every PE must
    complete all of its phases, every channel must drain, and the kernel must
    be race-free and deadlock-free. *)

Definition grid : nat * nat := (15, 15).

Definition abi : list external_field := [
  ExtField "broadcast_data"%string 45 F32 Input false;
  ExtField "broadcast_recv"%string 45 F32 Output false;
  ExtField "faddh_result"%string 45 F32 Output false
].

Definition pes : list pe := grid_pes grid.
Definition inputs := pe -> string -> nat -> R.
Definition atPE (x y : nat) : pe := (Z.of_nat x, Z.of_nat y).
Definition cells (ms : pe -> @memory R) (p : pe) (f : string) : list R := ms p (named f).
Definition tab (n : nat) (f : nat -> R) : list R := map f (seq 0 n).
Definition rsum (n : nat) (f : nat -> R) : R := fold_right Rplus 0%R (tab n f).

Definition correct (u : inputs) (ms : pe -> @memory R) : Prop :=
  forall y : nat, y < 15 ->
    let root := atPE 0 y in
    let values := u root "broadcast_data"%string in
    (forall x : nat, x < 15 ->
       cells ms (atPE x y) "broadcast_recv"%string =
         if Nat.eqb x 0 then tab 45 (fun _ => 0%R) else tab 45 values) /\
    cells ms root "faddh_result"%string = tab 45 (fun i => (14 * values i)%R).

(** Standard obligations; prove them with [SymRun.std_valid_intro]. *)
Definition valid : kernel -> list pe -> Prop := SymRun.std_valid grid abi correct.
(* END PUBLIC CONTRACT *)

End Spec.
