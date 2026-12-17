From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec SymRun.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Chain reduction (verif/ChainReduce.v, the SpaDA paper's example), K = 16

    The repository's hand-verified kernel streams the K partial sums west
    along a 1xK row of PEs; verif/benchmarks/chain_sweep.py measures it for
    K = 4, 8, 16, ... on the WSE-3 simulator. *)

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** Elementwise sum of 16 vectors on a 1x16 row of PEs. Each PE (x,0) holds a
    vector a[16]. At the end, out[k] on PE (0,0) must be the sum over all 16
    PEs of a[k]. The host uploads a to every PE and reads out only from (0,0);
    elsewhere out is arbitrary scratch. There is no prescribed order of
    additions.

    All arithmetic is exact over R. Inputs are arbitrary reals; every other
    field is private scratch with arbitrary initial contents. Every PE must
    complete all of its phases, every channel must drain, and the kernel must
    be race-free and deadlock-free. *)

Definition grid : nat * nat := (16, 1).

Definition abi : list external_field := [
  ExtField "a"%string 16 F32 Input false;
  ExtFieldAt "out"%string 16 F32 Output false None (Some (0, 0, 1, 1))
].

Definition pes : list pe := grid_pes grid.
Definition inputs := pe -> string -> nat -> R.
Definition atPE (x y : nat) : pe := (Z.of_nat x, Z.of_nat y).
Definition cells (ms : pe -> @memory R) (p : pe) (f : string) : list R := ms p (named f).
Definition tab (n : nat) (f : nat -> R) : list R := map f (seq 0 n).
Definition rsum (n : nat) (f : nat -> R) : R := fold_right Rplus 0%R (tab n f).

Definition correct (u : inputs) (ms : pe -> @memory R) : Prop :=
  cells ms (atPE 0 0) "out"%string = tab 16 (fun k => rsum 16 (fun x => u (atPE x 0) "a"%string k)).

(** Standard obligations; prove them with [SymRun.std_valid_intro]. *)
Definition valid : kernel -> list pe -> Prop := SymRun.std_valid grid abi correct.
(* END PUBLIC CONTRACT *)

End Spec.
