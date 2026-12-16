From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Standalone non-matmul Rocq specification: 2x1 vector send and double

    Demonstrates compiling a pure Rocq [JOB_SPEC] with no problem-specific
    Python code. On a non-square 2x1 PE grid:
    - PE (0,0) holds input [u[4]] and sends it east to PE (1,0);
    - PE (1,0) computes [v[i] = 2 * u_00[i]] over exact reals. *)

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** 2x1 vector send-and-double over the exact reals.

    Grid: 2x1 rectangle of PEs: (0,0) and (1,0).
    External F32 1-D arrays on every PE:
      - u[4] (input): arbitrary real input values on each PE.
      - v[4] (output): arbitrary initial values; at completion PE (1,0)'s
        [v[i]] must equal [2 * u_00[i]] for i in 0..3.
    Every other field is private scratch with arbitrary initial contents.
    Every PE must complete all of its phases, every channel must drain, and
    the kernel must be race-free and deadlock-free. *)

Definition grid : nat * nat := (2, 1).

Definition abi : list external_field := [
  ExtField "u"%string 4 F32 Input false;
  ExtField "v"%string 4 F32 Output false
].
(* END PUBLIC CONTRACT *)

Definition pes : list pe := grid_pes grid.

Definition init_cell (U : pe -> nat -> R) (S : pe -> identifier -> nat -> R)
  (p : pe) (f : identifier) (n : nat) : R :=
  if id_dec f (named "u"%string) then U p n else S p f n.

Definition initial (k : kernel) (U : pe -> nat -> R)
  (S : pe -> identifier -> nat -> R) : pe -> @memory R :=
  fun p f =>
    match field_len_at F32 k p f with
    | Some len => map (init_cell U S p f) (seq 0 len)
    | None => []
    end.

Definition expected_v (U : pe -> nat -> R) : list R :=
  map (fun i => (U (0%Z, 0%Z) i + U (0%Z, 0%Z) i)%R) (seq 0 4).

Definition valid (k : kernel) (sched : list pe) : Prop :=
  abi_shape grid abi k = true /\
  (forall U S, exists ms pc sto,
     @run_phased _ JobSpec.real_ops k sched (initial k U S) (fun _ => 0%nat) (fun _ => []) =
       Some (ms, pc, sto) /\
     (forall p, exists ts, @pe_program _ JobSpec.real_ops k p = Some ts /\ pc p = List.length ts) /\
     (forall d, sto d = []) /\
     ms (1%Z, 0%Z) (named "v"%string) = expected_v U) /\
  (forall p, ~ In p pes -> @pe_program _ JobSpec.real_ops k p = Some []) /\
  race_free k = true /\
  deadlock_free k.

End Spec.
