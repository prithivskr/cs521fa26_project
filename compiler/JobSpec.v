From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock.
Import ListNotations Spada.
Open Scope list_scope.

(** * Compiler-owned Rocq specification interface

    Any standalone Rocq specification compiled by the agentic compiler exposes
    a module implementing [JOB_SPEC]:

    - [grid : nat * nat] gives the (width, height) PE rectangle;
    - [abi : list external_field] lists every host-visible external Place array;
    - [valid : kernel -> list pe -> Prop] states mathematical correctness,
      termination, channel drainage, race freedom and deadlock freedom.

    The compiler extracts [grid] and [abi] directly from Rocq via [ExportABI]
    and checks agent proofs against [valid candidate schedule] without any
    problem-specific Python code. *)

Module JobSpec.

(** ** Host-device external memory ABI *)

Inductive field_role := Input | Output | InOut.

(** Host transfer rectangle [(x, y, width, height)] of PEs. *)
Definition rect := (nat * nat * nat * nat)%type.

(** [ef_upload] / [ef_download] restrict the host's copy to a rectangle of
    PEs ([None] = the whole grid). Cells outside the upload rectangle are
    never written by the host: a spec that declares one must treat them as
    scratch in its initial memory ([SymRun.std_valid] does). *)
Record external_field := ExtFieldAt {
  ef_name : string;
  ef_length : nat;
  ef_scalar : scalar;
  ef_role : field_role;
  ef_zero_init : bool;
  ef_upload : option rect;
  ef_download : option rect
}.

(** A field transferred on the whole grid. *)
Definition ExtField (n : string) (len : nat) (s : scalar) (r : field_role) (z : bool) : external_field :=
  ExtFieldAt n len s r z None None.

Definition in_rect (r : option rect) (p : pe) : bool :=
  match r with
  | None => true
  | Some (x, y, w, h) =>
      ((Z.of_nat x <=? fst p) && (fst p <? Z.of_nat (x + w)) &&
       (Z.of_nat y <=? snd p) && (snd p <? Z.of_nat (y + h)))%Z
  end.

Definition encode_rect (r : option rect) : tree :=
  match r with
  | None => Null
  | Some (x, y, w, h) =>
      Sequence [Number (Z.of_nat x); Number (Z.of_nat y); Number (Z.of_nat w); Number (Z.of_nat h)]
  end.

Definition role_name (r : field_role) : string :=
  match r with
  | Input => "input"%string
  | Output => "output"%string
  | InOut => "inout"%string
  end.

Definition encode_external_field (f : external_field) : tree :=
  Object "ExternalField"%string [
    ("name"%string, Text (ef_name f));
    ("length"%string, Number (Z.of_nat (ef_length f)));
    ("scalar"%string, Text (scalar_name (ef_scalar f)));
    ("role"%string, Text (role_name (ef_role f)));
    ("zero_init"%string, Boolean (ef_zero_init f));
    ("upload"%string, encode_rect (ef_upload f));
    ("download"%string, encode_rect (ef_download f))
  ].

Definition export_abi (g : nat * nat) (fs : list external_field) : string :=
  json (Object "JobABI"%string [
    ("width"%string, Number (Z.of_nat (fst g)));
    ("height"%string, Number (Z.of_nat (snd g)));
    ("fields"%string, Sequence (map encode_external_field fs))
  ]).

(** ** Module interface for standalone Rocq job specifications *)

Module Type JOB_SPEC.
  Parameter grid : nat * nat.
  Parameter abi : list external_field.
  Parameter valid : kernel -> list pe -> Prop.
End JOB_SPEC.

(** Functor instantiated by the compiler to typecheck a user spec module
    against [JOB_SPEC] and extract its machine-readable ABI JSON. *)
Module ExportABI (S : JOB_SPEC).
  Definition abi_json : string := export_abi S.grid S.abi.
End ExportABI.

(** ** Shared real-number semantics and grid/ABI proof helpers *)

Definition real_binary (op : binary) : R -> R -> R :=
  match op with
  | Plus => Rplus | Minus => Rminus | Times => Rmult | Divide => Rdiv
  | _ => fun _ _ => 0%R
  end.

Definition real_bits (bits : Z) : R :=
  if Z.eqb bits 0 then 0%R else
  match ReferenceArithmetic.decode F32 bits with
  | ReferenceArithmetic.Finite s m e =>
      (IZR (ReferenceArithmetic.signed_mantissa s m) * powerRZ 2 e)%R
  | _ => 0%R
  end.

Definition literal_bits (l : literal) : Z :=
  match l with FloatBits n => n | _ => 0%Z end.

#[local] Instance real_ops : data_ops R :=
  DataOps R real_binary (fun _ l => real_bits (literal_bits l))
    (fun a b c => (a + b * c)%R) Ropp.

Definition scalar_eqb (a b : scalar) : bool :=
  String.eqb (scalar_name a) (scalar_name b).

Definition grid_pes (g : nat * nat) : list pe :=
  flat_map (fun y => map (fun x => (Z.of_nat x, Z.of_nat y)) (seq 0 (fst g))) (seq 0 (snd g)).

#[local] Instance unit_ops : data_ops unit :=
  DataOps unit (fun _ _ _ => tt) (fun _ _ => tt) (fun _ _ _ => tt) (fun _ => tt).

Definition places (k : kernel) :=
  flat_map (fun b => match b with Place _ g fs => [(g, fs)] | _ => [] end) (blocks k).

Definition placed_at (k : kernel) (p : pe) : list field :=
  flat_map (fun gf => if @in_grid unit _ (fst gf) p then snd gf else []) (places k).

Definition zlit (x : expression) : option Z :=
  match x with Constant t (Integer z) => if is_float t then None else Some z | _ => None end.

Definition cells_of (s : scalar) (f : field) : option nat :=
  match field_type f with
  | Scalar s' => if scalar_eqb s s' then Some 1 else None
  | Array (Scalar s') [n] => if scalar_eqb s s' then option_map Z.to_nat (zlit n) else None
  | _ => None
  end.

Definition field_len_at (s : scalar) (k : kernel) (p : pe) (f : identifier) : option nat :=
  match SpadaDeadlock.find_field (placed_at k p) f with
  | Some fl => cells_of s fl
  | None => None
  end.

Definition field_shape_on (pes : list pe) (k : kernel) (f : string) (s : scalar) (n : nat) : bool :=
  forallb (fun p => match SpadaDeadlock.find_field (placed_at k p) (named f) with
    | Some fl => external fl && match cells_of s fl with Some m => Nat.eqb m n | None => false end
    | None => false end) pes.

Definition abi_shape (g : nat * nat) (fs : list external_field) (k : kernel) : bool :=
  let pes := grid_pes g in
  forallb (fun ef => field_shape_on pes k (ef_name ef) (ef_scalar ef) (ef_length ef)) fs.

Definition deadlock_free (k : kernel) : Prop :=
  exists s0, SpadaDeadlock.init_state k = Some s0 /\
    forall s, SpadaDeadlock.rstar s0 s ->
      SpadaDeadlock.final s \/ exists s', SpadaDeadlock.rstep s s'.

Lemma deadlock_intro k : SpadaDeadlock.kernel_check k = true -> deadlock_free k.
Proof.
  intros C. destruct (SpadaDeadlock.init_state k) as [s0|] eqn:I.
  - exists s0. split; [exact I|exact (SpadaDeadlock.kernel_check_sound _ _ I C)].
  - unfold SpadaDeadlock.kernel_check in C. rewrite I in C. discriminate.
Qed.

End JobSpec.
