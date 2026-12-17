From Stdlib Require Import Reals ZArith List String Bool Arith Lia DecimalString.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock.
From SpatialCSL Require Import Matmul.
Import ListNotations Spada Matmul.
Open Scope list_scope.

(** * Offline sufficient condition for reference kernels

    Compare the symbolic outputs to the dot product, expanding FMA over
    the reals and allowing commuted operands. A mismatch is inconclusive:
    in particular, a different addition tree may be mathematically valid.
    This library is not loaded or staged in the agent proof environment. *)

Module MatmulChecker.

#[local] Existing Instance Matmul.sym_ops.
#[local] Existing Instance Matmul.real_ops.

Definition pe_eqb (p q : pe) := if pe_dec p q then true else false.
Definition in_pes p := existsb (pe_eqb p) pes.
Definition sym_list_eqb (a b : list sym) := if list_eq_dec sym_dec a b then true else false.

Inductive verdict :=
 | Accepted
 | Shape (reason : string)
 | Race
 | Extraction
 | Deadlock
 | Schedule (step : nat)
 | Stuck (step : nat) (p : pe)
 | Incomplete (p : pe) (ran tasks : nat)
 | Undrained (c : chan)
 | Mismatch (p : pe) (cell : nat).

Fixpoint stuck_at k (order : list pe) n ms pc (sto : chan -> list sym) : nat * pe :=
  match order with
  | [] => (n, (0, 0)%Z)
  | p :: rest => match run_next k p ms pc sto with
                 | Some (ms', pc', sto') => stuck_at k rest (S n) ms' pc' sto'
                 | None => (n, p)
                 end
  end.
Fixpoint first_outside (order : list pe) n : option nat :=
  match order with
  | [] => None
  | p :: r => if in_pes p then first_outside r (S n) else Some n
  end.
Fixpoint first_diff (a b : list sym) n : nat :=
  match a, b with
  | x :: a, y :: b => if sym_dec x y then first_diff a b (S n) else n
  | _, _ => n
  end.
Definition find_some {A B} (f : A -> option B) (l : list A) : option B :=
  fold_right (fun x r => match f x with Some y => Some y | None => r end) None l.

Definition diagnose (mt kt nt : nat) (k : kernel) (sched : list pe) : verdict :=
  if negb (match arguments k with [] => true | _ => false end) then Shape "kernel arguments are not supported"
  else if negb (forallb (@top_ok sym _) (blocks k)) then
    Shape "blocks: top level must be place, dataflow or phase; phases hold place, dataflow and compute blocks over literal ranges within the 2x2 grid"
  else if negb (field_shape k "a" (mt * kt) && field_shape k "b" (kt * nt) && field_shape k "c" (mt * nt)) then
    Shape "fields a, b, c must be extern f32 arrays of the tile sizes on every PE"
  else match first_outside sched 0 with Some n => Schedule n | None =>
  if negb (forallb (fun p => match sym_tasks k p with
           | Some ts => forallb (task_ok (channels k)) ts | None => false end) pes) then
    Shape "every send must name a declared stream, and every PE needs at most one compute block per phase"
  else if negb (race_free k) then Race
  else match SpadaDeadlock.init_state k with None => Extraction | Some s0 =>
  if negb (SpadaDeadlock.check s0) then Deadlock
  else match run_sym mt kt nt k sched with
  | None => let '(n, p) := stuck_at k sched 0 (sym_initial mt kt nt k) (fun _ => 0) (fun _ => []) in Stuck n p
  | Some (ms, pc, sto) =>
      match find_some (fun p => match sym_tasks k p with
              | Some ts => if Nat.eqb (pc p) (List.length ts) then None else Some (p, pc p, List.length ts)
              | None => Some (p, pc p, 0) end) pes with
      | Some (p, r, t) => Incomplete p r t
      | None =>
      match find_some (fun d => match sto d with [] => None | _ => Some d end) (channels k) with
      | Some d => Undrained d
      | None =>
      match find_some (fun p =>
              let got := map norm (ms p sym_c) in let want := map norm (sym_expected mt kt nt p) in
              if sym_list_eqb got want then None else Some (p, first_diff got want 0)) pes with
      | Some (p, cell) => Mismatch p cell
      | None => Accepted
      end end end
  end end end.

Definition check mt kt nt k sched : bool :=
  match diagnose mt kt nt k sched with Accepted => true | _ => false end.

Definition zstring (z : Z) : string := NilZero.string_of_int (Z.to_int z).
Definition nstring (n : nat) : string := zstring (Z.of_nat n).
Definition pe_string (p : pe) : string := "(" ++ zstring (fst p) ++ "," ++ zstring (snd p) ++ ")".
Definition report (v : verdict) : string :=
  match v with
  | Accepted => "accepted"
  | Shape r => "shape: " ++ r
  | Race => "race"
  | Extraction => "extraction"
  | Deadlock => "deadlock"
  | Schedule n => "schedule: step " ++ nstring n ++ " names a PE outside 2x2"
  | Stuck n p => "stuck: step " ++ nstring n ++ " pe " ++ pe_string p
  | Incomplete p r t => "incomplete: pe " ++ pe_string p ++ " ran " ++ nstring r ++ " of " ++ nstring t ++ " tasks"
  | Undrained (Edge n s p) => "undrained: phase " ++ nstring n ++ " stream " ++ name s ++ " sender " ++ pe_string p
  | Undrained (Arg s _) => "undrained: host stream " ++ name s
  | Mismatch p n => "mismatch: pe " ++ pe_string p ++ " cell " ++ nstring n
  end.

(** ** Soundness *)
Lemma find_some_none {A B} (f : A -> option B) l : find_some f l = None -> forall x, In x l -> f x = None.
Proof.
  induction l as [|a l IH]; intros F x X; [destruct X|]. cbn [find_some fold_right] in F.
  destruct (f a) eqn:Fa; [discriminate|]. destruct X as [<-|X]; [exact Fa|exact (IH F x X)].
Qed.
Lemma first_outside_none order n : first_outside order n = None -> forall p, In p order -> In p pes.
Proof.
  revert n; induction order as [|q order IH]; intros n F p P; [destruct P|]. cbn [first_outside] in F.
  destruct (in_pes q) eqn:Q; [|discriminate]. destruct P as [<-|P]; [|exact (IH _ F p P)].
  apply existsb_exists in Q as (x & X & E). unfold pe_eqb in E. destruct (pe_dec q x); [subst; exact X|discriminate].
Qed.

Theorem check_sound mt kt nt k sched : check mt kt nt k sched = true -> valid mt kt nt k sched.
Proof.
  unfold check, diagnose.
  destruct (arguments k); [|discriminate]. cbn [negb].
  destruct (forallb (@top_ok sym _) (blocks k)) eqn:Top; [|discriminate]. cbn [negb].
  destruct (field_shape k "a" (mt * kt) && field_shape k "b" (kt * nt) && field_shape k "c" (mt * nt)) eqn:FShape;
    [|discriminate]. cbn [negb].
  destruct (first_outside sched 0) eqn:Out; [discriminate|].
  destruct (forallb _ pes) eqn:Sends; [|discriminate]. cbn [negb].
  destruct (race_free k) eqn:Race; [|discriminate]. cbn [negb].
  destruct (SpadaDeadlock.init_state k) as [s0|] eqn:Init; [|discriminate].
  destruct (SpadaDeadlock.check s0) eqn:Dl; [|discriminate]. cbn [negb].
  destruct (run_sym mt kt nt k sched) as [[[ms pc] sto]|] eqn:Run;
    [|destruct (stuck_at _ _ _ _ _ _) as [n p]; discriminate].
  lazymatch goal with |- match (match ?x with _ => _ end) with _ => _ end = true -> _ =>
    destruct x as [[[p r] t]|] eqn:Done; [discriminate|] end.
  lazymatch goal with |- match (match ?x with _ => _ end) with _ => _ end = true -> _ =>
    destruct x as [d|] eqn:Drain; [discriminate|] end.
  lazymatch goal with |- match (match ?x with _ => _ end) with _ => _ end = true -> _ =>
    destruct x as [[p cell]|] eqn:Out2; [discriminate|] end.
  intros _.
  pose proof (find_some_none _ _ Done) as Done'. pose proof (find_some_none _ _ Drain) as Drain'.
  pose proof (find_some_none _ _ Out2) as Out2'. clear Done Drain Out2.
  pose proof (first_outside_none _ _ Out) as InPes.
  assert (TopF : forallb (@top_ok R real_ops) (blocks k) = true).
  { rewrite <- Top. apply forallb_ext'; intros b.
    exact (top_ok_hom (interp (fun _ _ => 0%R) (fun _ _ => 0%R) (fun _ _ _ => 0%R))
             (fun _ _ _ => eq_refl) (fun _ _ => eq_refl) (fun _ _ _ => eq_refl) (fun _ => eq_refl) b). }
  apply andb_true_iff in FShape as [FShapeAB FShapeC].
  apply andb_true_iff in FShapeAB as [FShapeA FShapeB].
  refine (conj FShapeA (conj FShapeB (conj FShapeC _))).
  split; [|split; [|split]].
  - intros A B S.
    pose proof (run_phased_hom (interp A B S) (fun _ _ _ => eq_refl) (fun _ _ => eq_refl)
      (fun _ _ _ => eq_refl) (fun _ => eq_refl) k sched (sym_initial mt kt nt k) (fun _ => 0) (fun _ => [])
      (initial mt kt nt k A B S) (fun _ => 0) (fun _ => [])) as R.
    unfold run_sym in Run. rewrite Run in R.
    destruct (@run_phased _ real_ops k sched (initial mt kt nt k A B S) (fun _ => 0) (fun _ => []))
      as [[[ms' pc'] sto']|] eqn:Run'; [|exfalso; apply R; split; [apply initial_rel|split; reflexivity]].
    specialize (R (conj (initial_rel mt kt nt A B S k) (conj (fun _ => eq_refl) (fun _ => eq_refl)))).
    destruct R as (Rm & Rp & Rs).
    exists ms', pc', sto'. split; [reflexivity|]. split; [|split].
    + intros p. destruct (in_dec pe_dec p pes) as [P|P].
      * pose proof (Done' p P) as D. unfold sym_tasks in D.
        pose proof (pe_program_hom (interp A B S) (fun _ _ _ => eq_refl) (fun _ _ => eq_refl)
          (fun _ _ _ => eq_refl) (fun _ => eq_refl) k p) as T.
        destruct (@pe_program sym _ k p) as [ts|]; [|discriminate].
        destruct (@pe_program _ real_ops k p) as [ts'|]; [|contradiction].
        exists ts'. split; [reflexivity|]. rewrite Rp, <- (Forall2_length T).
        destruct (Nat.eqb (pc p) (List.length ts)) eqn:E; [|discriminate]. apply Nat.eqb_eq, E.
      * exists []. split; [apply tasks_outside; assumption|].
        exact (run_phased_pc_outside k sched p _ _ _ _ _ _ (fun H => P (InPes p H)) Run').
    + intros d. rewrite Rs.
      assert (I : invs (channels k) sto).
      { apply (run_phased_frame (channels k) k sched) with (2 := fun _ _ => eq_refl) (3 := Run).
        intros p P. apply InPes in P. rewrite forallb_forall in Sends. specialize (Sends p P).
        unfold sym_tasks in Sends. destruct (@pe_program sym _ k p) as [ts|]; [|discriminate].
        exists ts; split; [reflexivity|exact Sends]. }
      destruct (in_dec chan_dec d (channels k)) as [D|D]; [|rewrite (I d D); reflexivity].
      specialize (Drain' d D). cbv beta in Drain'. destruct (sto d); [reflexivity|discriminate].
    + intros p P. rewrite Rm. specialize (Out2' p P). cbv beta zeta in Out2'.
      unfold sym_list_eqb in Out2'. destruct (list_eq_dec sym_dec _ _) as [E|]; [|discriminate].
      rewrite <- (expected_rel mt kt nt A B S p).
      transitivity (map (interp A B S) (map norm (ms p sym_c))).
      * rewrite map_map; apply map_ext; intros; symmetry; apply interp_norm.
      * rewrite E, map_map; apply map_ext; intros; apply interp_norm.
  - intros p P. apply tasks_outside; assumption.
  - exact Race.
  - exists s0. split; [exact Init|]. exact (SpadaDeadlock.check_deadlock_free _ Dl).
Qed.

Ltac certify := apply check_sound; vm_compute; reflexivity.

(** Separate IEEE regression diagnostics, not evidence about real equality. *)
Import SpatialSemantics.
Definition lift2 (f : atom -> atom -> option atom) (x y : option atom) :=
  match x, y with Some a, Some b => f a b | _, _ => None end.
Definition lift3 (f : atom -> atom -> atom -> option atom) (x y z : option atom) :=
  match x, y, z with Some a, Some b, Some c => f a b c | _, _, _ => None end.
Definition f32_ops : data_ops (option atom) :=
  DataOps (option atom) (fun op => lift2 (ReferenceArithmetic.binary_reference op))
    ReferenceArithmetic.literal_reference (lift3 ReferenceArithmetic.fma_reference)
    (fun x => match x with
              | Some a => ReferenceArithmetic.unary_reference Negative a
              | None => None
              end).
Definition bits_atom (l : list Z) (n : nat) := Some (Atom F32 (nth n l 0%Z)).
Definition execute (mt kt nt : nat) (k : kernel) (sched : list pe) (a b : list Z) (fill : Z)
  : option (list Z) :=
  let A i k := bits_atom a (i * (2 * kt) + k) in
  let B k j := bits_atom b (k * (2 * nt) + j) in
  let S (_ : pe) (_ : identifier) (_ : nat) := Some (Atom F32 fill) in
  match @run_phased _ f32_ops k sched (init_memory (Some (Atom F32 0)) mt kt nt k A B S)
          (fun _ => 0) (fun _ => []) with
  | None => None
  | Some (ms, pc, _) =>
      if forallb (fun p => match @pe_program _ f32_ops k p with
                           | Some ts => Nat.eqb (pc p) (List.length ts) | None => false end) pes
      then SpadaDeadlock.opt_all (flat_map (fun i => map (fun j =>
             let p := (Z.of_nat (j / nt), Z.of_nat (i / mt)) in
             match nth_error (ms p sym_c) (i mod mt + (j mod nt) * mt) with
             | Some (Some v) => Some (SpatialSemantics.atom_bits v)
             | _ => None
             end) (seq 0 (2 * nt))) (seq 0 (2 * mt)))
      else None
  end.

End MatmulChecker.
