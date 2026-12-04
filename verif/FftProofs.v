From Stdlib Require Import ZArith String List Bool Arith Lia Ring.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaRouting SpadaDeployment Fft.
Import ListNotations Spada SpatialSemantics ReferenceArithmetic Routing Deployment Fft.
Open Scope nat_scope.
Open Scope list_scope.

(** Every theorem in this file is about the exact [Spada.kernel] values that
    Fft.v exports to JSON (the 1D N = 4, N = 8 and 2D 4x4 Baseline and Fused
    kernels), run by the machine of §1. The machine executes kernels the way
    SpadaSemantics.v and SpaDA's lowering do on every construct the FFT
    kernels use. It is still a separate model. No proof links it to
    SpadaSemantics.v, and CSL lowering stays trusted. *)

(** ========================================================================= *)
(** 1. Execution model of emitted kernels                                     *)
(** ========================================================================= *)

(** Closes [a = b] by normalizing both sides with the VM so the proof term
    is [eq_refl nf]. That keeps [rocq check] (which runs without the bytecode
    compiler by default) free of head-constant backtracking on [run_view]. *)
Ltac vm_refl := vm_compute; reflexivity.

(** Arithmetic is a parameter, so equivalence results hold for exact IEEE-754
    binary32 (fused or split FMA), for any other model, and for ring algebra.

    - Each PE of the Place grid runs one sequential program, made of its
      statements of every phase in phase order, with no barrier between
      phases. This is SpaDA's phase inlining, and the per-PE task of
      SpadaElaboration.v.
    - Each edge of a declared stream (phase, stream, sender, receiver) is a
      FIFO channel. Send moves its array one element per step. An element
      waits while the channel holds [cap c] elements or while the stream's
      declared extent is used up. Receive takes one element per step and
      waits on an empty channel. An assignment is one step.
    - Any enabled step of any PE may run next.

    Send reads each element when it moves it, and Receive writes each element
    when it takes it. SpadaSemantics.v instead reads the whole array when the
    Send starts and writes the whole array when the Receive ends. The PE is
    blocked for the whole transfer, so both give the same memories. Stream
    release and end of stream are not modelled. The FFT kernels use each
    stream once per phase and never test for end of stream. *)
Section Machine.
Context {V : Type}.
Variables vadd vsub vmul : V -> V -> V.
Variable vfma : V -> V -> V -> V.
Variable vneg : V -> V.

Definition store := identifier -> nat -> V.
Definition fabric := nat -> nat -> store.

Definition nat_literal (e : expression) : option nat :=
  match e with
  | Constant I32 (Integer z) => if Z.leb 0 z then Some (Z.to_nat z) else None
  | _ => None
  end.

Definition address (e : expression) : option (identifier * nat) :=
  match e with
  | Slice id [i] => option_map (fun n => (id, n)) (nat_literal i)
  | _ => None
  end.

Fixpoint eval_expr (m : store) (e : expression) : option V :=
  match e with
  | Binary a Plus b  => obind (eval_expr m a) (fun x => obind (eval_expr m b) (fun y => Some (vadd x y)))
  | Binary a Minus b => obind (eval_expr m a) (fun x => obind (eval_expr m b) (fun y => Some (vsub x y)))
  | Binary a Times b => obind (eval_expr m a) (fun x => obind (eval_expr m b) (fun y => Some (vmul x y)))
  | Unary Negative a => option_map vneg (eval_expr m a)
  | FusedMultiplyAdd a b c =>
      obind (eval_expr m a) (fun x =>
      obind (eval_expr m b) (fun y =>
      obind (eval_expr m c) (fun z => Some (vfma x y z))))
  | Slice _ _ => option_map (fun p => m (fst p) (snd p)) (address e)
  | _ => None
  end.

Definition write (m : store) (p : identifier * nat) (v : V) : store :=
  fun id n => if (Nat.eqb n (snd p) && id_eqb id (fst p))%bool then v else m id n.

(** --- Machine ------------------------------------------------------------ *)

(** A channel is one edge of one declared stream: (phase, position of the
    stream among the phase's declarations, sending PE, receiving PE). PEs are
    numbered by their position in the Place grid. *)
Definition chan := (nat * nat * nat * nat)%type.
Definition chan_src (c : chan) : nat := snd (fst c).
Definition chan_dst (c : chan) : nat := snd c.

Definition chan_eqb (a b : chan) : bool :=
  let '(a1, a2, a3, a4) := a in
  let '(b1, b2, b3, b4) := b in
  (Nat.eqb a1 b1 && Nat.eqb a2 b2 && Nat.eqb a3 b3 && Nat.eqb a4 b4)%bool.

Inductive op :=
  | OAssign (dst : identifier * nat) (src : expression)
  | OPut (c : chan) (src : identifier * nat)
  | OTake (c : chan) (dst : identifier * nat).

Definition op_chan (o : op) : option chan :=
  match o with
  | OAssign _ _ => None
  | OPut c _ | OTake c _ => Some c
  end.

(** Channel state: declared extent (None if unbounded), elements sent, queue. *)
Definition link := (option nat * nat * list V)%type.
Definition links := list (chan * link).
Definition pe_state := (list op * store)%type.
Definition machine := (list pe_state * links)%type.

Fixpoint lookup (c : chan) (ls : links) : option link :=
  match ls with
  | [] => None
  | e :: rest => if chan_eqb c (fst e) then Some (snd e) else lookup c rest
  end.

Fixpoint update (c : chan) (l : link) (ls : links) : links :=
  match ls with
  | [] => []
  | e :: rest => (if chan_eqb c (fst e) then (fst e, l) else e) :: update c l rest
  end.

Fixpoint replace (i : nat) (x : pe_state) (pes : list pe_state) : list pe_state :=
  match pes, i with
  | [], _ => []
  | _ :: rest, 0 => x :: rest
  | y :: rest, S i' => y :: replace i' x rest
  end.

Definition below (extent : option nat) (sent : nat) : bool :=
  match extent with None => true | Some b => Nat.ltb sent b end.

Definition fire_local (o : op) (m : store) : option store :=
  match o with
  | OAssign a e => option_map (write m a) (eval_expr m e)
  | _ => None
  end.

(** Only a channel's sender may put and only its receiver may take, so every
    channel has one writer and one reader. *)
Definition fire_link (cap : chan -> nat) (i : nat) (o : op) (m : store) (l : link)
    : option (store * link) :=
  let '(ext, sent, q) := l in
  match o with
  | OPut c a =>
      if (Nat.eqb (chan_src c) i && below ext sent && Nat.ltb (length q) (cap c))%bool
      then Some (m, (ext, S sent, q ++ [m (fst a) (snd a)]))
      else None
  | OTake c a =>
      match q with
      | v :: q' => if Nat.eqb (chan_dst c) i then Some (write m a v, (ext, sent, q')) else None
      | [] => None
      end
  | OAssign _ _ => None
  end.

Definition fire (cap : chan -> nat) (i : nat) (o : op) (m : store) (ls : links)
    : option (store * links) :=
  match op_chan o with
  | None => option_map (fun m' => (m', ls)) (fire_local o m)
  | Some c =>
      match lookup c ls with
      | Some l => option_map (fun r => (fst r, update c (snd r) ls)) (fire_link cap i o m l)
      | None => None
      end
  end.

(** One step of PE [i], if its next operation is enabled. *)
Definition mstep (cap : chan -> nat) (s : machine) (i : nat) : option machine :=
  match nth_error (fst s) i with
  | Some (o :: rest, m) =>
      option_map (fun r => (replace i (rest, fst r) (fst s), snd r)) (fire cap i o m (snd s))
  | _ => None
  end.

Inductive nsteps (cap : chan -> nat) : nat -> machine -> machine -> Prop :=
  | nsteps_refl : forall s, nsteps cap 0 s s
  | nsteps_step : forall n s i s' t,
      mstep cap s i = Some s' -> nsteps cap n s' t -> nsteps cap (S n) s t.

Definition terminal (cap : chan -> nat) (s : machine) : Prop := forall i, mstep cap s i = None.

(** --- All schedules agree ------------------------------------------------ *)

(** Steps of different PEs commute: each PE owns its memory, and a channel
    shared by two PEs is put to by one and taken from by the other. *)
Lemma chan_eqb_refl : forall c, chan_eqb c c = true.
Proof. intros [[[a b] c] d]; cbn; rewrite !Nat.eqb_refl; reflexivity. Qed.

Lemma chan_eqb_true : forall a b, chan_eqb a b = true -> a = b.
Proof.
  intros [[[a1 a2] a3] a4] [[[b1 b2] b3] b4] H; cbn in H.
  apply andb_prop in H as [H H4]; apply andb_prop in H as [H H3];
    apply andb_prop in H as [H1 H2].
  apply Nat.eqb_eq in H1, H2, H3, H4; subst; reflexivity.
Qed.

Lemma chan_eqb_false : forall a b, a <> b -> chan_eqb a b = false.
Proof.
  intros a b H; destruct (chan_eqb a b) eqn:E; [|reflexivity].
  apply chan_eqb_true in E; contradiction.
Qed.

Lemma lookup_update_same : forall ls c l l',
  lookup c ls = Some l' -> lookup c (update c l ls) = Some l.
Proof.
  induction ls as [|[c' x] rest IH]; intros c l l' H; [discriminate|].
  cbn [lookup update fst snd] in *.
  destruct (chan_eqb c c') eqn:E; cbn [lookup fst snd]; rewrite E;
    [reflexivity | exact (IH c l l' H)].
Qed.

Lemma lookup_update_other : forall ls c d l,
  c <> d -> lookup d (update c l ls) = lookup d ls.
Proof.
  induction ls as [|[c' x] rest IH]; intros c d l H; [reflexivity|].
  cbn [lookup update fst snd].
  destruct (chan_eqb c c') eqn:E; cbn [fst snd].
  - apply chan_eqb_true in E; subst c'.
    rewrite (chan_eqb_false d c) by (intro; subst; contradiction).
    apply IH; exact H.
  - destruct (chan_eqb d c'); [reflexivity | apply IH; exact H].
Qed.

Lemma update_update : forall ls c l l', update c l (update c l' ls) = update c l ls.
Proof.
  induction ls as [|[c' x] rest IH]; intros c l l'; [reflexivity|].
  cbn [update fst]; rewrite IH.
  destruct (chan_eqb c c') eqn:E; cbn [fst]; rewrite ?E; reflexivity.
Qed.

Lemma update_comm : forall ls c d l l', c <> d ->
  update c l (update d l' ls) = update d l' (update c l ls).
Proof.
  induction ls as [|[c' x] rest IH]; intros c d l l' H; [reflexivity|].
  cbn [update fst]; rewrite IH by exact H; f_equal.
  destruct (chan_eqb d c') eqn:Ed, (chan_eqb c c') eqn:Ec; cbn [fst]; rewrite ?Ed, ?Ec;
    try reflexivity.
  apply chan_eqb_true in Ed; apply chan_eqb_true in Ec; subst; contradiction.
Qed.

Lemma nth_replace_other : forall pes i j x,
  i <> j -> nth_error (replace i x pes) j = nth_error pes j.
Proof.
  induction pes as [|y pes IH]; intros [|i] [|j] x H; cbn; try reflexivity.
  - contradiction.
  - apply IH; intro E; apply H; rewrite E; reflexivity.
Qed.

Lemma replace_comm : forall pes i j x y, i <> j ->
  replace i x (replace j y pes) = replace j y (replace i x pes).
Proof.
  induction pes as [|z pes IH]; intros [|i] [|j] x y H; cbn; try reflexivity.
  - contradiction.
  - f_equal; apply IH; intro E; apply H; rewrite E; reflexivity.
Qed.

Lemma fire_link_comm : forall cap p q op_p op_q c m_p m_q l m_p' l_p m_q' l_q,
  p <> q -> op_chan op_p = Some c -> op_chan op_q = Some c ->
  fire_link cap p op_p m_p l = Some (m_p', l_p) ->
  fire_link cap q op_q m_q l = Some (m_q', l_q) ->
  exists l', fire_link cap q op_q m_q l_p = Some (m_q', l') /\
             fire_link cap p op_p m_p l_q = Some (m_p', l').
Proof.
  intros cap p q op_p op_q c m_p m_q [[ext sent] qu] m_p' l_p m_q' l_q Hpq Cp Cq Fp Fq.
  destruct op_p as [a e|c1 a|c1 a]; destruct op_q as [b e'|c2 b|c2 b];
    cbn [op_chan] in Cp, Cq; try discriminate;
    injection Cp as Cp; injection Cq as Cq; subst c1 c2; cbn [fire_link] in Fp, Fq.
  - (* two puts: both PEs would be the sender *)
    destruct (Nat.eqb (chan_src c) p) eqn:E1; [|discriminate].
    destruct (Nat.eqb (chan_src c) q) eqn:E2; [|discriminate].
    apply Nat.eqb_eq in E1, E2; congruence.
  - (* p puts, q takes *)
    destruct (Nat.eqb (chan_src c) p && below ext sent && Nat.ltb (length qu) (cap c))%bool
      eqn:Hp; [|discriminate].
    injection Fp as <- <-.
    destruct qu as [|v qu']; [discriminate|].
    destruct (Nat.eqb (chan_dst c) q) eqn:Hq; [|discriminate].
    injection Fq as <- <-.
    apply andb_prop in Hp as [Hp Hcap]; apply andb_prop in Hp as [Hsrc Hext].
    apply Nat.ltb_lt in Hcap; cbn [length] in Hcap.
    exists (ext, S sent, qu' ++ [m_p (fst a) (snd a)]); split.
    + cbn [fire_link app]; rewrite Hq; reflexivity.
    + cbn [fire_link]; rewrite Hsrc, Hext.
      replace (Nat.ltb (length qu') (cap c)) with true by (symmetry; apply Nat.ltb_lt; lia).
      reflexivity.
  - (* p takes, q puts *)
    destruct (Nat.eqb (chan_src c) q && below ext sent && Nat.ltb (length qu) (cap c))%bool
      eqn:Hq; [|discriminate].
    injection Fq as <- <-.
    destruct qu as [|v qu']; [discriminate|].
    destruct (Nat.eqb (chan_dst c) p) eqn:Hp; [|discriminate].
    injection Fp as <- <-.
    apply andb_prop in Hq as [Hq Hcap]; apply andb_prop in Hq as [Hsrc Hext].
    apply Nat.ltb_lt in Hcap; cbn [length] in Hcap.
    exists (ext, S sent, qu' ++ [m_q (fst b) (snd b)]); split.
    + cbn [fire_link]; rewrite Hsrc, Hext.
      replace (Nat.ltb (length qu') (cap c)) with true by (symmetry; apply Nat.ltb_lt; lia).
      reflexivity.
    + cbn [fire_link app]; rewrite Hp; reflexivity.
  - (* two takes: both PEs would be the receiver *)
    destruct qu as [|v qu']; [discriminate|].
    destruct (Nat.eqb (chan_dst c) p) eqn:E1; [|discriminate].
    destruct (Nat.eqb (chan_dst c) q) eqn:E2; [|discriminate].
    apply Nat.eqb_eq in E1, E2; congruence.
Qed.

Lemma fire_comm : forall cap p q o_p o_q m_p m_q ls m_p' ls_p m_q' ls_q,
  p <> q ->
  fire cap p o_p m_p ls = Some (m_p', ls_p) ->
  fire cap q o_q m_q ls = Some (m_q', ls_q) ->
  exists ls', fire cap q o_q m_q ls_p = Some (m_q', ls') /\
              fire cap p o_p m_p ls_q = Some (m_p', ls').
Proof.
  intros cap p q o_p o_q m_p m_q ls m_p' ls_p m_q' ls_q Hpq Fp Fq.
  unfold fire in *.
  destruct (op_chan o_p) as [c|] eqn:Cp; destruct (op_chan o_q) as [d|] eqn:Cq.
  - destruct (lookup c ls) as [lc|] eqn:Lc; [|discriminate].
    destruct (fire_link cap p o_p m_p lc) as [[mp lp]|] eqn:FLp; [|discriminate].
    cbn [option_map fst snd] in Fp; injection Fp as <- <-.
    destruct (lookup d ls) as [ld|] eqn:Ld; [|discriminate].
    destruct (fire_link cap q o_q m_q ld) as [[mq lq]|] eqn:FLq; [|discriminate].
    cbn [option_map fst snd] in Fq; injection Fq as <- <-.
    destruct (chan_eqb c d) eqn:Ecd.
    + apply chan_eqb_true in Ecd; subst d.
      rewrite Lc in Ld; injection Ld as <-.
      destruct (fire_link_comm cap p q o_p o_q c m_p m_q lc mp lp mq lq Hpq Cp Cq FLp FLq)
        as [l' [H1 H2]].
      exists (update c l' ls); split.
      * rewrite (lookup_update_same ls c lp lc Lc), H1; cbn [option_map fst snd].
        rewrite update_update; reflexivity.
      * rewrite (lookup_update_same ls c lq lc Lc), H2; cbn [option_map fst snd].
        rewrite update_update; reflexivity.
    + assert (Hcd : c <> d) by (intro E; subst; rewrite chan_eqb_refl in Ecd; discriminate).
      exists (update d lq (update c lp ls)); split.
      * rewrite (lookup_update_other ls c d lp Hcd), Ld, FLq; reflexivity.
      * rewrite (lookup_update_other ls d c lq (not_eq_sym Hcd)), Lc, FLp.
        cbn [option_map fst snd]; rewrite update_comm by exact Hcd; reflexivity.
  - destruct (lookup c ls) as [lc|] eqn:Lc; [|discriminate].
    destruct (fire_link cap p o_p m_p lc) as [[mp lp]|] eqn:FLp; [|discriminate].
    cbn [option_map fst snd] in Fp; injection Fp as <- <-.
    destruct (fire_local o_q m_q) as [mq|] eqn:FLq; [|discriminate].
    cbn [option_map fst snd] in Fq; injection Fq as <- <-.
    exists (update c lp ls); split; [reflexivity|].
    rewrite Lc, FLp; reflexivity.
  - destruct (fire_local o_p m_p) as [mp|] eqn:FLp; [|discriminate].
    cbn [option_map fst snd] in Fp; injection Fp as <- <-.
    destruct (lookup d ls) as [ld|] eqn:Ld; [|discriminate].
    destruct (fire_link cap q o_q m_q ld) as [[mq lq]|] eqn:FLq; [|discriminate].
    cbn [option_map fst snd] in Fq; injection Fq as <- <-.
    exists (update d lq ls); split; reflexivity.
  - destruct (fire_local o_p m_p) as [mp|] eqn:FLp; [|discriminate].
    cbn [option_map fst snd] in Fp; injection Fp as <- <-.
    destruct (fire_local o_q m_q) as [mq|] eqn:FLq; [|discriminate].
    cbn [option_map fst snd] in Fq; injection Fq as <- <-.
    exists ls; split; reflexivity.
Qed.

Lemma mstep_diamond : forall cap s p q a b, p <> q ->
  mstep cap s p = Some a -> mstep cap s q = Some b ->
  exists d, mstep cap a q = Some d /\ mstep cap b p = Some d.
Proof.
  intros cap [pes ls] p q a b Hpq Hp Hq; unfold mstep in Hp, Hq; cbn [fst snd] in Hp, Hq.
  destruct (nth_error pes p) as [[[|o_p r_p] m_p]|] eqn:Np; try discriminate.
  destruct (nth_error pes q) as [[[|o_q r_q] m_q]|] eqn:Nq; try discriminate.
  destruct (fire cap p o_p m_p ls) as [[mp lsp]|] eqn:Fp; [|discriminate].
  destruct (fire cap q o_q m_q ls) as [[mq lsq]|] eqn:Fq; [|discriminate].
  cbn [option_map fst snd] in Hp, Hq; injection Hp as <-; injection Hq as <-.
  destruct (fire_comm cap p q o_p o_q m_p m_q ls mp lsp mq lsq Hpq Fp Fq) as [ls' [H1 H2]].
  exists (replace q (r_q, mq) (replace p (r_p, mp) pes), ls'); split;
    unfold mstep; cbn [fst snd].
  - rewrite (nth_replace_other pes p q _ Hpq), Nq; cbv beta iota; rewrite H1; reflexivity.
  - rewrite (nth_replace_other pes q p _ (not_eq_sym Hpq)), Np; cbv beta iota; rewrite H2.
    cbn [option_map fst snd].
    rewrite replace_comm by exact Hpq; reflexivity.
Qed.

Lemma strip : forall cap n s t, nsteps cap n s t -> terminal cap t ->
  forall i s', mstep cap s i = Some s' -> exists n', n = S n' /\ nsteps cap n' s' t.
Proof.
  intros cap n s t H; induction H as [s|n s j a t Hj Hn IH]; intros Ht i s' Hi.
  - rewrite Ht in Hi; discriminate.
  - destruct (Nat.eq_dec i j) as [<-|Hij].
    + rewrite Hi in Hj; injection Hj as <-; exists n; split; [reflexivity | exact Hn].
    + destruct (mstep_diamond cap s i j s' a Hij Hi Hj) as [d [Hd1 Hd2]].
      destruct (IH Ht i d Hd2) as [n' [-> Hn']].
      exists (S n'); split; [reflexivity | exact (nsteps_step cap n' s' j d t Hd1 Hn')].
Qed.

(** If some execution of [n] steps ends in a terminal state [t], then every
    execution of [m] steps has [m <= n] and can only continue to [t], in
    exactly [n - m] more steps. *)
Lemma nsteps_confluent : forall cap m s u, nsteps cap m s u ->
  forall n t, nsteps cap n s t -> terminal cap t -> m <= n /\ nsteps cap (n - m) u t.
Proof.
  intros cap m s u H; induction H as [s|m s i s' u Hi Hm IH]; intros n t Hn Ht.
  - rewrite Nat.sub_0_r; split; [lia | exact Hn].
  - destruct (strip cap n s t Hn Ht i s' Hi) as [n' [-> Hn']].
    destruct (IH n' t Hn' Ht) as [Hle Hrest]; split; [lia | exact Hrest].
Qed.

Lemma nsteps_terminal : forall cap n t s, nsteps cap n t s -> terminal cap t -> t = s.
Proof.
  intros cap n t s H Ht; destruct H as [|n t i t' s Hi _]; [reflexivity|].
  rewrite Ht in Hi; discriminate.
Qed.

(** An execution with capacity-1 channels is an execution under any
    capacities of at least 1. *)
Definition one : chan -> nat := fun _ => 1.

Lemma fire_link_lift : forall cap i o m l r, (forall c, 1 <= cap c) ->
  fire_link one i o m l = Some r -> fire_link cap i o m l = Some r.
Proof.
  intros cap i o m [[ext sent] q] r Hcap H; destruct o as [a e|c a|c a];
    cbn [fire_link] in *; try exact H.
  destruct (Nat.ltb (length q) (one c)) eqn:E1.
  - assert (E2 : Nat.ltb (length q) (cap c) = true).
    { apply Nat.ltb_lt in E1; apply Nat.ltb_lt; specialize (Hcap c); unfold one in E1; lia. }
    rewrite E2; exact H.
  - rewrite andb_false_r in H; discriminate.
Qed.

Lemma mstep_lift : forall cap s i s', (forall c, 1 <= cap c) ->
  mstep one s i = Some s' -> mstep cap s i = Some s'.
Proof.
  intros cap [pes ls] i s' Hcap H; unfold mstep in *; cbn [fst snd] in *.
  destruct (nth_error pes i) as [[[|o rest] m]|]; try discriminate; cbv beta iota in H |- *.
  unfold fire in *; destruct (op_chan o) as [c|]; [|exact H].
  destruct (lookup c ls) as [l|]; [|discriminate].
  destruct (fire_link one i o m l) as [r|] eqn:F; [|discriminate].
  rewrite (fire_link_lift cap i o m l r Hcap F); exact H.
Qed.

Lemma nsteps_lift : forall cap n s t, (forall c, 1 <= cap c) ->
  nsteps one n s t -> nsteps cap n s t.
Proof.
  intros cap n s t Hcap H; induction H as [s|n s i s' t Hi Hn IH]; [constructor|].
  exact (nsteps_step cap n s i s' t (mstep_lift cap s i s' Hcap Hi) IH).
Qed.

Lemma nsteps_trans : forall cap n m s t u,
  nsteps cap n s t -> nsteps cap m t u -> nsteps cap (n + m) s u.
Proof.
  intros cap n m s t u H; induction H as [s|n s i s' t Hi Hn IH]; intros Hm; [exact Hm|].
  exact (nsteps_step cap (n + m) s i s' u Hi (IH Hm)).
Qed.

(** --- Round-robin execution ---------------------------------------------- *)

(** Run PE [i] until it blocks or finishes. *)
Fixpoint run_pe (cap : chan -> nat) (i fuel : nat) (st : pe_state) (ls : links)
    : pe_state * links :=
  match fuel with
  | 0 => (st, ls)
  | S fuel' =>
      match fst st with
      | [] => (st, ls)
      | o :: rest =>
          match fire cap i o (snd st) ls with
          | Some (m', ls') => run_pe cap i fuel' (rest, m') ls'
          | None => (st, ls)
          end
      end
  end.

Fixpoint sweep (cap : chan -> nat) (i : nat) (pes : list pe_state) (ls : links)
    : list pe_state * links :=
  match pes with
  | [] => ([], ls)
  | st :: rest =>
      let r := run_pe cap i (length (fst st)) st ls in
      let r' := sweep cap (S i) rest (snd r) in
      (fst r :: fst r', snd r')
  end.

Definition pending (pes : list pe_state) : nat :=
  fold_right (fun st n => length (fst st) + n) 0 pes.

(** Each sweep that makes progress consumes an operation, so fuel
    [pending + 1] reaches a sweep without progress. *)
Fixpoint rounds (cap : chan -> nat) (fuel : nat) (s : machine) : machine :=
  match fuel with
  | 0 => s
  | S fuel' =>
      let s' := sweep cap 0 (fst s) (snd s) in
      if Nat.eqb (pending (fst s')) (pending (fst s)) then s' else rounds cap fuel' s'
  end.

Lemma nth_error_middle : forall (pre post : list pe_state) x,
  nth_error (pre ++ x :: post) (length pre) = Some x.
Proof. induction pre as [|y pre IH]; intros post x; cbn; [reflexivity | apply IH]. Qed.

Lemma replace_middle : forall pre post x y,
  replace (length pre) y (pre ++ x :: post) = pre ++ y :: post.
Proof. induction pre as [|z pre IH]; intros post x y; cbn; [reflexivity | f_equal; apply IH]. Qed.

Lemma run_pe_sound : forall cap fuel pre post st ls,
  exists n, nsteps cap n (pre ++ st :: post, ls)
    (pre ++ fst (run_pe cap (length pre) fuel st ls) :: post,
     snd (run_pe cap (length pre) fuel st ls)).
Proof.
  intros cap fuel pre post; induction fuel as [|fuel IH]; intros [code m] ls;
    cbn [run_pe fst snd].
  - exists 0; constructor.
  - destruct code as [|o rest]; [exists 0; constructor|].
    destruct (fire cap (length pre) o m ls) as [[m' ls']|] eqn:F; [|exists 0; constructor].
    destruct (IH (rest, m') ls') as [n Hn]; exists (S n).
    apply (nsteps_step cap n _ (length pre) (pre ++ (rest, m') :: post, ls')); [|exact Hn].
    unfold mstep; cbn [fst snd]; rewrite nth_error_middle; cbv beta iota; rewrite F.
    cbn [option_map fst snd].
    rewrite replace_middle; reflexivity.
Qed.

Lemma sweep_sound : forall cap pes pre ls,
  exists n, nsteps cap n (pre ++ pes, ls)
    (pre ++ fst (sweep cap (length pre) pes ls), snd (sweep cap (length pre) pes ls)).
Proof.
  intros cap pes; induction pes as [|st rest IH]; intros pre ls; cbn [sweep fst snd].
  - exists 0; constructor.
  - set (r := run_pe cap (length pre) (length (fst st)) st ls).
    destruct (run_pe_sound cap (length (fst st)) pre rest st ls) as [n1 H1]; fold r in H1.
    destruct (IH (pre ++ [fst r]) (snd r)) as [n2 H2].
    rewrite length_app, Nat.add_1_r, <- !app_assoc in H2; cbn [length app] in H2.
    exists (n1 + n2); exact (nsteps_trans cap n1 n2 _ _ _ H1 H2).
Qed.

Lemma rounds_sound : forall cap fuel s, exists n, nsteps cap n s (rounds cap fuel s).
Proof.
  intros cap fuel; induction fuel as [|fuel IH]; intros [pes ls]; cbn [rounds fst snd].
  - exists 0; constructor.
  - destruct (sweep_sound cap pes [] ls) as [n1 H1]; cbn [app length] in H1.
    rewrite <- surjective_pairing in H1.
    destruct (Nat.eqb (pending (fst (sweep cap 0 pes ls))) (pending pes));
      [exists n1; exact H1|].
    destruct (IH (sweep cap 0 pes ls)) as [n2 H2].
    exists (n1 + n2); exact (nsteps_trans cap n1 n2 _ _ _ H1 H2).
Qed.

Definition drained (ls : links) : bool :=
  forallb (fun e => match snd e with (_, _, []) => true | _ => false end) ls.

(** Every PE has run all its code and no element is left in a channel. *)
Definition finished (s : machine) : bool :=
  (Nat.eqb (pending (fst s)) 0 && drained (snd s))%bool.

Lemma pending_zero : forall pes i st,
  pending pes = 0 -> nth_error pes i = Some st -> fst st = [].
Proof.
  induction pes as [|[c m] pes IH]; intros [|i] st H N; cbn in *; try discriminate.
  - injection N as <-; destruct c; [reflexivity | discriminate].
  - apply (IH i st); [unfold pending in *; lia | exact N].
Qed.

Lemma finished_terminal : forall cap s, finished s = true -> terminal cap s.
Proof.
  intros cap [pes ls] H i; unfold finished in H; cbn [fst snd] in H.
  apply andb_prop in H as [H _]; apply Nat.eqb_eq in H.
  unfold mstep; cbn [fst].
  destruct (nth_error pes i) as [[c m]|] eqn:N; [|reflexivity].
  pose proof (pending_zero pes i (c, m) H N) as E; cbn in E; subst c; reflexivity.
Qed.

(** If an execution with capacity-1 channels finishes, then under any
    capacities of at least 1 every execution reaches that same final state:
    none deadlocks, none runs longer, and none ends elsewhere. *)
Theorem schedule_independent : forall s0 s n, nsteps one n s0 s -> finished s = true ->
  forall cap, (forall c, 1 <= cap c) ->
  nsteps cap n s0 s /\
  forall m t, nsteps cap m s0 t -> m <= n /\ nsteps cap (n - m) t s.
Proof.
  intros s0 s n H Hf cap Hcap.
  pose proof (nsteps_lift cap n s0 s Hcap H) as Hc; split; [exact Hc|].
  intros m t Ht; exact (nsteps_confluent cap m s0 t Ht n s Hc (finished_terminal cap s Hf)).
Qed.

(** --- From kernels to machines ------------------------------------------- *)

Definition succeeds {A} (o : option A) : bool := match o with Some _ => true | None => false end.

Definition axis_values (e : expression) : option (list nat) :=
  match e with
  | Range lo None None => option_map (fun a => [a]) (nat_literal lo)
  | Range lo (Some hi) None =>
      obind (nat_literal lo) (fun a => option_map (fun b => seq a (b - a)) (nat_literal hi))
  | _ => None
  end.

Definition grid_sites (g : subgrid) : option (list (nat * nat)) :=
  obind (axis_values (xrange g)) (fun xs =>
  option_map (fun ys => list_prod xs ys) (axis_values (yrange g))).

Definition field_length (fs : list field) (id : identifier) : option nat :=
  match find (fun f => id_eqb (field_id f) id) fs with
  | Some (Field (Array (Scalar _) [n]) _ _) => nat_literal n
  | _ => None
  end.

Definition int_literal (e : expression) : option Z :=
  match e with Constant I32 (Integer z) => Some z | _ => None end.

Definition at_site (p q : nat * nat) : bool :=
  (Nat.eqb (fst p) (fst q) && Nat.eqb (snd p) (snd q))%bool.

Fixpoint index_of (p : nat * nat) (sites : list (nat * nat)) : option nat :=
  match sites with
  | [] => None
  | q :: rest => if at_site p q then Some 0 else option_map S (index_of p rest)
  end.

Definition shift (p : nat * nat) (dx dy : Z) : option (nat * nat) :=
  let x := (Z.of_nat (fst p) + dx)%Z in
  let y := (Z.of_nat (snd p) + dy)%Z in
  if (Z.leb 0 x && Z.leb 0 y)%bool then Some (Z.to_nat x, Z.to_nat y) else None.

Definition kernel_fields (k : kernel) : list field :=
  flat_map (fun b => match b with Place _ _ fs => fs | _ => [] end) (blocks k).

Definition kernel_phases (k : kernel) : list (list block) :=
  flat_map (fun b => match b with Phase body => [body] | _ => [] end) (blocks k).

Definition place_sites (k : kernel) : list (nat * nat) :=
  flat_map (fun b =>
    match b with
    | Place _ g _ => match grid_sites g with Some s => s | None => [] end
    | _ => []
    end) (blocks k).

(** The machine runs kernels with one Place block and phases made of Dataflow
    and Compute blocks over literal grids. *)
Definition kernel_ok (k : kernel) : bool :=
  (Nat.eqb (length (filter (fun b => match b with Place _ _ _ => true | _ => false end)
                      (blocks k))) 1 &&
   forallb (fun b =>
     match b with
     | Place _ g _ => succeeds (grid_sites g)
     | Phase body => forallb (fun b' =>
         match b' with
         | Compute _ g _ | Dataflow _ g _ => succeeds (grid_sites g)
         | _ => false
         end) body
     | _ => false
     end) (blocks k))%bool.

(** Statements of the Compute blocks of one phase that run on PE [p]. *)
Definition site_statements (body : list block) (p : nat * nat) : list statement :=
  flat_map (fun b =>
    match b with
    | Compute _ g stmts =>
        match grid_sites g with
        | Some sites => if existsb (at_site p) sites then stmts else []
        | None => []
        end
    | _ => []
    end) body.

Definition phase_decls (body : list block) : list (subgrid * stream_decl) :=
  flat_map (fun b => match b with Dataflow _ g ss => map (fun d => (g, d)) ss | _ => [] end) body.

Definition decl_offset (d : stream_decl) : option (Z * Z) :=
  match source d with
  | Relative dx dy _ =>
      obind (int_literal dx) (fun a => option_map (fun b => (a, b)) (int_literal dy))
  | _ => None
  end.

Definition decl_extent (d : stream_decl) : option (option nat) :=
  match stream_type d with
  | Stream _ None => Some None
  | Stream _ (Some e) => option_map Some (nat_literal e)
  | _ => None
  end.

(** Position and offset of the first declaration of stream [s]. *)
Fixpoint find_decl (s : identifier) (j : nat) (ds : list (subgrid * stream_decl))
    : option (nat * (Z * Z)) :=
  match ds with
  | [] => None
  | gd :: rest =>
      if id_eqb (stream_id (snd gd)) s then option_map (fun off => (j, off)) (decl_offset (snd gd))
      else find_decl s (S j) rest
  end.

(** One channel per PE of the declaration's Dataflow grid whose target is a PE. *)
Definition decl_channels (sites : list (nat * nat)) (n j : nat) (gd : subgrid * stream_decl)
    : option links :=
  obind (decl_offset (snd gd)) (fun off =>
  obind (decl_extent (snd gd)) (fun ext =>
  option_map (flat_map (fun p =>
      match shift p (fst off) (snd off) with
      | Some q =>
          match index_of p sites, index_of q sites with
          | Some ip, Some iq => [((n, j, ip, iq), (ext, 0, []))]
          | _, _ => []
          end
      | None => []
      end)) (grid_sites (fst gd)))).

Definition numbered {A} (xs : list A) : list (nat * A) := combine (seq 0 (length xs)) xs.

Definition kernel_channels (k : kernel) (sites : list (nat * nat)) : option links :=
  option_map (@List.concat _) (traverse (fun nb =>
    option_map (@List.concat _) (traverse (fun jd => decl_channels sites (fst nb) (fst jd) (snd jd))
      (numbered (phase_decls (snd nb)))))
  (numbered (kernel_phases k))).

Definition compile_stmt (fs : list field) (sites : list (nat * nat)) (n : nat)
    (ds : list (subgrid * stream_decl)) (p : nat * nat) (i : nat) (st : statement)
    : option (list op) :=
  match st with
  | Assign dst src => option_map (fun a => [OAssign a src]) (address dst)
  | Send (EVar arr) (EVar s) None =>
      obind (find_decl s 0 ds) (fun jo =>
      obind (shift p (fst (snd jo)) (snd (snd jo))) (fun q =>
      obind (index_of q sites) (fun iq =>
      option_map (fun len => map (fun e => OPut (n, fst jo, i, iq) (arr, e)) (seq 0 len))
        (field_length fs arr))))
  | Receive (EVar arr) (EVar s) None =>
      obind (find_decl s 0 ds) (fun jo =>
      obind (shift p (- fst (snd jo))%Z (- snd (snd jo))%Z) (fun q =>
      obind (index_of q sites) (fun iq =>
      option_map (fun len => map (fun e => OTake (n, fst jo, iq, i) (arr, e)) (seq 0 len))
        (field_length fs arr))))
  | _ => None
  end.

(** The program of PE [p], numbered [i]: its statements of every phase. *)
Definition site_code (k : kernel) (sites : list (nat * nat)) (p : nat * nat) (i : nat)
    : option (list op) :=
  option_map (@List.concat op) (traverse (fun nb =>
    option_map (@List.concat op)
      (traverse (compile_stmt (kernel_fields k) sites (fst nb) (phase_decls (snd nb)) p i)
        (site_statements (snd nb) p)))
  (numbered (kernel_phases k))).

Definition initial (k : kernel) (f : fabric) : option machine :=
  if kernel_ok k then
    let sites := place_sites k in
    obind (traverse (fun ip =>
        option_map (fun c => (c, f (fst (snd ip)) (snd (snd ip)))) (site_code k sites (snd ip) (fst ip)))
      (numbered sites)) (fun pes =>
    option_map (fun ls => (pes, ls)) (kernel_channels k sites))
  else None.

(** Round-robin execution; it fails on a deadlock or a leftover element. *)
Definition run_with (cap : chan -> nat) (k : kernel) (f : fabric) : option machine :=
  obind (initial k f) (fun s0 =>
    let s := rounds cap (S (pending (fst s0))) s0 in
    if finished s then Some s else None).

(** What the host can read back: every external field on every PE, in field
    order, then PE order (here x and f_twiddle). *)
Definition host_view (k : kernel) (pes : list pe_state) : list (list V) :=
  flat_map (fun fld =>
    match external fld, field_length (kernel_fields k) (field_id fld) with
    | true, Some n => map (fun st => map (snd st (field_id fld)) (seq 0 n)) pes
    | _, _ => []
    end) (kernel_fields k).

Definition run_view (k : kernel) (f : fabric) : option (list (list V)) :=
  option_map (fun s => host_view k (fst s)) (run_with one k f).

(** [r] is a possible host result: some execution under capacities [cap]
    reaches a state where no PE can step, and the host reads [r]. *)
Definition outcome (cap : chan -> nat) (k : kernel) (f : fabric) (r : list (list V)) : Prop :=
  exists s0 n t, initial k f = Some s0 /\ nsteps cap n s0 t /\ terminal cap t /\
                 host_view k (fst t) = r.

(** Theorems about [run_view] hold for every execution: when the round-robin
    run succeeds, its result is the only outcome under any capacities of at
    least 1, and it is an outcome. *)
Theorem outcome_unique : forall k f r, run_view k f = Some r ->
  forall cap, (forall c, 1 <= cap c) -> forall r', outcome cap k f r' <-> r' = r.
Proof.
  intros k f r Hr cap Hcap r'.
  unfold run_view, run_with in Hr.
  destruct (initial k f) as [s0|] eqn:Hi; [|discriminate]; cbn [obind] in Hr.
  destruct (rounds_sound one (S (pending (fst s0))) s0) as [n Hn].
  destruct (finished (rounds one (S (pending (fst s0))) s0)) eqn:Hf; [|discriminate].
  cbn [option_map] in Hr; injection Hr as <-.
  destruct (schedule_independent s0 _ n Hn Hf cap Hcap) as [Hc Hall].
  split.
  - intros (s0' & m & t & Hi' & Hm & Ht & <-).
    rewrite Hi in Hi'; injection Hi' as <-.
    destruct (Hall m t Hm) as [_ Hrest].
    rewrite (nsteps_terminal cap (n - m) t _ Hrest Ht); reflexivity.
  - intros ->; exists s0, n, (rounds one (S (pending (fst s0))) s0).
    repeat split; [exact Hi | exact Hc | exact (finished_terminal cap _ Hf)].
Qed.

Corollary outcomes_agree : forall k k' f r cap cap',
  run_view k f = Some r -> run_view k' f = Some r ->
  (forall c, 1 <= cap c) -> (forall c, 1 <= cap' c) ->
  forall a b, outcome cap k f a -> outcome cap' k' f b -> a = b.
Proof.
  intros k k' f r cap cap' Hk Hk' Hc Hc' a b Ha Hb.
  rewrite (proj1 (outcome_unique k f r Hk cap Hc a) Ha).
  rewrite (proj1 (outcome_unique k' f r Hk' cap' Hc' b) Hb); reflexivity.
Qed.

(** Replace every non-external buffer (xaux, tx, rx) with arbitrary contents. *)
Definition is_external (k : kernel) (id : identifier) : bool :=
  existsb (fun fld => (external fld && id_eqb (field_id fld) id)%bool) (kernel_fields k).

Definition with_scratch (k : kernel) (f junk : fabric) : fabric :=
  fun x y id i => if is_external k id then f x y id i else junk x y id i.

Definition fft_kernels : list kernel :=
  [fft1d_4_baseline; fft1d_4_fused; fft1d_8_baseline; fft1d_8_fused; fft2d_baseline; fft2d_fused].

(** All six exported kernels finish from every initial memory with
    capacity-1 channels: no failed statement, no deadlock, no leftover
    element. *)
Theorem fft_kernels_succeed : forall f,
  forallb (fun k => succeeds (run_view k f)) fft_kernels = true.
Proof. intros f; vm_refl. Qed.

(** So under every schedule and all capacities of at least 1, each kernel
    finishes and the host reads exactly [run_view k f]. *)
Corollary fft_kernels_schedule_independent : forall k f cap,
  In k fft_kernels -> (forall c, 1 <= cap c) ->
  exists r, run_view k f = Some r /\ forall r', outcome cap k f r' <-> r' = r.
Proof.
  intros k f cap Hk Hcap.
  pose proof (proj1 (forallb_forall _ _) (fft_kernels_succeed f) k Hk) as H; cbv beta in H.
  destruct (run_view k f) as [r|] eqn:E; [|cbn in H; discriminate H].
  exists r; split; [reflexivity | exact (outcome_unique k f r E cap Hcap)].
Qed.

(** Baseline and Fused give the host identical results for every initial
    memory and every arithmetic: they apply the same operations to the same
    operands, so no commutativity, associativity or real-number identity is used. *)
Theorem fft1d_4_equivalent : forall f,
  run_view fft1d_4_baseline f = run_view fft1d_4_fused f.
Proof. intros f; vm_refl. Qed.

Theorem fft1d_8_equivalent : forall f,
  run_view fft1d_8_baseline f = run_view fft1d_8_fused f.
Proof. intros f; vm_refl. Qed.

Theorem fft2d_equivalent : forall f,
  run_view fft2d_baseline f = run_view fft2d_fused f.
Proof. intros f; vm_refl. Qed.

(** The same holds for any two executions, under any schedules and any
    capacities of at least 1. *)
Corollary fft_equivalent_any_schedule : forall f cap cap' a b,
  (forall c, 1 <= cap c) -> (forall c, 1 <= cap' c) ->
  (outcome cap fft1d_4_baseline f a -> outcome cap' fft1d_4_fused f b -> a = b) /\
  (outcome cap fft1d_8_baseline f a -> outcome cap' fft1d_8_fused f b -> a = b) /\
  (outcome cap fft2d_baseline f a -> outcome cap' fft2d_fused f b -> a = b).
Proof.
  intros f cap cap' a b Hc Hc'.
  assert (Hs : forall k, In k fft_kernels -> exists r, run_view k f = Some r).
  { intros k Hk; destruct (fft_kernels_schedule_independent k f one Hk (fun _ => le_n 1))
      as [r [E _]]; exists r; exact E. }
  repeat split; intros Ha Hb.
  - destruct (Hs fft1d_4_baseline) as [r E]; [unfold fft_kernels; cbn [In]; auto|].
    refine (outcomes_agree fft1d_4_baseline fft1d_4_fused f r cap cap' E _ Hc Hc' a b Ha Hb).
    rewrite <- fft1d_4_equivalent; exact E.
  - destruct (Hs fft1d_8_baseline) as [r E]; [unfold fft_kernels; cbn [In]; auto|].
    refine (outcomes_agree fft1d_8_baseline fft1d_8_fused f r cap cap' E _ Hc Hc' a b Ha Hb).
    rewrite <- fft1d_8_equivalent; exact E.
  - destruct (Hs fft2d_baseline) as [r E]; [unfold fft_kernels; cbn [In]; auto 7|].
    refine (outcomes_agree fft2d_baseline fft2d_fused f r cap cap' E _ Hc Hc' a b Ha Hb).
    rewrite <- fft2d_equivalent; exact E.
Qed.

(** Initial scratch contents never reach the host. *)
Theorem fft1d_4_scratch_irrelevant : forall v f junk,
  run_view (fft1d_kernel 4 v) (with_scratch (fft1d_kernel 4 v) f junk) =
  run_view (fft1d_kernel 4 v) f.
Proof. intros [] f junk; vm_refl. Qed.

Theorem fft1d_8_scratch_irrelevant : forall v f junk,
  run_view (fft1d_kernel 8 v) (with_scratch (fft1d_kernel 8 v) f junk) =
  run_view (fft1d_kernel 8 v) f.
Proof. intros [] f junk; vm_refl. Qed.

Theorem fft2d_scratch_irrelevant : forall v f junk,
  run_view (fft2d_kernel v) (with_scratch (fft2d_kernel v) f junk) =
  run_view (fft2d_kernel v) f.
Proof. intros [] f junk; vm_refl. Qed.

(** The three pairwise exchange phases of the emitted 2D kernel, run alone,
    transpose the 4x4 complex matrix held across the PE row. *)
Definition transpose_kernel : kernel :=
  Kernel "fft2d_transpose" [] []
    (firstn 1 (blocks fft2d_baseline) ++ firstn 3 (skipn 2 (blocks fft2d_baseline))).

Theorem fft2d_transpose_phases : forall f,
  option_map (firstn 4) (run_view transpose_kernel f) =
  Some (map (fun p =>
          flat_map (fun k => [f k 0 (named "x") (2 * p); f k 0 (named "x") (2 * p + 1)]) (seq 0 4))
        (seq 0 4)).
Proof. intros f; vm_refl. Qed.

(** Capacity matters to the model. If both PEs of a pair send their
    2-element message before receiving, capacity-1 channels deadlock, and
    capacity-2 channels let both sends finish. *)
Definition send_first_kernel : kernel :=
  Kernel "send_first" [] [] [
    Place coords (rectangle 2 1) [buffer "tx" 2 false; buffer "rx" 2 false];
    Phase [
      Dataflow coords (rectangle 2 1) (tr_stream_decls [(0, 1)]);
      Compute coords (point 0 0) [
        Send (var "tx") (var (tr_stream_name 0 1)) None;
        Receive (var "rx") (var (tr_stream_name 1 0)) None ];
      Compute coords (point 1 0) [
        Send (var "tx") (var (tr_stream_name 1 0)) None;
        Receive (var "rx") (var (tr_stream_name 0 1)) None ] ] ].

Example send_first_deadlocks : forall f, run_with one send_first_kernel f = None.
Proof. intros f; vm_refl. Qed.

Example send_first_capacity_2 : forall f,
  succeeds (run_with (fun _ => 2) send_first_kernel f) = true.
Proof. intros f; vm_refl. Qed.

End Machine.

Ltac solve_lists :=
  lazymatch goal with
  | |- Some _ = Some _ => f_equal; solve_lists
  | |- (_ :: _) = (_ :: _) => apply f_equal2; [solve_lists | solve_lists]
  | |- [] = [] => reflexivity
  | |- _ => first [reflexivity | ring]
  end.

(** ========================================================================= *)
(** 2. Exact IEEE-754 binary32 corollaries (ReferenceArithmetic)              *)
(** ========================================================================= *)

(** Option-valued reference operations: exceptional results are compared as
    errors, never replaced by real-number algebra. [fused_fma] rounds once;
    [split_fma] is the CSL text the backend prints for FMA, [a + b * c]. *)
Section IEEE754.
Definition lifted_bin (op : binary) (a b : option atom) : option atom :=
  obind a (fun x => obind b (fun y => binary_reference op x y)).
Definition lifted_neg (a : option atom) : option atom := obind a (unary_reference Negative).
Definition fused_fma (a b c : option atom) : option atom :=
  obind a (fun x => obind b (fun y => obind c (fun z => fma_reference x y z))).
Definition split_fma (a b c : option atom) : option atom :=
  lifted_bin Plus a (lifted_bin Times b c).

Local Notation f32 fma := (run_view (lifted_bin Plus) (lifted_bin Minus) (lifted_bin Times) fma lifted_neg).

Corollary fft1d_4_f32_equivalent : forall f,
  f32 fused_fma fft1d_4_baseline f = f32 fused_fma fft1d_4_fused f /\
  f32 split_fma fft1d_4_baseline f = f32 split_fma fft1d_4_fused f.
Proof. intros f; split; apply fft1d_4_equivalent. Qed.

Corollary fft1d_8_f32_equivalent : forall f,
  f32 fused_fma fft1d_8_baseline f = f32 fused_fma fft1d_8_fused f /\
  f32 split_fma fft1d_8_baseline f = f32 split_fma fft1d_8_fused f.
Proof. intros f; split; apply fft1d_8_equivalent. Qed.

Corollary fft2d_f32_equivalent : forall f,
  f32 fused_fma fft2d_baseline f = f32 fused_fma fft2d_fused f /\
  f32 split_fma fft2d_baseline f = f32 split_fma fft2d_fused f.
Proof. intros f; split; apply fft2d_equivalent. Qed.
End IEEE754.

(** ========================================================================= *)
(** 3. Textbook DFT correctness over any commutative ring                     *)
(** ========================================================================= *)

(** Inputs and twiddle tables are symbolic ring elements. With the exact
    twiddle values the emitted kernels compute the DFT sums; [rfma] is the
    algebraic a + b*c, so ring identities are used only here, never in §1-2. *)
Section MathematicalDFT.
Variable R : Type.
Variables r0 r1 : R.
Variables radd rmul rsub : R -> R -> R.
Variable ropp : R -> R.
Hypothesis Rth : ring_theory r0 r1 radd rmul rsub ropp eq.
Add Ring generic_ring : Rth.

Definition rfma (a b c : R) : R := radd a (rmul b c).
Local Notation run := (run_view radd rsub rmul rfma ropp).
Local Notation outcome_in := (outcome radd rsub rmul rfma ropp).

Definition cplx := (R * R)%type.
Definition c0 : cplx := (r0, r0).
Definition c1 : cplx := (r1, r0).
Definition cadd (a b : cplx) : cplx := (radd (fst a) (fst b), radd (snd a) (snd b)).
Definition cmul (a b : cplx) : cplx :=
  (rsub (rmul (fst a) (fst b)) (rmul (snd a) (snd b)),
   radd (rmul (fst a) (snd b)) (rmul (snd a) (fst b))).

Fixpoint cpow (z : cplx) (k : nat) : cplx :=
  match k with
  | 0 => c1
  | S k' => cmul z (cpow z k')
  end.

Lemma c_eq : forall a b : cplx, fst a = fst b -> snd a = snd b -> a = b.
Proof. intros [a1 a2] [b1 b2] H1 H2; simpl in *; subst; reflexivity. Qed.

Lemma cmul_c1_l : forall z, cmul c1 z = z.
Proof. intros [a b]; apply c_eq; simpl; ring. Qed.

Lemma cmul_assoc : forall a b c, cmul a (cmul b c) = cmul (cmul a b) c.
Proof. intros [a1 a2] [b1 b2] [c1' c2']; apply c_eq; simpl; ring. Qed.

Lemma cpow_add : forall z a b, cpow z (a + b) = cmul (cpow z a) (cpow z b).
Proof.
  intros z a; induction a as [|a IH]; intros b; simpl.
  - symmetry; apply cmul_c1_l.
  - rewrite IH, cmul_assoc; reflexivity.
Qed.

(** A root of unity of order p only matters modulo p. Rewriting exponents
    with this before evaluation keeps the twiddle terms small. *)
Lemma cpow_mod : forall z p k, cpow z p = c1 -> cpow z k = cpow z (k mod p).
Proof.
  intros z p k H.
  assert (Hq : forall q, cpow z (p * q) = c1).
  { induction q as [|q IH]; [rewrite Nat.mul_0_r; reflexivity |].
    rewrite Nat.mul_succ_r, cpow_add, IH, H; apply cmul_c1_l. }
  rewrite (Nat.div_mod_eq k p) at 1.
  rewrite cpow_add, Hq; apply cmul_c1_l.
Qed.

(** Complex number n of a PE's interleaved x buffer. *)
Definition vec (m : @store R) (n : nat) : cplx :=
  (m (named "x") (2 * n), m (named "x") (2 * n + 1)).

(** --- 1D 4-point DFT, W4 = exp(-i*pi/2) = -i --------------------------- *)
Definition W4 : cplx := (r0, ropp r1).

Lemma W4_order : cpow W4 4 = c1.
Proof. apply c_eq; simpl; ring. Qed.

Definition W4_table (r : nat) : cplx :=
  match r with
  | 0 => (r1, r0)
  | 1 => (r0, ropp r1)
  | 2 => (ropp r1, r0)
  | _ => (r0, r1)
  end.

Lemma cpow_W4_table : forall k, cpow W4 k = W4_table (k mod 4).
Proof.
  intros k; rewrite (cpow_mod W4 4 k W4_order).
  assert (Hk : k mod 4 < 4) by (apply Nat.mod_upper_bound; lia).
  destruct (k mod 4) as [|[|[|[|r]]]]; try lia; apply c_eq; simpl; ring.
Qed.

Definition dft4 (xs : nat -> cplx) (k : nat) : cplx :=
  fold_left cadd (map (fun n => cmul (xs n) (cpow W4 (n * k))) (seq 0 4)) c0.

Definition dft4_flat (xs : nat -> cplx) : list R :=
  flat_map (fun k => [fst (dft4 xs k); snd (dft4 xs k)]) (seq 0 4).

Definition dft4r (xs : nat -> cplx) (k : nat) : cplx :=
  fold_left cadd (map (fun n => cmul (xs n) (W4_table ((n * k) mod 4))) (seq 0 4)) c0.

Lemma dft4_reduced : forall xs k, dft4 xs k = dft4r xs k.
Proof.
  intros xs k; unfold dft4, dft4r; f_equal; apply map_ext; intros n; cbv beta.
  rewrite cpow_W4_table; reflexivity.
Qed.

(** The host loads a twiddle table into f_twiddle on every PE. *)
Definition load_twiddles (tw : list R) (f : @fabric R) : @fabric R :=
  fun x y id i => if id_eqb id (named "f_twiddle") then nth i tw r0 else f x y id i.

(** SDK twiddle table for N = 4: (cos, sin) of 0 and pi/2. *)
Definition twiddles4 : list R := [r1; r0; r0; r1].

(** From every initial memory, once the SDK twiddle table is loaded, the host
    reads back the DFT of the loaded vector and the unchanged table. *)
Theorem fft1d_4_computes_dft : forall v (f : @fabric R),
  run (fft1d_kernel 4 v) (load_twiddles twiddles4 f) =
  Some [dft4_flat (vec (f 0 0)); twiddles4].
Proof.
  intros v f.
  enough (H : run fft1d_4_baseline (load_twiddles twiddles4 f) =
              Some [dft4_flat (vec (f 0 0)); twiddles4]).
  { destruct v; [exact H | etransitivity; [symmetry; apply fft1d_4_equivalent | exact H]]. }
  unfold dft4_flat; cbn [seq flat_map app]; rewrite !dft4_reduced.
  vm_compute; solve_lists.
Qed.

(** --- 1D 8-point DFT, W8 = exp(-i*pi/4) = s - i*s with 2*s^2 = 1 -------- *)
Section DFT8.
Variable s : R.
Hypothesis H2s2 : radd (rmul s s) (rmul s s) = r1.

Definition W8 : cplx := (s, ropp s).

Definition W8_table (r : nat) : cplx :=
  match r with
  | 0 => (r1, r0)
  | 1 => (s, ropp s)
  | 2 => (r0, ropp r1)
  | 3 => (ropp s, ropp s)
  | 4 => (ropp r1, r0)
  | 5 => (ropp s, s)
  | 6 => (r0, r1)
  | _ => (s, s)
  end.

Lemma cpow_W8_2 : cpow W8 2 = (r0, ropp r1).
Proof.
  apply c_eq; simpl; [ring |].
  transitivity (ropp (radd (rmul s s) (rmul s s))); [ring | rewrite H2s2; reflexivity].
Qed.

Lemma cpow_W8_4 : cpow W8 4 = (ropp r1, r0).
Proof. change 4 with (2 + 2); rewrite cpow_add, cpow_W8_2; apply c_eq; simpl; ring. Qed.

Lemma W8_order : cpow W8 8 = c1.
Proof. change 8 with (4 + 4); rewrite cpow_add, cpow_W8_4; apply c_eq; simpl; ring. Qed.

Lemma cpow_W8_small : forall r, r < 8 -> cpow W8 r = W8_table r.
Proof.
  intros r Hr.
  destruct r as [|[|[|[|[|[|[|[|r]]]]]]]]; try lia.
  - reflexivity.
  - apply c_eq; simpl; ring.
  - exact cpow_W8_2.
  - change 3 with (1 + 2); rewrite cpow_add, cpow_W8_2; apply c_eq; simpl; ring.
  - exact cpow_W8_4.
  - change 5 with (1 + 4); rewrite cpow_add, cpow_W8_4; apply c_eq; simpl; ring.
  - change 6 with (2 + 4); rewrite cpow_add, cpow_W8_2, cpow_W8_4; apply c_eq; simpl; ring.
  - change 7 with (1 + (2 + 4)); rewrite !cpow_add, cpow_W8_2, cpow_W8_4; apply c_eq; simpl; ring.
Qed.

Lemma cpow_W8_table : forall k, cpow W8 k = W8_table (k mod 8).
Proof.
  intros k; rewrite (cpow_mod W8 8 k W8_order).
  apply cpow_W8_small, Nat.mod_upper_bound; lia.
Qed.

Definition dft8 (xs : nat -> cplx) (k : nat) : cplx :=
  fold_left cadd (map (fun n => cmul (xs n) (cpow W8 (n * k))) (seq 0 8)) c0.

Definition dft8_flat (xs : nat -> cplx) : list R :=
  flat_map (fun k => [fst (dft8 xs k); snd (dft8 xs k)]) (seq 0 8).

Definition dft8r (xs : nat -> cplx) (k : nat) : cplx :=
  fold_left cadd (map (fun n => cmul (xs n) (W8_table ((n * k) mod 8))) (seq 0 8)) c0.

Lemma dft8_reduced : forall xs k, dft8 xs k = dft8r xs k.
Proof.
  intros xs k; unfold dft8, dft8r; f_equal; apply map_ext; intros n; cbv beta.
  rewrite cpow_W8_table; reflexivity.
Qed.

(** SDK twiddle table for N = 8: (cos, sin) of 0, pi/4, pi/2, 3*pi/4. *)
Definition twiddles8 : list R := [r1; r0; s; s; r0; r1; ropp s; s].

Theorem fft1d_8_computes_dft : forall v (f : @fabric R),
  run (fft1d_kernel 8 v) (load_twiddles twiddles8 f) =
  Some [dft8_flat (vec (f 0 0)); twiddles8].
Proof.
  intros v f.
  enough (H : run fft1d_8_baseline (load_twiddles twiddles8 f) =
              Some [dft8_flat (vec (f 0 0)); twiddles8]).
  { destruct v; [exact H | etransitivity; [symmetry; apply fft1d_8_equivalent | exact H]]. }
  unfold dft8_flat; cbn [seq flat_map app]; rewrite !dft8_reduced.
  vm_compute; solve_lists.
Qed.

Corollary fft1d_8_dft_any_schedule : forall v f cap r, (forall c, 1 <= cap c) ->
  outcome_in cap (fft1d_kernel 8 v) (load_twiddles twiddles8 f) r ->
  r = [dft8_flat (vec (f 0 0)); twiddles8].
Proof.
  intros v f cap r Hcap H.
  exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft1d_8_computes_dft v f) cap Hcap r) H).
Qed.
End DFT8.

Corollary fft1d_4_dft_any_schedule : forall v f cap r, (forall c, 1 <= cap c) ->
  outcome_in cap (fft1d_kernel 4 v) (load_twiddles twiddles4 f) r ->
  r = [dft4_flat (vec (f 0 0)); twiddles4].
Proof.
  intros v f cap r Hcap H.
  exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft1d_4_computes_dft v f) cap Hcap r) H).
Qed.

(** --- 2D 4x4 DFT: sum over r, c of M[r,c] * W4^(r*kr + c*kc) ------------- *)
Definition dft2d (M : nat -> nat -> cplx) (kr kc : nat) : cplx :=
  fold_left cadd
    (map (fun r =>
      fold_left cadd (map (fun c => cmul (M r c) (cpow W4 (r * kr + c * kc))) (seq 0 4)) c0)
    (seq 0 4))
    c0.

Definition dft2dr (M : nat -> nat -> cplx) (kr kc : nat) : cplx :=
  fold_left cadd
    (map (fun r =>
      fold_left cadd (map (fun c => cmul (M r c) (W4_table ((r * kr + c * kc) mod 4))) (seq 0 4)) c0)
    (seq 0 4))
    c0.

Lemma dft2d_reduced : forall M kr kc, dft2d M kr kc = dft2dr M kr kc.
Proof.
  intros M kr kc; unfold dft2d, dft2dr; f_equal; apply map_ext; intros r; cbv beta.
  f_equal; apply map_ext; intros c; cbv beta.
  rewrite cpow_W4_table; reflexivity.
Qed.

(** PE r of the 4x1 row initially holds row r of M (SDK run.py layout). *)
Definition mat (f : @fabric R) (r c : nat) : cplx := vec (f r 0) c.

(** After the kernel, PE kc holds column kc of the 2D DFT: slot kr is
    DFT(M)[kr, kc], so the host transposes the gathered array. *)
Definition dft2d_layout (M : nat -> nat -> cplx) : list (list R) :=
  map (fun kc => flat_map (fun kr => [fst (dft2d M kr kc); snd (dft2d M kr kc)]) (seq 0 4))
    (seq 0 4).

Theorem fft2d_computes_dft2d : forall v (f : @fabric R),
  run (fft2d_kernel v) (load_twiddles twiddles4 f) =
  Some (dft2d_layout (mat f) ++ List.repeat twiddles4 4).
Proof.
  intros v f.
  enough (H : run fft2d_baseline (load_twiddles twiddles4 f) =
              Some (dft2d_layout (mat f) ++ List.repeat twiddles4 4)).
  { destruct v; [exact H | etransitivity; [symmetry; apply fft2d_equivalent | exact H]]. }
  unfold dft2d_layout; cbn [seq map flat_map app]; rewrite !dft2d_reduced.
  vm_compute; solve_lists.
Qed.

Corollary fft2d_dft2d_any_schedule : forall v f cap r, (forall c, 1 <= cap c) ->
  outcome_in cap (fft2d_kernel v) (load_twiddles twiddles4 f) r ->
  r = dft2d_layout (mat f) ++ List.repeat twiddles4 4.
Proof.
  intros v f cap r Hcap H.
  exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft2d_computes_dft2d v f) cap Hcap r) H).
Qed.

End MathematicalDFT.

(** ========================================================================= *)
(** 4. Static stream inference and routing (SpadaDeployment)                  *)
(** ========================================================================= *)

Section DeploymentVerification.
Definition fft_palette : list nat := [2; 3; 4; 5; 6; 7; 8; 9; 10; 11; 12; 13].
Definition fft_no_reuse (_ _ : flow) : bool := false.

Definition fft_plan (k : Spada.kernel) :=
  compile_routes 16 ReferenceArithmetic.reference no_environment 1 fft_palette fft_no_reuse k.

(** Both 2D variants elaborate and infer all 12 directed transpose flows of
    the three pairwise rounds with a conflict-free static color assignment. *)
Example fft2d_baseline_routes_verified :
  option_map (fun p => (List.length (flows p), List.length (routes p)))
    (fft_plan fft2d_baseline) = Some (12, 12).
Proof. vm_compute; reflexivity. Qed.

Example fft2d_fused_routes_verified :
  option_map (fun p => (List.length (flows p), List.length (routes p)))
    (fft_plan fft2d_fused) = Some (12, 12).
Proof. vm_compute; reflexivity. Qed.

(** Baseline and Fused infer the same logical FIFO network. *)
Example fft2d_same_deployed_network :
  option_map (fun p => map edge (flows p)) (fft_plan fft2d_baseline) =
  option_map (fun p => map edge (flows p)) (fft_plan fft2d_fused).
Proof. vm_compute; reflexivity. Qed.
End DeploymentVerification.

Print Assumptions schedule_independent.
Print Assumptions fft_kernels_schedule_independent.
Print Assumptions fft_equivalent_any_schedule.
Print Assumptions fft1d_4_f32_equivalent.
Print Assumptions fft1d_8_f32_equivalent.
Print Assumptions fft2d_f32_equivalent.
Print Assumptions fft2d_scratch_irrelevant.
Print Assumptions fft2d_transpose_phases.
Print Assumptions send_first_deadlocks.
Print Assumptions fft1d_4_computes_dft.
Print Assumptions fft1d_8_computes_dft.
Print Assumptions fft2d_computes_dft2d.
Print Assumptions fft2d_dft2d_any_schedule.
