From Stdlib Require Import ZArith String List Bool Arith Lia Ring.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic Fft FftProofs.
Import ListNotations Spada SpatialSemantics ReferenceArithmetic Fft.
Open Scope nat_scope.
Open Scope list_scope.

(** Theorems about the two 128-PE kernels behind the simulator numbers, with
    the machine of FftProofs.v.

    fft1d_8_batch_*: every PE of a 16x8 grid runs fft_1d_body 8 on its own
    memory, with no streams. The round-robin run finishes every PE in its
    first sweep ([batch_view]), and the single-PE kernel runs the same
    program ([single_view_step]). The results then follow from the single-PE
    theorems fft1d_8_equivalent and fft1d_8_computes_dft.

    fft2d_batch_*: 32 rows of the 2D schedule, linked only by dy = 0 streams.
    Every row evolves independently ([batch2d_view]), so equivalence,
    termination, and DFT correctness all follow from the 4-PE theorems in
    FftProofs.v without evaluating 128 copies.

    By outcome_unique, every result holds for every schedule and all channel
    capacities of at least 1. *)

Section Batch1DStructure.
Context {W : Type}.
Variables wadd wsub wmul : W -> W -> W.
Variable wfma : W -> W -> W -> W.
Variable wneg : W -> W.
Local Notation run_pe := (run_pe wadd wsub wmul wfma wneg).
Local Notation sweep := (sweep wadd wsub wmul wfma wneg).
Local Notation rounds := (rounds wadd wsub wmul wfma wneg).
Local Notation run_view := (run_view wadd wsub wmul wfma wneg).

(** --- PEs that never communicate ---------------------------------------- *)

Lemma pending_map : forall (c : list op) (g : nat * nat -> @store W) ps,
  pending (map (fun p => (c, g p)) ps) = List.length ps * List.length c.
Proof. intros c g ps; unfold pending; induction ps as [|p ps IH]; cbn; lia. Qed.

Lemma sweep_independent : forall c step (g : nat * nat -> @store W) ps cap i ls,
  (forall cap i m ls, run_pe cap i (List.length c) (c, m) ls = (([], step m), ls)) ->
  sweep cap i (map (fun p => (c, g p)) ps) ls = (map (fun p => ([], step (g p))) ps, ls).
Proof.
  intros c step g ps cap i ls H; revert i.
  induction ps as [|p ps IH]; intros i; [reflexivity|].
  cbn [map FftProofs.sweep fst]; rewrite H; cbn [fst snd]; rewrite IH; reflexivity.
Qed.

Lemma sweep_done : forall (h : nat * nat -> @store W) ps cap i ls,
  sweep cap i (map (fun p => ([], h p)) ps) ls = (map (fun p => ([], h p)) ps, ls).
Proof.
  intros h ps cap i ls; revert i.
  induction ps as [|p ps IH]; intros i; [reflexivity|].
  cbn [map FftProofs.sweep fst snd FftProofs.run_pe List.length]; rewrite IH; reflexivity.
Qed.

(** If every PE runs the same communication-free program [c] to completion,
    round-robin finishes in one sweep and then observes no progress. *)
Lemma independent_rounds : forall c step (g : nat * nat -> @store W) ps fuel,
  (forall cap i m ls, run_pe cap i (List.length c) (c, m) ls = (([], step m), ls)) ->
  c <> [] -> ps <> [] -> 2 <= fuel ->
  rounds one fuel (map (fun p => (c, g p)) ps, []) = (map (fun p => ([], step (g p))) ps, []).
Proof.
  intros c step g ps fuel H Hc Hps Hf.
  destruct fuel as [|[|fuel]]; [lia | lia |].
  assert (Hlen : List.length ps * List.length c <> 0).
  { destruct ps; [contradiction|]; destruct c; [contradiction|]; cbn; lia. }
  cbn [FftProofs.rounds fst snd]; rewrite (sweep_independent c step) by exact H; cbn [fst snd].
  rewrite !pending_map; cbn [List.length]; rewrite Nat.mul_0_r.
  destruct (Nat.eqb 0 (List.length ps * List.length c)) eqn:E;
    [apply Nat.eqb_eq in E; lia |].
  rewrite sweep_done; cbn [fst snd]; cbv beta.
  rewrite pending_map; cbn [List.length]; rewrite Nat.mul_0_r; reflexivity.
Qed.

Lemma independent_run : forall c step (g : nat * nat -> @store W) ps k f,
  (forall cap i m ls, run_pe cap i (List.length c) (c, m) ls = (([], step m), ls)) ->
  c <> [] -> ps <> [] ->
  initial k f = Some (map (fun p => (c, g p)) ps, []) ->
  run_with wadd wsub wmul wfma wneg one k f = Some (map (fun p => ([], step (g p))) ps, []).
Proof.
  intros c step g ps k f H Hc Hps Hi.
  unfold run_with; rewrite Hi; cbn [obind fst].
  assert (Hlen : 1 <= List.length ps * List.length c).
  { destruct ps; [contradiction|]; destruct c; [contradiction|]; cbn; lia. }
  rewrite (independent_rounds c step g ps _ H Hc Hps) by (rewrite pending_map; lia).
  unfold finished; cbn [fst snd]; rewrite pending_map; cbn [List.length].
  rewrite Nat.mul_0_r; reflexivity.
Qed.

(** --- The 1D batch and the single-PE kernel run the same program --------- *)

Definition batch_ops (v : variant) : list op :=
  flat_map (fun st =>
    match st with
    | Assign dst src => match address dst with Some a => [OAssign a src] | None => [] end
    | _ => []
    end) (fft_1d_body 8 v).

Definition batch_step (v : variant) (m : @store W) : @store W :=
  snd (fst (run_pe one 0 (List.length (batch_ops v)) (batch_ops v, m) [])).

Lemma batch_run_pe : forall v cap i m ls,
  run_pe cap i (List.length (batch_ops v)) (batch_ops v, m) ls = (([], batch_step v m), ls).
Proof. intros [] cap i m ls; vm_refl. Qed.

Definition batch_sites : list (nat * nat) := list_prod (seq 0 16) (seq 0 8).

Lemma existsb_at_site_in : forall p sites, In p sites -> existsb (at_site p) sites = true.
Proof.
  intros [px py] sites Hin; apply existsb_exists; exists (px, py); split; [exact Hin|].
  unfold at_site; cbn [fst snd]; rewrite !Nat.eqb_refl; reflexivity.
Qed.

Lemma traverse_map_const : forall {A B} (g : A -> option B) (h : A -> B) xs,
  (forall x, In x xs -> g x = Some (h x)) -> traverse g xs = Some (map h xs).
Proof.
  intros A B g h xs; induction xs as [|x rest IH]; intros H; [reflexivity|].
  cbn [traverse map]; rewrite (H x (or_introl eq_refl)), (IH (fun y Hy => H y (or_intror Hy))); reflexivity.
Qed.

Lemma batch_site_code : forall v p i, In p batch_sites ->
  site_code (fft1d_batch_kernel 8 16 8 v) batch_sites p i = Some (batch_ops v).
Proof.
  intros v p i Hin; unfold site_code.
  assert (Hbody : forall ph,
    kernel_phases (fft1d_batch_kernel 8 16 8 v) = [ph] ->
    site_statements ph p = fft_1d_body 8 v /\ phase_decls ph = []).
  { intros ph Hph; injection Hph as <-; split; [|reflexivity].
    cbn [site_statements flat_map app]; replace (grid_sites (region 16 8)) with (Some batch_sites) by (vm_compute; reflexivity).
    rewrite existsb_at_site_in by exact Hin; rewrite app_nil_r; reflexivity. }
  destruct (Hbody _ eq_refl) as [Hst Hdc].
  change (numbered (kernel_phases (fft1d_batch_kernel 8 16 8 v))) with
    [(0, [Compute coords (region 16 8) (fft_1d_body 8 v)])].
  cbn [traverse fst snd]; rewrite Hst, Hdc.
  destruct v; vm_compute; reflexivity.
Qed.

Lemma batch_initial : forall v (f : @fabric W),
  initial (fft1d_batch_kernel 8 16 8 v) f =
  Some (map (fun p => (batch_ops v, f (fst p) (snd p))) batch_sites, []).
Proof.
  intros v f; unfold initial.
  assert (Hok : kernel_ok (fft1d_batch_kernel 8 16 8 v) = true) by (destruct v; vm_compute; reflexivity).
  assert (Hpl : place_sites (fft1d_batch_kernel 8 16 8 v) = batch_sites) by (destruct v; vm_compute; reflexivity).
  assert (Hch : kernel_channels (fft1d_batch_kernel 8 16 8 v) batch_sites = Some (@nil (chan * @link W)))
    by (destruct v; vm_compute; reflexivity).
  rewrite Hok, Hpl, Hch.
  erewrite traverse_map_const.
  - cbn [obind option_map]; f_equal; f_equal.
    unfold numbered; rewrite <- map_map with (f := snd) (g := fun p => (batch_ops v, f (fst p) (snd p))).
    f_equal; apply map_snd_combine; rewrite length_seq; reflexivity.
  - intros [i p] Hin; apply in_combine_r in Hin; cbn [fst snd].
    rewrite (batch_site_code v p i Hin); reflexivity.
Qed.

Lemma single_initial : forall v (f : @fabric W),
  initial (fft1d_kernel 8 v) f =
  Some (map (fun p => (batch_ops v, f (fst p) (snd p))) [(0, 0)], []).
Proof. intros [] f; vm_refl. Qed.

Lemma batch_ops_nonempty : forall v, batch_ops v <> [].
Proof. intros []; vm_compute; discriminate. Qed.

Lemma batch_host_fields : forall v (pes : list (@pe_state W)),
  host_view (fft1d_batch_kernel 8 16 8 v) pes =
  map (fun st => map (snd st (named "x")) (seq 0 16)) pes ++
  map (fun st => map (snd st (named "f_twiddle")) (seq 0 8)) pes ++ [].
Proof. intros [] pes; vm_refl. Qed.

Lemma single_host_fields : forall v (pes : list (@pe_state W)),
  host_view (fft1d_kernel 8 v) pes =
  map (fun st => map (snd st (named "x")) (seq 0 16)) pes ++
  map (fun st => map (snd st (named "f_twiddle")) (seq 0 8)) pes ++ [].
Proof. intros [] pes; vm_refl. Qed.

Lemma batch_view : forall v f,
  run_view (fft1d_batch_kernel 8 16 8 v) f =
  Some (map (fun p => map (batch_step v (f (fst p) (snd p)) (named "x")) (seq 0 16)) batch_sites ++
        map (fun p => map (batch_step v (f (fst p) (snd p)) (named "f_twiddle")) (seq 0 8))
          batch_sites).
Proof.
  intros v f; unfold FftProofs.run_view.
  rewrite (independent_run (batch_ops v) (batch_step v) (fun p => f (fst p) (snd p)) batch_sites
    _ f (batch_run_pe v) (batch_ops_nonempty v) ltac:(cbv; discriminate) (batch_initial v f)).
  cbn [option_map fst]; rewrite batch_host_fields, app_nil_r, !map_map; reflexivity.
Qed.

Lemma single_view_step : forall v f,
  run_view (fft1d_kernel 8 v) f =
  Some [map (batch_step v (f 0 0) (named "x")) (seq 0 16);
        map (batch_step v (f 0 0) (named "f_twiddle")) (seq 0 8)].
Proof.
  intros v f; unfold FftProofs.run_view.
  rewrite (independent_run (batch_ops v) (batch_step v) (fun p => f (fst p) (snd p)) [(0, 0)]
    _ f (batch_run_pe v) (batch_ops_nonempty v) ltac:(discriminate) (single_initial v f)).
  cbn [option_map fst]; rewrite single_host_fields; reflexivity.
Qed.
End Batch1DStructure.

Section Batch2DStructure.
Context {W : Type}.
Variables wadd wsub wmul : W -> W -> W.
Variable wfma : W -> W -> W -> W.
Variable wneg : W -> W.
Local Notation fire := (fire wadd wsub wmul wfma wneg).
Local Notation mstep := (mstep wadd wsub wmul wfma wneg).
Local Notation nsteps := (nsteps wadd wsub wmul wfma wneg).
Local Notation terminal := (terminal wadd wsub wmul wfma wneg).
Local Notation run_pe := (run_pe wadd wsub wmul wfma wneg).
Local Notation sweep := (sweep wadd wsub wmul wfma wneg).
Local Notation rounds := (rounds wadd wsub wmul wfma wneg).
Local Notation run_with := (run_with wadd wsub wmul wfma wneg).
Local Notation run_view := (run_view wadd wsub wmul wfma wneg).

(** --- Any finishing execution determines [run_with] ---------------------- *)

Lemma run_pe_le : forall cap i fuel (st : @pe_state W) ls,
  List.length (fst (fst (run_pe cap i fuel st ls))) <= List.length (fst st).
Proof.
  intros cap i fuel; induction fuel as [|fuel IH]; intros [code m] ls; cbn [FftProofs.run_pe fst snd]; [lia|].
  destruct code as [|o rest]; cbn [fst snd]; [lia|].
  destruct (fire cap i o m ls) as [[m' ls']|]; cbn [fst snd]; [|lia].
  pose proof (IH (rest, m') ls'); cbn [fst List.length] in *; lia.
Qed.

Lemma run_pe_eq : forall cap i (st : @pe_state W) ls,
  List.length (fst (fst (run_pe cap i (List.length (fst st)) st ls))) = List.length (fst st) ->
  run_pe cap i (List.length (fst st)) st ls = (st, ls) /\
  match fst st with
  | [] => True
  | o :: _ => fire cap i o (snd st) ls = None
  end.
Proof.
  intros cap i [[|o rest] m] ls H; cbn [fst snd List.length FftProofs.run_pe] in *; [auto|].
  destruct (fire cap i o m ls) as [[m' ls']|] eqn:F; [|auto].
  pose proof (run_pe_le cap i (List.length rest) (rest, m') ls') as Hle; cbn [fst] in Hle; lia.
Qed.

Lemma sweep_le : forall cap i (pes : list (@pe_state W)) ls,
  pending (fst (sweep cap i pes ls)) <= pending pes.
Proof.
  intros cap i pes; revert i; induction pes as [|st rest IH]; intros i ls;
    cbn [FftProofs.sweep pending fold_right fst snd]; [lia|].
  pose proof (run_pe_le cap i (List.length (fst st)) st ls).
  pose proof (IH (S i) (snd (run_pe cap i (List.length (fst st)) st ls))).
  unfold pending in *; lia.
Qed.

Lemma sweep_eq : forall cap i (pes : list (@pe_state W)) ls,
  pending (fst (sweep cap i pes ls)) = pending pes ->
  sweep cap i pes ls = (pes, ls) /\
  forall j o rest m, nth_error pes j = Some (o :: rest, m) -> fire cap (i + j) o m ls = None.
Proof.
  intros cap i pes; revert i; induction pes as [|st ps IH]; intros i ls H.
  - split; [reflexivity | intros [] ? ? ?; discriminate].
  - cbn [FftProofs.sweep fst snd] in H |- *.
    set (r := run_pe cap i (List.length (fst st)) st ls) in *.
    set (r' := sweep cap (S i) ps (snd r)) in *.
    change (pending (fst r :: fst r')) with (List.length (fst (fst r)) + pending (fst r')) in H.
    change (pending (st :: ps)) with (List.length (fst st) + pending ps) in H.
    pose proof (run_pe_le cap i (List.length (fst st)) st ls) as H1; fold r in H1.
    pose proof (sweep_le cap (S i) ps (snd r)) as H2; fold r' in H2.
    assert (Heq1 : List.length (fst (fst r)) = List.length (fst st)) by lia.
    assert (Heq2 : pending (fst r') = pending ps) by lia.
    destruct (run_pe_eq cap i st ls Heq1) as [Hr Hfire]; fold r in Hr.
    assert (Hsnd : snd r = ls) by (rewrite Hr; reflexivity).
    assert (Hfst : fst r = st) by (rewrite Hr; reflexivity).
    subst r'; rewrite Hsnd in Heq2 |- *.
    destruct (IH (S i) ls Heq2) as [Hsw Hps].
    split.
    + rewrite Hfst, Hsw; reflexivity.
    + intros [|j] o rest m N; cbn [nth_error] in N.
      * injection N as Hst; rewrite Hst in Hfire; rewrite Nat.add_0_r; exact Hfire.
      * replace (i + S j) with (S i + j) by lia; exact (Hps j o rest m N).
Qed.

Lemma rounds_terminal : forall cap fuel (s : @machine W),
  pending (fst s) < fuel -> terminal cap (rounds cap fuel s).
Proof.
  intros cap fuel; induction fuel as [|fuel IH]; intros [pes ls] Hf; [lia|].
  cbn [FftProofs.rounds fst snd] in *.
  destruct (Nat.eqb (pending (fst (sweep cap 0 pes ls))) (pending pes)) eqn:E.
  - apply Nat.eqb_eq in E; destruct (sweep_eq cap 0 pes ls E) as [Hsw Hfire].
    rewrite Hsw; intros j; unfold FftProofs.mstep; cbn [fst snd].
    destruct (nth_error pes j) as [[[|o rest] m]|] eqn:N; [| |reflexivity].
    + reflexivity.
    + pose proof (Hfire j o rest m N) as H0; cbn [Nat.add] in H0; rewrite H0; reflexivity.
  - apply Nat.eqb_neq in E; pose proof (sweep_le cap 0 pes ls) as Hle.
    apply IH; lia.
Qed.

Lemma run_with_of_finished : forall k f s0 n s_fin,
  initial k f = Some s0 ->
  nsteps one n s0 s_fin ->
  finished s_fin = true ->
  run_with one k f = Some s_fin.
Proof.
  intros k f s0 n s_fin Hi Hn Hfin.
  unfold FftProofs.run_with; rewrite Hi; cbn [obind].
  set (s := rounds one (S (pending (fst s0))) s0).
  destruct (rounds_sound wadd wsub wmul wfma wneg one (S (pending (fst s0))) s0) as [m Hm]; fold s in Hm.
  destruct (nsteps_confluent wadd wsub wmul wfma wneg one m s0 s Hm n s_fin Hn
    (finished_terminal wadd wsub wmul wfma wneg one s_fin Hfin)) as [_ Hrest].
  pose proof (rounds_terminal one (S (pending (fst s0))) s0 (Nat.lt_succ_diag_r _)) as Ht; fold s in Ht.
  rewrite (nsteps_terminal wadd wsub wmul wfma wneg one (n - m) s s_fin Hrest Ht), Hfin; reflexivity.
Qed.

(** --- Row-wise lifting from 4x1 to 4x32 ---------------------------------- *)

Definition lift_chan (y : nat) (c : chan) : chan :=
  let '(ph, j, p, q) := c in (ph, j, 32 * p + y, 32 * q + y).

Definition lift_op (y : nat) (o : op) : op :=
  match o with
  | OAssign a e => OAssign a e
  | OPut c a => OPut (lift_chan y c) a
  | OTake c a => OTake (lift_chan y c) a
  end.

Definition lift_pe (y : nat) (st : @pe_state W) : @pe_state W :=
  (map (lift_op y) (fst st), snd st).

Lemma lift_chan_inj : forall y y' c c', y < 32 -> y' < 32 ->
  lift_chan y c = lift_chan y' c' -> y = y' /\ c = c'.
Proof.
  intros y y' [[[a1 a2] a3] a4] [[[b1 b2] b3] b4] Hy Hy' H; inversion H.
  split; [lia | f_equal; f_equal; f_equal; lia].
Qed.

Lemma length_replace : forall i x (pes : list (@pe_state W)),
  List.length (replace i x pes) = List.length pes.
Proof.
  intros i x pes; revert i; induction pes as [|a rest IH]; intros [|i]; cbn; [reflexivity|reflexivity|reflexivity|f_equal; apply IH].
Qed.

Lemma nth_replace_same : forall i x (pes : list (@pe_state W)),
  i < List.length pes -> nth_error (replace i x pes) i = Some x.
Proof.
  intros i x pes; revert i; induction pes as [|a rest IH]; intros [|i] H; cbn in *;
    [lia | lia | reflexivity | apply IH; lia].
Qed.

Lemma mstep_length : forall cap (s s' : @machine W) i,
  mstep cap s i = Some s' -> List.length (fst s') = List.length (fst s).
Proof.
  intros cap [pes ls] [pes' ls'] i H; unfold FftProofs.mstep in H; cbn [fst snd] in H |- *.
  destruct (nth_error pes i) as [[[|o rest] m]|]; try discriminate.
  destruct (fire cap i o m ls) as [[m' l']|]; [|discriminate].
  cbn [option_map fst snd] in H; injection H as <- _; apply length_replace.
Qed.

Definition batch_rel (R : nat -> @machine W) (S : @machine W) : Prop :=
  List.length (fst S) = 128 /\
  (forall p y, p < 4 -> y < 32 ->
     nth_error (fst S) (32 * p + y) = option_map (lift_pe y) (nth_error (fst (R y)) p)) /\
  (forall y c, y < 32 -> lookup (lift_chan y c) (snd S) = lookup c (snd (R y))) /\
  Forall (fun e => exists y c, y < 32 /\ fst e = lift_chan y c /\
                               lookup c (snd (R y)) = Some (snd e)) (snd S).

Lemma Forall_update : forall (P : chan * @link W -> Prop) c l ls,
  Forall (fun e => if chan_eqb c (fst e) then P (fst e, l) else P e) ls ->
  Forall P (update c l ls).
Proof.
  intros P c l ls H; induction H as [|e rest He _ IH]; cbn [update];
    [constructor | constructor; [destruct (chan_eqb c (fst e)); exact He | exact IH]].
Qed.

Lemma batch_rel_step : forall R S y0 i r', y0 < 32 -> List.length (fst (R y0)) = 4 ->
  batch_rel R S -> mstep one (R y0) i = Some r' ->
  exists S', mstep one S (32 * i + y0) = Some S' /\
    batch_rel (fun y => if Nat.eqb y y0 then r' else R y) S'.
Proof.
  intros R [pes ls] y0 i r' Hy0 Hlen (HlenS & Hpe & Hlk & Hall) Hstep.
  unfold FftProofs.mstep in Hstep; cbn [fst snd] in Hstep, HlenS, Hpe, Hlk, Hall.
  destruct (nth_error (fst (R y0)) i) as [[[|o rest] m]|] eqn:Ni; try discriminate.
  assert (Hi : i < 4) by (rewrite <- Hlen; apply nth_error_Some; rewrite Ni; discriminate).
  destruct (fire one i o m (snd (R y0))) as [[m' l']|] eqn:F; [|discriminate].
  cbn [option_map fst snd] in Hstep; injection Hstep as <-.
  assert (Hni : nth_error pes (32 * i + y0) = Some (lift_op y0 o :: map (lift_op y0) rest, m)).
  { rewrite Hpe, Ni; [reflexivity | exact Hi | exact Hy0]. }
  assert (Hfire : exists ls', fire one (32 * i + y0) (lift_op y0 o) m ls = Some (m', ls') /\
    (forall y c, y < 32 -> lookup (lift_chan y c) ls' =
       lookup c (if Nat.eqb y y0 then l' else snd (R y))) /\
    Forall (fun e => exists y c, y < 32 /\ fst e = lift_chan y c /\
                     lookup c (if Nat.eqb y y0 then l' else snd (R y)) = Some (snd e)) ls').
  { unfold FftProofs.fire in F |- *; destruct o as [a e|c a|c a]; cbn [lift_op op_chan] in F |- *.
    - destruct (fire_local wadd wsub wmul wfma wneg (OAssign a e) m) as [m1|] eqn:Fl; [|discriminate].
      cbn [option_map] in F; injection F as <- <-.
      exists ls; split; [reflexivity | split].
      + intros y c Hy; destruct (Nat.eqb y y0) eqn:Ey; [apply Nat.eqb_eq in Ey; subst y|]; exact (Hlk _ c Hy).
      + eapply Forall_impl; [|exact Hall]; intros e0 (y & c & Hy & He & Hl); exists y, c;
          repeat split; try assumption; destruct (Nat.eqb y y0) eqn:Ey; [apply Nat.eqb_eq in Ey; subst y|]; exact Hl.
    - destruct (lookup c (snd (R y0))) as [[[ext sent] q]|] eqn:Lc; [|discriminate].
      cbn [fire_link] in F; destruct (Nat.eqb (chan_src c) i && below ext sent && Nat.ltb (List.length q) (one c))%bool eqn:Hcond; [|discriminate].
      cbn [option_map fst snd] in F; injection F as <- <-.
      rewrite (Hlk y0 c Hy0), Lc; cbn [fire_link].
      replace (chan_src (lift_chan y0 c)) with (32 * chan_src c + y0) by (destruct c as [[[??]?]?]; reflexivity).
      replace (Nat.eqb (32 * chan_src c + y0) (32 * i + y0)) with (Nat.eqb (chan_src c) i)
        by (destruct (Nat.eqb (chan_src c) i) eqn:E; [apply Nat.eqb_eq in E; subst; symmetry; apply Nat.eqb_refl | apply Nat.eqb_neq in E; symmetry; apply Nat.eqb_neq; lia]).
      change (one (lift_chan y0 c)) with (one c); rewrite Hcond; cbn [option_map fst snd].
      set (lnew := (ext, S sent, q ++ [m (fst a) (snd a)])).
      exists (update (lift_chan y0 c) lnew ls); split; [reflexivity | split].
      + intros y d Hy.
        destruct (Nat.eqb y y0) eqn:Ey.
        * apply Nat.eqb_eq in Ey; subst y.
          destruct (chan_eqb d c) eqn:Ed.
          -- apply chan_eqb_true in Ed; subst d.
             rewrite (lookup_update_same ls (lift_chan y0 c) lnew _ (eq_trans (Hlk y0 c Hy0) Lc)).
             rewrite (lookup_update_same (snd (R y0)) c lnew _ Lc); reflexivity.
          -- assert (Hdc : d <> c) by (intro E; subst; rewrite chan_eqb_refl in Ed; discriminate).
             assert (Hlc : lift_chan y0 c <> lift_chan y0 d) by (intro E; destruct (lift_chan_inj y0 y0 c d Hy0 Hy0 E); congruence).
             rewrite (lookup_update_other ls _ _ _ Hlc), (lookup_update_other (snd (R y0)) c d _ (not_eq_sym Hdc)).
             exact (Hlk y0 d Hy0).
        * apply Nat.eqb_neq in Ey.
          assert (Hlc : lift_chan y0 c <> lift_chan y d) by (intro E; destruct (lift_chan_inj y0 y c d Hy0 Hy E); congruence).
          rewrite (lookup_update_other ls _ _ _ Hlc); exact (Hlk y d Hy).
      + apply Forall_update; eapply Forall_impl; [|exact Hall]; intros e0 (y & d & Hy & He & Hl).
        destruct (chan_eqb (lift_chan y0 c) (fst e0)) eqn:Ec; cbn [fst snd].
        * apply chan_eqb_true in Ec; rewrite <- Ec.
          exists y0, c; repeat split; [exact Hy0 | rewrite Nat.eqb_refl; exact (lookup_update_same (snd (R y0)) c lnew _ Lc)].
        * exists y, d; repeat split; [exact Hy | exact He |].
          destruct (Nat.eqb y y0) eqn:Ey; [|exact Hl].
          apply Nat.eqb_eq in Ey; subst y.
          assert (Hcd : c <> d) by (intro E; subst; rewrite He, chan_eqb_refl in Ec; discriminate).
          rewrite (lookup_update_other (snd (R y0)) c d _ Hcd); exact Hl.
    - destruct (lookup c (snd (R y0))) as [[[ext sent] [|v q']]|] eqn:Lc; [| |discriminate]; [discriminate|].
      cbn [fire_link] in F; destruct (Nat.eqb (chan_dst c) i) eqn:Hdst; [|discriminate].
      cbn [option_map fst snd] in F; injection F as <- <-.
      rewrite (Hlk y0 c Hy0), Lc; cbn [fire_link].
      replace (chan_dst (lift_chan y0 c)) with (32 * chan_dst c + y0) by (destruct c as [[[??]?]?]; reflexivity).
      replace (Nat.eqb (32 * chan_dst c + y0) (32 * i + y0)) with (Nat.eqb (chan_dst c) i)
        by (destruct (Nat.eqb (chan_dst c) i) eqn:E; [apply Nat.eqb_eq in E; subst; symmetry; apply Nat.eqb_refl | apply Nat.eqb_neq in E; symmetry; apply Nat.eqb_neq; lia]).
      rewrite Hdst; cbn [option_map fst snd].
      set (lnew := (ext, sent, q')).
      exists (update (lift_chan y0 c) lnew ls); split; [reflexivity | split].
      + intros y d Hy.
        destruct (Nat.eqb y y0) eqn:Ey.
        * apply Nat.eqb_eq in Ey; subst y.
          destruct (chan_eqb d c) eqn:Ed.
          -- apply chan_eqb_true in Ed; subst d.
             rewrite (lookup_update_same ls (lift_chan y0 c) lnew _ (eq_trans (Hlk y0 c Hy0) Lc)).
             rewrite (lookup_update_same (snd (R y0)) c lnew _ Lc); reflexivity.
          -- assert (Hdc : d <> c) by (intro E; subst; rewrite chan_eqb_refl in Ed; discriminate).
             assert (Hlc : lift_chan y0 c <> lift_chan y0 d) by (intro E; destruct (lift_chan_inj y0 y0 c d Hy0 Hy0 E); congruence).
             rewrite (lookup_update_other ls _ _ _ Hlc), (lookup_update_other (snd (R y0)) c d _ (not_eq_sym Hdc)).
             exact (Hlk y0 d Hy0).
        * apply Nat.eqb_neq in Ey.
          assert (Hlc : lift_chan y0 c <> lift_chan y d) by (intro E; destruct (lift_chan_inj y0 y c d Hy0 Hy E); congruence).
          rewrite (lookup_update_other ls _ _ _ Hlc); exact (Hlk y d Hy).
      + apply Forall_update; eapply Forall_impl; [|exact Hall]; intros e0 (y & d & Hy & He & Hl).
        destruct (chan_eqb (lift_chan y0 c) (fst e0)) eqn:Ec; cbn [fst snd].
        * apply chan_eqb_true in Ec; rewrite <- Ec.
          exists y0, c; repeat split; [exact Hy0 | rewrite Nat.eqb_refl; exact (lookup_update_same (snd (R y0)) c lnew _ Lc)].
        * exists y, d; repeat split; [exact Hy | exact He |].
          destruct (Nat.eqb y y0) eqn:Ey; [|exact Hl].
          apply Nat.eqb_eq in Ey; subst y.
          assert (Hcd : c <> d) by (intro E; subst; rewrite He, chan_eqb_refl in Ec; discriminate).
          rewrite (lookup_update_other (snd (R y0)) c d _ Hcd); exact Hl. }
  destruct Hfire as (ls' & Hfire & Hlk' & Hall').
  exists (replace (32 * i + y0) (map (lift_op y0) rest, m') pes, ls'); split.
  - unfold FftProofs.mstep; cbn [fst snd]; rewrite Hni; cbv beta iota; rewrite Hfire; reflexivity.
  - repeat split; cbn [fst snd].
    + rewrite length_replace; exact HlenS.
    + intros p y Hp Hy.
      destruct (Nat.eqb y y0) eqn:Ey; cbn [fst].
      * apply Nat.eqb_eq in Ey; subst y.
        destruct (Nat.eq_dec p i) as [->|Hpi].
        -- rewrite !nth_replace_same by lia; reflexivity.
        -- rewrite !nth_replace_other by lia; exact (Hpe p y0 Hp Hy0).
      * apply Nat.eqb_neq in Ey; rewrite nth_replace_other by lia; exact (Hpe p y Hp Hy).
    + intros y c Hy; specialize (Hlk' y c Hy); destruct (Nat.eqb y y0); exact Hlk'.
    + eapply Forall_impl; [|exact Hall']; intros e0 (y & c & Hy & He & Hl); exists y, c; repeat split; try assumption; destruct (Nat.eqb y y0); exact Hl.
Qed.

Lemma batch_rel_ext : forall R1 R2 S, (forall y, y < 32 -> R1 y = R2 y) ->
  batch_rel R1 S -> batch_rel R2 S.
Proof.
  intros R1 R2 S Heq (H1 & H2 & H3 & H4); repeat split; try assumption.
  - intros p y Hp Hy; rewrite <- Heq by exact Hy; exact (H2 p y Hp Hy).
  - intros y c Hy; rewrite <- Heq by exact Hy; exact (H3 y c Hy).
  - eapply Forall_impl; [|exact H4]; intros e (y & c & Hy & He & Hl); exists y, c; rewrite <- Heq by exact Hy; auto.
Qed.

Lemma batch_rel_nsteps : forall n r r' R S y0, y0 < 32 ->
  List.length (fst r) = 4 -> R y0 = r -> batch_rel R S ->
  nsteps one n r r' ->
  exists S', nsteps one n S S' /\ batch_rel (fun y => if Nat.eqb y y0 then r' else R y) S'.
Proof.
  intros n r r' R S y0 Hy0 Hlen Hr Hrel Hn; revert Hlen R S Hr Hrel.
  induction Hn as [r | n r i r1 r' Hstep Hrest IH]; intros Hlen R S Hr Hrel.
  - exists S; split; [constructor|].
    eapply batch_rel_ext; [|exact Hrel]; intros y _; destruct (Nat.eqb y y0) eqn:E; [apply Nat.eqb_eq in E; subst y; exact Hr | reflexivity].
  - assert (Hlen0 : List.length (fst (R y0)) = 4) by (rewrite Hr; exact Hlen).
    rewrite <- Hr in Hstep.
    destruct (batch_rel_step R S y0 i r1 Hy0 Hlen0 Hrel Hstep) as [S1 [HS1 Hrel1]].
    assert (Hlen1 : List.length (fst r1) = 4) by (rewrite (mstep_length one _ _ i Hstep); exact Hlen0).
    destruct (IH Hlen1 (fun y => if Nat.eqb y y0 then r1 else R y) S1 ltac:(cbv beta; rewrite Nat.eqb_refl; reflexivity) Hrel1)
      as [S' [Hns Hrel']].
    exists S'; split; [exact (nsteps_step _ _ _ _ _ one n S (32 * i + y0) S1 S' HS1 Hns)|].
    eapply batch_rel_ext; [|exact Hrel']; intros y _; cbv beta; destruct (Nat.eqb y y0); reflexivity.
Qed.

Lemma batch_rel_run_rows : forall k R0 R1 S0, k <= 32 ->
  (forall y, y < 32 -> List.length (fst (R0 y)) = 4) ->
  (forall y, y < k -> exists n, nsteps one n (R0 y) (R1 y)) ->
  batch_rel R0 S0 ->
  exists N S1, nsteps one N S0 S1 /\
    batch_rel (fun y => if Nat.ltb y k then R1 y else R0 y) S1.
Proof.
  induction k as [|k IH]; intros R0 R1 S0 Hk Hlen Hrun Hrel.
  - exists 0, S0; split; [constructor | exact Hrel].
  - destruct (IH R0 R1 S0 ltac:(lia) Hlen (fun y Hy => Hrun y ltac:(lia)) Hrel) as (N1 & S1 & HN1 & Hrel1).
    destruct (Hrun k ltac:(lia)) as [n2 Hn2].
    assert (HRk : (if Nat.ltb k k then R1 k else R0 k) = R0 k) by (rewrite Nat.ltb_irrefl; reflexivity).
    destruct (batch_rel_nsteps n2 (R0 k) (R1 k) (fun y => if Nat.ltb y k then R1 y else R0 y) S1 k
      ltac:(lia) (Hlen k ltac:(lia)) HRk Hrel1 Hn2) as [S2 [HN2 Hrel2]].
    exists (N1 + n2), S2; split.
    + exact (nsteps_trans _ _ _ _ _ one N1 n2 S0 S1 S2 HN1 HN2).
    + eapply batch_rel_ext; [|exact Hrel2]; intros y _; cbv beta.
      destruct (Nat.eqb y k) eqn:Eq, (Nat.ltb y k) eqn:Lt, (Nat.ltb y (S k)) eqn:LtS;
        rewrite ?Nat.eqb_eq, ?Nat.eqb_neq, ?Nat.ltb_lt, ?Nat.ltb_ge in *;
        try lia; try subst y; reflexivity.
Qed.

Lemma pending_zero_of_nth : forall (pes : list (@pe_state W)),
  (forall k st, nth_error pes k = Some st -> fst st = []) -> pending pes = 0.
Proof.
  induction pes as [|[c m] rest IH]; intros H; [reflexivity|].
  cbn [pending fold_right fst List.length].
  pose proof (H 0 (c, m) eq_refl) as H0; cbn [fst] in H0; subst c; cbn [List.length].
  apply IH; intros k st Nk; exact (H (S k) st Nk).
Qed.

Lemma drained_lookup : forall (ls : @links W) c ext sent q,
  drained ls = true -> lookup c ls = Some (ext, sent, q) -> q = [].
Proof.
  induction ls as [|[c' [[e s] q']] rest IH]; intros c ext sent q Hd Hl; [discriminate|].
  cbn [drained forallb snd] in Hd; apply andb_prop in Hd as [Hq' Hd].
  cbn [lookup fst snd] in Hl; destruct (chan_eqb c c'); [|exact (IH c ext sent q Hd Hl)].
  injection Hl as <- <- <-; destruct q'; [reflexivity | discriminate].
Qed.

Lemma batch_rel_finished : forall R S,
  batch_rel R S -> (forall y, y < 32 -> finished (R y) = true) -> finished S = true.
Proof.
  intros R [pes ls] (Hlen & Hpe & _ & Hall) Hfin; unfold FftProofs.finished; cbn [fst snd] in *.
  apply andb_true_intro; split.
  - apply Nat.eqb_eq, pending_zero_of_nth; intros k st Nk.
    assert (Hk : k < 128) by (rewrite <- Hlen; apply nth_error_Some; rewrite Nk; discriminate).
    set (p := k / 32); set (y := k mod 32).
    assert (Hp : p < 4) by (unfold p; apply Nat.Div0.div_lt_upper_bound; lia).
    assert (Hy : y < 32) by (unfold y; apply Nat.mod_upper_bound; lia).
    assert (Hk' : k = 32 * p + y) by (unfold p, y; exact (Nat.div_mod_eq k 32)).
    rewrite Hk', (Hpe p y Hp Hy) in Nk.
    destruct (nth_error (fst (R y)) p) as [[c m]|] eqn:Np; [|discriminate].
    cbn [option_map lift_pe fst snd] in Nk; injection Nk as <-.
    pose proof (Hfin y Hy) as Hfy; unfold FftProofs.finished in Hfy; apply andb_prop in Hfy as [Hp0 _]; apply Nat.eqb_eq in Hp0.
    pose proof (pending_zero (fst (R y)) p (c, m) Hp0 Np) as Hc; cbn [fst] in Hc; subst c; reflexivity.
  - unfold FftProofs.drained; apply forallb_forall; intros e He.
    pose proof (proj1 (Forall_forall _ _) Hall e He) as (y & c & Hy & _ & Hl).
    pose proof (Hfin y Hy) as Hfy; unfold FftProofs.finished in Hfy; apply andb_prop in Hfy as [_ Hd].
    destruct e as [ce [[ext sent] q]]; cbn [snd] in Hl |- *.
    rewrite (drained_lookup (snd (R y)) c ext sent q Hd Hl); reflexivity.
Qed.

(** --- Concrete structural facts for [fft2d_batch_kernel 32 v] ------------ *)

Definition row2d_sites : list (nat * nat) := list_prod (seq 0 4) [0].
Definition batch2d_sites : list (nat * nat) := list_prod (seq 0 4) (seq 0 32).

Lemma nth_error_seq : forall len start i,
  i < len -> nth_error (seq start len) i = Some (start + i).
Proof.
  induction len as [|len IH]; intros start [|i] Hi; cbn; try lia;
    [f_equal; lia | rewrite IH by lia; f_equal; lia].
Qed.

Lemma nth_error_map_seq : forall {A} (g : nat -> A) n i,
  i < n -> nth_error (map g (seq 0 n)) i = Some (g i).
Proof.
  intros A g n i Hi; rewrite nth_error_map, nth_error_seq by exact Hi; reflexivity.
Qed.

Lemma nth_error_4blocks : forall {A} (g : nat -> nat -> A) p y, p < 4 -> y < 32 ->
  nth_error (flat_map (fun p' => map (fun y' => g p' y') (seq 0 32)) (seq 0 4)) (32 * p + y) = Some (g p y).
Proof.
  intros A g p y Hp Hy; change (seq 0 4) with [0; 1; 2; 3]; cbn [flat_map]; rewrite app_nil_r.
  destruct p as [|[|[|[|p]]]]; [| | | | lia];
    repeat (rewrite nth_error_app2; [rewrite length_map, length_seq | rewrite length_map, length_seq; lia]);
    try (rewrite nth_error_app1 by (rewrite length_map, length_seq; lia));
    rewrite nth_error_map_seq by lia; f_equal; f_equal; lia.
Qed.

Lemma nth_error_batch2d_sites : forall p y, p < 4 -> y < 32 ->
  nth_error batch2d_sites (32 * p + y) = Some (p, y).
Proof.
  intros p y Hp Hy.
  change batch2d_sites with (flat_map (fun p' => map (fun y' => (p', y')) (seq 0 32)) (seq 0 4)).
  exact (nth_error_4blocks (fun p' y' => (p', y')) p y Hp Hy).
Qed.

Lemma in_batch2d_sites_iff : forall q y,
  In (q, y) batch2d_sites <-> q < 4 /\ y < 32.
Proof.
  intros q y; unfold batch2d_sites; rewrite in_prod_iff, !in_seq; lia.
Qed.

Lemma index_of_NoDup_nth : forall sites k p, NoDup sites ->
  nth_error sites k = Some p -> index_of p sites = Some k.
Proof.
  induction sites as [|a rest IH]; intros [|k] p Hnd Hn; cbn [nth_error index_of] in *;
    try discriminate.
  - injection Hn as ->; unfold at_site; rewrite !Nat.eqb_refl; reflexivity.
  - inversion Hnd as [|? ? Hna Hnd']; subst.
    assert (Hne : at_site p a = false).
    { unfold at_site; destruct p as [px py], a as [ax ay]; cbn [fst snd].
      destruct (Nat.eqb px ax) eqn:Ex, (Nat.eqb py ay) eqn:Ey; try reflexivity.
      apply Nat.eqb_eq in Ex, Ey; subst; exfalso; apply Hna; eapply nth_error_In; exact Hn. }
    rewrite Hne, (IH k p Hnd' Hn); reflexivity.
Qed.

Lemma index_of_not_in : forall sites p, ~ In p sites -> index_of p sites = None.
Proof.
  induction sites as [|a rest IH]; intros p Hni; [reflexivity|].
  cbn [index_of]; assert (Hne : at_site p a = false).
  { unfold at_site; destruct p as [px py], a as [ax ay]; cbn [fst snd].
    destruct (Nat.eqb px ax) eqn:Ex, (Nat.eqb py ay) eqn:Ey; try reflexivity.
    apply Nat.eqb_eq in Ex, Ey; subst; exfalso; apply Hni; left; reflexivity. }
  rewrite Hne, IH; [reflexivity | intro Hi; apply Hni; right; exact Hi].
Qed.

Lemma NoDup_app_disj : forall {A} (l1 l2 : list A),
  NoDup l1 -> NoDup l2 -> (forall x, In x l1 -> ~ In x l2) -> NoDup (l1 ++ l2).
Proof.
  intros A l1 l2 H1; induction H1 as [|a l1 Hna H1 IH]; intros H2 Hdisj; cbn [app]; [exact H2|].
  constructor.
  - rewrite in_app_iff; intros [H|H]; [contradiction | exact (Hdisj a (or_introl eq_refl) H)].
  - apply IH; [exact H2 | intros x Hx; exact (Hdisj x (or_intror Hx))].
Qed.

Lemma NoDup_map_inj_on : forall {A B} (g : A -> B) (xs : list A),
  NoDup xs -> (forall x y, In x xs -> In y xs -> g x = g y -> x = y) -> NoDup (map g xs).
Proof.
  intros A B g xs Hnd; induction Hnd as [|a rest Hna Hnd IH]; intros Hinj; cbn [map]; [constructor|].
  constructor.
  - intros Hi; apply in_map_iff in Hi as [y [Heq Hy]].
    pose proof (Hinj y a (or_intror Hy) (or_introl eq_refl) Heq); subst; contradiction.
  - apply IH; intros x y Hx Hy; exact (Hinj x y (or_intror Hx) (or_intror Hy)).
Qed.

Lemma NoDup_list_prod : forall {A B} (xs : list A) (ys : list B),
  NoDup xs -> NoDup ys -> NoDup (list_prod xs ys).
Proof.
  intros A B xs ys Hx Hy; induction Hx as [|a xs Hna Hx IH]; cbn [list_prod]; [constructor|].
  apply NoDup_app_disj; [| exact IH |].
  - apply NoDup_map_inj_on; [exact Hy | intros b1 b2 _ _ H; injection H; auto].
  - intros [x y] H1 H2; apply in_map_iff in H1 as [b [Heq _]]; injection Heq as <- _.
    apply in_prod_iff in H2 as [Ha _]; contradiction.
Qed.

Lemma NoDup_batch2d_sites : NoDup batch2d_sites.
Proof.
  unfold batch2d_sites; apply NoDup_list_prod; apply seq_NoDup.
Qed.

Lemma index_of_batch2d_sites : forall q y, y < 32 ->
  index_of (q, y) batch2d_sites = option_map (fun iq => 32 * iq + y) (index_of (q, 0) row2d_sites).
Proof.
  intros q y Hy.
  destruct (le_lt_dec 4 q) as [Hge|Hlt].
  - rewrite index_of_not_in by (rewrite in_batch2d_sites_iff; lia).
    rewrite index_of_not_in by (unfold row2d_sites; rewrite in_prod_iff, in_seq; cbn; lia).
    reflexivity.
  - rewrite (index_of_NoDup_nth batch2d_sites (32 * q + y) (q, y) NoDup_batch2d_sites
      (nth_error_batch2d_sites q y Hlt Hy)).
    destruct q as [|[|[|[|q]]]]; [| | | | lia]; reflexivity.
Qed.

Lemma shift_dy0_snd : forall p dx qx qy,
  shift (p, 0) dx 0%Z = Some (qx, qy) -> qy = 0.
Proof.
  intros p dx qx qy H; unfold shift in H; cbn [fst snd] in H.
  destruct (Z.leb 0 (Z.of_nat p + dx)%Z); [cbn in H; injection H as _ <-; reflexivity | discriminate].
Qed.

Lemma shift_dy0 : forall p y dx,
  shift (p, y) dx 0%Z = option_map (fun q => (fst q, y)) (shift (p, 0) dx 0%Z).
Proof.
  intros p y dx; unfold shift; cbn [fst snd].
  rewrite !Z.add_0_r; replace (Z.leb 0 (Z.of_nat y)) with true by (symmetry; apply Z.leb_le; lia).
  rewrite Nat2Z.id, andb_true_r; cbn [Z.leb]; rewrite andb_true_r.
  destruct (Z.leb 0 (Z.of_nat p + dx)%Z); reflexivity.
Qed.

Lemma existsb_at_site_column : forall x p y, y < 32 ->
  existsb (at_site (p, y)) (list_prod [x] (seq 0 32)) = Nat.eqb p x.
Proof.
  intros x p y Hy.
  destruct (Nat.eqb p x) eqn:Ex.
  - apply Nat.eqb_eq in Ex; subst x; apply existsb_exists; exists (p, y); split.
    + rewrite in_prod_iff, in_seq; cbn; lia.
    + unfold at_site; cbn; rewrite !Nat.eqb_refl; reflexivity.
  - apply Nat.eqb_neq in Ex; destruct (existsb (at_site (p, y)) (list_prod [x] (seq 0 32))) eqn:Eb; [|reflexivity].
    apply existsb_exists in Eb as [[qx qy] [Hin Hat]].
    rewrite in_prod_iff in Hin; destruct Hin as [[<- | []] _].
    unfold at_site in Hat; cbn in Hat; apply andb_prop in Hat as [Hpx _]; apply Nat.eqb_eq in Hpx; congruence.
Qed.

Lemma grid_sites_column : forall x,
  grid_sites (column x 32) = Some (list_prod [x] (seq 0 32)).
Proof.
  intros x; unfold grid_sites, column, interval, axis_values, nlit, int; cbn [xrange yrange nat_literal].
  replace (Z.leb 0 (Z.of_nat x)) with true by (symmetry; apply Z.leb_le; lia).
  rewrite Nat2Z.id; reflexivity.
Qed.

Lemma grid_sites_point : forall x,
  grid_sites (point x 0) = Some [(x, 0)].
Proof.
  intros x; unfold grid_sites, point, axis_values, nlit, int; cbn [xrange yrange nat_literal].
  replace (Z.leb 0 (Z.of_nat x)) with true by (symmetry; apply Z.leb_le; lia).
  rewrite Nat2Z.id; reflexivity.
Qed.

Lemma batch2d_site_statements : forall v n ph_b ph_r p y, y < 32 ->
  nth_error (kernel_phases (fft2d_batch_kernel 32 v)) n = Some ph_b ->
  nth_error (kernel_phases (fft2d_kernel v)) n = Some ph_r ->
  site_statements ph_b (p, y) = site_statements ph_r (p, 0).
Proof.
  intros v n ph_b ph_r p y Hy Hb Hr.
  unfold fft2d_batch_kernel, fft2d_kernel, fft2d_layout, kernel_phases, local_fft_phase, transpose_phase, transpose_rounds in Hb, Hr.
  destruct n as [|[|[|[|[|n]]]]]; cbn [blocks flat_map map app nth_error] in Hb, Hr;
    [| | | | | destruct n; discriminate]; injection Hb as <-; injection Hr as <-;
    cbn [site_statements tr_pair_computes flat_map map app seq fst snd];
    rewrite !grid_sites_column, !grid_sites_point;
    rewrite !existsb_at_site_column by exact Hy;
    cbn [existsb orb]; rewrite !orb_false_r; unfold at_site; cbn [fst snd Nat.eqb]; rewrite !andb_true_r;
    reflexivity.
Qed.

Lemma batch2d_phase_decls_eq : forall v n ph_b ph_r,
  nth_error (kernel_phases (fft2d_batch_kernel 32 v)) n = Some ph_b ->
  nth_error (kernel_phases (fft2d_kernel v)) n = Some ph_r ->
  map snd (phase_decls ph_b) = map snd (phase_decls ph_r) /\
  Forall (fun gd => match decl_offset (snd gd) with Some (_, 0%Z) => True | _ => False end) (phase_decls ph_r).
Proof.
  intros v n ph_b ph_r Hb Hr.
  unfold fft2d_batch_kernel, fft2d_kernel, fft2d_layout, kernel_phases, local_fft_phase, transpose_phase, transpose_rounds in Hb, Hr.
  destruct n as [|[|[|[|[|n]]]]]; cbn [blocks flat_map map app nth_error] in Hb, Hr.
  all: try (destruct n; discriminate).
  all: injection Hb as <-; injection Hr as <-; split; [reflexivity |].
  all: cbn [phase_decls flat_map map app tr_stream_decls]; repeat (apply Forall_cons; [exact I|]); apply Forall_nil.
Qed.

Lemma find_decl_map_snd : forall s j ds1 ds2,
  map snd ds1 = map snd ds2 -> find_decl s j ds1 = find_decl s j ds2.
Proof.
  intros s j ds1; revert j; induction ds1 as [|gd1 r1 IH]; intros j [|gd2 r2] H; cbn in H;
    try discriminate; [reflexivity|].
  injection H as Hs Hr; cbn [find_decl]; rewrite Hs, (IH (S j) r2 Hr); reflexivity.
Qed.

Lemma find_decl_dy0 : forall s j ds k off,
  Forall (fun gd => match decl_offset (snd gd) with Some (_, 0%Z) => True | _ => False end) ds ->
  find_decl s j ds = Some (k, off) -> snd off = 0%Z.
Proof.
  intros s j ds; revert j; induction ds as [|gd rest IH]; intros j k off Hall Hf; [discriminate|].
  inversion Hall as [|? ? Hgd Hrest]; subst; cbn [find_decl] in Hf.
  destruct (id_eqb (stream_id (snd gd)) s).
  - destruct (decl_offset (snd gd)) as [[dx dy]|]; [|discriminate].
    destruct dy; try contradiction; cbn [option_map] in Hf; injection Hf as _ <-; reflexivity.
  - exact (IH (S j) k off Hrest Hf).
Qed.

Lemma batch2d_compile_stmt : forall fs n ds_b ds_r p y st, y < 32 ->
  map snd ds_b = map snd ds_r ->
  Forall (fun gd => match decl_offset (snd gd) with Some (_, 0%Z) => True | _ => False end) ds_r ->
  compile_stmt fs batch2d_sites n ds_b (p, y) (32 * p + y) st =
  option_map (map (lift_op y)) (compile_stmt fs row2d_sites n ds_r (p, 0) p st).
Proof.
  intros fs n ds_b ds_r p y st Hy Hds Hdy.
  destruct st as [dst src | arr s done | arr s done | | | | | | |]; cbn [compile_stmt]; try reflexivity.
  - destruct (address dst); reflexivity.
  - destruct arr, s, done; try reflexivity; cbn [compile_stmt]; rewrite (find_decl_map_snd _ 0 ds_b ds_r Hds).
    destruct (find_decl _ 0 ds_r) as [[k [dx dy]]|] eqn:Hf; [|reflexivity].
    pose proof (find_decl_dy0 _ 0 ds_r k (dx, dy) Hdy Hf) as Hdy0; cbn [snd] in Hdy0; subst dy.
    cbn [obind fst snd]; rewrite shift_dy0.
    destruct (shift (p, 0) dx 0%Z) as [[qx qy]|] eqn:Hsh; [|reflexivity].
    pose proof (shift_dy0_snd p dx qx qy Hsh) as ->.
    cbn [option_map obind fst snd]; rewrite index_of_batch2d_sites by exact Hy.
    destruct (index_of (qx, 0) row2d_sites) as [iq|]; [|reflexivity].
    cbn [option_map obind]; destruct (field_length fs _); [|reflexivity].
    cbn [option_map]; rewrite map_map; reflexivity.
  - destruct arr, s, done; try reflexivity; cbn [compile_stmt]; rewrite (find_decl_map_snd _ 0 ds_b ds_r Hds).
    destruct (find_decl _ 0 ds_r) as [[k [dx dy]]|] eqn:Hf; [|reflexivity].
    pose proof (find_decl_dy0 _ 0 ds_r k (dx, dy) Hdy Hf) as Hdy0; cbn [snd] in Hdy0; subst dy.
    cbn [obind fst snd]; rewrite Z.opp_0, shift_dy0.
    destruct (shift (p, 0) (- dx)%Z 0%Z) as [[qx qy]|] eqn:Hsh; [|reflexivity].
    pose proof (shift_dy0_snd p (- dx)%Z qx qy Hsh) as ->.
    cbn [option_map obind fst snd]; rewrite index_of_batch2d_sites by exact Hy.
    destruct (index_of (qx, 0) row2d_sites) as [iq|]; [|reflexivity].
    cbn [option_map obind]; destruct (field_length fs _); [|reflexivity].
    cbn [option_map]; rewrite map_map; reflexivity.
Qed.

Lemma traverse_option_map_list : forall {A B C} (f1 : A -> option (list C)) (f2 : A -> option (list B)) (g : B -> C) xs,
  (forall x, In x xs -> f1 x = option_map (map g) (f2 x)) ->
  option_map (@List.concat C) (traverse f1 xs) =
  option_map (map g) (option_map (@List.concat B) (traverse f2 xs)).
Proof.
  intros A B C f1 f2 g xs; induction xs as [|x rest IH]; intros H; [reflexivity|].
  cbn [traverse]; rewrite (H x (or_introl eq_refl)).
  destruct (f2 x) as [bx|]; [|reflexivity]; cbn [option_map obind].
  specialize (IH (fun y Hy => H y (or_intror Hy))).
  destruct (traverse f1 rest) as [r1|] eqn:T1, (traverse f2 rest) as [r2|] eqn:T2;
    cbn [option_map obind] in IH |- *; try discriminate; [|reflexivity].
  injection IH as IH; cbn [List.concat]; rewrite map_app, <- IH; reflexivity.
Qed.

Lemma batch2d_site_code : forall v p y, y < 32 ->
  site_code (fft2d_batch_kernel 32 v) batch2d_sites (p, y) (32 * p + y) =
  option_map (map (lift_op y)) (site_code (fft2d_kernel v) row2d_sites (p, 0) p).
Proof.
  intros v p y Hy; unfold site_code.
  assert (Hfs : kernel_fields (fft2d_batch_kernel 32 v) = kernel_fields (fft2d_kernel v)) by reflexivity.
  rewrite Hfs.
  assert (Hph : forall n ph_b ph_r,
    nth_error (kernel_phases (fft2d_batch_kernel 32 v)) n = Some ph_b ->
    nth_error (kernel_phases (fft2d_kernel v)) n = Some ph_r ->
    option_map (@List.concat op)
      (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) batch2d_sites n (phase_decls ph_b) (p, y) (32 * p + y))
        (site_statements ph_b (p, y))) =
    option_map (map (lift_op y))
      (option_map (@List.concat op)
        (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) row2d_sites n (phase_decls ph_r) (p, 0) p)
          (site_statements ph_r (p, 0))))).
  { intros n ph_b ph_r Hb Hr.
    rewrite (batch2d_site_statements v n ph_b ph_r p y Hy Hb Hr).
    destruct (batch2d_phase_decls_eq v n ph_b ph_r Hb Hr) as [Hds Hdy].
    apply traverse_option_map_list; intros st _; apply batch2d_compile_stmt; assumption. }
  assert (Hgen : forall l1 l2 k, List.length l1 = List.length l2 ->
    (forall i a b, nth_error l1 i = Some a -> nth_error l2 i = Some b ->
       option_map (@List.concat op)
         (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) batch2d_sites (k + i) (phase_decls a) (p, y) (32 * p + y))
           (site_statements a (p, y))) =
       option_map (map (lift_op y))
         (option_map (@List.concat op)
           (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) row2d_sites (k + i) (phase_decls b) (p, 0) p)
             (site_statements b (p, 0))))) ->
    option_map (@List.concat op)
      (traverse (fun nb => option_map (@List.concat op)
        (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) batch2d_sites (fst nb) (phase_decls (snd nb)) (p, y) (32 * p + y))
          (site_statements (snd nb) (p, y)))) (combine (seq k (List.length l1)) l1)) =
    option_map (map (lift_op y))
      (option_map (@List.concat op)
        (traverse (fun nb => option_map (@List.concat op)
          (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) row2d_sites (fst nb) (phase_decls (snd nb)) (p, 0) p)
            (site_statements (snd nb) (p, 0)))) (combine (seq k (List.length l2)) l2)))).
  { induction l1 as [|a l1 IH]; intros [|b l2] k Hlen Hstep; cbn [List.length] in Hlen; try lia; [reflexivity|].
    cbn [List.length seq combine traverse fst snd].
    pose proof (Hstep 0 a b eq_refl eq_refl) as H0; rewrite Nat.add_0_r in H0; rewrite H0.
    destruct (option_map (@List.concat op)
      (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) row2d_sites k (phase_decls b) (p, 0) p)
        (site_statements b (p, 0)))) as [c0|]; [|reflexivity]; cbn [option_map obind].
    specialize (IH l2 (S k) ltac:(lia)).
    assert (Hstep' : forall i a' b', nth_error l1 i = Some a' -> nth_error l2 i = Some b' ->
       option_map (@List.concat op)
         (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) batch2d_sites (S k + i) (phase_decls a') (p, y) (32 * p + y))
           (site_statements a' (p, y))) =
       option_map (map (lift_op y))
         (option_map (@List.concat op)
           (traverse (compile_stmt (kernel_fields (fft2d_kernel v)) row2d_sites (S k + i) (phase_decls b') (p, 0) p)
             (site_statements b' (p, 0))))).
    { intros i a' b' Ha Hb; replace (S k + i) with (k + S i) by lia; exact (Hstep (S i) a' b' Ha Hb). }
    specialize (IH Hstep').
    destruct (traverse _ (combine (seq (S k) (List.length l1)) l1)) as [r1|],
             (traverse _ (combine (seq (S k) (List.length l2)) l2)) as [r2|];
      cbn [option_map obind] in IH |- *; try discriminate; [|reflexivity].
    injection IH as IH; cbn [List.concat]; rewrite map_app, <- IH; reflexivity. }
  unfold numbered; apply Hgen; [reflexivity | exact Hph].
Qed.

(** Concrete channel lists for the 4x1 kernel and the 4x32 batch. *)
Definition row2d_chan_list : list (chan * (option nat * nat)) :=
  flat_map (fun nj =>
    let '(n, j, dx) := nj in
    flat_map (fun p =>
      match shift (p, 0) dx 0%Z with
      | Some (q, _) =>
          match index_of (p, 0) row2d_sites, index_of (q, 0) row2d_sites with
          | Some ip, Some iq => [((n, j, ip, iq), (Some 2, 0))]
          | _, _ => []
          end
      | None => []
      end) (seq 0 4))
    [(1, 0, 1%Z); (1, 1, (-1)%Z); (1, 2, 1%Z); (1, 3, (-1)%Z);
     (2, 0, 2%Z); (2, 1, (-2)%Z); (2, 2, 2%Z); (2, 3, (-2)%Z);
     (3, 0, 3%Z); (3, 1, (-3)%Z); (3, 2, 1%Z); (3, 3, (-1)%Z)].

Definition mk_links (xs : list (chan * (option nat * nat))) : @links W :=
  map (fun e => (fst e, (fst (snd e), snd (snd e), []))) xs.

Definition batch2d_chan_list : list (chan * (option nat * nat)) :=
  flat_map (fun e => map (fun y => (lift_chan y (fst e), snd e)) (seq 0 32)) row2d_chan_list.

Lemma row2d_channels_eq : forall v,
  kernel_channels (fft2d_kernel v) row2d_sites = Some (mk_links row2d_chan_list).
Proof. intros []; vm_compute; reflexivity. Qed.

Lemma batch2d_channels_eq : forall v,
  kernel_channels (fft2d_batch_kernel 32 v) batch2d_sites = Some (mk_links batch2d_chan_list).
Proof. intros []; vm_compute; reflexivity. Qed.

Lemma lookup_NoDup_in : forall (ls : @links W) c l, NoDup (map fst ls) ->
  lookup c ls = Some l <-> In (c, l) ls.
Proof.
  induction ls as [|[c' l'] rest IH]; intros c l Hnd; cbn [lookup map fst snd In] in *;
    [split; [discriminate | intros []]|].
  inversion Hnd as [|? ? Hni Hnd']; subst.
  destruct (chan_eqb c c') eqn:Ec.
  - apply chan_eqb_true in Ec; subst c'; split.
    + intros H; injection H as <-; left; reflexivity.
    + intros [H|H]; [injection H as <-; reflexivity | exfalso; apply Hni; apply in_map_iff; exists (c, l); auto].
  - split.
    + intros H; right; apply (proj1 (IH c l Hnd') H).
    + intros [H|H]; [injection H as -> _; rewrite chan_eqb_refl in Ec; discriminate | apply (proj2 (IH c l Hnd') H)].
Qed.

Lemma lookup_NoDup_none : forall (ls : @links W) c, NoDup (map fst ls) ->
  lookup c ls = None <-> ~ In c (map fst ls).
Proof.
  intros ls c Hnd; split; intros H.
  - intros Hi; apply in_map_iff in Hi as [[c' l'] [Hc Hi]]; cbn [fst] in Hc; subst c'.
    rewrite (proj2 (lookup_NoDup_in ls c l' Hnd) Hi) in H; discriminate.
  - destruct (lookup c ls) as [l|] eqn:E; [|reflexivity].
    exfalso; apply H; apply in_map_iff; exists (c, l); split; [reflexivity | apply (proj1 (lookup_NoDup_in ls c l Hnd) E)].
Qed.

Lemma NoDup_row2d_chans : NoDup (map fst row2d_chan_list).
Proof.
  unfold row2d_chan_list; vm_compute; repeat constructor; simpl; intuition discriminate.
Qed.

Lemma NoDup_batch2d_chans : NoDup (map fst batch2d_chan_list).
Proof.
  unfold batch2d_chan_list.
  assert (H : forall xs, NoDup (map fst xs) ->
    NoDup (map fst (flat_map (fun e : chan * (option nat * nat) => map (fun y => (lift_chan y (fst e), snd e)) (seq 0 32)) xs))).
  { induction xs as [|[c v] rest IH]; intros Hnd; [constructor|].
    cbn [flat_map map fst] in Hnd |- *; inversion Hnd as [|? ? Hni Hnd']; subst.
    rewrite map_app, map_map; cbn [fst].
    apply NoDup_app_disj; [| apply IH; exact Hnd' |].
    - apply NoDup_map_inj_on; [apply seq_NoDup|].
      intros y1 y2 Hy1 Hy2 Heq; rewrite in_seq in Hy1, Hy2.
      destruct (lift_chan_inj y1 y2 c c ltac:(lia) ltac:(lia) Heq); assumption.
    - intros x H1 H2; apply in_map_iff in H1 as [y1 [<- Hy1]]; rewrite in_seq in Hy1.
      apply in_map_iff in H2 as [[c' v'] [Hfst Hin]]; cbn [fst] in Hfst; subst c'.
      apply in_flat_map in Hin as [[c2 v2] [Hin2 Hinm]].
      apply in_map_iff in Hinm as [y2 [Heq Hy2]]; rewrite in_seq in Hy2; injection Heq as Heq _.
      destruct (lift_chan_inj y2 y1 c2 c ltac:(lia) ltac:(lia) Heq) as [_ Hcc]; subst c2.
      apply Hni; apply in_map_iff; exists (c, v2); auto. }
  exact (H _ NoDup_row2d_chans).
Qed.

Lemma map_fst_mk_links : forall xs, map fst (mk_links xs) = map fst xs.
Proof. intros xs; unfold mk_links; rewrite map_map; reflexivity. Qed.

Lemma batch2d_links_lookup : forall y c, y < 32 ->
  lookup (lift_chan y c) (mk_links batch2d_chan_list) = lookup c (mk_links row2d_chan_list).
Proof.
  intros y c Hy.
  assert (Hnd_r : NoDup (map fst (mk_links row2d_chan_list))) by (rewrite map_fst_mk_links; exact NoDup_row2d_chans).
  assert (Hnd_b : NoDup (map fst (mk_links batch2d_chan_list))) by (rewrite map_fst_mk_links; exact NoDup_batch2d_chans).
  destruct (lookup c (mk_links row2d_chan_list)) as [l|] eqn:Hr.
  - apply (proj1 (lookup_NoDup_in _ _ _ Hnd_r)) in Hr.
    apply (proj2 (lookup_NoDup_in _ _ _ Hnd_b)).
    unfold mk_links in Hr |- *; apply in_map_iff in Hr as [[c0 [e0 s0]] [Heq Hin]]; cbn [fst snd] in Heq; injection Heq as -> <-.
    apply in_map_iff; exists (lift_chan y c, (e0, s0)); split; [reflexivity|].
    unfold batch2d_chan_list; apply in_flat_map; exists (c, (e0, s0)); split; [exact Hin|].
    apply in_map_iff; exists y; split; [reflexivity | apply in_seq; lia].
  - apply (proj1 (lookup_NoDup_none _ _ Hnd_r)) in Hr.
    apply (proj2 (lookup_NoDup_none _ _ Hnd_b)); intros Hi; apply Hr.
    rewrite map_fst_mk_links in Hi |- *; apply in_map_iff in Hi as [[c' v'] [Hfst Hin]]; cbn [fst] in Hfst; subst c'.
    unfold batch2d_chan_list in Hin; apply in_flat_map in Hin as [[c2 v2] [Hin2 Hinm]].
    apply in_map_iff in Hinm as [y2 [Heq Hy2]]; rewrite in_seq in Hy2; injection Heq as Heq _.
    destruct (lift_chan_inj y2 y c2 c ltac:(lia) Hy Heq) as [_ ->].
    apply in_map_iff; exists (c, v2); auto.
Qed.

Lemma batch2d_links_Forall :
  Forall (fun e => exists y c, y < 32 /\ fst e = lift_chan y c /\
                               lookup c (mk_links row2d_chan_list) = Some (snd e))
    (mk_links batch2d_chan_list).
Proof.
  assert (Hnd_r : NoDup (map fst (mk_links row2d_chan_list))) by (rewrite map_fst_mk_links; exact NoDup_row2d_chans).
  apply Forall_forall; intros e He; unfold mk_links in He; apply in_map_iff in He as [[c' [e0 s0]] [<- Hin]].
  unfold batch2d_chan_list in Hin; apply in_flat_map in Hin as [[c0 v0] [Hin0 Hinm]].
  apply in_map_iff in Hinm as [y [Heq Hy]]; rewrite in_seq in Hy; injection Heq as <- <-.
  exists y, c0; cbn [fst snd]; repeat split; [lia |].
  apply (proj2 (lookup_NoDup_in _ _ _ Hnd_r)); unfold mk_links; apply in_map_iff; exists (c0, v0); split; [reflexivity | exact Hin0].
Qed.

Lemma traverse_map_some : forall {A B} (g : A -> option B) (h : A -> B) xs,
  (forall x, In x xs -> g x = Some (h x)) -> traverse g xs = Some (map h xs).
Proof.
  intros A B g h xs; induction xs as [|x rest IH]; intros H; [reflexivity|].
  cbn [traverse map]; rewrite (H x (or_introl eq_refl)), (IH (fun y Hy => H y (or_intror Hy))); reflexivity.
Qed.

Lemma numbered_batch2d_sites :
  numbered batch2d_sites = flat_map (fun p => map (fun y => (32 * p + y, (p, y))) (seq 0 32)) (seq 0 4).
Proof. vm_compute; reflexivity. Qed.

Lemma batch2d_row_codes : forall v,
  exists cs, List.length cs = 4 /\
    forall p, p < 4 -> site_code (fft2d_kernel v) row2d_sites (p, 0) p = Some (nth p cs []).
Proof.
  intros v; exists (map (fun p => match site_code (fft2d_kernel v) row2d_sites (p, 0) p with Some c => c | None => [] end) (seq 0 4)).
  split; [reflexivity|].
  intros p Hp; destruct v, p as [|[|[|[|p]]]]; try lia; vm_compute; reflexivity.
Qed.

Lemma batch2d_initial_rel : forall v (f : @fabric W),
  exists S0 R0,
    initial (fft2d_batch_kernel 32 v) f = Some S0 /\
    (forall y, y < 32 -> initial (fft2d_kernel v) (fun x _ => f x y) = Some (R0 y) /\
                         List.length (fst (R0 y)) = 4) /\
    batch_rel R0 S0.
Proof.
  intros v f.
  destruct (batch2d_row_codes v) as [cs [Hcs Hcode]].
  assert (Hok_b : kernel_ok (fft2d_batch_kernel 32 v) = true) by (destruct v; vm_compute; reflexivity).
  assert (Hok_r : kernel_ok (fft2d_kernel v) = true) by (destruct v; vm_compute; reflexivity).
  assert (Hpl_b : place_sites (fft2d_batch_kernel 32 v) = batch2d_sites) by (destruct v; vm_compute; reflexivity).
  assert (Hpl_r : place_sites (fft2d_kernel v) = row2d_sites) by (destruct v; vm_compute; reflexivity).
  set (pes_b := flat_map (fun p => map (fun y => (map (lift_op y) (nth p cs []), f p y)) (seq 0 32)) (seq 0 4)).
  set (S0 := (pes_b, mk_links batch2d_chan_list)).
  set (R0 := fun y => (map (fun p => (nth p cs [], f p y)) (seq 0 4), mk_links row2d_chan_list)).
  exists S0, R0; split; [| split; [intros y Hy; split | split; [| split; [| split]]]].
  - unfold initial; rewrite Hok_b, Hpl_b, batch2d_channels_eq, numbered_batch2d_sites.
    rewrite (traverse_map_some _ (fun ip =>
      (map (lift_op (snd (snd ip))) (nth (fst (snd ip)) cs []), f (fst (snd ip)) (snd (snd ip))))).
    + cbn [obind option_map]; unfold S0, pes_b; f_equal; f_equal.
    + intros [idx [p y]] Hin; apply in_flat_map in Hin as [p0 [Hp0 Hinm]]; rewrite in_seq in Hp0.
      apply in_map_iff in Hinm as [y0 [Heq Hy0]]; rewrite in_seq in Hy0; injection Heq as <- <- <-.
      cbn [fst snd]; rewrite batch2d_site_code by lia; rewrite Hcode by lia; reflexivity.
  - unfold initial; rewrite Hok_r, Hpl_r, row2d_channels_eq.
    change (numbered row2d_sites) with [(0, (0, 0)); (1, (1, 0)); (2, (2, 0)); (3, (3, 0))].
    cbn [traverse fst snd]; rewrite (Hcode 0 ltac:(lia)), (Hcode 1 ltac:(lia)), (Hcode 2 ltac:(lia)), (Hcode 3 ltac:(lia)).
    reflexivity.
  - unfold R0; reflexivity.
  - unfold S0, pes_b; cbn [fst]; change (seq 0 4) with [0; 1; 2; 3]; cbn [flat_map]; rewrite !length_app, !length_map, !length_seq; reflexivity.
  - intros p y Hp Hy; unfold S0, R0, pes_b; cbn [fst].
    rewrite nth_error_map_seq by exact Hp; cbn [option_map lift_pe fst snd].
    exact (nth_error_4blocks (fun p' y' => (map (lift_op y') (nth p' cs []), f p' y')) p y Hp Hy).
  - intros y c Hy; exact (batch2d_links_lookup y c Hy).
  - exact batch2d_links_Forall.
Qed.

Definition combine_row_views (views : nat -> list (list W)) : list (list W) :=
  flat_map (fun p => map (fun y => nth p (views y) []) (seq 0 32)) (seq 0 4) ++
  flat_map (fun p => map (fun y => nth (4 + p) (views y) []) (seq 0 32)) (seq 0 4).

Lemma list_eq_nth_error : forall {A} (l1 l2 : list A),
  List.length l1 = List.length l2 ->
  (forall k, k < List.length l1 -> nth_error l1 k = nth_error l2 k) ->
  l1 = l2.
Proof.
  intros A l1; induction l1 as [|a l1 IH]; intros [|b l2] Hlen Hnth; cbn [List.length] in *;
    try lia; [reflexivity|].
  pose proof (Hnth 0 ltac:(lia)) as H0; cbn [nth_error] in H0; injection H0 as ->.
  f_equal; apply IH; [lia | intros k Hk; exact (Hnth (S k) ltac:(lia))].
Qed.

Lemma nth_error_combine_block : forall (g : nat -> nat -> list W) p y,
  p < 4 -> y < 32 ->
  nth_error (flat_map (fun p' => map (fun y' => g p' y') (seq 0 32)) (seq 0 4)) (32 * p + y) = Some (g p y).
Proof. intros g p y Hp Hy; exact (nth_error_4blocks g p y Hp Hy). Qed.

Lemma batch2d_host_fields : forall v (pes : list (@pe_state W)),
  host_view (fft2d_batch_kernel 32 v) pes =
  map (fun st : @pe_state W => map (snd st (named "x")) (seq 0 8)) pes ++
  map (fun st : @pe_state W => map (snd st (named "f_twiddle")) (seq 0 4)) pes.
Proof.
  intros [] pes; unfold host_view;
    replace (kernel_fields _) with [buffer "x" 8 true; buffer "f_twiddle" 4 true; buffer "xaux" 4 false; buffer "tx" 2 false; buffer "rx" 2 false] by (vm_compute; reflexivity);
    cbn [flat_map external field_id field_length find buffer ident nlit int id_eqb name String.eqb Ascii.eqb Bool.eqb version Nat.eqb nat_literal Z.leb Z.to_nat Pos.to_nat Pos.iter_op Nat.add app];
    rewrite app_nil_r; reflexivity.
Qed.

Lemma row2d_host_fields : forall v (pes : list (@pe_state W)),
  host_view (fft2d_kernel v) pes =
  map (fun st : @pe_state W => map (snd st (named "x")) (seq 0 8)) pes ++
  map (fun st : @pe_state W => map (snd st (named "f_twiddle")) (seq 0 4)) pes.
Proof.
  intros [] pes; unfold host_view;
    replace (kernel_fields _) with [buffer "x" 8 true; buffer "f_twiddle" 4 true; buffer "xaux" 4 false; buffer "tx" 2 false; buffer "rx" 2 false] by (vm_compute; reflexivity);
    cbn [flat_map external field_id field_length find buffer ident nlit int id_eqb name String.eqb Ascii.eqb Bool.eqb version Nat.eqb nat_literal Z.leb Z.to_nat Pos.to_nat Pos.iter_op Nat.add app];
    rewrite app_nil_r; reflexivity.
Qed.

Lemma batch2d_view : forall v (f : @fabric W),
  run_view (fft2d_batch_kernel 32 v) f =
  Some (combine_row_views (fun y =>
    match run_view (fft2d_kernel v) (fun x _ => f x y) with
    | Some r => r
    | None => []
    end)).
Proof.
  intros v f.
  destruct (batch2d_initial_rel v f) as (S0 & R0 & Hinit_b & Hinit_r & Hrel0).
  assert (Hin : In (fft2d_kernel v) fft_kernels).
  { destruct v; unfold fft_kernels, fft2d_baseline, fft2d_fused; cbn [In]; auto 7. }
  assert (Hrow_fin : forall y, y < 32 ->
    exists s_fin n, run_with one (fft2d_kernel v) (fun x _ => f x y) = Some s_fin /\
      nsteps one n (R0 y) s_fin /\ finished s_fin = true /\ List.length (fst s_fin) = 4).
  { intros y Hy.
    pose proof (proj1 (forallb_forall _ _) (fft_kernels_succeed wadd wsub wmul wfma wneg (fun x _ => f x y))
      (fft2d_kernel v) Hin) as Hs; cbv beta in Hs.
    unfold FftProofs.run_view, FftProofs.run_with in Hs |- *.
    destruct (Hinit_r y Hy) as [Hi Hlen]; rewrite Hi in Hs |- *; cbn [obind option_map] in Hs |- *.
    set (sf := rounds one (S (pending (fst (R0 y)))) (R0 y)) in *.
    destruct (finished sf) eqn:Hf; [|discriminate].
    destruct (rounds_sound wadd wsub wmul wfma wneg one (S (pending (fst (R0 y)))) (R0 y)) as [n Hn]; fold sf in Hn.
    assert (Hlenf : List.length (fst sf) = 4).
    { clear -Hn Hlen; induction Hn as [s | n s i s' t Hst _ IH]; [exact Hlen | apply IH; rewrite (mstep_length one _ _ i Hst); exact Hlen]. }
    exists sf, n; repeat split; assumption. }
  set (R1 := fun y => rounds one (S (pending (fst (R0 y)))) (R0 y)).
  assert (HR1 : forall y, y < 32 ->
    run_with one (fft2d_kernel v) (fun x _ => f x y) = Some (R1 y) /\
    (exists n, nsteps one n (R0 y) (R1 y)) /\ finished (R1 y) = true /\ List.length (fst (R1 y)) = 4).
  { intros y Hy; destruct (Hrow_fin y Hy) as (sf & n & Hrw & Hn & Hf & Hl).
    unfold FftProofs.run_with in Hrw; destruct (Hinit_r y Hy) as [Hi _]; rewrite Hi in Hrw; cbn [obind] in Hrw.
    fold (R1 y) in Hrw; destruct (finished (R1 y)) eqn:E; [|discriminate]; injection Hrw as Hsf; subst sf.
    split; [unfold FftProofs.run_with; rewrite Hi; cbn [obind]; fold (R1 y); rewrite E; reflexivity | split; [exists n; exact Hn | split; [reflexivity | exact Hl]]]. }
  destruct (batch_rel_run_rows 32 R0 R1 S0 (le_n 32) (fun y Hy => proj2 (Hinit_r y Hy))
    (fun y Hy => proj1 (proj2 (HR1 y Hy))) Hrel0) as (N & S1 & HN & Hrel1).
  assert (Hrel1' : batch_rel R1 S1).
  { eapply batch_rel_ext; [|exact Hrel1]; intros y Hy; cbv beta; replace (Nat.ltb y 32) with true by (symmetry; apply Nat.ltb_lt; exact Hy); reflexivity. }
  assert (HfinS1 : finished S1 = true) by (apply (batch_rel_finished R1 S1 Hrel1'); intros y Hy; exact (proj1 (proj2 (proj2 (HR1 y Hy))))).
  unfold FftProofs.run_view; rewrite (run_with_of_finished (fft2d_batch_kernel 32 v) f S0 N S1 Hinit_b HN HfinS1).
  cbn [option_map]; apply f_equal; rewrite batch2d_host_fields; unfold combine_row_views.
  destruct Hrel1' as (HlenS1 & HpeS1 & _ & _).
  assert (Hblock : forall (fld : identifier) (sz : nat) (off : nat),
    (off = 0 /\ fld = named "x" /\ sz = 8 \/ off = 4 /\ fld = named "f_twiddle" /\ sz = 4) ->
    map (fun st : @pe_state W => map (snd st fld) (seq 0 sz)) (fst S1) =
    flat_map (fun p => map (fun y => nth (off + p)
      (match option_map (fun s => host_view (fft2d_kernel v) (fst s))
               (run_with one (fft2d_kernel v) (fun x _ => f x y)) with
       | Some r => r | None => [] end) []) (seq 0 32)) (seq 0 4)).
  { intros fld sz off Hcase.
    apply list_eq_nth_error.
    - rewrite length_map, HlenS1; change (seq 0 4) with [0; 1; 2; 3]; cbn [flat_map]; rewrite !length_app, !length_map, !length_seq; reflexivity.
    - intros k Hk; rewrite length_map, HlenS1 in Hk.
      set (p := k / 32); set (y := k mod 32).
      assert (Hp : p < 4) by (unfold p; apply Nat.Div0.div_lt_upper_bound; lia).
      assert (Hy : y < 32) by (unfold y; apply Nat.mod_upper_bound; lia).
      assert (Hk' : k = 32 * p + y) by (unfold p, y; exact (Nat.div_mod_eq k 32)).
      rewrite Hk', nth_error_map, (HpeS1 p y Hp Hy), nth_error_combine_block by assumption.
      destruct (HR1 y Hy) as (Hrw & _ & _ & HlenR1).
      rewrite Hrw; cbn [option_map]; rewrite row2d_host_fields.
      destruct (nth_error (fst (R1 y)) p) as [[c m]|] eqn:Np;
        [|exfalso; apply (proj2 (nth_error_Some (fst (R1 y)) p)); [lia | exact Np]].
      cbn [option_map lift_pe fst snd]; f_equal.
      destruct Hcase as [[-> [-> ->]] | [-> [-> ->]]].
      + rewrite Nat.add_0_l, app_nth1 by (rewrite length_map, HlenR1; lia).
        symmetry; eapply nth_error_nth; rewrite nth_error_map, Np; reflexivity.
      + rewrite app_nth2 by (rewrite length_map, HlenR1; lia); rewrite length_map, HlenR1, Nat.add_sub_swap, Nat.sub_diag, Nat.add_0_l by lia.
        symmetry; eapply nth_error_nth; rewrite nth_error_map, Np; reflexivity. }
  f_equal; [apply (Hblock (named "x") 8 0); left; auto | apply (Hblock (named "f_twiddle") 4 4); right; auto].
Qed.
End Batch2DStructure.

(** Element projections of a host view; equalities move through them by head
    matching only, without reducing the symbolic list elements. *)
Definition first_of {A} (o : option (list (list A))) : list A :=
  match o with Some (l :: _) => l | _ => [] end.
Definition second_of {A} (o : option (list (list A))) : list A :=
  match o with Some (_ :: l :: _) => l | _ => [] end.

Section BatchMachine.
Context {V : Type}.
Variables vadd vsub vmul : V -> V -> V.
Variable vfma : V -> V -> V -> V.
Variable vneg : V -> V.
Local Notation run := (run_view vadd vsub vmul vfma vneg).
Local Notation step := (batch_step vadd vsub vmul vfma vneg).

Lemma batch_step_equivalent : forall m,
  map (step Baseline m (named "x")) (seq 0 16) = map (step Fused m (named "x")) (seq 0 16) /\
  map (step Baseline m (named "f_twiddle")) (seq 0 8) =
  map (step Fused m (named "f_twiddle")) (seq 0 8).
Proof.
  intros m.
  pose proof (fft1d_8_equivalent vadd vsub vmul vfma vneg (fun _ _ => m)) as E.
  unfold fft1d_8_baseline, fft1d_8_fused in E.
  rewrite !single_view_step in E.
  split; [exact (f_equal first_of E) | exact (f_equal second_of E)].
Qed.

Theorem fft1d_8_batch_equivalent : forall f,
  run fft1d_8_batch_baseline f = run fft1d_8_batch_fused f.
Proof.
  intros f; unfold fft1d_8_batch_baseline, fft1d_8_batch_fused.
  rewrite !batch_view.
  apply (f_equal Some); apply (f_equal2 (@app _)); apply map_ext; intros p.
  - exact (proj1 (batch_step_equivalent (f (fst p) (snd p)))).
  - exact (proj2 (batch_step_equivalent (f (fst p) (snd p)))).
Qed.

Theorem fft2d_batch_equivalent : forall f,
  run fft2d_batch_baseline f = run fft2d_batch_fused f.
Proof.
  intros f; unfold fft2d_batch_baseline, fft2d_batch_fused.
  rewrite !batch2d_view; apply (f_equal Some); unfold combine_row_views.
  apply (f_equal2 (@app _)); apply flat_map_ext; intros p; apply map_ext; intros y;
    apply (f_equal (fun o => nth _ (match o with Some r => r | None => [] end) []));
    exact (fft2d_equivalent vadd vsub vmul vfma vneg (fun x _ => f x y)).
Qed.

(** Both 128-PE kernels finish, so the equalities hold for every schedule and
    all capacities of at least 1. *)
Lemma fft2d_batch_succeeds : forall f, succeeds (run fft2d_batch_baseline f) = true.
Proof. intros f; unfold fft2d_batch_baseline; rewrite batch2d_view; reflexivity. Qed.

Corollary fft_batch_equivalent_any_schedule : forall f cap cap' a b,
  (forall c, 1 <= cap c) -> (forall c, 1 <= cap' c) ->
  (outcome vadd vsub vmul vfma vneg cap fft1d_8_batch_baseline f a ->
   outcome vadd vsub vmul vfma vneg cap' fft1d_8_batch_fused f b -> a = b) /\
  (outcome vadd vsub vmul vfma vneg cap fft2d_batch_baseline f a ->
   outcome vadd vsub vmul vfma vneg cap' fft2d_batch_fused f b -> a = b).
Proof.
  intros f cap cap' a b Hc Hc'; split; intros Ha Hb.
  - pose proof (batch_view vadd vsub vmul vfma vneg Baseline f) as E.
    refine (outcomes_agree vadd vsub vmul vfma vneg fft1d_8_batch_baseline fft1d_8_batch_fused
      f _ cap cap' E _ Hc Hc' a b Ha Hb).
    rewrite <- fft1d_8_batch_equivalent; exact E.
  - pose proof (fft2d_batch_succeeds f) as S; revert S.
    destruct (run fft2d_batch_baseline f) as [r|] eqn:E; intros S; [|cbn in S; discriminate S].
    refine (outcomes_agree vadd vsub vmul vfma vneg fft2d_batch_baseline fft2d_batch_fused
      f r cap cap' E _ Hc Hc' a b Ha Hb).
    rewrite <- fft2d_batch_equivalent; exact E.
Qed.
End BatchMachine.

Section BatchIEEE754.
Local Notation f32 fma :=
  (run_view (lifted_bin Plus) (lifted_bin Minus) (lifted_bin Times) fma lifted_neg).

Corollary fft1d_8_batch_f32_equivalent : forall f,
  f32 fused_fma fft1d_8_batch_baseline f = f32 fused_fma fft1d_8_batch_fused f /\
  f32 split_fma fft1d_8_batch_baseline f = f32 split_fma fft1d_8_batch_fused f.
Proof. intros f; split; apply fft1d_8_batch_equivalent. Qed.

Corollary fft2d_batch_f32_equivalent : forall f,
  f32 fused_fma fft2d_batch_baseline f = f32 fused_fma fft2d_batch_fused f /\
  f32 split_fma fft2d_batch_baseline f = f32 split_fma fft2d_batch_fused f.
Proof. intros f; split; apply fft2d_batch_equivalent. Qed.
End BatchIEEE754.

Section BatchDFT.
Variable R : Type.
Variables r0 r1 : R.
Variables radd rmul rsub : R -> R -> R.
Variable ropp : R -> R.
Hypothesis Rth : ring_theory r0 r1 radd rmul rsub ropp eq.
Variable s : R.
Hypothesis H2s2 : radd (rmul s s) (rmul s s) = r1.
Local Notation tw := (twiddles8 R r0 r1 ropp s).
Local Notation step := (batch_step radd rsub rmul (rfma R radd rmul) ropp).

Lemma batch_step_dft : forall v (m : @store R),
  map (step v (load_twiddles R r0 tw (fun _ _ => m) 0 0) (named "x")) (seq 0 16) =
    dft8_flat R r0 r1 radd rmul rsub ropp s (vec R m) /\
  map (step v (load_twiddles R r0 tw (fun _ _ => m) 0 0) (named "f_twiddle")) (seq 0 8) = tw.
Proof.
  intros v m.
  pose proof (fft1d_8_computes_dft R r0 r1 radd rmul rsub ropp Rth s H2s2 v (fun _ _ => m)) as E.
  rewrite single_view_step in E.
  split; [exact (f_equal first_of E) | exact (f_equal second_of E)].
Qed.

(** Every PE of the 16x8 batch returns the 8-point DFT of its own vector, and
    every PE's twiddle table comes back unchanged. *)
Theorem fft1d_8_batch_computes_dft : forall v (f : @fabric R),
  run_view radd rsub rmul (rfma R radd rmul) ropp (fft1d_batch_kernel 8 16 8 v)
    (load_twiddles R r0 tw f) =
  Some (map (fun p => dft8_flat R r0 r1 radd rmul rsub ropp s (vec R (f (fst p) (snd p))))
            batch_sites ++ repeat tw 128).
Proof.
  intros v f; rewrite batch_view.
  apply (f_equal Some); apply (f_equal2 (@app _)).
  - apply map_ext; intros p.
    exact (proj1 (batch_step_dft v (f (fst p) (snd p)))).
  - transitivity (map (fun _ : nat * nat => tw) batch_sites).
    + apply map_ext; intros p.
      exact (proj2 (batch_step_dft v (f (fst p) (snd p)))).
    + rewrite map_const; reflexivity.
Qed.

Corollary fft1d_8_batch_dft_any_schedule : forall v f cap r, (forall c, 1 <= cap c) ->
  outcome radd rsub rmul (rfma R radd rmul) ropp cap (fft1d_batch_kernel 8 16 8 v)
    (load_twiddles R r0 tw f) r ->
  r = map (fun p => dft8_flat R r0 r1 radd rmul rsub ropp s (vec R (f (fst p) (snd p))))
        batch_sites ++ repeat tw 128.
Proof.
  intros v f cap r Hcap H.
  exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft1d_8_batch_computes_dft v f) cap Hcap r) H).
Qed.
End BatchDFT.

Section Batch2DDFT.
Variable R : Type.
Variables r0 r1 : R.
Variables radd rmul rsub : R -> R -> R.
Variable ropp : R -> R.
Hypothesis Rth : ring_theory r0 r1 radd rmul rsub ropp eq.
Local Notation tw4 := (twiddles4 R r0 r1).

(** Every row y of the 4x32 batch returns the 2D DFT of its own 4x4 matrix
    (PE (kc, y) holds column kc of row y's 2D DFT), and every PE's twiddle
    table comes back unchanged. *)
Theorem fft2d_batch_computes_dft2d : forall v (f : @fabric R),
  run_view radd rsub rmul (rfma R radd rmul) ropp (fft2d_batch_kernel 32 v)
    (load_twiddles R r0 tw4 f) =
  Some (flat_map (fun kc =>
          map (fun y => flat_map (fun kr =>
            [fst (dft2d R r0 r1 radd rmul rsub ropp (fun r c => vec R (f r y) c) kr kc);
             snd (dft2d R r0 r1 radd rmul rsub ropp (fun r c => vec R (f r y) c) kr kc)]) (seq 0 4))
          (seq 0 32)) (seq 0 4) ++
        repeat tw4 128).
Proof.
  intros v f; rewrite batch2d_view; apply (f_equal Some); unfold combine_row_views.
  apply (f_equal2 (@app _)).
  - change (seq 0 4) with [0; 1; 2; 3]; cbn [flat_map].
    repeat apply (f_equal2 (@app _)); try reflexivity; apply map_ext; intros y;
      change (fun x _ : nat => load_twiddles R r0 tw4 f x y) with (load_twiddles R r0 tw4 (fun x _ => f x y));
      rewrite (fft2d_computes_dft2d R r0 r1 radd rmul rsub ropp Rth v (fun x _ => f x y));
      reflexivity.
  - change (seq 0 4) with [0; 1; 2; 3]; cbn [flat_map].
    assert (Htw : forall p, p < 4 ->
      map (fun y => nth (4 + p)
        match run_view radd rsub rmul (rfma R radd rmul) ropp (fft2d_kernel v)
                (fun x _ : nat => load_twiddles R r0 tw4 f x y) with
        | Some r => r | None => [] end []) (seq 0 32) = repeat tw4 32).
    { intros p Hp; transitivity (map (fun _ : nat => tw4) (seq 0 32)); [|rewrite map_const; reflexivity].
      apply map_ext; intros y;
        change (fun x _ : nat => load_twiddles R r0 tw4 f x y) with (load_twiddles R r0 tw4 (fun x _ => f x y));
        rewrite (fft2d_computes_dft2d R r0 r1 radd rmul rsub ropp Rth v (fun x _ => f x y));
        destruct p as [|[|[|[|p]]]]; try lia; reflexivity. }
    rewrite (Htw 0 ltac:(lia)), (Htw 1 ltac:(lia)), (Htw 2 ltac:(lia)), (Htw 3 ltac:(lia)); reflexivity.
Qed.

Corollary fft2d_batch_dft_any_schedule : forall v f cap r, (forall c, 1 <= cap c) ->
  outcome radd rsub rmul (rfma R radd rmul) ropp cap (fft2d_batch_kernel 32 v)
    (load_twiddles R r0 tw4 f) r ->
  r = flat_map (fun kc =>
        map (fun y => flat_map (fun kr =>
          [fst (dft2d R r0 r1 radd rmul rsub ropp (fun r c => vec R (f r y) c) kr kc);
           snd (dft2d R r0 r1 radd rmul rsub ropp (fun r c => vec R (f r y) c) kr kc)]) (seq 0 4))
        (seq 0 32)) (seq 0 4) ++
      repeat tw4 128.
Proof.
  intros v f cap r Hcap H.
  exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft2d_batch_computes_dft2d v f) cap Hcap r) H).
Qed.
End Batch2DDFT.

Print Assumptions fft_batch_equivalent_any_schedule.
Print Assumptions fft1d_8_batch_f32_equivalent.
Print Assumptions fft2d_batch_f32_equivalent.
Print Assumptions fft1d_8_batch_dft_any_schedule.
Print Assumptions fft2d_batch_dft_any_schedule.
