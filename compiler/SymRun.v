From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Proving standalone job specifications by one symbolic run

    [std_valid grid abi correct] is the standard [valid] statement of a
    standalone [JOB_SPEC]: for all real inputs [u] and arbitrary scratch, the
    phase schedule runs to completion, every PE runs all of its tasks, every
    channel drains, and the observable memory satisfies [correct]; no PE
    outside the grid has tasks, and the kernel is race- and deadlock-free.
    Input and InOut fields start as [u p "field" i] on the PEs inside the
    field's upload rectangle (the whole grid by default); every other cell,
    including those outside the rectangle, is scratch.

    [std_valid_intro] reduces it to

    - [checks grid abi k sched = true], one closed computation: close it with
      [vm_compute; reflexivity];
    - [correct u ms] for every memory [ms] that agrees with the symbolic run
      interpreted at [u], i.e. one real equation per observed cell.

    The kernel is executed once on symbolic values ([sym]): each input cell is
    a leaf [SU p "field" i], scratch a leaf [SIn p f i]. The run transfers to
    every real input ([run_phased_hom]), so only the final equations involve
    reals, and they hold for any association order (close them with [ring]).

    Typical proof (see [sym_cells] and [cells_eq] below):
<<
apply SymRun.std_valid_intro; [vm_compute; reflexivity|].
intros u S ms H. unfold correct, cells. (* intros/case-split finite indices *)
rewrite !H. SymRun.sym_cells. (* unfold tab/rsum/atPE; cbn *) SymRun.cells_eq.
>>
*)

Module SymRun.
#[local] Existing Instance JobSpec.real_ops.

(** ** Induction on statements, including nested bodies *)
Definition children (s : statement) : list statement :=
  match s with
  | Foreach _ _ _ _ body _ | Map _ _ body _ | For _ _ body | Async body _ => body
  | _ => []
  end.
Section StmtInd.
Variable P : statement -> Prop.
Fixpoint all_stmts (l : list statement) : Prop :=
  match l with [] => True | s :: r => P s /\ all_stmts r end.
Hypothesis IH : forall s, all_stmts (children s) -> P s.
Fixpoint stmt_ind' (s : statement) : P s :=
  IH s (match s return all_stmts (children s) with
        | Foreach _ _ _ _ body _ | Map _ _ body _ | For _ _ body | Async body _ =>
            (fix go (l : list statement) : all_stmts l :=
               match l with [] => I | x :: r => conj (stmt_ind' x) (go r) end) body
        | _ => I
        end).
End StmtInd.

Lemma exec_for {V} `{data_ops V} t e ty k r body (st : @state V) :
  exec t e (For [Typed ty k] [r] body) st =
  match range_values (mem st) e r with
  | Some zs => iter_loop (exec_list t body) e k None zs st
  | None => None
  end.
Proof. reflexivity. Qed.
Lemma exec_async {V} `{data_ops V} t e body d (st : @state V) :
  exec t e (Async body d) st = exec_list t body e st.
Proof. reflexivity. Qed.


Section Hom.
Context {V W : Type} `{DV : data_ops V} `{DW : data_ops W}.
Variable h : V -> W.
Hypothesis h_binary : forall op x y, h (data_binary op x y) = data_binary op (h x) (h y).
Hypothesis h_literal : forall t l, h (data_literal t l) = data_literal t l.
Hypothesis h_fma : forall x y z, h (data_fma x y z) = data_fma (h x) (h y) (h z).
Hypothesis h_neg : forall x, h (data_neg x) = data_neg (h x).

Definition vmap (v : @val V) : @val W := match v with VZ z => VZ z | VD x => VD (h x) end.
Definition ER (e : @env V) (e' : @env W) := forall i, e' i = option_map vmap (e i).
Definition MR (m : @memory V) (m' : @memory W) := forall a, m' a = map h (m a).
Definition SR (st : @state V) (st' : @state W) :=
  MR (mem st) (mem st') /\ forall c, store st' c = map h (store st c).
Definition orel {A B} (R : A -> B -> Prop) (o : option A) (o' : option B) :=
  match o, o' with Some a, Some b => R a b | None, None => True | _, _ => False end.

Lemma eval_hom m m' e e' : MR m m' -> ER e e' ->
  forall x, eval m' e' x = option_map vmap (eval m e x).
Proof.
  intros Hm He. unfold eval. fix go 1. intros x.
  destruct x as [i|t l|q v|op a|a op b|a c b|a b c|arr ix|lo hi st]; cbn [eval_with].
  - rewrite He. destruct (e i) as [v|]; [reflexivity|]. rewrite Hm.
    destruct (m i) as [|v [|]]; reflexivity.
  - destruct (is_float t); [simpl; rewrite h_literal; reflexivity|destruct l; reflexivity].
  - destruct v; reflexivity.
  - destruct op; cbn [eval_with]; try reflexivity. rewrite (go a).
    fold (@eval V DV m e a). destruct (eval m e a) as [[z|d]|]; cbn; [reflexivity| |reflexivity].
    rewrite h_neg; reflexivity.
  - rewrite (go a), (go b). fold (@eval V DV m e a) (@eval V DV m e b).
    destruct (eval m e a) as [[u|u]|], (eval m e b) as [[w|w]|]; simpl; try reflexivity.
    + destruct (zbinary op u w); reflexivity.
    + rewrite h_binary; reflexivity.
  - rewrite (go c). fold (@eval V DV m e c). destruct (eval m e c) as [[z|z]|]; simpl; try reflexivity.
    destruct (z =? 0)%Z; apply go.
  - rewrite (go a), (go b), (go c).
    fold (@eval V DV m e a) (@eval V DV m e b) (@eval V DV m e c).
    destruct (eval m e a) as [[|]|], (eval m e b) as [[|]|], (eval m e c) as [[|]|];
      simpl; try reflexivity. rewrite h_fma; reflexivity.
  - destruct ix as [|i [|]]; try reflexivity. cbn [eval_with]. rewrite (go i).
    fold (@eval V DV m e i).
    destruct (eval m e i) as [[z|z]|]; simpl; try reflexivity.
    destruct (0 <=? z)%Z; [|reflexivity]. rewrite Hm, nth_error_map.
    destruct (nth_error (m arr) (Z.to_nat z)); reflexivity.
  - reflexivity.
Qed.

Lemma eval_z_hom m m' e e' x : MR m m' -> ER e e' -> eval_z m' e' x = eval_z m e x.
Proof.
  intros Hm He; unfold eval_z; rewrite (eval_hom m m' e e' Hm He).
  destruct (eval m e x) as [[|]|]; reflexivity.
Qed.
Lemma eval_zs_hom m m' e e' xs : MR m m' -> ER e e' -> eval_zs m' e' xs = eval_zs m e xs.
Proof.
  intros Hm He; induction xs as [|x xs IH]; simpl; [reflexivity|].
  rewrite (eval_z_hom m m' e e' x Hm He), IH; reflexivity.
Qed.
Lemma range_values_hom m m' e e' r : MR m m' -> ER e e' -> range_values m' e' r = range_values m e r.
Proof.
  intros Hm He; destruct r; try reflexivity; destruct stop; try reflexivity; unfold range_values.
  rewrite !(eval_z_hom m m' e e' _ Hm He).
  destruct stride; [rewrite (eval_z_hom m m' e e' _ Hm He)|]; reflexivity.
Qed.

Lemma MR_closed : MR (@no_memory V) (@no_memory W).
Proof. intros a; reflexivity. Qed.
Lemma ER_empty : ER (@empty V) (@empty W).
Proof. intros i; reflexivity. Qed.
Lemma eval_z_closed x : @eval_z W _ no_memory empty x = @eval_z V _ no_memory empty x.
Proof. exact (eval_z_hom _ _ _ _ x MR_closed ER_empty). Qed.

Lemma ER_bind e e' i v : ER e e' -> ER (bind e i v) (bind e' i (vmap v)).
Proof. intros He j; unfold bind; destruct (id_dec i j); [reflexivity|apply He]. Qed.
Lemma SR_set_mem st st' a l : SR st st' -> SR (set_mem st a l) (set_mem st' a (map h l)).
Proof.
  intros [Hm Hs]; split; [|exact Hs]. intros b; unfold set_mem; simpl.
  destruct (id_dec a b); [reflexivity|apply Hm].
Qed.
Lemma SR_set_store st st' c l : SR st st' -> SR (set_store st c l) (set_store st' c (map h l)).
Proof.
  intros [Hm Hs]; split; [exact Hm|]. intros d; unfold set_store; simpl.
  destruct (chan_dec c d); [reflexivity|apply Hs].
Qed.

Lemma update_nth_hom l n v : update_nth (map h l) n (h v) = option_map (map h) (update_nth l n v).
Proof.
  revert n; induction l as [|x l IH]; intros [|n]; simpl; try reflexivity.
  rewrite IH; destruct (update_nth l n v); reflexivity.
Qed.

Section Task.
Variables (t : @task V) (t' : @task W).
Hypothesis Tphase : t_phase t' = t_phase t.
Hypothesis Tpe : t_pe t' = t_pe t.
Hypothesis Tstreams : t_streams t' = t_streams t.

Lemma chan_of_hom b m m' e e' : MR m m' -> ER e e' ->
  forall x, chan_of b t' m' e' x = chan_of b t m e x.
Proof.
  intros Hm He x.
  induction x as [s| | | | |a IHa c IHc b' IHb|  | s ix|]; cbn [chan_of]; try reflexivity.
  - rewrite Tstreams, Tphase, Tpe. destruct (find_stream (t_streams t) s) as [[ty i src]|]; [|reflexivity].
    cbn [source]. destruct src; try reflexivity. destruct b; [reflexivity|].
    rewrite !(eval_z_hom m m' e e' _ Hm He); reflexivity.
  - rewrite (eval_z_hom m m' e e' _ Hm He). destruct (eval_z m e c) as [z|]; [|reflexivity].
    destruct (z =? 0)%Z; assumption.
  - rewrite (eval_zs_hom m m' e e' _ Hm He); reflexivity.
Qed.

Lemma payload_hom st st' e e' x : SR st st' -> ER e e' ->
  payload st' e' x = option_map (map h) (payload st e x).
Proof.
  intros [Hm Hs] He. destruct x as [a| | | | | | | |]; unfold payload;
    try (rewrite (eval_hom _ _ _ _ Hm He); destruct (eval (mem st) e _) as [[|]|]; reflexivity).
  rewrite He. destruct (e a) as [[|]|]; simpl; [reflexivity|reflexivity|]. rewrite Hm; reflexivity.
Qed.

Lemma fetch_hom src e e' st st' : ER e e' -> SR st st' ->
  orel (fun r r' => ER (fst r) (fst r') /\ SR (snd r) (snd r')) (fetch src e st) (fetch src e' st').
Proof.
  intros He HS. destruct src as [[x c]|]; simpl; [|split; assumption].
  pose proof HS as [Hm Hs]. rewrite Hs. destruct (store st c) as [|v q]; simpl; [exact I|].
  split; [apply (ER_bind _ _ _ (VD v) He)|apply (SR_set_store _ _ c q HS)].
Qed.

Lemma iter_hom (run : @env V -> @state V -> option (@state V)) (run' : @env W -> @state W -> option (@state W)) :
  (forall e e' st st', ER e e' -> SR st st' -> orel SR (run e st) (run' e' st')) ->
  forall k src zs e e' st st', ER e e' -> SR st st' ->
  orel SR (iter_loop run e k src zs st) (iter_loop run' e' k src zs st').
Proof.
  intros R k src zs; induction zs as [|z zs IH]; intros e e' st st' He HS; simpl; [exact HS|].
  pose proof (fetch_hom src _ _ st st' (ER_bind e e' k (VZ z) He) HS) as F. cbn [vmap] in F.
  destruct (fetch src (bind e k (VZ z)) st) as [[e1 st1]|],
    (fetch src (bind e' k (VZ z)) st') as [[e1' st1']|]; simpl in F; try contradiction; [|exact I].
  destruct F as [F1 F2]. specialize (R _ _ _ _ F1 F2).
  destruct (run e1 st1), (run' e1' st1'); simpl in R; try contradiction; [|exact I].
  apply IH; [exact He|exact R].
Qed.

Definition PE_hom (s : statement) := forall e e' st st', ER e e' -> SR st st' ->
  orel SR (exec t e s st) (exec t' e' s st').

Lemma exec_list_hom body : all_stmts PE_hom body -> forall e e' st st', ER e e' -> SR st st' ->
  orel SR (exec_list t body e st) (exec_list t' body e' st').
Proof.
  induction body as [|s body IH]; intros Hb e e' st st' He HS; simpl; [exact HS|].
  destruct Hb as [Hs Hb]. specialize (Hs e e' st st' He HS).
  destruct (exec t e s st), (exec t' e' s st'); simpl in Hs; try contradiction; [|exact I].
  apply IH; assumption.
Qed.

Lemma exec_hom : forall s, PE_hom s.
Proof.
  apply stmt_ind'. intros s IH e e' st st' He HS. pose proof HS as [Hm Hs].
  destruct s as [dst src|x c d|dst c d|c d|ids rs el c body d|ids rs body d|ids rs body|body d|d|].
  - destruct dst as [f| | | | | | |a ix|]; cbn [exec]; try exact I.
    + rewrite (He f), (Hm f), (eval_hom _ _ _ _ Hm He src).
      destruct (e f); [exact I|]. destruct (mem st f) as [|v [|]]; try exact I.
      destruct (eval (mem st) e src) as [[|v']|]; try exact I. apply (SR_set_mem _ _ f [v'] HS).
    + destruct ix as [|i [|]]; try exact I.
      rewrite (eval_z_hom _ _ _ _ i Hm He), (eval_hom _ _ _ _ Hm He src).
      destruct (eval_z (mem st) e i) as [z|]; [|exact I].
      destruct (eval (mem st) e src) as [[|v]|]; try exact I.
      cbn [option_map vmap].
      destruct (0 <=? z)%Z; [|exact I]. rewrite Hm, update_nth_hom.
      destruct (update_nth (mem st a) (Z.to_nat z) v); [|exact I]. apply SR_set_mem, HS.
  - cbn [exec]. rewrite (payload_hom _ _ _ _ x HS He), (chan_of_hom _ _ _ _ _ Hm He c).
    destruct (payload st e x) as [vs|]; [|exact I].
    destruct (chan_of true t (mem st) e c) as [ch|]; [|exact I]. cbn [option_map].
    rewrite Hs, <- map_app. apply SR_set_store, HS.
  - destruct dst as [a| | | | | | | |]; cbn [exec]; try exact I.
    rewrite (He a), (chan_of_hom _ _ _ _ _ Hm He c). destruct (e a); [exact I|].
    destruct (chan_of false t (mem st) e c) as [ch|]; [|exact I]. cbn zeta.
    rewrite Hm, Hs, !length_map.
    destruct (Nat.leb (List.length (mem st a)) (List.length (store st ch))); [|exact I].
    rewrite firstn_map, skipn_map. apply SR_set_store, SR_set_mem, HS.
  - exact I.
  - destruct ids as [|[ty k] [|]]; try exact I. destruct rs as [|r [|]]; try exact I.
    destruct el as [ty' x]. rewrite !exec_foreach.
    rewrite (range_values_hom _ _ _ _ r Hm He), (chan_of_hom _ _ _ _ _ Hm He c).
    destruct (range_values (mem st) e r); [|exact I].
    destruct (chan_of false t (mem st) e c); [|exact I].
    apply iter_hom; [|exact He|exact HS]. apply exec_list_hom, IH.
  - destruct ids as [|[ty k] [|]]; try exact I. destruct rs as [|r [|]]; try exact I.
    rewrite !exec_map, (range_values_hom _ _ _ _ r Hm He).
    destruct (range_values (mem st) e r); [|exact I].
    apply iter_hom; [|exact He|exact HS]. apply exec_list_hom, IH.
  - destruct ids as [|[ty k] [|]]; try exact I. destruct rs as [|r [|]]; try exact I.
    rewrite !exec_for, (range_values_hom _ _ _ _ r Hm He).
    destruct (range_values (mem st) e r); [|exact I].
    apply iter_hom; [|exact He|exact HS]. apply exec_list_hom, IH.
  - rewrite !exec_async. apply exec_list_hom; assumption.
  - exact HS.
  - exact HS.
Qed.
End Task.

(** ** Tasks and runs *)
Lemma in_range_hom r z : @in_range W _ r z = @in_range V _ r z.
Proof.
  destruct r as [| | | | | | | |lo [hi|] [st|]]; unfold in_range; rewrite ?eval_z_closed; reflexivity.
Qed.
Lemma in_grid_hom g p : @in_grid W _ g p = @in_grid V _ g p.
Proof. unfold in_grid; rewrite !in_range_hom; reflexivity. Qed.
Lemma computes_at_hom bs p : @computes_at W _ bs p = @computes_at V _ bs p.
Proof.
  induction bs as [|b bs IH]; [reflexivity|]. cbn [computes_at computes_where flat_map].
  destruct b; rewrite ?in_grid_hom; unfold computes_at, computes_where in IH; rewrite IH; reflexivity.
Qed.

Definition TR (tk : @task V) (tk' : @task W) :=
  t_phase tk' = t_phase tk /\ t_pe tk' = t_pe tk /\ t_streams tk' = t_streams tk /\
  t_body tk' = t_body tk /\ ER (t_env tk) (t_env tk').

Lemma coord_env_hom cs p : ER (coord_env cs p) (coord_env cs p).
Proof.
  destruct cs as [|x [|y [|]]]; try apply ER_empty.
  apply (ER_bind _ _ _ (VZ (snd p))), (ER_bind _ _ _ (VZ (fst p))), ER_empty.
Qed.

Lemma phase_tasks_hom n g bs p :
  orel (Forall2 TR) (@phase_tasks V _ n g bs p) (@phase_tasks W _ n g bs p).
Proof.
  revert n; induction bs as [|b bs IH]; intros n; [constructor|].
  destruct b as [| |cs gr body|body|]; cbn [phase_tasks]; try exact I; try apply IH.
  unfold phase_task. rewrite computes_at_hom.
  destruct (forallb flat_block body); [|exact I].
  destruct (@computes_at V _ body p) as [|[cs b] [|]]; try exact I;
    specialize (IH (S n));
    destruct (@phase_tasks V _ (S n) g bs p), (@phase_tasks W _ (S n) g bs p);
    try contradiction; try exact I; cbn [orel app].
  - exact IH.
  - constructor; [|exact IH]. repeat split; apply coord_env_hom.
Qed.
Lemma pe_program_hom k p : orel (Forall2 TR) (@pe_program V _ k p) (@pe_program W _ k p).
Proof. apply phase_tasks_hom. Qed.

Lemma run_task_hom tk tk' st st' : TR tk tk' -> SR st st' -> orel SR (run_task tk st) (run_task tk' st').
Proof.
  intros (P & Q & R & Bd & E) HS. unfold run_task. rewrite Bd.
  apply exec_list_hom; [assumption..| |assumption|assumption].
  generalize (t_body tk); induction l; [exact I|]. split; [apply exec_hom; assumption|exact IHl].
Qed.

Definition WR (r : (pe -> @memory V) * (pe -> nat) * (chan -> list V))
  (r' : (pe -> @memory W) * (pe -> nat) * (chan -> list W)) :=
  let '(ms, pc, sto) := r in let '(ms', pc', sto') := r' in
  (forall p, MR (ms p) (ms' p)) /\ (forall p, pc' p = pc p) /\ (forall c, sto' c = map h (sto c)).

Lemma Forall2_nth {A B} (R : A -> B -> Prop) l l' n x : Forall2 R l l' -> nth_error l n = Some x ->
  exists y, nth_error l' n = Some y /\ R x y.
Proof.
  intros F; revert n; induction F as [|a b l l' Hab F IH]; intros [|n] N; try discriminate.
  - injection N as <-; exists b; split; [reflexivity|exact Hab].
  - exact (IH n N).
Qed.
Lemma Forall2_nth_none {A B} (R : A -> B -> Prop) l l' n : Forall2 R l l' -> nth_error l n = None ->
  nth_error l' n = None.
Proof.
  intros F; revert n; induction F as [|a b l l' Hab F IH]; intros [|n] N; try discriminate; auto.
  exact (IH n N).
Qed.

Lemma run_next_hom k p ms pc sto ms' pc' sto' : WR (ms, pc, sto) (ms', pc', sto') ->
  orel WR (run_next k p ms pc sto) (run_next k p ms' pc' sto').
Proof.
  intros (Hm & Hp & Hs). unfold run_next. pose proof (pe_program_hom k p) as P.
  destruct (@pe_program V _ k p) as [ts|], (@pe_program W _ k p) as [ts'|]; try contradiction; [|exact I].
  rewrite Hp. destruct (nth_error ts (pc p)) as [tk|] eqn:N1.
  - destruct (Forall2_nth _ _ _ _ _ P N1) as (tk' & N2 & T). rewrite N2.
    assert (HS : SR (St (ms p) sto) (St (ms' p) sto')) by (split; [apply Hm|exact Hs]).
    pose proof (run_task_hom _ _ _ _ T HS) as R.
    destruct (run_task tk _) as [st|], (run_task tk' _) as [st'|]; try contradiction; [|exact I].
    destruct R as [Rm Rs]. cbn [WR]. split; [|split].
    + intros q. destruct (pe_dec p q); [exact Rm|apply Hm].
    + intros q. destruct (pe_dec p q); [reflexivity|apply Hp].
    + exact Rs.
  - rewrite (Forall2_nth_none _ _ _ _ P N1). exact I.
Qed.

Lemma run_phased_hom k order : forall ms pc sto ms' pc' sto', WR (ms, pc, sto) (ms', pc', sto') ->
  orel WR (run_phased k order ms pc sto) (run_phased k order ms' pc' sto').
Proof.
  induction order as [|p order IH]; intros ms pc sto ms' pc' sto' R; [exact R|]. cbn [run_phased].
  pose proof (run_next_hom k p _ _ _ _ _ _ R) as N.
  destruct (run_next k p ms pc sto) as [[[a b] c]|], (run_next k p ms' pc' sto') as [[[a' b'] c']|];
    try contradiction; [|exact I].
  apply IH; exact N.
Qed.
End Hom.

(** ** Channels that can be non-empty

    A send's channel is computed from the stream name alone. Starting with
    empty channels, only channels in [C] can ever hold data when every send
    of the program goes to [C]. *)
Fixpoint stmt_sends (s : statement) : list expression :=
  match s with
  | Send _ c _ => [c]
  | Foreach _ _ _ _ body _ | Map _ _ body _ | For _ _ body | Async body _ =>
      (fix go (l : list statement) := match l with [] => [] | x :: r => stmt_sends x ++ go r end) body
  | _ => []
  end.
Definition chan_eqb (a b : chan) := if chan_dec a b then true else false.

Section Frame.
Context {V : Type} `{data_ops V}.
Variable C : list chan.
Definition send_ok (tk : @task V) (c : expression) : bool :=
  match c with
  | EVar _ => match chan_of true tk no_memory empty c with
              | Some ch => existsb (chan_eqb ch) C
              | None => true
              end
  | _ => false
  end.
Definition invs (sto : chan -> list V) := forall d, ~ In d C -> sto d = [].

Lemma chan_of_send tk m e s : chan_of true tk m e (EVar s) = chan_of true tk no_memory empty (EVar s).
Proof.
  cbn [chan_of]. destruct (find_stream (t_streams tk) s) as [[ty i src]|]; [|reflexivity].
  cbn [source]; destruct src; reflexivity.
Qed.
Lemma invs_tail (st : @state V) c v q : invs (store st) -> store st c = v :: q ->
  invs (store (set_store st c q)).
Proof.
  intros I S d D. unfold set_store; simpl. destruct (chan_dec c d) as [<-|]; [|apply I, D].
  rewrite I in S by exact D; discriminate.
Qed.
Lemma invs_skip (st : @state V) c n : invs (store st) -> invs (store (set_store st c (skipn n (store st c)))).
Proof.
  intros I d D. unfold set_store; simpl. destruct (chan_dec c d) as [<-|]; [|apply I, D].
  rewrite I by exact D; apply skipn_nil.
Qed.
Lemma invs_send (st : @state V) ch l : invs (store st) -> existsb (chan_eqb ch) C = true ->
  invs (store (set_store st ch l)).
Proof.
  intros I E d D. unfold set_store; simpl. destruct (chan_dec ch d) as [<-|]; [|apply I, D].
  exfalso; apply D. apply existsb_exists in E as (x & X & Q). unfold chan_eqb in Q.
  destruct (chan_dec ch x); [subst; exact X|discriminate].
Qed.

Lemma iter_frame (run : @env V -> @state V -> option (@state V)) :
  (forall e st st', invs (store st) -> run e st = Some st' -> invs (store st')) ->
  forall k src zs e st st', invs (store st) -> iter_loop run e k src zs st = Some st' -> invs (store st').
Proof.
  intros R k src zs; induction zs as [|z zs IH]; intros e st st' I E; cbn [iter_loop] in E.
  - injection E as <-; exact I.
  - destruct src as [[x c]|]; cbn [fetch] in E.
    + destruct (store st c) as [|v q] eqn:S; [discriminate|].
      destruct (run _ (set_store st c q)) as [st1|] eqn:R1; [|discriminate].
      apply (IH _ st1 _ (R _ _ _ (invs_tail _ _ _ _ I S) R1) E).
    + destruct (run _ st) as [st1|] eqn:R1; [|discriminate].
      apply (IH _ st1 _ (R _ _ _ I R1) E).
Qed.

Variable tk : @task V.
Definition PF (s : statement) := forall e st st', forallb (send_ok tk) (stmt_sends s) = true ->
  invs (store st) -> exec tk e s st = Some st' -> invs (store st').

Lemma exec_list_frame body : all_stmts PF body -> forall e st st',
  forallb (fun s => forallb (send_ok tk) (stmt_sends s)) body = true ->
  invs (store st) -> exec_list tk body e st = Some st' -> invs (store st').
Proof.
  induction body as [|s body IH]; intros Hb e st st' Ok I E; cbn [exec_list] in E.
  - injection E as <-; exact I.
  - destruct Hb as [Hs Hb]. cbn [forallb] in Ok; apply andb_true_iff in Ok as [O1 O2].
    destruct (exec tk e s st) as [st1|] eqn:E1; [|discriminate].
    exact (IH Hb _ _ _ O2 (Hs _ _ _ O1 I E1) E).
Qed.

Lemma sends_body body :
  (fix go (l : list statement) := match l with [] => [] | x :: r => stmt_sends x ++ go r end) body =
  flat_map stmt_sends body.
Proof. induction body as [|x r IH]; [reflexivity|]. cbn [flat_map]. rewrite <- IH; reflexivity. Qed.
Lemma forallb_flat body :
  forallb (send_ok tk) (flat_map stmt_sends body) =
  forallb (fun s => forallb (send_ok tk) (stmt_sends s)) body.
Proof. induction body as [|x r IH]; [reflexivity|]. cbn [flat_map forallb]. rewrite forallb_app, IH; reflexivity. Qed.

Ltac crush E := repeat match type of E with
  | context [match ?x with _ => _ end] => let Q := fresh "Q" in destruct x eqn:Q; try discriminate E
  end.

Lemma exec_frame : forall s, PF s.
Proof.
  apply stmt_ind'. intros s IH e st st' Ok I E.
  destruct s as [dst src|x c d|dst c d|c d|ids rs el c body d|ids rs body d|ids rs body|body d|d|].
  - destruct dst as [f| | | | | | |a ix|]; cbn [exec] in E; try discriminate;
      unfold option_map in E; crush E; injection E as <-; exact I.
  - cbn [stmt_sends forallb] in Ok. rewrite andb_true_r in Ok.
    destruct c as [sname| | | | | | | |]; try discriminate. cbn [exec] in E.
    rewrite chan_of_send in E. unfold send_ok in Ok.
    destruct (payload st e x) as [vs|]; [|discriminate].
    destruct (chan_of true tk no_memory empty (EVar sname)) as [ch|]; [|discriminate].
    injection E as <-. apply invs_send; assumption.
  - destruct dst as [a| | | | | | | |]; cbn [exec] in E; try discriminate.
    destruct (e a); [discriminate|]. destruct (chan_of false tk (mem st) e c) as [ch|]; [|discriminate].
    cbn zeta in E. destruct (Nat.leb _ _); [|discriminate]. injection E as <-.
    exact (invs_skip _ ch _ I).
  - discriminate.
  - destruct ids as [|[ty k] [|]]; try discriminate. destruct rs as [|r [|]]; try discriminate.
    destruct el as [ty' x]. rewrite exec_foreach in E.
    destruct (range_values (mem st) e r); [|discriminate].
    destruct (chan_of false tk (mem st) e c); [|discriminate].
    cbn [stmt_sends] in Ok; rewrite sends_body, forallb_flat in Ok.
    apply (iter_frame _ (fun e st st' => exec_list_frame body IH e st st' Ok) _ _ _ _ _ _ I E).
  - destruct ids as [|[ty k] [|]]; try discriminate. destruct rs as [|r [|]]; try discriminate.
    rewrite exec_map in E. destruct (range_values (mem st) e r); [|discriminate].
    cbn [stmt_sends] in Ok; rewrite sends_body, forallb_flat in Ok.
    apply (iter_frame _ (fun e st st' => exec_list_frame body IH e st st' Ok) _ _ _ _ _ _ I E).
  - destruct ids as [|[ty k] [|]]; try discriminate. destruct rs as [|r [|]]; try discriminate.
    rewrite exec_for in E. destruct (range_values (mem st) e r); [|discriminate].
    cbn [stmt_sends] in Ok; rewrite sends_body, forallb_flat in Ok.
    apply (iter_frame _ (fun e st st' => exec_list_frame body IH e st st' Ok) _ _ _ _ _ _ I E).
  - rewrite exec_async in E. cbn [stmt_sends] in Ok; rewrite sends_body, forallb_flat in Ok.
    exact (exec_list_frame body IH _ _ _ Ok I E).
  - cbn [exec] in E; injection E as <-; exact I.
  - cbn [exec] in E; injection E as <-; exact I.
Qed.
End Frame.

Definition task_ok {V} `{data_ops V} C (tk : @task V) :=
  forallb (fun s => forallb (send_ok C tk) (stmt_sends s)) (t_body tk).

Lemma all_stmts_all (P : statement -> Prop) : (forall s, P s) -> forall l, all_stmts P l.
Proof. intros A l; induction l; [exact I|split; auto]. Qed.

Lemma run_phased_frame {V} `{data_ops V} C k order :
  (forall p, In p order -> exists ts, pe_program k p = Some ts /\ forallb (task_ok C) ts = true) ->
  forall ms pc sto ms' pc' sto', invs C sto -> run_phased k order ms pc sto = Some (ms', pc', sto') ->
  invs C sto'.
Proof.
  induction order as [|p order IH]; intros Ok ms pc sto ms' pc' sto' I R; cbn [run_phased] in R.
  - injection R as <- <- <-; exact I.
  - unfold run_next in R. destruct (Ok p (or_introl eq_refl)) as (ts & P & T). rewrite P in R.
    destruct (nth_error ts (pc p)) as [tk|] eqn:N; [|discriminate].
    destruct (run_task tk (St (ms p) sto)) as [st|] eqn:Rt; [|discriminate].
    eapply (IH (fun q Q => Ok q (or_intror Q))); [|exact R].
    unfold run_task in Rt.
    pose proof (proj1 (forallb_forall _ ts) T tk (nth_error_In _ _ N)) as Tk.
    exact (exec_list_frame C tk (t_body tk) (all_stmts_all _ (exec_frame C tk) _) _ (St (ms p) sto) st Tk I Rt).
Qed.


(** ** PEs outside the grid have no tasks *)
Section Grid.
Context {V : Type} `{data_ops V}.
Variable dims : nat * nat.
Definition zc (x : expression) := @eval_z V _ no_memory empty x.
Definition in_bound (n : nat) (z : Z) := ((0 <=? z) && (z <? Z.of_nat n))%Z.
Definition range_ok (n : nat) (r : expression) : bool :=
  match r with
  | Range lo None _ => match zc lo with Some l => in_bound n l | None => false end
  | Range lo (Some hi) _ =>
      match zc lo, zc hi with Some l, Some h => ((0 <=? l) && (h <=? Z.of_nat n))%Z | _, _ => false end
  | x => match zc x with Some l => in_bound n l | None => false end
  end.
Lemma range_ok_sound n r z : range_ok n r = true -> in_range r z = true -> (0 <= z < Z.of_nat n)%Z.
Proof.
  unfold range_ok, in_range, zc, in_bound.
  destruct r as [| | | | | | | |lo [hi|] st]; intros R I;
    repeat match goal with
    | H : context [match ?x with _ => _ end] |- _ => destruct x; try discriminate H
    end;
    repeat match goal with H : _ && _ = true |- _ => apply andb_true_iff in H as [? ?] end;
    repeat match goal with
    | H : (_ <=? _)%Z = true |- _ => apply Z.leb_le in H
    | H : (_ <? _)%Z = true |- _ => apply Z.ltb_lt in H
    | H : (_ =? _)%Z = true |- _ => apply Z.eqb_eq in H
    end; lia.
Qed.
Definition block_ok (b : block) : bool :=
  match b with
  | Compute _ gr _ => range_ok (fst dims) (xrange gr) && range_ok (snd dims) (yrange gr)
  | Place _ _ _ | Dataflow _ _ _ => true
  | _ => false
  end.
Definition top_ok (b : block) : bool :=
  match b with
  | Place _ _ _ | Dataflow _ _ _ => true
  | Phase body => forallb block_ok body
  | _ => false
  end.
Lemma pes_complete p : (0 <= fst p < Z.of_nat (fst dims))%Z -> (0 <= snd p < Z.of_nat (snd dims))%Z ->
  In p (grid_pes dims).
Proof.
  destruct p as [x y]; simpl; intros X Y. unfold grid_pes. apply in_flat_map.
  exists (Z.to_nat y). split; [apply in_seq; lia|]. apply in_map_iff. exists (Z.to_nat x).
  split; [rewrite !Z2Nat.id by lia; reflexivity|apply in_seq; lia].
Qed.
Lemma computes_outside bs p : forallb block_ok bs = true -> ~ In p (grid_pes dims) -> computes_at bs p = [].
Proof.
  intros Ok N; induction bs as [|b bs IH]; [reflexivity|]. cbn [forallb] in Ok.
  apply andb_true_iff in Ok as [Ob Obs]. cbn [computes_at computes_where flat_map].
  destruct b; try discriminate; try exact (IH Obs).
  unfold in_grid. destruct (in_range (xrange grid) (fst p)) eqn:X; [|exact (IH Obs)].
  destruct (in_range (yrange grid) (snd p)) eqn:Y; [|exact (IH Obs)].
  exfalso; apply N, pes_complete; apply andb_true_iff in Ob as [O1 O2];
    [exact (range_ok_sound _ _ _ O1 X)|exact (range_ok_sound _ _ _ O2 Y)].
Qed.
Lemma flat_of_ok bs : forallb block_ok bs = true -> forallb flat_block bs = true.
Proof.
  induction bs as [|b bs IH]; [reflexivity|]. cbn [forallb]; intros O.
  apply andb_true_iff in O as [O1 O2]. rewrite IH by exact O2. destruct b; try discriminate; reflexivity.
Qed.
Lemma tasks_outside n g bs p : forallb top_ok bs = true -> ~ In p (grid_pes dims) -> phase_tasks n g bs p = Some [].
Proof.
  revert n; induction bs as [|b bs IH]; intros n Ok N; [reflexivity|]. cbn [forallb] in Ok.
  apply andb_true_iff in Ok as [Ob Obs]. destruct b; try discriminate; cbn [phase_tasks]; try exact (IH n Obs N).
  unfold phase_task. cbn [top_ok] in Ob. rewrite flat_of_ok, computes_outside, IH by assumption.
  reflexivity.
Qed.
End Grid.

Lemma range_ok_hom {V W} `{data_ops V} `{data_ops W} (h : V -> W)
  (hb : forall op x y, h (data_binary op x y) = data_binary op (h x) (h y))
  (hl : forall t l, h (data_literal t l) = data_literal t l)
  (hf : forall x y z, h (data_fma x y z) = data_fma (h x) (h y) (h z))
  (hn : forall x, h (data_neg x) = data_neg (h x)) n r :
  @range_ok W _ n r = @range_ok V _ n r.
Proof.
  unfold range_ok, zc. destruct r as [| | | | | | | |lo [hi|] st];
    rewrite !(eval_z_closed h hb hl hf hn); reflexivity.
Qed.
Lemma block_ok_hom {V W} `{data_ops V} `{data_ops W} (h : V -> W)
  (hb : forall op x y, h (data_binary op x y) = data_binary op (h x) (h y))
  (hl : forall t l, h (data_literal t l) = data_literal t l)
  (hf : forall x y z, h (data_fma x y z) = data_fma (h x) (h y) (h z))
  (hn : forall x, h (data_neg x) = data_neg (h x)) dims b :
  @block_ok W _ dims b = @block_ok V _ dims b.
Proof.
  destruct b; try reflexivity; cbn [block_ok].
  rewrite !(range_ok_hom h hb hl hf hn); reflexivity.
Qed.
Lemma forallb_ext' {A} (f g : A -> bool) l : (forall x, f x = g x) -> forallb f l = forallb g l.
Proof. intros H; induction l as [|a l IH]; [reflexivity|cbn; rewrite H, IH; reflexivity]. Qed.
Lemma top_ok_hom {V W} `{data_ops V} `{data_ops W} (h : V -> W)
  (hb : forall op x y, h (data_binary op x y) = data_binary op (h x) (h y))
  (hl : forall t l, h (data_literal t l) = data_literal t l)
  (hf : forall x y z, h (data_fma x y z) = data_fma (h x) (h y) (h z))
  (hn : forall x, h (data_neg x) = data_neg (h x)) dims b :
  @top_ok W _ dims b = @top_ok V _ dims b.
Proof.
  destruct b; try reflexivity; cbn [top_ok].
  apply forallb_ext'; intros; apply (block_ok_hom h hb hl hf hn).
Qed.
Lemma run_phased_pc_outside {V} `{data_ops V} k order : forall p ms pc sto ms' pc' sto',
  ~ In p order -> run_phased k order ms pc sto = Some (ms', pc', sto') -> pc' p = pc p.
Proof.
  induction order as [|q order IH]; intros p ms pc sto ms' pc' sto' N R; cbn [run_phased] in R.
  - injection R as <- <- <-; reflexivity.
  - destruct (run_next k q ms pc sto) as [[[ms1 pc1] sto1]|] eqn:Rn; [|discriminate].
    assert (Nq : q <> p) by (intro E; apply N; left; exact E).
    assert (No : ~ In p order) by (intro Hin; apply N; right; exact Hin).
    rewrite (IH _ _ _ _ _ _ _ No R).
    unfold run_next in Rn.
    destruct (pe_program k q) as [ts|]; [|discriminate].
    destruct (nth_error ts (pc q)) as [tk|]; [|discriminate].
    destruct (run_task tk _); [|discriminate].
    injection Rn as <- <- <-. destruct (pe_dec q p); [contradiction|reflexivity].
Qed.

(** ** Symbolic values *)
Inductive sym :=
 | SIn (p : pe) (f : identifier) (n : nat)  (** initial scratch cell *)
 | SU (p : pe) (f : string) (n : nat)       (** input cell [u p f n] *)
 | SK (bits : Z)                            (** F32 literal *)
 | SOp (op : binary) (x y : sym)
 | SNeg (x : sym).

#[local] Instance sym_ops : data_ops sym :=
  DataOps sym SOp (fun _ l => SK (literal_bits l))
    (fun a b c => SOp Plus a (SOp Times b c)) SNeg.

Section Interp.
Variables (u : pe -> string -> nat -> R) (S : pe -> identifier -> nat -> R).
Fixpoint interp (x : sym) : R :=
  match x with
  | SIn p f n => S p f n
  | SU p f n => u p f n
  | SK bits => real_bits bits
  | SOp op x y => real_binary op (interp x) (interp y)
  | SNeg x => Ropp (interp x)
  end.
End Interp.

(** ** Initial memory of a standalone specification *)
Definition uploaded (f : external_field) : bool :=
  match ef_role f with Output => false | _ => negb (ef_zero_init f) end.
Fixpoint find_ext (abi : list external_field) (f : identifier) : option external_field :=
  match abi with
  | [] => None
  | e :: r => if id_dec f (named (ef_name e)) then Some e else find_ext r f
  end.

(** The host writes a cell only inside the field's upload rectangle. *)
Definition init_cell {V} (zero : V) (abi : list external_field)
  (u : pe -> string -> nat -> V) (S : pe -> identifier -> nat -> V)
  (p : pe) (f : identifier) (n : nat) : V :=
  match find_ext abi f with
  | Some e =>
      if in_rect (ef_upload e) p then
        if ef_zero_init e then zero else if uploaded e then u p (name f) n else S p f n
      else S p f n
  | None => S p f n
  end.
Definition init_memory {V} (zero : V) (abi : list external_field) (k : kernel)
  (u : pe -> string -> nat -> V) (S : pe -> identifier -> nat -> V) : pe -> @memory V :=
  fun p f => match field_len_at F32 k p f with
             | Some len => map (init_cell zero abi u S p f) (seq 0 len)
             | None => []
             end.

(** ** The standard validity statement *)
Definition std_valid (g : nat * nat) (abi : list external_field)
  (correct : (pe -> string -> nat -> R) -> (pe -> @memory R) -> Prop)
  (k : kernel) (sched : list pe) : Prop :=
  abi_shape g abi k = true /\
  (forall (u : pe -> string -> nat -> R) (S : pe -> identifier -> nat -> R), exists ms pc sto,
     @run_phased _ real_ops k sched (init_memory 0%R abi k u S) (fun _ => 0%nat) (fun _ => []) =
       Some (ms, pc, sto) /\
     (forall p, exists ts, @pe_program _ real_ops k p = Some ts /\ pc p = List.length ts) /\
     (forall d, sto d = []) /\
     correct u ms) /\
  (forall p, ~ In p (grid_pes g) -> @pe_program _ real_ops k p = Some []) /\
  race_free k = true /\
  deadlock_free k.

(** ** The symbolic run and its closed checks *)
Definition sym_run (abi : list external_field) (k : kernel) (sched : list pe) :=
  @run_phased sym _ k sched (init_memory (SK 0) abi k SU SIn) (fun _ => 0%nat) (fun _ => []).
Definition sym_tasks k p := @pe_program sym _ k p.
Definition send_chans (tk : @task sym) : list chan :=
  flat_map (fun s => flat_map (fun c => match c with
    | EVar _ => match chan_of true tk no_memory empty c with Some ch => [ch] | None => [] end
    | _ => [] end) (stmt_sends s)) (t_body tk).
Definition channels (g : nat * nat) (k : kernel) : list chan :=
  flat_map (fun p => match sym_tasks k p with Some ts => flat_map send_chans ts | None => [] end)
    (grid_pes g).

(** Final symbolic contents of field [f] on PE [p]. *)
Definition sym_mem abi k sched (p : pe) (f : identifier) : list sym :=
  match sym_run abi k sched with Some (ms, _, _) => ms p f | None => [] end.

Definition in_pes (g : nat * nat) (p : pe) : bool :=
  existsb (fun q => if pe_dec p q then true else false) (grid_pes g).

Definition checks (g : nat * nat) (abi : list external_field) (k : kernel) (sched : list pe) : bool :=
  abi_shape g abi k &&
  forallb (@top_ok sym _ g) (blocks k) &&
  forallb (in_pes g) sched &&
  match sym_run abi k sched with
  | Some (_, pc, sto) =>
      forallb (fun p => match sym_tasks k p with
        | Some ts => Nat.eqb (pc p) (List.length ts) && forallb (task_ok (channels g k)) ts
        | None => false end) (grid_pes g) &&
      forallb (fun d => match sto d with [] => true | _ => false end) (channels g k)
  | None => false
  end &&
  race_free k &&
  SpadaDeadlock.kernel_check k.

Lemma initial_rel abi k u S p :
  @MR sym R (interp u S) (init_memory (SK 0) abi k SU SIn p) (init_memory 0%R abi k u S p).
Proof.
  intros f. unfold init_memory. destruct (field_len_at F32 k p f) as [len|]; [|reflexivity].
  rewrite map_map. apply map_ext. intros n. unfold init_cell.
  destruct (find_ext abi f) as [e|]; [|reflexivity].
  destruct (in_rect (ef_upload e) p); [|reflexivity].
  destruct (ef_zero_init e); [reflexivity|]. destruct (uploaded e); reflexivity.
Qed.

Lemma in_pes_sound g p : in_pes g p = true -> In p (grid_pes g).
Proof.
  unfold in_pes. intros E. apply existsb_exists in E as (q & Q & D).
  destruct (pe_dec p q); [subst; exact Q|discriminate].
Qed.

Theorem std_valid_intro g abi correct k sched :
  checks g abi k sched = true ->
  (forall u S ms, (forall p f, ms p f = map (interp u S) (sym_mem abi k sched p f)) -> correct u ms) ->
  std_valid g abi correct k sched.
Proof.
  intros C Cells. unfold checks in C. unfold sym_mem in Cells.
  destruct (sym_run abi k sched) as [[[ms pc] sto]|] eqn:Run;
    [|rewrite !andb_false_r, andb_false_l in C; discriminate].
  repeat rewrite andb_true_iff in C.
  destruct C as [[[[[Shape Top] InPes] [Tasks Drain]] Race] Dl].
  assert (InG : forall p, In p sched -> In p (grid_pes g)).
  { intros p P. apply in_pes_sound. exact (proj1 (forallb_forall _ _) InPes p P). }
  assert (TopR : forall p, ~ In p (grid_pes g) -> @pe_program _ real_ops k p = Some []).
  { intros p P. apply (tasks_outside g); [|exact P]. rewrite <- Top. apply forallb_ext'; intros b.
    exact (top_ok_hom (interp (fun _ _ _ => 0%R) (fun _ _ _ => 0%R))
             (fun _ _ _ => eq_refl) (fun _ _ => eq_refl) (fun _ _ _ => eq_refl) (fun _ => eq_refl) g b). }
  refine (conj Shape (conj _ (conj TopR (conj Race (deadlock_intro k Dl))))).
  intros u S.
  pose proof (run_phased_hom (interp u S) (fun _ _ _ => eq_refl) (fun _ _ => eq_refl)
    (fun _ _ _ => eq_refl) (fun _ => eq_refl) k sched (init_memory (SK 0) abi k SU SIn) (fun _ => 0%nat) (fun _ => [])
    (init_memory 0%R abi k u S) (fun _ => 0%nat) (fun _ => [])) as R.
  unfold sym_run in Run. rewrite Run in R.
  specialize (R (conj (initial_rel abi k u S) (conj (fun _ => eq_refl) (fun _ => eq_refl)))).
  destruct (@run_phased _ real_ops k sched (init_memory 0%R abi k u S) (fun _ => 0%nat) (fun _ => []))
    as [[[ms' pc'] sto']|] eqn:Run'; [|contradiction].
  destruct R as (Rm & Rp & Rs).
  exists ms', pc', sto'. split; [reflexivity|]. split; [|split].
  - intros p. destruct (in_dec pe_dec p (grid_pes g)) as [P|P].
    + pose proof (proj1 (forallb_forall _ _) Tasks p P) as T. cbv beta in T. unfold sym_tasks in T.
      pose proof (pe_program_hom (interp u S) (fun _ _ _ => eq_refl) (fun _ _ => eq_refl)
        (fun _ _ _ => eq_refl) (fun _ => eq_refl) k p) as Th.
      destruct (@pe_program sym _ k p) as [ts|]; [|discriminate].
      destruct (@pe_program _ real_ops k p) as [ts'|]; [|contradiction].
      apply andb_true_iff in T as [T1 _]. apply Nat.eqb_eq in T1.
      exists ts'. split; [reflexivity|]. rewrite Rp, <- (Forall2_length Th). exact T1.
    + exists []. split; [exact (TopR p P)|].
      exact (run_phased_pc_outside k sched p _ _ _ _ _ _ (fun H => P (InG p H)) Run').
  - intros d. rewrite Rs.
    assert (I : invs (channels g k) sto).
    { apply (run_phased_frame (channels g k) k sched) with (2 := fun _ _ => eq_refl) (3 := Run).
      intros p P. pose proof (proj1 (forallb_forall _ _) Tasks p (InG p P)) as T. cbv beta in T.
      unfold sym_tasks in T. destruct (@pe_program sym _ k p) as [ts|]; [|discriminate].
      apply andb_true_iff in T as [_ T2]. exists ts; split; [reflexivity|exact T2]. }
    destruct (in_dec chan_dec d (channels g k)) as [D|D].
    + pose proof (proj1 (forallb_forall _ _) Drain d D) as Dd. cbv beta in Dd.
      destruct (sto d); [reflexivity|discriminate].
    + rewrite (I d D). reflexivity.
  - apply (Cells u S). intros p f. rewrite Rm. reflexivity.
Qed.

(** ** Tactics for the per-cell obligations *)

(** Replace each [sym_mem abi k sched p f] in the goal by its closed value,
    computed by [vm_compute] (one symbolic run per occurrence). *)
Ltac sym_cells :=
  repeat match goal with
  | |- context [sym_mem ?a ?k ?s ?p ?f] =>
      let l := eval vm_compute in (sym_mem a k s p f) in
      replace (sym_mem a k s p f) with l by (vm_compute; reflexivity)
  end;
  cbn [map interp real_binary].

(** Split an equation of real lists into one goal per cell, closing each
    by [ring] when possible. *)
Ltac cells_eq :=
  repeat match goal with
  | |- @cons R _ _ = @cons R _ _ => apply f_equal2; [try ring|]
  | |- @nil R = @nil R => reflexivity
  end.

End SymRun.
