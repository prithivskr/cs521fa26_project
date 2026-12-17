From Stdlib Require Import ZArith List String Bool Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics ReduceSpec.
Import ListNotations Spada.
Open Scope list_scope.

(** * Hardware-agnostic value semantics for SpaDA IR

    This interprets [Spada.kernel] terms directly, following SpaDA's spatial
    spec (irspec/docs/spatial/{spatial,async}.md), not any target. The same
    terms are exported to SpaDA and lowered to CSL.

    - Streams are FIFO edges. A relative stream [s] sent from PE [p] in phase
      [n] is the edge [Edge n s p]; a receive at [q] reads the edge whose
      sender is [q - (dx, dy)]. Argument streams are [Arg a index].
    - Each PE runs its phases in order, with at most one compute block per
      phase (more is undefined behaviour, so [pe_program] rejects it).
    - Statements run in program order. SpaDA lets un-awaited asynchronous
      statements run concurrently, but for a race-free program (races are
      undefined behaviour) program order is one legal schedule, so the values
      computed here are the program's values.
    - [run] executes whole PEs one at a time in a given order, with unbounded
      streams; a receive that finds too little data fails. [run_phased] is
      the same at task granularity: each entry runs a PE's next phase.
      [run_statements] can switch PEs between statements of the same phase.
      [Bounded] also allows switching PEs during an array transfer.
    - Scalar fields are one-element lists in memory: [EVar f] reads field [f]
      when no local is named [f], and [Assign (EVar f) e] writes it.

    What this does not model: SpaDA calls a program deadlocked if it can get
    stuck under any progress order, with sends that may stall until the
    receiver is ready. A successful [run] therefore shows the values, not
    deadlock freedom, which is a separate obligation. Not supported (the
    interpreter fails): [MetaFor], multicast and extern streams, [close],
    [foreach] without a range, and multi-index loops.

    Data arithmetic is abstract ([data_ops]); index arithmetic is in [Z]. *)

Definition pe := (Z * Z)%type.

Inductive chan :=
 | Arg (a : identifier) (index : list Z)
 | Edge (phase : nat) (s : identifier) (sender : pe).

Definition id_dec (a b : identifier) : {a = b} + {a <> b}.
Proof.
  destruct a as [n v], b as [n' v'].
  destruct (string_dec n n'), (Nat.eq_dec v v'); [left|right..]; congruence.
Defined.
Definition pe_dec (p q : pe) : {p = q} + {p <> q}.
Proof. unfold pe; decide equality; apply Z.eq_dec. Defined.
Definition chan_dec (a b : chan) : {a = b} + {a <> b}.
Proof.
  decide equality; try apply id_dec; try apply pe_dec; try apply Nat.eq_dec.
  apply (list_eq_dec Z.eq_dec).
Defined.

(** Data arithmetic: any element type with any operations (e.g. IEEE f32). *)
Class data_ops (V : Type) := DataOps {
  data_binary : binary -> V -> V -> V;
  data_literal : scalar -> literal -> V;
  (** [data_fma a b c] is [FusedMultiplyAdd a b c], i.e. [a + b * c] rounded once. *)
  data_fma : V -> V -> V -> V;
  data_neg : V -> V
}.
#[export] Instance data_plus {V} `{data_ops V} : ReduceSpec.Plus V := data_binary Spada.Plus.

Definition computes_where (matches : subgrid -> bool) (bs : list block) :=
  flat_map (fun b => match b with
    | Compute cs g body => if matches g then [(cs, body)] else []
    | _ => [] end) bs.

Section Semantics.
Context {V : Type}.

(** ** Values and expressions *)
Inductive val := VZ (z : Z) | VD (x : V).
Definition env := identifier -> option val.
Definition empty : env := fun _ => None.
Definition bind (e : env) (i : identifier) (v : val) : env :=
  fun j => if id_dec i j then Some v else e j.
Definition memory := identifier -> list V.

Definition is_float (t : scalar) := match t with F16 | F32 | F64 => true | _ => false end.
Definition zbool (b : bool) : Z := if b then 1 else 0.
Definition zbinary (op : binary) (u w : Z) : option Z :=
  match op with
  | Plus => Some (u + w) | Minus => Some (u - w) | Times => Some (u * w)
  | Divide => Some (u / w) | Modulo => Some (u mod w)
  | Equal => Some (zbool (u =? w)) | NotEqual => Some (zbool (negb (u =? w)))
  | Less => Some (zbool (u <? w)) | LessEqual => Some (zbool (u <=? w))
  | Greater => Some (zbool (w <? u)) | GreaterEqual => Some (zbool (w <=? u))
  | LogicalAnd => Some (zbool (negb (u =? 0) && negb (w =? 0)))
  | LogicalOr => Some (zbool (negb (u =? 0) || negb (w =? 0)))
  | _ => None
  end%Z.

(** Variables are locals (coordinates, loop indices, received elements) or
    scalar fields. The field reader receives [None] for a scalar field and
    [Some i] for an array element. *)
Section Expression.
Variable read_field : identifier -> option nat -> option V.
Variable bin : binary -> V -> V -> option V.
Variable lit : scalar -> literal -> option V.
Variable fma : V -> V -> V -> V.
Variable neg : V -> V.

Fixpoint eval_with (e : env) (x : expression) : option val :=
  match x with
  | EVar i => match e i with
              | Some v => Some v
              | None => option_map VD (read_field i None)
              end
  | Constant t l =>
      if is_float t then option_map VD (lit t l) else
      match l with
      | Integer z => Some (VZ z) | BooleanValue b => Some (VZ (zbool b)) | FloatBits _ => None
      end
  | EParam _ (Some z) => Some (VZ z)
  | Unary Negative a =>
      match eval_with e a with
      | Some (VZ z) => Some (VZ (- z))
      | Some (VD v) => Some (VD (neg v))
      | None => None
      end
  | Binary a op b =>
      match eval_with e a, eval_with e b with
      | Some (VZ u), Some (VZ w) => option_map VZ (zbinary op u w)
      | Some (VD u), Some (VD w) => option_map VD (bin op u w)
      | _, _ => None
      end
  | Select a c b =>
      match eval_with e c with
      | Some (VZ z) => if (z =? 0)%Z then eval_with e b else eval_with e a
      | _ => None
      end
  | FusedMultiplyAdd a b c =>
      match eval_with e a, eval_with e b, eval_with e c with
      | Some (VD u), Some (VD v), Some (VD w) => Some (VD (fma u v w))
      | _, _, _ => None
      end
  | Slice a [i] =>
      match eval_with e i with
      | Some (VZ k) => if (0 <=? k)%Z then option_map VD (read_field a (Some (Z.to_nat k))) else None
      | _ => None
      end
  | _ => None
  end.
End Expression.

Context `{data_ops V}.

Definition eval (m : memory) (e : env) (x : expression) : option val :=
  eval_with (fun a i =>
    match i with
    | Some k => nth_error (m a) k
    | None => match m a with [v] => Some v | _ => None end
    end)
    (fun op u w => Some (data_binary op u w))
    (fun ty l => Some (data_literal ty l)) data_fma data_neg e x.
Definition eval_z m e x := match eval m e x with Some (VZ z) => Some z | _ => None end.
Fixpoint eval_zs m e (xs : list expression) : option (list Z) :=
  match xs with
  | [] => Some []
  | x :: r => match eval_z m e x, eval_zs m e r with
              | Some z, Some zs => Some (z :: zs) | _, _ => None end
  end.

(** [lo:hi:step], [hi] exclusive. *)
Definition range_values m e (r : expression) : option (list Z) :=
  match r with
  | Range lo (Some hi) step =>
      match eval_z m e lo, eval_z m e hi,
            match step with None => Some 1%Z | Some s => eval_z m e s end with
      | Some l, Some h, Some s =>
          if (0 <? s)%Z
          then Some (map (fun j => l + Z.of_nat j * s)%Z (seq 0 (Z.to_nat ((h - l + s - 1) / s))))
          else None
      | _, _, _ => None
      end
  | _ => None
  end.

(** ** Which code a PE runs *)
Definition no_memory : memory := fun _ => [].
Definition in_range (r : expression) (z : Z) : bool :=
  match r with
  | Range lo None _ =>
      match eval_z no_memory empty lo with Some l => (z =? l)%Z | None => false end
  | Range lo (Some hi) step =>
      match eval_z no_memory empty lo, eval_z no_memory empty hi with
      | Some l, Some h =>
          ((l <=? z) && (z <? h) &&
           match step with
           | None => true
           | Some s => match eval_z no_memory empty s with
                       | Some s => ((z - l) mod s =? 0) | None => false end
           end)%Z
      | _, _ => false
      end
  | x => match eval_z no_memory empty x with Some l => (z =? l)%Z | None => false end
  end.
Definition in_grid (g : subgrid) (p : pe) := in_range (xrange g) (fst p) && in_range (yrange g) (snd p).

(** One compute block instance: its phase, PE, streams in scope, and
    coordinates. *)
Record task := Task {
  t_phase : nat; t_pe : pe; t_streams : list stream_decl; t_env : env; t_body : list statement
}.
Definition coord_env (cs : list typed_id) (p : pe) : env :=
  match cs with
  | [x; y] => bind (bind empty (ident x) (VZ (fst p))) (ident y) (VZ (snd p))
  | _ => empty
  end.
Definition streams_of (bs : list block) : list stream_decl :=
  flat_map (fun b => match b with Dataflow _ _ ss => ss | _ => [] end) bs.
Definition computes_at (bs : list block) (p : pe) :=
  computes_where (fun g => in_grid g p) bs.
Definition flat_block (b : block) :=
  match b with Place _ _ _ | Dataflow _ _ _ | Compute _ _ _ => true | _ => false end.

(** A phase gives PE [p] at most one compute block. *)
Definition phase_task (n : nat) (global : list stream_decl) (bs : list block) (p : pe)
  : option (list task) :=
  if forallb flat_block bs then
    match computes_at bs p with
    | [] => Some []
    | [(cs, body)] => Some [Task n p (streams_of bs ++ global) (coord_env cs p) body]
    | _ => None
    end
  else None.
Fixpoint phase_tasks (n : nat) global (bs : list block) (p : pe) : option (list task) :=
  match bs with
  | [] => Some []
  | Phase body :: rest =>
      match phase_task n global body p, phase_tasks (S n) global rest p with
      | Some ts, Some us => Some (ts ++ us) | _, _ => None
      end
  | Place _ _ _ :: rest | Dataflow _ _ _ :: rest => phase_tasks n global rest p
  | _ => None
  end.
(** Phases are numbered from 1; outer-scope streams are in scope in each. *)
Definition pe_program (k : kernel) (p : pe) : option (list task) :=
  phase_tasks 1 (streams_of (blocks k)) (blocks k) p.

(** ** Streams *)
Fixpoint find_stream (ds : list stream_decl) (s : identifier) : option stream_decl :=
  match ds with
  | [] => None
  | d :: r => if id_dec (stream_id d) s then Some d else find_stream r s
  end.
Fixpoint chan_of (sending : bool) (t : task) (m : memory) (e : env) (x : expression)
  : option chan :=
  match x with
  | EVar s =>
      match find_stream (t_streams t) s with
      | None => Some (Arg s [])
      | Some d =>
          match source d with
          | Relative dx dy _ =>
              if sending then Some (Edge (t_phase t) s (t_pe t)) else
              match eval_z m e dx, eval_z m e dy with
              | Some a, Some b => Some (Edge (t_phase t) s (fst (t_pe t) - a, snd (t_pe t) - b)%Z)
              | _, _ => None
              end
          | _ => None
          end
      end
  | Slice s ix => option_map (Arg s) (eval_zs m e ix)
  | Select a c b =>
      match eval_z m e c with
      | Some z => if (z =? 0)%Z then chan_of sending t m e b else chan_of sending t m e a
      | None => None
      end
  | _ => None
  end.

(** ** Statements *)
Record state := St { mem : memory; store : chan -> list V }.
Definition set_mem st a l := St (fun b => if id_dec a b then l else mem st b) (store st).
Definition set_store st c l := St (mem st) (fun d => if chan_dec c d then l else store st d).

Fixpoint update_nth (l : list V) (k : nat) (v : V) : option (list V) :=
  match l, k with
  | [], _ => None
  | _ :: t, O => Some (v :: t)
  | h :: t, S k => option_map (cons h) (update_nth t k v)
  end.

(** A send's payload: a received element, a whole array, or one element. *)
Definition payload st e (x : expression) : option (list V) :=
  match x with
  | EVar a => match e a with Some (VD v) => Some [v] | Some (VZ _) => None | None => Some (mem st a) end
  | _ => match eval (mem st) e x with Some (VD v) => Some [v] | _ => None end
  end.

Definition fetch (src : option (identifier * chan)) (e : env) (st : state) : option (env * state) :=
  match src with
  | None => Some (e, st)
  | Some (x, c) => match store st c with
                   | [] => None
                   | v :: q => Some (bind e x (VD v), set_store st c q)
                   end
  end.
(** A loop over index values [zs]; with [src], each iteration first receives
    one element into [x]. *)
Fixpoint iter_loop (run : env -> state -> option state) (e : env) (k : identifier)
  (src : option (identifier * chan)) (zs : list Z) (st : state) : option state :=
  match zs with
  | [] => Some st
  | z :: zs =>
      match fetch src (bind e k (VZ z)) st with
      | None => None
      | Some (e1, st1) => match run e1 st1 with
                          | Some st2 => iter_loop run e k src zs st2
                          | None => None
                          end
      end
  end.

Section Exec.
Variable t : task.
Fixpoint exec (e : env) (s : statement) (st : state) {struct s} : option state :=
  let fix exec_body (ss : list statement) (e : env) (st : state) : option state :=
    match ss with
    | [] => Some st
    | s :: r => match exec e s st with Some st' => exec_body r e st' | None => None end
    end in
  match s with
  | Assign (Slice a [i]) src =>
      match eval_z (mem st) e i, eval (mem st) e src with
      | Some k, Some (VD v) =>
          if (0 <=? k)%Z then option_map (set_mem st a) (update_nth (mem st a) (Z.to_nat k) v)
          else None
      | _, _ => None
      end
  | Assign (EVar f) src =>
      match e f, mem st f, eval (mem st) e src with
      | None, [_], Some (VD v) => Some (set_mem st f [v])
      | _, _, _ => None
      end
  | Send x c _ =>
      match payload st e x, chan_of true t (mem st) e c with
      | Some vs, Some ch => Some (set_store st ch (store st ch ++ vs))
      | _, _ => None
      end
  | Receive (EVar a) c _ =>
      match e a, chan_of false t (mem st) e c with
      | None, Some ch =>
          let n := List.length (mem st a) in
          if Nat.leb n (List.length (store st ch))
          then Some (set_store (set_mem st a (firstn n (store st ch))) ch (skipn n (store st ch)))
          else None
      | _, _ => None
      end
  | Foreach [Typed _ k] [r] (Typed _ x) c body _ =>
      match range_values (mem st) e r, chan_of false t (mem st) e c with
      | Some zs, Some ch => iter_loop (exec_body body) e k (Some (x, ch)) zs st
      | _, _ => None
      end
  | Map [Typed _ k] [r] body _ | For [Typed _ k] [r] body =>
      match range_values (mem st) e r with
      | Some zs => iter_loop (exec_body body) e k None zs st
      | None => None
      end
  | Async body _ => exec_body body e st
  | Await _ | AwaitAll => Some st
  | _ => None
  end.
Fixpoint exec_list (ss : list statement) (e : env) (st : state) : option state :=
  match ss with
  | [] => Some st
  | s :: r => match exec e s st with Some st' => exec_list r e st' | None => None end
  end.
End Exec.

(** ** Kernels *)
Definition run_task (t : task) (st : state) := exec_list t (t_body t) (t_env t) st.
Fixpoint run_tasks (ts : list task) (st : state) : option state :=
  match ts with
  | [] => Some st
  | t :: r => match run_task t st with Some st' => run_tasks r st' | None => None end
  end.
Definition run_pe (k : kernel) (p : pe) (ms : pe -> memory) (sto : chan -> list V)
  : option ((pe -> memory) * (chan -> list V)) :=
  match pe_program k p with
  | None => None
  | Some ts =>
      match run_tasks ts (St (ms p) sto) with
      | Some st => Some (fun q => if pe_dec p q then mem st else ms q, store st)
      | None => None
      end
  end.
(** Run whole PEs in [order]; [ms] are the initial memories and [sto] the
    initial stream contents (argument inputs). *)
Fixpoint run (k : kernel) (order : list pe) (ms : pe -> memory) (sto : chan -> list V) :=
  match order with
  | [] => Some (ms, sto)
  | p :: rest => match run_pe k p ms sto with
                 | Some (ms', sto') => run k rest ms' sto'
                 | None => None
                 end
  end.

(** ** Phase-granular scheduling

    [run] executes whole PEs. In kernels whose PEs swap roles across phases
    (e.g. SUMMA, where a PE sends in one phase and receives in another) no
    whole-PE order works, so [run_phased] interleaves at task granularity:
    each entry [p] of the order runs PE [p]'s next task (compute block
    instance). [pc p] counts the tasks PE [p] has run; an entry for a PE with
    no task left fails. *)
Definition run_next (k : kernel) (p : pe) (ms : pe -> memory) (pc : pe -> nat)
  (sto : chan -> list V) : option ((pe -> memory) * (pe -> nat) * (chan -> list V)) :=
  match pe_program k p with
  | None => None
  | Some ts =>
      match nth_error ts (pc p) with
      | None => None
      | Some t =>
          match run_task t (St (ms p) sto) with
          | Some st => Some (fun q => if pe_dec p q then mem st else ms q,
                             fun q => if pe_dec p q then S (pc p) else pc q, store st)
          | None => None
          end
      end
  end.
Fixpoint run_phased (k : kernel) (order : list pe) (ms : pe -> memory) (pc : pe -> nat)
  (sto : chan -> list V) :=
  match order with
  | [] => Some (ms, pc, sto)
  | p :: rest => match run_next k p ms pc sto with
                 | Some (ms', pc', sto') => run_phased k rest ms' pc' sto'
                 | None => None
                 end
  end.

(** Each PE's statement counter spans all of its tasks. Carry the originating
    task with each statement so that its environment and phase-scoped channels
    are preserved when the PE is resumed. Loop bodies and [Async] blocks
    execute as part of their enclosing statement. *)
Definition statement_program (k : kernel) (p : pe) : option (list (task * statement)) :=
  option_map (flat_map (fun t => map (fun s => (t, s)) (t_body t))) (pe_program k p).

Definition run_statement (k : kernel) (p : pe) (ms : pe -> memory) (pc : pe -> nat)
  (sto : chan -> list V) : option ((pe -> memory) * (pe -> nat) * (chan -> list V)) :=
  match statement_program k p with
  | None => None
  | Some code =>
      match nth_error code (pc p) with
      | None => None
      | Some (t, s) =>
          option_map (fun st => (fun q => if pe_dec p q then mem st else ms q,
                                 fun q => if pe_dec p q then S (pc p) else pc q, store st))
            (exec t (t_env t) s (St (ms p) sto))
      end
  end.

(** As in [run_phased], a blocked or exhausted PE makes the chosen schedule
    fail. A finite schedule may leave work remaining. *)
Fixpoint run_statements (k : kernel) (order : list pe) (ms : pe -> memory)
  (pc : pe -> nat) (sto : chan -> list V) :=
  match order with
  | [] => Some (ms, pc, sto)
  | p :: rest =>
      match run_statement k p ms pc sto with
      | Some (ms', pc', sto') => run_statements k rest ms' pc' sto'
      | None => None
      end
  end.
End Semantics.

Arguments set_mem : simpl never.
Arguments set_store : simpl never.

(** * Reusable lemmas *)
Section Lemmas.
Context {V : Type} `{data_ops V}.

(** ** State *)
Lemma mem_set_mem_same (st : @state V) a l : mem (set_mem st a l) a = l.
Proof. unfold set_mem; simpl; destruct (id_dec a a); congruence. Qed.
Lemma mem_set_mem_other (st : @state V) a b l : a <> b -> mem (set_mem st a l) b = mem st b.
Proof. intros; unfold set_mem; simpl; destruct (id_dec a b); congruence. Qed.
Lemma store_set_mem (st : @state V) a l c : store (set_mem st a l) c = store st c.
Proof. reflexivity. Qed.
Lemma mem_set_store (st : @state V) c l a : mem (set_store st c l) a = mem st a.
Proof. reflexivity. Qed.
Lemma store_set_store_same (st : @state V) c l : store (set_store st c l) c = l.
Proof. unfold set_store; simpl; destruct (chan_dec c c); congruence. Qed.
Lemma store_set_store_other (st : @state V) c d l : c <> d -> store (set_store st c l) d = store st d.
Proof. intros; unfold set_store; simpl; destruct (chan_dec c d); congruence. Qed.
Lemma bind_same (e : @env V) i v : bind e i v i = Some v.
Proof. unfold bind; destruct (id_dec i i); congruence. Qed.
Lemma bind_other (e : @env V) i j v : i <> j -> bind e i v j = e j.
Proof. intros; unfold bind; destruct (id_dec i j); congruence. Qed.

Lemma nth_error_mid (pre rest : list V) r : nth_error (pre ++ r :: rest) (List.length pre) = Some r.
Proof. induction pre; simpl; auto. Qed.
Lemma update_mid (pre rest : list V) r v :
  update_nth (pre ++ r :: rest) (List.length pre) v = Some (pre ++ v :: rest).
Proof. induction pre as [|h t IH]; simpl; auto. rewrite IH; reflexivity. Qed.

(** ** Statements *)
Lemma exec_list_cons t s r e (st : @state V) : exec_list t (s :: r) e st =
  match exec t e s st with Some st' => exec_list t r e st' | None => None end.
Proof. reflexivity. Qed.
Lemma exec_list_nil t e (st : @state V) : exec_list t [] e st = Some st.
Proof. reflexivity. Qed.
Lemma exec_await t e c (st : @state V) : exec t e (Await c) st = Some st.
Proof. reflexivity. Qed.
Lemma exec_foreach t e ty k r ty' x c body d (st : @state V) :
  exec t e (Foreach [Typed ty k] [r] (Typed ty' x) c body d) st =
  match range_values (mem st) e r, chan_of false t (mem st) e c with
  | Some zs, Some ch => iter_loop (exec_list t body) e k (Some (x, ch)) zs st
  | _, _ => None
  end.
Proof. reflexivity. Qed.
Lemma exec_map t e ty k r body d (st : @state V) :
  exec t e (Map [Typed ty k] [r] body d) st =
  match range_values (mem st) e r with
  | Some zs => iter_loop (exec_list t body) e k None zs st
  | None => None
  end.
Proof. reflexivity. Qed.
Lemma exec_send_array t e a c d (st : @state V) ch : e a = None ->
  chan_of true t (mem st) e c = Some ch ->
  exec t e (Send (EVar a) c d) st = Some (set_store st ch (store st ch ++ mem st a)).
Proof. intros A C. simpl. rewrite A, C. reflexivity. Qed.
(** A whole-array receive when exactly the array's worth of data is waiting. *)
Lemma exec_receive_exact t e a c d (st : @state V) ch : e a = None ->
  chan_of false t (mem st) e c = Some ch ->
  List.length (mem st a) = List.length (store st ch) ->
  exec t e (Receive (EVar a) c d) st = Some (set_store (set_mem st a (store st ch)) ch []).
Proof.
  intros A C L. simpl. rewrite A, C, L, Nat.leb_refl, firstn_all, skipn_all. reflexivity.
Qed.

Lemma range_interval m e n :
  range_values m e (interval 0 (Z.of_nat n)) = Some (map Z.of_nat (seq 0 n)).
Proof.
  unfold range_values, interval, int, eval_z; simpl.
  replace ((Z.of_nat n - 0 + 1 - 1) / 1)%Z with (Z.of_nat n) by (rewrite Z.div_1_r; lia).
  rewrite Nat2Z.id. f_equal. apply map_ext; intros; lia.
Qed.

Definition elem a k := Slice a [EVar k].

(** Reading [a[k]] where [k] is bound to position [length pre]. *)
Lemma eval_elem m (e : @env V) a k pre r rest :
  e k = Some (VZ (Z.of_nat (List.length pre))) -> m a = pre ++ r :: rest ->
  eval m e (elem a k) = Some (VD r).
Proof.
  intros K M; unfold elem; simpl. rewrite K.
  rewrite (proj2 (Z.leb_le 0 _)) by lia. rewrite Nat2Z.id, M, nth_error_mid. reflexivity.
Qed.
Lemma exec_assign_elem t (e : @env V) a k src (st : @state V) pre r rest v :
  e k = Some (VZ (Z.of_nat (List.length pre))) -> mem st a = pre ++ r :: rest ->
  eval (mem st) e src = Some (VD v) ->
  exec t e (Assign (elem a k) src) st = Some (set_mem st a (pre ++ v :: rest)).
Proof.
  intros K M S. unfold elem. simpl exec. unfold eval_z; simpl eval at 1. rewrite K, S.
  rewrite (proj2 (Z.leb_le 0 _)) by lia. rewrite Nat2Z.id, M, update_mid. reflexivity.
Qed.
Lemma exec_send_elem t (e : @env V) a k c (st : @state V) ch pre r rest :
  e k = Some (VZ (Z.of_nat (List.length pre))) -> mem st a = pre ++ r :: rest ->
  chan_of true t (mem st) e c = Some ch ->
  exec t e (Send (elem a k) c None) st = Some (set_store st ch (store st ch ++ [r])).
Proof.
  intros K M C. cbn [exec]. unfold payload. rewrite (eval_elem _ _ _ _ _ _ _ K M), C.
  reflexivity.
Qed.

Lemma eval_var m (e : @env V) x v : e x = Some v -> eval m e (EVar x) = Some v.
Proof. intros E; simpl; rewrite E; reflexivity. Qed.
Lemma eval_data_binary m (e : @env V) x y op u w :
  eval m e x = Some (VD u) -> eval m e y = Some (VD w) ->
  eval m e (Binary x op y) = Some (VD (data_binary op u w)).
Proof. intros X Y; simpl; rewrite X, Y; reflexivity. Qed.

#[local] Hint Rewrite mem_set_mem_same store_set_mem mem_set_store store_set_store_same : df.

(** ** Loops *)

(** [foreach k, x in [..], receive(cin) { a[k] = a[k] + x; send(a[k], cout) }] *)
Lemma foreach_add_forward : forall t e a k x cout sout p pre rest (st : @state V) cin,
  x <> k -> cin <> cout -> (forall m e', chan_of true t m e' sout = Some cout) ->
  List.length rest = List.length p -> mem st a = pre ++ rest -> store st cin = p ->
  exists st', iter_loop (exec_list t [Assign (elem a k) (Binary (elem a k) Spada.Plus (EVar x));
                                      Send (elem a k) sout None])
    e k (Some (x, cin)) (map Z.of_nat (seq (List.length pre) (List.length p))) st = Some st' /\
  mem st' a = pre ++ zip_add rest p /\ store st' cin = [] /\
  store st' cout = store st cout ++ zip_add rest p /\
  (forall c, c <> cin -> c <> cout -> store st' c = store st c) /\
  (forall b, b <> a -> mem st' b = mem st b).
Proof.
  intros t e a k x cout sout p; induction p as [|v p IH];
    intros pre rest st cin XK D So L M Sc.
  - destruct rest; [|discriminate]. exists st; simpl.
    rewrite M; unfold zip_add; simpl; rewrite !app_nil_r; repeat split; auto.
  - destruct rest as [|r rest]; [discriminate|]. simpl in L.
    cbn [Datatypes.length seq map iter_loop fetch]. rewrite Sc; cbv beta iota.
    set (e2 := bind (bind e k (VZ (Z.of_nat (List.length pre)))) x (VD v)).
    assert (Ek : e2 k = Some (VZ (Z.of_nat (List.length pre))))
      by (unfold e2; rewrite bind_other, bind_same by assumption; reflexivity).
    assert (Ex : e2 x = Some (VD v)) by apply bind_same.
    set (st1 := set_store st cin p).
    assert (M1 : mem st1 a = pre ++ r :: rest) by (unfold st1; autorewrite with df; auto).
    rewrite exec_list_cons.
    rewrite (exec_assign_elem _ _ _ _ _ _ _ _ _ (plus r v) Ek M1)
      by (apply eval_data_binary; [exact (eval_elem _ _ _ _ _ _ _ Ek M1) | exact (eval_var _ _ _ _ Ex)]).
    set (st2 := set_mem st1 a (pre ++ plus r v :: rest)).
    assert (M2 : mem st2 a = pre ++ plus r v :: rest) by (unfold st2; autorewrite with df; auto).
    rewrite exec_list_cons, (exec_send_elem _ _ _ _ _ _ _ _ _ _ Ek M2 (So _ _)), exec_list_nil.
    set (st3 := set_store st2 cout (store st2 cout ++ [plus r v])).
    destruct (IH (pre ++ [plus r v]) rest st3 cin XK D So ltac:(lia)) as (st' & R & MA & Cin & Cout & Oth & MT).
    + unfold st3; autorewrite with df; rewrite M2, <- app_assoc; reflexivity.
    + unfold st3, st2, st1; rewrite store_set_store_other by congruence;
        autorewrite with df; reflexivity.
    + rewrite length_app in R; simpl in R; rewrite Nat.add_1_r in R.
      exists st'; split; [exact R|].
      unfold zip_add in *; simpl.
      rewrite MA, <- app_assoc; split; [reflexivity|]. split; [exact Cin|].
      rewrite Cout; unfold st3, st2, st1; autorewrite with df.
      rewrite store_set_store_other by congruence; rewrite <- app_assoc; split; [reflexivity|].
      split.
      * intros c C1 C2; rewrite Oth by assumption; unfold st3, st2, st1.
        rewrite store_set_store_other by congruence; autorewrite with df.
        apply store_set_store_other; congruence.
      * intros b B; rewrite MT by assumption; unfold st3, st2, st1; autorewrite with df.
        rewrite mem_set_mem_other by congruence; reflexivity.
Qed.

(** [foreach k, x in [..], receive(cin) { a[k] = a[k] + x }] *)
Lemma foreach_add : forall t e a k x p pre rest (st : @state V) cin,
  x <> k -> List.length rest = List.length p -> mem st a = pre ++ rest -> store st cin = p ->
  exists st', iter_loop (exec_list t [Assign (elem a k) (Binary (elem a k) Spada.Plus (EVar x))])
    e k (Some (x, cin)) (map Z.of_nat (seq (List.length pre) (List.length p))) st = Some st' /\
  mem st' a = pre ++ zip_add rest p /\ store st' cin = [] /\
  (forall c, c <> cin -> store st' c = store st c).
Proof.
  intros t e a k x p; induction p as [|v p IH]; intros pre rest st cin XK L M Sc.
  - destruct rest; [|discriminate]. exists st; simpl.
    rewrite M; unfold zip_add; simpl; rewrite !app_nil_r; repeat split; auto.
  - destruct rest as [|r rest]; [discriminate|]. simpl in L.
    cbn [Datatypes.length seq map iter_loop fetch]; rewrite Sc; cbv beta iota.
    set (e2 := bind (bind e k (VZ (Z.of_nat (List.length pre)))) x (VD v)).
    assert (Ek : e2 k = Some (VZ (Z.of_nat (List.length pre))))
      by (unfold e2; rewrite bind_other, bind_same by assumption; reflexivity).
    assert (Ex : e2 x = Some (VD v)) by apply bind_same.
    set (st1 := set_store st cin p).
    assert (M1 : mem st1 a = pre ++ r :: rest) by (unfold st1; autorewrite with df; auto).
    rewrite exec_list_cons.
    rewrite (exec_assign_elem _ _ _ _ _ _ _ _ _ (plus r v) Ek M1)
      by (apply eval_data_binary; [exact (eval_elem _ _ _ _ _ _ _ Ek M1) | exact (eval_var _ _ _ _ Ex)]).
    rewrite exec_list_nil.
    set (st2 := set_mem st1 a (pre ++ plus r v :: rest)).
    destruct (IH (pre ++ [plus r v]) rest st2 cin XK ltac:(lia)) as (st' & R & MA & Cin & Oth).
    + unfold st2; autorewrite with df; rewrite <- app_assoc; reflexivity.
    + unfold st2, st1; autorewrite with df; reflexivity.
    + rewrite length_app in R; simpl in R; rewrite Nat.add_1_r in R.
      exists st'; split; [exact R|].
      unfold zip_add in *; simpl. rewrite MA, <- app_assoc.
      split; [reflexivity|]. split; [exact Cin|].
      intros c C; rewrite Oth by assumption; unfold st2, st1; autorewrite with df.
      apply store_set_store_other; congruence.
Qed.

(** [map k in [..] { a[k] = a[k] + b[k] }] *)
Lemma map_add : forall t e a b k bv pre rest (st : @state V), a <> b ->
  List.length rest = List.length bv -> mem st a = pre ++ rest ->
  (exists bp, mem st b = bp ++ bv /\ List.length bp = List.length pre) ->
  exists st', iter_loop (exec_list t [Assign (elem a k) (Binary (elem a k) Spada.Plus (elem b k))])
    e k None (map Z.of_nat (seq (List.length pre) (List.length bv))) st = Some st' /\
  mem st' a = pre ++ zip_add rest bv /\ store st' = store st.
Proof.
  intros t e a b k bv; induction bv as [|v bv IH]; intros pre rest st D L M (bp & B & LB).
  - destruct rest; [|discriminate]. exists st; simpl.
    rewrite M; unfold zip_add; simpl; rewrite !app_nil_r; repeat split; auto.
  - destruct rest as [|r rest]; [discriminate|]. simpl in L.
    cbn [Datatypes.length seq map iter_loop fetch].
    set (e1 := bind e k (VZ (Z.of_nat (List.length pre)))).
    assert (Ek : e1 k = Some (VZ (Z.of_nat (List.length pre)))) by apply bind_same.
    assert (Ekb : e1 k = Some (VZ (Z.of_nat (List.length bp)))) by (rewrite LB; exact Ek).
    rewrite exec_list_cons.
    rewrite (exec_assign_elem _ _ _ _ _ _ _ _ _ (plus r v) Ek M)
      by (apply eval_data_binary; [exact (eval_elem _ _ _ _ _ _ _ Ek M) | exact (eval_elem _ _ _ _ _ _ _ Ekb B)]).
    rewrite exec_list_nil.
    set (st2 := set_mem st a (pre ++ plus r v :: rest)).
    destruct (IH (pre ++ [plus r v]) rest st2 D ltac:(lia)) as (st' & R & MA & Sto).
    + unfold st2; autorewrite with df; rewrite <- app_assoc; reflexivity.
    + exists (bp ++ [v]); unfold st2.
      rewrite mem_set_mem_other by congruence; rewrite B, <- app_assoc.
      split; [reflexivity|]. rewrite !length_app; simpl; lia.
    + rewrite length_app in R; simpl in R; rewrite Nat.add_1_r in R.
      exists st'; split; [exact R|].
      unfold zip_add in *; simpl. rewrite MA, <- app_assoc.
      split; [reflexivity|]. rewrite Sto; reflexivity.
Qed.

(** ** Kernels *)
Lemma run_tasks_app ts us (st : @state V) :
  run_tasks (ts ++ us) st = match run_tasks ts st with Some st' => run_tasks us st' | None => None end.
Proof.
  revert st; induction ts as [|t ts IH]; intros st; simpl; auto.
  destruct (run_task t st); auto.
Qed.
Lemma run_pe_result k p ts (ms : pe -> @memory V) sto st : pe_program k p = Some ts ->
  run_tasks ts (St (ms p) sto) = Some st ->
  run_pe k p ms sto = Some (fun q => if pe_dec p q then mem st else ms q, store st).
Proof. intros P R; unfold run_pe; rewrite P, R; reflexivity. Qed.
End Lemmas.

Arguments set_mem : simpl never.
Arguments set_store : simpl never.
#[export] Hint Rewrite @mem_set_mem_same @store_set_mem @mem_set_store
  @store_set_store_same : df.

(** * Bounded FIFO execution

    This runner schedules a straight-line subset of the IR with literal grids,
    one-dimensional fields and relative streams. A PE may pause between
    statements or between elements of an array transfer. The FIFO capacity
    and declared extent constrain sends, and an empty FIFO blocks receives.
    Assignments use the shared [eval_with] evaluator. Phase order is local to
    each PE, and each channel belongs to a single phase.

    The grid and declaration checks below resolve fixed routing and array
    extents before any PE runs. Completion requires all operations to have
    run and all FIFOs to be empty. *)
Module Bounded.
Import SpatialSemantics.
Open Scope nat_scope.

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

Definition eval_expr (m : store) (e : expression) : option V :=
  let read a i := option_map (m a) i in
  let bin op u w :=
    match op with
    | Plus => Some (vadd u w)
    | Minus => Some (vsub u w)
    | Times => Some (vmul u w)
    | _ => None
    end in
  match eval_with read bin (fun _ _ => None) vfma vneg empty e with
  | Some (VD v) => Some v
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
      if (Nat.eqb (chan_src c) i && below ext sent && Nat.ltb (List.length q) (cap c))%bool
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
    destruct (Nat.eqb (chan_src c) p && below ext sent && Nat.ltb (List.length qu) (cap c))%bool
      eqn:Hp; [|discriminate].
    injection Fp as <- <-.
    destruct qu as [|v qu']; [discriminate|].
    destruct (Nat.eqb (chan_dst c) q) eqn:Hq; [|discriminate].
    injection Fq as <- <-.
    apply andb_prop in Hp as [Hp Hcap]; apply andb_prop in Hp as [Hsrc Hext].
    apply Nat.ltb_lt in Hcap; cbn [List.length] in Hcap.
    exists (ext, S sent, qu' ++ [m_p (fst a) (snd a)]); split.
    + cbn [fire_link app]; rewrite Hq; reflexivity.
    + cbn [fire_link]; rewrite Hsrc, Hext.
      replace (Nat.ltb (List.length qu') (cap c)) with true by (symmetry; apply Nat.ltb_lt; lia).
      reflexivity.
  - (* p takes, q puts *)
    destruct (Nat.eqb (chan_src c) q && below ext sent && Nat.ltb (List.length qu) (cap c))%bool
      eqn:Hq; [|discriminate].
    injection Fq as <- <-.
    destruct qu as [|v qu']; [discriminate|].
    destruct (Nat.eqb (chan_dst c) p) eqn:Hp; [|discriminate].
    injection Fp as <- <-.
    apply andb_prop in Hq as [Hq Hcap]; apply andb_prop in Hq as [Hsrc Hext].
    apply Nat.ltb_lt in Hcap; cbn [List.length] in Hcap.
    exists (ext, S sent, qu' ++ [m_q (fst b) (snd b)]); split.
    + cbn [fire_link]; rewrite Hsrc, Hext.
      replace (Nat.ltb (List.length qu') (cap c)) with true by (symmetry; apply Nat.ltb_lt; lia).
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
  destruct (Nat.ltb (List.length q) (one c)) eqn:E1.
  - assert (E2 : Nat.ltb (List.length q) (cap c) = true).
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
      let r := run_pe cap i (List.length (fst st)) st ls in
      let r' := sweep cap (S i) rest (snd r) in
      (fst r :: fst r', snd r')
  end.

Definition pending (pes : list pe_state) : nat :=
  fold_right (fun st n => List.length (fst st) + n) 0 pes.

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
  nth_error (pre ++ x :: post) (List.length pre) = Some x.
Proof. induction pre as [|y pre IH]; intros post x; cbn; [reflexivity | apply IH]. Qed.

Lemma replace_middle : forall pre post x y,
  replace (List.length pre) y (pre ++ x :: post) = pre ++ y :: post.
Proof. induction pre as [|z pre IH]; intros post x y; cbn; [reflexivity | f_equal; apply IH]. Qed.

Lemma run_pe_sound : forall cap fuel pre post st ls,
  exists n, nsteps cap n (pre ++ st :: post, ls)
    (pre ++ fst (run_pe cap (List.length pre) fuel st ls) :: post,
     snd (run_pe cap (List.length pre) fuel st ls)).
Proof.
  intros cap fuel pre post; induction fuel as [|fuel IH]; intros [code m] ls;
    cbn [run_pe fst snd].
  - exists 0; constructor.
  - destruct code as [|o rest]; [exists 0; constructor|].
    destruct (fire cap (List.length pre) o m ls) as [[m' ls']|] eqn:F; [|exists 0; constructor].
    destruct (IH (rest, m') ls') as [n Hn]; exists (S n).
    apply (nsteps_step cap n _ (List.length pre) (pre ++ (rest, m') :: post, ls')); [|exact Hn].
    unfold mstep; cbn [fst snd]; rewrite nth_error_middle; cbv beta iota; rewrite F.
    cbn [option_map fst snd].
    rewrite replace_middle; reflexivity.
Qed.

Lemma sweep_sound : forall cap pes pre ls,
  exists n, nsteps cap n (pre ++ pes, ls)
    (pre ++ fst (sweep cap (List.length pre) pes ls), snd (sweep cap (List.length pre) pes ls)).
Proof.
  intros cap pes; induction pes as [|st rest IH]; intros pre ls; cbn [sweep fst snd].
  - exists 0; constructor.
  - set (r := run_pe cap (List.length pre) (List.length (fst st)) st ls).
    destruct (run_pe_sound cap (List.length (fst st)) pre rest st ls) as [n1 H1]; fold r in H1.
    destruct (IH (pre ++ [fst r]) (snd r)) as [n2 H2].
    rewrite length_app, Nat.add_1_r, <- !app_assoc in H2; cbn [List.length app] in H2.
    exists (n1 + n2); exact (nsteps_trans cap n1 n2 _ _ _ H1 H2).
Qed.

Lemma rounds_sound : forall cap fuel s, exists n, nsteps cap n s (rounds cap fuel s).
Proof.
  intros cap fuel; induction fuel as [|fuel IH]; intros [pes ls]; cbn [rounds fst snd].
  - exists 0; constructor.
  - destruct (sweep_sound cap pes [] ls) as [n1 H1]; cbn [app List.length] in H1.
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

Definition grid_contains (p : nat * nat) (g : subgrid) : bool :=
  match grid_sites g with
  | Some sites => existsb (at_site p) sites
  | None => false
  end.

(** The machine runs kernels with one Place block and phases made of Dataflow
    and Compute blocks over literal grids, with at most one compute per PE
    and phase. *)
Definition kernel_ok (k : kernel) : bool :=
  (Nat.eqb (List.length (filter (fun b => match b with Place _ _ _ => true | _ => false end)
                      (blocks k))) 1 &&
   forallb (fun b =>
     match b with
     | Place _ g _ => succeeds (grid_sites g)
     | Phase body => (forallb (fun b' =>
         match b' with
         | Compute _ g _ | Dataflow _ g _ => succeeds (grid_sites g)
         | _ => false
         end) body &&
         forallb (fun p => Nat.leb (List.length (computes_where (grid_contains p) body)) 1)
           (place_sites k))%bool
     | _ => false
     end) (blocks k))%bool.

(** Statements of the Compute blocks of one phase that run on PE [p]. *)
Definition site_statements (body : list block) (p : nat * nat) : list statement :=
  flat_map snd (computes_where (grid_contains p) body).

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

Definition numbered {A} (xs : list A) : list (nat * A) := combine (seq 0 (List.length xs)) xs.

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

End Machine.
End Bounded.
