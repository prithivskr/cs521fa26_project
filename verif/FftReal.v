From Stdlib Require Import Reals Lra RealField String List Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics Fft FftProofs FftBatchProofs.
Import ListNotations Spada SpatialSemantics Fft.
Open Scope list_scope.
Open Scope R_scope.

(** Top-level DFT theorems, over the real numbers.

    The host loads the SDK twiddle table, cos and sin of 2 pi k / N, and
    reads back X[k] = sum over j < N of x[j] e^(-2 pi i j k / N). Every
    operation is exact real arithmetic, and the kernels' FMA is a + b * c.

    Each theorem instantiates a theorem of FftProofs.v or FftBatchProofs.v,
    stated there for any commutative ring, and then evaluates the twiddles
    and roots of unity with Stdlib trigonometry. *)

(** Complex numbers as (real, imaginary) pairs. *)
Definition C := (R * R)%type.
Definition Cadd (a b : C) : C := (fst a + fst b, snd a + snd b).
Definition Cmul (a b : C) : C :=
  (fst a * fst b - snd a * snd b, fst a * snd b + snd a * fst b).

Definition angle (n t : nat) : R := 2 * PI * INR t / INR n.

(** e^(-2 pi i t / n). *)
Definition root (n t : nat) : C := (cos (angle n t), - sin (angle n t)).

(** X[k] = sum over j < n of x[j] e^(-2 pi i j k / n). *)
Definition dft (n : nat) (x : nat -> C) (k : nat) : C :=
  fold_left Cadd (map (fun j => Cmul (x j) (root n (j * k))) (seq 0 n)) (0, 0).

(** X[kr, kc] = sum over r, c < n of M[r, c] e^(-2 pi i (r kr + c kc) / n). *)
Definition dft2 (n : nat) (M : nat -> nat -> C) (kr kc : nat) : C :=
  fold_left Cadd
    (map (fun r =>
       fold_left Cadd (map (fun c => Cmul (M r c) (root n (r * kr + c * kc))) (seq 0 n)) (0, 0))
     (seq 0 n))
    (0, 0).

(** n complex numbers as 2n interleaved floats, the layout of x. *)
Definition interleave (n : nat) (X : nat -> C) : list R :=
  flat_map (fun k => [fst (X k); snd (X k)]) (seq 0 n).

(** The SDK twiddle table of an n-point FFT, cos and sin of 2 pi k / n for k < n/2. *)
Definition sdk_twiddles (n : nat) : list R :=
  flat_map (fun k => [cos (angle n k); sin (angle n k)]) (seq 0 (n / 2)).

(** Exact real arithmetic for every operation. *)
Definition real_run := run_view Rplus Rminus Rmult (rfma R Rplus Rmult) Ropp.
Definition real_outcome := outcome Rplus Rminus Rmult (rfma R Rplus Rmult) Ropp.

(** --- Roots of unity and twiddles ---------------------------------------- *)

Lemma angle_mod : forall n t, (0 < n)%nat ->
  angle n t = angle n (t mod n) + 2 * INR (t / n) * PI.
Proof.
  intros n t Hn; unfold angle.
  assert (Hn' : INR n <> 0) by (apply not_0_INR; lia).
  rewrite (Nat.div_mod_eq t n) at 1; rewrite plus_INR, mult_INR.
  field; exact Hn'.
Qed.

Lemma root_mod : forall n t, (0 < n)%nat -> root n t = root n (t mod n).
Proof.
  intros n t Hn; unfold root; rewrite (angle_mod n t Hn), cos_period, sin_period; reflexivity.
Qed.

Ltac angle_value := unfold angle; simpl INR; field.

Definition s : R := 1 / sqrt 2.

Lemma s_squared : s * s + s * s = 1.
Proof.
  unfold s.
  assert (H : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  assert (Hn : sqrt 2 <> 0) by (intro E; rewrite E in H; lra).
  replace (1 / sqrt 2 * (1 / sqrt 2)) with (/ (sqrt 2 * sqrt 2)) by (field; exact Hn).
  rewrite H; field.
Qed.

Lemma root4_table : forall r, (r < 4)%nat -> root 4 r = W4_table R 0 1 Ropp r.
Proof.
  intros r Hr; unfold root.
  destruct r as [|[|[|[|r]]]]; [| | | | lia]; cbn [W4_table].
  - replace (angle 4 0) with 0 by angle_value.
    rewrite cos_0, sin_0; f_equal; ring.
  - replace (angle 4 1) with (PI / 2) by angle_value.
    rewrite cos_PI2, sin_PI2; reflexivity.
  - replace (angle 4 2) with PI by angle_value.
    rewrite cos_PI, sin_PI; f_equal; ring.
  - replace (angle 4 3) with (3 * (PI / 2)) by angle_value.
    rewrite cos_3PI2, sin_3PI2; f_equal; ring.
Qed.

Lemma root8_table : forall r, (r < 8)%nat -> root 8 r = W8_table R 0 1 Ropp s r.
Proof.
  intros r Hr; unfold root, s.
  destruct r as [|[|[|[|[|[|[|[|r]]]]]]]]; [| | | | | | | | lia]; cbn [W8_table].
  - replace (angle 8 0) with 0 by angle_value.
    rewrite cos_0, sin_0; f_equal; ring.
  - replace (angle 8 1) with (PI / 4) by angle_value.
    rewrite cos_PI4, sin_PI4; reflexivity.
  - replace (angle 8 2) with (PI / 2) by angle_value.
    rewrite cos_PI2, sin_PI2; reflexivity.
  - replace (angle 8 3) with (3 * (PI / 4)) by angle_value.
    rewrite cos_3PI4, sin_3PI4; f_equal; field; apply sqrt2_neq_0.
  - replace (angle 8 4) with PI by angle_value.
    rewrite cos_PI, sin_PI; f_equal; ring.
  - replace (angle 8 5) with (5 * (PI / 4)) by angle_value.
    rewrite cos_5PI4, sin_5PI4; f_equal; field; apply sqrt2_neq_0.
  - replace (angle 8 6) with (3 * (PI / 2)) by angle_value.
    rewrite cos_3PI2, sin_3PI2; f_equal; ring.
  - replace (angle 8 7) with (- (PI / 4) + 2 * INR 1 * PI) by angle_value.
    rewrite cos_period, sin_period, cos_neg, sin_neg, cos_PI4, sin_PI4; f_equal; ring.
Qed.

Lemma root4_cpow : forall t, root 4 t = cpow R 0 1 Rplus Rmult Rminus (W4 R 0 1 Ropp) t.
Proof.
  intros t; rewrite (root_mod 4 t) by lia.
  rewrite (cpow_W4_table R 0 1 Rplus Rmult Rminus Ropp RTheory t).
  apply root4_table, Nat.mod_upper_bound; lia.
Qed.

Lemma root8_cpow : forall t, root 8 t = cpow R 0 1 Rplus Rmult Rminus (W8 R Ropp s) t.
Proof.
  intros t; rewrite (root_mod 8 t) by lia.
  rewrite (cpow_W8_table R 0 1 Rplus Rmult Rminus Ropp RTheory s s_squared t).
  apply root8_table, Nat.mod_upper_bound; lia.
Qed.

Lemma sdk_twiddles_4 : sdk_twiddles 4 = twiddles4 R 0 1.
Proof.
  unfold sdk_twiddles; change (4 / 2)%nat with 2%nat; cbn [seq flat_map app].
  replace (angle 4 0) with 0 by angle_value.
  replace (angle 4 1) with (PI / 2) by angle_value.
  rewrite cos_0, sin_0, cos_PI2, sin_PI2; reflexivity.
Qed.

Lemma sdk_twiddles_8 : sdk_twiddles 8 = twiddles8 R 0 1 Ropp s.
Proof.
  unfold sdk_twiddles, twiddles8, s; change (8 / 2)%nat with 4%nat; cbn [seq flat_map app].
  replace (angle 8 0) with 0 by angle_value.
  replace (angle 8 1) with (PI / 4) by angle_value.
  replace (angle 8 2) with (PI / 2) by angle_value.
  replace (angle 8 3) with (3 * (PI / 4)) by angle_value.
  rewrite cos_0, sin_0, cos_PI4, sin_PI4, cos_PI2, sin_PI2, cos_3PI4, sin_3PI4.
  repeat f_equal; field; apply sqrt2_neq_0.
Qed.

(** --- The real DFT is the ring DFT at the reals -------------------------- *)

Lemma dft4_real : forall x k, dft 4 x k = dft4 R 0 1 Rplus Rmult Rminus Ropp x k.
Proof.
  intros x k; unfold dft, dft4; change (cadd R Rplus) with Cadd; change (c0 R 0) with (0, 0).
  apply (f_equal (fun l => fold_left Cadd l (0, 0))); apply map_ext; intros j.
  rewrite root4_cpow; reflexivity.
Qed.

Lemma dft8_real : forall x k, dft 8 x k = dft8 R 0 1 Rplus Rmult Rminus Ropp s x k.
Proof.
  intros x k; unfold dft, dft8; change (cadd R Rplus) with Cadd; change (c0 R 0) with (0, 0).
  apply (f_equal (fun l => fold_left Cadd l (0, 0))); apply map_ext; intros j.
  rewrite root8_cpow; reflexivity.
Qed.

Lemma dft2_real : forall M kr kc, dft2 4 M kr kc = dft2d R 0 1 Rplus Rmult Rminus Ropp M kr kc.
Proof.
  intros M kr kc; unfold dft2, dft2d; change (cadd R Rplus) with Cadd.
  change (c0 R 0) with (0, 0).
  apply (f_equal (fun l => fold_left Cadd l (0, 0))); apply map_ext; intros r.
  apply (f_equal (fun l => fold_left Cadd l (0, 0))); apply map_ext; intros c.
  rewrite root4_cpow; reflexivity.
Qed.

Lemma interleave_dft4 : forall x,
  interleave 4 (dft 4 x) = dft4_flat R 0 1 Rplus Rmult Rminus Ropp x.
Proof.
  intros x; unfold interleave, dft4_flat; apply flat_map_ext; intros k.
  rewrite dft4_real; reflexivity.
Qed.

Lemma interleave_dft8 : forall x,
  interleave 8 (dft 8 x) = dft8_flat R 0 1 Rplus Rmult Rminus Ropp s x.
Proof.
  intros x; unfold interleave, dft8_flat; apply flat_map_ext; intros k.
  rewrite dft8_real; reflexivity.
Qed.

(** --- Top-level theorems -------------------------------------------------- *)

(** With the SDK twiddle table loaded, each 1D kernel returns the DFT of the
    loaded vector and the unchanged table, from every initial memory. *)
Theorem fft1d_dft : forall n v (f : @fabric R), n = 4%nat \/ n = 8%nat ->
  real_run (fft1d_kernel n v) (load_twiddles R 0 (sdk_twiddles n) f) =
  Some [interleave n (dft n (vec R (f 0%nat 0%nat))); sdk_twiddles n].
Proof.
  intros n v f [-> | ->].
  - rewrite sdk_twiddles_4, interleave_dft4.
    exact (fft1d_4_computes_dft R 0 1 Rplus Rmult Rminus Ropp RTheory v f).
  - rewrite sdk_twiddles_8, interleave_dft8.
    exact (fft1d_8_computes_dft R 0 1 Rplus Rmult Rminus Ropp RTheory s s_squared v f).
Qed.

(** PE r of the 4x1 row starts with row r of M. Afterwards PE kc holds
    column kc of the 2D DFT, and every PE still holds the twiddle table. *)
Theorem fft2d_dft : forall v (f : @fabric R),
  real_run (fft2d_kernel v) (load_twiddles R 0 (sdk_twiddles 4) f) =
  Some (map (fun kc => interleave 4 (fun kr => dft2 4 (mat R f) kr kc)) (seq 0 4) ++
        repeat (sdk_twiddles 4) 4).
Proof.
  intros v f; unfold real_run; rewrite sdk_twiddles_4.
  rewrite (fft2d_computes_dft2d R 0 1 Rplus Rmult Rminus Ropp RTheory v f).
  unfold dft2d_layout, interleave; do 2 f_equal; apply map_ext; intros kc.
  apply flat_map_ext; intros kr; rewrite dft2_real; reflexivity.
Qed.

(** Every PE of the 128-PE 1D batch returns the DFT of its own vector. *)
Theorem fft1d_8_batch_dft : forall v (f : @fabric R),
  real_run (fft1d_batch_kernel 8 16 8 v) (load_twiddles R 0 (sdk_twiddles 8) f) =
  Some (map (fun p => interleave 8 (dft 8 (vec R (f (fst p) (snd p))))) batch_sites ++
        repeat (sdk_twiddles 8) 128).
Proof.
  intros v f; unfold real_run; rewrite sdk_twiddles_8.
  rewrite (fft1d_8_batch_computes_dft R 0 1 Rplus Rmult Rminus Ropp RTheory s s_squared v f).
  do 2 f_equal; apply map_ext; intros p; rewrite interleave_dft8; reflexivity.
Qed.

(** Every row y of the 4x32 batch returns the 2D DFT of its own 4x4 matrix:
    PE (kc, y) ends with column kc of row y's 2D DFT. *)
Theorem fft2d_batch_dft : forall v (f : @fabric R),
  real_run (fft2d_batch_kernel 32 v) (load_twiddles R 0 (sdk_twiddles 4) f) =
  Some (flat_map (fun kc =>
          map (fun y => interleave 4 (fun kr => dft2 4 (fun r c => vec R (f r y) c) kr kc))
            (seq 0 32)) (seq 0 4) ++
        repeat (sdk_twiddles 4) 128).
Proof.
  intros v f; unfold real_run; rewrite sdk_twiddles_4.
  rewrite (fft2d_batch_computes_dft2d R 0 1 Rplus Rmult Rminus Ropp RTheory v f).
  apply (f_equal Some); apply (f_equal2 (@app _)); [|reflexivity].
  apply flat_map_ext; intros kc; apply map_ext; intros y; unfold interleave.
  apply flat_map_ext; intros kr; rewrite dft2_real; reflexivity.
Qed.

(** Every execution, under any schedule and any channel capacities of at
    least 1, gives the host these results. *)
Corollary fft_dft_any_schedule : forall v (f : @fabric R) cap r, (forall c, (1 <= cap c)%nat) ->
  (forall n, n = 4%nat \/ n = 8%nat ->
     real_outcome cap (fft1d_kernel n v) (load_twiddles R 0 (sdk_twiddles n) f) r ->
     r = [interleave n (dft n (vec R (f 0%nat 0%nat))); sdk_twiddles n]) /\
  (real_outcome cap (fft2d_kernel v) (load_twiddles R 0 (sdk_twiddles 4) f) r ->
   r = map (fun kc => interleave 4 (fun kr => dft2 4 (mat R f) kr kc)) (seq 0 4) ++
       repeat (sdk_twiddles 4) 4) /\
  (real_outcome cap (fft1d_batch_kernel 8 16 8 v) (load_twiddles R 0 (sdk_twiddles 8) f) r ->
   r = map (fun p => interleave 8 (dft 8 (vec R (f (fst p) (snd p))))) batch_sites ++
       repeat (sdk_twiddles 8) 128) /\
  (real_outcome cap (fft2d_batch_kernel 32 v) (load_twiddles R 0 (sdk_twiddles 4) f) r ->
   r = flat_map (fun kc =>
         map (fun y => interleave 4 (fun kr => dft2 4 (fun r c => vec R (f r y) c) kr kc))
           (seq 0 32)) (seq 0 4) ++
       repeat (sdk_twiddles 4) 128).
Proof.
  intros v f cap r Hcap; repeat split.
  - intros n Hn H; exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft1d_dft n v f Hn) cap Hcap r) H).
  - intros H; exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft2d_dft v f) cap Hcap r) H).
  - intros H; exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft1d_8_batch_dft v f) cap Hcap r) H).
  - intros H; exact (proj1 (outcome_unique _ _ _ _ _ _ _ _ (fft2d_batch_dft v f) cap Hcap r) H).
Qed.

Print Assumptions fft_dft_any_schedule.
