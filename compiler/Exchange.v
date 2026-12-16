From Stdlib Require Import List.
From SpatialCSL Require Import SpadaIR Fft FftProofs.
Import ListNotations Spada.

(** Example proposal: flip both endpoints of the first transpose exchange.
    Shape matching is not a legality proof. *)
Definition reverse_first_pair (k : kernel) : option kernel :=
  match blocks k with
  | pl :: fft :: Phase (df ::
      Compute c0 g0 [a0; b0; Send tx0 out0 None; Receive rx0 in0 None; u0; v0] ::
      Compute c1 g1 [a1; b1; Receive rx1 in1 None; Send tx1 out1 None; u1; v1] ::
      rest) :: tail =>
      let pe0 := Compute c0 g0 [a0; b0; Receive rx0 in0 None; Send tx0 out0 None; u0; v0] in
      let pe1 := Compute c1 g1 [a1; b1; Send tx1 out1 None; Receive rx1 in1 None; u1; v1] in
      Some (Kernel (kernel_name k) (parameters k) (arguments k)
        (pl :: fft :: Phase (df :: pe0 :: pe1 :: rest) :: tail))
  | _ => None
  end.

(** Compiler-owned instance check. Every external cell must agree even when
    the two runs start with unrelated private scratch. *)
Definition candidate := reverse_first_pair Fft.fft2d_baseline.

Section Check.
  Context {V : Type} (add sub mul : V -> V -> V) (fma : V -> V -> V -> V) (neg : V -> V).
  Let view := @run_view V add sub mul fma neg.

  Theorem exchange_correct (f s t : @fabric V) :
    exists k r, candidate = Some k /\
      view Fft.fft2d_baseline (with_scratch Fft.fft2d_baseline f s) = Some r /\
      view k (with_scratch k f t) = Some r.
  Proof.
    eexists; eexists; split; [reflexivity | split; vm_compute; reflexivity].
  Qed.
End Check.

Print Assumptions exchange_correct.
