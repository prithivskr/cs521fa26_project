From Stdlib Require Import ZArith List String Bool Arith.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaElaboration.
Import ListNotations Spada SpatialSemantics.
Open Scope nat_scope.
Open Scope list_scope.

(** Formalization of the Cerebras SDK 1D and 2D radix-2 Stockham FFT
    (sdk-examples/benchmarks/fft-1d-2d) directly in Rocq's SpaDA Spatial IR.

    Layout matches fft.csl / ucode_2d.csl / run.py:
    - Complex vector of length N is interleaved in f32[2*N]:
        re(k) = x[2*k], im(k) = x[2*k + 1].
    - Twiddle factors are preloaded in f32[N]:
        f_twiddle[2*k] = cos(2*pi*k/N), f_twiddle[2*k + 1] = sin(2*pi*k/N).
    - Private scratch xaux : f32[N] holds the twiddled upper half.

    Two local schedule variants are generated:
    - Baseline: faithful unrolling of fft.csl + reshape.csl
        (twiddle -> even/odd butterfly -> copy X_odd to Xaux -> 4-pass reshape).
    - Fused: fuses the butterfly outputs directly into their post-reshape slots,
        eliminating all 3*N reshape copies per non-final stage (for N = 4, 8)
        while preserving every floating-point operation and operand order exactly. *)
Module Fft.

Inductive variant := Baseline | Fused.

Definition nlit (n : nat) := int (Z.of_nat n).
Definition ident (s : string) := named s.
Definition cell (s : string) (i : nat) := Slice (ident s) [nlit i].
Definition coords := [coord "x"; coord "y"].
Definition point (x y : nat) := Grid (Range (nlit x) None None) (Range (nlit y) None None).
Definition buffer (id : string) (n : nat) (external : bool) :=
  Field (Array (Scalar F32) [nlit n]) (ident id) external.

(** Compute (stride, subproblems) pairs matching fft.csl's while (subproblems > 1) loop. *)
Fixpoint stages_aux (fuel sub : nat) : list (nat * nat) :=
  match fuel with
  | 0 => []
  | S fuel' =>
      if Nat.leb sub 1 then []
      else let half := Nat.div2 sub in
           (sub, half) :: stages_aux fuel' half
  end.

Definition stages (n : nat) : list (nat * nat) := stages_aux n n.

(** Twiddle multiplication on the upper half X[n .. 2*n - 1] into xaux[0 .. n - 1]:
      (sr + i*si) * (cos - i*sin) = (sr*cos + si*sin) + i*(si*cos + sr*(-sin))
    using exact fmul + fmac order from fft.csl lines 80-82. *)
Definition twiddle_block (n offset sub : nat) : list statement :=
  flat_map (fun j =>
    let p := offset + 2 * j in
    [ Assign (cell "xaux" p)
        (Binary (cell "x" (n + p)) Times (cell "f_twiddle" offset));
      Assign (cell "xaux" p)
        (FusedMultiplyAdd (cell "xaux" p) (cell "x" (n + p + 1)) (cell "f_twiddle" (offset + 1)));
      Assign (cell "xaux" (p + 1))
        (Binary (cell "x" (n + p + 1)) Times (cell "f_twiddle" offset));
      Assign (cell "xaux" (p + 1))
        (FusedMultiplyAdd (cell "xaux" (p + 1)) (cell "x" (n + p))
          (Unary Negative (cell "f_twiddle" (offset + 1)))) ])
    (seq 0 sub).

Definition twiddle_stage (n stride sub : nat) : list statement :=
  flat_map (fun b => twiddle_block n (b * stride) sub) (seq 0 (n / stride)).

(** Baseline even/odd butterfly matching fft.csl lines 98-99:
      X_odd  := X_even - Xaux
      X_even := X_even + Xaux *)
Definition butterfly_baseline (n : nat) : list statement :=
  map (fun i => Assign (cell "x" (n + i)) (Binary (cell "x" i) Minus (cell "xaux" i))) (seq 0 n) ++
  map (fun i => Assign (cell "x" i)       (Binary (cell "x" i) Plus  (cell "xaux" i))) (seq 0 n).

(** One call to reshape.csl: copies count chunks of length sub spaced by stride
    from src[src_base + c*stride ..] into x[dst_base + c*sub ..]. *)
Definition reshape_pass (dst_base : nat) (src : string) (src_base count sub stride : nat) : list statement :=
  flat_map (fun c =>
    map (fun r => Assign (cell "x" (dst_base + c * sub + r))
                         (cell src (src_base + c * stride + r)))
        (seq 0 sub))
    (seq 0 count).

(** Faithful unrolling of fft.csl lines 102-123 (Xaux <- X_odd, then 4 reshape passes). *)
Definition reshape_baseline (n stride sub : nat) : list statement :=
  if Nat.leb sub 1 then []
  else
    let m := n / stride in
    map (fun i => Assign (cell "xaux" i) (cell "x" (n + i))) (seq 0 n) ++
    reshape_pass n           "x"    sub m sub stride ++
    reshape_pass (n + m*sub) "xaux" sub m sub stride ++
    reshape_pass 0           "x"    0   m sub stride ++
    reshape_pass (m*sub)     "xaux" 0   m sub stride.

(** Fused butterfly + reshape (for stages with sub > 1 and m = n/stride <= 2):
    1. Odd chunks (src = sub + c*stride + r) write directly into x[n .. 2*n - 1],
       which is completely disjoint from live inputs x[0 .. n - 1].
    2. Even chunks (src = c*stride + r) are processed in reverse chunk order (c = m-1 .. 0),
       writing diff before sum so x[src] is never overwritten before being read.
    Zero copy stores to xaux or x are emitted. *)
Definition butterfly_fused (n stride sub : nat) : list statement :=
  if Nat.leb sub 1 then butterfly_baseline n
  else
    let m := n / stride in
    if Nat.leb m 2 then
      flat_map (fun c =>
        flat_map (fun r =>
          let src := sub + c * stride + r in
          [ Assign (cell "x" (n + c * sub + r))
              (Binary (cell "x" src) Plus  (cell "xaux" src));
            Assign (cell "x" (n + m * sub + c * sub + r))
              (Binary (cell "x" src) Minus (cell "xaux" src)) ])
          (seq 0 sub))
        (seq 0 m) ++
      flat_map (fun c =>
        flat_map (fun r =>
          let src := c * stride + r in
          [ Assign (cell "x" (m * sub + c * sub + r))
              (Binary (cell "x" src) Minus (cell "xaux" src));
            Assign (cell "x" (c * sub + r))
              (Binary (cell "x" src) Plus  (cell "xaux" src)) ])
          (seq 0 sub))
        (rev (seq 0 m))
    else
      butterfly_baseline n ++ reshape_baseline n stride sub.

Definition fft_stage (n : nat) (v : variant) (st : nat * nat) : list statement :=
  let stride := fst st in
  let sub := snd st in
  twiddle_stage n stride sub ++
  match v with
  | Baseline => butterfly_baseline n ++ reshape_baseline n stride sub
  | Fused    => butterfly_fused n stride sub
  end.

Definition fft_1d_body (n : nat) (v : variant) : list statement :=
  flat_map (fft_stage n v) (stages n).

(** 1D FFT kernel on a single PE (1x1 grid). *)
Definition fft1d_name (n : nat) (v : variant) : string :=
  ("fft1d_" ++ SpatialElaboration.decimal n ++ "_" ++
   match v with Baseline => "baseline" | Fused => "fused" end)%string.

Definition fft1d_kernel (n : nat) (v : variant) : Spada.kernel :=
  Kernel (fft1d_name n v) [] [] [
    Place coords (rectangle 1 1) [
      buffer "x" (2 * n) true;
      buffer "f_twiddle" n true;
      buffer "xaux" n false
    ];
    Phase [
      Compute coords (point 0 0) (fft_1d_body n v)
    ]
  ].

(** Distributed 2D FFT on a 4x1 row of PEs (N = 4, 4x4 complex matrix).
    Follows the phase structure of sdk-examples/benchmarks/fft-1d-2d/ucode_2d.csl
    (local FFT, transpose, local FFT). The transpose differs: ucode_2d.csl streams
    on two colors into a second buffer, while these kernels exchange pairwise:
      Phase 1: parallel local 1D FFT on each PE's column (length 4 complex = 8 f32).
      Phases 2-4: deadlock-free 3-round pairwise all-to-all matrix transpose:
                  Round 1: (0 <-> 1), (2 <-> 3)
                  Round 2: (0 <-> 2), (1 <-> 3)
                  Round 3: (0 <-> 3), (1 <-> 2)
                  In each pair (p < q), PE p sends then receives while PE q receives
                  then sends, avoiding deadlock even under capacity-1 FIFOs.
      Phase 5: parallel local 1D FFT on each PE's transposed row.
    [at_pe x] is the subgrid running logical PE x: a single point for the verified
    4x1 kernel, or a whole column for the batched 4 x h scaling kernel. *)
Definition transpose_rounds : list (list (nat * nat)) :=
  [ [(0, 1); (2, 3)];
    [(0, 2); (1, 3)];
    [(0, 3); (1, 2)] ].

Definition tr_stream_name (src dst : nat) : string :=
  ("tr_" ++ SpatialElaboration.decimal src ++ "_" ++ SpatialElaboration.decimal dst)%string.

Definition tr_stream_decls (pairs : list (nat * nat)) : list stream_decl :=
  flat_map (fun pq =>
    let p := fst pq in
    let q := snd pq in
    [ StreamDecl (Stream F32 (Some (nlit 2))) (ident (tr_stream_name p q))
        (Relative (int (Z.of_nat q - Z.of_nat p)) (int 0) auto_route);
      StreamDecl (Stream F32 (Some (nlit 2))) (ident (tr_stream_name q p))
        (Relative (int (Z.of_nat p - Z.of_nat q)) (int 0) auto_route) ])
    pairs.

Definition tr_pair_computes (at_pe : nat -> subgrid) (pq : nat * nat) : list block :=
  let p := fst pq in
  let q := snd pq in
  [ Compute coords (at_pe p) [
      Assign (cell "tx" 0) (cell "x" (2 * q));
      Assign (cell "tx" 1) (cell "x" (2 * q + 1));
      Send (var "tx") (var (tr_stream_name p q)) None;
      Receive (var "rx") (var (tr_stream_name q p)) None;
      Assign (cell "x" (2 * q))     (cell "rx" 0);
      Assign (cell "x" (2 * q + 1)) (cell "rx" 1)
    ];
    Compute coords (at_pe q) [
      Assign (cell "tx" 0) (cell "x" (2 * p));
      Assign (cell "tx" 1) (cell "x" (2 * p + 1));
      Receive (var "rx") (var (tr_stream_name p q)) None;
      Send (var "tx") (var (tr_stream_name q p)) None;
      Assign (cell "x" (2 * p))     (cell "rx" 0);
      Assign (cell "x" (2 * p + 1)) (cell "rx" 1)
    ] ].

Definition transpose_phase (grid : subgrid) (at_pe : nat -> subgrid) (pairs : list (nat * nat)) : block :=
  Phase (Dataflow coords grid (tr_stream_decls pairs) ::
         flat_map (tr_pair_computes at_pe) pairs).

Definition local_fft_phase (at_pe : nat -> subgrid) (v : variant) : block :=
  Phase (map (fun x => Compute coords (at_pe x) (fft_1d_body 4 v)) (seq 0 4)).

Definition variant_name (v : variant) : string :=
  match v with Baseline => "baseline" | Fused => "fused" end.

Definition fft2d_layout (name : string) (grid : subgrid) (at_pe : nat -> subgrid) (v : variant) : Spada.kernel :=
  Kernel name [] []
    ([ Place coords grid [
         buffer "x" 8 true;
         buffer "f_twiddle" 4 true;
         buffer "xaux" 4 false;
         buffer "tx" 2 false;
         buffer "rx" 2 false
       ];
       local_fft_phase at_pe v ] ++
     map (transpose_phase grid at_pe) transpose_rounds ++
     [ local_fft_phase at_pe v ]).

Definition fft2d_kernel (v : variant) : Spada.kernel :=
  fft2d_layout ("fft2d_" ++ variant_name v) (rectangle 4 1) (fun x => point x 0) v.

(** Scaling kernels for >= 100-PE simulator runs. They reuse the verified bodies
    unchanged: every PE of a w x h batch runs exactly fft_1d_body n v, and every
    row of the 4 x h batch runs the fft2d_kernel schedule on its own 4x4 matrix
    (streams have dy = 0, so rows never exchange data). *)
Definition region (w h : nat) : subgrid := rectangle (Z.of_nat w) (Z.of_nat h).
Definition column (x h : nat) : subgrid := Grid (Range (nlit x) None None) (interval 0 (Z.of_nat h)).

Definition fft1d_batch_kernel (n w h : nat) (v : variant) : Spada.kernel :=
  Kernel ("fft1d_batch_" ++ SpatialElaboration.decimal n ++ "_" ++ variant_name v) [] [] [
    Place coords (region w h) [
      buffer "x" (2 * n) true;
      buffer "f_twiddle" n true;
      buffer "xaux" n false
    ];
    Phase [
      Compute coords (region w h) (fft_1d_body n v)
    ]
  ].

Definition fft2d_batch_kernel (h : nat) (v : variant) : Spada.kernel :=
  fft2d_layout ("fft2d_batch_" ++ variant_name v) (region 4 h) (fun x => column x h) v.

(** Concrete exported kernels and JSON ASTs. *)
Definition fft1d_4_baseline := fft1d_kernel 4 Baseline.
Definition fft1d_4_fused    := fft1d_kernel 4 Fused.
Definition fft1d_8_baseline := fft1d_kernel 8 Baseline.
Definition fft1d_8_fused    := fft1d_kernel 8 Fused.
Definition fft2d_baseline   := fft2d_kernel Baseline.
Definition fft2d_fused      := fft2d_kernel Fused.
(** 16 x 8 = 128 PEs, each running the 8-point FFT. *)
Definition fft1d_8_batch_baseline := fft1d_batch_kernel 8 16 8 Baseline.
Definition fft1d_8_batch_fused    := fft1d_batch_kernel 8 16 8 Fused.
(** 4 x 32 = 128 PEs: 32 independent 4x4 2D FFTs. *)
Definition fft2d_batch_baseline := fft2d_batch_kernel 32 Baseline.
Definition fft2d_batch_fused    := fft2d_batch_kernel 32 Fused.

Definition fft1d_4_baseline_json := export fft1d_4_baseline.
Definition fft1d_4_fused_json    := export fft1d_4_fused.
Definition fft1d_8_baseline_json := export fft1d_8_baseline.
Definition fft1d_8_fused_json    := export fft1d_8_fused.
Definition fft2d_baseline_json   := export fft2d_baseline.
Definition fft2d_fused_json      := export fft2d_fused.
Definition fft1d_8_batch_baseline_json := export fft1d_8_batch_baseline.
Definition fft1d_8_batch_fused_json    := export fft1d_8_batch_fused.
Definition fft2d_batch_baseline_json   := export fft2d_batch_baseline.
Definition fft2d_batch_fused_json      := export fft2d_batch_fused.

(** Exact store-count metrics on the emitted Spatial IR statements. *)
Definition count_stores_to (target : string) (body : list statement) : nat :=
  List.length (filter (fun s =>
    match s with
    | Assign (Slice id _) _ => String.eqb (name id) target
    | _ => false
    end) body).

Example fft1d_4_store_reduction :
  (count_stores_to "x"    (fft_1d_body 4 Baseline),
   count_stores_to "xaux" (fft_1d_body 4 Baseline),
   count_stores_to "x"    (fft_1d_body 4 Fused),
   count_stores_to "xaux" (fft_1d_body 4 Fused)) = (24, 20, 16, 16).
Proof. vm_compute; reflexivity. Qed.

Example fft1d_8_store_reduction :
  (count_stores_to "x"    (fft_1d_body 8 Baseline),
   count_stores_to "xaux" (fft_1d_body 8 Baseline),
   count_stores_to "x"    (fft_1d_body 8 Fused),
   count_stores_to "xaux" (fft_1d_body 8 Fused)) = (80, 64, 48, 48).
Proof. vm_compute; reflexivity. Qed.

End Fft.
