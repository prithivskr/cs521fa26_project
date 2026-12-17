From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec SymRun.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Cerebras SDK benchmarks/fft-3d (r2c-forward)

    https://github.com/Cerebras/sdk-examples/tree/d19f2ca3e51285fc5904c78643b38819a2f26c44/benchmarks/fft-3d
    WSE-3 commands (commands_wse3.sh):
      cslc --arch=wse3 ./layout.csl --fabric-dims=11,6 --fabric-offsets=4,1
        --params=N:16,NUM_PENCILS_PER_DIM:4,FP:1 --memcpy --channels=1 -o out
      cs_python run.py --name out --real --norm 1
    Device launches covered by this contract:
      csfftExecR2C(1) *)

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** In-place 16x16x16 forward real-to-complex FFT. For real input ignore the
    imaginary lanes; return all complex bins in the original layout. PE
    (x/4,y/4) holds real/imaginary pairs at pair index 16*z + 4*(y mod 4) + (x
    mod 4). Transform z, x, y pencils, dividing by 4 per axis (ortho, total
    1/64). The interleaved cos/sin half-table is replicated for timing. For
    arbitrary tables each pencil uses its own PE's table in cyclic axis order,
    negating sine only for forward transforms.

    All arithmetic is exact over R. Inputs are arbitrary reals; every other
    field is private scratch with arbitrary initial contents. Every PE must
    complete all of its phases, every channel must drain, and the kernel must
    be race-free and deadlock-free. *)

Definition grid : nat * nat := (4, 4).

Definition abi : list external_field := [
  ExtField "twiddle"%string 16 F32 Input false;
  ExtField "samples"%string 512 F32 InOut false
].

Definition pes : list pe := grid_pes grid.
Definition inputs := pe -> string -> nat -> R.
Definition atPE (x y : nat) : pe := (Z.of_nat x, Z.of_nat y).
Definition cells (ms : pe -> @memory R) (p : pe) (f : string) : list R := ms p (named f).
Definition tab (n : nat) (f : nat -> R) : list R := map f (seq 0 n).
Definition rsum (n : nat) (f : nat -> R) : R := fold_right Rplus 0%R (tab n f).

Definition fftPair := (R * R)%type.

Definition fftLane (i : nat) (a : fftPair) : R :=
  if Nat.even i then fst a else snd a.

Definition fftProduct (u : inputs) (p : pe) (j : nat) (a : fftPair) : fftPair :=
  let c := u p "twiddle"%string (2 * j) in
  let s := u p "twiddle"%string (2 * j + 1) in
  let b := (- s)%R in
  ((c * fst a - b * snd a)%R, (c * snd a + b * fst a)%R).

Fixpoint fftBin (u : inputs) (p : pe) (depth stride : nat)
    (f : nat -> fftPair) (k : nat) {struct depth} : fftPair :=
  match depth with
  | O => f 0
  | S d =>
      let h := Nat.pow 2 d in
      let j := k mod h in
      let a := fftBin u p d (2 * stride) (fun i => f (2 * i)) j in
      let odd := fftBin u p d (2 * stride) (fun i => f (2 * i + 1)) j in
      let b := fftProduct u p (stride * j) odd in
      if Nat.ltb k h then ((fst a + fst b)%R, (snd a + snd b)%R)
      else ((fst a - fst b)%R, (snd a - snd b)%R)
  end.

Definition fftLine (u : inputs) (p : pe) (f : nat -> fftPair) (k : nat) : fftPair :=
  let a := fftBin u p 4 1 f k in
  ((fst a / 4)%R, (snd a / 4)%R).

Definition pencilPE (x y : nat) : pe := atPE (x / 4) (y / 4).

Definition fftInput (u : inputs) (x y z : nat) : fftPair :=
  let f := u (pencilPE x y) "samples"%string in
  let i := 2 * (16 * z + 4 * (y mod 4) + x mod 4) in
  (f i, 0%R).

Definition alongZ (u : inputs) (x y kz : nat) : fftPair :=
  fftLine u (pencilPE x y) (fftInput u x y) kz.

Definition alongX (u : inputs) (kx y kz : nat) : fftPair :=
  fftLine u (pencilPE y kz) (fun x => alongZ u x y kz) kx.

Definition alongY (u : inputs) (kx ky kz : nat) : fftPair :=
  fftLine u (pencilPE kz kx) (fun y => alongX u kx y kz) ky.

Definition correct (u : inputs) (ms : pe -> @memory R) : Prop :=
  forall px py : nat, px < 4 -> py < 4 ->
    cells ms (atPE px py) "samples"%string = tab 512 (fun i =>
      let j := i / 2 in
      let kx := 4 * px + j mod 4 in
      let ky := 4 * py + (j / 4) mod 4 in
      fftLane i (alongY u kx ky (j / 16))).

(** Standard obligations; prove them with [SymRun.std_valid_intro]. *)
Definition valid : kernel -> list pe -> Prop := SymRun.std_valid grid abi correct.
(* END PUBLIC CONTRACT *)

End Spec.
