From Stdlib Require Import Reals ZArith List String Bool Arith Lia.
From SpatialCSL Require Import SpadaIR SpadaSemantics SpadaArithmetic SpadaDataflow SpadaRaces SpadaDeadlock JobSpec SymRun.
Import ListNotations Spada JobSpec.
Open Scope list_scope.

(** * Cerebras SDK benchmarks/conjugate-gradient

    https://github.com/Cerebras/sdk-examples/tree/d19f2ca3e51285fc5904c78643b38819a2f26c44/benchmarks/conjugate-gradient
    WSE-3 commands (commands_wse3.sh):
      cslc ./src/layout.csl --arch wse3 --fabric-dims=12,7
        --fabric-offsets=4,1 --params=width:5,height:5,MAX_ZDIM:5
        --params=BLOCK_SIZE:2 --params=C0_ID:0 --params=C1_ID:1
        --params=C2_ID:2 --params=C3_ID:3 --params=C4_ID:4 --params=C5_ID:5
        --params=C6_ID:6 --params=C7_ID:7 --params=C8_ID:8 -o=out --memcpy
        --channels=1 --width-west-buf=0 --width-east-buf=0
      cs_python ./run.py -m=5 -n=5 -k=5 --latestlink out --channels=1
        --width-west-buf=0 --width-east-buf=0 --zDim=5 --run-only --max-ite=2
    Device launches covered by this contract:
      f_cg_init(5), f_spmv_Ax, f_residual, f_update_p(1), f_spmv_Ap, f_eta,
      f_update_x_r_rho, f_update_p(2), f_spmv_Ap, f_eta, f_update_x_r_rho *)

Module Spec <: JobSpec.JOB_SPEC.

(* BEGIN PUBLIC CONTRACT *)
(** Conjugate gradient. Start from vecX with right-hand side vecB. Run exactly
    two iterations (the SDK iteration cap), without host convergence tests.
    All dot products span all 125 cells. Return the iterate in vecX and the
    global squared residual norm in residualSq[0] at PE (0,0). Each PE (x,y)
    owns z=0..4. A uses that PE's stencil_coeff in order west (x-1), east
    (x+1), south (y+1), north (y-1), bottom (z-1), top (z+1), center. Use zero
    outside the cube. Coefficients can vary across PEs, but are shared across
    z.

    All arithmetic is exact over R. Inputs are arbitrary reals; every other
    field is private scratch with arbitrary initial contents. Every PE must
    complete all of its phases, every channel must drain, and the kernel must
    be race-free and deadlock-free. *)

Definition grid : nat * nat := (5, 5).

Definition abi : list external_field := [
  ExtField "vecB"%string 5 F32 Input false;
  ExtField "vecX"%string 5 F32 InOut false;
  ExtField "stencil_coeff"%string 7 F32 Input false;
  ExtField "residualSq"%string 1 F32 Output false
].

Definition pes : list pe := grid_pes grid.
Definition inputs := pe -> string -> nat -> R.
Definition atPE (x y : nat) : pe := (Z.of_nat x, Z.of_nat y).
Definition cells (ms : pe -> @memory R) (p : pe) (f : string) : list R := ms p (named f).
Definition tab (n : nat) (f : nat -> R) : list R := map f (seq 0 n).
Definition rsum (n : nat) (f : nat -> R) : R := fold_right Rplus 0%R (tab n f).

Definition volume := pe -> nat -> R.

Definition readVolume (u : inputs) (name : string) : volume :=
  fun p => u p name.

Definition writesVolume (ms : pe -> @memory R) (name : string) (v : volume) : Prop :=
  forall p, In p pes -> cells ms p name = tab 5 (v p).

Definition stencil7 (u : inputs) (v : volume) (p : pe) (z : nat) : R :=
  let '(x,y) := p in
  let c := u p "stencil_coeff"%string in
  let west := if Z.eqb x 0 then 0%R else v ((x-1)%Z,y) z in
  let east := if Z.eqb x 4 then 0%R else v ((x+1)%Z,y) z in
  let south := if Z.eqb y 4 then 0%R else v (x,(y+1)%Z) z in
  let north := if Z.eqb y 0 then 0%R else v (x,(y-1)%Z) z in
  let bottom := if Nat.eqb z 0 then 0%R else v p (Nat.pred z) in
  let top := if Nat.eqb z 4 then 0%R else v p (S z) in
  (c 0%nat * west + c 1%nat * east + c 2%nat * south + c 3%nat * north +
   c 4%nat * bottom + c 5%nat * top + c 6%nat * v p z)%R.

Definition volumeDot (v w : volume) : R :=
  fold_right Rplus 0%R (map (fun p => rsum 5 (fun z => (v p z * w p z)%R)) pes).

Definition addScaled (v : volume) (a : R) (w : volume) : volume :=
  fun p z => (v p z + a * w p z)%R.

Definition initialResidual (u : inputs) (x : volume) : volume :=
  addScaled (readVolume u "vecB"%string) (-1)%R (stencil7 u x).

Definition precondition (u : inputs) (r : volume) : volume := r.

Definition solveTwo (u : inputs) : volume * volume :=
  let x0 := readVolume u "vecX"%string in
  let r0 := initialResidual u x0 in
  let p1 := precondition u r0 in
  let rho0 := volumeDot r0 p1 in
  let w1 := stencil7 u p1 in
  let alpha1 := (rho0 / volumeDot p1 w1)%R in
  let x1 := addScaled x0 alpha1 p1 in
  let r1 := addScaled r0 (-alpha1)%R w1 in
  let z1 := precondition u r1 in
  let rho1 := volumeDot r1 z1 in
  let p2 := addScaled z1 (rho1 / rho0)%R p1 in
  let w2 := stencil7 u p2 in
  let alpha2 := (rho1 / volumeDot p2 w2)%R in
  (addScaled x1 alpha2 p2, addScaled r1 (-alpha2)%R w2).

Definition correct (u : inputs) (ms : pe -> @memory R) : Prop :=
  let '(x,r) := solveTwo u in
  writesVolume ms "vecX"%string x /\
  cells ms (atPE 0 0) "residualSq"%string = [volumeDot r r].

(** Standard obligations; prove them with [SymRun.std_valid_intro]. *)
Definition valid : kernel -> list pe -> Prop := SymRun.std_valid grid abi correct.
(* END PUBLIC CONTRACT *)

End Spec.
