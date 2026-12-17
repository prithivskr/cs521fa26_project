apply SymRun.std_valid_intro; [vm_compute; reflexivity|].
intros u S ms H. unfold Spec.correct, Spec.cells. rewrite H. SymRun.sym_cells.
unfold Spec.rsum, Spec.tab, Spec.atPE.
cbn [map seq fold_right Nat.div Nat.modulo Nat.divmod Nat.mul Nat.add Nat.sub fst snd Z.of_nat Pos.of_succ_nat Pos.succ].
SymRun.cells_eq.
