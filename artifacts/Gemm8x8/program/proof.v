apply SymRun.std_valid_intro; [vm_compute; reflexivity|].
intros u S ms H. unfold Spec.correct, Spec.cells. intros x y Hx Hy.
rewrite !H.
destruct x as [|[|[|[|x]]]]; try lia; destruct y as [|[|[|[|y]]]]; try lia;
SymRun.sym_cells; unfold Spec.tab, Spec.rsum, Spec.atPE; cbn; SymRun.cells_eq.
Show.
