apply SymRun.std_valid_intro; [vm_compute; reflexivity|].
intros u S ms H. unfold ChainReduce16.Spec.correct, ChainReduce16.Spec.cells. rewrite !H. SymRun.sym_cells.
unfold ChainReduce16.Spec.tab, ChainReduce16.Spec.rsum, ChainReduce16.Spec.atPE. cbn. SymRun.cells_eq.
Show.