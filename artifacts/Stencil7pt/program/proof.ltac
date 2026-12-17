apply SymRun.std_valid_intro; [vm_compute; reflexivity|].
intros u S ms H. unfold Spec.correct, Spec.writesVolume, Spec.cells. intros p Hp.
unfold Spec.pes, Spec.grid, grid_pes in Hp. simpl in Hp.
repeat destruct Hp as [<-|Hp]; try contradiction;
rewrite H; SymRun.sym_cells; unfold Spec.tab, Spec.stencil7, Spec.readVolume; cbn; SymRun.cells_eq.
