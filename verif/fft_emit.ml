let () =
  let directory = "generated-spada" in
  if not (Sys.file_exists directory) then Sys.mkdir directory 0o755;
  List.iter (fun (name, text) ->
    let out = open_out_bin (Filename.concat directory name) in
    Fun.protect ~finally:(fun () -> close_out out) (fun () -> output_string out text))
    ["fft1d-4-baseline.json",       Fft_generated.Fft.fft1d_4_baseline_json;
     "fft1d-4-fused.json",          Fft_generated.Fft.fft1d_4_fused_json;
     "fft1d-8-baseline.json",       Fft_generated.Fft.fft1d_8_baseline_json;
     "fft1d-8-fused.json",          Fft_generated.Fft.fft1d_8_fused_json;
     "fft2d-baseline.json",         Fft_generated.Fft.fft2d_baseline_json;
     "fft2d-fused.json",            Fft_generated.Fft.fft2d_fused_json;
     "fft1d-8-batch-baseline.json", Fft_generated.Fft.fft1d_8_batch_baseline_json;
     "fft1d-8-batch-fused.json",    Fft_generated.Fft.fft1d_8_batch_fused_json;
     "fft2d-batch-baseline.json",   Fft_generated.Fft.fft2d_batch_baseline_json;
     "fft2d-batch-fused.json",      Fft_generated.Fft.fft2d_batch_fused_json]
