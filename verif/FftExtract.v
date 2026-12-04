From Stdlib Require Import Extraction ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlNativeString.
From SpatialCSL Require Import Fft.
Extraction Language OCaml.
Extraction "_build/fft_generated.ml"
  Fft.fft1d_4_baseline_json Fft.fft1d_4_fused_json
  Fft.fft1d_8_baseline_json Fft.fft1d_8_fused_json
  Fft.fft2d_baseline_json Fft.fft2d_fused_json
  Fft.fft1d_8_batch_baseline_json Fft.fft1d_8_batch_fused_json
  Fft.fft2d_batch_baseline_json Fft.fft2d_batch_fused_json.
