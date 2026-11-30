# Project Fact Check

**Companion to:** `MTP_Complete_Presentation_and_Viva_Guide.html` / `.pdf`
**Checked on:** 2026-11-30, against the local copy of the repository `MTP_Ghost_Imaging/`
**Method:** read source code, configs, result CSV/JSON files and reports; recomputed derived values (differences, ratios) from the stored numbers. No model was re-run: this copy has no checkpoints or data arrays.

---

## 0. Critical correction to the original brief

The brief gave this "verified" table:

| Shots | E1 PSNR (brief) | E4a PSNR (brief) |
|---|---:|---:|
| 500 | 21.35 | 21.21 |
| 1000 | 22.85 | 22.80 |
| 2000 | 24.60 | 24.45 |
| 5000 | 26.78 | 26.65 |

**This is wrong: the columns are swapped.** `02_DiffTransFuse/reports/final_test_evaluation/test_summary.csv` contains:

| Shots | E1 PSNR | E4a PSNR | E4a − E1 (paired, `paired_bootstrap.csv`) | 95% CI |
|---|---:|---:|---:|---|
| 500 | 21.2124 | 21.3547 | +0.1423 | [+0.1296, +0.1553] |
| 1000 | 22.8002 | 22.8495 | +0.0494 | [+0.0289, +0.0675] |
| 2000 | 24.4527 | 24.5989 | +0.1462 | [+0.1350, +0.1584] |
| 5000 | 26.6512 | 26.7795 | +0.1284 | [+0.1198, +0.1364] |

`evaluate_final_test.py` labels each method's predictions explicitly (`method_preds = {"E1": e1_preds, …, "E4a": e4a_preds}`) and computes the paired difference as `paired_bootstrap_ci(target, e4_preds, e1_preds)`, i.e. E4a − E1. There is no sign of a labelling error, so **E4a outperforms E1 in PSNR at every N**. The gain is statistically significant but small (≈1–3.5% lower MSE). The guide uses the CSV values and explains this correction.

---

## 1. Facts verified from code

| Fact | Evidence |
|---|---|
| Patterns are i.i.d. Bernoulli(p=0.5), binary uint8, from `np.random.default_rng(seed)` | `01_UNet_Baseline/src/ghost_imaging.py: generate_patterns, pattern_batches`; `evaluate_final_test.py: pattern_batches` |
| Bucket B_i = Σ P_i·O (float64, noise-free); reference R_i = Σ P_i | `ghost_imaging.py: bucket_measurements, reference_intensity` |
| GI = ⟨(B−⟨B⟩)(P−⟨P⟩)⟩; DGI = ⟨B P⟩ − (⟨B⟩/⟨R⟩)⟨R P⟩; calibrated estimate = DGI/σ² + k, σ² = 0.25, clipped to [0,1] | `src/reconstruction.py`; `StreamingDGI.estimate` in `evaluate_final_test.py` |
| Shot counts 500/1000/2000/5000/10000 are nested prefixes of one sequence | `SHOTS` in `ext_common.py`, `dataset.py`, `evaluate_final_test.py`; streaming read-out |
| Training pool seed = 30,000,000 + 10,000·k + i, K = 32 sequences; val seeds 2040–2042; Stage-1 eval seeds 2026–2029 (+7000 for re-test); final test seeds 3040–3042; dataset seed 42 | `scripts/microscopy_extension/ext_common.py`, `ext_build_dataset.py`, `evaluate_final_test.py` |
| Preprocessing: sRGB → linear (IEC 61966-2-1) → Y = 0.2126R + 0.7152G + 0.0722B → clip [0,1], no per-image normalisation | `ext_build_dataset.py: to_object`; `ghost_imaging.py: LUMA_WEIGHTS` |
| Duplicate screening: pixel MD5, pHash over 8 dihedral variants, dHash, 32×32 NCC; low-information rule std < 0.005 | `ext_build_dataset.py` |
| E1 UNetGI: base 32, depth 3, [Conv3×3-ReLU]×2 blocks, MaxPool2, ConvTranspose 2×2, concat skips, 1×1 linear head, Kaiming init, no normalisation | `src/unet_gi.py` (both stages) |
| E1 recipe: Adam 1e-4, MSE, batch 16, ≤80 epochs, patience 10, seed 0, deterministic CUDA | `ext_train.py` docstring; `EXPERIMENTS.md` |
| E2: same UNetGI; loss = MSE + λ_ssim(1−SSIM) + λ_edge·L1(Sobel); E2a (0.1, 0), E2b (0, 0.05), E2c (0.1, 0.05); Adam 1e-4, 80 epochs, patience 10 | `src/losses_v2.py`, `configs/e2*.yaml`, `train_e2.py` |
| SSIM loss: 11×11 Gaussian window σ=1.5, C1=0.01², C2=0.03² | `losses_v2.py: ssim_loss` |
| E3 DiffusionUNet: input [r_t, DGI] (2 ch), ResBlocks with GroupNorm + SiLU + additive time embedding (sinusoidal 128 → MLP), strided-conv down / ConvT up, concat skips, linear ε output | `src/unet_diffusion.py` |
| E3 diffusion: T=1000, linear β 1e-4→0.02, ε-prediction, residual r₀ = O − DGI, L1 noise loss (E3a), + 0.1·SSIM on reconstruction (E3b), DDIM η=0 with 100 steps, starting from `torch.randn` | `src/diffusion.py`, `train_e3.py`, `configs/e3*.yaml` |
| E3 training: AdamW 1e-4, batch 16, ≤100 epochs, patience 15, grad-clip 1.0; best checkpoint chosen by **validation noise loss**, not image PSNR | `train_e3.py` |
| E4 TransFusionNet: frozen E3a encoder fed `cat([dgi, dgi])` at t=0 under `no_grad`; 64 tokens × 256 + learnable positional embedding; 4 pre-norm blocks, 4-head `nn.MultiheadAttention`, FFN ×4 with GELU; final LayerNorm; decoder ConvT 4×4 s2 ×3 with FusionBlock = concat(up, skip, resized DGI) → 2×(Conv3×3-GN-SiLU) → SE (reduction 4, min 16); Conv3×3 linear head | `src/transformer_fusion.py` |
| **E4 uses self-attention only** (`self.attn(normed, normed, normed)`); no cross-attention anywhere; decoder fusion = concatenation + conv + squeeze-and-excitation | `transformer_fusion.py: TransformerBlock.forward, FusionBlock` |
| E4a loss = MSE; E4b loss = MSE + 0.1·ssim_loss(clamp(Ô), O); AdamW 1e-4, batch 16, ≤100 epochs, patience 15, grad-clip 1.0 | `train_e4.py`, `configs/e4a_mse.yaml`, `configs/e4b_mse_ssim.yaml` |
| Test set is never loaded during training (`GIDataset` asserts split ∈ {train, val}); final eval asserts zero ID overlap; inference under `@torch.no_grad()` | `src/dataset.py`, `evaluate_final_test.py` |
| Latency benchmark: CUDA, batch 1, input `torch.randn(1,1,64,64)`, 5 warm-up + 20 timed reps with `cuda.synchronize`, N=1000 models | `evaluate_final_test.py: benchmark_latency` |
| Poisson noise (Stage 1 only): B′ = Poisson(s·B)/s, levels p05/p10/p30 | `scripts/poisson_noise/ext_poisson_common.py` (LEVELS line 33, update ~line 96) |
| Unit tests: 20 + 17 + 20 = 57 test functions | `02_DiffTransFuse/tests/*.py` (counted `def test`) |
| CLI arguments: `train_e2/e3/e4.py --config --shot-count [--epochs --lr --batch-size --seed --device --no-manifest-check]`; `evaluate_e2.py --shot-count --frozen-root --e2-config --device --save-figures`; `evaluate_e3.py --e3-config --shot-count [--ddim-steps]`; `evaluate_e4.py --e4-config --shot-count`; `evaluate_final_test.py` takes no arguments; `ext_train.py --target {clean,dgi10k} --shots N`; `ext_poisson_train.py --level --shots` | argparse blocks in each script |

## 2. Facts verified from result files

| Fact | Value | File |
|---|---|---|
| Final test: PSNR / SSIM / MSE / r / edge-r per method and N | see guide §6.2 (all 24 rows) | `final_test_evaluation/test_summary.csv` |
| Paired bootstrap CIs (E4a−E1, E4b−E1; PSNR, SSIM) | 16 rows; E4b−E1 PSNR not significant at N=1000, E1 significantly better at N=5000 (−0.0603) | `paired_bootstrap.csv` |
| Latency (ms) | E1 1.05, E3a 275.26, E4a 4.46, E4b 4.46 → 61.7× (E3a/E4a), E4 ≈ 4.2× E1 | `latency_benchmark.csv` |
| Test config | 2000 images, seeds 3040–3042, 2000 bootstrap resamples, DDIM 100, device cuda | `test_evaluation_config.yaml` |
| Checkpoint hashes | 20 SHA-256 lines | `checkpoint_hashes.txt` |
| Validation results for E2a/b/c, E3a/b, E4a/b (and E1, DGI) | e.g. E1 val PSNR 20.934/22.524/24.119/26.312 | `02_DiffTransFuse/results/*_eval_N*/summary.json` (24 files) |
| Dataset: 11,524 candidates, 1 exact duplicate removed (blood), 47 low-information flagged, 3,500/500/1,000 per subset | | `outputs/extension_medmnist_microscopy/dataset/dataset_report.json` |
| E1 params 1,925,025; best epochs 79/80/59/79; N=2000 stopped early at 69; wall time 1735–1968 s | | `models/target_clean/model_*/training_report.json` |
| Stage-1 E1 test (seeds 2026–2029): AI-original PSNR 21.33/22.88/24.43/26.66, SSIM 0.583/0.671/0.741/0.821; DGI-10000 PSNR 19.70, SSIM 0.534 | | `results/target_clean/test/aggregate_metrics.csv` |
| Stage-1 pass rule vs DGI-10000: all → fails at 500 (Pearson-r lower bound −0.048), passes 1000+; blood passes from 500; tissue passes only at 5000 | | `results/target_clean/test/comparisons.csv` |
| E1 N=1000 training: final selection MSE ≈ 0.0076 vs DGI-1000 val MSE 0.0959 | | `model_1000/loss_curves.png`, `training_report.json` |
| CGI vs DGI on onion image: DGI ≫ CGI at all N | | `outputs/phase1b_dgi/C_16_64px/metric_curves_cgi_vs_dgi.png` |
| Frozen-file integrity: extension manifest 92 present files, 0 mismatches; Poisson manifest 129 present, 0 mismatches | recomputed MD5 on 2026-11-30 | `FREEZE_MANIFEST_extension.md5`, `FREEZE_MANIFEST_poisson.md5` |
| Gallery image identities: index 0000 = blood_test_002765; 1499 = blood_test_002103; 2999 = blood_test_003004 (multi-cell blood); 4499 = path_test_006597 (tissue) | read from figure titles | `final_test_evaluation/figures/` |

## 3. Facts that could not be verified

| Item | Why |
|---|---|
| Any re-execution of training/evaluation | no `.pt` checkpoints, no `pool_train.npy`, `selection_val.npz`, `objects_64.npz` or raw MedMNIST files in this copy |
| Onion-study numbers (341/75/74 images; AI-1000 passes) | images not in repo; only documented in `EXPERIMENTS.md` and plots |
| E3/E4 training logs and per-epoch curves | `02_DiffTransFuse/logs/` and `checkpoints/` are not in this copy; best epochs and run times come only from the reports |
| E4 parameter split (transformer ≈ 3.175 M, decoder ≈ 1.285 M) | from `E4_TRANSFORMER_FUSION.md`; the transformer figure agrees with a hand count (4 × 789,760 + 16,384 + 512 = 3,175,936) |
| Feature cosine similarity 0.81 (e1) / 0.38 (mid) and input-strategy variances (0.86, …) | reported in `E4_AUDIT_REPORT.md` / `E4_TRANSFORMER_FUSION.md`; the analysis script is not in the repo |
| Validation-phase latency 301.9 / 4.8 ms (62.3×) | `E4_AUDIT_REPORT.md` only |
| GPU model used for training and benchmarks | not recorded anywhere |
| The 64×64 pattern image `random_binary_pattern.png` | its claimed source `presentation/assets/pattern_seed2026_1.png` is no longer in the repo |
| Any final presentation (.pptx/.pdf) | none present; the guide's 18-slide script is a recommendation |
| Rationale "p = 0.5 maximises σ²" | standard reasoning; no experiment with other p exists |

## 4. Inconsistencies discovered

1. **Brief vs results:** E1/E4a PSNR columns swapped in the brief (§0).
2. **README commands are wrong for E3/E4:** `train_e3.py --shots 1000` and `train_e4.py --shots 1000 --loss mse|mse_ssim` do not match the parsers (`--config`, `--shot-count`; loss is set by the config).
3. **README mentions folders not present:** `01_UNet_Baseline/presentation/`, `02_DiffTransFuse/logs/`, `02_DiffTransFuse/checkpoints/`.
4. **Hard-coded paths differ between code and recorded config:** scripts use `/home/ss_students/Downloads/MTP_Ghost_Imaging/...`; `test_evaluation_config.yaml` and `checkpoint_hashes.txt` record `/home/ss_students/Downloads/Onion-CNN-Final.v1-onion-original-v1.yolov8` and `/home/ss_students/Downloads/ghost_imaging_v2`. So the scripts were renamed or edited after the final run.
5. **Script layout vs manifests:** Stage-1 scripts are under `scripts/<group>/`, but manifests list them at the project root, and `ext_common.ROOT = Path(__file__).parent`. They will not find `data/`/`outputs/` from the current location.
6. **`FREEZE_MANIFEST_phase1_phase2.md5`** (onion) is referenced in `REPRODUCIBILITY.md` and the training scripts but is absent. The code manifest is at `audit/reproducibility/` rather than `07_Reproducibility_and_Audit/`.
7. **Comment vs behaviour in `TransFusionNet.__init__`:** the comment says the encoder is "not registered as submodule", but `self.encoder = frozen_encoder` does register it (hence frozen count = 2,999,393 and encoder weights in the state dict). Harmless, but the comment is inaccurate.
8. **"Frozen E3 encoder (3.0 M params)"** in README: 2,999,393 is the whole E3 network. TransFusionNet only *uses* `time_mlp`, `enc1–3`, `down1–3` and `mid` ≈ 1,656,672 parameters (sum of the module counts in `E3_DESIGN_AND_VALIDATION.md` §3.2); the E3 decoder is unused.
9. **README limitation 7** ("most best checkpoints fall near the 80-epoch cap") is true of E1 but not of E4 (best epochs 32–76 of a 100-epoch budget).
10. **The earlier guide** (`Ghost_Imaging_Complete_Project_Guide.html`, `HTML_GUIDE_VALIDATION.md`) labels `test_N500_2999` / `test_N5000_2999` as "tissue"; they show **blood_test_003004** (multi-cell blood). Tissue examples are index 4499. Earlier files were left untouched; the new guide uses the correct labels.
11. **Two different E1 test numbers exist** (Stage-1 seeds 2026–2029: 21.33 dB at N=500; final test seeds 3040–3042: 21.21 dB). Both are valid; always state which one is quoted.
12. **Selection rules differ:** E1 picks one realisation per image per epoch with `default_rng([0, epoch])`; E2–E4 use `torch.randint` per item. These are similar in spirit but not identical sampling.
13. `requirements.txt` lacks `pyyaml` (needed by all Stage-2 scripts) and records a CPU torch build, whereas Stage 2 ran on CUDA.

## 5. Missing evidence

- No controlled ablation for E4 (random frozen encoder, trainable encoder, no transformer, capacity-matched U-Net).
- No repeated training seeds; no run-to-run variance.
- No paired significance test for E2a vs E1 or E3a vs E1 on the final test (only E4a/E4b vs E1).
- No saved error maps or prediction arrays. The guide's error maps are **illustrative**, computed from the 8-bit panels of the saved figures.
- No GPU/hardware description for the benchmark.
- No measurement-consistency (physics) loss was ever enabled (`meas_loss` exists but is unused).
- E2–E4 never tested with noise.

## 6. Do not present these as established results

- "E1 beats E4a in PSNR" (false; see §0).
- "E4's gain comes from diffusion-pretrained features" or "from the transformer" (no ablation; encoder input is out of distribution).
- "E4 uses cross-attention" (false; self-attention only).
- "E4b is the best model" (best SSIM only; PSNR tied with E1 at N=1000 and significantly worse at N=5000).
- "Diffusion improved reconstruction" (E3 is 2.2–2.8 dB worse).
- "Robust to realistic noise" (only Poisson bucket noise, Stage-1 E1 only).
- Any optical/hardware result, photon-dose reduction, or clinical applicability.
- Generalisation to other microscopy datasets or resolutions.
- That p = 0.5 was experimentally optimised.
- Toy-simulation PSNRs (6.2 / 8.3 / 13.1 / 18.9 dB) and the 2×2 hand example in the guide: these are teaching illustrations, not project results.

## 7. Files created for the guide (nothing else modified)

- `03_Final_MTP_Report/MTP_Complete_Presentation_and_Viva_Guide.html`
- `03_Final_MTP_Report/MTP_Complete_Presentation_and_Viva_Guide.pdf`
- `03_Final_MTP_Report/PROJECT_FACT_CHECK.md` (this file)
- `03_Final_MTP_Report/guide_assets/` (53 images: 19 copied unchanged from the repository, 24 illustrative error maps + 1 colour bar, 9 toy-simulation images)

No file in `01_UNet_Baseline/`, `02_DiffTransFuse/`, `docs/`, or the earlier `03_Final_MTP_Report/{assets,images}` was modified.
