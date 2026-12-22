# Research Summary: Subject-Disjoint Emotion Recognition on DREAMER with Cross-Modal Self-Supervised Pre-training (RoboDINO-Bio)

> **Status:** Complete — all **21 / 21** original notebook cells executed cleanly on raw `DREAMER.mat` (**0 errors**, **20 / 20** saved model checkpoints, exact determinism between Sections 15 and 16).  
> **Companion Visuals:** [dreamer_visual_report.md](dreamer_visual_report.md) (5 camera-ready 300-DPI figures).

---

## Abstract (TL;DR)

This study rigorously evaluates **subject-disjoint emotion recognition** on the raw **DREAMER** EEG + ECG dataset (23 subjects, 18 video clips, 414 trials) comparing carefully engineered classical baselines against **RoboDINO-Bio**, a self-supervised DINO-style dual-modality (EEG ↔ ECG) representation learner. Classical Leave-One-Subject-Out (LOSO) baselines reliably beat chance on extreme-tertile **Valence** (`0.629` Nested-CV, `0.647` Window-LR) and **Arousal** (`0.590` Nested-CV), though a **clip-prior oracle using no EEG at all achieves `0.915`** — exposing strong stimulus-identity confounding (**64%** of valence variance is explained by clip ID). RoboDINO-Bio trained stably across all 20 fold models (v1, `full`, `intra_only`, `wide`; 0 NaNs, no prototype collapse), reaching a peak Arousal balanced accuracy of **`0.630`** (`wide` EEG-only window probe, AUC `0.649`) and beating a 20-draw random-init distribution before correction on Valence median split (`full`: `0.602` trial / `0.618` window, `p_emp = 0.048`). However, under strict **Holm multiple-testing correction**, **`0 / 30`** paired subject-level comparisons reached significance (*p* < 0.05), cross-modal pre-training (`full`) showed no significant gain over intra-modal pre-training (`intra_only`), and ECG/HRV fusion failed to improve accuracy. The clearest practical advantages of self-supervised pre-training emerged in the **low-label regime (10–25% labels)** and under **3-channel EEG dropout (`+8.8 pp` vs random-init)**.

---

## 1. Research Questions

1. **Benchmark:** How accurately can classical EEG+ECG features recognize Valence and Arousal on DREAMER under strict **subject-disjoint** evaluation?
2. **Confound check:** How much of the reported performance is driven by physiological emotion vs simply recognizing *which movie clip* was shown?
3. **Self-supervised pre-training:** Does **RoboDINO-Bio** (label-free DINO pre-training on raw 4 s EEG/ECG windows) outperform both:
   - a **20-draw distribution of random-init encoders** (ruling out lucky architecture/seed draws), and
   - strong **handcrafted baselines** on the exact same folds?
4. **Cross-modal ablation:** Does the cross-modal EEG ↔ ECG alignment loss (`full`) improve representations over intra-modal pre-training (`intra_only`)?
5. **ECG/HRV utility:** Does replacing the 4 s ECG-CNN with 7 trial-level handcrafted HRV features help?
6. **Practical SSL value:** Does pre-training help when **labels are scarce (10–25%)** or when **recordings are degraded** (noise, dead EEG channels, 50 Hz mains interference)?

---

## 2. Dataset & Methodology

- **Dataset:** Raw `DREAMER.mat` — **23 subjects × 18 film clips = 414 trials** (`67–394 s`, median `188 s`).
  - EEG: 14 channels @ `128 Hz` (`0.5–45 Hz` bandpass, `50 Hz` European mains notch, common-average reference, MAD artifact rejection `4×MAD` keeping `92.2%` stimulus / `91.0%` baseline windows).
  - ECG: 2 channels @ `256 Hz` (Pan-Tompkins-style R-peak detection for 7 trial HRV features; `35.0%` of trials had ≥1 missing HRV value, subject-median imputed).
- **Label definitions (per-subject normalized):**
  - *Primary headline tasks:* **Valence | extreme tertiles** (`n = 283`, `[142, 141]`) and **Arousal | extreme tertiles** (`n = 281`, `[142, 139]`).
  - *Secondary tasks:* Median splits (`n = 414`), 4-class VA quadrants (`n = 414`), and **clip-residualized Valence** (`Valence residual`, `n = 276`).
- **Anti-leakage protocol:**
  - Label-free baseline subtraction and per-subject z-scoring only.
  - All feature selection (`SelectKBest`), scaling, hyperparameter tuning (`Nested-CV` inner `GroupKFold`), and **self-supervised pre-training (`SCOPE="fold"`)** occur strictly inside the training subjects of each outer fold.
  - Statistical rigor: **subject-bootstrap 95% CIs (`B = 1000`)**, **permutation nulls (`n = 200`)**, **paired per-subject Wilcoxon tests**, **20-draw random-init null distribution**, and **Holm-Bonferroni correction** across the full test family.

---

## 3. Classical Baseline & Confound Findings (Cells 0–14)

| Task | Model | Balanced Acc | 95% CI | AUC | Wilcoxon *p* | Perm *p* |
|---|---|---:|---:|---:|---:|---:|
| **Valence \| extreme tertiles** | **Nested-CV (headline)** | **0.629** | 0.573–0.684 | 0.637 | 0.002 | — |
| Valence \| extreme tertiles | Window-LR | **0.647** | 0.605–0.687 | **0.699** | <0.001 | — |
| Valence \| extreme tertiles | Ensemble | 0.618 | 0.565–0.666 | 0.669 | 0.002 | — |
| Valence \| extreme tertiles | SVM | 0.604 | 0.547–0.659 | 0.630 | 0.002 | 0.015 |
| **Arousal \| extreme tertiles** | **Nested-CV (headline)** | **0.590** | 0.522–0.653 | 0.575 | 0.004 | — |
| Arousal \| extreme tertiles | SVM | 0.601 | 0.551–0.655 | 0.600 | 0.001 | 0.015 |
| **Dominance \| extreme tertiles** | **LogReg / Nested-CV** | **0.596 / 0.582** | 0.538–0.662 | 0.624 / 0.619 | — | — |
| Dominance \| extreme tertiles | LDA / SVM | 0.593 / 0.574 | 0.523–0.665 | 0.619 / 0.598 | — | — |
| Valence \| median split | LDA / Window-LR | 0.641 / 0.638 | 0.604–0.683 | 0.669 / 0.684 | <0.001 | — |
| Arousal \| median split | Ensemble / SVM | 0.525 / 0.526 | 0.477–0.573 | 0.527 / 0.504 | 0.148–0.161 | 0.269 |
| VA quadrants (4-class) | LogReg | 0.296 | — | — | — | *(chance 0.25)* |
| **Valence residual (clip removed)** | SVM | **0.576** | 0.527–0.629 | 0.596 | **0.024** | — |
| **Clip-prior oracle (NO EEG)** | Oracle | **0.915** | — | **0.960** | — | — |

- **Feature-block ablation (`SVM`):** Spectral/time-domain EEG features carry the signal (`Hjorth 0.604`, `Ratios 0.583`, `Asym 0.576`, `DE 0.565` on Valence); `DE variability` (`0.459`) and `ECG HRV` alone (`0.495`) are near chance.
- **Stimulus-identity confound:** **64%** of valence variance is explained by clip ID (`oracle = 0.915`). Physiological features still decode clip ID above chance (`15.9%` vs `5.6%` chance, 18 classes), and removing clip mean drops Valence SVM from `0.604` → **`0.576`**, proving genuine—but modest—within-clip physiological signal.
- **Subject-dependent vs subject-independent:** Within-subject 5-fold CV actually scored *lower* (`0.559` Valence, `0.543` Arousal) due to very small per-subject sample counts (~12 extreme trials/subject).

---

## 4. RoboDINO-Bio Self-Supervised Models (Cells 15–16)

- **Architecture:** EEGNet-style temporal/spatial/separable CNN (`21k` params; `wide` 4× wider) + 1D strided ECG CNN (`373k` params), GroupNorm throughout, shared `K = 512` prototype DINO heads, EMA teacher, centering + sharpening, multi-crop (2 global 3 s + 2 local 1.5 s views), plus neighbouring-window positives inside each recording.
- **Training stability:** All **20 / 20 checkpoints** (`v1` 30 ep, `full` 20 ep, `intra_only` 20 ep, `wide` 20 ep × 5 folds) converged smoothly with **0 NaNs** and healthy marginal prototype entropy (`5.05–5.54 nats` vs uniform ceiling `6.24`), confirming **no representation collapse**.
- **Best subject-disjoint results across runs (Section 15 v2, 5 folds):**
  - **Valence | extreme tertiles:** `full` & `intra_only` EEG+ECG window probe = **`0.625`** (AUC `0.662` / `0.654`) vs Handcrafted Window-LR **`0.633`** (AUC `0.694`, same folds).
  - **Arousal | extreme tertiles:** **`wide` EEG-only window probe = `0.630` (AUC `0.649`, *p* < 0.001)** — highest single Arousal score in the entire study.
  - **Valence | median split:** `full` EEG+ECG window probe = **`0.634`**, `full` EEG-only window probe = **`0.618`** vs Handcrafted Window-LR **`0.640`**.
  - **Valence residual (clip removed):** `full` EEG+ECG trial = `0.562` (*p* = `0.017`) vs Handcrafted LR `k=40` = **`0.583`**.
  - **RoboDINO v1 (30 ep):** Valence extreme **`0.615`** (EEG+ECG) / **`0.622`** (+handcrafted); Arousal extreme `0.594` (+handcrafted).
- **Clip-ID confound check:** RoboDINO embeddings decode clip ID less strongly (`0.082–0.123`) than handcrafted features (`0.143`; chance `0.056`), while two-stage clip→valence AUC stays comparable (`0.576–0.644`).

---

## 5. Evidence Hardening — Section 16 (Cell 20)

All Section 16 re-evaluations reproduced Section 15 **identically to 3 decimal places** (`0.608`, `0.557`, `0.577`, `0.597`, `0.602`, `0.598`).

### A. Trained vs 20-Draw Random-Init Null (16.3)
- Trained encoders exceeded the 20-draw random-init mean in **11 / 12** cells (`+0.018` to `+0.078`).
- **Two cells hit raw empirical `p_emp = 0.048`:**
  - `full | Valence | median split | EEG (trial)`: **`0.602`** vs null `0.558 ± 0.028` (max `0.600`), raw Wilcoxon *p* = `0.039`
  - `full | Valence | median split | EEG (window)`: **`0.618`** vs null `0.557 ± 0.025` (max `0.606`), raw Wilcoxon *p* = `0.015`
- **After Holm correction over all 30 paired tests: `0 / 30` survived at *p* < 0.05** (lowest `p_holm = 0.136` where handcrafted LR beat `intra_only` Valence median split by `+0.084`).
- **Cross-modal loss (`full` vs `intra_only`):** No statistically significant difference on any task or probe (`p_raw` `0.069–0.726`, all `p_holm = 1.000`).

### B. ECG / HRV Fusion (16.4)
- HRV alone (7 features): Valence extreme `0.459`, Valence median `0.476`, Arousal extreme `0.580` (*p* = `0.067`).
- Fusing HRV or ECG-CNN embeddings with EEG **never significantly improved** accuracy; two fusions were **significantly worse** than EEG alone:
  - `intra_only | Valence | extreme`: EEG+HRV dropped `-0.042` (*p* = `0.004`).
  - `full | Valence | median`: EEG+ECG-CNN dropped `-0.054` (*p* = `0.022`).

### C. Low-Label Sweep (`intra_only`, 16.5)
| Task | Method | 10% | 25% | 50% | 100% |
|---|---|---:|---:|---:|---:|
| Valence \| extreme | **RoboDINO** | **0.558** | **0.596** | 0.561 | 0.608 |
| Valence \| extreme | Random-init | 0.521 | 0.549 | **0.569** | 0.592 |
| Valence \| extreme | Handcrafted LR | 0.540 | 0.538 | 0.548 | **0.625** |
| Arousal \| extreme | **RoboDINO** | **0.573** | **0.523** | **0.561** | **0.577** |
| Arousal \| extreme | Random-init | 0.514 | 0.488 | 0.509 | 0.490 |
| Arousal \| extreme | Handcrafted LR | 0.535 | 0.503 | 0.535 | 0.569 |

*RoboDINO shows its clearest benefit when training labels are scarce (10–25%).*

### D. Degradation Robustness (`intra_only`, 16.6)
| Task | Model | Clean | Noise (10 dB) | 3 Dead Ch (`ch3`) | 50 Hz Mains |
|---|---|---:|---:|---:|---:|
| Valence \| extreme | Random-init (mean) | 0.592 | 0.588 | 0.544 | **0.568** |
| Valence \| extreme | **RoboDINO** | **0.608** | **0.604** | **0.632** | 0.541 |
| Valence \| median | Random-init (mean) | 0.553 | 0.545 | 0.547 | **0.544** |
| Valence \| median | **RoboDINO** | **0.557** | **0.556** | **0.566** | 0.531 |

*Channel-dropout augmentation during pre-training yielded clear dead-channel resilience (`+0.088` on Valence extreme `ch3`).*

---

## 6. Honest Scientific Verdict

| Claim | Supported? | Evidence |
|---|---|---|
| Real emotion signal exists above chance (subject-disjoint) | **YES** | Classical Nested-CV: Valence `0.629` (*p*=`0.002`), Arousal `0.590` (*p*=`0.004`); residual Valence `0.576` (*p*=`0.024`) |
| DREAMER valence labels are strongly clip-driven | **YES** | Clip-prior oracle = **`0.915`** (64% variance explained by clip ID) |
| RoboDINO-Bio converges stably without collapse | **YES** | All 20 fold models trained cleanly (0 NaNs, H(marg) `5.05–5.54` / `6.24`) |
| RoboDINO-Bio beats random-init *after strict correction* | **NO (yet)** | Raw `p_emp = 0.048` on 2 cells, but **`0 / 30`** survive Holm correction (1 seed) |
| RoboDINO-Bio beats handcrafted baselines at 100% labels | **NO** | Comparable on Arousal (`wide` `0.630` win probe); slightly behind on Valence |
| Cross-modal loss (`full`) beats EEG-only (`intra_only`) | **NO** | Paired *p*_raw `0.069–0.726`, all `p_holm = 1.000` |
| 4 s ECG-CNN or HRV fusion improves accuracy | **NO** | Near-chance alone; hurt performance significantly in 2 cases |
| SSL helps in low-label (10–25%) & dead-channel settings | **PROMISING** | Consistent gains at 10–25% labels and `+0.088` on `ch3` dropout |

---

## 7. Limitations & Recommended Next Steps

1. **Single pre-training seed (`SEED = 0`):** Enabling Section 16.7 (`RUN_MULTISEED=True`, seeds `[1, 2]`) would reduce variance and test whether the `full | Valence | median` and `wide | Arousal` trends hold across seeds.
2. **Clip-disjoint validation:** Current splits are *subject*-disjoint (same 18 clips appear in train & test). Adding **leave-one-clip-out / leave-one-group-of-clips-out** CV would measure pure emotion generalization free of stimulus-prior effects.
3. **Larger / multi-corpus SSL pre-training:** DREAMER only has 23 subjects (~52k windows). Self-supervised pre-training typically pulls ahead with substantially more unlabeled EEG data (e.g., DEAP + SEED + DREAMER cross-dataset transfer).
4. **Mains-noise augmentation:** Adding `50 Hz` sinusoid augmentation during pre-training could close the observed `mains50` robustness gap (`0.541` vs `0.568`), mirroring how channel-dropout augmentation produced the `ch3` win (`0.632` vs `0.544`).
5. **ECG window timescale:** Heart-rate variability requires ≥60 s windows; replacing 4 s ECG crops with longer aligned ECG segments (or beat-interval sequences) is a more physiologically sound route for multimodal fusion.

---

## 8. Reproducibility & Key Files

- **Executed notebook (all 21/21 cells, 0 errors):** [notebook13501edd6d_all21_executed.ipynb](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/notebook13501edd6d_all21_executed.ipynb)
- **Visual report (5 publication-grade figures):** [dreamer_visual_report.md](dreamer_visual_report.md)
- **Output tables & logs (`dreamer_v2_real_out/`):**
  - Classical: [final_results.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/final_results.csv), [ablation.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/ablation.csv), [outcome.md](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/outcome.md)
  - RoboDINO v1 & v2: [robodino_results_v1.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/robodino_results_v1.csv), [robodino_results.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/robodino_results.csv), [robodino_paired_tests.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/robodino_paired_tests.csv), [robodino_confound.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/robodino_confound.csv)
  - Section 16: [s16_null_comparison.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/s16_null_comparison.csv), [s16_paired_tests_holm.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/s16_paired_tests_holm.csv), [s16_hrv.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/s16_hrv.csv), [s16_label_fraction.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/s16_label_fraction.csv), [s16_robustness.csv](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/s16_robustness.csv), [s16_summary.md](file:///c:/Users/vaishnavi%20bhandary/Desktop/New%20project/dreamer_v2_real_out/s16_summary.md)
  - **20 saved model checkpoints:** `dreamer_v2_real_out/robodino_*.pt` (`s0_f0..f4`, `full_s0_f0..f4`, `intra_only_s0_f0..f4`, `wide_s0_f0..f4`)
  - **5 high-DPI report PNGs:** `dreamer_v2_real_out/report_figures/report_fig{1..5}_*.png`

---

## 9. Track 2 — Phase 1 & Phase 2 `DINO → ViT` Transformers (Unified: Valence, Arousal & Dominance)

True 1D Patch-Token Vision Transformer (`SignalViT`: `patch=16` → 32 tokens, `d_model=128`, 4 layers, 4 heads) executed in the exact sequence **Phase 1 Unimodal (`EEG 512×14` DINO→ViT, `ECG 512×2` DINO→ViT) → Phase 2 Multimodal (`EEG+ECG 512×16` DINO→ViT)** across **Valence, Arousal, and Dominance** (5-fold subject-disjoint CV, 45/45 checkpoints).

| Emotion | Phase | Modality | Shape | Model | Accuracy | BalAcc | F1 (Macro) | Sensitivity | Specificity | ROC-AUC | MCC |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Valence** (`n=283`) | Phase 1 | EEG | `(512, 14)` | **DINO** | **0.6148** | **0.6148** | **0.6147** | **0.5957** | 0.6338 | 0.6156 | **0.2297** |
| Valence (`n=283`) | Phase 1 | EEG | `(512, 14)` | ViT | 0.6078 | 0.6076 | 0.6071 | 0.5674 | **0.6479** | **0.6398** | 0.2160 |
| Valence (`n=283`) | Phase 1 | ECG | `(512, 2)` | DINO | 0.4982 | 0.4983 | 0.4982 | 0.5035 | 0.4930 | 0.5312 | -0.0035 |
| Valence (`n=283`) | Phase 1 | ECG | `(512, 2)` | ViT | 0.5548 | 0.5545 | 0.5523 | 0.4823 | 0.6268 | 0.5068 | 0.1102 |
| Valence (`n=283`) | Phase 2 | EEG+ECG | `(512, 16)` | DINO | 0.5654 | 0.5653 | 0.5652 | 0.5461 | 0.5845 | 0.5940 | 0.1307 |
| Valence (`n=283`) | Phase 2 | EEG+ECG | `(512, 16)` | ViT | 0.5724 | 0.5722 | 0.5707 | 0.5106 | 0.6338 | 0.6092 | 0.1456 |
| Arousal (`n=281`) | Phase 1 | EEG | `(512, 14)` | DINO | 0.5765 | 0.5763 | 0.5762 | 0.5540 | 0.5986 | **0.5994** | 0.1527 |
| Arousal (`n=281`) | Phase 1 | EEG | `(512, 14)` | ViT | 0.5801 | 0.5793 | 0.5772 | 0.5036 | **0.6549** | 0.5839 | 0.1604 |
| **Arousal** (`n=281`) | Phase 1 | ECG | `(512, 2)` | **DINO** | **0.5836** | **0.5837** | **0.5836** | **0.5899** | 0.5775 | 0.5846 | **0.1674** |
| Arousal (`n=281`) | Phase 1 | ECG | `(512, 2)` | ViT | 0.4911 | 0.4921 | 0.4867 | **0.5899** | 0.3944 | 0.5124 | -0.0160 |
| Arousal (`n=281`) | Phase 2 | EEG+ECG | `(512, 16)` | DINO | 0.5374 | 0.5373 | 0.5373 | 0.5324 | 0.5423 | 0.5209 | 0.0746 |
| Arousal (`n=281`) | Phase 2 | EEG+ECG | `(512, 16)` | ViT | 0.5587 | 0.5584 | 0.5583 | 0.5324 | 0.5845 | 0.5923 | 0.1170 |
| **Dominance** (`n=280`) | Phase 1 | EEG | `(512, 14)` | **DINO** | **0.6036** | **0.6039** | **0.6034** | **0.5775** | **0.6304** | **0.6185** | **0.2081** |
| Dominance (`n=280`) | Phase 1 | EEG | `(512, 14)` | ViT | 0.4786 | 0.4788 | 0.4785 | 0.4648 | 0.4928 | 0.4802 | -0.0425 |
| Dominance (`n=280`) | Phase 1 | ECG | `(512, 2)` | DINO | 0.5429 | 0.5434 | 0.5425 | 0.5070 | 0.5797 | 0.5343 | 0.0870 |
| Dominance (`n=280`) | Phase 1 | ECG | `(512, 2)` | ViT | 0.5071 | 0.5064 | 0.5055 | 0.5563 | 0.4565 | 0.5280 | 0.0129 |
| Dominance (`n=280`) | Phase 2 | EEG+ECG | `(512, 16)` | DINO | 0.5786 | 0.5787 | 0.5786 | 0.5704 | 0.5870 | 0.6001 | 0.1574 |
| Dominance (`n=280`) | Phase 2 | EEG+ECG | `(512, 16)` | ViT | 0.5286 | 0.5296 | 0.5266 | 0.4577 | 0.6014 | 0.4969 | 0.0598 |

- **Full visual report (8 charts):** [dino_vit_out/dino_vit_visual_report.md](dino_vit_out/dino_vit_visual_report.md)
- **Unified 18-row CSV:** [dino_vit_out/dino_vit_comparison_table.csv](dino_vit_out/dino_vit_comparison_table.csv)
- **Key Track 2 insight:** DINO beat supervised ViT on **every modality for Dominance** (`EEG`: `+12.5 pp`, outperforming classical Dominance baselines too!), and ECG DINO led Arousal (`0.5837`) while remaining near chance on Valence (`0.4983`).
