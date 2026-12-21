# DREAMER Emotion Recognition â€” Visual Report

> **Dataset:** Real raw `DREAMER.mat` (23 subjects Ã— 18 clips = 414 trials, 14-ch EEG @ 128 Hz + 2-ch ECG @ 256 Hz)  
> **Pipeline:** All 21/21 original cells executed with **0 errors**, 20/20 trained checkpoints saved (`dreamer_v2_real_out/`), subject-disjoint evaluation throughout.  
> **Report PNGs (300 DPI, ready for slides/Word/LaTeX):** `dreamer_v2_real_out/report_figures/`

---

## Executive Pipeline

```mermaid
flowchart LR
    A["Raw DREAMER.mat\n(414 trials, 23 subjects)"] --> B["Clean & Filter\n(0.5â€“45 Hz, 50 Hz notch, CAR, MAD reject)"]
    B --> C["Classical Baselines\n(Cells 3â€“14, LOSO & Nested-CV)"]
    B --> D["RoboDINO-Bio SSL\n(v1 + v2: full, intra_only, wide; 20 models)"]
    C --> E["Section 16 Hardening\n(20 random draws, Holm tests,\nHRV, low-label, robustness)"]
    D --> E
```

---

## Figure 1 â€” Overall Benchmark: Handcrafted vs RoboDINO-Bio

![Figure 1: Real DREAMER Benchmark](dreamer_v2_real_out/report_figures/report_fig1_overview.png)

**Plain-English takeaway:**
- **Valence (extreme tertiles):** Simple **Handcrafted Window-LR (`0.647`)** and **Nested-CV (`0.629`)** slightly edge out the best RoboDINO models (**`0.625`** window probe).
- **Arousal (extreme tertiles):** **RoboDINO v2 `wide` EEG-only window probe (`0.630`, AUC `0.649`)** is the top single model overall.
- **Big caution:** A **Clip-prior oracle (using NO EEG at all)** gets **`0.915`**, meaning labels depend heavily on *which movie clip* was shown.

---

## Figure 2 â€” Did Pre-training Actually Beat Random Initialization? (Section 16.3)

![Figure 2: Trained vs 20-Draw Random-Init Null](dreamer_v2_real_out/report_figures/report_fig2_random_null_holm.png)

**Plain-English takeaway:**
- Trained RoboDINO scores sit **above the 20-draw random-init average in 11 of 12 checks** (`+0.018` to `+0.078`), and `full | Valence (median)` hits raw empirical **`p_emp = 0.048`** on both trial and window probes.
- **However, after strict Holm correction for 30 tests, `0 / 30` comparisons remain statistically significant (`p_holm â‰¥ 0.136`).**
- Bottom line for your report: *promising trend, but single-seed evidence is not strong enough to claim a statistically significant win over random initialization or handcrafted features.*

---

## Figure 3 â€” Where Self-Supervised Pre-training *Does* Shine (Sections 16.5â€“16.6)

![Figure 3: Low-Label Sweep and Robustness](dreamer_v2_real_out/report_figures/report_fig3_ssl_advantages.png)

**Plain-English takeaway:**
- **Few labels (Panels A & B):** When only **10â€“25%** of training labels are available, **RoboDINO outperforms both random-init and handcrafted LR** â€” especially on **Arousal at 10% labels** (`0.573` vs `0.514` random / `0.535` handcrafted).
- **Dead EEG channels (Panels C & D):** When **3 EEG channels drop out (`ch3`)**, RoboDINO stays strong (**`0.632` vs `0.544`** random-init, **+8.8 pp**). It is slightly more sensitive to `50 Hz` mains interference (`0.541` vs `0.568`).

---

## Figure 4 â€” Feature Ablation, ECG/HRV Fusion & Clip Confound

![Figure 4: Feature Ablation, ECG/HRV Fusion, and Clip Confound](dreamer_v2_real_out/report_figures/report_fig4_ecg_ablation_confound.png)

**Plain-English takeaway:**
- **Panel A (Feature blocks):** Spectral/time-domain EEG blocks (`DE`, `Asym`, `Ratios`, `Hjorth`) carry the signal; `DE variability` and `ECG HRV` alone are near chance (`0.459â€“0.525`).
- **Panel B (Adding ECG/HRV):** Neither the 7 handcrafted HRV features nor the 4 s ECG-CNN consistently helps; two combinations are **significantly worse** than EEG alone (`intra_only` Valence extreme + HRV: `p = 0.004`; `full` Valence median + ECG-CNN: `p = 0.022`).
- **Panel C (Clip-identity confound):** **64% of valence variance** comes from which video clip was shown (`oracle = 0.915`). After removing clip bias (`Valence residual`), classical SVM drops to **`0.576`** (still above chance, *p* = `0.024`).

---

## Figure 5 â€” Pre-training Diagnostics (All 20 Models)

![Figure 5: Training Curves and Prototype Entropy](dreamer_v2_real_out/report_figures/report_fig5_training_curves.png)

**Plain-English takeaway:**
- All **20 checkpoints** (`v1`, `full`, `intra_only`, `wide` Ã— 5 folds) converged smoothly with **0 NaNs**.
- Prototype marginal entropy stayed well above zero (**`5.05â€“5.54 nats`** vs uniform ceiling `log(512) = 6.24`), confirming **no representation collapse** across any run.

---

## Copy-Paste Report Summary Paragraph

> On the raw DREAMER dataset (23 subjects, 414 trials, strictly subject-disjoint evaluation), classical handcrafted EEG+ECG baselines achieved **0.629** (Valence, extreme tertiles, Nested-CV; Window-LR **0.647**) and **0.590** (Arousal, extreme tertiles, Nested-CV), alongside a clip-prior oracle of **0.915** (no EEG), highlighting substantial stimulus-identity confounding (64% of valence variance). Self-supervised RoboDINO-Bio pre-training converged cleanly across all 20 fold models (v1, `full`, `intra_only`, and `wide`; no collapse, 0 NaNs), achieving a peak Arousal balanced accuracy of **0.630** (`wide` EEG-only window probe, AUC 0.649) and raw empirical `p_emp = 0.048` on Valence median split (`full` trial `0.602`, window `0.618`) against a 20-draw random-init null. However, **0/30** paired subject-level comparisons survived Holm correction (*p* < 0.05), cross-modal pre-training (`full`) did not significantly outperform intra-modal pre-training (`intra_only`), and ECG/HRV fusion provided no significant benefit. Notably, self-supervised representations showed their clearest practical advantages in the **low-label regime (10â€“25% labels)** and under **3-channel EEG dropout (+8.8 pp vs random-init)**.

---

### Saved Files for Your Report
- High-DPI PNGs (300 DPI):
  - `dreamer_v2_real_out/report_figures/report_fig1_overview.png`
  - `dreamer_v2_real_out/report_figures/report_fig2_random_null_holm.png`
  - `dreamer_v2_real_out/report_figures/report_fig3_ssl_advantages.png`
  - `dreamer_v2_real_out/report_figures/report_fig4_ecg_ablation_confound.png`
  - `dreamer_v2_real_out/report_figures/report_fig5_training_curves.png`
- Source notebook (all 21/21 cells executed): `notebook13501edd6d_all21_executed.ipynb`

