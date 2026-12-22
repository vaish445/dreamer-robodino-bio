# DREAMER Emotion Recognition — Classical, RoboDINO-Bio CNN & DINO → ViT Transformers

Rigorous, strictly **subject-disjoint** evaluation of EEG + ECG emotion recognition on the raw **DREAMER** dataset (23 subjects × 18 video clips = 414 trials) across **Valence, Arousal, and Dominance** (unified together in all tables and reports).

This repository contains **two complete, reproducible tracks**:
1. **Track 1 — Classical Handcrafted ML + RoboDINO-Bio CNNs + Statistical Hardening** (`notebook13501edd6d_all21_executed.ipynb`, all 21/21 cells, 0 errors).
2. **Track 2 — Phase 1 & Phase 2 `DINO → ViT` Transformer Pipeline** (`run_dino_vit.py` + `add_dominance.py`, genuine 1D Patch-Token Vision Transformer, 45/45 checkpoints, unified 18-row table across Valence, Arousal & Dominance).

---

## Track 2 — Phase 1 & Phase 2: `DINO → ViT` Transformers (Unified Results)

**Exact execution order:**
- **Phase 1 (Unimodal):** `EEG (512 × 14)` DINO → ViT, then `ECG (512 × 2)` DINO → ViT
- **Phase 2 (Multimodal):** `EEG + ECG (512 × 16)` DINO → ViT

![Phase 1 & 2 ROC Curves — Valence, Arousal & Dominance](dino_vit_out/figures/dv_fig_roc.png)

### Unified Summary (Extreme Tertiles, 5-Fold Subject-Disjoint CV)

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

---

## Track 1 — Classical Handcrafted Baselines & RoboDINO-Bio CNNs

![Real DREAMER Benchmark](dreamer_v2_real_out/report_figures/report_fig1_overview.png)

| Experiment / Model | Emotion (Extreme Tertiles) | Balanced Acc | Notes |
|---|---|---:|---|
| **Handcrafted Window-LR (LOSO)** | Valence | **0.647** | AUC 0.699 |
| **Handcrafted Nested-CV (headline)** | Valence | **0.629** | 95% CI 0.573–0.684, *p* = 0.002 |
| **Handcrafted Nested-CV (headline)** | Arousal | **0.590** | 95% CI 0.522–0.653, *p* = 0.004 |
| **Handcrafted LogReg / Nested-CV (LOSO)** | Dominance | **0.596 / 0.582** | AUC 0.624 / 0.619 (unified in `final_results.csv`) |
| **RoboDINO v2 `wide` EEG-only (window)** | Arousal | **0.630** | AUC 0.649, *p* < 0.001 |
| **RoboDINO v2 `full` EEG-only (window)** | Valence (median split) | **0.618** | `p_emp = 0.048` vs 20 random draws (`p_holm = 0.431`) |
| **Valence residual (clip removed, SVM)** | Valence residual | **0.576** | *p* = 0.024 |
| **Clip-prior oracle (NO EEG used)** | Valence | **0.915** | 64% of valence variance explained by clip ID |

### Honest Scientific Takeaways
- **DINO beats supervised ViT clearly on Dominance** across all 3 modalities (`EEG`: **+12.5 pp**, `ECG`: **+3.6 pp**, `EEG+ECG`: **+5.0 pp**) and matches/beats classical Dominance baselines (`0.604` vs `0.596`).
- **ECG tracks Arousal under DINO** (`0.584` Arousal vs `0.498` Valence), aligning with cardiac physiology.
- **Strict statistics (Track 1 Section 16):** Trained RoboDINO CNNs beat the 20-draw random-init average in 11/12 checks, but **0 / 30** comparisons survived Holm correction (*p* < 0.05) at 100% labels; SSL showed its clearest practical gains in **low-label regimes (10–25%)** and **3-channel EEG dropout (`+8.8 pp`)**.
- **Stimulus confound:** Knowing only which clip was shown scores **0.915** on Valence (64% variance explained).

![Trained vs 20-Draw Random-Init Null](dreamer_v2_real_out/report_figures/report_fig2_random_null_holm.png)

![Low-Label Sweep and Robustness](dreamer_v2_real_out/report_figures/report_fig3_ssl_advantages.png)

---

## Repository Contents

| Path | Description |
|---|---|
| `run_dino_vit.py` | Phase 1 & Phase 2 `DINO → ViT` Transformer pipeline (`512×14`, `512×2`, `512×16`) |
| `add_dominance.py` | Evaluates Dominance across classical & saved DINO checkpoints + ViT and merges results |
| `dino_vit_out/` | Unified 18-row `dino_vit_comparison_table.csv` (Valence + Arousal + Dominance), reports, and 8 PNG figures |
| `notebook13501edd6d.ipynb` | Original source notebook (Kaggle outputs preserved) |
| `notebook13501edd6d_all21_executed.ipynb` | Full local execution of all 21/21 cells on real `DREAMER.mat` (0 errors) |
| `dreamer_v2_real_out/` | Unified `final_results.csv` (Valence + Arousal + Dominance), ablations, Section 16 tables, logs, and figures |
| `dreamer_research_summary.md` | Full publication-ready research summary |
| `dreamer_visual_report.md` | Visual report for Track 1 (5 300-DPI figures) |
| `requirements.txt` | Python dependencies |

---

## Quick Start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU

# Place raw DREAMER.mat in the project root, then run:
python run_dino_vit.py        # Track 2: Phase 1 & 2 (Valence + Arousal)
python add_dominance.py       # Adds Dominance into the unified tables & charts
```

*(Raw `DREAMER.mat`, `.venv/`, large `.npz` caches, and `.pt` checkpoints are excluded via `.gitignore`.)*

## Dataset Citation
> Katsigiannis, S., & Ramzan, N. (2018). *DREAMER: A database for emotion recognition through EEG and ECG signals from wireless low-cost off-the-shelf devices.* IEEE Journal of Biomedical and Health Informatics, 22(1), 98–107.
