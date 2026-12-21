# DREAMER Emotion Recognition with Cross-Modal Self-Supervised Pre-training (RoboDINO-Bio)

Rigorous, strictly **subject-disjoint** evaluation of EEG + ECG emotion recognition on the raw **DREAMER** dataset (23 subjects × 18 video clips = 414 trials), comparing classical handcrafted baselines against **RoboDINO-Bio**, a DINO-style dual-modality (EEG ↔ ECG) self-supervised representation learner.

All **21 / 21** cells executed cleanly on raw `DREAMER.mat` with **0 errors**, **20 / 20** fold checkpoints trained, and exact determinism verified across Sections 15 and 16.

---

## Key Results

![Real DREAMER Benchmark](dreamer_v2_real_out/report_figures/report_fig1_overview.png)

| Experiment / Model | Task | Balanced Acc | Notes |
|---|---|---:|---|
| **Handcrafted Window-LR (LOSO)** | Valence (extreme tertiles) | **0.647** | AUC 0.699 |
| **Handcrafted Nested-CV (headline)** | Valence (extreme tertiles) | **0.629** | 95% CI 0.573–0.684, *p* = 0.002 |
| **Handcrafted Nested-CV (headline)** | Arousal (extreme tertiles) | **0.590** | 95% CI 0.522–0.653, *p* = 0.004 |
| **RoboDINO v2 `wide` EEG-only (window)** | Arousal (extreme tertiles) | **0.630** | AUC 0.649, *p* < 0.001 (top single Arousal model) |
| **RoboDINO v2 `full` EEG-only (window)** | Valence (median split) | **0.618** | `p_emp = 0.048` vs 20 random draws (`p_holm = 0.431`) |
| **Valence residual (clip removed, SVM)** | Valence residual (extreme) | **0.576** | *p* = 0.024 |
| **Clip-prior oracle (NO EEG used)** | Valence (extreme tertiles) | **0.915** | 64% of valence variance explained by clip ID |

### Honest Scientific Takeaways
- **No Holm-significant SSL win at 100% labels:** Trained encoders beat the 20-draw random-init mean in 11/12 checks (`+0.018` to `+0.078`), but **0 / 30** paired subject-level comparisons survive Holm correction (*p* < 0.05).
- **Cross-modal vs intra-modal:** `full` (EEG ↔ ECG) did not significantly outperform `intra_only`.
- **Where SSL genuinely helped:** **Low-label regime (10–25% labels)** — especially Arousal (`0.573` vs `0.514` random / `0.535` handcrafted at 10%) — and **3-channel EEG dropout (`ch3`: `0.632` vs `0.544`, +8.8 pp)**.
- **ECG/HRV fusion:** Neither handcrafted 7-feature HRV nor the 4 s ECG-CNN significantly improved accuracy over EEG alone.

![Trained vs 20-Draw Random-Init Null](dreamer_v2_real_out/report_figures/report_fig2_random_null_holm.png)

![Low-Label Sweep and Robustness](dreamer_v2_real_out/report_figures/report_fig3_ssl_advantages.png)

---

## Repository Contents

| Path | Description |
|---|---|
| `notebook13501edd6d.ipynb` | Original source notebook (Kaggle run outputs preserved) |
| `notebook13501edd6d_all21_executed.ipynb` | Full local execution of all 21/21 cells on real `DREAMER.mat` (0 errors) |
| `dreamer_research_summary.md` | Full publication-ready research summary |
| `dreamer_visual_report.md` | Visual report embedding all 5 high-DPI (300 DPI) figures |
| `dreamer_v2_real_out/` | All CSV metric tables, markdown summaries, training logs (`.npy`), and PNG figures |
| `dreamer_v2_real_out/report_figures/` | 5 publication-grade 300-DPI figures (`report_fig1..5_*.png`) |
| `requirements.txt` | Python dependencies |

---

## Quick Start (Reproducing)

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   # For NVIDIA GPU (adjust CUDA version if needed):
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   ```
2. **Download raw `DREAMER.mat`:**  
   The DREAMER dataset is **not** included in this repository (size > 100 MB and subject to dataset licensing). Obtain the raw `DREAMER.mat` file from the official DREAMER dataset distributors and place it in the project root directory.
3. **Run:**  
   Open `notebook13501edd6d_all21_executed.ipynb` (or `notebook13501edd6d.ipynb`) in Jupyter / VS Code and run all cells.
   - To do a quick synthetic dry-run without `DREAMER.mat`, set `DREAMER_SMOKE=1`.

---

## Documentation
- **[Research Summary](dreamer_research_summary.md)** — methodology, full tables, confound analysis, limitations, and next steps.
- **[Visual Report](dreamer_visual_report.md)** — all 5 camera-ready charts with plain-English takeaways.

---

## Dataset Citation
If you use DREAMER, please cite the original dataset paper:
> Katsigiannis, S., & Ramzan, N. (2018). *DREAMER: A database for emotion recognition through EEG and ECG signals from wireless low-cost off-the-shelf devices.* IEEE Journal of Biomedical and Health Informatics, 22(1), 98–107.
