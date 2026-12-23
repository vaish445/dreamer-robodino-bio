# Phase 1 & Phase 2 Report: DINO vs ViT Transformers on Raw `DREAMER.mat`

> **Exact sequence executed:**  
> - **Phase 1 (Unimodal):** `EEG (512 × 14)` DINO → ViT, then `ECG (512 × 2)` DINO → ViT  
> - **Phase 2 (Multimodal):** `EEG + ECG (512 × 16)` DINO → ViT  
> **Emotion Dimensions (all unified):** **Valence, Arousal, and Dominance** (extreme tertiles)  
> **Architecture:** True 1D Patch-Token Vision Transformer (`SignalViT`: patch = 16 → 32 tokens, `d_model = 128`, 4 layers, 4 heads)  
> **Validation:** Strictly 5-fold subject-disjoint CV (same splits as classical & RoboDINO-CNN benchmarks), **45 / 45** trained checkpoints (`15 DINO + 30 ViT`).

---

## Unified Comparison Table (Valence, Arousal & Dominance)

### Valence (Extreme Tertiles, `n = 283`)
| Phase | Modality | Input Shape | Model | Accuracy | BalAcc (95% CI) | F1 (Macro) | Sensitivity | Specificity | Precision | ROC-AUC | MCC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 | EEG | `(512, 14)` | **DINO** | **0.6148** | **0.6148** (0.542–0.684) | **0.6147** | **0.5957** | 0.6338 | **0.6176** | 0.6156 | **0.2297** |
| Phase 1 | EEG | `(512, 14)` | **ViT** | 0.6078 | 0.6076 (0.561–0.657) | 0.6071 | 0.5674 | **0.6479** | 0.6154 | **0.6398** | 0.2160 |
| Phase 1 | ECG | `(512, 2)` | **DINO** | 0.4982 | 0.4983 (0.437–0.567) | 0.4982 | 0.5035 | 0.4930 | 0.4965 | 0.5312 | -0.0035 |
| Phase 1 | ECG | `(512, 2)` | **ViT** | 0.5548 | 0.5545 (0.500–0.609) | 0.5523 | 0.4823 | 0.6268 | 0.5620 | 0.5068 | 0.1102 |
| Phase 2 | EEG+ECG | `(512, 16)` | **DINO** | 0.5654 | 0.5653 (0.476–0.649) | 0.5652 | 0.5461 | 0.5845 | 0.5662 | 0.5940 | 0.1307 |
| Phase 2 | EEG+ECG | `(512, 16)` | **ViT** | 0.5724 | 0.5722 (0.530–0.618) | 0.5707 | 0.5106 | 0.6338 | 0.5806 | 0.6092 | 0.1456 |

### Arousal (Extreme Tertiles, `n = 281`)
| Phase | Modality | Input Shape | Model | Accuracy | BalAcc (95% CI) | F1 (Macro) | Sensitivity | Specificity | Precision | ROC-AUC | MCC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 | EEG | `(512, 14)` | **DINO** | 0.5765 | 0.5763 (0.530–0.622) | 0.5762 | 0.5540 | 0.5986 | 0.5746 | **0.5994** | 0.1527 |
| Phase 1 | EEG | `(512, 14)` | **ViT** | 0.5801 | 0.5793 (0.521–0.634) | 0.5772 | 0.5036 | **0.6549** | **0.5882** | 0.5839 | 0.1604 |
| Phase 1 | ECG | `(512, 2)` | **DINO** | **0.5836** | **0.5837** (0.529–0.646) | **0.5836** | **0.5899** | 0.5775 | 0.5775 | 0.5846 | **0.1674** |
| Phase 1 | ECG | `(512, 2)` | **ViT** | 0.4911 | 0.4921 (0.449–0.530) | 0.4867 | **0.5899** | 0.3944 | 0.4881 | 0.5124 | -0.0160 |
| Phase 2 | EEG+ECG | `(512, 16)` | **DINO** | 0.5374 | 0.5373 (0.489–0.587) | 0.5373 | 0.5324 | 0.5423 | 0.5324 | 0.5209 | 0.0746 |
| Phase 2 | EEG+ECG | `(512, 16)` | **ViT** | 0.5587 | 0.5584 (0.500–0.619) | 0.5583 | 0.5324 | 0.5845 | 0.5564 | 0.5923 | 0.1170 |

### Dominance (Extreme Tertiles, `n = 280`)
| Phase | Modality | Input Shape | Model | Accuracy | BalAcc (95% CI) | F1 (Macro) | Sensitivity | Specificity | Precision | ROC-AUC | MCC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 | EEG | `(512, 14)` | **DINO** | **0.6036** | **0.6039** (0.566–0.641) | **0.6034** | **0.5775** | **0.6304** | **0.6165** | **0.6185** | **0.2081** |
| Phase 1 | EEG | `(512, 14)` | **ViT** | 0.4786 | 0.4788 (0.419–0.535) | 0.4785 | 0.4648 | 0.4928 | 0.4853 | 0.4802 | -0.0425 |
| Phase 1 | ECG | `(512, 2)` | **DINO** | 0.5429 | 0.5434 (0.488–0.598) | 0.5425 | 0.5070 | 0.5797 | 0.5538 | 0.5343 | 0.0870 |
| Phase 1 | ECG | `(512, 2)` | **ViT** | 0.5071 | 0.5064 (0.434–0.578) | 0.5055 | 0.5563 | 0.4565 | 0.5130 | 0.5280 | 0.0129 |
| Phase 2 | EEG+ECG | `(512, 16)` | **DINO** | 0.5786 | 0.5787 (0.536–0.625) | 0.5786 | 0.5704 | 0.5870 | 0.5870 | 0.6001 | 0.1574 |
| Phase 2 | EEG+ECG | `(512, 16)` | **ViT** | 0.5286 | 0.5296 (0.463–0.595) | 0.5266 | 0.4577 | 0.6014 | 0.5417 | 0.4969 | 0.0598 |

---

## Visual Comparisons

![Valence DINO vs ViT Comparison](figures/dv_fig_comparison_valence.png)

![Arousal DINO vs ViT Comparison](figures/dv_fig_comparison_arousal.png)

![Dominance DINO vs ViT Comparison](figures/dv_fig_comparison_dominance.png)

![ROC Curves — Valence, Arousal & Dominance](figures/dv_fig_roc.png)

![Confusion Matrices Valence](figures/dv_fig_confusion_valence.png)

![Confusion Matrices Arousal](figures/dv_fig_confusion_arousal.png)

![Confusion Matrices Dominance](figures/dv_fig_confusion_dominance.png)

![Training Curves](figures/dv_fig_training_curves.png)

---

## Key Takeaways

1. **EEG carries the strongest Valence & Dominance signal:** Phase 1 `EEG (512 × 14)` **DINO** scored **`0.6148`** on Valence (MCC `0.2297`) and **`0.6039`** on Dominance (MCC `0.2081`, beating all classical Dominance baselines and beating supervised ViT by **+12.5 pp**!).
2. **DINO dominates Dominance across every modality:** EEG (`+12.5 pp`), ECG (`+3.6 pp`), and EEG+ECG (`+5.0 pp`) over supervised ViT.
3. **ECG tracks Arousal more than Valence under DINO:** `ECG (512 × 2)` **DINO** reached **`0.5837`** on Arousal (top Arousal Transformer row) vs chance (`0.4983`) on Valence.
4. **Early channel concatenation (`512 × 16`) slightly lowers peak EEG scores** across Valence, Arousal, and Dominance.
5. **Training health:** DINO converged cleanly with zero prototype collapse across all 3 modalities, while supervised ViT exhibited classic subject-disjoint overfitting on 23 subjects.
