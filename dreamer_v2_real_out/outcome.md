# Outcome (auto-generated)

Mode: DREAMER, leave-one-subject-out

- **Valence | extreme tertiles / Nested-CV (headline)**: BalAcc 0.629 (95% CI 0.573-0.684), AUC 0.637, P/R/F1 0.629/0.629/0.629 -> ABOVE CHANCE (CI excludes 0.5 and subject-level Wilcoxon p<.05)
- **Arousal | extreme tertiles / Nested-CV (headline)**: BalAcc 0.590 (95% CI 0.522-0.653), AUC 0.575, P/R/F1 0.591/0.590/0.590 -> ABOVE CHANCE (CI excludes 0.5 and subject-level Wilcoxon p<.05)
- Valence | extreme tertiles / Ensemble: BalAcc 0.618 (CI 0.565-0.666) -> ABOVE CHANCE (CI excludes 0.5 and subject-level Wilcoxon p<.05)
- Arousal | extreme tertiles / Ensemble: BalAcc 0.584 (CI 0.523-0.648) -> ABOVE CHANCE (CI excludes 0.5 and subject-level Wilcoxon p<.05)
- Valence | median split / Ensemble: BalAcc 0.624 (CI 0.593-0.658) -> ABOVE CHANCE (CI excludes 0.5 and subject-level Wilcoxon p<.05)
- Arousal | median split / Ensemble: BalAcc 0.525 (CI 0.477-0.573) -> NOT distinguishable from chance
- Clip-prior oracle (no EEG): BalAcc 0.915 -> labels are largely stimulus-determined; compare with the physiological numbers above.
- 4-class VA: BalAcc 0.296 (chance 0.25).

Note: only the Nested-CV rows are pre-declared headline results; other rows are not corrected for multiple comparisons.
Secondary/null results (arousal, median splits, 4-class, residual valence) are reported in `final_results.csv` regardless of outcome.