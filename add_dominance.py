"""
Add Dominance (extreme tertiles) to the completed Phase 1 & 2 DINO -> ViT benchmark
(reuses all 15 saved DINO checkpoints + exact same 5-fold subject-disjoint splits)
and also computes classical baselines (SVM, LogReg, LDA, Nested-CV) from cached features.
"""
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
)

warnings.filterwarnings("ignore")

import run_dino_vit as dv

ROOT = Path(r"c:\Users\vaishnavi bhandary\Desktop\New project")
OUT = dv.OUT
CKPT = dv.CKPT
FIG = dv.FIG


def load_dominance():
    mat_path = ROOT / "DREAMER.mat"
    D = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)["DREAMER"].Data
    dom = []
    for s in range(len(D)):
        d = np.asarray(D[s].ScoreDominance, float).ravel()
        dom.extend(d.tolist())
    return np.asarray(dom, float)


def classical_dominance(dom, sid):
    feat_pkl = ROOT / "dreamer_v2_real_out" / "features_e514b4b857.pkl"
    res = pickle.load(open(feat_pkl, "rb"))
    X = np.stack([r[1] for r in res])
    # impute by subject median (same as notebook cell 3)
    for s in np.unique(sid):
        m = np.where(sid == s)[0]
        sub = X[m]
        med = np.where(np.isnan(np.nanmedian(sub, 0)), 0, np.nanmedian(sub, 0))
        bad = np.where(np.isnan(sub))
        sub[bad] = med[bad[1]]
        X[m] = sub
    Xn = dv.subj_norm(X, sid)
    keep_d, y_d = dv.extreme_split(dom, sid)
    g, Xk = sid[keep_d], Xn[keep_d]

    def mk(kind, k, C=1.0):
        skb = SelectKBest(f_classif, k=min(k, Xk.shape[1]))
        if kind == "svm": return make_pipeline(StandardScaler(), skb, SVC(C=C, class_weight="balanced"))
        if kind == "lr":  return make_pipeline(StandardScaler(), skb, LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
        if kind == "lda": return make_pipeline(StandardScaler(), skb, LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))

    print(f"\n=== Classical Baselines — Dominance (extreme tertiles, n={len(y_d)}, counts={np.bincount(y_d).tolist()}) ===")
    out_rows = []
    for nm, m in [("SVM", mk("svm", 40, 1.0)), ("LogReg", mk("lr", 40, 0.1)), ("LDA", mk("lda", 40))]:
        sc = cross_val_predict(m, Xk, y_d, groups=g, cv=LeaveOneGroupOut(), method="decision_function", n_jobs=-1)
        r = dv.compute_metrics("Classical", "EEG+ECG", "238 feats", nm, "Dominance", y_d, sc, g)
        out_rows.append(r)
        print(f"  [Classical | {nm:6s} | Dominance] Acc={r['accuracy']:.4f} BalAcc={r['balanced_acc']:.4f} "
              f"F1={r['f1_macro']:.4f} Sens={r['sensitivity']:.4f} Spec={r['specificity']:.4f} AUC={r['roc_auc']:.4f}")
    # Nested-CV
    GRID = ([("svm", k, C) for k in (20, 40, 80) for C in (.3, 1, 3)] +
            [("lr", k, C) for k in (20, 40, 80) for C in (.03, .1, .3)] +
            [("lda", k, 1.0) for k in (20, 40, 80)])
    s_n = np.zeros(len(y_d))
    for s in np.unique(g):
        tr, te = np.where(g != s)[0], np.where(g == s)[0]
        best, best_sc = None, -1
        for kind, k, C in GRID:
            pr = cross_val_predict(mk(kind, k, C), Xk[tr], y_d[tr], groups=g[tr], cv=GroupKFold(5))
            sc_ = balanced_accuracy_score(y_d[tr], pr)
            if sc_ > best_sc:
                best, best_sc = (kind, k, C), sc_
        s_n[te] = mk(*best).fit(Xk[tr], y_d[tr]).decision_function(Xk[te])
    r = dv.compute_metrics("Classical", "EEG+ECG", "238 feats", "Nested-CV", "Dominance", y_d, s_n, g)
    out_rows.append(r)
    print(f"  [Classical | Nested-CV | Dominance] Acc={r['accuracy']:.4f} BalAcc={r['balanced_acc']:.4f} "
          f"F1={r['f1_macro']:.4f} Sens={r['sensitivity']:.4f} Spec={r['specificity']:.4f} AUC={r['roc_auc']:.4f}")
    pd.DataFrame(out_rows).to_csv(OUT / "classical_dominance_results.csv", index=False)
    return out_rows


def make_dominance_figures(df_all, dom_scores, y_d, oof_prev):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
    C_DINO, C_VIT = "#D55E00", "#0072B2"
    mod_order = ["EEG", "ECG", "EEG+ECG"]
    mod_labels = ["Phase 1:\nEEG (512×14)", "Phase 1:\nECG (512×2)", "Phase 2:\nEEG+ECG (512×16)"]

    # 1. Comparison bar chart for Dominance
    sub = df_all[df_all.task == "Dominance"]
    metrics = [("accuracy", "Accuracy"), ("f1_macro", "F1-Score (Macro)"),
               ("sensitivity", "Sensitivity (TPR)"), ("specificity", "Specificity (TNR)")]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4), sharey=True)
    x = np.arange(3); w = 0.36
    for ax, (col, title) in zip(axes, metrics):
        d_vals = [float(sub[(sub.modality == m) & (sub.model == "DINO")][col].iloc[0]) for m in mod_order]
        v_vals = [float(sub[(sub.modality == m) & (sub.model == "ViT")][col].iloc[0]) for m in mod_order]
        b1 = ax.bar(x - w / 2, d_vals, width=w, color=C_DINO, alpha=0.92, label="DINO (SSL ViT)", zorder=3)
        b2 = ax.bar(x + w / 2, v_vals, width=w, color=C_VIT, alpha=0.92, label="ViT (Supervised)", zorder=3)
        for bars in (b1, b2):
            for bar in bars:
                hv = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.012, f"{hv:.3f}",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.axhline(0.50, color="#B00020", ls="--", lw=1.1, zorder=1)
        ax.set_xticks(x); ax.set_xticklabels(mod_labels, fontsize=8.3)
        ax.set_ylim(0.30, 0.80); ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", color="#E2E6EA", zorder=0)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=True, edgecolor="#CCCCCC", bbox_to_anchor=(0.98, 1.02))
    fig.suptitle("Phase 1 & 2 Comparison (Dominance, Extreme Tertiles) — DINO vs ViT (5-Fold Subject-Disjoint)",
                 fontsize=13, fontweight="bold", y=1.08)
    fig.tight_layout(); fig.savefig(FIG / "dv_fig_comparison_dominance.png"); plt.close(fig)

    # 2. Confusion matrices for Dominance
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    for r_i, mt in enumerate(("DINO", "ViT")):
        for c_i, mod in enumerate(mod_order):
            ax = axes[r_i, c_i]
            sc = dom_scores[(mod, mt)]
            pred = (sc > 0.0).astype(int)
            cm = confusion_matrix(y_d, pred, labels=[0, 1])
            cmn = cm / cm.sum(axis=1, keepdims=True)
            ann = np.array([[f"{cm[i,j]}\n{cmn[i,j]:.0%}" for j in range(2)] for i in range(2)])
            sns.heatmap(cmn, annot=ann, fmt="", cmap="Blues" if mt == "ViT" else "Oranges",
                        vmin=0, vmax=1, cbar=False, xticklabels=["Low", "High"], yticklabels=["Low", "High"],
                        ax=ax, linewidths=0.8)
            ax.set_title(f"{mod} — {mt}\nAcc={accuracy_score(y_d,pred):.3f} | BalAcc={balanced_accuracy_score(y_d,pred):.3f}",
                         fontsize=9.8, fontweight="bold")
            ax.set_xlabel("Predicted"); ax.set_ylabel("True" if c_i == 0 else "")
    fig.suptitle("Confusion Matrices — Dominance (Extreme Tertiles, Subject-Disjoint)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG / "dv_fig_confusion_dominance.png"); plt.close(fig)

    # 3. Updated 3-panel ROC curve (Valence, Arousal, Dominance)
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.1))
    styles = [
        ("EEG",     "DINO", "#D55E00", "-"),
        ("EEG",     "ViT",  "#0072B2", "-"),
        ("ECG",     "DINO", "#E69F00", "--"),
        ("ECG",     "ViT",  "#56B4E9", "--"),
        ("EEG+ECG", "DINO", "#8B0000", "-."),
        ("EEG+ECG", "ViT",  "#009E73", "-."),
    ]
    for ax, task in zip(axes, ("Valence", "Arousal", "Dominance")):
        y = y_d if task == "Dominance" else oof_prev[f"y_{task}"]
        for mod, mt, col, ls in styles:
            sc = dom_scores[(mod, mt)] if task == "Dominance" else oof_prev[f"{mod}__{mt}__{task}"]
            fpr, tpr, _ = roc_curve(y, sc)
            auc = roc_auc_score(y, sc)
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.9, label=f"{mod} {mt} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1.1, label="Chance (0.500)")
        ax.set_title(f"ROC Curves — {task}", fontweight="bold")
        ax.set_xlabel("False Positive Rate (1 − Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.legend(fontsize=7.6, loc="lower right", frameon=True, edgecolor="#CCCCCC")
        ax.grid(True, color="#E2E6EA")
    fig.suptitle("Phase 1 & 2 ROC Curves — Valence, Arousal & Dominance (DINO vs ViT)", fontsize=13.2, fontweight="bold", y=1.03)
    fig.tight_layout(); fig.savefig(FIG / "dv_fig_roc.png"); plt.close(fig)
    print("Saved dv_fig_comparison_dominance.png, dv_fig_confusion_dominance.png, and updated 3-panel dv_fig_roc.png")


def main():
    t0 = time.time()
    X, W_TR, W_BASE, W_SID, W_REC, REC_LO, REC_HI, sid, tid, val, aro = dv.load_or_build_data()
    dom = load_dominance()
    print("Dominance raw 1-5 counts:", dict(pd.Series(dom).value_counts().sort_index().astype(int)))
    keep_d, y_d = dv.extreme_split(dom, sid)
    print(f"Task Dominance (extreme tertiles): n={keep_d.sum()} | counts={np.bincount(y_d).tolist()}")

    # 1. Classical baselines for Dominance (skip if already saved)
    if not (OUT / "classical_dominance_results.csv").exists():
        classical_dominance(dom, sid)
    else:
        print("Loaded cached classical_dominance_results.csv")

    # 2. Reuse all 15 saved DINO checkpoints + train Supervised ViT on Dominance
    SUBJ = np.unique(sid)
    folds = np.array_split(np.random.default_rng(dv.SEED).permutation(SUBJ), dv.N_FOLDS)
    X16_t = torch.as_tensor(X, device=dv.DEVICE)
    LO_t = torch.as_tensor(REC_LO, dtype=torch.long, device=dv.DEVICE)
    HI_t = torch.as_tensor(REC_HI, dtype=torch.long, device=dv.DEVICE)

    stages = [
        ("Phase 1", "EEG",     "eeg",  "(512, 14)", slice(0, 14),  14),
        ("Phase 1", "ECG",     "ecg",  "(512, 2)",  slice(14, 16), 2),
        ("Phase 2", "EEG+ECG", "both", "(512, 16)", slice(0, 16),  16),
    ]

    dom_rows = []
    dom_scores = {}
    ki = np.where(keep_d)[0]
    g_d = sid[ki]

    for phase, mod_label, mod_key, shape_str, ch_slice, in_ch in stages:
        print(f"\n{'='*68}\n{phase} | {mod_label} {shape_str} | Dominance (DINO saved -> ViT train)\n{'='*68}", flush=True)
        Xm_t = X16_t[:, ch_slice, :]

        # DINO linear probe (loads saved checkpoint!)
        dino_sc = np.zeros(len(y_d))
        for k, te in enumerate(folds):
            tr_sub = SUBJ[~np.isin(SUBJ, te)]
            tr_w = np.where(np.isin(W_SID, tr_sub))[0]
            tea, _ = dv.train_dino_fold(Xm_t, LO_t, HI_t, tr_w, mod_key, in_ch, k)
            E_trial = dv.extract_trial_emb(tea, Xm_t, W_REC, sid)
            del tea
            torch.cuda.empty_cache()
            ts = np.isin(g_d, te)
            dino_sc[ts] = dv.fit_linear_probe(E_trial[ki][~ts], y_d[~ts], g_d[~ts], E_trial[ki][ts])
        dom_scores[(mod_label, "DINO")] = dino_sc
        r = dv.compute_metrics(phase, mod_label, shape_str, "DINO", "Dominance", y_d, dino_sc, g_d)
        dom_rows.append(r)
        print(f"  => [{mod_label:7s} | DINO | Dominance] Acc={r['accuracy']:.4f} BalAcc={r['balanced_acc']:.4f} "
              f"F1={r['f1_macro']:.4f} Sens={r['sensitivity']:.4f} Spec={r['specificity']:.4f} AUC={r['roc_auc']:.4f}", flush=True)

        # Supervised ViT for Dominance
        vit_sc = np.zeros(len(y_d))
        for k, te in enumerate(folds):
            torch.cuda.empty_cache()
            pos, ser, _ = dv.train_vit_fold(Xm_t, W_BASE, W_TR, W_SID, keep_d, y_d, sid, te, mod_key, "Dominance", in_ch, k)
            vit_sc[pos] = ser
            torch.cuda.empty_cache()
        dom_scores[(mod_label, "ViT")] = vit_sc
        r = dv.compute_metrics(phase, mod_label, shape_str, "ViT", "Dominance", y_d, vit_sc, g_d)
        dom_rows.append(r)
        print(f"  => [{mod_label:7s} | ViT  | Dominance] Acc={r['accuracy']:.4f} BalAcc={r['balanced_acc']:.4f} "
              f"F1={r['f1_macro']:.4f} Sens={r['sensitivity']:.4f} Spec={r['specificity']:.4f} AUC={r['roc_auc']:.4f}", flush=True)

    # Merge into comparison table CSV
    prev_df = pd.read_csv(OUT / "dino_vit_comparison_table.csv")
    prev_df = prev_df[prev_df.task != "Dominance"]
    df_all = pd.concat([prev_df, pd.DataFrame(dom_rows)], ignore_index=True)
    # Sort neatly by task -> phase -> modality -> model
    task_ord = {"Valence": 0, "Arousal": 1, "Dominance": 2}
    mod_ord = {"EEG": 0, "ECG": 1, "EEG+ECG": 2}
    mdl_ord = {"DINO": 0, "ViT": 1}
    df_all["_o"] = df_all.apply(lambda r: (task_ord[r.task], mod_ord[r.modality], mdl_ord[r.model]), axis=1)
    df_all = df_all.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    df_all.to_csv(OUT / "dino_vit_comparison_table.csv", index=False)

    # Merge OOF scores
    oof_prev = dict(np.load(OUT / "dino_vit_oof_scores.npz"))
    for (m, mt), sc in dom_scores.items():
        oof_prev[f"{m}__{mt}__Dominance"] = sc
    oof_prev["y_Dominance"] = y_d
    oof_prev["sid_Dominance"] = g_d
    np.savez(OUT / "dino_vit_oof_scores.npz", **oof_prev)

    # Generate Dominance + updated 3-panel ROC figures
    make_dominance_figures(df_all, dom_scores, y_d, oof_prev)

    # Rewrite dino_vit_report.md with all 3 dimensions: Valence, Arousal, Dominance
    md = ["# Phase 1 & Phase 2 Results: DINO vs ViT Transformers on Raw DREAMER.mat\n"]
    md.append("- **Protocol:** Strictly 5-fold subject-disjoint CV (same splits as classical & RoboDINO-CNN runs), raw `DREAMER.mat` (23 subjects, 414 trials).")
    md.append("- **Backbone:** Genuine 1D Patch-Token Vision Transformer (`SignalViT`: patch=16 → 32 tokens, `d_model=128`, `4 layers`, `4 heads`).")
    md.append("- **Order Executed:** Phase 1 `EEG (512×14)` DINO→ViT, `ECG (512×2)` DINO→ViT; Phase 2 `EEG+ECG (512×16)` DINO→ViT.")
    md.append("- **Emotion Dimensions:** **Valence, Arousal, and Dominance** (extreme tertiles).\n")
    for t in ("Valence", "Arousal", "Dominance"):
        sub = df_all[df_all.task == t]
        md.append(f"\n## {t} (Extreme Tertiles, n={int(sub.n_trials.iloc[0])})\n")
        md.append("| Phase | Modality | Input Shape | Model | Accuracy | BalAcc (95% CI) | F1 (Macro) | Sensitivity | Specificity | Precision | ROC-AUC | MCC |")
        md.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            md.append(f"| {r.phase} | {r.modality} | `{r.input_shape}` | **{r.model}** | {r.accuracy:.4f} | {r.balanced_acc:.4f} ({r.ci_lo:.3f}–{r.ci_hi:.3f}) | {r.f1_macro:.4f} | {r.sensitivity:.4f} | {r.specificity:.4f} | {r.precision:.4f} | {r.roc_auc:.4f} | {r.mcc:.4f} |")
    (OUT / "dino_vit_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\nDONE in {(time.time()-t0)/60:.1f} min! Updated dino_vit_comparison_table.csv (now {len(df_all)} rows across Valence, Arousal & Dominance).")


if __name__ == "__main__":
    main()
