"""
Class-wise Multi-Class Confusion Matrices on Real DREAMER.mat (strict LOSO CV):
  1. cm_classwise_5class_vad.png : 5x5 matrices (Ratings 1, 2, 3, 4, 5) for Valence, Arousal & Dominance
  2. cm_classwise_4class_va.png  : 4x4 quadrant matrix (LV-LA, LV-HA, HV-LA, HV-HA)
  3. cm_classwise_metrics.csv    : Per-class Precision, Recall (Sensitivity), Specificity, F1, and Support
"""
import pickle
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, classification_report,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path(r"c:\Users\vaishnavi bhandary\Desktop\New project")
FEAT_PKL = ROOT / "dreamer_v2_real_out" / "features_e514b4b857.pkl"
OUT_RF = ROOT / "dreamer_v2_real_out" / "report_figures"
OUT_DV = ROOT / "dino_vit_out" / "figures"
OUT_ART = Path(r"C:\Users\vaishnavi bhandary\.gemini\antigravity\brain\70da7a7f-0565-4072-ae11-ab3088f65d3b")
for p in (OUT_RF, OUT_DV, OUT_ART):
    p.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "savefig.dpi": 280,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def subj_norm(A, g):
    An = A.copy()
    for s in np.unique(g):
        m = g == s
        An[m] = (A[m] - A[m].mean(0)) / (A[m].std(0) + 1e-8)
    return np.nan_to_num(An)


def median_split(score, sid):
    y = np.zeros(len(score), int)
    for s in np.unique(sid):
        m = sid == s
        y[m] = score[m] > np.median(score[m])
    return y


def per_class_stats(task_name, y_true, y_pred, class_names, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    rows = []
    for i, (lbl, cname) in enumerate(zip(labels, class_names)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append(dict(
            task=task_name,
            class_label=cname,
            support=int(cm[i, :].sum()),
            precision=round(float(prec), 4),
            recall_sensitivity=round(float(rec), 4),
            specificity=round(float(spec), 4),
            f1=round(float(f1), 4),
            tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
        ))
    return rows, cm


def draw_multiclass_cm(ax, cm, names, title, cmap="Blues"):
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cmn = cm / row_sums
    ann = np.array([[f"{cm[i,j]}\n{cmn[i,j]:.0%}" for j in range(len(names))] for i in range(len(names))])
    sns.heatmap(
        cmn, annot=ann, fmt="", cmap=cmap, vmin=0, vmax=max(0.55, cmn.max()),
        cbar=True, cbar_kws={"shrink": 0.78, "label": "Row recall"},
        xticklabels=names, yticklabels=names, ax=ax,
        linewidths=0.8, linecolor="white",
        annot_kws={"fontsize": 8.0, "fontweight": "bold"},
    )
    ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xlabel("Predicted Class", fontsize=9.2)
    ax.set_ylabel("True Class", fontsize=9.2)
    ax.tick_params(labelsize=8.5)


def main():
    D = sio.loadmat(str(ROOT / "DREAMER.mat"), squeeze_me=True, struct_as_record=False)["DREAMER"].Data
    sid, val, aro, dom = [], [], [], []
    for s in range(len(D)):
        v = np.asarray(D[s].ScoreValence, float).ravel()
        a = np.asarray(D[s].ScoreArousal, float).ravel()
        d = np.asarray(D[s].ScoreDominance, float).ravel()
        for t in range(len(a)):
            sid.append(s); val.append(v[t]); aro.append(a[t]); dom.append(d[t])
    sid = np.asarray(sid, int)
    val = np.asarray(val, int)
    aro = np.asarray(aro, int)
    dom = np.asarray(dom, int)

    res = pickle.load(open(FEAT_PKL, "rb"))
    X = np.stack([r[1] for r in res])
    for s in np.unique(sid):
        m = np.where(sid == s)[0]
        sub = X[m]
        med = np.where(np.isnan(np.nanmedian(sub, 0)), 0, np.nanmedian(sub, 0))
        bad = np.where(np.isnan(sub))
        sub[bad] = med[bad[1]]
        X[m] = sub
    Xn = subj_norm(X, sid)

    # 1. 5-Class Raw Ratings (1..5) for Valence, Arousal & Dominance (LOSO, balanced LogReg)
    clf_5 = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=40),
                          LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
    all_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.2))
    labels_5 = [1, 2, 3, 4, 5]
    names_5 = ["1\n(Very Low)", "2\n(Low)", "3\n(Neutral)", "4\n(High)", "5\n(Very High)"]
    short_5 = ["1", "2", "3", "4", "5"]

    for ax, (emo, y, cmap) in zip(axes, [
        ("Valence",   val, "Blues"),
        ("Arousal",   aro, "Oranges"),
        ("Dominance", dom, "Greens"),
    ]):
        pred = cross_val_predict(clf_5, Xn, y, groups=sid, cv=LeaveOneGroupOut(), n_jobs=-1)
        acc = accuracy_score(y, pred)
        ba = balanced_accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro", zero_division=0)
        rows, cm = per_class_stats(f"{emo} (5-class)", y, pred, short_5, labels_5)
        all_rows.extend(rows)
        title = f"{emo} (5-Class, n={len(y)})\nAcc={acc:.3f} | BalAcc={ba:.3f} | Macro-F1={f1:.3f} (chance 0.20)"
        draw_multiclass_cm(ax, cm, names_5, title, cmap=cmap)
        print(f"\n=== {emo} (5-class LOSO) | Acc={acc:.3f} BalAcc={ba:.3f} Macro-F1={f1:.3f} ===")
        print(pd.DataFrame(rows)[["class_label", "support", "precision", "recall_sensitivity", "specificity", "f1"]].to_string(index=False))

    fig.suptitle("Class-Wise 5×5 Confusion Matrices — Raw Ratings (1 to 5)\nValence, Arousal & Dominance (LogReg, Leave-One-Subject-Out, Real DREAMER.mat)",
                 fontsize=13.4, fontweight="bold", y=1.05)
    fig.tight_layout(w_pad=1.6)
    p5 = OUT_RF / "cm_classwise_5class_vad.png"
    fig.savefig(p5)
    shutil.copy2(p5, OUT_DV / p5.name)
    shutil.copy2(p5, OUT_ART / p5.name)
    plt.close(fig)

    # 2. 4-Class Quadrant Confusion Matrix (LV-LA, LV-HA, HV-LA, HV-HA)
    y_val = median_split(val.astype(float), sid)
    y_aro = median_split(aro.astype(float), sid)
    y_quad = y_val * 2 + y_aro
    q_names = ["LV-LA\n(Sad/Calm)", "LV-HA\n(Angry/Fear)", "HV-LA\n(Relaxed)", "HV-HA\n(Happy/Excited)"]
    q_short = ["LV-LA", "LV-HA", "HV-LA", "HV-HA"]
    pred4 = cross_val_predict(clf_5, Xn, y_quad, groups=sid, cv=LeaveOneGroupOut(), n_jobs=-1)
    acc4 = accuracy_score(y_quad, pred4)
    ba4 = balanced_accuracy_score(y_quad, pred4)
    f14 = f1_score(y_quad, pred4, average="macro", zero_division=0)
    rows4, cm4 = per_class_stats("VA Quadrants (4-class)", y_quad, pred4, q_short, [0, 1, 2, 3])
    all_rows.extend(rows4)
    print(f"\n=== 4-Class VA Quadrants (LOSO) | Acc={acc4:.3f} BalAcc={ba4:.3f} Macro-F1={f14:.3f} ===")
    print(pd.DataFrame(rows4)[["class_label", "support", "precision", "recall_sensitivity", "specificity", "f1"]].to_string(index=False))

    # Side-by-side: 4x4 Quadrant CM + Per-Class F1 Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    draw_multiclass_cm(
        axes[0], cm4, q_names,
        f"4-Class VA Quadrant Confusion Matrix (n={len(y_quad)})\nAcc={acc4:.3f} | BalAcc={ba4:.3f} | Macro-F1={f14:.3f} (chance 0.25)",
        cmap="Purples",
    )
    df_all = pd.DataFrame(all_rows)
    df_5 = df_all[df_all.task.str.contains("5-class")]
    x = np.arange(5)
    w = 0.26
    for k, (tsk, col, lbl) in enumerate([
        ("Valence (5-class)",   "#0072B2", "Valence"),
        ("Arousal (5-class)",   "#D55E00", "Arousal"),
        ("Dominance (5-class)", "#009E73", "Dominance"),
    ]):
        d = df_5[df_5.task == tsk]
        axes[1].bar(x + (k - 1) * w, d.f1, width=w, color=col, alpha=0.92, label=lbl, zorder=3)
    axes[1].axhline(0.20, color="#B00020", ls="--", lw=1.2, label="Random chance (0.20)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Class 1", "Class 2", "Class 3", "Class 4", "Class 5"])
    axes[1].set_ylim(0.0, 0.45)
    axes[1].set_ylabel("F1-Score")
    axes[1].set_title("Per-Class F1-Score (5-Class V / A / D)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", color="#E2E6EA", zorder=0)
    axes[1].legend(fontsize=8.3, frameon=True, edgecolor="#CCCCCC")

    fig.suptitle("Class-Wise Emotion Quadrants (4×4) & Per-Class F1 Breakdown — Real DREAMER.mat",
                 fontsize=13.0, fontweight="bold", y=1.03)
    fig.tight_layout(w_pad=2.0)
    p4 = OUT_RF / "cm_classwise_4class_va.png"
    fig.savefig(p4)
    shutil.copy2(p4, OUT_DV / p4.name)
    shutil.copy2(p4, OUT_ART / p4.name)
    plt.close(fig)

    csv_path = ROOT / "dreamer_v2_real_out" / "cm_classwise_metrics.csv"
    df_all.to_csv(csv_path, index=False)
    print(f"\nSaved:\n  {p5}\n  {p4}\n  {csv_path}")


if __name__ == "__main__":
    main()
