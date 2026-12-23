"""
Generate publication-grade unified confusion matrices for Valence, Arousal & Dominance:
  1. cm_summary_dino_vs_vit.png  : All 18 exact DINO/ViT confusion matrices (3 emotions x 6 modality/model rows)
  2. cm_feature_blocks_vad.png   : Handcrafted feature-block confusion matrices (3 emotions x 6 feature blocks)
  3. cm_best_models_vad.png      : Compact 2x3 slide figure (Classical EEG+ECG vs Best DINO/ViT per emotion)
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
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path(r"c:\Users\vaishnavi bhandary\Desktop\New project")
DV_CSV = ROOT / "dino_vit_out" / "dino_vit_comparison_table.csv"
FEAT_PKL = ROOT / "dreamer_v2_real_out" / "features_e514b4b857.pkl"
OUT_DV = ROOT / "dino_vit_out" / "figures"
OUT_RF = ROOT / "dreamer_v2_real_out" / "report_figures"
OUT_ART = Path(r"C:\Users\vaishnavi bhandary\.gemini\antigravity\brain\70da7a7f-0565-4072-ae11-ab3088f65d3b")
for p in (OUT_DV, OUT_RF, OUT_ART):
    p.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "savefig.dpi": 260,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def save_all(fig, name, save_rf=True):
    fig.savefig(OUT_DV / name)
    if save_rf:
        shutil.copy2(OUT_DV / name, OUT_RF / name)
    shutil.copy2(OUT_DV / name, OUT_ART / name)
    plt.close(fig)
    print("Saved:", name)


def draw_cm_ax(ax, tn, fp, fn, tp, title, cmap="Blues", show_ylabel=True, show_xlabel=True):
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ann = np.array([[f"{cm[i,j]}\n({cmn[i,j]:.0%})" for j in range(2)] for i in range(2)])
    sns.heatmap(
        cmn, annot=ann, fmt="", cmap=cmap, vmin=0, vmax=1, cbar=False,
        xticklabels=["Low", "High"], yticklabels=["Low", "High"],
        ax=ax, linewidths=0.9, linecolor="white",
        annot_kws={"fontsize": 8.6, "fontweight": "bold"},
    )
    ax.set_title(title, fontsize=8.7, fontweight="bold", pad=4)
    ax.set_xlabel("Predicted" if show_xlabel else "", fontsize=8.0)
    ax.set_ylabel("True" if show_ylabel else "", fontsize=8.0)
    ax.tick_params(labelsize=7.8)


# ------------------------------------------------------------------ 1. All 18 DINO/ViT CMs
df = pd.read_csv(DV_CSV)
emotions = ["Valence", "Arousal", "Dominance"]
row_specs = [
    ("EEG",     "DINO", "Phase 1: EEG (512×14) — DINO",     "Oranges"),
    ("EEG",     "ViT",  "Phase 1: EEG (512×14) — ViT",      "Blues"),
    ("ECG",     "DINO", "Phase 1: ECG (512×2) — DINO",      "Oranges"),
    ("ECG",     "ViT",  "Phase 1: ECG (512×2) — ViT",       "Blues"),
    ("EEG+ECG", "DINO", "Phase 2: EEG+ECG (512×16) — DINO", "Oranges"),
    ("EEG+ECG", "ViT",  "Phase 2: EEG+ECG (512×16) — ViT",  "Blues"),
]

fig, axes = plt.subplots(6, 3, figsize=(10.2, 16.2))
for r_i, (mod, mt, r_label, cmap) in enumerate(row_specs):
    for c_i, emo in enumerate(emotions):
        row = df[(df.task == emo) & (df.modality == mod) & (df.model == mt)].iloc[0]
        title = f"{emo} | Acc={row.accuracy:.3f}  F1={row.f1_macro:.3f}\nSens={row.sensitivity:.3f}  Spec={row.specificity:.3f}"
        draw_cm_ax(
            axes[r_i, c_i], int(row.tn), int(row.fp), int(row.fn), int(row.tp),
            title, cmap=cmap, show_ylabel=(c_i == 0), show_xlabel=(r_i == 5),
        )
        if c_i == 0:
            axes[r_i, c_i].set_ylabel(f"{r_label}\n\nTrue", fontsize=8.4, fontweight="bold")
        if r_i == 0:
            axes[r_i, c_i].text(0.5, 1.33, emo.upper(), transform=axes[r_i, c_i].transAxes,
                                ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#222222")

fig.suptitle("Master Confusion Matrices — Phase 1 & 2 (DINO vs ViT)\nValence, Arousal & Dominance (5-Fold Subject-Disjoint, Real DREAMER.mat)",
             fontsize=13.2, fontweight="bold", y=1.008)
fig.tight_layout(h_pad=1.7, w_pad=1.2)
save_all(fig, "cm_summary_dino_vs_vit.png", save_rf=True)


# ------------------------------------------------------------------ 2. Classical Feature-Block CMs (V, A, D)
def extreme_split(score, sid, q=1 / 3):
    z = np.zeros(len(score))
    for s in np.unique(sid):
        m = sid == s
        z[m] = (score[m] - score[m].mean()) / (score[m].std() + 1e-8)
    lo, hi = np.quantile(z, [q, 1 - q])
    keep = (z <= lo) | (z >= hi)
    return keep, (z[keep] >= hi).astype(int)


def subj_norm(A, g):
    An = A.copy()
    for s in np.unique(g):
        m = g == s
        An[m] = (A[m] - A[m].mean(0)) / (A[m].std(0) + 1e-8)
    return np.nan_to_num(An)


D = sio.loadmat(str(ROOT / "DREAMER.mat"), squeeze_me=True, struct_as_record=False)["DREAMER"].Data
sid, val, aro, dom = [], [], [], []
for s in range(len(D)):
    v = np.asarray(D[s].ScoreValence, float).ravel()
    a = np.asarray(D[s].ScoreArousal, float).ravel()
    d = np.asarray(D[s].ScoreDominance, float).ravel()
    for t in range(len(a)):
        sid.append(s); val.append(v[t]); aro.append(a[t]); dom.append(d[t])
sid = np.asarray(sid, int)
scores_map = {
    "Valence":   np.asarray(val, float),
    "Arousal":   np.asarray(aro, float),
    "Dominance": np.asarray(dom, float),
}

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

BLOCKS = [
    ("DE\n(70 feats)",      slice(0, 70)),
    ("Asymmetry\n(35 feats)", slice(70, 105)),
    ("Band Ratios\n(28 feats)", slice(105, 133)),
    ("Hjorth\n(28 feats)",  slice(133, 161)),
    ("ECG HRV\n(7 feats)",  slice(231, 238)),
    ("EEG+ECG All\n(238 feats)", slice(0, 238)),
]

block_cms = {}
fig, axes = plt.subplots(3, 6, figsize=(17.2, 8.6))
for r_i, emo in enumerate(emotions):
    keep, y = extreme_split(scores_map[emo], sid)
    g = sid[keep]
    for c_i, (bl_name, sl) in enumerate(BLOCKS):
        Xs = Xn[keep][:, sl]
        k = min(40, Xs.shape[1])
        clf = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), SVC(C=1.0, class_weight="balanced"))
        pred = cross_val_predict(clf, Xs, y, groups=g, cv=LeaveOneGroupOut(), n_jobs=-1)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro")
        ba = balanced_accuracy_score(y, pred)
        block_cms[(emo, bl_name.replace("\n", " "))] = (tn, fp, fn, tp, acc, ba, f1)
        cmap = "Greens" if bl_name.startswith("EEG+ECG") else "YlGnBu"
        title = f"Acc={acc:.3f} | F1={f1:.3f}"
        draw_cm_ax(axes[r_i, c_i], tn, fp, fn, tp, title, cmap=cmap,
                   show_ylabel=(c_i == 0), show_xlabel=(r_i == 2))
        if r_i == 0:
            axes[r_i, c_i].text(0.5, 1.18, bl_name, transform=axes[r_i, c_i].transAxes,
                                ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#222222")
        if c_i == 0:
            axes[r_i, c_i].set_ylabel(f"{emo.upper()}\n(n={len(y)})\n\nTrue", fontsize=9.6, fontweight="bold")

fig.suptitle("Confusion Matrices by Feature Group — Valence, Arousal & Dominance\n(SVM, Leave-One-Subject-Out CV on Real DREAMER.mat)",
             fontsize=13.4, fontweight="bold", y=1.02)
fig.tight_layout(h_pad=1.8, w_pad=0.9)
save_all(fig, "cm_feature_blocks_vad.png", save_rf=True)


# ------------------------------------------------------------------ 3. Compact 2x3 Slide Figure (Best per emotion)
fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.2))
for c_i, emo in enumerate(emotions):
    # Top row: Classical EEG+ECG All (238 feats)
    tn, fp, fn, tp, acc, ba, f1 = block_cms[(emo, "EEG+ECG All (238 feats)")]
    draw_cm_ax(axes[0, c_i], tn, fp, fn, tp,
               f"Classical SVM (238 feats)\nAcc={acc:.3f} | BalAcc={ba:.3f} | F1={f1:.3f}",
               cmap="Blues", show_ylabel=(c_i == 0), show_xlabel=False)
    axes[0, c_i].text(0.5, 1.24, f"{emo.upper()}", transform=axes[0, c_i].transAxes,
                      ha="center", va="bottom", fontsize=12.0, fontweight="bold", color="#222222")

    # Bottom row: Best Transformer (DINO/ViT) for that emotion
    sub_e = df[df.task == emo].sort_values("balanced_acc", ascending=False).iloc[0]
    draw_cm_ax(axes[1, c_i], int(sub_e.tn), int(sub_e.fp), int(sub_e.fn), int(sub_e.tp),
               f"Best Transformer: {sub_e.modality} {sub_e.model}\nAcc={sub_e.accuracy:.3f} | BalAcc={sub_e.balanced_acc:.3f} | F1={sub_e.f1_macro:.3f}",
               cmap="Oranges", show_ylabel=(c_i == 0), show_xlabel=True)

axes[0, 0].set_ylabel("Classical Features\n(LOSO)\n\nTrue", fontsize=9.4, fontweight="bold")
axes[1, 0].set_ylabel("Best DINO / ViT\n(5-Fold Subj-Disjoint)\n\nTrue", fontsize=9.4, fontweight="bold")

fig.suptitle("Best Confusion Matrices — Valence, Arousal & Dominance\nClassical EEG+ECG Features vs Best Phase 1/2 Transformer",
             fontsize=13.2, fontweight="bold", y=1.03)
fig.tight_layout(h_pad=1.9, w_pad=1.2)
save_all(fig, "cm_best_models_vad.png", save_rf=True)

print("\nAll 3 confusion-matrix figures saved successfully!")
