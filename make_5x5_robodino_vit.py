"""
Class-Wise 5x5 Confusion Matrices (Raw Ratings 1..5) for:
  - Track 1: RoboDINO-Bio CNN (`full`, saved checkpoints: robodino_full_s0_f0..f4.pt)
             (both EEG+ECG fused embeddings and EEG-only embeddings)
  - Track 2: DINO (SSL SignalViT, saved checkpoints: dino_{eeg,ecg,both}_f0..f4.pt)
  - Track 2: Supervised 1D ViT (SignalViT, n_classes=5, EEG 512x14, trained fresh across 5 folds)

All evaluated under the exact same 5-fold subject-disjoint CV (SEED=0) on REAL DREAMER.mat
across Valence, Arousal, and Dominance (n=414 trials each, ratings 1..5).

Outputs:
  - dreamer_v2_real_out/report_figures/cm_5x5_robodino_vs_vit_vad.png (primary 3x3 comparison)
  - dreamer_v2_real_out/report_figures/cm_5x5_dino_modalities_vad.png (3x3 DINO EEG/ECG/EEG+ECG)
  - dreamer_v2_real_out/cm_5x5_robodino_vit_metrics.csv               (overall + per-class metrics)
  (Also copied to dino_vit_out/figures/ and conversation artifact dir.)
"""
import gc
import math
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt
from joblib import Parallel, delayed

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

import run_dino_vit as dv

ROOT = Path(r"c:\Users\vaishnavi bhandary\Desktop\New project")
OUT_T1 = ROOT / "dreamer_v2_real_out"
OUT_RF = OUT_T1 / "report_figures"
OUT_DV = ROOT / "dino_vit_out" / "figures"
OUT_CACHE = ROOT / "dino_vit_out" / "cm5_ckpts"
OUT_ART = Path(r"C:\Users\vaishnavi bhandary\.gemini\antigravity\brain\70da7a7f-0565-4072-ae11-ab3088f65d3b")
for p in (OUT_RF, OUT_DV, OUT_CACHE, OUT_ART):
    p.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = dv.SEED
N_FOLDS = dv.N_FOLDS
LABELS_5 = [1, 2, 3, 4, 5]
NAMES_5 = ["1\n(V. Low)", "2\n(Low)", "3\n(Neutral)", "4\n(High)", "5\n(V. High)"]
VIT5_EPOCHS = 15

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "savefig.dpi": 280,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


# ------------------------------------------------------------------ Track 1 RoboDINO-Bio CNN Architecture
class EEGEnc(nn.Module):
    def __init__(self, C=14, F1=16, D=2, F2=64, k=64, emb=128, drop=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.GroupNorm(4, F1),
            nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False),
            nn.GroupNorm(8, F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(drop),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.GroupNorm(8, F2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(drop),
        )
        self.proj = nn.Linear(2 * F2, emb)

    def forward(self, x):
        h = self.net(x.unsqueeze(1)).squeeze(2)
        return self.proj(torch.cat([h.mean(-1), h.var(-1, unbiased=False).add(1e-5).sqrt()], 1))


class ECGEnc(nn.Module):
    def __init__(self, C=2, emb=128, ch=(32, 64, 96, 128), drop=0.1):
        super().__init__()
        L, c = [], C
        for i, o in enumerate(ch):
            k = 15 if i == 0 else 9
            L += [
                nn.Conv1d(c, o, k, stride=2, padding=k // 2, bias=False),
                nn.GroupNorm(8, o),
                nn.GELU(),
                nn.Conv1d(o, o, 5, padding=2, bias=False),
                nn.GroupNorm(8, o),
                nn.GELU(),
            ]
            c = o
        self.net = nn.Sequential(*L, nn.Dropout(drop))
        self.proj = nn.Linear(2 * c, emb)

    def forward(self, x):
        h = self.net(x)
        return self.proj(torch.cat([h.mean(-1), h.var(-1, unbiased=False).add(1e-5).sqrt()], 1))


class RoboDINONet(nn.Module):
    def __init__(self, F1=16, F2=64, emb=128, hid=512, bott=64, k=512):
        super().__init__()
        self.enc = nn.ModuleDict({"eeg": EEGEnc(F1=F1, F2=F2, emb=emb), "ecg": ECGEnc(emb=emb)})
        mlp = lambda: nn.Sequential(
            nn.Linear(emb, hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU(),
            nn.Linear(hid, bott),
        )
        self.head = nn.ModuleDict({"eeg": mlp(), "ecg": mlp()})
        self.proto = nn.Parameter(torch.randn(k, bott))


# ------------------------------------------------------------------ Data Loading
def load_labels_and_256ecg():
    mat_path = ROOT / "DREAMER.mat"

    # Load labels and process one trial at a time (low peak RAM!)
    sos_ecg = butter(3, [0.5 / 128.0, 40.0 / 128.0], btype="band", output="sos")
    def ecg_clean(x):
        return sosfiltfilt(sos_ecg, np.asarray(x, float) - np.asarray(x, float).mean(1, keepdims=True), axis=-1)

    t0 = time.time()
    D = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)["DREAMER"].Data
    sid, val, aro, dom = [], [], [], []
    XE, XC, W_TR, W_BASE = [], [], [], []
    i = 0
    for s in range(len(D)):
        v = np.asarray(D[s].ScoreValence, float).ravel()
        a = np.asarray(D[s].ScoreArousal, float).ravel()
        d = np.asarray(D[s].ScoreDominance, float).ravel()
        for t in range(len(a)):
            sid.append(s); val.append(v[t]); aro.append(a[t]); dom.append(d[t])
            eeg_s = dv.orient(D[s].EEG.stimuli[t], 14)
            ecg_s = dv.orient(D[s].ECG.stimuli[t], 2)
            eeg_b = dv.orient(D[s].EEG.baseline[t], 14)
            ecg_b = dv.orient(D[s].ECG.baseline[t], 2)
            xb = dv.prep_eeg(eeg_b)
            se = 1.4826 * np.median(np.abs(xb - np.median(xb, 1, keepdims=True)), 1) + 1e-6
            sc = ecg_clean(ecg_b).std(1) + 1e-6
            for b, (e, c) in enumerate(((eeg_s, ecg_s), (eeg_b, ecg_b))):
                xe = np.clip(dv.prep_eeg(e) / se[:, None], -10, 10)
                xc = np.clip(ecg_clean(c) / sc[:, None], -10, 10)
                we = dv.sliding(xe, 512, 256)
                nw = min(we.shape[1], (xc.shape[1] - 1024) // 512 + 1)
                we = we[:, :nw].transpose(1, 0, 2)
                wc = dv.sliding(xc, 1024, 512)[:, :nw].transpose(1, 0, 2)
                amp = np.ptp(we, -1).max(1)
                k = dv.keep_mask(amp)
                XE.append(we[k].astype(np.float16).copy())
                XC.append(wc[k].astype(np.float16).copy())
                W_TR.append(np.full(int(k.sum()), i, dtype=np.int32))
                W_BASE.append(np.full(int(k.sum()), b, dtype=np.int8))
            i += 1
    del D
    gc.collect()
    sid = np.asarray(sid, int)
    val = np.asarray(val, int)
    aro = np.asarray(aro, int)
    dom = np.asarray(dom, int)
    W_TR = np.concatenate(W_TR)
    W_BASE = np.concatenate(W_BASE)
    W_REC = W_TR * 2 + W_BASE
    print(f"Extracted Track 1 RoboDINO windows: {len(XE)} chunks, M={len(W_TR)} in {time.time()-t0:.1f}s", flush=True)
    return sid, val, aro, dom, XE, XC, W_TR, W_BASE, W_REC


# ------------------------------------------------------------------ Frozen Feature Extraction & 5-Class Linear Probe
@torch.no_grad()
def extract_robodino_emb(net, XE_list, XC_list, W_REC, sid, mod="both"):
    net.eval()
    oe, oc = [], []
    for we, wc in zip(XE_list, XC_list):
        if mod in ("eeg", "both"):
            xb = torch.as_tensor(we, dtype=torch.float32, device=DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
                oe.append(net.enc["eeg"](xb).float().cpu())
        if mod in ("ecg", "both"):
            cb = torch.as_tensor(wc, dtype=torch.float32, device=DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
                oc.append(net.enc["ecg"](cb).float().cpu())
    parts = []
    if mod in ("eeg", "both"):
        parts.append(torch.cat(oe, 0).numpy())
    if mod in ("ecg", "both"):
        parts.append(torch.cat(oc, 0).numpy())
    Ew = np.concatenate(parts, axis=1)
    M = pd.DataFrame(Ew).groupby(W_REC).mean().values  # (2*N, D)
    return dv.subj_norm(M[0::2] - M[1::2], sid)


def fit_5class_probe(Xtr, ytr, gtr, Xte):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    try:
        cv = list(GroupKFold(min(4, len(np.unique(gtr)))).split(A, ytr, gtr))
        clf = LogisticRegressionCV(
            Cs=(1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1),
            cv=cv, scoring="balanced_accuracy",
            class_weight="balanced", max_iter=3000,
        ).fit(A, ytr)
    except Exception:
        clf = LogisticRegression(C=0.03, class_weight="balanced", max_iter=3000).fit(A, ytr)
    return clf.predict(B)


# ------------------------------------------------------------------ 5-Class Supervised ViT Training
def train_vit_5class_fold(Xm_t, W_BASE, W_TR, W_SID, y_trial_1to5, sid, te_subj, task_name, fold, in_ch=14, epochs=VIT5_EPOCHS):
    cache = OUT_CACHE / f"vit5_eeg_{task_name.lower()}_f{fold}.npz"
    if cache.exists():
        z = np.load(cache)
        print(f"    [ViT-5cls EEG {task_name:9s} f{fold}] loaded cached predictions", flush=True)
        return z["te_trials"], z["preds"]

    y_zero = (y_trial_1to5 - 1).astype(np.int64)  # 0..4
    w_lab = y_zero[W_TR]
    tr_idx = np.where((W_BASE == 0) & (~np.isin(W_SID, te_subj)))[0]
    te_idx = np.where((W_BASE == 0) & (np.isin(W_SID, te_subj)))[0]

    tr_t = torch.as_tensor(tr_idx, dtype=torch.long, device=DEVICE)
    y_tr_all = torch.as_tensor(w_lab[tr_idx], dtype=torch.long, device=DEVICE)
    cnts = np.bincount(w_lab[tr_idx], minlength=5).astype(float)
    w_cls = torch.tensor(cnts.sum() / (5.0 * np.maximum(cnts, 1.0)), dtype=torch.float32, device=DEVICE)

    off = {"Valence": 0, "Arousal": 50, "Dominance": 90}[task_name]
    dv.set_seed(SEED + 2000 + 100 * fold + off)
    net = dv.SupervisedViT(in_ch=in_ch, n_classes=5).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=dv.VIT_LR, weight_decay=dv.VIT_WD)
    amp = (DEVICE == "cuda")
    scaler = torch.amp.GradScaler(enabled=amp)
    crit = nn.CrossEntropyLoss(weight=w_cls, label_smoothing=0.05)

    bs = dv.VIT_BATCH
    spe = max(1, len(tr_t) // bs)
    total = epochs * spe
    step = 0
    t0 = time.time()

    for ep in range(epochs):
        perm = torch.randperm(len(tr_t), device=DEVICE)
        net.train()
        agg_l, agg_a, n_seen = 0.0, 0.0, 0
        for b in range(spe):
            fr = step / total
            lr = dv.VIT_LR * (fr / 0.1 if fr < 0.1 else 0.5 * (1.0 + math.cos(math.pi * (fr - 0.1) / 0.9)))
            for pg in opt.param_groups:
                pg["lr"] = max(lr, 1e-6)
            sel = perm[b * bs:(b + 1) * bs]
            wi = tr_t[sel]
            yb = y_tr_all[sel]
            xb = dv.augment_sig(Xm_t[wi].float(), "eeg")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                lg = net(xb)
                loss = crit(lg, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), dv.CLIP_NORM)
            scaler.step(opt)
            scaler.update()
            agg_l += loss.item() * len(yb)
            agg_a += (lg.argmax(-1) == yb).float().sum().item()
            n_seen += len(yb)
            step += 1
        if ep in (0, 6, epochs - 1):
            print(f"    [ViT-5cls EEG {task_name:9s} f{fold}] ep {ep+1:2d}/{epochs} "
                  f"loss={agg_l/n_seen:.3f} tr_acc={agg_a/n_seen:.3f} | {time.time()-t0:.0f}s", flush=True)

    # Trial-level mean 5-class logits -> argmax (+1 to return 1..5)
    net.eval()
    win_logits = []
    with torch.no_grad():
        for s in range(0, len(te_idx), 512):
            wi = torch.as_tensor(te_idx[s:s + 512], dtype=torch.long, device=DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                win_logits.append(net(Xm_t[wi].float()).float().cpu().numpy())
    win_logits = np.concatenate(win_logits, 0)
    te_trials = np.where(np.isin(sid, te_subj))[0]
    df_lg = pd.DataFrame(win_logits).groupby(W_TR[te_idx]).mean().reindex(te_trials).values
    preds = df_lg.argmax(axis=1) + 1
    np.savez(cache, te_trials=te_trials, preds=preds, logits=df_lg)
    del net
    torch.cuda.empty_cache()
    return te_trials, preds


# ------------------------------------------------------------------ Metrics & Plotting
def compute_class_metrics(model_name, emo_name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS_5)
    total = cm.sum()
    acc = accuracy_score(y_true, y_pred)
    ba = balanced_accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    rows = []
    for i, c in enumerate(LABELS_5):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append(dict(
            model=model_name, task=emo_name, class_label=f"Rating {c}",
            support=int(cm[i, :].sum()),
            precision=round(float(prec), 4),
            recall_sensitivity=round(float(rec), 4),
            specificity=round(float(spec), 4),
            f1=round(float(f1), 4),
            overall_acc=round(float(acc), 4),
            overall_balacc=round(float(ba), 4),
            overall_macro_f1=round(float(mf1), 4),
        ))
    return rows, cm, acc, ba, mf1


def draw_5x5_grid(row_specs, col_specs, cms, stats, suptitle, out_path):
    """row_specs: [(emo, y_true)], col_specs: [(col_key, col_title, cmap)]"""
    nrows, ncols = len(row_specs), len(col_specs)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols + 0.8, 4.65 * nrows + 1.0))
    for r_i, (emo, y_true) in enumerate(row_specs):
        for c_i, (ckey, ctitle, cmap) in enumerate(col_specs):
            ax = axes[r_i, c_i]
            cm = cms[(emo, ckey)]
            acc, ba, mf1 = stats[(emo, ckey)]
            rs = np.maximum(cm.sum(axis=1, keepdims=True), 1)
            cmn = cm / rs
            ann = np.array([[f"{cm[i,j]}\n({cmn[i,j]:.0%})" for j in range(5)] for i in range(5)])
            sns.heatmap(
                cmn, annot=ann, fmt="", cmap=cmap, vmin=0, vmax=max(0.55, cmn.max()),
                cbar=False, xticklabels=["1", "2", "3", "4", "5"], yticklabels=["1", "2", "3", "4", "5"],
                ax=ax, linewidths=0.9, linecolor="white",
                annot_kws={"fontsize": 8.6, "fontweight": "bold"},
            )
            sub = f"Acc={acc:.3f} | BalAcc={ba:.3f} | Macro-F1={mf1:.3f}"
            ax.set_title(sub, fontsize=9.8, fontweight="bold", pad=8)
            if r_i == 0:
                ax.text(0.5, 1.15, ctitle, transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=11.0, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{emo.upper()} (n={len(y_true)})\nTrue Rating", fontsize=10.2, fontweight="bold")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("Predicted Rating" if r_i == nrows - 1 else "", fontsize=9.6, fontweight="bold")
            ax.tick_params(labelsize=9.2)

    fig.suptitle(suptitle, fontsize=14.0, fontweight="bold", y=1.03)
    fig.text(0.5, -0.015,
             "5-Class Ratings: 1 (Very Low) to 5 (Very High)  |  Counts with Row-Normalized Recall (%)  |  Random Chance = 0.200",
             ha="center", fontsize=9.8, color="#444444", style="italic")
    fig.tight_layout(h_pad=1.7, w_pad=1.3)
    fig.savefig(out_path)
    shutil.copy2(out_path, OUT_DV / out_path.name)
    shutil.copy2(out_path, OUT_ART / out_path.name)
    plt.close(fig)
    print(f"Saved {out_path.name}", flush=True)


def main():
    t0 = time.time()
    print(f"Running 5x5 Class-Wise Confusion Matrix pipeline on DEVICE={DEVICE} ...", flush=True)
    cms, stats, all_rows = {}, {}, []
    def record(model_key, emo, y_true, y_pred):
        rows, cm, acc, ba, mf1 = compute_class_metrics(model_key, emo, y_true, y_pred)
        cms[(emo, model_key)] = cm
        stats[(emo, model_key)] = (acc, ba, mf1)
        all_rows.extend(rows)
        print(f"  [{model_key:26s} | {emo:9s}] Acc={acc:.4f} BalAcc={ba:.4f} Macro-F1={mf1:.4f}", flush=True)

    # 1. Track 1: RoboDINO-Bio CNN (`full`, EEG+ECG 256-d) — run BEFORE loading X16 to keep RAM low
    rd_cache = OUT_CACHE / "robodino_5cls_preds.npz"
    if rd_cache.exists():
        zr = np.load(rd_cache)
        sid = zr["sid"]; val = zr["val"]; aro = zr["aro"]; dom = zr["dom"]
        tasks = [("Valence", val), ("Arousal", aro), ("Dominance", dom)]
        print("\n=== [1/3] Loaded cached Track 1 RoboDINO-Bio CNN 5-class predictions ===", flush=True)
        for emo, y in tasks:
            record("RoboDINO-Bio CNN (EEG+ECG)", emo, y, zr[f"both_{emo}"])
            record("RoboDINO-Bio CNN (EEG)", emo, y, zr[f"eeg_{emo}"])
    else:
        sid, val, aro, dom, XE_list, XC_list, W_TR1, W_BASE1, W_REC1 = load_labels_and_256ecg()
        tasks = [("Valence", val), ("Arousal", aro), ("Dominance", dom)]
        SUBJ = np.unique(sid)
        folds = np.array_split(np.random.default_rng(SEED).permutation(SUBJ), N_FOLDS)
        print("\n=== [1/3] Track 1 RoboDINO-Bio CNN (saved robodino_full_s0_f0..f4.pt) ===", flush=True)
        preds_rd_both = {emo: np.zeros(len(sid), int) for emo, _ in tasks}
        preds_rd_eeg  = {emo: np.zeros(len(sid), int) for emo, _ in tasks}
        for k, te in enumerate(folds):
            ck = OUT_T1 / f"robodino_full_s0_f{k}.pt"
            net = RoboDINONet().to(DEVICE)
            net.load_state_dict(torch.load(ck, map_location=DEVICE, weights_only=True))
            E_both = extract_robodino_emb(net, XE_list, XC_list, W_REC1, sid, mod="both")
            E_eeg  = E_both[:, :128]
            del net
            torch.cuda.empty_cache()
            ts = np.isin(sid, te)
            for emo, y in tasks:
                preds_rd_both[emo][ts] = fit_5class_probe(E_both[~ts], y[~ts], sid[~ts], E_both[ts])
                preds_rd_eeg[emo][ts]  = fit_5class_probe(E_eeg[~ts],  y[~ts], sid[~ts], E_eeg[ts])
        del XE_list, XC_list, W_TR1, W_BASE1, W_REC1
        gc.collect()
        save_d = dict(sid=sid, val=val, aro=aro, dom=dom)
        for emo, y in tasks:
            save_d[f"both_{emo}"] = preds_rd_both[emo]
            save_d[f"eeg_{emo}"] = preds_rd_eeg[emo]
            record("RoboDINO-Bio CNN (EEG+ECG)", emo, y, preds_rd_both[emo])
            record("RoboDINO-Bio CNN (EEG)", emo, y, preds_rd_eeg[emo])
        np.savez(rd_cache, **save_d)

    SUBJ = np.unique(sid)
    folds = np.array_split(np.random.default_rng(SEED).permutation(SUBJ), N_FOLDS)

    # 2. Track 2: DINO Transformer (saved dino_{eeg,ecg,both}_f0..f4.pt)
    X16, W_TR16, W_BASE16, W_SID16, W_REC16, REC_LO16, REC_HI16, sid16, _, _, _ = dv.load_or_build_data()
    assert np.array_equal(sid, sid16), "Subject ID mismatch!"
    print("\n=== [2/3] Track 2 DINO Transformer (saved dino_{eeg,ecg,both}_f0..f4.pt) ===", flush=True)
    X16_t = torch.as_tensor(X16, device=DEVICE)
    del X16
    gc.collect()
    LO_t = torch.as_tensor(REC_LO16, dtype=torch.long, device=DEVICE)
    HI_t = torch.as_tensor(REC_HI16, dtype=torch.long, device=DEVICE)
    for mod_label, mod_key, ch_sl, in_ch in [
        ("EEG",     "eeg",  slice(0, 14),  14),
        ("ECG",     "ecg",  slice(14, 16), 2),
        ("EEG+ECG", "both", slice(0, 16),  16),
    ]:
        Xm_t = X16_t[:, ch_sl, :]
        preds_d = {emo: np.zeros(len(sid), int) for emo, _ in tasks}
        for k, te in enumerate(folds):
            tea, _ = dv.train_dino_fold(Xm_t, LO_t, HI_t, np.array([]), mod_key, in_ch, k)
            E_tr = dv.extract_trial_emb(tea, Xm_t, W_REC16, sid)
            del tea
            torch.cuda.empty_cache()
            ts = np.isin(sid, te)
            for emo, y in tasks:
                preds_d[emo][ts] = fit_5class_probe(E_tr[~ts], y[~ts], sid[~ts], E_tr[ts])
        for emo, y in tasks:
            record(f"DINO ViT ({mod_label})", emo, y, preds_d[emo])

    # 3. Track 2: Supervised 5-Class ViT (SignalViT, n_classes=5, EEG 512x14)
    print(f"\n=== [3/3] Track 2 Supervised 5-Class ViT (EEG 512x14, {VIT5_EPOCHS} epochs x 5 folds x 3 tasks) ===", flush=True)
    Xeeg_t = X16_t[:, :14, :]
    for emo, y in tasks:
        preds_v = np.zeros(len(sid), int)
        for k, te in enumerate(folds):
            te_tr, pr = train_vit_5class_fold(Xeeg_t, W_BASE16, W_TR16, W_SID16, y, sid, te, emo, k, in_ch=14, epochs=VIT5_EPOCHS)
            preds_v[te_tr] = pr
        record("ViT Supervised (EEG)", emo, y, preds_v)

    # Save CSV metrics
    df_m = pd.DataFrame(all_rows)
    csv_path = OUT_T1 / "cm_5x5_robodino_vit_metrics.csv"
    df_m.to_csv(csv_path, index=False)
    print(f"\nSaved metrics CSV -> {csv_path}", flush=True)

    # Figure 1 (PRIMARY): 3x3 RoboDINO-Bio CNN vs DINO ViT vs Supervised ViT
    row_specs = tasks
    draw_5x5_grid(
        row_specs,
        [
            ("RoboDINO-Bio CNN (EEG+ECG)", "RoboDINO-Bio CNN\n(EEG+ECG, SSL)", "Blues"),
            ("DINO ViT (EEG)",             "DINO Transformer\n(EEG 512×14, SSL)", "Oranges"),
            ("ViT Supervised (EEG)",       "ViT Transformer\n(EEG 512×14, Supervised)", "Greens"),
        ],
        cms, stats,
        "Class-Wise 5×5 Confusion Matrices — Valence, Arousal & Dominance\nRoboDINO-Bio vs. DINO Transformer vs. Supervised ViT (5-Fold Subject-Disjoint, Real DREAMER.mat)",
        OUT_RF / "cm_5x5_robodino_vs_vit_vad.png",
    )

    # Figure 2: 3x3 Track 2 DINO across EEG, ECG, EEG+ECG
    draw_5x5_grid(
        row_specs,
        [
            ("DINO ViT (EEG)",     "Phase 1: DINO\nEEG (512×14)", "Blues"),
            ("DINO ViT (ECG)",     "Phase 1: DINO\nECG (512×2)",  "Oranges"),
            ("DINO ViT (EEG+ECG)", "Phase 2: DINO\nEEG+ECG (512×16)", "Greens"),
        ],
        cms, stats,
        "Class-Wise 5×5 Confusion Matrices — DINO Transformer Across Modalities\nValence, Arousal & Dominance (5-Fold Subject-Disjoint, Real DREAMER.mat)",
        OUT_RF / "cm_5x5_dino_modalities_vad.png",
    )

    print(f"\nDONE in {(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
