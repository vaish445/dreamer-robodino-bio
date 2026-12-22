"""
Phase 1 & Phase 2: Exact DINO -> ViT Transformer Pipeline on Raw DREAMER.mat
=============================================================================
Phase 1 (Unimodal):
  1. EEG (512 x 14)       : DINO (SSL ViT)  ->  ViT (Supervised)
  2. ECG (512 x 2)        : DINO (SSL ViT)  ->  ViT (Supervised)
Phase 2 (Multimodal):
  3. EEG + ECG (512 x 16) : DINO (SSL ViT)  ->  ViT (Supervised)

Final Step:
  Complete comparison table with Accuracy, Balanced Accuracy (95% CI),
  F1-score (macro & binary), Sensitivity (TPR), Specificity (TNR),
  Precision, ROC-AUC, and MCC under strict 5-fold subject-disjoint CV.

Checkpoints & metrics are saved per fold inside dino_vit_out/ (fully resumable).
"""
import argparse
import copy
import json
import math
import os
import pickle
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt, filtfilt, iirnotch, detrend, resample_poly
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_curve,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ Config
SEED        = 0
EEG_FS      = 128.0
ECG_FS      = 256.0
TARGET_FS   = 128.0
WIN_S       = 4.0
STEP_S      = 2.0
L_WIN       = int(WIN_S * TARGET_FS)   # 512 samples
S_WIN       = int(STEP_S * TARGET_FS)  # 256 samples
MAINS_HZ    = 50.0
BP_LO, BP_HI = 0.5, 45.0
ECG_LO, ECG_HI = 0.5, 40.0
REJECT_MAD  = 4.0

D_MODEL     = 128
N_HEADS     = 4
N_LAYERS    = 4
PATCH       = 16                       # 512 / 16 = 32 tokens
MLP_RATIO   = 2.0
DROP_SSL    = 0.10
DROP_SUP    = 0.20

# DINO SSL hyperparameters
DINO_K      = 256
DINO_BOTT   = 64
DINO_HID    = 256
DINO_EPOCHS = 20
DINO_BATCH  = 256
DINO_LR     = 1e-3
DINO_WD     = 0.04
G_FRAC      = 0.75                     # 384 samples (24 tokens)
L_FRAC      = 0.375                    # 192 samples (12 tokens)
N_LOCAL     = 2
P_NEIGH     = 0.5
NEIGH_MAX   = 6
T_STUDENT   = 0.1
T_TEACH     = (0.04, 0.07)
T_WARM      = 0.3
EMA         = (0.996, 1.0)
CLIP_NORM   = 3.0

# Supervised ViT hyperparameters
VIT_EPOCHS  = 15
VIT_BATCH   = 256
VIT_LR      = 8e-4
VIT_WD      = 0.05
LABEL_SM    = 0.05

N_FOLDS     = 5
N_BOOT      = 1000
PROBE_CS    = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
TASKS       = ("Valence", "Arousal")

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
# If running from scratch/, resolve workspace root explicitly
if not (ROOT / "DREAMER.mat").exists():
    ROOT = Path(r"c:\Users\vaishnavi bhandary\Desktop\New project")
OUT = ROOT / "dino_vit_out"
CKPT = OUT / "ckpts"
FIG = OUT / "figures"
for _p in (OUT, CKPT, FIG):
    _p.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ Preprocessing
def _sos_bp(lo, hi, fs, order=4):
    return butter(order, [lo / (fs / 2), min(hi / (fs / 2), 0.99)], btype="band", output="sos")


SOS_EEG = _sos_bp(BP_LO, BP_HI, EEG_FS)
B_NOTCH, A_NOTCH = iirnotch(MAINS_HZ / (EEG_FS / 2), 30)
SOS_ECG = _sos_bp(ECG_LO, ECG_HI, ECG_FS, order=3)


def prep_eeg(x):
    x = detrend(np.asarray(x, float), axis=-1, type="linear")
    x = sosfiltfilt(SOS_EEG, x, axis=-1)
    x = filtfilt(B_NOTCH, A_NOTCH, x, axis=-1)
    return x - x.mean(0, keepdims=True)  # CAR


def prep_ecg_to_128(x):
    x = np.asarray(x, float)
    x = sosfiltfilt(SOS_ECG, x - x.mean(1, keepdims=True), axis=-1)
    # Anti-aliased downsample 256 Hz -> 128 Hz (factor 1/2)
    return resample_poly(x, up=1, down=2, axis=-1)


def orient(x, n):
    x = np.asarray(x, float)
    return x if x.shape[0] == n else x.T


def sliding(x, L, S):
    return np.lib.stride_tricks.sliding_window_view(x, L, axis=-1)[:, ::S, :]


def keep_mask(amp):
    med = np.median(amp)
    mad = np.median(np.abs(amp - med)) * 1.4826 + 1e-9
    k = amp <= med + REJECT_MAD * mad
    if k.sum() < 3:
        k[np.argsort(amp)[:min(3, len(amp))]] = True
    return k


def _process_trial(eeg_s, ecg_s, eeg_b, ecg_b):
    xb = prep_eeg(eeg_b)
    se = 1.4826 * np.median(np.abs(xb - np.median(xb, 1, keepdims=True)), 1) + 1e-6
    cb = prep_ecg_to_128(ecg_b)
    sc = cb.std(1) + 1e-6
    out = []
    for e, c in ((eeg_s, ecg_s), (eeg_b, ecg_b)):  # 0=stim, 1=base
        xe = np.clip(prep_eeg(e) / se[:, None], -10.0, 10.0)
        xc = np.clip(prep_ecg_to_128(c) / sc[:, None], -10.0, 10.0)
        T = min(xe.shape[-1], xc.shape[-1])
        x16 = np.concatenate([xe[:, :T], xc[:, :T]], axis=0)  # (16, T) @ 128 Hz
        w16 = sliding(x16, L_WIN, S_WIN).transpose(1, 0, 2)   # (nw, 16, 512)
        amp = np.ptp(w16[:, :14, :], axis=-1).max(axis=1)     # artifact reject on EEG
        k = keep_mask(amp)
        out.append(w16[k].astype(np.float16))
    return out


def load_or_build_data():
    cache = OUT / "windows_16ch_512.npz"
    if cache.exists():
        z = np.load(cache)
        print(f"Loaded cached 16-ch windows: {z['X'].shape} (EEG 14 + ECG 2 @ 128 Hz, 512 samples)")
        return (z["X"], z["W_TR"], z["W_BASE"], z["W_SID"], z["W_REC"],
                z["REC_LO"], z["REC_HI"], z["sid"], z["tid"], z["val"], z["aro"])

    t0 = time.time()
    mat_path = ROOT / "DREAMER.mat"
    assert mat_path.exists(), f"DREAMER.mat not found at {mat_path}"
    print(f"Loading raw {mat_path} ...")
    D = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)["DREAMER"].Data
    R = {k: [] for k in ("eeg_s", "ecg_s", "eeg_b", "ecg_b", "sid", "tid", "val", "aro")}
    for s in range(len(D)):
        v = np.asarray(D[s].ScoreValence, float).ravel()
        a = np.asarray(D[s].ScoreArousal, float).ravel()
        for t in range(len(a)):
            R["eeg_s"].append(orient(D[s].EEG.stimuli[t], 14))
            R["eeg_b"].append(orient(D[s].EEG.baseline[t], 14))
            R["ecg_s"].append(orient(D[s].ECG.stimuli[t], 2))
            R["ecg_b"].append(orient(D[s].ECG.baseline[t], 2))
            R["sid"].append(s); R["tid"].append(t); R["val"].append(v[t]); R["aro"].append(a[t])

    N = len(R["sid"])
    sid = np.asarray(R["sid"], int)
    tid = np.asarray(R["tid"], int)
    val = np.asarray(R["val"], float)
    aro = np.asarray(R["aro"], float)

    print(f"Extracting & resampling aligned 4 s (512 x 16) windows for {N} trials ...")
    res = Parallel(n_jobs=-1)(
        delayed(_process_trial)(R["eeg_s"][i], R["ecg_s"][i], R["eeg_b"][i], R["ecg_b"][i])
        for i in range(N)
    )
    Xs, W_TR, W_BASE = [], [], []
    for i, pair in enumerate(res):
        for b, w in enumerate(pair):
            Xs.append(w)
            W_TR.append(np.full(len(w), i, dtype=np.int32))
            W_BASE.append(np.full(len(w), b, dtype=np.int8))
    X = np.concatenate(Xs, axis=0)         # (M, 16, 512) fp16
    W_TR = np.concatenate(W_TR)
    W_BASE = np.concatenate(W_BASE)
    W_SID = sid[W_TR]
    W_REC = W_TR * 2 + W_BASE
    _, first, cnt = np.unique(W_REC, return_index=True, return_counts=True)
    assert len(first) == 2 * N, "Every trial must have stimulus & baseline windows"
    REC_LO = np.repeat(first, cnt).astype(np.int32)
    REC_HI = (REC_LO + np.repeat(cnt, cnt)).astype(np.int32)

    np.savez(cache, X=X, W_TR=W_TR, W_BASE=W_BASE, W_SID=W_SID, W_REC=W_REC,
             REC_LO=REC_LO, REC_HI=REC_HI, sid=sid, tid=tid, val=val, aro=aro)
    print(f"Built {X.shape} (stim={int((W_BASE==0).sum())}, base={int((W_BASE==1).sum())}, "
          f"{X.nbytes/1e9:.2f} GB fp16) in {time.time()-t0:.1f}s -> saved {cache.name}")
    return X, W_TR, W_BASE, W_SID, W_REC, REC_LO, REC_HI, sid, tid, val, aro


def subj_norm(A, g):
    An = A.copy()
    for s in np.unique(g):
        m = g == s
        An[m] = (A[m] - A[m].mean(0)) / (A[m].std(0) + 1e-8)
    return np.nan_to_num(An)


def extreme_split(score, sid, q=1 / 3):
    z = np.zeros(len(score))
    for s in np.unique(sid):
        m = sid == s
        z[m] = (score[m] - score[m].mean()) / (score[m].std() + 1e-8)
    lo, hi = np.quantile(z, [q, 1 - q])
    keep = (z <= lo) | (z >= hi)
    return keep, (z[keep] >= hi).astype(int)


# ------------------------------------------------------------------ Transformer Backbone (ViT)
class SignalViT(nn.Module):
    """Genuine 1D Patch-Token Vision Transformer for (B, C, T) signals.
    T=512, patch=16 -> 32 tokens (+ CLS). Supports dynamic length crops via pos-embed interp.
    """
    def __init__(self, in_ch, d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 patch=PATCH, max_len=L_WIN, mlp_ratio=MLP_RATIO, drop=0.1):
        super().__init__()
        self.patch = patch
        self.n_patches = max_len // patch
        self.proj = nn.Conv1d(in_ch, d_model, kernel_size=patch, stride=patch, bias=True)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, 1 + self.n_patches, d_model) * 0.02)
        self.pos_drop = nn.Dropout(drop)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=int(d_model * mlp_ratio),
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _interp_pos(self, n):
        if n == self.n_patches:
            return self.pos
        cls_p = self.pos[:, :1, :]
        pt_p = self.pos[:, 1:, :].transpose(1, 2)  # (1, D, N)
        pt_p = F.interpolate(pt_p, size=n, mode="linear", align_corners=False).transpose(1, 2)
        return torch.cat([cls_p, pt_p], dim=1)

    def forward(self, x):
        # x: (B, C, T)
        t = self.proj(x).transpose(1, 2)  # (B, n_tok, D)
        B, n, _ = t.shape
        cls = self.cls.expand(B, -1, -1)
        h = self.pos_drop(torch.cat([cls, t], dim=1) + self._interp_pos(n))
        h = self.blocks(h)
        h = self.norm(h)
        return h[:, 0]  # CLS embedding (B, D)


class DINOHeadModel(nn.Module):
    def __init__(self, in_ch, d_model=D_MODEL, hid=DINO_HID, bott=DINO_BOTT, k=DINO_K, drop=DROP_SSL):
        super().__init__()
        self.enc = SignalViT(in_ch=in_ch, d_model=d_model, drop=drop)
        self.head = nn.Sequential(
            nn.Linear(d_model, hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU(),
            nn.Linear(hid, bott),
        )
        self.proto = nn.Parameter(torch.randn(k, bott) * 0.02)

    def forward(self, x):
        z = F.normalize(self.head(self.enc(x)), dim=-1)
        return z @ F.normalize(self.proto, dim=-1).T


class SupervisedViT(nn.Module):
    def __init__(self, in_ch, d_model=D_MODEL, drop=DROP_SUP, n_classes=2):
        super().__init__()
        self.enc = SignalViT(in_ch=in_ch, d_model=d_model, drop=drop)
        self.cls_head = nn.Sequential(nn.Dropout(drop), nn.Linear(d_model, n_classes))

    def forward(self, x):
        return self.cls_head(self.enc(x))


# ------------------------------------------------------------------ Augmentations
def take_crop(x, u, frac):
    T = x.shape[-1]
    L = int(round(frac * T))
    L = (L // PATCH) * PATCH
    st = (u * (T - L)).long()
    idx = st[:, None] + torch.arange(L, device=x.device)[None]
    return torch.gather(x, 2, idx[:, None, :].expand(-1, x.shape[1], -1))


def augment_sig(x, mod_name):
    B, C, T = x.shape
    d = x.device
    x = x * torch.empty(B, 1, 1, device=d).uniform_(0.8, 1.25)
    x = x + torch.randn_like(x) * torch.empty(B, 1, 1, device=d).uniform_(0.0, 0.15)
    if mod_name in ("eeg", "both"):
        # Channel dropout on EEG channels only (first 14)
        n_eeg = 14 if mod_name == "both" else C
        mask = torch.ones(B, C, 1, device=d)
        mask[:, :n_eeg, :] = (torch.rand(B, n_eeg, 1, device=d) > 0.15).float()
        x = x * mask
    ar = torch.arange(T, device=d)[None]
    L = max(1, int(0.1 * T))
    st = torch.randint(0, max(1, T - L), (B, 1), device=d)
    tmask = ((ar >= st) & (ar < st + L) & (torch.rand(B, 1, device=d) < 0.5))[:, None, :]
    x = x.masked_fill(tmask, 0.0)
    if mod_name in ("ecg", "both"):
        # Gentle baseline wander on ECG channels
        f = torch.empty(B, 1, 1, device=d).uniform_(0.5, 3.0)
        ph = torch.rand(B, 1, 1, device=d) * 6.283185
        wander = torch.empty(B, 1, 1, device=d).uniform_(0.0, 0.25) * torch.sin(6.283185 * f * (ar / T)[:, None, :] + ph)
        if mod_name == "both":
            x = x.clone()
            x[:, 14:, :] = x[:, 14:, :] + wander
        else:
            x = x + wander
    return x


def neighbour_idx(ia, LO_t, HI_t):
    d = torch.randint(1, NEIGH_MAX + 1, ia.shape, device=ia.device) * (torch.randint(0, 2, ia.shape, device=ia.device) * 2 - 1)
    j = torch.minimum(torch.maximum(ia + d, LO_t[ia]), HI_t[ia] - 1)
    return torch.where(torch.rand(ia.shape, device=ia.device) < P_NEIGH, j, ia)


def dino_ce(tp, sl, ts):
    return -(tp * F.log_softmax(sl.float() / ts, dim=-1)).sum(dim=-1).mean()


# ------------------------------------------------------------------ Training: DINO (SSL ViT)
def train_dino_fold(X_t, LO_t, HI_t, train_w, mod_name, in_ch, fold, seed=SEED):
    ck = CKPT / f"dino_{mod_name}_f{fold}.pt"
    lgf = CKPT / f"dino_{mod_name}_f{fold}_log.npy"
    if ck.exists():
        tea = DINOHeadModel(in_ch=in_ch).to(DEVICE)
        tea.load_state_dict(torch.load(ck, map_location=DEVICE, weights_only=True))
        tea.eval()
        print(f"    [DINO {mod_name} f{fold}] loaded checkpoint")
        return tea, (np.load(lgf) if lgf.exists() else None)

    set_seed(seed + 100 * fold)
    stu = DINOHeadModel(in_ch=in_ch).to(DEVICE)
    tea = copy.deepcopy(stu).eval()
    for p in tea.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(stu.parameters(), lr=DINO_LR, weight_decay=DINO_WD)
    amp = (DEVICE == "cuda")
    scaler = torch.amp.GradScaler(enabled=amp)
    center = torch.zeros(1, DINO_K, device=DEVICE)

    idx_all = torch.as_tensor(train_w, dtype=torch.long, device=DEVICE)
    spe = max(1, len(idx_all) // DINO_BATCH)
    total = DINO_EPOCHS * spe
    step = 0
    log = []
    t0 = time.time()

    for ep in range(DINO_EPOCHS):
        perm = idx_all[torch.randperm(len(idx_all), device=DEVICE)]
        agg = np.zeros(3)
        stu.train()
        for b in range(spe):
            fr = step / total
            lr = DINO_LR * (fr / 0.1 if fr < 0.1 else 0.5 * (1.0 + math.cos(math.pi * (fr - 0.1) / 0.9)))
            for pg in opt.param_groups:
                pg["lr"] = max(lr, 1e-6)
            tt = T_TEACH[0] + (T_TEACH[1] - T_TEACH[0]) * min(1.0, fr / T_WARM)
            mom = EMA[1] - (EMA[1] - EMA[0]) * 0.5 * (1.0 + math.cos(math.pi * fr))

            ia = perm[b * DINO_BATCH:(b + 1) * DINO_BATCH]
            ib = neighbour_idx(ia, LO_t, HI_t)
            specs = [(ia, G_FRAC), (ib, G_FRAC)] + [((ia if k % 2 == 0 else ib), L_FRAC) for k in range(N_LOCAL)]
            views = []
            for src, frac in specs:
                u = torch.rand(len(src), device=DEVICE)
                views.append(augment_sig(take_crop(X_t[src].float(), u, frac), mod_name))

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                with torch.no_grad():
                    tl = tea(torch.cat(views[:2], dim=0)).float()
                    tp = F.softmax((tl - center) / tt, dim=-1).chunk(2)
                sl = [*stu(torch.cat(views[:2], dim=0)).chunk(2),
                      *stu(torch.cat(views[2:], dim=0)).chunk(N_LOCAL)]
                loss = 0.0
                n_terms = 0
                for i in range(2):
                    for j in range(len(sl)):
                        if j != i:
                            loss = loss + dino_ce(tp[i], sl[j], T_STUDENT)
                            n_terms += 1
                loss = loss / n_terms

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(stu.parameters(), CLIP_NORM)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                for ps, pt in zip(stu.parameters(), tea.parameters()):
                    pt.mul_(mom).add_(ps.detach(), alpha=1.0 - mom)
                center = 0.9 * center + 0.1 * tl.mean(0, keepdim=True)
                pm = tp[0]
                h_marg = -(pm.mean(0) * (pm.mean(0) + 1e-9).log()).sum().item()
                h_samp = -(pm * (pm + 1e-9).log()).sum(-1).mean().item()
            agg += [loss.item(), h_marg, h_samp]
            step += 1

        agg /= spe
        log.append(agg)
        if ep in (0, 4, 9, 14, DINO_EPOCHS - 1):
            print(f"    [DINO {mod_name:4s} f{fold}] ep {ep+1:2d}/{DINO_EPOCHS} "
                  f"loss={agg[0]:.3f} H(m)={agg[1]:.2f}/{math.log(DINO_K):.2f} H(s)={agg[2]:.2f} | {time.time()-t0:.0f}s",
                  flush=True)

    torch.save(tea.state_dict(), ck)
    np.save(lgf, np.array(log))
    return tea, np.array(log)


@torch.no_grad()
def extract_trial_emb(model, X_t, W_REC, sid):
    model.eval()
    outs = []
    for s in range(0, len(X_t), 1024):
        xb = X_t[s:s + 1024].float()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            outs.append(model.enc(xb).float().cpu())
    Ew = torch.cat(outs, dim=0).numpy()
    M = pd.DataFrame(Ew).groupby(W_REC).mean().values  # (2*N, D)
    return subj_norm(M[0::2] - M[1::2], sid)


def fit_linear_probe(Xtr, ytr, gtr, Xte):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    try:
        cv = list(GroupKFold(min(4, len(np.unique(gtr)))).split(A, ytr, gtr))
        clf = LogisticRegressionCV(
            Cs=PROBE_CS, cv=cv, scoring="balanced_accuracy",
            class_weight="balanced", max_iter=3000,
        ).fit(A, ytr)
    except Exception:
        clf = LogisticRegression(C=0.03, class_weight="balanced", max_iter=3000).fit(A, ytr)
    return clf.decision_function(B)


# ------------------------------------------------------------------ Training: Supervised ViT
def train_vit_fold(X_t, W_BASE, W_TR, W_SID, keep, y_kept, sid, te_subj, mod_name, task_name, in_ch, fold, seed=SEED):
    tag = f"vit_{mod_name}_{task_name.lower()}_f{fold}"
    ck = CKPT / f"{tag}.pt"
    lgf = CKPT / f"{tag}_log.npy"
    predf = CKPT / f"{tag}_scores.npz"
    if predf.exists():
        z = np.load(predf)
        print(f"    [ViT {mod_name:4s} {task_name:7s} f{fold}] loaded cached scores")
        return z["te_idx"], z["scores"], (np.load(lgf) if lgf.exists() else None)

    ki = np.where(keep)[0]
    N = len(sid)
    ylab = np.full(N, -1, dtype=np.int64)
    ylab[ki] = y_kept

    # Stimulus windows only for supervised classification
    w_lab = ylab[W_TR]
    tr_mask = (W_BASE == 0) & (w_lab >= 0) & (~np.isin(W_SID, te_subj))
    te_mask = (W_BASE == 0) & (w_lab >= 0) & (np.isin(W_SID, te_subj))
    tr_idx = np.where(tr_mask)[0]
    te_idx = np.where(te_mask)[0]

    tr_t = torch.as_tensor(tr_idx, dtype=torch.long, device=DEVICE)
    y_tr_all = torch.as_tensor(w_lab[tr_idx], dtype=torch.long, device=DEVICE)
    # Class-balanced weights
    cnts = np.bincount(w_lab[tr_idx], minlength=2).astype(float)
    w_cls = torch.tensor(cnts.sum() / (2.0 * np.maximum(cnts, 1.0)), dtype=torch.float32, device=DEVICE)

    set_seed(seed + 1000 + 100 * fold + (0 if task_name == "Valence" else 50))
    net = SupervisedViT(in_ch=in_ch).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=VIT_LR, weight_decay=VIT_WD)
    amp = (DEVICE == "cuda")
    scaler = torch.amp.GradScaler(enabled=amp)
    crit = nn.CrossEntropyLoss(weight=w_cls, label_smoothing=LABEL_SM)

    spe = max(1, len(tr_t) // VIT_BATCH)
    total = VIT_EPOCHS * spe
    step = 0
    log = []
    t0 = time.time()

    for ep in range(VIT_EPOCHS):
        perm = torch.randperm(len(tr_t), device=DEVICE)
        net.train()
        agg_loss, agg_acc, n_seen = 0.0, 0.0, 0
        for b in range(spe):
            fr = step / total
            lr = VIT_LR * (fr / 0.1 if fr < 0.1 else 0.5 * (1.0 + math.cos(math.pi * (fr - 0.1) / 0.9)))
            for pg in opt.param_groups:
                pg["lr"] = max(lr, 1e-6)
            sel = perm[b * VIT_BATCH:(b + 1) * VIT_BATCH]
            wi = tr_t[sel]
            yb = y_tr_all[sel]
            xb = augment_sig(X_t[wi].float(), mod_name)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = net(xb)
                loss = crit(logits, yb)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), CLIP_NORM)
            scaler.step(opt)
            scaler.update()

            agg_loss += loss.item() * len(yb)
            agg_acc += (logits.argmax(dim=-1) == yb).float().sum().item()
            n_seen += len(yb)
            step += 1

        # Quick val loss on held-out windows ONLY for logging (no early stopping / tuning!)
        net.eval()
        with torch.no_grad():
            vl_sum, v_acc, v_n = 0.0, 0.0, 0
            te_t_all = torch.as_tensor(te_idx, dtype=torch.long, device=DEVICE)
            y_te_all = torch.as_tensor(w_lab[te_idx], dtype=torch.long, device=DEVICE)
            for s in range(0, len(te_t_all), 512):
                xb = X_t[te_t_all[s:s + 512]].float()
                yb = y_te_all[s:s + 512]
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    lg = net(xb)
                    vl_sum += F.cross_entropy(lg, yb, reduction="sum").item()
                v_acc += (lg.argmax(dim=-1) == yb).float().sum().item()
                v_n += len(yb)
        log.append([agg_loss / n_seen, agg_acc / n_seen, vl_sum / v_n, v_acc / v_n])
        if ep in (0, 4, 9, VIT_EPOCHS - 1):
            print(f"    [ViT  {mod_name:4s} {task_name:7s} f{fold}] ep {ep+1:2d}/{VIT_EPOCHS} "
                  f"tr_loss={log[-1][0]:.3f} tr_acc={log[-1][1]:.3f} | te_win_acc={log[-1][3]:.3f} | {time.time()-t0:.0f}s",
                  flush=True)

    # Trial-level score: mean(logit_1 - logit_0) across all stimulus windows of each held-out trial
    net.eval()
    win_scores = []
    with torch.no_grad():
        for s in range(0, len(te_idx), 512):
            wi = torch.as_tensor(te_idx[s:s + 512], dtype=torch.long, device=DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                lg = net(X_t[wi].float()).float()
            win_scores.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    win_scores = np.concatenate(win_scores)
    te_trial_ids = np.where(keep & np.isin(sid, te_subj))[0]
    ser = pd.Series(win_scores).groupby(W_TR[te_idx]).mean().reindex(te_trial_ids).values
    kept_pos = np.searchsorted(ki, te_trial_ids)

    torch.save(net.state_dict(), ck)
    np.save(lgf, np.array(log))
    np.savez(predf, te_idx=kept_pos, scores=ser)
    return kept_pos, ser, np.array(log)


# ------------------------------------------------------------------ Metrics & Plots
def boot_ci_balacc(y, pred, g, B=N_BOOT, seed=SEED):
    r = np.random.default_rng(seed)
    idx_by = {s: np.where(g == s)[0] for s in np.unique(g)}
    subs = list(idx_by)
    vals = []
    for _ in range(B):
        idx = np.concatenate([idx_by[s] for s in r.choice(subs, len(subs))])
        vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


def compute_metrics(phase, modality, shape_str, model_name, task, y, scores, g):
    pred = (scores > 0.0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0   # Sensitivity = Recall = TPR
    spec = tn / (tn + fp) if (tn + fp) else 0.0   # Specificity = TNR
    lo, hi = boot_ci_balacc(y, pred, g)
    return dict(
        phase=phase,
        modality=modality,
        input_shape=shape_str,
        model=model_name,
        task=task,
        n_trials=int(len(y)),
        accuracy=round(float(accuracy_score(y, pred)), 4),
        balanced_acc=round(float(balanced_accuracy_score(y, pred)), 4),
        ci_lo=round(float(lo), 4),
        ci_hi=round(float(hi), 4),
        f1_macro=round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        f1_binary=round(float(f1_score(y, pred, zero_division=0)), 4),
        sensitivity=round(float(sens), 4),
        specificity=round(float(spec), 4),
        precision=round(float(precision_score(y, pred, zero_division=0)), 4),
        roc_auc=round(float(roc_auc_score(y, scores)), 4),
        mcc=round(float(matthews_corrcoef(y, pred)), 4),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def make_figures(df, all_scores, task_y, dino_logs, vit_logs):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
    C_DINO = "#D55E00"
    C_VIT  = "#0072B2"

    # Fig 1: Professor's Comparison (Accuracy, F1, Sensitivity, Specificity) for Valence & Arousal
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_macro", "F1-Score (Macro)"),
        ("sensitivity", "Sensitivity (TPR)"),
        ("specificity", "Specificity (TNR)"),
    ]
    mod_order = ["EEG", "ECG", "EEG+ECG"]
    mod_labels = ["Phase 1:\nEEG (512×14)", "Phase 1:\nECG (512×2)", "Phase 2:\nEEG+ECG (512×16)"]

    for task in TASKS:
        sub = df[df.task == task]
        fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4), sharey=True)
        x = np.arange(len(mod_order))
        w = 0.36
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
            ax.set_xticks(x)
            ax.set_xticklabels(mod_labels, fontsize=8.3)
            ax.set_ylim(0.30, 0.80)
            ax.set_title(title, fontweight="bold")
            ax.grid(axis="y", color="#E2E6EA", zorder=0)
        axes[0].set_ylabel("Score")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=2, frameon=True, edgecolor="#CCCCCC",
                   bbox_to_anchor=(0.98, 1.02))
        fig.suptitle(f"Phase 1 & 2 Comparison ({task}, Extreme Tertiles) — DINO vs ViT (5-Fold Subject-Disjoint)",
                     fontsize=13, fontweight="bold", y=1.08)
        fig.tight_layout()
        fig.savefig(FIG / f"dv_fig_comparison_{task.lower()}.png")
        plt.close(fig)

    # Fig 2: Confusion matrices grid (2 rows DINO/ViT x 3 cols EEG/ECG/EEG+ECG) per task
    for task in TASKS:
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
        y = task_y[task]
        for r_i, mod_type in enumerate(("DINO", "ViT")):
            for c_i, mod in enumerate(mod_order):
                ax = axes[r_i, c_i]
                sc = all_scores[(mod, mod_type, task)]
                pred = (sc > 0.0).astype(int)
                cm = confusion_matrix(y, pred, labels=[0, 1])
                cmn = cm / cm.sum(axis=1, keepdims=True)
                ann = np.array([[f"{cm[i,j]}\n{cmn[i,j]:.0%}" for j in range(2)] for i in range(2)])
                sns.heatmap(cmn, annot=ann, fmt="", cmap="Blues" if mod_type == "ViT" else "Oranges",
                            vmin=0, vmax=1, cbar=False, xticklabels=["Low", "High"], yticklabels=["Low", "High"],
                            ax=ax, linewidths=0.8)
                ba = balanced_accuracy_score(y, pred)
                ax.set_title(f"{mod} — {mod_type}\nAcc={accuracy_score(y,pred):.3f} | BalAcc={ba:.3f}", fontsize=9.8, fontweight="bold")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True" if c_i == 0 else "")
        fig.suptitle(f"Confusion Matrices — {task} (Extreme Tertiles, Subject-Disjoint)", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(FIG / f"dv_fig_confusion_{task.lower()}.png")
        plt.close(fig)

    # Fig 3: ROC curves (Valence & Arousal side by side)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    styles = [
        ("EEG",     "DINO",    "#D55E00", "-"),
        ("EEG",     "ViT",     "#0072B2", "-"),
        ("ECG",     "DINO",    "#E69F00", "--"),
        ("ECG",     "ViT",     "#56B4E9", "--"),
        ("EEG+ECG", "DINO",    "#8B0000", "-."),
        ("EEG+ECG", "ViT",     "#009E73", "-."),
    ]
    for ax, task in zip(axes, TASKS):
        y = task_y[task]
        for mod, mt, col, ls in styles:
            sc = all_scores[(mod, mt, task)]
            fpr, tpr, _ = roc_curve(y, sc)
            auc = roc_auc_score(y, sc)
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.9, label=f"{mod} {mt} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1.1, label="Chance (0.500)")
        ax.set_title(f"ROC Curves — {task} (Extreme Tertiles)", fontweight="bold")
        ax.set_xlabel("False Positive Rate (1 − Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.legend(fontsize=8.0, loc="lower right", frameon=True, edgecolor="#CCCCCC")
        ax.grid(True, color="#E2E6EA")
    fig.suptitle("Phase 1 & 2 ROC Curves — DINO vs ViT Across All Modalities", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "dv_fig_roc.png")
    plt.close(fig)

    # Fig 4: Training curves (DINO loss & entropy + ViT loss/acc)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    cols_mod = {"eeg": "#0072B2", "ecg": "#E69F00", "both": "#009E73"}
    lbl_mod = {"eeg": "EEG (512×14)", "ecg": "ECG (512×2)", "both": "EEG+ECG (512×16)"}
    for mn in ("eeg", "ecg", "both"):
        lg = np.stack(dino_logs[mn], axis=0)
        ep = np.arange(1, lg.shape[1] + 1)
        axes[0].plot(ep, lg[:, :, 0].mean(0), color=cols_mod[mn], lw=2.0, label=lbl_mod[mn])
        axes[0].fill_between(ep, lg[:, :, 0].min(0), lg[:, :, 0].max(0), color=cols_mod[mn], alpha=0.14)
        axes[1].plot(ep, lg[:, :, 1].mean(0), color=cols_mod[mn], lw=2.0, label=f"{lbl_mod[mn]} H(m)")
        axes[1].plot(ep, lg[:, :, 2].mean(0), color=cols_mod[mn], lw=1.3, ls="--", alpha=0.8)
    axes[0].set(title="DINO Loss (5-fold mean ± min/max)", xlabel="Epoch", ylabel="Loss")
    axes[0].grid(True, color="#E2E6EA"); axes[0].legend(fontsize=8.2)
    axes[1].axhline(math.log(DINO_K), color="#333", ls=":", lw=1.1, label=f"log({DINO_K})={math.log(DINO_K):.2f}")
    axes[1].set(title="DINO Prototype Entropy (No Collapse)", xlabel="Epoch", ylabel="Entropy (nats)")
    axes[1].grid(True, color="#E2E6EA"); axes[1].legend(fontsize=7.8, loc="lower left")

    for mn in ("eeg", "ecg", "both"):
        lg = np.stack(vit_logs[(mn, "Valence")], axis=0)
        ep = np.arange(1, lg.shape[1] + 1)
        axes[2].plot(ep, lg[:, :, 0].mean(0), color=cols_mod[mn], lw=2.0, label=f"{lbl_mod[mn]} train")
        axes[2].plot(ep, lg[:, :, 2].mean(0), color=cols_mod[mn], lw=1.4, ls="--", alpha=0.85, label=f"{lbl_mod[mn]} test")
    axes[2].set(title="Supervised ViT Loss (Valence, 5-fold mean)", xlabel="Epoch", ylabel="Cross-Entropy Loss")
    axes[2].grid(True, color="#E2E6EA"); axes[2].legend(fontsize=7.4)
    fig.suptitle("Training Health — All 3 Modalities (DINO Pre-training & Supervised ViT)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "dv_fig_training_curves.png")
    plt.close(fig)
    print(f"Saved 6 report-ready PNG figures to {FIG}")


def main():
    global DINO_EPOCHS, VIT_EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="Run fast 10s VRAM & throughput benchmark only")
    ap.add_argument("--dino-epochs", type=int, default=DINO_EPOCHS)
    ap.add_argument("--vit-epochs", type=int, default=VIT_EPOCHS)
    args = ap.parse_args()

    DINO_EPOCHS = args.dino_epochs
    VIT_EPOCHS = args.vit_epochs

    print(f"=== DREAMER Phase 1 & 2 DINO -> ViT Transformer Pipeline ===")
    print(f"device={DEVICE} | torch={torch.__version__} | DINO_EP={DINO_EPOCHS} | VIT_EP={VIT_EPOCHS} | patch={PATCH} (32 tokens) | d_model={D_MODEL}, L={N_LAYERS}, H={N_HEADS}")

    X, W_TR, W_BASE, W_SID, W_REC, REC_LO, REC_HI, sid, tid, val, aro = load_or_build_data()
    SUBJ = np.unique(sid)
    folds = np.array_split(np.random.default_rng(SEED).permutation(SUBJ), N_FOLDS)

    # Upload unified (M, 16, 512) fp16 tensor once (slices directly give 14, 2, 16 channels!)
    X16_t = torch.as_tensor(X, device=DEVICE)
    LO_t = torch.as_tensor(REC_LO, dtype=torch.long, device=DEVICE)
    HI_t = torch.as_tensor(REC_HI, dtype=torch.long, device=DEVICE)
    print(f"GPU tensor X16_t: {tuple(X16_t.shape)} fp16 | alloc={torch.cuda.memory_allocated()/1e9:.2f} GB" if DEVICE == "cuda" else "CPU mode")

    if args.bench:
        # 5-batch benchmark for DINO(16ch) and ViT(16ch)
        for nm, fn in [("DINO-ViT (16ch)", DINOHeadModel), ("Sup-ViT  (16ch)", SupervisedViT)]:
            torch.cuda.reset_peak_memory_stats()
            m = fn(in_ch=16).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler(enabled=True)
            t0 = None
            for step in range(8):
                if step == 3:
                    torch.cuda.synchronize(); t0 = time.time()
                ia = torch.randint(0, len(X16_t), (256,), device=DEVICE)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                    if "DINO" in nm:
                        v0 = take_crop(X16_t[ia].float(), torch.rand(256, device=DEVICE), G_FRAC)
                        v1 = take_crop(X16_t[ia].float(), torch.rand(256, device=DEVICE), G_FRAC)
                        l0 = take_crop(X16_t[ia].float(), torch.rand(256, device=DEVICE), L_FRAC)
                        l1 = take_crop(X16_t[ia].float(), torch.rand(256, device=DEVICE), L_FRAC)
                        sl = [*m(torch.cat([v0, v1])).chunk(2), *m(torch.cat([l0, l1])).chunk(2)]
                        loss = sum(F.cross_entropy(s, torch.zeros(256, dtype=torch.long, device=DEVICE)) for s in sl) / 4.0
                    else:
                        lg = m(X16_t[ia].float())
                        loss = F.cross_entropy(lg, torch.randint(0, 2, (256,), device=DEVICE))
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 5.0
            spe = int(len(X16_t) * 0.8) // 256
            print(f"[BENCH] {nm}: {dt*1000:.1f} ms/batch | peak_alloc={torch.cuda.max_memory_allocated()/1e9:.2f} GB | "
                  f"peak_res={torch.cuda.max_memory_reserved()/1e9:.2f} GB | ~{dt*spe:.1f}s/ep")
            del m, opt, scaler
            torch.cuda.empty_cache()
        return

    keep_v, y_v = extreme_split(val, sid)
    keep_a, y_a = extreme_split(aro, sid)
    task_spec = {
        "Valence": (keep_v, y_v),
        "Arousal": (keep_a, y_a),
    }
    for tn, (kp, yy) in task_spec.items():
        print(f"Task {tn:7s} (extreme tertiles): n={kp.sum()} | counts={np.bincount(yy).tolist()}")

    # EXACT PROFESSOR ORDER: Phase 1 (EEG DINO->ViT, ECG DINO->ViT) -> Phase 2 (EEG+ECG DINO->ViT)
    stages = [
        ("Phase 1", "EEG",     "eeg",  "(512, 14)", slice(0, 14),  14),
        ("Phase 1", "ECG",     "ecg",  "(512, 2)",  slice(14, 16), 2),
        ("Phase 2", "EEG+ECG", "both", "(512, 16)", slice(0, 16),  16),
    ]

    rows = []
    all_scores = {}
    dino_logs = {}
    vit_logs = {}
    t_start = time.time()

    for phase, mod_label, mod_key, shape_str, ch_slice, in_ch in stages:
        print(f"\n{'='*72}\n{phase} | Modality: {mod_label} {shape_str}  (Order: DINO first -> then ViT)\n{'='*72}", flush=True)
        Xm_t = X16_t[:, ch_slice, :]

        # --- Step A: DINO (SSL ViT) ---
        print(f"\n  [{mod_label}] Step 1/2: DINO Transformer (5-fold subject-disjoint, {DINO_EPOCHS} ep/fold)", flush=True)
        dino_sc = {t: np.zeros(len(y)) for t, (_, y) in task_spec.items()}
        dino_logs[mod_key] = []
        for k, te in enumerate(folds):
            tr_sub = SUBJ[~np.isin(SUBJ, te)]
            tr_w = np.where(np.isin(W_SID, tr_sub))[0]
            tea, lg = train_dino_fold(Xm_t, LO_t, HI_t, tr_w, mod_key, in_ch, k)
            if lg is not None:
                dino_logs[mod_key].append(lg)
            E_trial = extract_trial_emb(tea, Xm_t, W_REC, sid)
            del tea
            torch.cuda.empty_cache()
            for t, (kp, y) in task_spec.items():
                ki = np.where(kp)[0]
                g = sid[ki]
                ts = np.isin(g, te)
                dino_sc[t][ts] = fit_linear_probe(E_trial[ki][~ts], y[~ts], g[~ts], E_trial[ki][ts])
        for t, (kp, y) in task_spec.items():
            all_scores[(mod_label, "DINO", t)] = dino_sc[t]
            r = compute_metrics(phase, mod_label, shape_str, "DINO", t, y, dino_sc[t], sid[kp])
            rows.append(r)
            print(f"  => [{mod_label:7s} | DINO | {t:7s}] Acc={r['accuracy']:.4f} BalAcc={r['balanced_acc']:.4f} "
                  f"F1={r['f1_macro']:.4f} Sens={r['sensitivity']:.4f} Spec={r['specificity']:.4f} AUC={r['roc_auc']:.4f}", flush=True)

        # --- Step B: ViT (Supervised from scratch) ---
        print(f"\n  [{mod_label}] Step 2/2: ViT Transformer Supervised (5-fold subject-disjoint, {VIT_EPOCHS} ep/fold)", flush=True)
        for t, (kp, y) in task_spec.items():
            vit_sc = np.zeros(len(y))
            vit_logs[(mod_key, t)] = []
            for k, te in enumerate(folds):
                pos, ser, lg = train_vit_fold(Xm_t, W_BASE, W_TR, W_SID, kp, y, sid, te, mod_key, t, in_ch, k)
                vit_sc[pos] = ser
                if lg is not None:
                    vit_logs[(mod_key, t)].append(lg)
            all_scores[(mod_label, "ViT", t)] = vit_sc
            r = compute_metrics(phase, mod_label, shape_str, "ViT", t, y, vit_sc, sid[kp])
            rows.append(r)
            print(f"  => [{mod_label:7s} | ViT  | {t:7s}] Acc={r['accuracy']:.4f} BalAcc={r['balanced_acc']:.4f} "
                  f"F1={r['f1_macro']:.4f} Sens={r['sensitivity']:.4f} Spec={r['specificity']:.4f} AUC={r['roc_auc']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dino_vit_comparison_table.csv", index=False)

    # Save raw out-of-fold scores for full reproducibility
    np.savez(OUT / "dino_vit_oof_scores.npz",
             **{f"{m}__{mt}__{t}": v for (m, mt, t), v in all_scores.items()},
             y_Valence=y_v, y_Arousal=y_a, sid_Valence=sid[keep_v], sid_Arousal=sid[keep_a])

    # Generate all 6 publication-ready PNG figures
    make_figures(df, all_scores, {"Valence": y_v, "Arousal": y_a}, dino_logs, vit_logs)

    # Generate clean Markdown comparison report
    md = ["# Phase 1 & Phase 2 Results: DINO vs ViT Transformers on Raw DREAMER.mat\n"]
    md.append(f"- **Protocol:** Strictly 5-fold subject-disjoint CV (same splits as classical & RoboDINO-CNN runs), raw `DREAMER.mat` (23 subjects, 414 trials).")
    md.append(f"- **Backbone:** Genuine 1D Patch-Token Vision Transformer (`SignalViT`: patch=16 → 32 tokens, `d_model=128`, `4 layers`, `4 heads`).")
    md.append(f"- **Order Executed:** Phase 1 `EEG (512×14)` DINO→ViT, `ECG (512×2)` DINO→ViT; Phase 2 `EEG+ECG (512×16)` DINO→ViT.")
    md.append(f"- **Total Runtime:** {(time.time()-t_start)/60:.1f} min on `{DEVICE}`.\n")
    for t in TASKS:
        sub = df[df.task == t][["phase", "modality", "input_shape", "model", "accuracy", "balanced_acc", "ci_lo", "ci_hi", "f1_macro", "sensitivity", "specificity", "precision", "roc_auc", "mcc"]]
        md.append(f"\n## {t} (Extreme Tertiles, n={int(df[df.task==t].n_trials.iloc[0])})\n")
        md.append("| Phase | Modality | Input Shape | Model | Accuracy | BalAcc (95% CI) | F1 (Macro) | Sensitivity | Specificity | Precision | ROC-AUC | MCC |")
        md.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in sub.iterrows():
            md.append(f"| {r.phase} | {r.modality} | `{r.input_shape}` | **{r.model}** | {r.accuracy:.4f} | {r.balanced_acc:.4f} ({r.ci_lo:.3f}–{r.ci_hi:.3f}) | {r.f1_macro:.4f} | {r.sensitivity:.4f} | {r.specificity:.4f} | {r.precision:.4f} | {r.roc_auc:.4f} | {r.mcc:.4f} |")
    (OUT / "dino_vit_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print("FINAL COMPARISON TABLE (PROFESSOR'S FORMAT)")
    print("=" * 72)
    cols = ["phase", "modality", "input_shape", "model", "task", "accuracy", "balanced_acc", "f1_macro", "sensitivity", "specificity", "precision", "roc_auc", "mcc"]
    print(df[cols].to_string(index=False))
    print(f"\nSaved ALL outputs to {OUT} in {(time.time()-t_start)/60:.1f} min!")


if __name__ == "__main__":
    main()
