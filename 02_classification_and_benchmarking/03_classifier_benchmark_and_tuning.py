"""
Reproducible Classifier Benchmark, Hyperparameter Sensitivity Analysis, and
Design-Based Area-Adjusted Accuracy Assessment for Nampula Cropland Mapping.

Workflow design:
1. Strict three-way data partitioning:
   - Classical ML (RF, RBF-SVM, LightGBM): 5-fold stratified cross-validation
     on the training set for hyperparameter sensitivity evaluation; refit on the
     full training set; evaluated ONCE on the independent stratified test set.
   - Deep Learning (1D-CNN, Temporal Transformer): 80/20 stratified internal
     validation split within the training set for early stopping / checkpoint
     selection; evaluated ONCE on the independent stratified test set.
2. Evaluates Random Forest (balanced and unweighted), RBF-SVM, LightGBM, 1D-CNN,
   and Temporal Transformer on both:
   - Multi-sensor optical + SAR features (auto-detects open S1+S2 [204 bands]
     or full S1+S2+PS [313 bands] when PlanetScope features are provided)
   - AlphaEarth Foundations annual embeddings (AEF, 64 bands A00-A63)
3. Reports design-based area-adjusted metrics (Stehman, 2014; Olofsson et al., 2014)
   with analytical SE for OA/PA/UA and stratified bootstrap SE (B=1000) for Macro-F1.
"""

import argparse
import copy
import json
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, normalize
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, TensorDataset

warnings.filterwarnings("ignore")

LABEL_COL = "class_id"
STRATA_COL = "strtCls"
SEED = 42

CLASS_NAMES = [
    "Floodplain Cropland",
    "Rainfed Cropland",
    "Wetland",
    "Woodland",
    "Shrubland",
    "Bare land",
    "Urban",
    "Water",
]

# Mapped 10 m stratum pixel counts across Nampula Province (used as W_h weights)
RAW_PIXEL_COUNTS = [
    34208348,   # 0: Floodplain Cropland
    259636160,  # 1: Rainfed Cropland
    15573446,   # 2: Wetland
    94161748,   # 3: Woodland
    375887152,  # 4: Shrubland
    25966772,   # 5: Bare land
    5517462,    # 6: Urban
    3540684,    # 7: Water
]
STRATA_PIXEL_COUNTS = {i: count for i, count in enumerate(RAW_PIXEL_COUNTS)}

S1_TIMESTEPS = 12
S2_SEASONS = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================================
# 1. DESIGN-BASED STRATIFIED ACCURACY (STEHMAN, 2014; OLOFSSON ET AL., 2014)
# =========================================================================
def _compute_metrics_from_strata(strata, y_true, y_pred, w_h, unique_strata, q=8):
    oa = 0.0
    var_oa = 0.0
    p_mat = np.zeros((q, q), dtype=np.float64)

    for h in unique_strata:
        m = strata == h
        n_h = int(np.sum(m))
        if n_h <= 1:
            continue
        yt_h = y_true[m]
        yp_h = y_pred[m]
        p_h = np.mean(yt_h == yp_h)
        oa += w_h[h] * p_h
        var_oa += (w_h[h] ** 2) * (p_h * (1.0 - p_h)) / (n_h - 1.0)
        for i in range(q):
            pred_i = yp_h == i
            if not np.any(pred_i):
                continue
            for j in range(q):
                n_h_ij = np.sum(pred_i & (yt_h == j))
                if n_h_ij:
                    p_mat[i, j] += w_h[h] * (n_h_ij / n_h)

    pi_dot = p_mat.sum(axis=1)
    pdot_j = p_mat.sum(axis=0)
    diag = np.diag(p_mat)
    ua = np.where(pi_dot > 0, diag / pi_dot, 0.0)
    pa = np.where(pdot_j > 0, diag / pdot_j, 0.0)
    f1 = np.where((ua + pa) > 0, 2.0 * ua * pa / (ua + pa), 0.0)
    return oa, np.sqrt(var_oa), ua, pa, f1, np.mean(f1), p_mat


def aa_stratified_assessment(strata, y_true, y_pred, n_h=None, class_names=CLASS_NAMES, n_boot=1000):
    if n_h is None:
        n_h = STRATA_PIXEL_COUNTS
    strata = np.asarray(strata, dtype=int)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    q = len(class_names)

    unique_strata = np.unique(strata)
    total_n = sum(n_h[h] for h in unique_strata if h in n_h)
    w_h = {h: n_h[h] / total_n for h in unique_strata if h in n_h}

    oa, se_oa, ua, pa, f1, macro_f1, p_mat = _compute_metrics_from_strata(
        strata, y_true, y_pred, w_h, unique_strata, q=q
    )

    pi_dot = p_mat.sum(axis=1)
    pdot_j = p_mat.sum(axis=0)
    ua_se = np.zeros(q, dtype=np.float64)
    pa_se = np.zeros(q, dtype=np.float64)
    for k in range(q):
        if pi_dot[k] > 0:
            v = 0.0
            for h in unique_strata:
                m = strata == h
                nh = int(np.sum(m))
                if nh <= 1:
                    continue
                yu = ((y_pred[m] == k) & (y_true[m] == k)).astype(float)
                xu = (y_pred[m] == k).astype(float)
                du = yu - ua[k] * xu
                v += (w_h[h] ** 2) * np.var(du, ddof=1) / nh
            ua_se[k] = np.sqrt(v) / pi_dot[k]
        if pdot_j[k] > 0:
            v = 0.0
            for h in unique_strata:
                m = strata == h
                nh = int(np.sum(m))
                if nh <= 1:
                    continue
                yu = ((y_pred[m] == k) & (y_true[m] == k)).astype(float)
                xu = (y_true[m] == k).astype(float)
                du = yu - pa[k] * xu
                v += (w_h[h] ** 2) * np.var(du, ddof=1) / nh
            pa_se[k] = np.sqrt(v) / pdot_j[k]

    rng = np.random.default_rng(SEED)
    strata_indices = {h: np.where(strata == h)[0] for h in unique_strata}
    boot_f1 = np.zeros((n_boot, q), dtype=np.float64)
    boot_macro = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        b_p = np.zeros((q, q), dtype=np.float64)
        for h in unique_strata:
            idx = strata_indices[h]
            nh = len(idx)
            draw = idx[rng.integers(0, nh, size=nh)]
            yt_b = y_true[draw]
            yp_b = y_pred[draw]
            for i in range(q):
                pi_mask = yp_b == i
                if not np.any(pi_mask):
                    continue
                for j in range(q):
                    cnt = np.sum(pi_mask & (yt_b == j))
                    if cnt:
                        b_p[i, j] += w_h[h] * (cnt / nh)
        b_pi = b_p.sum(axis=1)
        b_pj = b_p.sum(axis=0)
        b_d = np.diag(b_p)
        b_ua = np.where(b_pi > 0, b_d / b_pi, 0.0)
        b_pa = np.where(b_pj > 0, b_d / b_pj, 0.0)
        b_f1 = np.where((b_ua + b_pa) > 0, 2.0 * b_ua * b_pa / (b_ua + b_pa), 0.0)
        boot_f1[b] = b_f1
        boot_macro[b] = np.mean(b_f1)

    f1_se = np.std(boot_f1, axis=0, ddof=1)
    macro_f1_se = float(np.std(boot_macro, ddof=1))

    per_class = [
        {
            "class_id": k,
            "class_name": cname,
            "pa_pct": round(pa[k] * 100.0, 2),
            "pa_se_pct": round(pa_se[k] * 100.0, 2),
            "ua_pct": round(ua[k] * 100.0, 2),
            "ua_se_pct": round(ua_se[k] * 100.0, 2),
            "f1_pct": round(f1[k] * 100.0, 2),
            "f1_se_pct": round(f1_se[k] * 100.0, 2),
        }
        for k, cname in enumerate(class_names)
    ]

    return {
        "oa_pct": round(oa * 100.0, 2),
        "oa_se_pct": round(se_oa * 100.0, 2),
        "macro_f1_pct": round(macro_f1 * 100.0, 2),
        "macro_f1_se_pct": round(macro_f1_se * 100.0, 2),
        "fp_f1_pct": round(f1[0] * 100.0, 2),
        "fp_f1_se_pct": round(f1_se[0] * 100.0, 2),
        "rf_f1_pct": round(f1[1] * 100.0, 2),
        "rf_f1_se_pct": round(f1_se[1] * 100.0, 2),
        "unadj_oa_pct": round(accuracy_score(y_true, y_pred) * 100.0, 2),
        "unadj_macro_f1_pct": round(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0, 2),
        "per_class": per_class,
    }


# =========================================================================
# 2. DATA LOADING & AUTOMATIC SENSOR GROUP DETECTION
# =========================================================================
def resolve_input_file(explicit_path: str | None, data_dir: Path, candidates: list[str]) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Specified file not found: {p}")
        return p
    for name in candidates:
        cand = data_dir / name
        if cand.exists():
            return cand
    raise FileNotFoundError(f"None of {candidates} found in {data_dir}")


def parse_ms_columns(columns):
    meta_cols = {
        LABEL_COL, STRATA_COL, "longitude", "latitude", "lon", "lat",
        "system:index", ".geo", "random_split",
    }
    feat_cols = [c for c in columns if c not in meta_cols]
    # Sorted alphabetically for exact tensor feature ordering parity with the manuscript benchmark
    s1_cols = sorted([c for c in feat_cols if c.startswith("s1_")])
    s2_cols = sorted([c for c in feat_cols if c.startswith("s2_")])
    ps1_cols = sorted([c for c in feat_cols if c.startswith("ps1_")])
    ps2_cols = sorted([c for c in feat_cols if c.startswith("ps2_")])
    ps3_cols = sorted([c for c in feat_cols if c.startswith("ps3_")])
    ps_ndvi_cols = sorted([c for c in feat_cols if c.startswith("ps_ndvi_")])

    has_ps = bool(ps1_cols and ps2_cols and ps3_cols)
    all_features = s1_cols + s2_cols + (ps1_cols + ps2_cols + ps3_cols + ps_ndvi_cols if has_ps else [])
    return {
        "s1": s1_cols,
        "s2": s2_cols,
        "ps_seasons": [ps1_cols, ps2_cols, ps3_cols] if has_ps else [],
        "ps_ndvi": ps_ndvi_cols if has_ps else [],
        "has_ps": has_ps,
        "dataset_label": "S1+S2+PS" if has_ps else "S1+S2",
        "total_tokens": 19 if has_ps else 15,
        "all_features": all_features,
    }


def load_ms_data(train_csv: Path, val_csv: Path):
    tr = pd.read_csv(train_csv)
    va = pd.read_csv(val_csv)
    groups = parse_ms_columns(tr.columns)
    feats = groups["all_features"]
    tr = tr[(tr[feats] != -9999).all(axis=1)].dropna(subset=feats + [LABEL_COL]).reset_index(drop=True)
    va = va[(va[feats] != -9999).all(axis=1)].dropna(subset=feats + [LABEL_COL, STRATA_COL]).reset_index(drop=True)

    le = LabelEncoder()
    y_tr = le.fit_transform(tr[LABEL_COL].astype(int).values)
    y_va = le.transform(va[LABEL_COL].astype(int).values)
    tr[LABEL_COL] = y_tr
    va[LABEL_COL] = y_va
    return tr, va, groups, feats, y_tr, y_va, va[STRATA_COL].astype(int).values


def load_aef_data(train_csv: Path, val_csv: Path):
    feats = [f"A{i:02d}" for i in range(64)]
    tr = pd.read_csv(train_csv).dropna(subset=feats + [LABEL_COL]).reset_index(drop=True)
    va = pd.read_csv(val_csv).dropna(subset=feats + [LABEL_COL, STRATA_COL]).reset_index(drop=True)
    tr = tr[(tr[feats] != -9999).all(axis=1)].reset_index(drop=True)
    va = va[(va[feats] != -9999).all(axis=1)].reset_index(drop=True)

    le = LabelEncoder()
    y_tr = le.fit_transform(tr[LABEL_COL].astype(int).values)
    y_va = le.transform(va[LABEL_COL].astype(int).values)
    return tr, va, feats, y_tr, y_va, va[STRATA_COL].astype(int).values


# =========================================================================
# 3. DEEP LEARNING ARCHITECTURES (80/20 INTERNAL VAL SPLIT WITHIN TRAIN)
# =========================================================================
class MultiModalPixelDataset(Dataset):
    def __init__(self, df, groups, s1_steps=S1_TIMESTEPS, s2_seasons=S2_SEASONS):
        self.has_ps = groups["has_ps"]

        s1_arr = df[groups["s1"]].values.astype(np.float32)
        c_s1 = s1_arr.shape[1] // s1_steps
        self.x_s1 = torch.tensor(s1_arr, dtype=torch.float32).view(-1, s1_steps, c_s1)

        s2_arr = df[groups["s2"]].values.astype(np.float32)
        c_s2 = s2_arr.shape[1] // s2_seasons
        self.x_s2 = torch.tensor(s2_arr, dtype=torch.float32).view(-1, s2_seasons, c_s2)

        if self.has_ps:
            ps_stack = np.stack([df[cols].values.astype(np.float32) for cols in groups["ps_seasons"]], axis=1)
            self.x_ps = torch.tensor(ps_stack, dtype=torch.float32)
            self.x_trend = torch.tensor(df[groups["ps_ndvi"]].values.astype(np.float32), dtype=torch.float32)
        else:
            self.x_ps = None
            self.x_trend = None

        self.y = torch.tensor(df[LABEL_COL].values, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        item = {"s1": self.x_s1[idx], "s2": self.x_s2[idx], "label": self.y[idx]}
        if self.has_ps:
            item["ps"] = self.x_ps[idx]
            item["trend"] = self.x_trend[idx]
        return item


class MultiModalTokenEmbedder(nn.Module):
    def __init__(self, c_s1, c_s2, c_ps=0, c_trend=0, d_model=64):
        super().__init__()
        self.has_ps = c_ps > 0 and c_trend > 0
        self.proj_s1 = nn.Linear(c_s1, d_model)
        self.proj_s2 = nn.Linear(c_s2, d_model)
        n_mod = 4 if self.has_ps else 2
        if self.has_ps:
            self.proj_ps = nn.Linear(c_ps, d_model)
            self.proj_trend = nn.Linear(c_trend, d_model)
        self.modality_embed = nn.Embedding(n_mod, d_model)

    def forward(self, batch):
        dev = batch["s1"].device
        tokens = [
            self.proj_s1(batch["s1"]) + self.modality_embed(torch.tensor(0, device=dev)),
            self.proj_s2(batch["s2"]) + self.modality_embed(torch.tensor(1, device=dev)),
        ]
        if self.has_ps:
            tokens.append(self.proj_ps(batch["ps"]) + self.modality_embed(torch.tensor(2, device=dev)))
            tokens.append(self.proj_trend(batch["trend"]).unsqueeze(1) + self.modality_embed(torch.tensor(3, device=dev)))
        return torch.cat(tokens, dim=1)


class MultiModal1DCNN(nn.Module):
    def __init__(self, c_s1, c_s2, c_ps=0, c_trend=0, num_classes=8, d_model=64, dropout=0.2):
        super().__init__()
        self.embedder = MultiModalTokenEmbedder(c_s1, c_s2, c_ps, c_trend, d_model)
        self.conv1 = nn.Sequential(nn.Conv1d(d_model, d_model, kernel_size=3, padding=1), nn.BatchNorm1d(d_model), nn.GELU())
        self.conv2 = nn.Sequential(nn.Conv1d(d_model, d_model * 2, kernel_size=3, padding=1), nn.BatchNorm1d(d_model * 2), nn.GELU())
        self.res_proj = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(nn.Linear(d_model * 2, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, batch):
        x = self.embedder(batch).transpose(1, 2)
        return self.classifier(self.pool(self.conv2(self.conv1(x)) + self.res_proj(x)).squeeze(-1))


class MultiModalViT(nn.Module):
    def __init__(self, c_s1, c_s2, c_ps=0, c_trend=0, num_classes=8, total_tokens=19, d_model=64, nhead=4, num_layers=3, dropout=0.2):
        super().__init__()
        self.embedder = MultiModalTokenEmbedder(c_s1, c_s2, c_ps, c_trend, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_embedding = nn.Parameter(torch.randn(1, 1 + total_tokens, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, batch):
        tokens = self.embedder(batch)
        x = self.dropout(torch.cat([self.cls_token.expand(tokens.size(0), -1, -1), tokens], dim=1) + self.pos_embedding)
        return self.classifier(self.transformer(x)[:, 0])


class ResConvBlock1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.BatchNorm1d(channels), nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class AEF1DCNN(nn.Module):
    def __init__(self, num_classes=8, dropout=0.2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Conv1d(1, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.GELU())
        self.res1 = ResConvBlock1D(32)
        self.down = nn.Sequential(nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1), nn.BatchNorm1d(64), nn.GELU())
        self.res2 = ResConvBlock1D(64)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x):
        x = self.in_proj(x.unsqueeze(1))
        x = self.res2(self.down(self.res1(x)))
        return self.head(self.global_pool(x).squeeze(-1))


class AEFTransformer(nn.Module):
    def __init__(self, seq_len=64, d_model=64, nhead=4, num_layers=2, num_classes=8, dropout=0.2):
        super().__init__()
        self.token_proj = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x):
        h = self.transformer(self.token_proj(x.unsqueeze(-1)) + self.pos_embedding)
        return self.head(self.norm(h.mean(dim=1)))


def train_ms_dl(model_builder, train_df, test_df, groups, feats, epochs=100):
    set_seed(SEED)
    idx_all = np.arange(len(train_df))
    y_all = train_df[LABEL_COL].values
    tr_idx, iv_idx = train_test_split(idx_all, test_size=0.20, stratify=y_all, random_state=SEED)

    scaler = StandardScaler()
    tr_sub = train_df.iloc[tr_idx].copy()
    iv_sub = train_df.iloc[iv_idx].copy()
    te_sub = test_df.copy()

    tr_sub[feats] = scaler.fit_transform(tr_sub[feats].values)
    iv_sub[feats] = scaler.transform(iv_sub[feats].values)
    te_sub[feats] = scaler.transform(te_sub[feats].values)

    tr_ds = MultiModalPixelDataset(tr_sub, groups)
    iv_ds = MultiModalPixelDataset(iv_sub, groups)
    te_ds = MultiModalPixelDataset(te_sub, groups)

    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)
    iv_loader = DataLoader(iv_ds, batch_size=128, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=128, shuffle=False)

    s0 = tr_ds[0]
    c_ps = s0["ps"].shape[-1] if groups["has_ps"] else 0
    c_tr = s0["trend"].shape[-1] if groups["has_ps"] else 0
    model = model_builder(s0["s1"].shape[-1], s0["s2"].shape[-1], c_ps, c_tr).to(DEVICE)

    cw = compute_class_weight("balanced", classes=np.arange(8), y=tr_sub[LABEL_COL].values)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    feature_keys = ["s1", "s2"] + (["ps", "trend"] if groups["has_ps"] else [])
    best_iv_f1, best_iv_oa, best_epoch, best_state = -1.0, 0.0, 0, None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            for k in feature_keys + ["label"]:
                batch[k] = batch[k].to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch["label"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for batch in iv_loader:
                for k in feature_keys:
                    batch[k] = batch[k].to(DEVICE)
                preds.extend(model(batch).argmax(dim=-1).cpu().numpy())
                targets.extend(batch["label"].numpy())
        iv_f1 = f1_score(targets, preds, average="macro", zero_division=0)
        if iv_f1 > best_iv_f1:
            best_iv_f1 = iv_f1
            best_iv_oa = accuracy_score(targets, preds)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    test_preds = []
    with torch.no_grad():
        for batch in te_loader:
            for k in feature_keys:
                batch[k] = batch[k].to(DEVICE)
            test_preds.extend(model(batch).argmax(dim=-1).cpu().numpy())

    return np.array(test_preds), round(best_iv_oa * 100.0, 2), round(best_iv_f1 * 100.0, 2), best_epoch


def train_aef_dl(model_builder, x_tr_norm, y_tr, x_te_norm, epochs=60):
    set_seed(SEED)
    idx_all = np.arange(len(y_tr))
    tr_idx, iv_idx = train_test_split(idx_all, test_size=0.20, stratify=y_tr, random_state=SEED)

    tr_ds = TensorDataset(torch.tensor(x_tr_norm[tr_idx], dtype=torch.float32), torch.tensor(y_tr[tr_idx], dtype=torch.long))
    iv_ds = TensorDataset(torch.tensor(x_tr_norm[iv_idx], dtype=torch.float32), torch.tensor(y_tr[iv_idx], dtype=torch.long))
    te_ds = TensorDataset(torch.tensor(x_te_norm, dtype=torch.float32))

    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)
    iv_loader = DataLoader(iv_ds, batch_size=128, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=128, shuffle=False)

    model = model_builder().to(DEVICE)
    cw = compute_class_weight("balanced", classes=np.arange(8), y=y_tr[tr_idx])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_iv_f1, best_iv_oa, best_epoch, best_state = -1.0, 0.0, 0, None

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for bx, by in iv_loader:
                preds.extend(model(bx.to(DEVICE)).argmax(dim=-1).cpu().numpy())
                targets.extend(by.numpy())
        iv_f1 = f1_score(targets, preds, average="macro", zero_division=0)
        if iv_f1 > best_iv_f1:
            best_iv_f1 = iv_f1
            best_iv_oa = accuracy_score(targets, preds)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    test_preds = []
    with torch.no_grad():
        for (bx,) in te_loader:
            test_preds.extend(model(bx.to(DEVICE)).argmax(dim=-1).cpu().numpy())
    return np.array(test_preds), round(best_iv_oa * 100.0, 2), round(best_iv_f1 * 100.0, 2), best_epoch


# =========================================================================
# 4. 5-FOLD STRATIFIED CROSS-VALIDATION & INDEPENDENT TEST EVALUATION
# =========================================================================
def run_5fold_cv_and_test(clf_fn, x_tr, y_tr, x_te, y_te, strata, n_boot=1000):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_oas, fold_f1s = [], []
    for tr_i, va_i in skf.split(x_tr, y_tr):
        clf = clf_fn()
        clf.fit(x_tr[tr_i], y_tr[tr_i])
        preds = clf.predict(x_tr[va_i])
        fold_oas.append(accuracy_score(y_tr[va_i], preds) * 100.0)
        fold_f1s.append(f1_score(y_tr[va_i], preds, average="macro", zero_division=0) * 100.0)

    full_clf = clf_fn()
    full_clf.fit(x_tr, y_tr)
    test_preds = full_clf.predict(x_te)
    ev = aa_stratified_assessment(strata, y_te, test_preds, n_boot=n_boot)
    return {
        "cv_oa": round(float(np.mean(fold_oas)), 2),
        "cv_oa_sd": round(float(np.std(fold_oas, ddof=1)), 2),
        "cv_f1": round(float(np.mean(fold_f1s)), 2),
        "cv_f1_sd": round(float(np.std(fold_f1s, ddof=1)), 2),
        "ev": ev,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-classifier benchmark and hyperparameter sensitivity.")
    parser.add_argument("--data-dir", type=Path, default=Path("data") / "features", help="Directory containing feature CSVs")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Output directory for CSV/JSON results")
    parser.add_argument("--ms-train", default=None, help="Explicit path to multi-sensor training CSV")
    parser.add_argument("--ms-val", default=None, help="Explicit path to multi-sensor validation CSV")
    parser.add_argument("--aef-train", default=None, help="Explicit path to AEF training CSV")
    parser.add_argument("--aef-val", default=None, help="Explicit path to AEF validation CSV")
    parser.add_argument("--epochs-ms", type=int, default=100, help="Training epochs for multi-sensor DL models")
    parser.add_argument("--epochs-aef", type=int, default=60, help="Training epochs for AEF DL models")
    parser.add_argument("--lgbm-jobs", type=int, default=4, help="Parallel threads for LightGBM")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap replicates for Macro-F1 / class-F1 SE")
    parser.add_argument("--fast-demo", action="store_true", help="Quick demonstration mode (epochs=5, n_boot=100, default configs only)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fast_demo:
        args.epochs_ms = 5
        args.epochs_aef = 5
        args.n_boot = 100
    set_seed(SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    ms_train_csv = resolve_input_file(args.ms_train, args.data_dir, ["s1_s2_open_train_features.csv", "train_features_nampulaNEW4.csv"])
    ms_val_csv = resolve_input_file(args.ms_val, args.data_dir, ["s1_s2_open_val_features.csv", "val_features_nampulaNEW4.csv"])
    aef_train_csv = resolve_input_file(args.aef_train, args.data_dir, ["aef_2021_train_embeddings.csv", "AEF_train_2021NEW.csv"])
    aef_val_csv = resolve_input_file(args.aef_val, args.data_dir, ["aef_2021_val_embeddings.csv", "AEF_val_2021NEW.csv"])

    print("=== LOADING DATASETS ===", flush=True)
    ms_tr_df, ms_va_df, ms_groups, ms_feats, y_ms_tr, y_ms_va, ms_strata = load_ms_data(ms_train_csv, ms_val_csv)
    aef_tr_df, aef_va_df, aef_feats, y_aef_tr, y_aef_va, aef_strata = load_aef_data(aef_train_csv, aef_val_csv)

    dataset_tag = ms_groups["dataset_label"]
    n_ms_feats = len(ms_feats)
    x_ms_tr = ms_tr_df[ms_feats].values.astype(np.float32)
    x_ms_va = ms_va_df[ms_feats].values.astype(np.float32)

    x_aef_tr_raw = aef_tr_df[aef_feats].values.astype(np.float32)
    x_aef_va_raw = aef_va_df[aef_feats].values.astype(np.float32)
    x_aef_tr_norm = normalize(x_aef_tr_raw, norm="l2")
    x_aef_va_norm = normalize(x_aef_va_raw, norm="l2")

    print(f"{dataset_tag}: train={len(x_ms_tr)}, test={len(x_ms_va)}, features={n_ms_feats}", flush=True)
    print(f"AEF:      train={len(x_aef_tr_raw)}, test={len(x_aef_va_raw)}, features={len(aef_feats)}", flush=True)

    benchmark_rows, per_class_rows, sensitivity_rows = [], [], []
    cached_part_a = {}

    # ---------------------------------------------------------------------
    # PART A: 5-FOLD CV HYPERPARAMETER SENSITIVITY
    # ---------------------------------------------------------------------
    sqrt_label = f"sqrt ({int(np.sqrt(n_ms_feats))}, default)"
    print(f"\n=== PART A: 5-FOLD CV HYPERPARAMETER SENSITIVITY ({dataset_tag}) ===", flush=True)
    hp_specs = [
        ("RF", "n_estimators", "100", lambda: RandomForestClassifier(n_estimators=100, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "n_estimators", "300", lambda: RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "n_estimators", "500 (default)", lambda: RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "n_estimators", "1000", lambda: RandomForestClassifier(n_estimators=1000, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "max_features", f"log2 ({int(np.log2(n_ms_feats))})", lambda: RandomForestClassifier(n_estimators=500, max_features="log2", min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "max_features", sqrt_label, lambda: RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "max_features", f"0.10 ({round(0.10 * n_ms_feats)})", lambda: RandomForestClassifier(n_estimators=500, max_features=0.10, min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "max_features", f"0.20 ({round(0.20 * n_ms_feats)})", lambda: RandomForestClassifier(n_estimators=500, max_features=0.20, min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "min_samples_leaf", "1 (default)", lambda: RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "min_samples_leaf", "2", lambda: RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("RF", "min_samples_leaf", "5", lambda: RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ("SVM (RBF)", "C", "0.5", lambda: make_pipeline(StandardScaler(), SVC(C=0.5, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED))),
        ("SVM (RBF)", "C", "1.0", lambda: make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED))),
        ("SVM (RBF)", "C", "2.0 (default)", lambda: make_pipeline(StandardScaler(), SVC(C=2.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED))),
        ("SVM (RBF)", "C", "5.0", lambda: make_pipeline(StandardScaler(), SVC(C=5.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED))),
        ("SVM (RBF)", "C", "10.0", lambda: make_pipeline(StandardScaler(), SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED))),
        ("LightGBM", "lr / num_leaves", "lr=0.02, leaves=31 (default)", lambda: LGBMClassifier(n_estimators=500, learning_rate=0.02, num_leaves=31, class_weight="balanced", random_state=SEED, n_jobs=args.lgbm_jobs, force_col_wise=True, verbose=-1)),
        ("LightGBM", "lr / num_leaves", "lr=0.02, leaves=15", lambda: LGBMClassifier(n_estimators=500, learning_rate=0.02, num_leaves=15, class_weight="balanced", random_state=SEED, n_jobs=args.lgbm_jobs, force_col_wise=True, verbose=-1)),
        ("LightGBM", "lr / num_leaves", "lr=0.05, leaves=31 (n=250)", lambda: LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=SEED, n_jobs=args.lgbm_jobs, force_col_wise=True, verbose=-1)),
        ("LightGBM", "lr / num_leaves", "lr=0.05, leaves=15 (n=250)", lambda: LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15, class_weight="balanced", random_state=SEED, n_jobs=args.lgbm_jobs, force_col_wise=True, verbose=-1)),
    ]

    default_rf_key = ("RF", "n_estimators", "500 (default)")
    default_svm_key = ("SVM (RBF)", "C", "2.0 (default)")
    default_lgb_key = ("LightGBM", "lr / num_leaves", "lr=0.02, leaves=31 (default)")
    if args.fast_demo:
        default_keys = {default_rf_key, default_svm_key, default_lgb_key}
        hp_specs = [spec for spec in hp_specs if spec[:3] in default_keys]

    for model_fam, param_name, param_val, builder in hp_specs:
        spec_key = (model_fam, param_name, param_val)
        if model_fam == "RF" and param_val in (sqrt_label, "1 (default)") and default_rf_key in cached_part_a:
            res = cached_part_a[default_rf_key]
        else:
            res = run_5fold_cv_and_test(builder, x_ms_tr, y_ms_tr, x_ms_va, y_ms_va, ms_strata, n_boot=args.n_boot)
        cached_part_a[spec_key] = res
        ev = res["ev"]
        sensitivity_rows.append({
            "model_family": model_fam,
            "parameter": param_name,
            "value": param_val,
            "cv_oa_pct": res["cv_oa"],
            "cv_oa_sd_pct": res["cv_oa_sd"],
            "cv_macro_f1_pct": res["cv_f1"],
            "cv_macro_f1_sd_pct": res["cv_f1_sd"],
            "test_aa_oa_pct": ev["oa_pct"],
            "test_aa_oa_se_pct": ev["oa_se_pct"],
            "test_aa_macro_f1_pct": ev["macro_f1_pct"],
            "test_aa_macro_f1_se_pct": ev["macro_f1_se_pct"],
            "test_fp_f1_pct": ev["fp_f1_pct"],
            "test_rf_f1_pct": ev["rf_f1_pct"],
        })
        print(
            f"  {model_fam:<10} | {param_name:<16} = {param_val:<28} | "
            f"5-CV OA: {res['cv_oa']:5.2f}±{res['cv_oa_sd']:4.2f}% | "
            f"Test AA-OA: {ev['oa_pct']:5.2f}±{ev['oa_se_pct']:4.2f}%",
            flush=True,
        )

    pd.DataFrame(sensitivity_rows).to_csv(args.out_dir / "hyperparameter_sensitivity.csv", index=False)

    def add_benchmark_record(dataset, model_name, val_protocol, int_oa, int_f1, ev):
        benchmark_rows.append({
            "dataset": dataset,
            "model": model_name,
            "val_protocol": val_protocol,
            "int_val_oa_pct": int_oa,
            "int_val_macro_f1_pct": int_f1,
            "test_aa_oa_pct": ev["oa_pct"],
            "test_aa_oa_se_pct": ev["oa_se_pct"],
            "test_aa_macro_f1_pct": ev["macro_f1_pct"],
            "test_aa_macro_f1_se_pct": ev["macro_f1_se_pct"],
            "test_fp_f1_pct": ev["fp_f1_pct"],
            "test_fp_f1_se_pct": ev["fp_f1_se_pct"],
            "test_rf_f1_pct": ev["rf_f1_pct"],
            "test_rf_f1_se_pct": ev["rf_f1_se_pct"],
            "test_unadj_oa_pct": ev["unadj_oa_pct"],
        })
        for pc in ev["per_class"]:
            per_class_rows.append({"dataset": dataset, "model": model_name, **pc})
        print(
            f"  {dataset:<8} | {model_name:<22} | IntVal OA: {int_oa:5.2f}% | "
            f"Test OA: {ev['oa_pct']:5.2f}±{ev['oa_se_pct']:4.2f}% | "
            f"Macro-F1: {ev['macro_f1_pct']:5.2f}±{ev['macro_f1_se_pct']:4.2f}%",
            flush=True,
        )

    # ---------------------------------------------------------------------
    # PART B: CLASSIFIER BENCHMARK ON MULTI-SENSOR FEATURES
    # ---------------------------------------------------------------------
    print(f"\n=== PART B: CLASSIFIER BENCHMARK ({dataset_tag}) ===", flush=True)
    for label, key in [
        ("RF (default)", default_rf_key),
        ("LightGBM (default)", default_lgb_key),
        ("SVM (RBF, C=2.0)", default_svm_key),
    ]:
        r = cached_part_a[key]
        add_benchmark_record(dataset_tag, label, "5-fold CV (train)", r["cv_oa"], r["cv_f1"], r["ev"])

    r_rf_unw = run_5fold_cv_and_test(
        lambda: RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1),
        x_ms_tr, y_ms_tr, x_ms_va, y_ms_va, ms_strata, n_boot=args.n_boot,
    )
    add_benchmark_record(dataset_tag, "RF (unweighted)", "5-fold CV (train)", r_rf_unw["cv_oa"], r_rf_unw["cv_f1"], r_rf_unw["ev"])

    total_tokens = ms_groups["total_tokens"]
    for mname, mbuilder in [
        ("1D-CNN", lambda c1, c2, cp, ct: MultiModal1DCNN(c1, c2, cp, ct, num_classes=8, d_model=64, dropout=0.2)),
        ("Temporal Transformer", lambda c1, c2, cp, ct: MultiModalViT(c1, c2, cp, ct, num_classes=8, total_tokens=total_tokens, d_model=64, nhead=4, num_layers=3, dropout=0.2)),
    ]:
        preds, iv_oa, iv_f1, best_ep = train_ms_dl(mbuilder, ms_tr_df, ms_va_df, ms_groups, ms_feats, epochs=args.epochs_ms)
        ev = aa_stratified_assessment(ms_strata, y_ms_va, preds, n_boot=args.n_boot)
        add_benchmark_record(dataset_tag, mname, f"80/20 split (ep {best_ep})", iv_oa, iv_f1, ev)

    # ---------------------------------------------------------------------
    # PART C: CLASSIFIER BENCHMARK ON AEF EMBEDDINGS (64 BANDS)
    # ---------------------------------------------------------------------
    print("\n=== PART C: CLASSIFIER BENCHMARK (AEF) ===", flush=True)
    for mname, builder, xtr_use, xva_use in [
        ("RF (default)", lambda: RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=-1), x_aef_tr_raw, x_aef_va_raw),
        ("SVM (RBF, C=2.0)", lambda: SVC(C=2.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED), x_aef_tr_norm, x_aef_va_norm),
        ("LightGBM (default)", lambda: LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=SEED, n_jobs=args.lgbm_jobs, force_col_wise=True, verbose=-1), x_aef_tr_raw, x_aef_va_raw),
    ]:
        r = run_5fold_cv_and_test(builder, xtr_use, y_aef_tr, xva_use, y_aef_va, aef_strata, n_boot=args.n_boot)
        add_benchmark_record("AEF", mname, "5-fold CV (train)", r["cv_oa"], r["cv_f1"], r["ev"])

    for mname, mbuilder in [
        ("1D-CNN", lambda: AEF1DCNN(num_classes=8, dropout=0.2)),
        ("Temporal Transformer", lambda: AEFTransformer(seq_len=64, d_model=64, nhead=4, num_layers=2, num_classes=8, dropout=0.2)),
    ]:
        preds, iv_oa, iv_f1, best_ep = train_aef_dl(mbuilder, x_aef_tr_norm, y_aef_tr, x_aef_va_norm, epochs=args.epochs_aef)
        ev = aa_stratified_assessment(aef_strata, y_aef_va, preds, n_boot=args.n_boot)
        add_benchmark_record("AEF", mname, f"80/20 split (ep {best_ep})", iv_oa, iv_f1, ev)

    pd.DataFrame(benchmark_rows).to_csv(args.out_dir / "benchmark_classifier_comparison.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(args.out_dir / "per_class_accuracies.csv", index=False)

    summary = {
        "ms_dataset": dataset_tag,
        "ms_train_n": int(len(x_ms_tr)),
        "ms_test_n": int(len(x_ms_va)),
        "ms_features": int(n_ms_feats),
        "aef_train_n": int(len(x_aef_tr_raw)),
        "aef_test_n": int(len(x_aef_va_raw)),
        "aef_features": int(len(aef_feats)),
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(args.out_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== BENCHMARK COMPLETE IN {summary['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
