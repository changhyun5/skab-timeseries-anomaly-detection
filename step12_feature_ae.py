
# -*- coding: utf-8 -*-
"""
SKAB STEP 12
Causal Time-Feature Autoencoder

Train/Validation ONLY
Test 데이터 미사용

기존 Pointwise AE에 시간적 특징 추가
- BASE3
- DELTA5
- DELTA5_15
- ROLL15
- COMBINED

모든 모델:
AE 32-16-B3 / 동일 Train 내부 Holdout
Validation F1 Without PA 기준 선정
"""

from pathlib import Path
from copy import deepcopy
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# 1. 경로
# =====================================================

ROOT = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master"
)

DATA = ROOT / "data"

MANIFEST = (
    ROOT / "skab_step2_results"
    / "01_split_manifest.csv"
)

OUT = ROOT / "skab_step12_feature_ae_results"


# =====================================================
# 2. 센서와 특징 조합
# =====================================================

SENSORS = [
    "Volume Flow RateRMS",
    "Temperature",
    "Thermocouple",
]

SPECS = {
    "BASE3": ([], False),
    "DELTA5": ([5], False),
    "DELTA5_15": ([5, 15], False),
    "ROLL15": ([], True),
    "COMBINED": ([5, 15], True),
}

SEED = 42

EPOCHS = 50
PATIENCE = 7

BATCH_SIZE = 256
LR = 0.001

MAX_CONTEXT = 15

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# =====================================================
# 3. PPT 다크 네이비 테마
# =====================================================

BG = "#050A12"
PANEL = "#102536"
FG = "#EDF4FB"

CYAN = "#16B9F2"
TEAL = "#1CC6B4"
ORANGE = "#F5A94F"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
    "text.color": FG,
    "axes.labelcolor": FG,
    "axes.titlecolor": FG,
    "xtick.color": FG,
    "ytick.color": FG,
    "axes.edgecolor": "#35546B",
    "axes.unicode_minus": False,
})

try:
    from matplotlib import font_manager

    available = {
        f.name for f in font_manager.fontManager.ttflist
    }

    if "Malgun Gothic" in available:
        plt.rcParams["font.family"] = "Malgun Gothic"

except Exception:
    pass


# =====================================================
# 4. Seed
# =====================================================

def seed_all(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================
# 5. 기존 파일 분할 로딩
# =====================================================

def load_files():

    mf = pd.read_csv(
        MANIFEST,
        encoding="utf-8-sig",
    )

    required = {
        "file",
        "group",
        "split",
        "rows",
        "anomaly_rows",
    }

    if not required.issubset(mf.columns):
        raise ValueError(
            f"Manifest missing columns: "
            f"{required - set(mf.columns)}"
        )

    counts = (
        mf.groupby("split")
        .size()
        .to_dict()
    )

    actual = [
        counts.get(k, 0)
        for k in ("train", "validation", "test")
    ]

    if actual != [21, 7, 7]:
        raise ValueError(
            f"Expected 21/7/7, got {counts}"
        )

    records = []

    for r in mf.itertuples(index=False):

        # Test 원본 CSV는 절대로 읽지 않음
        if r.split == "test":
            continue

        rel = (
            str(r.file)
            .replace("\\", "/")
            .lstrip("/")
        )

        if ".." in Path(rel).parts:
            raise ValueError(
                "Unsafe path: " + rel
            )

        df = pd.read_csv(
            DATA / rel,
            sep=";",
        )

        missing = (
            set(SENSORS) - set(df.columns)
        )

        if missing:
            raise ValueError(
                f"{rel} missing {missing}"
            )

        x = (
            df[SENSORS]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
            .to_numpy(np.float64)
        )

        if not np.isfinite(x).all():
            raise ValueError(
                f"{rel}: NaN/Inf found"
            )

        if "anomaly" in df.columns:

            y = (
                pd.to_numeric(
                    df["anomaly"],
                    errors="raise",
                )
                .to_numpy(dtype=int)
            )

        elif str(r.group) == "anomaly-free":

            y = np.zeros(
                len(x),
                dtype=int,
            )

        else:
            raise ValueError(
                f"{rel}: anomaly label missing"
            )

        if not np.isin(y, [0, 1]).all():
            raise ValueError(
                f"{rel}: invalid anomaly labels"
            )

        if (
            len(x) != int(r.rows)
            or int(y.sum()) != int(r.anomaly_rows)
        ):
            raise ValueError(
                f"{rel}: manifest mismatch"
            )

        records.append({
            "file": rel,
            "group": str(r.group),
            "split": str(r.split),
            "x": x,
            "y": y,
        })

    return records


# =====================================================
# 6. 시간 특징 생성
# =====================================================

def make_features(x, spec_name):

    """
    현재 시점과 과거 데이터만 사용.

    파일마다 별도 호출되므로
    다른 파일의 데이터가 섞이지 않음.

    미래 데이터 사용 없음.
    """

    lags, use_roll = SPECS[spec_name]

    names = [
        f"current_{s}"
        for s in SENSORS
    ]

    pieces = [x]

    idx = np.arange(len(x))

    # -----------------------------------
    # 과거 변화량
    # -----------------------------------

    for lag in lags:

        previous_index = np.maximum(
            idx - lag,
            0,
        )

        previous = x[previous_index]

        delta = x - previous

        pieces.append(delta)

        names += [
            f"delta{lag}_{s}"
            for s in SENSORS
        ]

    # -----------------------------------
    # 이동평균 / 이동표준편차
    # -----------------------------------

    if use_roll:

        series = pd.DataFrame(x)

        mean15 = (
            series
            .rolling(
                15,
                min_periods=1,
            )
            .mean()
            .to_numpy()
        )

        std15 = (
            series
            .rolling(
                15,
                min_periods=1,
            )
            .std(ddof=0)
            .fillna(0)
            .to_numpy()
        )

        pieces += [
            mean15,
            std15,
        ]

        names += [
            f"mean15_{s}"
            for s in SENSORS
        ]

        names += [
            f"std15_{s}"
            for s in SENSORS
        ]

    features = np.concatenate(
        pieces,
        axis=1,
    )

    return (
        features.astype(np.float32),
        names,
    )


# =====================================================
# 7. 정상 학습 표본 선별
# =====================================================

def clean_normal_mask(y):

    """
    Train 학습용 정상 표본.

    현재 시점 및 과거 15시점에
    이상 라벨이 하나도 없는 경우만 사용.

    이상 직후의 값이 이동 통계나
    변화량 특징에 섞이는 문제 방지.
    """

    contamination = (
        pd.Series(y)
        .rolling(
            MAX_CONTEXT + 1,
            min_periods=1,
        )
        .max()
        .to_numpy()
    )

    return contamination == 0


# =====================================================
# 8. 내부 정상 Holdout 분리
# =====================================================

def internal_split(train):

    """
    Early Stopping용 내부 Holdout.

    Train 중 other, valve1, valve2에서
    각각 파일 하나를 분리.

    공식 Validation과 Test는 사용하지 않음.
    """

    rng = np.random.default_rng(SEED)

    names = set()

    for group in (
        "other",
        "valve1",
        "valve2",
    ):

        candidates = sorted([
            f["file"]
            for f in train
            if f["group"] == group
        ])

        if candidates:
            names.add(
                str(rng.choice(candidates))
            )

    fit = [
        f for f in train
        if f["file"] not in names
    ]

    hold = [
        f for f in train
        if f["file"] in names
    ]

    if not fit or not hold:
        raise ValueError(
            "Internal holdout failed"
        )

    return fit, hold


# =====================================================
# 9. 특징 배열 구성
# =====================================================

def make_arrays(files, spec):

    result = []
    names = None

    for f in files:

        features, names = make_features(
            f["x"],
            spec,
        )

        result.append({
            **f,

            "features": features,

            "clean": clean_normal_mask(
                f["y"]
            ),
        })

    return result, names


# =====================================================
# 10. AE 32-16-B3 모델
# =====================================================

class FeatureAE(nn.Module):

    def __init__(self, d):

        super().__init__()

        self.net = nn.Sequential(

            # Encoder
            nn.Linear(d, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 3),

            # Decoder
            nn.Linear(3, 16),
            nn.ReLU(),

            nn.Linear(16, 32),
            nn.ReLU(),

            nn.Linear(32, d),
        )

    def forward(self, x):

        return self.net(x)


# =====================================================
# 11. 모델 학습
# =====================================================

def fit_model(z_fit, z_hold, d):

    # 후보마다 동일한 초기 Seed 적용
    seed_all(SEED)

    net = FeatureAE(d).to(DEVICE)

    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=LR,
    )

    lossfn = nn.MSELoss()

    gen = (
        torch.Generator()
        .manual_seed(SEED)
    )

    train_loader = DataLoader(

        TensorDataset(
            torch.from_numpy(z_fit)
        ),

        batch_size=BATCH_SIZE,
        shuffle=True,

        generator=gen,
    )

    hold_loader = DataLoader(

        TensorDataset(
            torch.from_numpy(z_hold)
        ),

        batch_size=BATCH_SIZE * 2,
        shuffle=False,
    )

    best_loss = float("inf")
    best_epoch = 0

    best_state = None
    strikes = 0

    history = []

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        # -------------------------------
        # Train
        # -------------------------------

        net.train()
        train_sum = 0.0

        for (batch,) in train_loader:

            batch = batch.to(DEVICE)

            optimizer.zero_grad()

            recon = net(batch)

            loss = lossfn(
                recon,
                batch,
            )

            loss.backward()
            optimizer.step()

            train_sum += (
                loss.item() * len(batch)
            )

        train_loss = (
            train_sum / len(z_fit)
        )

        # -------------------------------
        # Internal Holdout
        # -------------------------------

        net.eval()
        hold_sum = 0.0

        with torch.no_grad():

            for (batch,) in hold_loader:

                batch = batch.to(DEVICE)

                loss = lossfn(
                    net(batch),
                    batch,
                )

                hold_sum += (
                    loss.item() * len(batch)
                )

        hold_loss = (
            hold_sum / len(z_hold)
        )

        history.append({
            "epoch": epoch,
            "train_mse": train_loss,
            "normal_holdout_mse": hold_loss,
        })

        if (
            epoch == 1
            or epoch % 5 == 0
        ):

            print(
                f" Epoch {epoch:02d}"
                f" | Train={train_loss:.6f}"
                f" | Holdout={hold_loss:.6f}",
                flush=True,
            )

        # -------------------------------
        # Best State 저장
        # -------------------------------

        if hold_loss < best_loss - 1e-6:

            best_loss = hold_loss
            best_epoch = epoch

            best_state = deepcopy(
                net.state_dict()
            )

            strikes = 0

        else:

            strikes += 1

        if strikes >= PATIENCE:

            print(
                " Early Stopping"
                f" | Best Epoch={best_epoch}"
            )

            break

    net.load_state_dict(best_state)

    return (
        net,
        best_epoch,
        best_loss,
        history,
    )


# =====================================================
# 12. Validation 재구성 오차
# =====================================================

def reconstruction_scores(
    net,
    scaler,
    val_files,
):

    net.eval()

    result = []

    with torch.no_grad():

        for f in val_files:

            z = (
                scaler
                .transform(f["features"])
                .astype(np.float32)
            )

            pieces = []

            for a in range(
                0,
                len(z),
                BATCH_SIZE * 4,
            ):

                x = torch.from_numpy(
                    z[a:a + BATCH_SIZE * 4]
                ).to(DEVICE)

                reconstructed = net(x)

                # 표준화된 모든 특징을 재구성
                err = (
                    (x - reconstructed) ** 2
                ).mean(dim=1)

                pieces.append(
                    err.cpu().numpy()
                )

            result.append(
                np.concatenate(pieces)
            )

    return result


# =====================================================
# 13. Validation Threshold 선정
# =====================================================

def choose_threshold(y, scores):

    p, r, thresholds = (
        precision_recall_curve(
            y,
            scores,
        )
    )

    f1 = (
        2 * p[:-1] * r[:-1]
        / np.maximum(
            p[:-1] + r[:-1],
            1e-15,
        )
    )

    candidates = np.flatnonzero(
        np.isclose(
            f1,
            np.max(f1),
            atol=1e-12,
            rtol=1e-9,
        )
    )

    # F1 동률 시 Precision 우선
    idx = max(
        candidates,
        key=lambda k: (
            p[k],
            thresholds[k],
        )
    )

    return float(thresholds[idx])


# =====================================================
# 14. 평가 지표
# =====================================================

def get_metrics(y, pred):

    p, r, f1, _ = (
        precision_recall_fscore_support(

            y,
            pred,

            average="binary",
            zero_division=0,
        )
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "f1": float(f1),
        "precision": float(p),
        "recall": float(r),

        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),

        "FPR": float(
            fp / max(fp + tn, 1)
        ),
    }


# =====================================================
# 15. Point Adjustment
# =====================================================

def point_adjust(files, pred):

    out = []
    offset = 0

    for f in files:

        y = f["y"]

        p = pred[
            offset:offset + len(y)
        ].copy()

        offset += len(y)

        edges = np.diff(
            np.r_[0, y, 0]
        )

        starts = np.flatnonzero(
            edges == 1
        )

        ends = np.flatnonzero(
            edges == -1
        )

        for start, end in zip(
            starts,
            ends,
        ):

            if np.any(p[start:end]):
                p[start:end] = 1

        out.append(p)

    return np.concatenate(out)


# =====================================================
# 16. 이벤트 탐지 지연
# =====================================================

def event_stats(files, pred):

    offset = 0
    total = 0
    hits = 0

    delays = []

    for f in files:

        y = f["y"]

        p = pred[
            offset:offset + len(y)
        ]

        offset += len(y)

        edges = np.diff(
            np.r_[0, y, 0]
        )

        starts = np.flatnonzero(
            edges == 1
        )

        ends = np.flatnonzero(
            edges == -1
        )

        for a, b in zip(starts, ends):

            total += 1

            found = np.flatnonzero(
                p[a:b]
            )

            if len(found):

                hits += 1

                delays.append(
                    int(found[0])
                )

    return {
        "events_hit": hits,
        "total_events": total,

        "mean_delay_samples": (
            float(np.mean(delays))
            if delays
            else float("nan")
        ),
    }


# =====================================================
# 17. 그룹별 분석
# =====================================================

def by_group(files, pred):

    rows = []
    offset = 0

    for f in files:

        m = get_metrics(

            f["y"],

            pred[
                offset:offset + len(f["y"])
            ],
        )

        offset += len(f["y"])

        rows.append({
            "file": f["file"],
            "group": f["group"],
            **m,
        })

    file_df = pd.DataFrame(rows)

    file_df.to_csv(
        OUT / "04_best_validation_by_file.csv",
        index=False,
        encoding="utf-8-sig",
    )

    groups = []

    for group, d in file_df.groupby("group"):

        tp, fp, fn, tn = [
            int(d[key].sum())
            for key in (
                "TP",
                "FP",
                "FN",
                "TN",
            )
        ]

        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)

        f1 = (
            2 * p * r
            / max(p + r, 1e-15)
        )

        groups.append({
            "group": group,

            "precision": p,
            "recall": r,
            "f1": f1,

            "FPR": fp / max(fp + tn, 1),

            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        })

    group_df = pd.DataFrame(groups)

    group_df.to_csv(
        OUT / "03_best_validation_by_group.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return group_df


# =====================================================
# 18. 그래프
# =====================================================

def plot_results(
    table,
    best,
    y,
    score,
    group,
    history,
):

    def save(fig, name):

        fig.tight_layout()

        fig.savefig(
            OUT / f"{name}.png",
            dpi=220,
            bbox_inches="tight",
            facecolor=BG,
        )

        plt.close(fig)

    # ----------------------------------
    # 01: Feature Ablation
    # ----------------------------------

    pivot = table.pivot(
        index="feature_set",
        columns="mode",
        values="f1_without_pa",
    )

    pivot = pivot.reindex(
        list(SPECS)
    )

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    x = np.arange(len(pivot))

    ax.bar(
        x - 0.18,
        pivot["raw"],
        0.36,
        label="Raw",
        color=CYAN,
    )

    ax.bar(
        x + 0.18,
        pivot["mean_30"],
        0.36,
        label="Mean30",
        color=TEAL,
    )

    ax.set_xticks(
        x,
        pivot.index,
        rotation=10,
    )

    ax.set_ylabel(
        "Validation F1 (Without PA)"
    )

    ax.set_ylim(0, 1)

    ax.set_title(
        "Step12: Causal Feature Ablation"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.legend(
        facecolor=PANEL,
        labelcolor=FG,
    )

    save(
        fig,
        "01_feature_ablation_f1",
    )

    # ----------------------------------
    # 02: 기존 AE vs Feature AE
    # ----------------------------------

    values = [
        0.749403,

        float(
            pivot.loc["BASE3"].max()
        ),

        float(best["f1_without_pa"]),
    ]

    labels = [
        "Step6 AE (historical)",
        "Step12 BASE3",
        "Step12 Best",
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        labels,
        values,
        color=[
            ORANGE,
            CYAN,
            TEAL,
        ],
    )

    for bar in bars:

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,

            bar.get_height() + 0.012,

            f"{bar.get_height():.4f}",

            ha="center",
            color=FG,
            fontweight="bold",
        )

    ax.set_ylim(0, 1)

    ax.set_ylabel(
        "Validation F1 Without PA"
    )

    ax.set_title(
        "Baseline vs Time-Feature AE"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    save(
        fig,
        "02_existing_vs_feature_ae",
    )

    # ----------------------------------
    # 03: PR Curve
    # ----------------------------------

    p, r, thresholds = (
        precision_recall_curve(
            y,
            score,
        )
    )

    ap = average_precision_score(
        y,
        score,
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.plot(
        r,
        p,
        color=CYAN,
        label=f"Best AP={ap:.4f}",
    )

    ax.axhline(
        y.mean(),
        color=ORANGE,
        ls="--",
        label=f"Random AP={y.mean():.3f}",
    )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="Recall",
        ylabel="Precision",
        title="Best Feature AE: Validation PR Curve",
    )

    ax.grid(alpha=0.2)

    ax.legend(
        facecolor=PANEL,
        labelcolor=FG,
    )

    save(
        fig,
        "03_best_pr_curve",
    )

    # ----------------------------------
    # 04: Group FPR / Recall
    # ----------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ix = np.arange(len(group))

    ax.bar(
        ix - 0.18,
        100 * group["FPR"],
        0.36,
        label="FPR (%)",
        color=ORANGE,
    )

    ax.bar(
        ix + 0.18,
        100 * group["recall"],
        0.36,
        label="Recall (%)",
        color=TEAL,
    )

    ax.set_xticks(
        ix,
        group["group"],
    )

    ax.set_ylim(0, 105)

    ax.set_ylabel(
        "Percent (%)"
    )

    ax.set_title(
        "Best Feature AE: Group FPR / Recall"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.legend(
        facecolor=PANEL,
        labelcolor=FG,
    )

    save(
        fig,
        "04_best_group_fpr_recall",
    )

    # ----------------------------------
    # 05: Learning Curves
    # ----------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for spec, d in history.groupby(
        "feature_set"
    ):

        ax.plot(
            d["epoch"],
            d["normal_holdout_mse"],
            label=spec,
        )

    ax.set(
        xlabel="Epoch",
        ylabel="Normal-only holdout MSE",
        title="Feature AE: Learning Curves",
    )

    ax.grid(alpha=0.2)

    ax.legend(
        facecolor=PANEL,
        labelcolor=FG,
        fontsize=9,
    )

    save(
        fig,
        "05_learning_curves",
    )


# =====================================================
# 19. 전체 실험 실행
# =====================================================

def main():

    tic = time.time()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_all()

    if DEVICE.type == "cpu":

        torch.set_num_threads(
            min(
                4,
                torch.get_num_threads(),
            )
        )

    print("=" * 70)

    print(
        "STEP12 | CAUSAL FEATURE AE"
        " | VALIDATION ONLY"
    )

    print(
        "Device:", DEVICE
    )

    print(
        "Train=21 / Validation=7 / Test=7"
    )

    print(
        "Test CSVs are NEVER read"
    )

    print(
        "Train labels: normal filtering"
    )

    print(
        "Validation labels: threshold selection"
    )

    print("=" * 70)

    files = load_files()

    train = [
        f for f in files
        if f["split"] == "train"
    ]

    val = [
        f for f in files
        if f["split"] == "validation"
    ]

    fit, hold = internal_split(train)

    print(
        "Internal Holdout:",
        [f["file"] for f in hold],
    )

    y = np.concatenate([
        f["y"] for f in val
    ])

    print(
        f"Validation={len(y)}"
        f" | Anomaly={int(y.sum())}"
    )

    candidate_rows = []
    all_history = []

    best = None

    # ----------------------------------
    # 특징 조합별 학습
    # ----------------------------------

    for spec in SPECS:

        print()
        print(
            f"========== {spec} ==========",
            flush=True,
        )

        fit_data, feature_names = (
            make_arrays(
                fit,
                spec,
            )
        )

        hold_data, _ = make_arrays(
            hold,
            spec,
        )

        val_data, _ = make_arrays(
            val,
            spec,
        )

        # Train 정상 표본만 사용
        train_fit = np.concatenate([
            f["features"][f["clean"]]
            for f in fit_data
        ])

        train_hold = np.concatenate([
            f["features"][f["clean"]]
            for f in hold_data
        ])

        # 학습 정상 데이터에만 Scaler fit
        scaler = StandardScaler().fit(
            train_fit
        )

        z_fit = (
            scaler
            .transform(train_fit)
            .astype(np.float32)
        )

        z_hold = (
            scaler
            .transform(train_hold)
            .astype(np.float32)
        )

        print(
            f"Features={len(feature_names)}"
            f" | Train normals={len(z_fit)}"
            f" | Holdout normals={len(z_hold)}"
        )

        # ----------------------------------
        # 모델 학습
        # ----------------------------------

        net, epoch, hold_mse, history = (
            fit_model(
                z_fit,
                z_hold,
                len(feature_names),
            )
        )

        all_history.extend([
            {
                **h,
                "feature_set": spec,
            }
            for h in history
        ])

        # Validation 이상 점수
        raw = reconstruction_scores(
            net,
            scaler,
            val_data,
        )

        # ----------------------------------
        # Raw / Mean30
        # ----------------------------------

        for mode, window in (
            ("raw", 1),
            ("mean_30", 30),
        ):

            # 파일별 독립 평활화
            values = [

                pd.Series(s)
                .rolling(
                    window,
                    min_periods=1,
                )
                .mean()
                .to_numpy()

                for s in raw
            ]

            scores = np.concatenate(
                values
            )

            threshold = choose_threshold(
                y,
                scores,
            )

            pred = (
                scores >= threshold
            ).astype(int)

            m = get_metrics(
                y,
                pred,
            )

            pa = get_metrics(
                y,
                point_adjust(
                    val_data,
                    pred,
                ),
            )

            events = event_stats(
                val_data,
                pred,
            )

            row = {
                "feature_set": spec,
                "num_features": len(feature_names),

                "mode": mode,
                "threshold": threshold,

                "best_epoch": epoch,
                "normal_holdout_mse": hold_mse,

                "f1_without_pa": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],

                "auprc_ap": float(
                    average_precision_score(
                        y,
                        scores,
                    )
                ),

                "f1_with_pa": pa["f1"],

                "precision_with_pa": pa["precision"],
                "recall_with_pa": pa["recall"],

                **{
                    k: m[k]
                    for k in (
                        "TP",
                        "FP",
                        "FN",
                        "TN",
                        "FPR",
                    )
                },

                **events,
            }

            candidate_rows.append(row)

            print(
                f"{mode:7s}"
                f" | F1={m['f1']:.4f}"
                f" | P={m['precision']:.4f}"
                f" | R={m['recall']:.4f}"
                f" | AP={row['auprc_ap']:.4f}"
                f" | FP={m['FP']}"
                f" | FN={m['FN']}"
                f" | PA F1={pa['f1']:.4f}",
                flush=True,
            )

            # Validation F1 Without PA 우선
            better = (
                best is None

                or (
                    row["f1_without_pa"],
                    row["auprc_ap"],
                    -row["FP"],
                ) > (
                    best["row"]["f1_without_pa"],
                    best["row"]["auprc_ap"],
                    -best["row"]["FP"],
                )
            )

            if better:

                best = {
                    "row": row.copy(),

                    "state": deepcopy(
                        net.state_dict()
                    ),

                    "scaler_mean": scaler.mean_.copy(),
                    "scaler_scale": scaler.scale_.copy(),

                    "features": feature_names[:],

                    "pred": pred.copy(),
                    "scores": scores.copy(),
                }

        del net

    # ----------------------------------
    # CSV 저장
    # ----------------------------------

    df = (
        pd.DataFrame(candidate_rows)
        .sort_values(
            "f1_without_pa",
            ascending=False,
        )
    )

    df.to_csv(
        OUT / "01_all_feature_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame([
        best["row"]
    ]).to_csv(
        OUT / "02_best_validation.csv",
        index=False,
        encoding="utf-8-sig",
    )

    h = pd.DataFrame(
        all_history
    )

    h.to_csv(
        OUT / "05_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    group = by_group(
        val,
        best["pred"],
    )

    # ----------------------------------
    # 모델 가중치 저장
    # ----------------------------------

    torch.save({

        "state_dict": best["state"],

        "feature_set": best["row"]["feature_set"],

        "feature_names": best["features"],
        "sensors": SENSORS,

        "scaler_mean": best["scaler_mean"],
        "scaler_scale": best["scaler_scale"],

        "mode": best["row"]["mode"],
        "threshold": best["row"]["threshold"],

        "max_context": MAX_CONTEXT,
        "test_used": False,

    }, OUT / "06_best_feature_ae.pth")

    # ----------------------------------
    # 그래프 저장
    # ----------------------------------

    plot_results(
        df,
        best["row"],
        y,
        best["scores"],
        group,
        h,
    )

    # ----------------------------------
    # 요약 저장
    # ----------------------------------

    summary = {
        "selected": best["row"],

        "features": best["features"],

        "holdout_files": [
            f["file"] for f in hold
        ],

        "test_used": False,

        "note": (
            "Train: clean normal current/past 15 only. "
            "Validation: causal features without labels. "
            "Selection: Validation F1 Without PA."
        ),
    }

    (
        OUT / "00_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ----------------------------------
    # 최종 결과 출력
    # ----------------------------------

    b = best["row"]

    baseline = df.loc[
        df["feature_set"] == "BASE3",
        "f1_without_pa",
    ].max()

    print()
    print("=" * 70)

    print(
        "STEP12 COMPLETED | VALIDATION ONLY"
    )

    print(
        f"BEST: {b['feature_set']}"
        f" / {b['mode']}"
        f" / Threshold={b['threshold']:.8g}"
    )

    print(
        f"WITHOUT PA:"
        f" F1={b['f1_without_pa']:.4f}"
        f" P={b['precision']:.4f}"
        f" R={b['recall']:.4f}"
        f" AP={b['auprc_ap']:.4f}"
    )

    print(
        f"WITH PA:"
        f" F1={b['f1_with_pa']:.4f}"
        f" P={b['precision_with_pa']:.4f}"
        f" R={b['recall_with_pa']:.4f}"
    )

    print(
        f"FP={b['FP']}"
        f" FN={b['FN']}"
        f" Events={b['events_hit']}"
        f"/{b['total_events']}"
        f" Delay={b['mean_delay_samples']:.2f}"
    )

    print(
        f"Step12 BASE3 F1={baseline:.4f}"
    )

    print(
        "Step12 improvement vs BASE3:",
        f"{b['f1_without_pa'] - baseline:+.4f}",
    )

    print(
        "Historical Step6 AE F1=0.7494"
    )

    print(
        "Difference vs Step6:",
        f"{b['f1_without_pa'] - 0.749403:+.4f}"
    )

    print(
        "(Different internal training protocol)"
    )

    print(
        "Output:", OUT
    )

    print(
        "Elapsed:",
        round(time.time() - tic, 1),
        "seconds",
    )

    print(
        "TEST NOT USED"
    )


if __name__ == "__main__":
    main()
