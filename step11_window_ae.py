
# -*- coding: utf-8 -*-
"""
SKAB STEP 11 - WINDOW AUTOENCODER
Validation ONLY / Test 데이터 사용 금지

목적:
1. Window 길이 16 / 32 / 64 비교
2. Latent Dimension 8 / 16 비교
3. Raw / Mean30 비교
4. Validation F1 Without PA 기준 최종 선정
5. F1, Precision, Recall, AUPRC 평가
6. With PA / Without PA 모두 평가
7. 그룹별 FPR, 이벤트 탐지 지연 분석

설치:
pip install numpy pandas torch scikit-learn matplotlib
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
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================================
# 1. 경로 및 기본 설정
# ==========================================================

ROOT = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master"
)

DATA = ROOT / "data"

MANIFEST = (
    ROOT / "skab_step2_results"
    / "01_split_manifest.csv"
)

OUT = ROOT / "skab_step11_window_ae_results"


# ==========================================================
# 2. 실험 설정
# ==========================================================

FEATURES = [
    "Volume Flow RateRMS",
    "Temperature",
    "Thermocouple",
]

WINDOWS = [16, 32, 64]

LATENTS = [8, 16]

SMOOTHING = {
    "raw": 1,
    "mean_30": 30,
}

SEED = 42

EPOCHS = 35
PATIENCE = 6
BATCH_SIZE = 256

LR = 0.001
MIN_DELTA = 1e-6

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==========================================================
# 3. PPT 다크 네이비 테마
# ==========================================================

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

    available_fonts = {
        f.name
        for f in font_manager.fontManager.ttflist
    }

    if "Malgun Gothic" in available_fonts:
        plt.rcParams["font.family"] = "Malgun Gothic"

except Exception:
    pass


# ==========================================================
# 4. Random Seed
# ==========================================================

def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================================
# 5. 기존 파일 분할 불러오기
# ==========================================================

def load_files():

    mf = pd.read_csv(
        MANIFEST,
        encoding="utf-8-sig",
    )

    required = {
        "file",
        "split",
        "group",
        "rows",
        "anomaly_rows",
    }

    if not required.issubset(mf.columns):
        raise ValueError(
            f"Manifest 열 누락: "
            f"{required - set(mf.columns)}"
        )

    counts = (
        mf.groupby("split")
        .size()
        .to_dict()
    )

    expected = [21, 7, 7]

    actual = [
        counts.get(z, 0)
        for z in ("train", "validation", "test")
    ]

    if actual != expected:
        raise ValueError(
            f"21/7/7 분할이 아닙니다: {counts}"
        )

    files = []

    for r in mf.itertuples(index=False):

        # Test 데이터는 절대로 읽지 않음
        if r.split == "test":
            continue

        relative = (
            str(r.file)
            .replace("\\", "/")
            .lstrip("/")
        )

        if ".." in Path(relative).parts:
            raise ValueError(
                f"잘못된 파일명: {relative}"
            )

        df = pd.read_csv(
            DATA / relative,
            sep=";",
        )

        x = (
            df[FEATURES]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
            .to_numpy(np.float32)
        )

        if not np.isfinite(x).all():
            raise ValueError(
                f"NaN/Inf 발견: {relative}"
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
                f"이상 라벨 누락: {relative}"
            )

        if not np.isin(y, [0, 1]).all():
            raise ValueError(
                f"0/1 이외 라벨 발견: {relative}"
            )

        if (
            len(x) != int(r.rows)
            or int(y.sum()) != int(r.anomaly_rows)
        ):
            raise ValueError(
                f"Manifest 불일치: {relative}"
            )

        files.append({
            "file": relative,
            "group": str(r.group),
            "split": str(r.split),
            "x": x,
            "y": y,
        })

    return files


# ==========================================================
# 6. Train 내부 정상 Holdout 분리
# ==========================================================

def pick_internal_holdout(train_files):

    """
    Early Stopping을 위한 내부 정상 검증.

    Train 파일 중 other, valve1, valve2에서
    각각 1개 파일을 분리.

    Validation 외부 7개 파일은
    Early Stopping에 사용하지 않음.
    """

    rng = np.random.default_rng(SEED)

    held = []

    for group in ("other", "valve1", "valve2"):

        candidates = sorted([
            f["file"]
            for f in train_files
            if f["group"] == group
        ])

        if candidates:
            held.append(
                str(rng.choice(candidates))
            )

    train_fit = [
        f
        for f in train_files
        if f["file"] not in held
    ]

    holdout = [
        f
        for f in train_files
        if f["file"] in held
    ]

    if not train_fit or not holdout:
        raise ValueError(
            "내부 Holdout 분할 실패"
        )

    return train_fit, holdout


# ==========================================================
# 7. 정상 데이터만 학습 Window 생성
# ==========================================================

def normal_windows(file_list, scaler, length):

    """
    반드시 연속된 정상 구간 내부에서만
    길이 L의 학습 Window를 생성.

    이상 구간을 가로지르는 Window 금지.
    파일 경계를 가로지르는 Window 금지.
    """

    blocks = []

    for f in file_list:

        y = f["y"]

        mask = (
            y == 0
        ).astype(int)

        edges = np.diff(
            np.r_[0, mask, 0]
        )

        starts = np.flatnonzero(
            edges == 1
        )

        ends = np.flatnonzero(
            edges == -1
        )

        x = (
            scaler
            .transform(f["x"])
            .astype(np.float32)
        )

        for a, b in zip(starts, ends):

            if b - a < length:
                continue

            segment = x[a:b]

            w = (
                np.lib.stride_tricks
                .sliding_window_view(
                    segment,
                    window_shape=length,
                    axis=0,
                )
                .transpose(0, 2, 1)
                .copy()
            )

            blocks.append(w)

    if not blocks:
        raise ValueError(
            f"길이 {length}의 정상 Window 없음"
        )

    return (
        np.concatenate(blocks)
        .astype(np.float32)
    )


# ==========================================================
# 8. Validation용 Causal Window
# ==========================================================

def causal_windows(x, length):

    """
    시점 t에서 과거 L-1개와 현재값만 사용.

    파일 시작 부분은 첫 관측값 반복 패딩.

    미래 데이터 사용 없음.
    """

    if not len(x):
        return np.empty(
            (0, length, len(FEATURES)),
            dtype=np.float32,
        )

    padding = np.repeat(
        x[:1],
        length - 1,
        axis=0,
    )

    padded = np.concatenate(
        [padding, x],
        axis=0,
    )

    windows = (
        np.lib.stride_tricks
        .sliding_window_view(
            padded,
            window_shape=length,
            axis=0,
        )
        .transpose(0, 2, 1)
        .copy()
    )

    return windows.astype(np.float32)


# ==========================================================
# 9. Window Autoencoder 구조
# ==========================================================

class WindowAE(nn.Module):

    def __init__(self, length, latent):

        super().__init__()

        self.length = length
        self.features = len(FEATURES)

        input_dim = (
            length * self.features
        )

        self.net = nn.Sequential(

            nn.Linear(input_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, latent),

            # Decoder
            nn.Linear(latent, 64),
            nn.ReLU(),

            nn.Linear(64, 128),
            nn.ReLU(),

            nn.Linear(128, input_dim),
        )

    def forward(self, w):

        flattened = w.flatten(1)

        reconstructed = self.net(flattened)

        return reconstructed.reshape_as(w)


# ==========================================================
# 10. Autoencoder 학습
# ==========================================================

def train_ae(length, latent, train_w, hold_w):

    seed_everything(
        SEED + length * 100 + latent
    )

    model = WindowAE(
        length,
        latent,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    criterion = nn.MSELoss()

    gen = (
        torch.Generator()
        .manual_seed(SEED)
    )

    train_loader = DataLoader(

        TensorDataset(
            torch.from_numpy(train_w)
        ),

        batch_size=BATCH_SIZE,
        shuffle=True,

        generator=gen,
    )

    hold_loader = DataLoader(

        TensorDataset(
            torch.from_numpy(hold_w)
        ),

        batch_size=BATCH_SIZE * 2,
        shuffle=False,
    )

    best_loss = float("inf")
    best_state = None

    best_epoch = 0
    no_gain = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        # ------------------------------
        # Train
        # ------------------------------

        model.train()

        running = 0.0

        for (xb,) in train_loader:

            xb = xb.to(DEVICE)

            optimizer.zero_grad()

            recon = model(xb)

            loss = criterion(recon, xb)

            loss.backward()

            optimizer.step()

            running += (
                float(loss.item()) * len(xb)
            )

        train_loss = (
            running / len(train_w)
        )

        # ------------------------------
        # Internal normal holdout
        # ------------------------------

        model.eval()

        running = 0.0

        with torch.no_grad():

            for (xb,) in hold_loader:

                xb = xb.to(DEVICE)

                recon = model(xb)

                loss = criterion(recon, xb)

                running += (
                    float(loss.item()) * len(xb)
                )

        hold_loss = (
            running / len(hold_w)
        )

        history.append({
            "window": length,
            "latent": latent,
            "epoch": epoch,

            "train_mse": train_loss,
            "normal_holdout_mse": hold_loss,
        })

        if epoch == 1 or epoch % 5 == 0:

            print(
                f"  Epoch {epoch:02d}"
                f" | Train={train_loss:.6f}"
                f" | Holdout={hold_loss:.6f}",
                flush=True,
            )

        # ------------------------------
        # Best epoch 저장
        # ------------------------------

        if hold_loss < best_loss - MIN_DELTA:

            best_loss = hold_loss
            best_epoch = epoch

            best_state = deepcopy(
                model.state_dict()
            )

            no_gain = 0

        else:

            no_gain += 1

        if no_gain >= PATIENCE:

            print(
                "  Early Stopping"
                f" (Best Epoch={best_epoch})",
                flush=True,
            )

            break

    model.load_state_dict(best_state)

    return (
        model,
        best_epoch,
        best_loss,
        history,
    )


# ==========================================================
# 11. Validation 이상 점수 계산
# ==========================================================

def validation_scores(
    model,
    val_files,
    scaler,
    length,
):

    """
    전체 Window를 복원하되,
    이상 점수는 마지막 시점의
    3센서 재구성 MSE만 사용.

    따라서 Validation의 각 시점마다
    정확히 하나의 이상 점수가 생성됨.
    """

    model.eval()

    scores = []

    with torch.no_grad():

        for f in val_files:

            x = (
                scaler
                .transform(f["x"])
                .astype(np.float32)
            )

            windows = causal_windows(
                x,
                length,
            )

            loader = DataLoader(

                TensorDataset(
                    torch.from_numpy(windows)
                ),

                batch_size=BATCH_SIZE * 2,
                shuffle=False,
            )

            pieces = []

            for (xb,) in loader:

                xb = xb.to(DEVICE)

                recon = model(xb)

                last_mse = (

                    (
                        recon[:, -1, :]
                        - xb[:, -1, :]
                    ) ** 2

                ).mean(dim=1)

                pieces.append(
                    last_mse.cpu().numpy()
                )

            scores.append(
                np.concatenate(pieces)
            )

    return scores


# ==========================================================
# 12. Raw / Mean30 처리
# ==========================================================

def smooth_by_file(raw, win):

    """
    이동평균은 파일별로 계산.
    다른 파일의 점수를 섞지 않음.
    """

    return [

        pd.Series(s)
        .rolling(
            win,
            min_periods=1,
        )
        .mean()
        .to_numpy()

        for s in raw
    ]


# ==========================================================
# 13. Validation F1 기준 Threshold 선택
# ==========================================================

def best_threshold(y, scores):

    p, r, t = precision_recall_curve(
        y,
        scores,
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
            f1.max(),
            atol=1e-12,
            rtol=1e-9,
        )
    )

    # F1 동률이면 Precision이 높은 기준 선택
    chosen = max(

        candidates,

        key=lambda k: (
            float(p[k]),
            float(t[k]),
        )
    )

    return float(t[chosen])


# ==========================================================
# 14. 성능지표 계산
# ==========================================================

def calc(y, pred):

    p, r, f, _ = (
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
        "f1": float(f),
        "precision": float(p),
        "recall": float(r),

        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),

        "FPR": (
            float(fp / (fp + tn))
            if fp + tn
            else 0.0
        ),
    }


# ==========================================================
# 15. Point Adjustment
# ==========================================================

def point_adjust(val_files, pred):

    """
    각 실제 이상 구간에서
    한 번이라도 탐지했으면
    해당 구간의 예측을 1로 보정.

    평가용 보정이며,
    실제 탐지 알고리즘에는 적용하지 않음.
    """

    out = []
    offset = 0

    for f in val_files:

        y = f["y"]

        pp = pred[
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

        for a, b in zip(starts, ends):

            if pp[a:b].any():
                pp[a:b] = 1

        out.append(pp)

    return np.concatenate(out)


# ==========================================================
# 16. 이상 이벤트 탐지 지연
# ==========================================================

def events(val_files, pred):

    delays = []

    total = 0
    hit = 0
    offset = 0

    for f in val_files:

        y = f["y"]

        pp = pred[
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

            detected = np.flatnonzero(
                pp[a:b]
            )

            if len(detected):

                hit += 1

                delays.append(
                    int(detected[0])
                )

    return {

        "events_hit": hit,
        "total_events": total,

        "mean_delay_samples": (
            float(np.mean(delays))
            if delays
            else float("nan")
        ),
    }


# ==========================================================
# 17. 그룹별 성능 분석
# ==========================================================

def group_metrics(val_files, pred):

    offset = 0
    blocks = []

    for f in val_files:

        n = len(f["y"])

        m = calc(

            f["y"],

            pred[
                offset:offset + n
            ],
        )

        blocks.append({
            "group": f["group"],
            "file": f["file"],
            **m,
        })

        offset += n

    files = pd.DataFrame(blocks)

    files.to_csv(

        OUT / "04_best_by_file.csv",

        index=False,
        encoding="utf-8-sig",
    )

    grouped = []

    for group, sub in files.groupby("group"):

        tp, fp, fn, tn = [

            int(sub[key].sum())

            for key in (
                "TP", "FP", "FN", "TN"
            )
        ]

        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)

        F1 = (
            2 * P * R
            / max(P + R, 1e-15)
        )

        FPR = (
            fp / max(fp + tn, 1)
        )

        grouped.append({
            "group": group,

            "F1": F1,
            "precision": P,
            "recall": R,
            "FPR": FPR,

            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        })

    g = pd.DataFrame(grouped)

    g.to_csv(

        OUT / "03_best_by_group.csv",

        index=False,
        encoding="utf-8-sig",
    )

    return g


# ==========================================================
# 18. 그림 저장 함수
# ==========================================================

def save_plot(fig, name):

    fig.tight_layout()

    fig.savefig(

        OUT / (name + ".png"),

        dpi=220,

        bbox_inches="tight",
        facecolor=BG,
    )

    plt.close(fig)


# ==========================================================
# 19. 결과 그래프 생성
# ==========================================================

def plot_results(
    table,
    best,
    y,
    score,
    histories,
    grouped,
):

    # --------------------------------------
    # 그림 01: 후보별 Validation F1
    # --------------------------------------

    pivot = table.pivot(

        index="model",
        columns="mode",

        values="f1_without_pa",
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    xx = np.arange(len(pivot))

    for j, mode in enumerate(
        ("raw", "mean_30")
    ):

        ax.bar(

            xx + (j - 0.5) * 0.36,

            pivot[mode],

            0.35,

            label=mode,

            color=(
                CYAN if j == 0
                else TEAL
            ),
        )

    ax.set_xticks(
        xx,
        pivot.index,
    )

    ax.set_ylim(0, 1.0)

    ax.set_ylabel(
        "Validation F1 (Without PA)"
    )

    ax.set_title(
        "Window AE: Validation F1 by Configuration"
    )

    ax.legend(
        facecolor=PANEL,
        labelcolor=FG,
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    save_plot(
        fig,
        "01_window_ae_candidates",
    )

    # --------------------------------------
    # 그림 02: PR Curve
    # --------------------------------------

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

        r, p,

        color=CYAN,
        linewidth=2,

        label=f"Window AE AP={ap:.4f}",
    )

    ax.axhline(

        y.mean(),

        color=ORANGE,
        linestyle="--",

        label=f"Random AP={y.mean():.3f}",
    )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),

        xlabel="Recall",
        ylabel="Precision",

        title="Window AE: Validation PR Curve",
    )

    ax.grid(alpha=0.2)

    ax.legend(
        facecolor=PANEL,
        labelcolor=FG,
    )

    save_plot(
        fig,
        "02_window_ae_pr_curve",
    )

    # --------------------------------------
    # 그림 03: Threshold별 F1
    # --------------------------------------

    f1_scores = (

        2 * p[:-1] * r[:-1]

        / np.maximum(
            p[:-1] + r[:-1],
            1e-15,
        )
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.plot(

        thresholds,
        f1_scores,

        color=TEAL,
    )

    ax.axvline(

        best["threshold"],

        color=ORANGE,
        linestyle="--",

        label=(
            f"Best={best['threshold']:.6g}"
        ),
    )

    ax.set(

        xlabel="Last-step reconstruction MSE threshold",

        ylabel="F1 Without PA",

        title="Window AE: Validation F1 vs Threshold",

        ylim=(0, 1),
    )

    xmax = max(

        float(
            np.quantile(thresholds, 0.98)
        ),

        float(best["threshold"]),
    )

    if xmax > thresholds.min():

        ax.set_xlim(

            float(thresholds.min()),

            xmax * 1.05,
        )

    ax.grid(alpha=0.2)

    ax.legend(
        facecolor=PANEL,
        labelcolor=FG,
    )

    save_plot(
        fig,
        "03_window_ae_threshold",
    )

    # --------------------------------------
    # 그림 04: 기존 모델과 F1 비교
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    labels = [
        "IF (Step2)",
        "GMM (Step10)",
        "AE (Step6)",
        "Window AE (Step11)",
    ]

    values = [
        0.546066,
        0.6910,
        0.749403,

        best["f1_without_pa"],
    ]

    bars = ax.bar(

        labels,
        values,

        color=[
            "#548CF4",
            ORANGE,
            "#8BC6D9",
            TEAL,
        ],
    )

    for bar in bars:

        ax.text(

            bar.get_x()
            + bar.get_width() / 2,

            bar.get_height() + 0.015,

            f"{bar.get_height():.4f}",

            ha="center",
            color=FG,
            fontweight="bold",
        )

    ax.set_ylim(0, 1.05)

    ax.set_title(
        "Validation F1: Existing Models vs Window AE"
    )

    ax.set_ylabel(
        "F1 Without PA"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    save_plot(
        fig,
        "04_window_ae_vs_existing",
    )

    # --------------------------------------
    # 그림 05: 학습 곡선
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    h = pd.DataFrame(histories)

    for (w, z), sub in h.groupby(
        ["window", "latent"]
    ):

        ax.plot(

            sub["epoch"],

            sub["normal_holdout_mse"],

            label=f"W{w} Z{z}",
        )

    ax.set(

        xlabel="Epoch",

        ylabel="Internal normal-only holdout MSE",

        title="Window AE: Internal Holdout Learning Curves",
    )

    ax.grid(alpha=0.2)

    ax.legend(

        facecolor=PANEL,
        labelcolor=FG,

        fontsize=9,
    )

    save_plot(
        fig,
        "05_window_ae_training_curves",
    )

    # --------------------------------------
    # 그림 06: 그룹별 FPR / Recall
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    xx = np.arange(len(grouped))

    ax.bar(

        xx - 0.18,

        grouped["FPR"] * 100,

        0.35,

        color=ORANGE,
        label="FPR",
    )

    ax.bar(

        xx + 0.18,

        grouped["recall"] * 100,

        0.35,

        color=TEAL,
        label="Recall",
    )

    ax.set_xticks(
        xx,
        grouped["group"],
    )

    ax.set_ylim(0, 105)

    ax.set_ylabel(
        "Percent (%)"
    )

    ax.set_title(
        "Window AE: Validation Group FPR / Recall"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.legend(
        facecolor=PANEL,
        labelcolor=FG,
    )

    save_plot(
        fig,
        "06_window_ae_group_metrics",
    )


# ==========================================================
# 20. 전체 실험 실행
# ==========================================================

def main():

    start_time = time.time()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_everything(SEED)

    if DEVICE.type == "cpu":

        torch.set_num_threads(

            min(
                4,
                torch.get_num_threads(),
            )
        )

    print("=" * 70)

    print(
        "STEP 11 | CAUSAL WINDOW AUTOENCODER"
    )

    print(
        "Validation ONLY"
    )

    print(
        f"Device={DEVICE}"
        f" | Windows={WINDOWS}"
        f" | Latents={LATENTS}"
    )

    print(
        "Normal windows only"
        " / Internal holdout by file"
        " / Test NOT read"
    )

    print("=" * 70)

    # --------------------------------------
    # 데이터 불러오기
    # --------------------------------------

    files = load_files()

    train = [
        f
        for f in files
        if f["split"] == "train"
    ]

    val = [
        f
        for f in files
        if f["split"] == "validation"
    ]

    fit_files, held_files = (
        pick_internal_holdout(train)
    )

    print(
        "Internal holdout files:",
        [f["file"] for f in held_files],
    )

    # StandardScaler는 실제 학습 파일의
    # 정상 표본에만 적합

    train_normal = np.concatenate([

        f["x"][f["y"] == 0]

        for f in fit_files
    ])

    scaler = StandardScaler().fit(
        train_normal
    )

    y = np.concatenate([
        f["y"]
        for f in val
    ])

    print(
        f"Train files={len(train)}"
        f" | Validation files={len(val)}"
        f" | Val points={len(y)}"
        f" | Anomalies={sum(y)}"
    )

    all_rows = []
    histories = []

    best_pack = None

    # --------------------------------------
    # Window 길이 탐색
    # --------------------------------------

    for length in WINDOWS:

        train_w = normal_windows(
            fit_files,
            scaler,
            length,
        )

        hold_w = normal_windows(
            held_files,
            scaler,
            length,
        )

        print()

        print(
            f"WINDOW={length}"
            f" | Train normal windows={len(train_w)}"
            f" | Holdout windows={len(hold_w)}",
            flush=True,
        )

        # ----------------------------------
        # Latent 차원 탐색
        # ----------------------------------

        for latent in LATENTS:

            key = (
                f"W{length}_Z{latent}"
            )

            print()
            print(
                "Training", key,
                flush=True,
            )

            model, best_epoch, hold_loss, log = (
                train_ae(
                    length,
                    latent,
                    train_w,
                    hold_w,
                )
            )

            histories.extend(log)

            # Validation 점수
            raw = validation_scores(
                model,
                val,
                scaler,
                length,
            )

            # ------------------------------
            # Raw / Mean30 비교
            # ------------------------------

            for mode, win in SMOOTHING.items():

                scores = np.concatenate(

                    smooth_by_file(
                        raw,
                        win,
                    )
                )

                threshold = best_threshold(
                    y,
                    scores,
                )

                pred = (
                    scores >= threshold
                ).astype(int)

                m = calc(
                    y,
                    pred,
                )

                pa = calc(

                    y,

                    point_adjust(
                        val,
                        pred,
                    ),
                )

                event = events(
                    val,
                    pred,
                )

                row = {

                    "model": key,

                    "window": length,
                    "latent": latent,

                    "mode": mode,

                    "threshold": threshold,

                    "best_epoch": best_epoch,
                    "holdout_mse": hold_loss,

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

                    "precision_with_pa": (
                        pa["precision"]
                    ),

                    "recall_with_pa": pa["recall"],

                    "TP": m["TP"],
                    "FP": m["FP"],
                    "FN": m["FN"],
                    "TN": m["TN"],

                    "FPR": m["FPR"],

                    **event,
                }

                all_rows.append(row)

                print(

                    f"  {mode:7s}"

                    f" F1={m['f1']:.4f}"

                    f" P={m['precision']:.4f}"

                    f" R={m['recall']:.4f}"

                    f" AP={row['auprc_ap']:.4f}"

                    f" FP={m['FP']}"

                    f" FN={m['FN']}"

                    f" PA_F1={pa['f1']:.4f}",

                    flush=True,
                )

                # --------------------------
                # 최적 모델 선정
                # --------------------------

                better = (

                    best_pack is None

                    or (

                        row["f1_without_pa"],
                        row["auprc_ap"],
                        -row["FP"]

                    ) > (

                        best_pack["row"]["f1_without_pa"],
                        best_pack["row"]["auprc_ap"],
                        -best_pack["row"]["FP"]

                    )
                )

                if better:

                    best_pack = {

                        "row": row.copy(),

                        "state_dict": deepcopy(
                            model.state_dict()
                        ),

                        "scores": scores.copy(),
                        "pred": pred.copy(),

                        "length": length,
                        "latent": latent,
                    }

            del model

    if best_pack is None:
        raise RuntimeError(
            "모델 학습 실패"
        )

    # --------------------------------------
    # 결과 CSV 저장
    # --------------------------------------

    table = (

        pd.DataFrame(all_rows)

        .sort_values(
            "f1_without_pa",
            ascending=False,
        )
    )

    table.to_csv(

        OUT / "01_window_ae_candidates.csv",

        index=False,
        encoding="utf-8-sig",
    )

    best = best_pack["row"]

    pd.DataFrame([best]).to_csv(

        OUT / "02_best_validation.csv",

        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(histories).to_csv(

        OUT / "05_training_history.csv",

        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------
    # 최종 선정 모델 그룹별 성능
    # --------------------------------------

    group = group_metrics(

        val,

        best_pack["pred"],
    )

    # --------------------------------------
    # 모델 저장
    # --------------------------------------

    torch.save({

        "state_dict": best_pack["state_dict"],

        "window": best_pack["length"],
        "latent": best_pack["latent"],

        "features": FEATURES,

        "threshold": best["threshold"],
        "mode": best["mode"],

        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,

        "selection": "Validation F1 Without PA",

        "test_used": False,

    }, OUT / "07_best_window_ae.pth")

    # --------------------------------------
    # 그래프 생성
    # --------------------------------------

    plot_results(

        table,
        best,
        y,

        best_pack["scores"],

        histories,
        group,
    )

    # --------------------------------------
    # 요약 저장
    # --------------------------------------

    summary = {

        "best": best,

        "validation_points": len(y),

        "validation_anomalies": int(
            y.sum()
        ),

        "internal_holdout_files": [
            f["file"]
            for f in held_files
        ],

        "test_used": False,

        "note": (

            "Scores use last-step reconstruction MSE "
            "from causal windows. "

            "First L-1 points are left-padded "
            "with first observation. "

            "No training window crosses file "
            "or anomaly boundaries."
        ),
    }

    (
        OUT / "00_summary.json"
    ).write_text(

        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),

        encoding="utf-8",
    )

    # --------------------------------------
    # 콘솔 최종 출력
    # --------------------------------------

    print()
    print("=" * 70)

    print(
        "STEP11 FINISHED | VALIDATION ONLY"
    )

    print(

        "Best",

        best["model"],
        best["mode"],

        "Threshold",

        f"{best['threshold']:.8g}",
    )

    print(

        f"WITHOUT PA:"

        f" F1={best['f1_without_pa']:.4f}"

        f" P={best['precision']:.4f}"

        f" R={best['recall']:.4f}"

        f" AP={best['auprc_ap']:.4f}",
    )

    print(

        f"WITH PA:"

        f" F1={best['f1_with_pa']:.4f}"

        f" P={best['precision_with_pa']:.4f}"

        f" R={best['recall_with_pa']:.4f}",
    )

    print(

        f"FP={best['FP']}"

        f" FN={best['FN']}"

        f" Hits={best['events_hit']}"
        f"/{best['total_events']}"

        f" Delay={best['mean_delay_samples']:.2f} samples",
    )

    print(

        "vs existing AE F1 0.7494:",

        f"{best['f1_without_pa'] - 0.749403:+.4f}",
    )

    print(
        "Elapsed seconds:",
        round(
            time.time() - start_time,
            1,
        ),
    )

    print(
        "Output:", OUT
    )

    print(
        "TEST NOT USED"
    )


if __name__ == "__main__":
    main()
