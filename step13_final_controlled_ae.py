
# -*- coding: utf-8 -*-
"""
SKAB STEP13
시간 특징 입력 + 원래 센서 3개의 복원 오차 평가

설치:
pip install numpy pandas torch scikit-learn matplotlib

Test 데이터는 읽지 않습니다.
"""

from pathlib import Path
from copy import deepcopy
import json
import random
import os

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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


# ==========================================
# 1. 경로 및 실험 설정
# ==========================================

ROOT = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master"
)

DATA = ROOT / "data"

MANIFEST = (
    ROOT / "skab_step2_results"
    / "01_split_manifest.csv"
)

OUT = ROOT / "skab_step13_results"

SENSORS = [
    "Volume Flow RateRMS",
    "Temperature",
    "Thermocouple",
]

SPECS = [
    "BASE3",
    "DELTA5",
    "ROLL15",
    "COMBINED",
]

SEEDS = [42, 123]

MAX_CONTEXT = 15

BATCH = 256
EPOCHS = 50
PATIENCE = 7
LR = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==========================================
# 2. 그래프 색상
# ==========================================

BG = "#050A12"
PANEL = "#102536"
WHITE = "#EAF2FC"
BLUE = "#16B9F2"
TEAL = "#20C4B6"
ORANGE = "#F4A74D"

plt.rcParams.update({
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.facecolor": PANEL,
    "text.color": WHITE,
    "axes.titlecolor": WHITE,
    "axes.labelcolor": WHITE,
    "xtick.color": WHITE,
    "ytick.color": WHITE,
    "axes.edgecolor": "#37536B",
    "axes.unicode_minus": False,
})

try:
    from matplotlib.font_manager import fontManager

    available = {
        f.name for f in fontManager.ttflist
    }

    if "Malgun Gothic" in available:
        plt.rcParams["font.family"] = "Malgun Gothic"

except Exception:
    pass


# ==========================================
# 3. Random Seed
# ==========================================

def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 4. Train / Validation 파일 읽기
# ==========================================

def load_data():

    mf = pd.read_csv(
        MANIFEST,
        encoding="utf-8-sig",
    )

    required = {
        "file", "split", "group",
        "rows", "anomaly_rows",
    }

    if not required.issubset(mf.columns):
        raise ValueError(
            "Manifest 컬럼이 부족합니다."
        )

    counts = mf.groupby("split").size().to_dict()

    actual = [
        counts.get(k, 0)
        for k in ("train", "validation", "test")
    ]

    if actual != [21, 7, 7]:
        raise ValueError(
            f"분할 오류: {counts}"
        )

    if mf["file"].duplicated().any():
        raise ValueError(
            "Manifest에 중복 파일이 있습니다."
        )

    records = []

    for r in mf.itertuples(index=False):

        if r.split == "test":
            continue

        rel = (
            str(r.file)
            .replace("\\", "/")
            .lstrip("/")
        )

        if ".." in Path(rel).parts:
            raise ValueError(
                "비정상 경로: " + rel
            )

        df = pd.read_csv(
            DATA / rel,
            sep=";",
        )

        x = (
            df[SENSORS]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(np.float64)
        )

        if "anomaly" in df.columns:
            y = pd.to_numeric(
                df["anomaly"],
                errors="raise",
            ).to_numpy(np.int64)

        elif str(r.group) == "anomaly-free":
            y = np.zeros(
                len(df),
                dtype=np.int64,
            )

        else:
            raise ValueError(
                "이상 라벨 누락: " + rel
            )

        if (
            not np.isfinite(x).all()
            or not np.isin(y, [0, 1]).all()
        ):
            raise ValueError(
                "잘못된 데이터: " + rel
            )

        if (
            len(x) != int(r.rows)
            or int(y.sum()) != int(r.anomaly_rows)
        ):
            raise ValueError(
                "Manifest 불일치: " + rel
            )

        # 현재 및 과거 15시점이 모두 정상인지 확인.
        # 학습 표본 선택에만 사용.
        clean = (
            pd.Series(y)
            .rolling(
                MAX_CONTEXT + 1,
                min_periods=1,
            )
            .max()
            .to_numpy() == 0
        )

        records.append({
            "file": rel,
            "group": str(r.group),
            "split": str(r.split),
            "x": x,
            "y": y,
            "clean": clean,
        })

    train = [
        f for f in records
        if f["split"] == "train"
    ]

    val = [
        f for f in records
        if f["split"] == "validation"
    ]

    return train, val


# ==========================================
# 5. 과거 시간 특징 생성
# ==========================================

def make_features(x, spec):

    parts = [x]
    t = np.arange(len(x))

    if spec in ("DELTA5", "COMBINED"):

        past5 = x[
            np.maximum(t - 5, 0)
        ]

        parts.append(
            x - past5
        )

    if spec == "COMBINED":

        past15 = x[
            np.maximum(t - 15, 0)
        ]

        parts.append(
            x - past15
        )

    if spec in ("ROLL15", "COMBINED"):

        series = pd.DataFrame(x)

        mean15 = (
            series
            .rolling(15, min_periods=1)
            .mean()
            .to_numpy()
        )

        std15 = (
            series
            .rolling(15, min_periods=1)
            .std(ddof=0)
            .fillna(0)
            .to_numpy()
        )

        parts.extend([
            mean15,
            std15,
        ])

    return (
        np.concatenate(parts, axis=1)
        .astype(np.float32)
    )


# ==========================================
# 6. AE 32-16-B3 구조
# ==========================================

class AE(nn.Module):

    def __init__(self, d):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(d, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 3),

            nn.Linear(3, 16),
            nn.ReLU(),

            nn.Linear(16, 32),
            nn.ReLU(),

            nn.Linear(32, d),
        )

    def forward(self, x):

        return self.net(x)


# ==========================================
# 7. 학습 및 Early Stopping
# ==========================================

def fit_ae(xtrain, fit_idx, hold_idx, seed):

    seed_all(seed)

    tr = torch.from_numpy(
        xtrain[fit_idx].astype(np.float32)
    )

    ho = torch.from_numpy(
        xtrain[hold_idx].astype(np.float32)
    )

    loader = DataLoader(
        TensorDataset(tr),
        batch_size=BATCH,
        shuffle=True,
        generator=(
            torch.Generator().manual_seed(seed)
        ),
    )

    model = AE(
        xtrain.shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    best_loss = float("inf")
    best_epoch = 0
    strikes = 0
    best_state = None

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()
        train_sum = 0.0

        for (xb,) in loader:

            xb = xb.to(DEVICE)

            optimizer.zero_grad(
                set_to_none=True
            )

            recon = model(xb)

            loss = (
                (recon - xb) ** 2
            ).mean()

            loss.backward()
            optimizer.step()

            train_sum += (
                loss.item() * len(xb)
            )

        model.eval()
        hold_sum = 0.0

        with torch.no_grad():

            for i in range(0, len(ho), 2048):

                xb = ho[
                    i:i+2048
                ].to(DEVICE)

                recon = model(xb)

                loss = (
                    (recon - xb) ** 2
                ).mean()

                hold_sum += (
                    loss.item() * len(xb)
                )

        hold_loss = (
            hold_sum / len(ho)
        )

        history.append({
            "epoch": epoch,
            "train_mse": (
                train_sum / len(tr)
            ),
            "holdout_mse": hold_loss,
        })

        if hold_loss < best_loss - 1e-8:

            best_loss = hold_loss
            best_epoch = epoch

            best_state = deepcopy(
                model.state_dict()
            )

            strikes = 0

        else:
            strikes += 1

        if strikes >= PATIENCE:
            break

    model.load_state_dict(best_state)

    return model, best_epoch, history


# ==========================================
# 8. 이상 점수 두 가지 계산
# ==========================================

@torch.no_grad()
def get_scores(model, val_files, scaler):

    model.eval()

    scores = []

    for f in val_files:

        z = (
            scaler.transform(f["features"])
            .astype(np.float32)
        )

        score3 = []
        score_all = []

        for i in range(0, len(z), 2048):

            xb = torch.from_numpy(
                z[i:i+2048]
            ).to(DEVICE)

            recon = model(xb)

            diff = (
                recon - xb
            ) ** 2

            # 실험 핵심:
            # 첫 3개 원래 센서만 사용
            sensor_error = (
                diff[:, :3].mean(dim=1)
            )

            # Step12 방식과 비교:
            # 전체 특징의 오차 사용
            all_error = (
                diff.mean(dim=1)
            )

            score3.append(
                sensor_error.cpu().numpy()
            )

            score_all.append(
                all_error.cpu().numpy()
            )

        scores.append({
            "sensor3": np.concatenate(score3),
            "all": np.concatenate(score_all),
        })

    return scores


# ==========================================
# 9. Validation Threshold 선택
# ==========================================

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
            f1.max(),
            atol=1e-12,
            rtol=1e-9,
        )
    )

    idx = max(
        candidates,
        key=lambda k: (
            p[k],
            thresholds[k],
        )
    )

    return float(
        thresholds[idx]
    )


# ==========================================
# 10. 기본 성능지표
# ==========================================

def metrics(y, pred):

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


# ==========================================
# 11. PA 및 이벤트 탐지 지연
# ==========================================

def pa_and_events(val, pred):

    adjusted = pred.copy()

    offset = 0
    hits = 0
    total_events = 0
    delays = []

    for f in val:

        y = f["y"]

        p = pred[
            offset:offset+len(y)
        ]

        pa = adjusted[
            offset:offset+len(y)
        ]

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

            total_events += 1

            detected = np.flatnonzero(
                p[a:b] == 1
            )

            if len(detected):

                hits += 1

                delays.append(
                    int(detected[0])
                )

                pa[a:b] = 1

        offset += len(y)

    mean_delay = (
        float(np.mean(delays))
        if delays
        else np.nan
    )

    return (
        adjusted,
        hits,
        total_events,
        mean_delay,
    )


# ==========================================
# 12. 파일별·그룹별 오류 분석
# ==========================================

def group_report(val, pred):

    rows = []
    offset = 0

    for f in val:

        n = len(f["y"])

        result = metrics(
            f["y"],
            pred[offset:offset+n],
        )

        rows.append({
            "file": f["file"],
            "group": f["group"],
            **result,
        })

        offset += n

    file_df = pd.DataFrame(rows)

    file_df.to_csv(
        OUT / "05_best_sensor3_by_file.csv",
        index=False,
        encoding="utf-8-sig",
    )

    group_rows = []

    for group, d in file_df.groupby("group"):

        tp, fp, fn, tn = [
            int(d[k].sum())
            for k in ("TP", "FP", "FN", "TN")
        ]

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)

        f1 = (
            2 * precision * recall
            / max(precision + recall, 1e-15)
        )

        group_rows.append({
            "group": group,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "FPR": fp / max(fp + tn, 1),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        })

    pd.DataFrame(group_rows).to_csv(
        OUT / "06_best_sensor3_by_group.csv",
        index=False,
        encoding="utf-8-sig",
    )


# ==========================================
# 13. 다크 네이비 그래프 생성
# ==========================================

def create_plots(table):

    summary = (
        table.groupby(
            ["feature_set", "score_type", "smoothing"],
            as_index=False,
        )
        .agg(
            mean_f1=("f1", "mean"),
            std_f1=("f1", "std"),
            mean_ap=("AUPRC", "mean"),
        )
    )

    summary.to_csv(
        OUT / "02_seed_mean_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 그래프 1:
    # 원래 센서 3개 오차만 사용한 결과
    target = summary[
        (summary["score_type"] == "sensor3")
        & (summary["smoothing"] == "mean30")
    ].set_index("feature_set").reindex(SPECS)

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        SPECS,
        target["mean_f1"],
        color=[ORANGE, BLUE, TEAL, TEAL],
    )

    ax.axhline(
        0.749403,
        color=WHITE,
        linestyle="--",
        alpha=0.8,
        label="Previous AE Step6 (0.7494)",
    )

    for bar in bars:

        value = bar.get_height()

        if np.isfinite(value):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                value + 0.018,
                f"{value:.4f}",
                ha="center",
                color=WHITE,
            )

    ax.set_ylim(0, 1)

    ax.set_ylabel(
        "Mean Validation F1 (Without PA)"
    )

    ax.set_title(
        "Step13: Original 3-Sensor Score"
    )

    ax.legend(
        facecolor=PANEL,
        labelcolor=WHITE,
    )

    ax.grid(axis="y", alpha=0.22)

    fig.tight_layout()

    fig.savefig(
        OUT / "01_feature_sensor3_f1_dark.png",
        dpi=220,
        facecolor=BG,
    )

    plt.close(fig)

    # 그래프 2:
    # 동일 가중치에서 전체 오차 vs 3센서 오차
    pivot = (
        summary[
            summary["smoothing"] == "mean30"
        ]
        .pivot(
            index="feature_set",
            columns="score_type",
            values="mean_f1",
        )
        .reindex(SPECS)
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    x = np.arange(len(SPECS))

    ax.bar(
        x - 0.19,
        pivot["all"],
        width=0.38,
        color=BLUE,
        label="All feature errors",
    )

    ax.bar(
        x + 0.19,
        pivot["sensor3"],
        width=0.38,
        color=TEAL,
        label="Original 3 sensor errors",
    )

    ax.set_xticks(
        x,
        SPECS,
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel(
        "Mean Validation F1 (Without PA)"
    )

    ax.set_title(
        "Step13: Anomaly-Score Ablation"
    )

    ax.legend(
        facecolor=PANEL,
        labelcolor=WHITE,
    )

    ax.grid(axis="y", alpha=0.22)

    fig.tight_layout()

    fig.savefig(
        OUT / "02_scoring_ablation_dark.png",
        dpi=220,
        facecolor=BG,
    )

    plt.close(fig)

    return summary


# ==========================================
# 14. 전체 실험
# ==========================================

def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    if DEVICE.type == "cpu":
        torch.set_num_threads(
            min(4, os.cpu_count() or 1)
        )

    train, val = load_data()

    yval = np.concatenate([
        f["y"]
        for f in val
    ])

    normal_count = sum(
        int((f["y"] == 0).sum())
        for f in train
    )

    clean_count = sum(
        int(f["clean"].sum())
        for f in train
    )

    print("=" * 66)
    print("STEP13 | CONTROLLED FEATURE AE")
    print("Train / Validation ONLY")
    print("Test NOT READ")
    print("=" * 66)

    print(
        f"Train files={len(train)}"
        f" | Validation files={len(val)}"
    )

    print(
        f"Train normal={normal_count:,}"
        f" | Clean history normal={clean_count:,}"
        f" | Excluded={normal_count-clean_count:,}"
    )

    print(
        f"Validation={len(yval):,}"
        f" | Anomalies={int(yval.sum()):,}"
    )

    # 모든 후보에 동일한 정상 학습 시점 사용
    rng = np.random.default_rng(42)

    perm = rng.permutation(
        clean_count
    )

    n_holdout = max(
        1,
        int(clean_count * 0.10),
    )

    hold_idx = perm[:n_holdout]
    fit_idx = perm[n_holdout:]

    all_results = []
    all_history = []

    best = None

    for spec in SPECS:

        train_data = []

        for f in train:
            train_data.append({
                **f,
                "features": make_features(
                    f["x"],
                    spec,
                ),
            })

        val_data = []

        for f in val:
            val_data.append({
                **f,
                "features": make_features(
                    f["x"],
                    spec,
                ),
            })

        xtrain = np.concatenate([
            f["features"][f["clean"]]
            for f in train_data
        ])

        assert len(xtrain) == clean_count

        # Train 정상 데이터만으로 표준화
        scaler = StandardScaler().fit(
            xtrain
        )

        ztrain = (
            scaler.transform(xtrain)
            .astype(np.float32)
        )

        print()
        print(
            f"=== {spec}"
            f" | Input dim={ztrain.shape[1]}"
            f" | Normal={len(ztrain):,} ===",
            flush=True,
        )

        for seed in SEEDS:

            model, best_epoch, history = fit_ae(
                ztrain,
                fit_idx,
                hold_idx,
                seed,
            )

            for item in history:
                all_history.append({
                    "feature_set": spec,
                    "seed": seed,
                    **item,
                })

            raw_scores = get_scores(
                model,
                val_data,
                scaler,
            )

            # 같은 모델로 두 점수 방식 비교
            for score_type in ("all", "sensor3"):

                for smoothing, window in (
                    ("raw", 1),
                    ("mean30", 30),
                ):

                    scores = np.concatenate([
                        pd.Series(q[score_type])
                        .rolling(
                            window,
                            min_periods=1,
                        )
                        .mean()
                        .to_numpy()
                        for q in raw_scores
                    ])

                    threshold = choose_threshold(
                        yval,
                        scores,
                    )

                    pred = (
                        scores >= threshold
                    ).astype(int)

                    m = metrics(
                        yval,
                        pred,
                    )

                    (
                        pa_pred,
                        hits,
                        total_events,
                        delay,
                    ) = pa_and_events(
                        val_data,
                        pred,
                    )

                    pa = metrics(
                        yval,
                        pa_pred,
                    )

                    row = {
                        "feature_set": spec,
                        "seed": seed,
                        "input_features": ztrain.shape[1],
                        "score_type": score_type,
                        "smoothing": smoothing,
                        "best_epoch": best_epoch,
                        "threshold": threshold,
                        "AUPRC": float(
                            average_precision_score(
                                yval,
                                scores,
                            )
                        ),
                        "f1_with_pa": pa["f1"],
                        "precision_with_pa": pa["precision"],
                        "recall_with_pa": pa["recall"],
                        "events_hit": hits,
                        "total_events": total_events,
                        "mean_delay_samples": delay,
                        **m,
                    }

                    all_results.append(row)

                    # 저장 대상은 3센서 점수 모델만
                    if score_type == "sensor3":

                        better = (
                            best is None
                            or (
                                m["f1"],
                                row["AUPRC"],
                            ) > (
                                best["row"]["f1"],
                                best["row"]["AUPRC"],
                            )
                        )

                        if better:
                            best = {
                                "row": row.copy(),
                                "weights": deepcopy(
                                    model.state_dict()
                                ),
                                "scaler_mean": scaler.mean_.copy(),
                                "scaler_scale": scaler.scale_.copy(),
                                "pred": pred.copy(),
                            }

            current = [
                r for r in all_results
                if (
                    r["feature_set"] == spec
                    and r["seed"] == seed
                    and r["score_type"] == "sensor3"
                    and r["smoothing"] == "mean30"
                )
            ][0]

            print(
                f" Seed={seed}"
                f" | Epoch={best_epoch}"
                f" | F1={current['f1']:.4f}"
                f" | P={current['precision']:.4f}"
                f" | R={current['recall']:.4f}"
                f" | AP={current['AUPRC']:.4f}",
                flush=True,
            )

        del model

    # ======================================
    # 15. CSV / 모델 / 그래프 저장
    # ======================================

    table = (
        pd.DataFrame(all_results)
        .sort_values(
            "f1",
            ascending=False,
        )
    )

    table.to_csv(
        OUT / "01_all_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(all_history).to_csv(
        OUT / "03_training_curves.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = create_plots(table)

    group_report(
        val,
        best["pred"],
    )

    torch.save({
        "state_dict": best["weights"],
        "feature_set": best["row"]["feature_set"],
        "input_features": best["row"]["input_features"],
        "sensors": SENSORS,
        "score_type": best["row"]["score_type"],
        "smoothing": best["row"]["smoothing"],
        "scaler_mean": best["scaler_mean"],
        "scaler_scale": best["scaler_scale"],
        "threshold": best["row"]["threshold"],
        "seed": best["row"]["seed"],
        "train_clean_rows": clean_count,
        "test_used": False,
    }, OUT / "04_best_candidate.pth")

    (
        OUT / "00_summary.json"
    ).write_text(
        json.dumps(
            {
                "best": best["row"],
                "train_clean_rows": clean_count,
                "train_normal_rows": normal_count,
                "selection": "Validation F1 Without PA",
                "test_used": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ======================================
    # 16. 최종 결과
    # ======================================

    target = summary[
        (summary["score_type"] == "sensor3")
        & (summary["smoothing"] == "mean30")
    ]

    print()
    print("=" * 66)
    print("STEP13 COMPLETED")
    print("VALIDATION ONLY / TEST NOT READ")

    print()
    print("SENSOR3 + MEAN30 | 2-SEED MEAN F1")

    print(
        target[
            ["feature_set", "mean_f1", "std_f1", "mean_ap"]
        ].to_string(index=False)
    )

    print()
    print(
        "BEST SENSOR3 RUN:",
        best["row"]["feature_set"],
        "seed",
        best["row"]["seed"],
    )

    print(
        f"F1={best['row']['f1']:.4f}"
        f" | AP={best['row']['AUPRC']:.4f}"
    )

    print(
        "Historical Step6 AE Validation F1=0.7494"
    )

    print("Output:", OUT)


if __name__ == "__main__":
    main()
