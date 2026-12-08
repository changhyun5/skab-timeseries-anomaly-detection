
# ============================================================
# SKAB PROJECT 3 - STEP 5
# Sensor Ablation + Autoencoder Training
#
# 목적:
# 1. 센서 조합 4개 비교
# 2. Raw / Mean 30 비교
# 3. F1, Precision, Recall, AUPRC 평가
# 4. With PA / Without PA 평가
# 5. other 그룹 오탐률 개선 여부 확인
#
# TEST 데이터 사용하지 않음
#
# pip install numpy pandas scikit-learn matplotlib torch
# ============================================================

from pathlib import Path
import copy
import json
import os
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# 1. 환경 및 경로 설정
# ============================================================

SEED = 42

DATA_DIR = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master\data"
)

ROOT = DATA_DIR.parent

MANIFEST = (
    ROOT / "skab_step2_results"
    / "01_split_manifest.csv"
)

OUTPUT = ROOT / "skab_step5_results"
OUTPUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 256
LEARNING_RATE = 0.001
MAX_EPOCHS = 50
PATIENCE = 7

SMOOTHING_WINDOW = 30

if not torch.cuda.is_available():
    torch.set_num_threads(min(4, os.cpu_count() or 1))


# ============================================================
# 2. 센서 정의
# ============================================================

SENSORS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS"
]

# 비교할 센서 조합 4개
SENSOR_GROUPS = {

    "ALL_8": SENSORS,

    "NO_FLOW_7": [
        x for x in SENSORS
        if x != "Volume Flow RateRMS"
    ],

    "FLOW_TEMP_3": [
        "Volume Flow RateRMS",
        "Temperature",
        "Thermocouple"
    ],

    "VIB_ELEC_4": [
        "Accelerometer1RMS",
        "Accelerometer2RMS",
        "Current",
        "Pressure"
    ]
}


# ============================================================
# 3. Seed 통일
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 4. Autoencoder 모델
# Step 3의 AE-B8 구조 유지
# ============================================================

class Autoencoder(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(input_dim, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 8),

            nn.Linear(8, 32),
            nn.ReLU(),

            nn.Linear(32, 64),
            nn.ReLU(),

            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 5. 데이터 로드
# 기존 Step 2 파일 단위 분할 재사용
# ============================================================

def load_data(manifest):

    train_normals = []

    val_frames = []
    val_labels = []

    val_files = []
    val_groups = []
    val_lengths = []

    for row in manifest.itertuples(index=False):

        # TEST 데이터는 열지 않음
        if row.split == "test":
            continue

        file_path = (
            DATA_DIR
            / str(row.file).replace("\\", "/")
        )

        df = pd.read_csv(
            file_path,
            sep=";"
        )

        X = df[SENSORS].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(X).all():
            raise ValueError(
                f"센서값 오류: {row.file}"
            )

        if "anomaly" in df.columns:

            y = df["anomaly"].to_numpy(
                dtype=np.int64
            )

        elif row.group == "anomaly-free":

            y = np.zeros(
                len(df),
                dtype=np.int64
            )

        else:
            raise ValueError(
                f"라벨 누락: {row.file}"
            )

        if (
            len(df) != int(row.rows)
            or y.sum() != int(row.anomaly_rows)
        ):
            raise ValueError(
                f"분할 정보 불일치: {row.file}"
            )

        if row.split == "train":

            train_normals.append(
                pd.DataFrame(
                    X[y == 0],
                    columns=SENSORS
                )
            )

        elif row.split == "validation":

            val_frames.append(
                pd.DataFrame(
                    X,
                    columns=SENSORS
                )
            )

            val_labels.append(y)

            val_files.extend(
                [str(row.file)] * len(y)
            )

            val_groups.extend(
                [str(row.group)] * len(y)
            )

            val_lengths.append(len(y))

    train_df = pd.concat(
        train_normals,
        ignore_index=True
    )

    val_df = pd.concat(
        val_frames,
        ignore_index=True
    )

    y_val = np.concatenate(
        val_labels
    )

    if (
        len(train_df) != 23483
        or len(val_df) != 7425
        or y_val.sum() != 2373
    ):
        raise ValueError(
            "Step 2와 데이터 분할이 일치하지 않습니다."
        )

    return (
        train_df,
        val_df,
        y_val,
        np.array(val_files),
        np.array(val_groups),
        val_lengths
    )


# ============================================================
# 6. Autoencoder 학습
# 정상 데이터만 사용
# ============================================================

def train_autoencoder(X_train, device):

    set_seed(SEED)

    indices = np.random.default_rng(
        SEED
    ).permutation(len(X_train))

    n_holdout = max(
        1,
        int(len(indices) * 0.10)
    )

    holdout_idx = indices[:n_holdout]
    fit_idx = indices[n_holdout:]

    train_tensor = torch.from_numpy(
        X_train[fit_idx].astype(np.float32)
    )

    holdout_tensor = torch.from_numpy(
        X_train[holdout_idx].astype(np.float32)
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    holdout_loader = DataLoader(
        TensorDataset(holdout_tensor),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = Autoencoder(
        X_train.shape[1]
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.MSELoss()

    best_mse = float("inf")
    best_epoch = 0
    best_state = None

    early_counter = 0

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()

        for (xb,) in train_loader:

            xb = xb.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            loss = criterion(
                model(xb), xb
            )

            loss.backward()
            optimizer.step()

        # 정상 Holdout 복원 오차
        model.eval()

        loss_sum = 0.0
        count = 0

        with torch.no_grad():

            for (xb,) in holdout_loader:

                xb = xb.to(device)

                loss = criterion(
                    model(xb), xb
                )

                loss_sum += (
                    loss.item() * len(xb)
                )

                count += len(xb)

        val_mse = loss_sum / count

        if val_mse < best_mse - 1e-8:

            best_mse = val_mse
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            early_counter = 0

        else:
            early_counter += 1

        if (
            epoch == 1
            or epoch % 10 == 0
            or early_counter >= PATIENCE
        ):

            print(
                f"Epoch {epoch:02d} | "
                f"Normal Holdout MSE: {val_mse:.6f}",
                flush=True
            )

        if early_counter >= PATIENCE:
            print("Early Stopping")
            break

    model.load_state_dict(
        best_state
    )

    return (
        model,
        best_state,
        best_epoch,
        best_mse
    )


# ============================================================
# 7. Reconstruction Error 계산
# ============================================================

@torch.no_grad()
def reconstruction_scores(
    model, X, device
):

    tensor = torch.from_numpy(
        X.astype(np.float32)
    )

    loader = DataLoader(
        TensorDataset(tensor),
        batch_size=2048,
        shuffle=False
    )

    scores = []

    model.eval()

    for (xb,) in loader:

        xb = xb.to(device)

        reconstructed = model(xb)

        error = (
            (xb - reconstructed) ** 2
        ).mean(dim=1)

        scores.append(
            error.cpu().numpy()
        )

    return np.concatenate(
        scores
    ).astype(np.float64)


# ============================================================
# 8. Mean 30 Causal Smoothing
# 파일 경계마다 초기화
# ============================================================

def mean30_smoothing(scores, lengths):

    output = np.empty_like(scores)

    start = 0

    for length in lengths:

        end = start + length

        series = pd.Series(
            scores[start:end]
        )

        output[start:end] = (
            series.rolling(
                window=SMOOTHING_WINDOW,
                min_periods=1
            ).mean().to_numpy()
        )

        start = end

    return output


# ============================================================
# 9. 최적 Threshold 계산
# ============================================================

def best_threshold(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true, scores
        )
    )

    f1_values = (
        2
        * precision[:-1]
        * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    candidates = np.flatnonzero(
        np.isclose(
            f1_values,
            f1_values.max(),
            atol=1e-12
        )
    )

    best_idx = candidates[
        np.argmax(
            precision[candidates]
        )
    ]

    return float(
        thresholds[best_idx]
    )


# ============================================================
# 10. Point Adjustment
# 평가에만 적용
# ============================================================

def point_adjustment(
    y_true, predictions, lengths
):

    adjusted = predictions.copy()

    start = 0

    for length in lengths:

        end = start + length

        yt = y_true[start:end]
        yp = adjusted[start:end].copy()

        changes = np.diff(
            np.r_[0, yt, 0]
        )

        starts = np.flatnonzero(
            changes == 1
        )

        ends = np.flatnonzero(
            changes == -1
        )

        for a, b in zip(
            starts, ends
        ):

            if np.any(yp[a:b] == 1):
                yp[a:b] = 1

        adjusted[start:end] = yp

        start = end

    return adjusted


# ============================================================
# 11. 평가 함수
# ============================================================

def evaluate(y_true, pred, scores=None):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1]
    ).ravel()

    result = {

        "precision": precision_score(
            y_true, pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true, pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_true, pred,
            zero_division=0
        ),

        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),

        "fpr": (
            fp / (fp + tn)
            if fp + tn > 0
            else np.nan
        )
    }

    if scores is not None:

        result["auprc"] = (
            average_precision_score(
                y_true, scores
            )
        )

    return result


# ============================================================
# 12. 메인 실험 시작
# ============================================================

def main():

    manifest = pd.read_csv(
        MANIFEST,
        encoding="utf-8-sig"
    )

    if set(manifest["split"]) != {
        "train", "validation", "test"
    }:
        raise ValueError(
            "Step 2 분할 파일을 확인하세요."
        )

    (
        train_df,
        val_df,
        y_val,
        files,
        groups,
        lengths
    ) = load_data(manifest)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("SKAB STEP 5 - SENSOR ABLATION")
    print("=" * 70)

    print("Device:", device)
    print("Train normal:", len(train_df))
    print("Validation:", len(val_df))
    print("Anomalies:", y_val.sum())
    print("TEST DATA NOT USED")
    print("=" * 70)

    results = []
    group_results = []

    best = {
        "f1": -1.0
    }

    # ========================================================
    # 13. 센서 조합별 학습
    # ========================================================

    for name, sensors in SENSOR_GROUPS.items():

        print(
            f"\n========== {name} ==========",
            flush=True
        )

        print("사용 센서:", sensors)

        # 각 센서 조합에 맞춰 스케일링
        # 정상 Train 데이터만 사용
        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            train_df[sensors]
        )

        X_val = scaler.transform(
            val_df[sensors]
        )

        (
            model,
            state,
            best_epoch,
            holdout_mse
        ) = train_autoencoder(
            X_train, device
        )

        raw_scores = reconstruction_scores(
            model,
            X_val,
            device
        )

        # Raw와 Mean30 모두 평가
        score_methods = {

            "raw": raw_scores,

            "mean_30": mean30_smoothing(
                raw_scores,
                lengths
            )
        }

        # ====================================================
        # 14. 평가
        # ====================================================

        for method, scores in score_methods.items():

            threshold = best_threshold(
                y_val, scores
            )

            pred = (
                scores >= threshold
            ).astype(int)

            pred_pa = point_adjustment(
                y_val,
                pred,
                lengths
            )

            normal = evaluate(
                y_val, pred, scores
            )

            pa = evaluate(
                y_val, pred_pa
            )

            results.append({

                "sensors": name,
                "n_sensors": len(sensors),
                "mode": method,

                "best_epoch": best_epoch,
                "normal_holdout_mse": holdout_mse,

                "threshold": threshold,

                "f1_without_pa": normal["f1"],
                "precision_without_pa": normal["precision"],
                "recall_without_pa": normal["recall"],

                "auprc": normal["auprc"],

                "TP": normal["TP"],
                "FP": normal["FP"],
                "FN": normal["FN"],
                "TN": normal["TN"],

                "f1_with_pa": pa["f1"],
                "precision_with_pa": pa["precision"],
                "recall_with_pa": pa["recall"]
            })

            print(
                f"{method:7s} | "
                f"F1={normal['f1']:.4f} | "
                f"P={normal['precision']:.4f} | "
                f"R={normal['recall']:.4f} | "
                f"AP={normal['auprc']:.4f} | "
                f"FP={normal['FP']} | "
                f"PA F1={pa['f1']:.4f}",
                flush=True
            )

            # 그룹별 평가
            for group in sorted(set(groups)):

                mask = groups == group

                gm = evaluate(
                    y_val[mask],
                    pred[mask],
                    scores[mask]
                )

                group_results.append({

                    "sensors": name,
                    "mode": method,
                    "group": group,

                    "rows": int(mask.sum()),

                    "f1": gm["f1"],
                    "precision": gm["precision"],
                    "recall": gm["recall"],

                    "fpr": gm["fpr"],

                    "FP": gm["FP"],
                    "FN": gm["FN"],
                    "TP": gm["TP"],
                    "TN": gm["TN"]
                })

            # Validation Without PA F1 최고 모델 저장
            if normal["f1"] > best["f1"] + 1e-12:

                best = {

                    "name": name,
                    "method": method,
                    "f1": normal["f1"],

                    "sensors": sensors,

                    "state": copy.deepcopy(
                        state
                    ),

                    "mean": scaler.mean_.copy(),
                    "scale": scaler.scale_.copy(),

                    "threshold": threshold,

                    "scores": scores.copy(),
                    "pred": pred.copy(),
                    "pred_pa": pred_pa.copy(),

                    "epoch": best_epoch
                }

    # ========================================================
    # 15. 결과 CSV 저장
    # ========================================================

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        "f1_without_pa",
        ascending=False
    )

    group_df = pd.DataFrame(group_results)

    result_df.to_csv(
        OUTPUT / "01_sensor_ablation_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    group_df.to_csv(
        OUTPUT / "02_sensor_ablation_by_group.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame({

        "file": files,
        "group": groups,

        "true_anomaly": y_val,

        "selected_anomaly_score": best["scores"],

        "prediction_without_pa": best["pred"],

        "prediction_with_pa": best["pred_pa"]

    }).to_csv(

        OUTPUT / "03_selected_validation_predictions.csv",

        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 16. F1 비교 그래프
    # ========================================================

    pivot = result_df.pivot(
        index="sensors",
        columns="mode",
        values="f1_without_pa"
    )

    pivot = pivot.loc[
        list(SENSOR_GROUPS)
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    x = np.arange(len(pivot))

    ax.bar(
        x - 0.18,
        pivot["raw"],
        width=0.36,
        label="Raw F1"
    )

    ax.bar(
        x + 0.18,
        pivot["mean_30"],
        width=0.36,
        label="Mean30 F1"
    )

    ax.set_xticks(
        x,
        pivot.index
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("Validation F1")

    ax.set_title(
        "Sensor Ablation - F1 Without PA"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "04_sensor_ablation_f1.png",
        dpi=180
    )

    plt.close(fig)

    # ========================================================
    # 17. 그룹별 오탐률 그래프
    # ========================================================

    raw_groups = group_df[
        group_df["mode"] == "raw"
    ]

    fpr_table = raw_groups.pivot(
        index="sensors",
        columns="group",
        values="fpr"
    )

    fpr_table = fpr_table.loc[
        list(SENSOR_GROUPS)
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    x = np.arange(len(fpr_table))

    width = 0.8 / len(fpr_table.columns)

    for i, group in enumerate(
        fpr_table.columns
    ):

        ax.bar(
            x - 0.4 + (i + 0.5) * width,
            fpr_table[group] * 100,
            width,
            label=group
        )

    ax.set_xticks(
        x,
        fpr_table.index
    )

    ax.set_ylim(0, 105)

    ax.set_ylabel(
        "False Positive Rate (%)"
    )

    ax.set_title(
        "Sensor Ablation - FPR by Group"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "05_group_fpr_comparison.png",
        dpi=180
    )

    plt.close(fig)

    # ========================================================
    # 18. 최적 모델 저장
    # ========================================================

    torch.save({

        "model_state_dict": best["state"],

        "n_inputs": len(best["sensors"]),

        "sensors": best["sensors"],

        "scaler_mean": best["mean"],
        "scaler_scale": best["scale"],

        "threshold": best["threshold"],

        "smoothing": best["method"],

        "seed": SEED,

        "best_epoch": best["epoch"],

        "selection": "Validation F1 Without PA",

        "test_used": False

    }, OUTPUT / "06_selected_sensor_ae.pth")

    summary = {

        "best_sensor_group": best["name"],

        "best_scoring_method": best["method"],

        "best_validation_f1_without_pa": best["f1"],

        "threshold": best["threshold"],

        "train_normal_samples": len(train_df),

        "validation_samples": len(y_val),

        "test_used": False,

        "normal_train_label_filtering": True,

        "ae_training_loss_uses_labels": False,

        "validation_labels_used": True
    }

    with open(
        OUTPUT / "00_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("STEP 5 COMPLETE")
    print("=" * 70)

    print(
        "Best Sensor Group:",
        best["name"]
    )

    print(
        "Best Scoring Method:",
        best["method"]
    )

    print(
        f"Validation F1 Without PA: "
        f"{best['f1']:.6f}"
    )

    print("\nResults Saved:")
    print(OUTPUT)

    print("\nTEST DATA NOT USED")
    print("정상 종료")


if __name__ == "__main__":
    main()
