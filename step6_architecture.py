
# ============================================================
# SKAB PROJECT 3 | STEP 6
# Autoencoder Architecture Optimization
#
# 입력 센서: Flow, Temperature, Thermocouple
# 모델 구조 4개 x Raw/Mean30 = 총 8개 비교
# 선정 기준: Validation F1 WITHOUT PA
# TEST 데이터 사용 금지
#
# pip install numpy pandas torch scikit-learn matplotlib
# ============================================================

from pathlib import Path
import copy
import json
import random
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# 1. 경로 및 실험 조건
# ============================================================

DATA_DIR = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master\data"
)

ROOT = DATA_DIR.parent

MANIFEST = (
    ROOT / "skab_step2_results"
    / "01_split_manifest.csv"
)

STEP5 = (
    ROOT / "skab_step5_results"
    / "01_sensor_ablation_metrics.csv"
)

OUT = ROOT / "skab_step6_results"

SEED = 42
BATCH_SIZE = 256
LR = 0.001
EPOCHS = 50
PATIENCE = 7
SMOOTH_WINDOW = 30

SENSORS = [
    "Volume Flow RateRMS",
    "Temperature",
    "Thermocouple",
]

# (Hidden1, Hidden2, Bottleneck)
ARCHITECTURES = {
    "AE_64_32_B8_baseline": (64, 32, 8),
    "AE_16_8_B2": (16, 8, 2),
    "AE_32_16_B2": (32, 16, 2),
    "AE_32_16_B3": (32, 16, 3),
}


# ============================================================
# 2. Random Seed
# ============================================================

def seed_everything():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# ============================================================
# 3. Autoencoder 구조
# ============================================================

class Autoencoder(nn.Module):

    def __init__(
        self,
        n_in,
        h1,
        h2,
        bottleneck
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(n_in, h1),
            nn.ReLU(),

            nn.Linear(h1, h2),
            nn.ReLU(),

            nn.Linear(h2, bottleneck),

            nn.Linear(bottleneck, h2),
            nn.ReLU(),

            nn.Linear(h2, h1),
            nn.ReLU(),

            nn.Linear(h1, n_in),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 4. 기존 Step 2 데이터 분할 불러오기
# ============================================================

def load_same_split():

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            "DATA_DIR 경로를 확인하세요."
        )

    if not MANIFEST.is_file():
        raise FileNotFoundError(
            "Step 2의 split manifest가 없습니다."
        )

    manifest = pd.read_csv(
        MANIFEST,
        encoding="utf-8-sig"
    )

    if set(manifest["split"]) != {
        "train",
        "validation",
        "test"
    }:
        raise ValueError(
            "Split 이름이 올바르지 않습니다."
        )

    if manifest["file"].duplicated().any():
        raise ValueError(
            "중복 파일이 있습니다."
        )

    train_parts = []
    val_parts = []
    val_y = []

    val_files = []
    val_groups = []
    val_lengths = []

    for row in manifest.itertuples(index=False):

        # Test 데이터는 열지 않음
        if row.split == "test":
            continue

        path = (
            DATA_DIR
            / str(row.file).replace("\\", "/")
        )

        df = pd.read_csv(
            path,
            sep=";"
        )

        x = df[SENSORS].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(x).all():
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
            or int(y.sum()) != int(row.anomaly_rows)
        ):
            raise ValueError(
                f"Manifest 불일치: {row.file}"
            )

        if row.split == "train":

            # 정상 데이터만 학습에 사용
            train_parts.append(
                x[y == 0]
            )

        elif row.split == "validation":

            val_parts.append(x)
            val_y.append(y)

            val_files.extend(
                [str(row.file)] * len(df)
            )

            val_groups.extend(
                [str(row.group)] * len(df)
            )

            val_lengths.append(len(df))

    x_train = np.concatenate(train_parts)
    x_val = np.concatenate(val_parts)
    y_val = np.concatenate(val_y)

    if (
        len(x_train),
        len(x_val),
        int(y_val.sum())
    ) != (23483, 7425, 2373):

        raise ValueError(
            "Step 5와 데이터 개수가 일치하지 않습니다."
        )

    return (
        x_train,
        x_val,
        y_val,
        np.array(val_files),
        np.array(val_groups),
        val_lengths
    )


# ============================================================
# 5. Autoencoder 학습
# ============================================================

def train_model(
    x_train,
    sizes,
    device
):

    seed_everything()

    indices = np.random.default_rng(
        SEED
    ).permutation(len(x_train))

    holdout_size = max(
        1,
        int(len(indices) * 0.10)
    )

    fit_ids = indices[holdout_size:]
    hold_ids = indices[:holdout_size]

    generator = torch.Generator()
    generator.manual_seed(SEED)

    fit_loader = DataLoader(

        TensorDataset(
            torch.from_numpy(
                x_train[fit_ids].astype(np.float32)
            )
        ),

        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    hold_loader = DataLoader(

        TensorDataset(
            torch.from_numpy(
                x_train[hold_ids].astype(np.float32)
            )
        ),

        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = Autoencoder(
        x_train.shape[1],
        *sizes
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    criterion = nn.MSELoss()

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        train_sum = 0
        train_n = 0

        for (xb,) in fit_loader:

            xb = xb.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            loss = criterion(
                model(xb),
                xb
            )

            loss.backward()
            optimizer.step()

            train_sum += loss.item() * len(xb)
            train_n += len(xb)

        # 정상 Holdout 복원 MSE
        model.eval()

        hold_sum = 0
        hold_n = 0

        with torch.no_grad():

            for (xb,) in hold_loader:

                xb = xb.to(device)

                hold_sum += (
                    criterion(
                        model(xb),
                        xb
                    ).item() * len(xb)
                )

                hold_n += len(xb)

        hold_mse = hold_sum / hold_n

        history.append({
            "epoch": epoch,
            "train_mse": train_sum / train_n,
            "normal_holdout_mse": hold_mse
        })

        if hold_mse < best_loss - 1e-8:

            best_loss = hold_mse
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            stale = 0

        else:
            stale += 1

        if (
            epoch == 1
            or epoch % 10 == 0
            or stale >= PATIENCE
        ):

            print(
                f"Epoch {epoch:02d} | "
                f"Train={train_sum/train_n:.6f} | "
                f"Normal Holdout={hold_mse:.6f}",
                flush=True
            )

        if stale >= PATIENCE:

            print("Early Stopping")
            break

    model.load_state_dict(
        best_state
    )

    param_count = sum(
        p.numel()
        for p in model.parameters()
    )

    return (
        model,
        best_state,
        best_epoch,
        best_loss,
        history,
        param_count
    )


# ============================================================
# 6. Reconstruction Error 계산
# ============================================================

@torch.no_grad()
def reconstruction_error(
    model,
    X,
    device
):

    loader = DataLoader(

        TensorDataset(
            torch.from_numpy(
                X.astype(np.float32)
            )
        ),

        batch_size=2048,
        shuffle=False
    )

    model.eval()

    result = []

    for (xb,) in loader:

        xb = xb.to(device)

        error = (
            (xb - model(xb)) ** 2
        ).mean(dim=1)

        result.append(
            error.cpu().numpy()
        )

    return np.concatenate(
        result
    ).astype(np.float64)


# ============================================================
# 7. Mean 30 Causal Smoothing
# ============================================================

def causal_mean30(scores, lengths):

    output = np.empty_like(scores)
    start = 0

    for n in lengths:

        end = start + n

        series = pd.Series(
            scores[start:end]
        )

        output[start:end] = (
            series.rolling(
                SMOOTH_WINDOW,
                min_periods=1
            ).mean().to_numpy()
        )

        start = end

    assert start == len(scores)

    return output


# ============================================================
# 8. Validation 최적 Threshold
# ============================================================

def optimize_threshold(y, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            y,
            scores
        )
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    ties = np.flatnonzero(
        np.isclose(
            f1,
            np.max(f1),
            atol=1e-12
        )
    )

    best_idx = int(
        ties[
            np.argmax(
                precision[ties]
            )
        ]
    )

    return float(
        thresholds[best_idx]
    )


# ============================================================
# 9. Point Adjustment
# 실제 이상 라벨은 평가 과정에서만 사용
# ============================================================

def point_adjustment(
    y,
    pred,
    lengths
):

    adjusted = pred.copy()
    start = 0

    for n in lengths:

        end = start + n

        yt = y[start:end]
        yp = adjusted[start:end].copy()

        boundaries = np.diff(
            np.r_[0, yt, 0]
        )

        starts = np.flatnonzero(
            boundaries == 1
        )

        ends = np.flatnonzero(
            boundaries == -1
        )

        for a, b in zip(starts, ends):

            if np.any(yp[a:b] == 1):
                yp[a:b] = 1

        adjusted[start:end] = yp
        start = end

    return adjusted


# ============================================================
# 10. 평가 함수
# ============================================================

def evaluate(y, pred, scores=None):

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    result = {

        "precision": float(
            precision_score(
                y, pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y, pred,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y, pred,
                zero_division=0
            )
        ),

        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),

        "FPR": (
            float(fp / (fp + tn))
            if fp + tn
            else np.nan
        )
    }

    if (
        scores is not None
        and len(np.unique(y)) == 2
    ):

        result["AUPRC_AP"] = float(
            average_precision_score(
                y,
                scores
            )
        )

    else:
        result["AUPRC_AP"] = np.nan

    return result


# ============================================================
# 11. 메인 실험
# ============================================================

def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        X_train_raw,
        X_val_raw,
        y,
        files,
        groups,
        lengths
    ) = load_same_split()

    # 기존 Step 5와 동일하게
    # 정상 Train 데이터에만 StandardScaler 적합
    scaler = StandardScaler()

    scaler.fit(X_train_raw)

    X_train = scaler.transform(
        X_train_raw
    )

    X_val = scaler.transform(
        X_val_raw
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type == "cpu":

        torch.set_num_threads(
            min(
                4,
                os.cpu_count() or 1
            )
        )

    print("=" * 70)
    print("STEP 6 | AE ARCHITECTURE OPTIMIZATION")
    print("=" * 70)

    print("Device:", device)
    print("Train normal:", len(X_train))
    print("Validation:", len(y))
    print("Validation anomalies:", y.sum())
    print("Sensors:", SENSORS)

    print(
        "Train normal filtering labels: YES"
    )

    print(
        "AE training loss uses anomaly labels: NO"
    )

    print(
        "Validation labels: Model / Threshold selection"
    )

    print("TEST DATA: NOT USED")
    print("=" * 70)

    results = []
    group_results = []
    histories = []

    best = {
        "f1": -1.0
    }

    # ========================================================
    # 12. 모델별 학습 및 평가
    # ========================================================

    for name, sizes in ARCHITECTURES.items():

        print(
            f"\n========== {name} ==========",
            flush=True
        )

        (
            model,
            weights,
            best_epoch,
            normal_mse,
            history,
            params
        ) = train_model(
            X_train,
            sizes,
            device
        )

        for record in history:

            histories.append({
                "architecture": name,
                **record
            })

        raw_scores = reconstruction_error(
            model,
            X_val,
            device
        )

        methods = {

            "raw": raw_scores,

            "mean_30": causal_mean30(
                raw_scores,
                lengths
            )
        }

        for method, scores in methods.items():

            threshold = optimize_threshold(
                y,
                scores
            )

            pred = (
                scores >= threshold
            ).astype(int)

            pred_pa = point_adjustment(
                y,
                pred,
                lengths
            )

            normal = evaluate(
                y,
                pred,
                scores
            )

            pa = evaluate(
                y,
                pred_pa
            )

            results.append({

                "architecture": name,
                "mode": method,

                "h1": sizes[0],
                "h2": sizes[1],
                "bottleneck": sizes[2],

                "parameters": params,
                "best_epoch": best_epoch,

                "normal_holdout_mse": normal_mse,
                "threshold": threshold,

                "f1_without_pa": normal["f1"],
                "precision_without_pa": normal["precision"],
                "recall_without_pa": normal["recall"],

                "auprc": normal["AUPRC_AP"],

                "TP": normal["TP"],
                "FP": normal["FP"],
                "FN": normal["FN"],
                "TN": normal["TN"],

                "f1_with_pa": pa["f1"],
                "precision_with_pa": pa["precision"],
                "recall_with_pa": pa["recall"]
            })

            print(
                f"{method:<7s} | "
                f"F1={normal['f1']:.4f} | "
                f"P={normal['precision']:.4f} | "
                f"R={normal['recall']:.4f} | "
                f"AP={normal['AUPRC_AP']:.4f} | "
                f"FP={normal['FP']} | "
                f"PA F1={pa['f1']:.4f}",
                flush=True
            )

            # 그룹별 성능 평가
            for group in sorted(
                np.unique(groups)
            ):

                mask = groups == group

                gm = evaluate(
                    y[mask],
                    pred[mask],
                    scores[mask]
                )

                group_results.append({

                    "architecture": name,
                    "mode": method,
                    "group": group,

                    "rows": int(mask.sum()),

                    "anomaly_rows": int(
                        y[mask].sum()
                    ),

                    "f1": gm["f1"],
                    "precision": gm["precision"],
                    "recall": gm["recall"],

                    "FPR": gm["FPR"],

                    "TP": gm["TP"],
                    "FP": gm["FP"],
                    "FN": gm["FN"],
                    "TN": gm["TN"]
                })

            # Without PA F1 최고 모델만 저장
            if normal["f1"] > best["f1"] + 1e-12:

                best = {

                    "f1": normal["f1"],
                    "architecture": name,
                    "mode": method,
                    "sizes": sizes,

                    "weights": copy.deepcopy(
                        weights
                    ),

                    "threshold": threshold,
                    "scores": scores.copy(),

                    "pred": pred.copy(),
                    "pred_pa": pred_pa.copy(),

                    "epoch": best_epoch,
                    "params": params
                }

    # ========================================================
    # 13. 결과 CSV 저장
    # ========================================================

    result_df = pd.DataFrame(
        results
    ).sort_values(
        "f1_without_pa",
        ascending=False
    )

    result_df.to_csv(
        OUT / "01_architecture_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    group_df = pd.DataFrame(
        group_results
    )

    group_df.to_csv(
        OUT / "02_architecture_by_group.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        histories
    ).to_csv(
        OUT / "03_training_history.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame({

        "file": files,
        "group": groups,
        "anomaly_true": y,

        "selected_score": best["scores"],

        "selected_pred_without_pa": best["pred"],
        "selected_pred_with_pa": best["pred_pa"]

    }).to_csv(
        OUT / "04_selected_val_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 14. 모델별 F1 그래프
    # ========================================================

    pivot = result_df.pivot(
        index="architecture",
        columns="mode",
        values="f1_without_pa"
    )

    names = list(
        ARCHITECTURES
    )

    x = np.arange(
        len(names)
    )

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    ax.bar(
        x - 0.18,
        pivot.loc[names, "raw"],
        width=0.36,
        label="Raw"
    )

    ax.bar(
        x + 0.18,
        pivot.loc[names, "mean_30"],
        width=0.36,
        label="Mean30"
    )

    ax.set_xticks(
        x,
        names,
        rotation=15,
        ha="right"
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 Without PA")

    ax.set_title(
        "Step 6: Autoencoder Architecture vs F1"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "05_architecture_f1.png",
        dpi=180
    )

    plt.close(fig)

    # ========================================================
    # 15. 그룹별 오탐률 그래프 (Raw 기준)
    # ========================================================

    fpr_table = group_df[
        group_df["mode"] == "raw"
    ].pivot(
        index="architecture",
        columns="group",
        values="FPR"
    )

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    width = 0.8 / len(
        fpr_table.columns
    )

    for k, group in enumerate(
        fpr_table.columns
    ):

        ax.bar(
            x - 0.4 + (k + 0.5) * width,
            fpr_table.loc[names, group] * 100,
            width=width,
            label=group
        )

    ax.set_xticks(
        x,
        names,
        rotation=15,
        ha="right"
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("FPR (%)")

    ax.set_title(
        "Raw Scores: Normal False Alarms by Group"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "06_group_fpr.png",
        dpi=180
    )

    plt.close(fig)

    # ========================================================
    # 16. 정상 Holdout 학습 곡선
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    history_df = pd.DataFrame(
        histories
    )

    for name, block in history_df.groupby(
        "architecture"
    ):

        ax.plot(
            block["epoch"],
            block["normal_holdout_mse"],
            label=name
        )

    ax.set_xlabel("Epoch")

    ax.set_ylabel(
        "Normal Holdout Reconstruction MSE"
    )

    ax.set_title(
        "Autoencoder Structure: Learning Curves"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "07_training_curves.png",
        dpi=180
    )

    plt.close(fig)

    # ========================================================
    # 17. 최고 모델 저장
    # ========================================================

    torch.save({

        "model_state_dict": best["weights"],

        "model_sizes": list(best["sizes"]),
        "input_dim": len(SENSORS),
        "sensors": SENSORS,

        "scaler_mean": scaler.mean_.copy(),
        "scaler_scale": scaler.scale_.copy(),

        "mode": best["mode"],

        "smoothing_window": SMOOTH_WINDOW,

        "threshold": best["threshold"],

        "best_epoch": best["epoch"],

        "selected_by": "Validation F1 Without PA",

        "test_used": False

    }, OUT / "08_selected_ae_model.pth")

    # ========================================================
    # 18. 기존 Step 5와 비교
    # ========================================================

    baseline = result_df[
        (
            result_df["architecture"]
            == "AE_64_32_B8_baseline"
        )
        &
        (
            result_df["mode"]
            == "mean_30"
        )
    ].iloc[0]

    print("\n========== RESULTS SUMMARY ==========")

    print(
        result_df[
            [
                "architecture",
                "mode",
                "f1_without_pa",
                "precision_without_pa",
                "recall_without_pa",
                "auprc",
                "FP",
                "f1_with_pa"
            ]
        ].to_string(index=False)
    )

    print(
        f"\nStep 6 Baseline F1: "
        f"{baseline.f1_without_pa:.6f}"
    )

    print(
        f"Best: {best['architecture']} "
        f"/ {best['mode']}"
    )

    print(
        f"Best F1: {best['f1']:.6f}"
    )

    improvement = (
        best["f1"]
        - baseline.f1_without_pa
    )

    print(
        f"Improvement vs Baseline: "
        f"{improvement:+.6f}"
    )

    # Step 5의 실제 저장 결과가 있으면 비교
    if STEP5.exists():

        previous = pd.read_csv(
            STEP5,
            encoding="utf-8-sig"
        )

        prior = previous[
            (
                previous["sensors"]
                == "FLOW_TEMP_3"
            )
            &
            (
                previous["mode"]
                == "mean_30"
            )
        ]

        if len(prior) > 0:

            previous_f1 = float(
                prior.iloc[0]["f1_without_pa"]
            )

            print(
                f"Prior Step 5 F1: "
                f"{previous_f1:.6f}"
            )

            print(
                "Step 6 Baseline - Step 5: "
                f"{baseline.f1_without_pa-previous_f1:+.6f}"
            )

    # ========================================================
    # 19. 실험 요약 저장
    # ========================================================

    info = {

        "best_architecture": best["architecture"],

        "best_scoring_method": best["mode"],

        "best_validation_f1_without_pa": best["f1"],

        "baseline_f1_in_step6": float(
            baseline.f1_without_pa
        ),

        "best_threshold": best["threshold"],

        "parameter_count": best["params"],

        "sensors": SENSORS,

        "train_normal_rows": len(X_train),

        "validation_rows": len(y),

        "validation_anomaly_rows": int(y.sum()),

        "label_use": {

            "training_normal_filtering": True,

            "autoencoder_gradient_loss": False,

            "validation_model_and_threshold_selection": True,

            "test": False
        },

        "note": (
            "PA evaluation only. "
            "AUPRC without PA. "
            "Test data not used."
        )
    }

    with open(
        OUT / "00_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            info,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\nRESULTS SAVED TO:")
    print(OUT)

    print("\nTEST DATA NOT USED")
    print("정상 종료")


if __name__ == "__main__":
    main()
