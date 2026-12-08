
# ==============================================================
# SKAB PROJECT 3 - STEP 7: FROZEN FINAL TEST
#
# 1. Step 2 Isolation Forest 및 Z-score 재현
# 2. Step 6 최종 Autoencoder 가중치 불러오기
# 3. Validation에서 확정한 Threshold 그대로 사용
# 4. Test에서 Precision / Recall / F1 / AUPRC 평가
# 5. With PA / Without PA 평가
# 6. 그룹별 FPR 및 이벤트 탐지 지연 분석
#
# TEST 기준으로 모델 또는 임계값을 재선정하지 않음
# ==============================================================

from pathlib import Path
import os
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==============================================================
# 1. 경로 및 설정
# ==============================================================

SEED = 42

ROOT = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master"
)

DATA_DIR = ROOT / "data"

STEP2_DIR = ROOT / "skab_step2_results"
STEP6_DIR = ROOT / "skab_step6_results"

OUT = ROOT / "skab_step7_final_test"

ALL_SENSORS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS"
]

# Step 6의 최종 선정 결과
EXPECTED_AE_SENSORS = [
    "Volume Flow RateRMS",
    "Temperature",
    "Thermocouple"
]

EXPECTED_AE_SIZES = [32, 16, 3]
EXPECTED_AE_MODE = "mean_30"
EXPECTED_VAL_F1 = 0.749403


# ==============================================================
# 2. Step 6 Autoencoder 구조
# ==============================================================

class Autoencoder(nn.Module):

    def __init__(self, n_in, h1, h2, bottleneck):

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

            nn.Linear(h1, n_in)
        )

    def forward(self, x):
        return self.net(x)


# ==============================================================
# 3. CSV 데이터 읽기
# ==============================================================

def read_csv(file_name, group):

    path = DATA_DIR / str(file_name).replace("\\", "/")

    df = pd.read_csv(path, sep=";")

    if "anomaly" in df.columns:
        y = df["anomaly"].to_numpy(dtype=np.int64)

    elif group == "anomaly-free":
        y = np.zeros(len(df), dtype=np.int64)

    else:
        raise ValueError(
            f"이상 라벨 누락: {file_name}"
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            f"라벨 값 오류: {file_name}"
        )

    x = df[ALL_SENSORS].to_numpy(dtype=np.float64)

    if not np.isfinite(x).all():
        raise ValueError(
            f"비정상 센서값: {file_name}"
        )

    return x, y


# ==============================================================
# 4. Step 2 학습 데이터 순서 재현
# Isolation Forest 비교의 재현성 확보
# ==============================================================

def reproduce_train_order(manifest):

    rng = np.random.default_rng(SEED)

    split_of = dict(
        zip(manifest["file"], manifest["split"])
    )

    train_order = []

    for group in ["other", "valve1", "valve2"]:

        file_names = sorted(
            [
                f"{group}/{p.stem}.csv"
                for p in (DATA_DIR / group).glob("*.csv")
            ],
            key=lambda s: int(Path(s).stem)
        )

        permutation = rng.permutation(
            len(file_names)
        )

        n_val = max(
            1, int(round(len(file_names) * 0.2))
        )

        n_test = max(
            1, int(round(len(file_names) * 0.2))
        )

        for rank, index in enumerate(permutation):

            name = file_names[index]

            if rank < n_test:
                split = "test"

            elif rank < n_test + n_val:
                split = "validation"

            else:
                split = "train"

            if split_of.get(name) != split:
                raise ValueError(
                    f"Step 2 분할 불일치: {name}"
                )

            if split == "train":
                train_order.append((name, group))

    clean_file = "anomaly-free/anomaly-free.csv"

    if split_of.get(clean_file) != "train":
        raise ValueError(
            "정상 데이터 분할을 확인하세요."
        )

    train_order.append(
        (clean_file, "anomaly-free")
    )

    if (
        len(split_of) != 35
        or manifest["file"].duplicated().any()
    ):
        raise ValueError(
            "전체 35개 CSV 분할 오류"
        )

    return train_order


# ==============================================================
# 5. 최종 Autoencoder 불러오기
# 새 학습 X / Step 6 가중치 그대로 사용
# ==============================================================

def load_frozen_autoencoder():

    model_path = (
        STEP6_DIR / "08_selected_ae_model.pth"
    )

    summary_path = (
        STEP6_DIR / "00_summary.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    # 본인이 생성한 신뢰할 수 있는 체크포인트만 로드
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    sizes = list(checkpoint["model_sizes"])
    sensors = list(checkpoint["sensors"])

    mode = str(checkpoint["mode"])
    threshold = float(checkpoint["threshold"])

    # 사용자가 실행한 Step 6 결과인지 확인
    if (
        sizes != EXPECTED_AE_SIZES
        or sensors != EXPECTED_AE_SENSORS
        or mode != EXPECTED_AE_MODE
    ):
        raise ValueError(
            "Step 6 최종 모델 설정이 일치하지 않습니다."
        )

    if summary["best_architecture"] != "AE_32_16_B3":
        raise ValueError(
            "최종 Autoencoder 구조가 다릅니다."
        )

    if not np.isclose(
        float(summary["best_validation_f1_without_pa"]),
        EXPECTED_VAL_F1,
        atol=5e-5
    ):
        raise ValueError(
            "Step 6 Validation F1 불일치"
        )

    if not np.isclose(
        threshold,
        float(summary["best_threshold"]),
        atol=1e-10
    ):
        raise ValueError(
            "저장된 Threshold가 일치하지 않습니다."
        )

    if checkpoint.get("test_used", False):
        raise ValueError(
            "이미 Test를 사용한 모델입니다."
        )

    if (
        checkpoint.get("selected_by")
        != "Validation F1 Without PA"
    ):
        raise ValueError(
            "모델 선정 기준이 일치하지 않습니다."
        )

    model = Autoencoder(
        len(sensors),
        *sizes
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    mean = np.asarray(
        checkpoint["scaler_mean"],
        dtype=float
    )

    scale = np.asarray(
        checkpoint["scaler_scale"],
        dtype=float
    )

    if (
        mean.shape != (len(sensors),)
        or scale.shape != mean.shape
        or np.any(scale <= 0)
    ):
        raise ValueError(
            "스케일러 정보가 올바르지 않습니다."
        )

    return (
        model,
        sensors,
        mean,
        scale,
        threshold
    )


# ==============================================================
# 6. Autoencoder Reconstruction Error
# ==============================================================

@torch.no_grad()
def autoencoder_scores(
    model,
    array,
    sensors,
    mean,
    scale
):

    sensor_indices = [
        ALL_SENSORS.index(s)
        for s in sensors
    ]

    x = (
        (array[:, sensor_indices] - mean)
        / scale
    ).astype(np.float32)

    scores = []

    for start in range(0, len(x), 2048):

        xb = torch.from_numpy(
            x[start:start + 2048]
        )

        reconstructed = model(xb)

        error = (
            (xb - reconstructed) ** 2
        ).mean(dim=1)

        scores.append(
            error.numpy()
        )

    return np.concatenate(
        scores
    ).astype(float)


# ==============================================================
# 7. Mean30 평활화
# 파일별로 별도 수행 / 미래 정보 사용 X
# ==============================================================

def causal_mean30(scores, lengths):

    output = np.empty_like(
        scores,
        dtype=float
    )

    start = 0

    for n in lengths:

        end = start + n

        output[start:end] = (
            pd.Series(scores[start:end])
            .rolling(
                window=30,
                min_periods=1
            )
            .mean()
            .to_numpy()
        )

        start = end

    assert start == len(scores)

    return output


# ==============================================================
# 8. Point Adjustment
# 평가용으로만 사용
# ==============================================================

def point_adjustment(y, pred, lengths):

    adjusted = pred.copy()

    start = 0

    for n in lengths:

        end = start + n

        label = y[start:end]
        block = adjusted[start:end].copy()

        transitions = np.diff(
            np.r_[0, label, 0]
        )

        begins = np.flatnonzero(
            transitions == 1
        )

        finishes = np.flatnonzero(
            transitions == -1
        )

        for a, b in zip(begins, finishes):

            if np.any(block[a:b] == 1):
                block[a:b] = 1

        adjusted[start:end] = block

        start = end

    assert start == len(y)

    return adjusted


# ==============================================================
# 9. 성능 평가
# ==============================================================

def calculate_metrics(y, pred, scores=None):

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    result = {

        "precision": float(
            precision_score(
                y, pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y, pred, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y, pred, zero_division=0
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

    if scores is not None:

        result["AUPRC_AP"] = float(
            average_precision_score(
                y,
                scores
            )
        )

    return result


# ==============================================================
# 10. 이상 이벤트 탐지 지연 분석
# ==============================================================

def event_report(y, pred, lengths, names):

    rows = []

    offset = 0

    for n, filename in zip(lengths, names):

        yy = y[offset:offset + n]
        pp = pred[offset:offset + n]

        boundaries = np.diff(
            np.r_[0, yy, 0]
        )

        starts = np.flatnonzero(
            boundaries == 1
        )

        ends = np.flatnonzero(
            boundaries == -1
        )

        for event_no, (a, b) in enumerate(
            zip(starts, ends),
            start=1
        ):

            hits = np.flatnonzero(
                pp[a:b] == 1
            )

            rows.append({

                "file": filename,
                "event": event_no,

                "event_length_samples": int(b - a),

                "hit": int(len(hits) > 0),

                "first_hit_delay_samples": (
                    int(hits[0])
                    if len(hits)
                    else np.nan
                )
            })

        offset += n

    return pd.DataFrame(rows)


# ==============================================================
# 11. 최종 Test 시작
# ==============================================================

def main():

    # 완료한 Test 실험을 실수로 재실행하지 않도록 방지
    complete = (
        OUT / "00_FINAL_TEST_COMPLETE.json"
    )

    if complete.exists():
        raise RuntimeError(
            "최종 Test 평가가 이미 완료되었습니다: "
            f"{complete}"
        )

    manifest_path = (
        STEP2_DIR / "01_split_manifest.csv"
    )

    validation_metrics_path = (
        STEP2_DIR / "02_validation_metrics.csv"
    )

    for path in [
        DATA_DIR,
        manifest_path,
        validation_metrics_path
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    manifest = pd.read_csv(
        manifest_path,
        encoding="utf-8-sig"
    )

    if set(manifest["split"]) != {
        "train", "validation", "test"
    }:
        raise ValueError(
            "Step 2 데이터 분할 오류"
        )

    # ==========================================================
    # 12. Test 전에 모델 설정 검증
    # ==========================================================

    train_order = reproduce_train_order(
        manifest
    )

    (
        ae_model,
        ae_sensors,
        ae_mean,
        ae_scale,
        ae_threshold
    ) = load_frozen_autoencoder()

    frozen = pd.read_csv(
        validation_metrics_path,
        encoding="utf-8-sig"
    )

    config = {}

    for name in [
        "IsolationForest",
        "MaxAbsZscore"
    ]:

        selected = frozen[
            (frozen["model"] == name)
            &
            (
                frozen["metric_protocol"]
                == "WITHOUT_PA"
            )
        ]

        if len(selected) != 1:
            raise ValueError(
                f"Step 2 결과 누락: {name}"
            )

        config[name] = {

            "threshold": float(
                selected.iloc[0]["threshold"]
            ),

            "validation_f1": float(
                selected.iloc[0]["f1"]
            )
        }

    # ==========================================================
    # 13. Isolation Forest 재현
    # 기존 Step 2와 같은 데이터 및 설정 사용
    # ==========================================================

    train_parts = []

    for filename, group in train_order:

        x, y = read_csv(
            filename,
            group
        )

        train_parts.append(
            x[y == 0]
        )

    train_normal = np.concatenate(
        train_parts
    )

    if len(train_normal) != 23483:
        raise ValueError(
            "학습용 정상 데이터 수 불일치"
        )

    scaler = StandardScaler()

    scaler.fit(train_normal)

    X_train = scaler.transform(
        train_normal
    )

    isolation = IsolationForest(

        n_estimators=200,
        max_samples=256,

        contamination="auto",

        random_state=SEED,

        n_jobs=-1
    )

    isolation.fit(X_train)

    # ==========================================================
    # 14. Step 2 Validation 성능 재현 확인
    # Test는 아직 읽지 않음
    # ==========================================================

    val_rows = manifest[
        manifest["split"] == "validation"
    ]

    val_x = []
    val_y = []

    for r in val_rows.itertuples(index=False):

        x, y = read_csv(
            r.file,
            r.group
        )

        if (
            len(y) != int(r.rows)
            or int(y.sum()) != int(r.anomaly_rows)
        ):
            raise ValueError(
                f"Validation 파일 불일치: {r.file}"
            )

        val_x.append(x)
        val_y.append(y)

    xv = np.concatenate(val_x)
    yv = np.concatenate(val_y)

    if (
        len(yv),
        int(yv.sum())
    ) != (7425, 2373):

        raise ValueError(
            "Validation 데이터 수 불일치"
        )

    sv = scaler.transform(xv)

    val_scores = {

        "IsolationForest": (
            -isolation.score_samples(sv)
        ),

        "MaxAbsZscore": (
            np.max(np.abs(sv), axis=1)
        )
    }

    print("\n========== BASELINE 재현 확인 ==========")

    for name, scores in val_scores.items():

        pred = (
            scores >= config[name]["threshold"]
        ).astype(int)

        reproduced_f1 = f1_score(
            yv,
            pred
        )

        original_f1 = config[name]["validation_f1"]

        print(
            f"{name}: "
            f"재현 F1={reproduced_f1:.6f} | "
            f"Step 2 F1={original_f1:.6f}"
        )

        if abs(reproduced_f1 - original_f1) > 1e-6:

            raise RuntimeError(
                f"{name} Step 2 재현 불일치. "
                "Test 전에 실행을 중단합니다."
            )

    print("\n" + "=" * 70)
    print("SKAB STEP 7 - FINAL HELD-OUT TEST")
    print("=" * 70)

    print("Autoencoder: AE_32_16_B3 + Mean30")
    print(f"AE Threshold: {ae_threshold:.10g}")

    print("기존 Validation Threshold 그대로 사용")
    print("Test에서 모델 재선정 없음")
    print("=" * 70)

    # ==========================================================
    # 15. Test 데이터 처음 불러오기
    # ==========================================================

    test_rows = manifest[
        manifest["split"] == "test"
    ]

    test_x = []
    test_y = []

    lengths = []
    names = []
    groups = []

    for r in test_rows.itertuples(index=False):

        x, y = read_csv(
            r.file,
            r.group
        )

        if (
            len(y) != int(r.rows)
            or int(y.sum()) != int(r.anomaly_rows)
        ):
            raise ValueError(
                f"Test 파일 불일치: {r.file}"
            )

        test_x.append(x)
        test_y.append(y)

        lengths.append(len(y))
        names.append(str(r.file))

        groups.extend(
            [str(r.group)] * len(y)
        )

    X = np.concatenate(test_x)
    y = np.concatenate(test_y)

    groups = np.asarray(groups)

    file_tags = np.concatenate([
        np.repeat(name, n)
        for name, n in zip(names, lengths)
    ])

    row_index = np.concatenate([
        np.arange(n)
        for n in lengths
    ])

    print("\n========== TEST DATA ==========")

    print("Test files:", len(names))
    print("Test samples:", len(y))
    print("Test anomaly samples:", int(y.sum()))

    # ==========================================================
    # 16. 모델별 이상 점수 계산
    # ==========================================================

    X_scaled = scaler.transform(X)

    scores_if = (
        -isolation.score_samples(X_scaled)
    )

    scores_z = np.max(
        np.abs(X_scaled),
        axis=1
    )

    raw_ae = autoencoder_scores(
        ae_model,
        X,
        ae_sensors,
        ae_mean,
        ae_scale
    )

    scores_ae = causal_mean30(
        raw_ae,
        lengths
    )

    score_map = {

        "IsolationForest": (
            scores_if,
            config["IsolationForest"]["threshold"]
        ),

        "MaxAbsZscore": (
            scores_z,
            config["MaxAbsZscore"]["threshold"]
        ),

        "AE_32_16_B3_Mean30": (
            scores_ae,
            ae_threshold
        )
    }

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []
    group_results = []
    event_frames = []
    prediction_frames = []

    # ==========================================================
    # 17. 최종 Test 성능 평가
    # ==========================================================

    for name, (scores, threshold) in score_map.items():

        pred = (
            scores >= threshold
        ).astype(np.int64)

        pred_pa = point_adjustment(
            y,
            pred,
            lengths
        )

        normal = calculate_metrics(
            y,
            pred,
            scores
        )

        pa = calculate_metrics(
            y,
            pred_pa
        )

        results.append({

            "model": name,
            "protocol": "WITHOUT_PA",
            "threshold": threshold,

            **normal
        })

        results.append({

            "model": name,
            "protocol": "WITH_PA",
            "threshold": threshold,
            "AUPRC_AP": np.nan,

            **pa
        })

        print(f"\n========== {name} ==========")

        print(
            f"Frozen Threshold: {threshold:.9g}"
        )

        print(
            "WITHOUT PA | "
            f"F1={normal['f1']:.4f} | "
            f"P={normal['precision']:.4f} | "
            f"R={normal['recall']:.4f} | "
            f"AP={normal['AUPRC_AP']:.4f}"
        )

        print(
            f"TP={normal['TP']} | "
            f"FP={normal['FP']} | "
            f"FN={normal['FN']} | "
            f"TN={normal['TN']}"
        )

        print(
            "WITH PA    | "
            f"F1={pa['f1']:.4f} | "
            f"P={pa['precision']:.4f} | "
            f"R={pa['recall']:.4f}"
        )

        # 그룹별 성능
        for group in sorted(set(groups)):

            ix = groups == group

            gm = calculate_metrics(
                y[ix],
                pred[ix],
                scores[ix]
            )

            gm_pa = calculate_metrics(
                y[ix],
                pred_pa[ix]
            )

            group_results.append({

                "model": name,
                "group": group,

                "rows": int(ix.sum()),

                "anomaly_rows": int(
                    y[ix].sum()
                ),

                **gm,

                "f1_with_pa": gm_pa["f1"]
            })

        # 이상 이벤트 탐지 지연
        events = event_report(
            y,
            pred,
            lengths,
            names
        )

        events.insert(
            0,
            "model",
            name
        )

        event_frames.append(events)

        event_hit = (
            int(events["hit"].sum())
            if not events.empty
            else 0
        )

        print(
            f"Event Detection: "
            f"{event_hit}/{len(events)}"
        )

        # 시점별 예측 결과 저장
        prediction_frames.append(
            pd.DataFrame({

                "model": name,
                "file": file_tags,
                "group": groups,
                "row_index": row_index,

                "ground_truth": y,
                "anomaly_score": scores,

                "prediction_without_pa": pred,
                "prediction_with_pa": pred_pa
            })
        )

    # ==========================================================
    # 18. 결과 CSV 저장
    # ==========================================================

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUT / "01_final_test_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(group_results).to_csv(
        OUT / "02_final_test_by_group.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.concat(
        event_frames,
        ignore_index=True
    ).to_csv(
        OUT / "03_final_test_event_delays.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.concat(
        prediction_frames,
        ignore_index=True
    ).to_csv(
        OUT / "04_final_test_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ==========================================================
    # 19. 최종 Test PR Curve
    # ==============================================================

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for name, (scores, threshold) in score_map.items():

        precision, recall, _ = (
            precision_recall_curve(
                y,
                scores
            )
        )

        ap = average_precision_score(
            y,
            scores
        )

        ax.plot(
            recall,
            precision,
            linewidth=2,

            label=f"{name}: AP={ap:.3f}"
        )

    ax.axhline(
        y.mean(),
        linestyle="--",
        color="gray",
        label=f"Random AP={y.mean():.3f}"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "FINAL Test PR Curves (Without PA)"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "05_final_test_pr_curve.png",
        dpi=180
    )

    plt.close(fig)

    # ==========================================================
    # 20. With PA / Without PA F1 비교
    # ==============================================================

    pivot = result_df.pivot(
        index="model",
        columns="protocol",
        values="f1"
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    xx = np.arange(len(pivot))

    ax.bar(
        xx - 0.18,
        pivot["WITHOUT_PA"],
        width=0.36,
        label="Without PA"
    )

    ax.bar(
        xx + 0.18,
        pivot["WITH_PA"],
        width=0.36,
        label="With PA"
    )

    ax.set_xticks(
        xx,
        pivot.index,
        rotation=12,
        ha="right"
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Test F1")

    ax.set_title(
        "Final Test: PA vs No PA"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "06_final_test_pa_f1.png",
        dpi=180
    )

    plt.close(fig)

    # ==========================================================
    # 21. 최종 실험 요약 저장
    # ==============================================================

    summary = {

        "status": "FINAL_TEST_COMPLETE",

        "models_preselected": [
            "IsolationForest",
            "MaxAbsZscore",
            "AE_32_16_B3_Mean30"
        ],

        "test_files": names,

        "test_samples": int(len(y)),

        "test_anomaly_samples": int(
            y.sum()
        ),

        "point_adjustment": (
            "Evaluation only, "
            "per file and true anomaly interval"
        ),

        "threshold_source": (
            "Step 2 and Step 6 Validation; "
            "no Test selection"
        ),

        "train_labels": (
            "Normal-only filtering YES; "
            "training loss labels NO"
        ),

        "validation_labels": (
            "Model and threshold selection YES"
        ),

        "test_labels": (
            "Evaluation ONLY"
        ),

        "results": result_df.replace(
            {np.nan: None}
        ).to_dict(
            orient="records"
        )
    }

    complete.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FINAL TEST COMPLETE")
    print("=" * 70)

    print("모든 Test 결과 저장 완료")
    print("Test 기반 재학습·임계값 수정 없음")

    print("\n저장 경로:")
    print(OUT)

    print("\n정상 종료")


if __name__ == "__main__":
    main()
