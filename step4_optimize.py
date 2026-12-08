
# ============================================================
# SKAB STEP 4
# Autoencoder 오탐 분석 + Causal Score Smoothing 최적화
#
# 필요 패키지:
# pip install numpy pandas scikit-learn matplotlib
#
# Step 2와 Step 3에서 생성한 결과를 그대로 사용
# Autoencoder 재학습 없음 / Test 데이터 사용 없음
# ============================================================

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
)


# ============================================================
# 1. 경로 설정
# ============================================================

DATA_DIR = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master\data"
)

ROOT = DATA_DIR.parent

STEP2_DIR = ROOT / "skab_step2_results"
STEP3_DIR = ROOT / "skab_step3_results"
OUTPUT_DIR = ROOT / "skab_step4_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]


# ============================================================
# 2. 성능지표 계산
# ============================================================

def calculate_metrics(y_true, y_pred, scores=None):

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    fpr = fp / (fp + tn) if fp + tn > 0 else np.nan

    result = {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "false_positive_rate": float(fpr),
    }

    if scores is not None:

        if len(np.unique(y_true)) == 2:
            result["auprc"] = float(
                average_precision_score(y_true, scores)
            )
        else:
            result["auprc"] = np.nan

    return result


# ============================================================
# 3. Validation 기반 최적 Threshold 선정
# ============================================================

def find_best_threshold(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(y_true, scores)
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    best_f1 = np.max(f1_values)

    candidates = np.flatnonzero(
        np.isclose(
            f1_values,
            best_f1,
            atol=1e-12
        )
    )

    # F1 동률이면 Precision이 높은 Threshold 선택
    best_index = candidates[
        np.argmax(precision[candidates])
    ]

    return float(thresholds[best_index])


# ============================================================
# 4. Point Adjustment
# 실제 이상 구간은 평가에만 사용
# ============================================================

def apply_point_adjustment(y_true, y_pred, files):

    adjusted = y_pred.copy()

    for file_name in pd.unique(files):

        idx = np.flatnonzero(files == file_name)

        true_file = y_true[idx]
        pred_file = adjusted[idx].copy()

        changes = np.diff(
            np.r_[0, true_file, 0]
        )

        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)

        for start, end in zip(starts, ends):

            # 실제 이상 구간에서 한 점이라도 탐지하면
            # 해당 이상 구간 전체를 탐지한 것으로 조정
            if np.any(pred_file[start:end] == 1):
                pred_file[start:end] = 1

        adjusted[idx] = pred_file

    return adjusted


# ============================================================
# 5. 이상 점수 평활화
# 현재와 과거 시점만 사용 (미래 정보 사용 금지)
# 파일 경계에서는 평활화 상태 초기화
# ============================================================

def smooth_scores(scores, files, method):

    result = np.empty_like(scores, dtype=float)

    for file_name in pd.unique(files):

        idx = np.flatnonzero(files == file_name)

        series = pd.Series(scores[idx])

        if method == "raw":

            filtered = series.to_numpy()

        elif method.startswith("mean_"):

            window = int(method.split("_")[1])

            filtered = series.rolling(
                window=window,
                min_periods=1
            ).mean().to_numpy()

        elif method.startswith("ewm_"):

            alpha = float(method.split("_")[1])

            filtered = series.ewm(
                alpha=alpha,
                adjust=False
            ).mean().to_numpy()

        else:
            raise ValueError(
                f"Unknown method: {method}"
            )

        result[idx] = filtered

    return result


# ============================================================
# 6. 이상 이벤트 탐지 및 탐지 지연 분석
# ============================================================

def analyze_events(y_true, y_pred, files):

    rows = []

    for file_name in pd.unique(files):

        idx = np.flatnonzero(files == file_name)

        yy = y_true[idx]
        pp = y_pred[idx]

        changes = np.diff(np.r_[0, yy, 0])

        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)

        for event_no, (start, end) in enumerate(
            zip(starts, ends), start=1
        ):

            detected_points = np.flatnonzero(
                pp[start:end] == 1
            )

            detected = len(detected_points) > 0

            delay = (
                int(detected_points[0])
                if detected
                else np.nan
            )

            rows.append({
                "file": file_name,
                "event": event_no,
                "start_index": int(start),
                "end_index_exclusive": int(end),
                "length": int(end - start),
                "detected": int(detected),
                "first_detection_delay_samples": delay,
            })

    return pd.DataFrame(rows)


# ============================================================
# 7. 정상 구간의 오탐 발생 횟수
# ============================================================

def count_false_alarm_runs(y_true, y_pred, files):

    total = 0

    for file_name in pd.unique(files):

        idx = np.flatnonzero(files == file_name)

        false_alarm = (
            (y_true[idx] == 0)
            & (y_pred[idx] == 1)
        ).astype(int)

        starts = np.diff(
            np.r_[0, false_alarm]
        ) == 1

        total += int(np.sum(starts))

    return total


# ============================================================
# 8. Step 2 / Step 3 결과 로드
# ============================================================

print("=" * 70)
print("SKAB STEP 4 - AUTOENCODER OPTIMIZATION")
print("=" * 70)

manifest_path = (
    STEP2_DIR / "01_split_manifest.csv"
)

prediction_path = (
    STEP3_DIR / "06_best_validation_predictions.csv"
)

metrics_path = (
    STEP3_DIR / "03_best_validation_metrics.csv"
)

for path in [
    manifest_path,
    prediction_path,
    metrics_path
]:

    if not path.exists():
        raise FileNotFoundError(
            f"파일을 찾을 수 없습니다: {path}"
        )

manifest = pd.read_csv(
    manifest_path, encoding="utf-8-sig"
)

data = pd.read_csv(
    prediction_path, encoding="utf-8-sig"
)

step3_metrics = pd.read_csv(
    metrics_path, encoding="utf-8-sig"
)

required_columns = [
    "file",
    "group",
    "anomaly_true",
    "anomaly_score",
    "pred_without_pa",
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(
            f"필수 컬럼 누락: {column}"
        )

if data[required_columns].isna().any().any():
    raise ValueError("Validation 예측 데이터에 결측값 존재")

# Validation 파일만 포함되었는지 검사
validation_manifest = manifest[
    manifest["split"] == "validation"
]

expected_files = set(validation_manifest["file"])
actual_files = set(data["file"])

if actual_files != expected_files:
    raise ValueError(
        "Step 2의 Validation 파일 구성과 일치하지 않습니다."
    )

if len(data) != int(validation_manifest["rows"].sum()):
    raise ValueError(
        "Validation 데이터 행 수가 일치하지 않습니다."
    )

# 파일별 행 수 검증
for file_name in expected_files:

    expected = int(
        validation_manifest.loc[
            validation_manifest["file"] == file_name,
            "rows"
        ].iloc[0]
    )

    actual = int(
        (data["file"] == file_name).sum()
    )

    if expected != actual:
        raise ValueError(
            f"파일 행 수 불일치: {file_name}"
        )

    idx = np.flatnonzero(
        data["file"].to_numpy() == file_name
    )

    if np.any(np.diff(idx) != 1):
        raise ValueError(
            f"파일별 데이터가 연속적이지 않습니다: {file_name}"
        )

y_true = data["anomaly_true"].to_numpy(
    dtype=int
)

raw_scores = data["anomaly_score"].to_numpy(
    dtype=float
)

old_pred = data["pred_without_pa"].to_numpy(
    dtype=int
)

files = data["file"].astype(str).to_numpy()
groups = data["group"].astype(str).to_numpy()

selected_row = step3_metrics[
    step3_metrics["metric_protocol"] == "WITHOUT_PA"
]

if len(selected_row) != 1:
    raise ValueError(
        "Step 3 WITHOUT_PA 평가 결과를 확인할 수 없습니다."
    )

old_threshold = float(
    selected_row.iloc[0]["threshold"]
)

# 이전 Threshold와 예측 결과 일치 여부 검사
if not np.array_equal(
    old_pred,
    (raw_scores >= old_threshold).astype(int)
):
    raise ValueError(
        "Step 3 Threshold와 예측 결과가 다릅니다."
    )

old_metrics = calculate_metrics(
    y_true, old_pred, raw_scores
)

if not np.isclose(
    old_metrics["f1"],
    float(selected_row.iloc[0]["f1"]),
    atol=1e-8
):
    raise ValueError(
        "Step 3 F1-score가 저장 결과와 일치하지 않습니다."
    )

print(f"Validation samples: {len(y_true)}")
print(f"Anomaly samples: {y_true.sum()}")
print(f"Validation files: {len(expected_files)}")
print(f"Original Threshold: {old_threshold:.8f}")
print(f"Original F1: {old_metrics['f1']:.4f}")
print(f"Original FP: {old_metrics['FP']}")
print("Test data: NOT USED")


# ============================================================
# 9. 기존 Autoencoder 그룹별 성능
# ============================================================

group_results = []

for group in sorted(pd.unique(groups)):

    mask = groups == group

    m = calculate_metrics(
        y_true[mask],
        old_pred[mask],
        raw_scores[mask]
    )

    group_results.append({
        "group": group,
        "rows": int(mask.sum()),
        "anomaly_rows": int(y_true[mask].sum()),
        **m
    })

group_df = pd.DataFrame(group_results)

group_df.to_csv(
    OUTPUT_DIR / "01_original_ae_by_group.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== GROUP ANALYSIS ==========")

print(
    group_df[
        [
            "group",
            "rows",
            "TP",
            "FP",
            "FN",
            "TN",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
        ]
    ].to_string(index=False)
)


# ============================================================
# 10. 기존 Autoencoder 파일별 성능
# ============================================================

file_results = []

for file_name in pd.unique(files):

    mask = files == file_name

    m = calculate_metrics(
        y_true[mask],
        old_pred[mask],
        raw_scores[mask]
    )

    file_results.append({
        "file": file_name,
        "group": str(groups[mask][0]),
        "rows": int(mask.sum()),
        "anomaly_rows": int(y_true[mask].sum()),
        **m
    })

file_df = pd.DataFrame(file_results)

file_df.to_csv(
    OUTPUT_DIR / "02_original_ae_by_file.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 11. Causal Smoothing 실험
# ============================================================

methods = [
    "raw",
    "mean_5",
    "mean_15",
    "mean_30",
    "ewm_0.2",
    "ewm_0.5",
]

candidate_results = []
stored_predictions = {}

print("\n========== SMOOTHING EXPERIMENT ==========")

for method in methods:

    scores = smooth_scores(
        raw_scores,
        files,
        method
    )

    # 기존 Raw 모델은 기존 Threshold 유지
    if method == "raw":
        threshold = old_threshold
        pred = old_pred.copy()

    else:
        threshold = find_best_threshold(
            y_true, scores
        )

        pred = (
            scores >= threshold
        ).astype(int)

    # Point Adjustment는 평가에만 적용
    pa_pred = apply_point_adjustment(
        y_true, pred, files
    )

    normal_metrics = calculate_metrics(
        y_true, pred, scores
    )

    pa_metrics = calculate_metrics(
        y_true, pa_pred
    )

    events = analyze_events(
        y_true, pred, files
    )

    false_alarm_runs = count_false_alarm_runs(
        y_true, pred, files
    )

    detected_events = events[
        events["detected"] == 1
    ]

    mean_delay = (
        detected_events[
            "first_detection_delay_samples"
        ].mean()
        if len(detected_events) > 0
        else np.nan
    )

    candidate_results.append({
        "method": method,
        "threshold": threshold,

        "f1_without_pa": normal_metrics["f1"],
        "precision_without_pa": normal_metrics["precision"],
        "recall_without_pa": normal_metrics["recall"],
        "auprc": normal_metrics["auprc"],

        "TP": normal_metrics["TP"],
        "FP": normal_metrics["FP"],
        "FN": normal_metrics["FN"],
        "TN": normal_metrics["TN"],

        "false_alarm_runs": false_alarm_runs,

        "events_hit": int(events["detected"].sum()),
        "events_total": len(events),
        "mean_delay_samples": mean_delay,

        "f1_with_pa": pa_metrics["f1"],
        "precision_with_pa": pa_metrics["precision"],
        "recall_with_pa": pa_metrics["recall"],
    })

    stored_predictions[method] = (
        scores,
        pred,
        pa_pred,
        events
    )

    print(
        f"{method:>9s} | "
        f"F1={normal_metrics['f1']:.4f} | "
        f"P={normal_metrics['precision']:.4f} | "
        f"R={normal_metrics['recall']:.4f} | "
        f"AUPRC={normal_metrics['auprc']:.4f} | "
        f"FP={normal_metrics['FP']} | "
        f"PA F1={pa_metrics['f1']:.4f}"
    )


# ============================================================
# 12. 최적 방법 선정
# ============================================================

candidate_df = pd.DataFrame(
    candidate_results
)

candidate_df = candidate_df.sort_values(
    ["f1_without_pa", "auprc"],
    ascending=[False, False]
)

candidate_df.to_csv(
    OUTPUT_DIR / "03_causal_filter_candidates.csv",
    index=False,
    encoding="utf-8-sig"
)

best = candidate_df.iloc[0]
best_method = str(best["method"])

best_scores, best_pred, best_pa, best_events = (
    stored_predictions[best_method]
)

best_events.to_csv(
    OUTPUT_DIR / "04_best_event_delays.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame({
    "file": files,
    "group": groups,
    "anomaly_true": y_true,
    "original_score": raw_scores,
    "filtered_score": best_scores,
    "original_prediction": old_pred,
    "selected_prediction_without_pa": best_pred,
    "selected_prediction_with_pa": best_pa,
}).to_csv(
    OUTPUT_DIR / "05_best_validation_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== BEST METHOD ==========")

print(f"Selected: {best_method}")
print(f"Threshold: {best['threshold']:.8f}")
print(f"F1 WITHOUT PA: {best['f1_without_pa']:.4f}")
print(f"F1 WITH PA: {best['f1_with_pa']:.4f}")
print(f"Precision: {best['precision_without_pa']:.4f}")
print(f"Recall: {best['recall_without_pa']:.4f}")
print(f"AUPRC: {best['auprc']:.4f}")


# ============================================================
# 13. 최적 방법의 그룹별 평가
# ============================================================

best_group_results = []

for group in sorted(pd.unique(groups)):

    mask = groups == group

    m = calculate_metrics(
        y_true[mask],
        best_pred[mask],
        best_scores[mask]
    )

    best_group_results.append({
        "group": group,
        "method": best_method,
        "rows": int(mask.sum()),
        "anomaly_rows": int(y_true[mask].sum()),
        **m
    })

pd.DataFrame(best_group_results).to_csv(
    OUTPUT_DIR / "06_best_by_group.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 14. 센서별 정상/이상 차이 분석
# Validation 파일만 사용
# ============================================================

print("\n========== SENSOR SHIFT ANALYSIS ==========")

sensor_rows = []

for item in validation_manifest.itertuples(index=False):

    file_name = str(item.file)

    file_path = DATA_DIR / file_name.replace(
        "\\", "/"
    )

    if not file_path.exists():
        print(f"Missing CSV: {file_path}")
        continue

    df = pd.read_csv(
        file_path,
        sep=";"
    )

    labels = df["anomaly"].to_numpy(
        dtype=int
    )

    saved_labels = data.loc[
        data["file"] == file_name,
        "anomaly_true"
    ].to_numpy(dtype=int)

    if not np.array_equal(labels, saved_labels):
        raise ValueError(
            f"라벨 또는 행 순서 불일치: {file_name}"
        )

    normal = df.loc[
        labels == 0, SENSORS
    ]

    anomaly = df.loc[
        labels == 1, SENSORS
    ]

    for sensor in SENSORS:

        a = normal[sensor].to_numpy(
            dtype=float
        )

        b = anomaly[sensor].to_numpy(
            dtype=float
        )

        diff = float(b.mean() - a.mean())

        pooled_std = np.sqrt(
            (
                np.var(a, ddof=1)
                + np.var(b, ddof=1)
            ) / 2
        )

        if pooled_std > 1e-12:
            standardized = diff / pooled_std
        else:
            standardized = np.nan

        sensor_rows.append({
            "file": file_name,
            "group": item.group,
            "sensor": sensor,
            "mean_normal": float(a.mean()),
            "mean_anomaly": float(b.mean()),
            "absolute_standardized_mean_shift": abs(
                standardized
            ),
            "signed_standardized_mean_shift": standardized,
        })


sensor_df = pd.DataFrame(
    sensor_rows
)

if len(sensor_df) > 0:

    sensor_df.to_csv(
        OUTPUT_DIR / "07_sensor_shift_by_validation_file.csv",
        index=False,
        encoding="utf-8-sig"
    )

    sensor_summary = sensor_df.groupby(
        "sensor", as_index=False
    ).agg(
        median_abs_standardized_shift=(
            "absolute_standardized_mean_shift",
            "median"
        ),
        mean_abs_standardized_shift=(
            "absolute_standardized_mean_shift",
            "mean"
        )
    )

    sensor_summary = sensor_summary.sort_values(
        "median_abs_standardized_shift",
        ascending=False
    )

    sensor_summary.to_csv(
        OUTPUT_DIR / "08_sensor_shift_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(sensor_summary.to_string(index=False))


# ============================================================
# 15. 그룹별 오탐률 / Recall 그래프
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

x = np.arange(len(group_df))

ax.bar(
    x - 0.18,
    group_df["false_positive_rate"] * 100,
    width=0.36,
    label="False Positive Rate"
)

ax.bar(
    x + 0.18,
    group_df["recall"] * 100,
    width=0.36,
    label="Recall"
)

ax.set_xticks(
    x,
    group_df["group"]
)

ax.set_ylabel("Percent (%)")
ax.set_ylim(0, 105)

ax.set_title(
    "Original Autoencoder: Validation Errors by Group"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "09_group_fp_and_recall.png",
    dpi=180
)

plt.close(fig)


# ============================================================
# 16. Smoothing 방법별 F1-score 그래프
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 5)
)

plot_df = candidate_df.sort_values(
    "f1_without_pa",
    ascending=False
)

x = np.arange(len(plot_df))

ax.bar(
    x,
    plot_df["f1_without_pa"],
    label="Without PA F1"
)

ax.plot(
    x,
    plot_df["f1_with_pa"],
    marker="o",
    color="tab:red",
    label="With PA F1"
)

ax.axhline(
    old_metrics["f1"],
    linestyle="--",
    color="gray",
    label="Original AE F1"
)

ax.set_xticks(
    x,
    plot_df["method"],
    rotation=20
)

ax.set_ylim(0, 1)
ax.set_ylabel("Validation F1")

ax.set_title(
    "Causal Smoothing: F1 Comparison"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "10_causal_filter_f1_comparison.png",
    dpi=180
)

plt.close(fig)


# ============================================================
# 17. PR Curve 비교
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

for name, scores in [
    ("Original AE", raw_scores),
    (f"Selected: {best_method}", best_scores)
]:

    precision, recall, _ = (
        precision_recall_curve(y_true, scores)
    )

    ap = average_precision_score(
        y_true, scores
    )

    ax.plot(
        recall,
        precision,
        label=f"{name} | AP={ap:.4f}"
    )

ax.axhline(
    y_true.mean(),
    linestyle="--",
    color="gray",
    label=f"Random AP={y_true.mean():.3f}"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_title(
    "Validation Precision-Recall Curve (Without PA)"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "11_original_vs_selected_pr.png",
    dpi=180
)

plt.close(fig)


# ============================================================
# 18. 정상 / 이상 Score 분포 비교
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for ax, (name, scores) in zip(
    axes,
    [
        ("Original AE", raw_scores),
        (f"Selected: {best_method}", best_scores)
    ]
):

    normal_scores = scores[y_true == 0]
    anomaly_scores = scores[y_true == 1]

    ceiling = np.quantile(
        scores, 0.995
    )

    normal_display = normal_scores[
        normal_scores <= ceiling
    ]

    anomaly_display = anomaly_scores[
        anomaly_scores <= ceiling
    ]

    ax.hist(
        normal_display,
        bins=50,
        alpha=0.6,
        density=True,
        label="Normal"
    )

    ax.hist(
        anomaly_display,
        bins=50,
        alpha=0.5,
        density=True,
        label="Anomaly"
    )

    ax.set_title(name)
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density")

    ax.legend()

fig.suptitle(
    "Validation Anomaly Score Distribution"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "12_score_distribution.png",
    dpi=180
)

plt.close(fig)


# ============================================================
# 19. 오탐이 가장 높은 파일의 시계열 비교
# ============================================================

worst_file = file_df.sort_values(
    "false_positive_rate",
    ascending=False
).iloc[0]["file"]

mask = files == worst_file

yy = y_true[mask]
original = old_pred[mask]
optimized = best_pred[mask]

time_axis = np.arange(len(yy))

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 6),
    sharex=True
)

axes[0].step(
    time_axis,
    yy,
    where="post",
    label="Ground Truth",
    linewidth=2
)

axes[0].step(
    time_axis,
    original,
    where="post",
    label="Original AE",
    alpha=0.7
)

axes[1].step(
    time_axis,
    yy,
    where="post",
    label="Ground Truth",
    linewidth=2
)

axes[1].step(
    time_axis,
    optimized,
    where="post",
    label=f"Selected: {best_method}",
    alpha=0.7
)

for ax in axes:

    ax.set_ylim(-0.1, 1.2)
    ax.set_ylabel("Anomaly (0/1)")

    ax.legend()
    ax.grid(alpha=0.2)

axes[-1].set_xlabel(
    "Sample Index"
)

fig.suptitle(
    f"Worst False Positive File: {worst_file}"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "13_example_timeline.png",
    dpi=180
)

plt.close(fig)


# ============================================================
# 20. 결과 요약 및 저장
# ============================================================

improvement = (
    float(best["f1_without_pa"])
    - float(old_metrics["f1"])
)

summary_lines = [
    "SKAB STEP 4 RESULT",
    "All results are VALIDATION only.",
    "Test data was not used.",
    "",
    f"Original AE F1: {old_metrics['f1']:.6f}",
    f"Original Precision: {old_metrics['precision']:.6f}",
    f"Original Recall: {old_metrics['recall']:.6f}",
    f"Original AUPRC: {old_metrics['auprc']:.6f}",
    f"Original FP: {old_metrics['FP']}",
    "",
    f"Selected method: {best_method}",
    f"Selected Threshold: {best['threshold']:.9g}",
    f"Selected F1 Without PA: {best['f1_without_pa']:.6f}",
    f"Selected F1 With PA: {best['f1_with_pa']:.6f}",
    f"Selected Precision: {best['precision_without_pa']:.6f}",
    f"Selected Recall: {best['recall_without_pa']:.6f}",
    f"Selected AUPRC: {best['auprc']:.6f}",
    f"Selected FP: {int(best['FP'])}",
    f"F1 Improvement: {improvement:+.6f}",
    "",
    f"Events Hit: {int(best['events_hit'])}/{int(best['events_total'])}",
    f"Mean Detection Delay: {best['mean_delay_samples']:.2f} samples",
    "",
    "Label use:",
    "Train normal filtering: YES",
    "Autoencoder training loss labels: NO",
    "Validation model/threshold selection: YES",
    "Test labels: NOT USED",
    "",
    "Point Adjustment is evaluation only.",
    "Model selection used WITHOUT PA F1.",
    "Repeated validation tuning may overfit validation.",
]

summary_text = "\n".join(
    summary_lines
)

(OUTPUT_DIR / "00_summary.txt").write_text(
    summary_text,
    encoding="utf-8"
)

selection_info = {
    "selected_method": best_method,
    "threshold": float(best["threshold"]),
    "validation_f1_without_pa": float(
        best["f1_without_pa"]
    ),
    "selected_on_validation_only": True,
    "test_used": False,
}

with open(
    OUTPUT_DIR / "14_frozen_selection.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        selection_info,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\n" + "=" * 70)
print("STEP 4 COMPLETE")
print("=" * 70)

print(summary_text)

print("\nRESULTS SAVED TO:")
print(OUTPUT_DIR)

print("\n정상 종료")
