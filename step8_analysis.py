
# ============================================================
# SKAB PROJECT 3 - STEP 8
# Final Test Error Analysis
#
# Step 7 결과 파일만 사용
# 모델 재학습 없음
# Threshold 변경 없음
# Test 데이터를 이용한 추가 최적화 없음
#
# pip install numpy pandas scikit-learn matplotlib
# ============================================================

from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)


# ============================================================
# 1. 경로 및 모델 설정
# ============================================================

ROOT = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master"
)

SOURCE = ROOT / "skab_step7_final_test"

OUT = ROOT / "skab_step8_analysis"

MODELS = [
    "IsolationForest",
    "MaxAbsZscore",
    "AE_32_16_B3_Mean30",
]

SHORT_NAMES = {
    "IsolationForest": "IF",
    "MaxAbsZscore": "Z-score",
    "AE_32_16_B3_Mean30": "AE (Final)",
}


# ============================================================
# 2. Step 7 결과 불러오기
# ============================================================

def load_results():

    paths = {
        "metrics": SOURCE / "01_final_test_metrics.csv",
        "groups": SOURCE / "02_final_test_by_group.csv",
        "events": SOURCE / "03_final_test_event_delays.csv",
        "predictions": SOURCE / "04_final_test_predictions.csv",
    }

    complete_path = (
        SOURCE / "00_FINAL_TEST_COMPLETE.json"
    )

    for path in list(paths.values()) + [complete_path]:

        if not path.exists():
            raise FileNotFoundError(
                f"필요한 파일이 없습니다: {path}"
            )

    with open(complete_path, encoding="utf-8") as f:
        completed = json.load(f)

    if completed.get("status") != "FINAL_TEST_COMPLETE":
        raise ValueError(
            "Step 7 최종 평가가 완료되지 않았습니다."
        )

    result = {}

    for name, path in paths.items():
        result[name] = pd.read_csv(
            path,
            encoding="utf-8-sig"
        )

    return result


# ============================================================
# 3. 데이터 검증
# ============================================================

def check_predictions(df):

    required = [
        "model",
        "file",
        "group",
        "row_index",
        "ground_truth",
        "anomaly_score",
        "prediction_without_pa",
        "prediction_with_pa",
    ]

    for col in required:

        if col not in df.columns:
            raise ValueError(
                f"필수 컬럼 누락: {col}"
            )

    if df[required].isna().any().any():
        raise ValueError(
            "예측 데이터에 결측값이 있습니다."
        )

    if set(df["model"]) != set(MODELS):
        raise ValueError(
            "Step 7 모델 목록이 일치하지 않습니다."
        )

    if df.duplicated(
        ["model", "file", "row_index"]
    ).any():
        raise ValueError(
            "중복된 예측 행이 있습니다."
        )

    # 모델별 동일한 Test 데이터 사용 확인
    reference = None

    for model in MODELS:

        block = df[
            df["model"] == model
        ].sort_values(
            ["file", "row_index"]
        )

        keys = block[
            [
                "file",
                "row_index",
                "group",
                "ground_truth"
            ]
        ].reset_index(drop=True)

        if reference is None:
            reference = keys

        elif not reference.equals(keys):
            raise ValueError(
                f"모델별 Test 데이터가 다릅니다: {model}"
            )

    # PA가 정상 구간을 바꾸지 않았는지 검사
    changed = (
        df["prediction_without_pa"]
        != df["prediction_with_pa"]
    )

    if (
        df.loc[changed, "ground_truth"] != 1
    ).any():
        raise ValueError(
            "PA가 정상 구간까지 변경했습니다."
        )

    print("Test 데이터 및 PA 일관성 검증 완료")
    print("Test samples:", len(reference))
    print("Test files:", reference["file"].nunique())


# ============================================================
# 4. 연속 오탐 구간 개수
# ============================================================

def count_false_alarm_runs(y, pred):

    false_alarm = (
        (y == 0) & (pred == 1)
    ).astype(int)

    previous = np.r_[
        0,
        false_alarm[:-1]
    ]

    starts = (
        (false_alarm == 1)
        & (previous == 0)
    )

    return int(starts.sum())


# ============================================================
# 5. 성능 계산 함수
# ============================================================

def calculate_metrics(y, pred, scores):

    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    scores = np.asarray(scores, dtype=float)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    result = {
        "rows": int(len(y)),
        "normal_rows": int((y == 0).sum()),
        "anomaly_rows": int(y.sum()),

        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),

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

        "FPR": (
            float(fp / (fp + tn))
            if fp + tn > 0
            else np.nan
        ),

        "AUPRC": (
            float(
                average_precision_score(
                    y, scores
                )
            )
            if len(np.unique(y)) == 2
            else np.nan
        ),

        "false_alarm_runs":
            count_false_alarm_runs(y, pred),
    }

    return result


# ============================================================
# 6. 전체 / 그룹별 / 파일별 분석
# ============================================================

def analyze_predictions(df, step7_metrics):

    overall_rows = []
    group_rows = []
    file_rows = []

    for model in MODELS:

        block = df[
            df["model"] == model
        ].sort_values(
            ["file", "row_index"]
        )

        y = block["ground_truth"].to_numpy()
        scores = block["anomaly_score"].to_numpy()

        pred = block[
            "prediction_without_pa"
        ].to_numpy()

        pred_pa = block[
            "prediction_with_pa"
        ].to_numpy()

        normal = calculate_metrics(
            y, pred, scores
        )

        pa = calculate_metrics(
            y, pred_pa, scores
        )

        # Step 7 결과와 일치하는지 확인
        reported = step7_metrics[
            (step7_metrics["model"] == model)
            &
            (
                step7_metrics["protocol"]
                == "WITHOUT_PA"
            )
        ]

        if len(reported) != 1:
            raise ValueError(
                f"Step 7 평가 결과 누락: {model}"
            )

        row = reported.iloc[0]

        for key in ["TP", "FP", "FN", "TN"]:

            if int(row[key]) != normal[key]:
                raise ValueError(
                    f"Step 7 성능 불일치: {model}, {key}"
                )

        overall_rows.append({
            "model": model,
            **normal,

            "f1_with_pa": pa["f1"],
            "precision_with_pa": pa["precision"],
            "recall_with_pa": pa["recall"],

            "pa_f1_increase":
                pa["f1"] - normal["f1"],
        })

        # 그룹별 분석
        for group, g in block.groupby("group"):

            gy = g["ground_truth"].to_numpy()
            gp = g[
                "prediction_without_pa"
            ].to_numpy()

            gs = g["anomaly_score"].to_numpy()

            gpa = g[
                "prediction_with_pa"
            ].to_numpy()

            gm = calculate_metrics(
                gy, gp, gs
            )

            pa_gm = calculate_metrics(
                gy, gpa, gs
            )

            group_rows.append({
                "model": model,
                "group": group,

                **gm,

                "f1_with_pa": pa_gm["f1"],

                "FP_share_percent": (
                    100 * gm["FP"] / normal["FP"]
                    if normal["FP"] > 0
                    else 0
                ),
            })

        # 파일별 분석
        for filename, g in block.groupby("file"):

            fm = calculate_metrics(
                g["ground_truth"].to_numpy(),
                g["prediction_without_pa"].to_numpy(),
                g["anomaly_score"].to_numpy()
            )

            file_rows.append({
                "model": model,
                "file": filename,
                "group": g["group"].iloc[0],

                **fm,
            })

    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(group_rows),
        pd.DataFrame(file_rows),
    )


# ============================================================
# 7. 이상 이벤트 탐지 지연 분석
# ============================================================

def analyze_events(events, file_results):

    events = events.copy()

    group_mapping = (
        file_results
        .drop_duplicates("file")
        .set_index("file")["group"]
        .to_dict()
    )

    events["group"] = (
        events["file"].map(group_mapping)
    )

    # 탐지 지연을 이벤트 길이 대비 비율로 표현
    events["delay_fraction"] = (
        events["first_hit_delay_samples"]
        / events["event_length_samples"]
    )

    summary = []

    for model in MODELS:

        block = events[
            events["model"] == model
        ]

        detected = block[
            block["hit"] == 1
        ]

        delays = detected[
            "first_hit_delay_samples"
        ].dropna()

        summary.append({
            "model": model,

            "total_events": len(block),

            "detected_events":
                int(block["hit"].sum()),

            "event_hit_rate":
                float(block["hit"].mean()),

            "mean_delay_samples":
                float(delays.mean()),

            "median_delay_samples":
                float(delays.median()),

            "max_delay_samples":
                float(delays.max()),

            "mean_delay_fraction":
                float(block["delay_fraction"].mean()),
        })

    return (
        events,
        pd.DataFrame(summary)
    )


# ============================================================
# 8. 그룹별 FPR / Recall 그래프
# ============================================================

def plot_group_metrics(group_df):

    groups = sorted(
        group_df["group"].unique()
    )

    x = np.arange(len(groups))

    width = 0.25

    charts = [
        (
            "FPR",
            "Test False Positive Rate by Group",
            "05_group_fpr.png"
        ),
        (
            "recall",
            "Test Recall by Group",
            "06_group_recall.png"
        ),
    ]

    for metric, title, filename in charts:

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        for i, model in enumerate(MODELS):

            values = []

            for group in groups:

                row = group_df[
                    (group_df["model"] == model)
                    &
                    (group_df["group"] == group)
                ].iloc[0]

                values.append(
                    row[metric] * 100
                )

            ax.bar(
                x + (i - 1) * width,
                values,
                width=width,
                label=SHORT_NAMES[model]
            )

        ax.set_xticks(x, groups)

        ax.set_ylim(0, 105)

        ax.set_ylabel("Percent (%)")

        ax.set_title(title + " (Without PA)")

        ax.legend()
        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            OUT / filename,
            dpi=180
        )

        plt.close(fig)


# ============================================================
# 9. 모델별 FP / FN 비교 그래프
# ============================================================

def plot_fp_fn(overall):

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    table = overall.set_index("model")

    x = np.arange(len(MODELS))
    width = 0.35

    ax.bar(
        x - width / 2,
        table.loc[MODELS, "FP"],
        width,
        label="False Positives (FP)"
    )

    ax.bar(
        x + width / 2,
        table.loc[MODELS, "FN"],
        width,
        label="False Negatives (FN)"
    )

    ax.set_xticks(
        x,
        [SHORT_NAMES[m] for m in MODELS]
    )

    ax.set_ylabel("Number of Samples")

    ax.set_title(
        "Final Test - FP and FN Comparison"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "07_fp_fn_comparison.png",
        dpi=180
    )

    plt.close(fig)


# ============================================================
# 10. 파일별 최초 탐지 지연 그래프
# ============================================================

def plot_event_delays(events):

    names = sorted(
        events["file"].unique()
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    x = np.arange(len(names))
    width = 0.26

    for i, model in enumerate(MODELS):

        block = events[
            events["model"] == model
        ]

        delays = []

        for filename in names:

            matching = block[
                block["file"] == filename
            ]

            detected = matching[
                matching["hit"] == 1
            ]

            if len(detected):
                delay = detected[
                    "first_hit_delay_samples"
                ].min()
            else:
                delay = np.nan

            delays.append(delay)

        ax.bar(
            x + (i - 1) * width,
            delays,
            width=width,
            label=SHORT_NAMES[model]
        )

    ax.set_xticks(
        x,
        names,
        rotation=25,
        ha="right"
    )

    ax.set_ylabel(
        "First Detection Delay (samples)"
    )

    ax.set_title(
        "Test Event Detection Delay"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "08_event_delays.png",
        dpi=180
    )

    plt.close(fig)


# ============================================================
# 11. 파일별 F1 비교 그래프
# ============================================================

def plot_file_f1(file_df):

    filenames = sorted(
        file_df["file"].unique()
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    x = np.arange(len(filenames))
    width = 0.26

    for i, model in enumerate(MODELS):

        block = file_df[
            file_df["model"] == model
        ].set_index("file")

        values = block.loc[
            filenames, "f1"
        ]

        ax.bar(
            x + (i - 1) * width,
            values,
            width=width,
            label=SHORT_NAMES[model]
        )

    ax.set_xticks(
        x,
        filenames,
        rotation=25,
        ha="right"
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("F1 Without PA")

    ax.set_title(
        "Test F1 by Experiment File"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "09_file_f1.png",
        dpi=180
    )

    plt.close(fig)


# ============================================================
# 12. 메인 분석
# ============================================================

def main():

    print("=" * 70)
    print("SKAB STEP 8 - FINAL TEST ERROR ANALYSIS")
    print("=" * 70)

    print("Model training: NO")
    print("Threshold tuning: NO")
    print("Test-based selection: NO")

    data = load_results()

    predictions = data["predictions"]

    check_predictions(predictions)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        overall,
        group_results,
        file_results
    ) = analyze_predictions(
        predictions,
        data["metrics"]
    )

    (
        events,
        event_summary
    ) = analyze_events(
        data["events"],
        file_results
    )

    # 결과 CSV 저장
    overall.to_csv(
        OUT / "01_overall_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    group_results.to_csv(
        OUT / "02_group_diagnostics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    file_results.to_csv(
        OUT / "03_file_diagnostics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    events.to_csv(
        OUT / "04_event_details.csv",
        index=False,
        encoding="utf-8-sig"
    )

    event_summary.to_csv(
        OUT / "04_event_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 시각화
    plot_group_metrics(group_results)

    plot_fp_fn(overall)

    plot_event_delays(events)

    plot_file_f1(file_results)

    # 핵심 비교
    table = overall.set_index("model")

    ae = table.loc["AE_32_16_B3_Mean30"]
    iso = table.loc["IsolationForest"]

    f1_difference = (
        ae["f1"] - iso["f1"]
    )

    fp_reduction = (
        iso["FP"] - ae["FP"]
    )

    fp_reduction_pct = (
        fp_reduction / iso["FP"] * 100
    )

    fn_difference = (
        ae["FN"] - iso["FN"]
    )

    print("\n========== OVERALL TEST ==========")

    print(
        overall[
            [
                "model",
                "f1",
                "precision",
                "recall",
                "AUPRC",
                "FP",
                "FN",
                "FPR",
                "f1_with_pa",
            ]
        ].to_string(index=False)
    )

    print("\n========== GROUP ANALYSIS ==========")

    print(
        group_results[
            [
                "model",
                "group",
                "f1",
                "recall",
                "FPR",
                "FP",
                "FN",
                "FP_share_percent"
            ]
        ].to_string(index=False)
    )

    print("\n========== EVENT ANALYSIS ==========")

    print(
        event_summary.to_string(index=False)
    )

    print("\n========== AE vs Isolation Forest ==========")

    print(f"F1 차이: {f1_difference:+.4f}")

    print(
        f"오탐 감소: {fp_reduction}개 "
        f"({fp_reduction_pct:.2f}%)"
    )

    print(
        f"미탐 증가: {int(fn_difference):+d}개"
    )

    # 주요 요약 텍스트 자동 저장
    summary_lines = [
        "SKAB STEP 8 FINAL TEST ANALYSIS",
        "",
        "모델 재학습 없음",
        "임계값 재조정 없음",
        "Test 결과를 이용한 모델 재선정 없음",
        "",
        f"AE F1: {ae['f1']:.6f}",
        f"Isolation Forest F1: {iso['f1']:.6f}",
        f"F1 Difference: {f1_difference:+.6f}",
        "",
        f"False Positive Reduction: {fp_reduction}",
        f"FP Reduction Rate: {fp_reduction_pct:.2f}%",
        f"Additional False Negatives: {fn_difference}",
        "",
        "See group/file/event CSV files for details.",
        "Event delays are measured in samples, not seconds.",
        "PA is evaluation only.",
        "Do not retune the model using Test results.",
    ]

    (
        OUT / "00_summary.txt"
    ).write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("STEP 8 COMPLETE")
    print("=" * 70)

    print("Results saved to:")
    print(OUT)


if __name__ == "__main__":
    main()
