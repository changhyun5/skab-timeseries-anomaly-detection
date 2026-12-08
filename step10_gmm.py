
# -*- coding: utf-8 -*-
"""
SKAB STEP 10: GMM / Validation ONLY
Test 데이터는 읽지 않습니다.

pip install numpy pandas scikit-learn matplotlib joblib
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from sklearn.exceptions import ConvergenceWarning


# ====================================================
# 1. 기존 프로젝트 폴더
# ====================================================

ROOT = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master"
)

DATA = ROOT / "data"

MANIFEST = (
    ROOT / "skab_step2_results"
    / "01_split_manifest.csv"
)

OUT = ROOT / "skab_step10_gmm_results"
OUT.mkdir(parents=True, exist_ok=True)


# ====================================================
# 2. 입력 센서와 GMM 탐색 범위
# ====================================================

ALL = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]

FEATURES = {
    "FLOW_TEMP_3": [
        "Volume Flow RateRMS",
        "Temperature",
        "Thermocouple",
    ],
    "ALL_8": ALL,
}

COMPONENTS = [1, 2, 3, 4, 6]
COV_TYPES = ["diag", "full"]

MODES = {
    "raw": 1,
    "mean_30": 30,
}


# ====================================================
# 3. PPT 다크 네이비 그래프 테마
# ====================================================

BG = "#050A12"
PANEL = "#102536"
TEXT = "#EDF4FB"

CYAN = "#16B9F2"
TEAL = "#1CC6B4"
ORANGE = "#F5A94F"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.edgecolor": "#35546B",
    "axes.unicode_minus": False,
})

try:
    from matplotlib.font_manager import fontManager

    if "Malgun Gothic" in {
        f.name for f in fontManager.ttflist
    }:
        plt.rcParams["font.family"] = "Malgun Gothic"

except ImportError:
    pass


# ====================================================
# 4. 기존 Train / Validation 데이터 로딩
# ====================================================

def load_data():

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
            "Manifest 컬럼 누락: "
            + str(required - set(mf.columns))
        )

    counts = (
        mf.groupby("split")
        .size()
        .to_dict()
    )

    print("Manifest 분할:", counts)

    expected = [21, 7, 7]

    actual = [
        counts.get(x, 0)
        for x in ["train", "validation", "test"]
    ]

    if actual != expected:
        raise ValueError(
            "Step2 분할이 21/7/7이 아닙니다."
        )

    train_normal = []
    val = []

    # Test 원본은 절대 읽지 않음
    selected_mf = mf[
        mf["split"].isin(["train", "validation"])
    ]

    for r in selected_mf.itertuples(index=False):

        relative = (
            str(r.file)
            .replace("\\", "/")
            .lstrip("/")
        )

        if ".." in Path(relative).parts:
            raise ValueError(
                "비정상 경로: " + relative
            )

        df = pd.read_csv(
            DATA / relative,
            sep=";",
        )

        x = (
            df[ALL]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(float)
        )

        if not np.isfinite(x).all():
            raise ValueError(
                relative + ": NaN/Inf 발견"
            )

        if "anomaly" in df.columns:

            y = pd.to_numeric(
                df["anomaly"],
                errors="raise",
            ).to_numpy(int)

        elif r.group == "anomaly-free":

            y = np.zeros(
                len(df),
                dtype=int,
            )

        else:
            raise ValueError(
                relative + ": anomaly 라벨 누락"
            )

        if not np.isin(y, [0, 1]).all():
            raise ValueError(
                relative + ": 라벨 값 오류"
            )

        if (
            len(y) != int(r.rows)
            or int(y.sum()) != int(r.anomaly_rows)
        ):
            raise ValueError(
                relative
                + ": Step2 manifest와 데이터 불일치"
            )

        if r.split == "train":

            # 학습 파일에서 정상 표본만 선택
            train_normal.append(
                x[y == 0]
            )

        else:

            val.append({
                "file": relative,
                "group": str(r.group),
                "x": x,
                "y": y,
            })

    return np.concatenate(train_normal), val


# ====================================================
# 5. Precision / Recall / F1 / FP / FN
# ====================================================

def metrics(y, pred):

    p, r, f1, _ = precision_recall_fscore_support(
        y,
        pred,
        average="binary",
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    fpr = (
        fp / (fp + tn)
        if fp + tn
        else 0.0
    )

    return {
        "f1": float(f1),
        "P": float(p),
        "R": float(r),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "FPR": float(fpr),
    }


# ====================================================
# 6. Validation 기준 최적 Threshold 선택
# ====================================================

def threshold_for_f1(y, score):

    p, r, t = precision_recall_curve(
        y,
        score,
    )

    f1 = (
        2 * p[:-1] * r[:-1]
        / np.maximum(
            p[:-1] + r[:-1],
            1e-15,
        )
    )

    where = np.flatnonzero(
        np.isclose(
            f1,
            f1.max(),
            atol=1e-12,
            rtol=1e-9,
        )
    )

    # F1 동률이면 Precision,
    # 그다음 높은 Threshold 우선
    i = max(
        where,
        key=lambda k: (p[k], t[k]),
    )

    return float(t[i])


# ====================================================
# 7. Point Adjustment: 평가에만 적용
# ====================================================

def pa_per_file(val, pred):

    out = []
    off = 0

    for f in val:

        n = len(f["y"])
        y = f["y"]

        p = pred[off:off+n].copy()
        off += n

        edges = np.diff(
            np.r_[0, y, 0]
        )

        starts = np.flatnonzero(
            edges == 1
        )

        ends = np.flatnonzero(
            edges == -1
        )

        for start, end in zip(starts, ends):

            if p[start:end].any():
                p[start:end] = 1

        out.append(p)

    return np.concatenate(out)


# ====================================================
# 8. 이벤트 최초 탐지 지연
# ====================================================

def detection_stats(val, pred):

    total = 0
    hits = 0
    delays = []
    off = 0

    for f in val:

        y = f["y"]
        n = len(y)

        p = pred[off:off+n]
        off += n

        edges = np.diff(
            np.r_[0, y, 0]
        )

        starts = np.flatnonzero(
            edges == 1
        )

        ends = np.flatnonzero(
            edges == -1
        )

        for start, end in zip(starts, ends):

            total += 1

            detected = np.flatnonzero(
                p[start:end] == 1
            )

            if len(detected):
                hits += 1
                delays.append(
                    int(detected[0])
                )

    mean_delay = (
        float(np.mean(delays))
        if delays
        else np.nan
    )

    return hits, total, mean_delay


# ====================================================
# 9. 파일별 / 그룹별 오류 분석
# ====================================================

def group_report(val, pred):

    rows = []
    off = 0

    for f in val:

        n = len(f["y"])

        rows.append({
            "file": f["file"],
            "group": f["group"],
            **metrics(
                f["y"],
                pred[off:off+n],
            ),
        })

        off += n

    files = pd.DataFrame(rows)

    files.to_csv(
        OUT / "04_validation_by_file.csv",
        index=False,
        encoding="utf-8-sig",
    )

    groups = []

    for group, x in files.groupby("group"):

        tp, fp, fn, tn = [
            int(x[k].sum())
            for k in ("TP", "FP", "FN", "TN")
        ]

        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)

        F1 = (
            2 * P * R / max(P + R, 1e-15)
        )

        FPR = fp / max(fp + tn, 1)

        groups.append({
            "group": group,
            "P": P,
            "R": R,
            "F1": F1,
            "FPR": FPR,
            "FP": fp,
            "FN": fn,
        })

    g = (
        pd.DataFrame(groups)
        .sort_values("group")
    )

    g.to_csv(
        OUT / "03_validation_by_group.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return g


# ====================================================
# 10. 발표용 그래프 생성
# ====================================================

def plots(table, best, y, score, group):

    def figure(title):

        fig, ax = plt.subplots(
            figsize=(10, 5.4)
        )

        ax.set_title(
            title,
            fontweight="bold",
            fontsize=16,
            pad=16,
        )

        ax.grid(
            axis="y",
            alpha=0.25,
        )

        ax.set_axisbelow(True)

        return fig, ax

    def save(fig, filename):

        fig.tight_layout()

        fig.savefig(
            OUT / filename,
            dpi=220,
            bbox_inches="tight",
            facecolor=BG,
        )

        plt.close(fig)

    # -----------------------------------
    # 그림 01: 후보별 F1
    # -----------------------------------

    pivot = table.pivot(
        index="model",
        columns="mode",
        values="f1_without_pa",
    )

    pivot["max"] = pivot.max(axis=1)

    top = (
        pivot.sort_values(
            "max",
            ascending=False,
        )
        .head(10)
        .iloc[::-1]
    )

    fig, ax = figure(
        "GMM Validation F1 - Top 10 Configurations"
    )

    pos = np.arange(len(top))

    ax.barh(
        pos - 0.18,
        top["raw"],
        height=0.35,
        color=CYAN,
        label="Raw",
    )

    ax.barh(
        pos + 0.18,
        top["mean_30"],
        height=0.35,
        color=TEAL,
        label="Mean30",
    )

    ax.set_yticks(
        pos,
        top.index,
        fontsize=8,
    )

    ax.set_xlim(0, 1)

    ax.legend(
        facecolor=PANEL,
        labelcolor=TEXT,
    )

    save(
        fig,
        "01_gmm_candidates.png",
    )

    # -----------------------------------
    # 그림 02: Precision-Recall Curve
    # -----------------------------------

    p, r, ts = precision_recall_curve(
        y,
        score,
    )

    ap = average_precision_score(
        y,
        score,
    )

    fig, ax = figure(
        f"GMM Validation Precision-Recall (AP={ap:.4f})"
    )

    ax.plot(
        r,
        p,
        color=CYAN,
        lw=2,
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
    )

    ax.legend(
        facecolor=PANEL,
        labelcolor=TEXT,
    )

    save(
        fig,
        "02_gmm_pr_curve.png",
    )

    # -----------------------------------
    # 그림 03: Threshold Sweep
    # -----------------------------------

    f1 = (
        2 * p[:-1] * r[:-1]
        / np.maximum(
            p[:-1] + r[:-1],
            1e-15,
        )
    )

    fig, ax = figure(
        "GMM Validation F1 vs Threshold"
    )

    ax.plot(
        ts,
        f1,
        color=TEAL,
    )

    ax.axvline(
        best["threshold"],
        ls="--",
        color=ORANGE,
        label=(
            f"Best threshold="
            f"{best['threshold']:.5g}"
        ),
    )

    x0 = min(
        float(ts.min()),
        best["threshold"],
    )

    x1 = max(
        float(np.quantile(ts, 0.98)),
        best["threshold"],
    )

    if x1 > x0:
        ax.set_xlim(
            x0,
            x1 + 0.05 * (x1 - x0),
        )

    ax.set(
        xlabel="Negative log-likelihood",
        ylabel="F1 Without PA",
        ylim=(0, 1),
    )

    ax.legend(
        facecolor=PANEL,
        labelcolor=TEXT,
    )

    save(
        fig,
        "03_gmm_threshold_sweep.png",
    )

    # -----------------------------------
    # 그림 04: 그룹별 FPR / Recall
    # -----------------------------------

    fig, ax = figure(
        "GMM Validation Group FPR / Recall"
    )

    pos = np.arange(len(group))

    ax.bar(
        pos - 0.18,
        group["FPR"] * 100,
        0.36,
        color=ORANGE,
        label="FPR (%)",
    )

    ax.bar(
        pos + 0.18,
        group["R"] * 100,
        0.36,
        color=TEAL,
        label="Recall (%)",
    )

    ax.set_xticks(
        pos,
        group["group"],
    )

    ax.set_ylim(0, 105)

    ax.legend(
        facecolor=PANEL,
        labelcolor=TEXT,
    )

    save(
        fig,
        "04_gmm_group_fpr_recall.png",
    )

    # -----------------------------------
    # 그림 05: 기존 모델과 비교
    # -----------------------------------

    fig, ax = figure(
        "Validation F1 (Without PA): Existing vs GMM"
    )

    values = [
        0.546066,
        0.749403,
        best["f1_without_pa"],
    ]

    bars = ax.bar(
        [
            "IF Step2",
            "AE Step6",
            "GMM Step10",
        ],
        values,
        color=[
            "#548CF4",
            ORANGE,
            TEAL,
        ],
    )

    for item in bars:

        ax.text(
            item.get_x()
            + item.get_width() / 2,
            item.get_height() + 0.012,
            f"{item.get_height():.4f}",
            ha="center",
            weight="bold",
        )

    ax.set(
        ylim=(0, 1),
        ylabel="Validation F1",
    )

    save(
        fig,
        "05_gmm_vs_existing_val.png",
    )


# ====================================================
# 11. GMM 전체 실험 실행
# ====================================================

def main():

    print("=" * 65)
    print("SKAB STEP10 | GMM | VALIDATION ONLY")
    print("Train normal labels: filtering only")
    print("GMM Fit labels: NONE")
    print("Threshold: Validation F1 WITHOUT PA")
    print("Test: NEVER READ")
    print("=" * 65)

    train, val = load_data()

    y = np.concatenate([
        f["y"]
        for f in val
    ])

    print(
        f"TRAIN normal={len(train):,}"
        f" | VALIDATION={len(y):,}"
        f" | Anomaly={y.sum():,}"
    )

    results = []
    best_pack = None

    # 센서 3개와 8개 비교
    for feat_name, features in FEATURES.items():

        ix = [
            ALL.index(c)
            for c in features
        ]

        # StandardScaler는 Train 정상 데이터에만 fit
        scaler = StandardScaler().fit(
            train[:, ix]
        )

        z_train = scaler.transform(
            train[:, ix]
        )

        z_val = [
            scaler.transform(
                f["x"][:, ix]
            )
            for f in val
        ]

        # 혼합분포 개수 탐색
        for k in COMPONENTS:

            # 공분산 구조 탐색
            for cov in COV_TYPES:

                name = (
                    f"{feat_name}_K{k}_{cov}"
                )

                gm = GaussianMixture(
                    n_components=k,
                    covariance_type=cov,
                    reg_covar=1e-4,
                    max_iter=250,
                    n_init=2,
                    random_state=42,
                )

                try:

                    with warnings.catch_warnings(
                        record=True
                    ) as wrns:

                        warnings.simplefilter(
                            "always",
                            ConvergenceWarning,
                        )

                        # 정상 데이터만 학습
                        gm.fit(z_train)

                    # GMM anomaly score
                    # 정상 분포 가능도가 낮을수록 큰 점수
                    raw = [
                        -gm.score_samples(z)
                        for z in z_val
                    ]

                except (
                    ValueError,
                    np.linalg.LinAlgError,
                ) as exc:

                    print(
                        "SKIP",
                        name,
                        exc,
                    )

                    continue

                if not gm.converged_:
                    print(
                        "[WARN] EM not converged:",
                        name,
                    )

                # Raw / Mean30 각각 평가
                for mode, win in MODES.items():

                    score = np.concatenate([
                        pd.Series(a)
                        .rolling(
                            win,
                            min_periods=1,
                        )
                        .mean()
                        .to_numpy()

                        for a in raw
                    ])

                    # 파일마다 rolling 초기화
                    # 미래 데이터 사용 없음

                    thr = threshold_for_f1(
                        y,
                        score,
                    )

                    pred = (
                        score >= thr
                    ).astype(int)

                    normal = metrics(
                        y,
                        pred,
                    )

                    pa = metrics(
                        y,
                        pa_per_file(val, pred),
                    )

                    hits, events, delay = detection_stats(
                        val,
                        pred,
                    )

                    record = {
                        "model": name,
                        "feature_set": feat_name,
                        "components": k,
                        "covariance": cov,
                        "mode": mode,
                        "threshold": thr,

                        "f1_without_pa": normal["f1"],
                        "precision": normal["P"],
                        "recall": normal["R"],

                        "auprc_ap": float(
                            average_precision_score(
                                y,
                                score,
                            )
                        ),

                        "f1_with_pa": pa["f1"],
                        "precision_with_pa": pa["P"],
                        "recall_with_pa": pa["R"],

                        "TP": normal["TP"],
                        "FP": normal["FP"],
                        "FN": normal["FN"],
                        "TN": normal["TN"],
                        "FPR": normal["FPR"],

                        "events_hit": hits,
                        "total_events": events,
                        "delay_samples": delay,

                        "converged": bool(
                            gm.converged_
                        ),
                    }

                    results.append(record)

                    # 최종 선정 기준:
                    # Validation F1 WITHOUT PA
                    if (
                        best_pack is None

                        or (
                            record["f1_without_pa"],
                            record["auprc_ap"],
                            -record["FP"],
                        ) > (
                            best_pack["row"]["f1_without_pa"],
                            best_pack["row"]["auprc_ap"],
                            -best_pack["row"]["FP"],
                        )
                    ):

                        best_pack = {
                            "row": record,
                            "model": gm,
                            "scaler": scaler,
                            "columns": features,
                            "score": score,
                            "pred": pred,
                        }

                print(
                    name,
                    "RAW F1",
                    f"{results[-2]['f1_without_pa']:.4f}",
                    "Mean30 F1",
                    f"{results[-1]['f1_without_pa']:.4f}",
                )

    if best_pack is None:
        raise RuntimeError(
            "GMM 후보 모두 학습 실패"
        )

    # -----------------------------------
    # 전체 결과 저장
    # -----------------------------------

    table = (
        pd.DataFrame(results)
        .sort_values(
            "f1_without_pa",
            ascending=False,
        )
    )

    table.to_csv(
        OUT / "01_gmm_all_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best = best_pack["row"]

    pd.DataFrame([best]).to_csv(
        OUT / "02_best_gmm.csv",
        index=False,
        encoding="utf-8-sig",
    )

    by_group = group_report(
        val,
        best_pack["pred"],
    )

    # 추후 실행용으로 모델과 scaler 함께 저장
    joblib.dump(
        {
            "model": best_pack["model"],
            "scaler": best_pack["scaler"],
            "features": best_pack["columns"],
            "mode": best["mode"],
            "threshold": best["threshold"],
        },
        OUT / "06_gmm_frozen.joblib",
    )

    # 그래프 5개
    plots(
        table,
        best,
        y,
        best_pack["score"],
        by_group,
    )

    summary = {
        "best": best,
        "train_normal_rows": int(len(train)),
        "validation_rows": int(len(y)),
        "val_anomalies": int(y.sum()),
        "test_used": False,
        "selection": "Validation F1 Without PA",
        "label_use": (
            "train label for normal filtering; "
            "val label for threshold selection"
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

    # -----------------------------------
    # 최종 결과 출력
    # -----------------------------------

    print()
    print("=" * 65)
    print("STEP10 GMM COMPLETE - VALIDATION ONLY")

    print(
        "BEST:",
        best["model"],
        "mode:",
        best["mode"],
    )

    print(
        "Threshold:",
        f"{best['threshold']:.8g}",
    )

    print(
        f"WITHOUT PA: "
        f"F1={best['f1_without_pa']:.4f}, "
        f"P={best['precision']:.4f}, "
        f"R={best['recall']:.4f}, "
        f"AP={best['auprc_ap']:.4f}"
    )

    print(
        f"WITH PA: "
        f"F1={best['f1_with_pa']:.4f}, "
        f"P={best['precision_with_pa']:.4f}, "
        f"R={best['recall_with_pa']:.4f}"
    )

    print(
        f"FP={best['FP']} "
        f"FN={best['FN']} "
        f"| Hit={best['events_hit']}"
        f"/{best['total_events']} "
        f"| Delay={best['delay_samples']:.2f} samples"
    )

    print(
        "Existing AE Validation F1=0.7494 "
        f"| GMM-AE="
        f"{best['f1_without_pa'] - 0.749403:+.4f}"
    )

    print("RESULTS:", OUT)
    print("TEST NOT USED")


if __name__ == "__main__":
    main()
