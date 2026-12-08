
# -*- coding: utf-8 -*-
"""
SKAB STEP 9: 데이터 심화 분석 및 PPT 그림 생성

분석 대상:
- 기존 Step 2의 Train / Validation 파일만 사용
- Test 원본 파일은 읽지 않음

생성 파일:
- PNG 그래프 6개
- SVG 그래프 6개
- 전체 미리보기 PNG
- 데이터 분석 CSV 3개
- 분석 결과 요약 TXT

모델 재학습 없음
임계값 조정 없음
Test 기반 모델 선정 없음

필요 패키지:
pip install numpy pandas matplotlib pillow
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

from PIL import Image, ImageDraw, ImageFont


# ==========================================================
# 1. 폴더 경로
# ==========================================================

ROOT = Path(
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject28\data\SKAB-master"
)

RAW = ROOT / "data"

MANIFEST = (
    ROOT
    / "skab_step2_results"
    / "01_split_manifest.csv"
)

OUT = ROOT / "skab_step9_deep_eda"
OUT.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. 센서 설정
# ==========================================================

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

# 우리가 최종 선정한 주요 센서
SELECTED = [
    "Volume Flow RateRMS",
    "Temperature",
    "Thermocouple",
]

KR = {
    "Volume Flow RateRMS": "유량",
    "Temperature": "모터 온도",
    "Thermocouple": "유체 온도",
    "Accelerometer1RMS": "진동 1",
    "Accelerometer2RMS": "진동 2",
    "Current": "전류",
    "Pressure": "압력",
    "Voltage": "전압",
}


# ==========================================================
# 3. PPT DARK NAVY 테마
# ==========================================================

BG = "#050A12"
PANEL = "#102536"
BORDER = "#2A5068"

WHITE = "#EDF4FB"
MUTED = "#B8C8D8"

CYAN = "#16B9F2"
TEAL = "#1CC6B4"
ORANGE = "#F5A94F"
RED = "#FF5266"
BLUE = "#548CF4"

C_SPLIT = {
    "train": CYAN,
    "validation": ORANGE,
}

C_GROUP = {
    "anomaly-free": BLUE,
    "other": CYAN,
    "valve1": TEAL,
    "valve2": ORANGE,
}

fonts = {
    f.name
    for f in font_manager.fontManager.ttflist
}

for font in [
    "Malgun Gothic",
    "NanumGothic",
    "AppleGothic",
    "DejaVu Sans",
]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break

plt.rcParams.update({
    "axes.unicode_minus": False,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": WHITE,
    "axes.titlecolor": WHITE,
    "text.color": WHITE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": "#406179",
    "font.size": 11,
    "svg.fonttype": "none",
})

CREATED = []


# ==========================================================
# 4. 공통 그래프 함수
# ==========================================================

def style(ax, title, subtitle="", grid_axis="y"):

    ax.set_title(
        title,
        loc="left",
        fontsize=17,
        fontweight="bold",
        pad=26 if subtitle else 15,
    )

    if subtitle:
        ax.text(
            0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            fontsize=9.3,
            color=MUTED,
        )

    for spine in ax.spines.values():
        spine.set_color(BORDER)

    ax.set_axisbelow(True)

    if grid_axis in ("x", "y", "both"):
        ax.grid(
            axis=grid_axis,
            alpha=0.23,
        )


def save(fig, name):

    fig.savefig(
        OUT / (name + ".png"),
        dpi=230,
        bbox_inches="tight",
        pad_inches=0.18,
        facecolor=BG,
    )

    fig.savefig(
        OUT / (name + ".svg"),
        bbox_inches="tight",
        pad_inches=0.18,
        facecolor=BG,
    )

    plt.close(fig)

    CREATED.append(name)

    print("저장:", name + ".png")


# ==========================================================
# 5. 가장 긴 정상 구간 추출
# ==========================================================

def longest_normal_run(x, y):

    mask = y == 0

    edges = np.diff(
        np.r_[False, mask, False].astype(int)
    )

    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    if not len(starts):
        return np.empty((0, x.shape[1]))

    i = int(np.argmax(ends - starts))

    return x[starts[i]:ends[i]]


# ==========================================================
# 6. 자기상관 계산
# ==========================================================

def autocorr_curve(x, maxlag=60):

    if len(x) < 90 or np.std(x) < 1e-10:
        return None

    z = (
        (x - np.mean(x))
        / np.std(x)
    )

    values = []

    for lag in range(1, maxlag + 1):

        a = z[:-lag]
        b = z[lag:]

        if (
            len(a) < 5
            or np.std(a) < 1e-12
            or np.std(b) < 1e-12
        ):
            values.append(np.nan)
        else:
            values.append(
                float(np.corrcoef(a, b)[0, 1])
            )

    return values


# ==========================================================
# 7. 데이터 분석
# ==========================================================

def gather():

    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Manifest 파일이 없습니다: {MANIFEST}"
        )

    mf = pd.read_csv(
        MANIFEST,
        encoding="utf-8-sig",
    )

    needed = {
        "file",
        "split",
        "group",
        "rows",
        "anomaly_rows",
    }

    if not needed.issubset(mf.columns):
        raise ValueError(
            f"Manifest 열 부족: {needed - set(mf.columns)}"
        )

    # 중요:
    # Test 파일은 분석 대상에서 제외
    mf = mf[
        mf["split"].isin(
            ["train", "validation"]
        )
    ].copy()

    if len(mf) == 0:
        raise ValueError(
            "Train/Validation 파일이 없습니다."
        )

    records = []
    pairs = []

    acfs = {
        s: []
        for s in SELECTED
    }

    dt_values = []
    train_normal = []

    for r in mf.itertuples(index=False):

        rel = (
            str(r.file)
            .replace("\\", "/")
            .lstrip("/")
        )

        if ".." in Path(rel).parts:
            raise ValueError(
                "잘못된 파일 경로"
            )

        filepath = RAW / rel

        if not filepath.is_file():
            raise FileNotFoundError(
                f"원본 CSV가 없습니다: {filepath}"
            )

        d = pd.read_csv(
            filepath,
            sep=";",
        )

        missing = (
            set(SENSORS)
            - set(d.columns)
        )

        if missing:
            raise ValueError(
                f"{rel}: 센서 누락 {missing}"
            )

        x = (
            d[SENSORS]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
            .to_numpy(dtype=float)
        )

        if not np.isfinite(x).all():
            raise ValueError(
                f"{rel}: NaN 또는 Inf 포함"
            )

        if "anomaly" in d.columns:

            y = (
                d["anomaly"]
                .fillna(-1)
                .to_numpy(dtype=int)
            )

        elif r.group == "anomaly-free":

            # 정상 전용 CSV에는 anomaly 열이 없음
            y = np.zeros(
                len(d),
                dtype=int,
            )

        else:
            raise ValueError(
                f"{rel}: anomaly 열 누락"
            )

        if not np.isin(y, [0, 1]).all():
            raise ValueError(
                f"{rel}: 라벨이 0/1이 아닙니다."
            )

        # Step 2 Manifest와 일치 여부 확인
        if (
            len(d) != int(r.rows)
            or int(y.sum()) != int(r.anomaly_rows)
        ):
            raise ValueError(
                f"{rel}: Manifest와 데이터 불일치"
            )

        normals = x[y == 0]
        anomalies = x[y == 1]

        if (
            r.split == "train"
            and len(normals)
        ):
            train_normal.append(normals)

        # 최초 이상 발생 시점
        if np.any(y == 1):
            onset = int(
                np.flatnonzero(y == 1)[0]
            )
        else:
            onset = np.nan

        rec = {
            "file": rel,
            "group": r.group,
            "split": r.split,
            "rows": len(y),
            "anomaly_rows": int(y.sum()),
            "anomaly_pct": 100 * float(y.mean()),
            "first_anomaly_index": onset,
            "first_anomaly_pct": (
                100 * onset / len(y)
                if np.isfinite(onset)
                else np.nan
            ),
            "first_400_contains_anomaly": bool(
                np.any(y[:400] == 1)
            ),
        }

        # 주요 센서 3개의 정상/이상 중앙값
        for sensor in SELECTED:

            j = SENSORS.index(sensor)

            rec["normal_median_" + sensor] = (
                float(np.median(normals[:, j]))
                if len(normals)
                else np.nan
            )

            rec["anomaly_median_" + sensor] = (
                float(np.median(anomalies[:, j]))
                if len(anomalies)
                else np.nan
            )

        # 실제 데이터 측정 시간 간격 확인
        if "datetime" in d.columns:

            t = pd.to_datetime(
                d["datetime"],
                errors="coerce",
            )

            if t.isna().any():
                raise ValueError(
                    f"{rel}: datetime 변환 실패"
                )

            delta = (
                t.diff()
                .dt.total_seconds()
                .iloc[1:]
                .to_numpy(dtype=float)
            )

            if np.any(delta <= 0):
                raise ValueError(
                    f"{rel}: 시간 중복 또는 역순"
                )

            dt_values.extend(
                delta.tolist()
            )

            rec["median_interval_seconds"] = (
                float(np.median(delta))
                if len(delta)
                else np.nan
            )

            rec["max_gap_seconds"] = (
                float(np.max(delta))
                if len(delta)
                else np.nan
            )

            rec["pct_exactly_1s"] = (
                100 * float(
                    np.mean(np.isclose(delta, 1))
                )
                if len(delta)
                else np.nan
            )

        records.append(rec)

        # 같은 파일 내 정상과 이상 비교용
        if len(normals) and len(anomalies):

            pairs.append(
                (
                    rel,
                    r.group,
                    normals,
                    anomalies,
                )
            )

        # 가장 긴 정상 구간 자기상관 계산
        longest = longest_normal_run(x, y)

        if len(longest):

            for sensor in SELECTED:

                j = SENSORS.index(sensor)

                result = autocorr_curve(
                    longest[:, j]
                )

                if result is not None:
                    acfs[sensor].append(result)

    if not train_normal:
        raise RuntimeError(
            "Train 정상 데이터가 없습니다."
        )

    # Train 정상 데이터 기준
    reference = np.concatenate(
        train_normal
    )

    ref_sd = np.std(
        reference,
        axis=0,
    )

    ref_sd = np.maximum(
        ref_sd,
        1e-12,
    )

    # 파일별 정상/이상 센서 반응 차이
    shift = []

    for rel, group, n, a in pairs:

        local_sd = np.std(
            n,
            axis=0,
        )

        # 정상 표준편차가 매우 작을 때
        # 과도한 비율이 발생하지 않도록 보정
        scale = np.maximum(
            local_sd,
            0.05 * ref_sd,
        )

        normal_median = np.median(
            n,
            axis=0,
        )

        anomaly_median = np.median(
            a,
            axis=0,
        )

        med = (
            (anomaly_median - normal_median)
            / scale
        )

        for sensor, value in zip(
            SENSORS,
            med,
        ):

            shift.append({
                "file": rel,
                "group": group,
                "sensor": sensor,
                "signed_shift": float(value),
                "absolute_shift": float(abs(value)),
            })

    return (
        pd.DataFrame(records),
        pd.DataFrame(shift),
        acfs,
        np.asarray(dt_values),
    )


# ==========================================================
# 그림 01. 파일별 이상 데이터 비율
# ==========================================================

def plot01_file_anomaly(rec):

    d = (
        rec[
            rec.group != "anomaly-free"
        ]
        .sort_values(
            ["group", "file"]
        )
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(
        figsize=(14, 5.6)
    )

    xx = np.arange(len(d))

    ax.bar(
        xx,
        d.anomaly_pct,
        color=[
            C_SPLIT[s]
            for s in d.split
        ],
        width=0.7,
    )

    ax.set_xticks(
        xx,
        d.file.str.replace(
            ".csv",
            "",
            regex=False,
        ),
        rotation=63,
        ha="right",
        fontsize=8,
    )

    ax.set_ylabel(
        "이상 라벨 비율 (%)"
    )

    ax.set_ylim(
        0,
        max(
            53,
            d.anomaly_pct.max() * 1.13,
        ),
    )

    style(
        ax,
        "실험 파일별 이상 비율",
        "Train·Validation만 분석 / Test 제외",
    )

    ax.legend(
        handles=[
            plt.Rectangle(
                (0, 0), 1, 1,
                color=C_SPLIT[s],
                label=s,
            )
            for s in ("train", "validation")
        ],
        facecolor=PANEL,
        edgecolor=BORDER,
        labelcolor=WHITE,
    )

    fig.tight_layout(pad=1.8)

    save(
        fig,
        "01_file_anomaly_rates_dark",
    )


# ==========================================================
# 그림 02. 그룹별 정상 유량 분포
# ==========================================================

def plot02_normal_flow(rec):

    groups = [
        "anomaly-free",
        "other",
        "valve1",
        "valve2",
    ]

    fig, ax = plt.subplots(
        figsize=(10.2, 5.8)
    )

    rng = np.random.default_rng(42)

    for i, group in enumerate(groups):

        d = rec[
            rec.group == group
        ].dropna(
            subset=[
                "normal_median_Volume Flow RateRMS"
            ]
        )

        for split in ("train", "validation"):

            dd = d[
                d.split == split
            ]

            offsets = rng.uniform(
                -0.21,
                0.21,
                len(dd),
            )

            ax.scatter(
                np.full(len(dd), i) + offsets,
                dd["normal_median_Volume Flow RateRMS"],
                s=76,
                color=C_SPLIT[split],
                edgecolor=BG,
                linewidth=0.6,
                alpha=0.9,
                label=split if i == 0 else None,
                zorder=3,
            )

        if len(d):

            median_value = d[
                "normal_median_Volume Flow RateRMS"
            ].median()

            ax.hlines(
                median_value,
                i - 0.29,
                i + 0.29,
                color=ORANGE,
                linewidth=2,
                zorder=4,
            )

    ax.set_xticks(
        range(4),
        [
            "정상 전용",
            "other",
            "valve1",
            "valve2",
        ],
    )

    ax.set_ylabel(
        "파일별 정상 구간 유량 중앙값 (원본 단위)"
    )

    style(
        ax,
        "정상 운전 조건별 유량 차이",
        "점 1개 = 파일 1개 / 주황선 = 그룹 중앙값",
    )

    ax.legend(
        handles=[
            plt.Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor=C_SPLIT[s],
                markersize=9,
                label=s,
            )
            for s in ("train", "validation")
        ],
        facecolor=PANEL,
        edgecolor=BORDER,
        labelcolor=WHITE,
    )

    fig.tight_layout(pad=2)

    save(
        fig,
        "02_normal_flow_by_group_dark",
    )


# ==========================================================
# 그림 03. 이상 유형별 센서 반응 히트맵
# ==========================================================

def plot03_sensor_signature(shift):

    groups = [
        "other",
        "valve1",
        "valve2",
    ]

    # 파일별 센서 반응 차이의 중앙값
    pivot = (
        shift.groupby(
            ["group", "sensor"]
        )["absolute_shift"]
        .median()
        .unstack()
    )

    arr = np.array([
        [
            pivot.loc[g, s]
            if g in pivot.index
            and s in pivot.columns
            else np.nan

            for s in SENSORS
        ]
        for g in groups
    ])

    fig, ax = plt.subplots(
        figsize=(12, 4.6)
    )

    im = ax.imshow(
        arr,
        cmap="YlGnBu",
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(len(SENSORS)),
        [KR[s] for s in SENSORS],
        rotation=22,
        ha="right",
    )

    ax.set_yticks(
        np.arange(len(groups)),
        groups,
    )

    for i in range(arr.shape[0]):

        for j in range(arr.shape[1]):

            value = arr[i, j]

            if not np.isfinite(value):
                continue

            rgba = im.cmap(
                im.norm(value)
            )

            luminance = (
                0.2126 * rgba[0]
                + 0.7152 * rgba[1]
                + 0.0722 * rgba[2]
            )

            text_color = (
                "#071826"
                if luminance > 0.56
                else WHITE
            )

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color=text_color,
            )

    cb = fig.colorbar(
        im,
        ax=ax,
        pad=0.015,
        shrink=0.83,
    )

    cb.set_label(
        "표준화한 중앙값 차이 절댓값",
        color=WHITE,
    )

    cb.ax.tick_params(
        colors=WHITE
    )

    style(
        ax,
        "이상 유형별 센서 반응 차이",
        "파일 내 정상·이상 차이 / "
        "파일별 정상 표준편차 기준",
        grid_axis=None,
    )

    ax.grid(False)

    fig.tight_layout(pad=2)

    save(
        fig,
        "03_sensor_signature_by_group_dark",
    )


# ==========================================================
# 그림 04. 파일별 첫 이상 발생 시점
# ==========================================================

def plot04_onset(rec):

    d = rec[
        (rec.group != "anomaly-free")
        & rec.first_anomaly_index.notna()
    ].sort_values(
        "first_anomaly_index"
    )

    fig, ax = plt.subplots(
        figsize=(12.8, 5.6)
    )

    xx = np.arange(len(d))

    ax.bar(
        xx,
        d.first_anomaly_index,
        color=[
            C_SPLIT[s]
            for s in d.split
        ],
        width=0.7,
    )

    ax.axhline(
        400,
        color=RED,
        linestyle="--",
        linewidth=1.6,
        label="초기 400시점 경계 (비교용)",
    )

    ax.set_xticks(
        xx,
        d.file.str.replace(
            ".csv",
            "",
            regex=False,
        ),
        rotation=65,
        ha="right",
        fontsize=8,
    )

    ax.set_ylabel(
        "첫 이상 발생 시점 (파일 내 행 인덱스)"
    )

    count = int(
        d.first_400_contains_anomaly.sum()
    )

    style(
        ax,
        "파일별 첫 이상 발생 시점",
        f"Train·Validation 고장 파일 {len(d)}개 중 "
        f"초기 400시점에 이상 포함: {count}개",
    )

    ax.legend(
        facecolor=PANEL,
        edgecolor=BORDER,
        labelcolor=WHITE,
    )

    fig.tight_layout(pad=1.9)

    save(
        fig,
        "04_anomaly_onset_dark",
    )


# ==========================================================
# 그림 05. 정상 센서 신호 자기상관
# ==========================================================

def plot05_autocorr(acfs):

    fig, ax = plt.subplots(
        figsize=(10.5, 5.3)
    )

    colors = [
        CYAN,
        TEAL,
        ORANGE,
    ]

    for sensor, color in zip(
        SELECTED,
        colors,
    ):

        values = np.asarray(
            acfs[sensor],
            dtype=float,
        )

        if values.size == 0:
            continue

        median = np.nanmedian(
            values,
            axis=0,
        )

        ax.plot(
            np.arange(1, len(median) + 1),
            median,
            label=(
                f"{KR[sensor]} "
                f"(n={len(values)} 파일)"
            ),
            linewidth=2.1,
            color=color,
        )

    ax.set_xlabel(
        "시차 (샘플 수)"
    )

    ax.set_ylabel(
        "시차 자기상관계수 (파일별 중앙값)"
    )

    ax.set_ylim(
        -0.25,
        1.05,
    )

    style(
        ax,
        "정상 센서 신호의 시간적 연속성",
        "각 파일의 가장 긴 연속 정상 구간 사용",
    )

    ax.legend(
        facecolor=PANEL,
        edgecolor=BORDER,
        labelcolor=WHITE,
    )

    fig.tight_layout(pad=2)

    save(
        fig,
        "05_normal_autocorrelation_dark",
    )


# ==========================================================
# 그림 06. 실제 측정 간격 분포
# ==========================================================

def plot06_intervals(dt, rec):

    if not len(dt):
        return

    counts = np.array([
        np.sum(np.isclose(dt, 1)),
        np.sum(np.isclose(dt, 2)),
        np.sum(dt > 2),
    ], dtype=int)

    labels = [
        "정확히 1초",
        "정확히 2초",
        "2초 초과",
    ]

    fig, ax = plt.subplots(
        figsize=(10.4, 5.0)
    )

    bars = ax.bar(
        labels,
        counts / len(dt) * 100,
        color=[
            TEAL,
            BLUE,
            ORANGE,
        ],
        width=0.55,
    )

    for bar, value in zip(bars, counts):

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{int(value):,}개",
            ha="center",
            color=WHITE,
            fontweight="bold",
        )

    ax.set_ylim(0, 102)

    ax.set_ylabel(
        "연속 시점 간 시간 간격 비율 (%)"
    )

    style(
        ax,
        "실제 측정 간격 분포",
        "Train·Validation만 / "
        f"간격 중앙값 {np.median(dt):.1f}초 / "
        f"최대 간격 {np.max(dt):.0f}초",
    )

    fig.tight_layout(pad=2)

    save(
        fig,
        "06_sampling_interval_dark",
    )


# ==========================================================
# 8. 모든 그래프 미리보기 생성
# ==========================================================

def preview():

    cols = 2

    W = 570
    H = 350
    pad = 28

    nrows = (
        len(CREATED) + cols - 1
    ) // cols

    canvas = Image.new(
        "RGB",
        (
            cols * W + pad * 2,
            nrows * H + 100,
        ),
        BG,
    )

    draw = ImageDraw.Draw(canvas)

    fontpath = next(
        (
            p
            for p in [
                r"C:\Windows\Fonts\malgun.ttf",
                "/usr/share/fonts/truetype/dejavu/"
                "DejaVuSans.ttf",
            ]
            if Path(p).is_file()
        ),
        None,
    )

    if fontpath:
        font = ImageFont.truetype(
            fontpath,
            19,
        )
    else:
        font = ImageFont.load_default()

    draw.text(
        (22, 18),
        "SKAB STEP 9 - DEEP DATA ANALYSIS",
        font=font,
        fill=WHITE,
    )

    for i, name in enumerate(CREATED):

        x = pad + (i % cols) * W
        y = 68 + (i // cols) * H

        draw.rounded_rectangle(
            (
                x,
                y,
                x + W - 15,
                y + H - 15,
            ),
            radius=12,
            fill=PANEL,
            outline=BORDER,
            width=2,
        )

        draw.text(
            (x + 15, y + 9),
            name,
            font=font,
            fill=WHITE,
        )

        with Image.open(
            OUT / (name + ".png")
        ) as img:

            img = img.convert("RGB")

            img.thumbnail(
                (
                    W - 35,
                    H - 65,
                )
            )

            pos = (
                x + (W - 15 - img.width) // 2,
                y + 43 + (H - 64 - img.height) // 2,
            )

            canvas.paste(
                img,
                pos,
            )

    path = (
        OUT / "00_preview_step9_dark.png"
    )

    canvas.save(path)

    print(
        "전체 미리보기:", path
    )

    # Windows에서 미리보기 자동 열기
    if os.name == "nt":
        try:
            os.startfile(str(path))
        except OSError:
            pass


# ==========================================================
# 9. 전체 실행
# ==========================================================

def main():

    print("=" * 65)

    print(
        "SKAB STEP 9 - 데이터 심화 분석"
    )

    print(
        "Train / Validation 원본만 조회"
    )

    print(
        "원본 데이터:", RAW
    )

    print(
        "Test 원본은 읽지 않습니다."
    )

    print(
        "모델 재학습 및 임계값 변경 없음"
    )

    print("=" * 65)

    rec, shift, acfs, dt = gather()

    # ---------------------------------------------
    # CSV 결과 저장
    # ---------------------------------------------

    rec.to_csv(
        OUT / "01_file_characteristics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    shift.to_csv(
        OUT / "02_within_file_sensor_shifts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = (
        rec.groupby(
            ["split", "group"],
            as_index=False,
        )
        .agg(
            files=("file", "count"),
            rows=("rows", "sum"),
            anomaly_rows=(
                "anomaly_rows",
                "sum",
            ),
            median_anomaly_pct=(
                "anomaly_pct",
                "median",
            ),
            median_normal_flow=(
                "normal_median_Volume Flow RateRMS",
                "median",
            ),
        )
    )

    summary.to_csv(
        OUT / "03_group_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------
    # 그래프 6개 생성
    # ---------------------------------------------

    plot01_file_anomaly(rec)

    plot02_normal_flow(rec)

    plot03_sensor_signature(shift)

    plot04_onset(rec)

    plot05_autocorr(acfs)

    plot06_intervals(dt, rec)

    # 전체 미리보기 생성
    preview()

    # ---------------------------------------------
    # 분석 결과 요약
    # ---------------------------------------------

    anomalies = rec[
        (rec.group != "anomaly-free")
        & rec.first_anomaly_index.notna()
    ]

    results = [
        "SKAB STEP 9 | EDA SUMMARY",
        "",
        "Train/Validation 원본 CSV만 분석",
        "Test 원본 CSV 미사용",
        "",
        (
            f"분석 파일: {len(rec)}개 "
            f"(Train={(rec.split == 'train').sum()}, "
            f"Validation={(rec.split == 'validation').sum()})"
        ),
        (
            "정상 전용 파일: "
            f"{(rec.group == 'anomaly-free').sum()}개"
        ),
        (
            "분석된 이상 실험 파일: "
            f"{len(anomalies)}개"
        ),
        (
            "초기 400시점에 이상이 포함된 파일: "
            f"{int(anomalies.first_400_contains_anomaly.sum())}"
            f"/{len(anomalies)}개"
        ),
        (
            "최초 이상 시점: "
            f"최소={int(anomalies.first_anomaly_index.min())}, "
            f"중앙값={anomalies.first_anomaly_index.median():.1f}, "
            f"최대={int(anomalies.first_anomaly_index.max())}"
        ),
        (
            "그룹별 정상 유량 중앙값: "
            + str(
                rec.groupby("group")[
                    "normal_median_Volume Flow RateRMS"
                ]
                .median()
                .round(3)
                .to_dict()
            )
        ),
        (
            "측정 간격: "
            f"중앙값={np.median(dt):.1f}초, "
            f"정확히 1초={100 * np.mean(np.isclose(dt, 1)):.2f}%, "
            f"최대={np.max(dt):.0f}초"
        ),
        "",
        "해석 시 주의사항:",
        "- 정상 전용 CSV의 anomaly 라벨은 0으로 처리",
        "- 그룹별 차이는 인과관계를 의미하지 않음",
        "- Test 데이터를 모델 튜닝에 사용하지 않음",
    ]

    report = "\n".join(results)

    (
        OUT / "00_results_summary.txt"
    ).write_text(
        report,
        encoding="utf-8",
    )

    print()
    print(report)

    print()
    print("=" * 65)
    print("STEP 9 완료")
    print("결과 저장 폴더:", OUT)
    print("=" * 65)


if __name__ == "__main__":
    main()
