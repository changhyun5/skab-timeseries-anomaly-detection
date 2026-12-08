
# -*- coding: utf-8 -*-

"""
STEP14 - REVIEW QUESTIONS ANALYSIS

Q1: AE seed stability
Q2: Normal distribution shift
Q3: Raw vs Mean30 detection delay

Requirements:
- step13_final_controlled_ae.py
- Original SKAB data
- Step2 split manifest

NO TEST MODEL SELECTION
"""

from pathlib import Path
from copy import deepcopy
import os
import random

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

import step13_final_controlled_ae as core


OUT = core.ROOT / "skab_step14_review_results"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [11, 42, 123, 2026, 2027]

ARCHS = {
    "AE_64_32_B8": [64, 32, 8],
    "AE_32_16_B3": [32, 16, 3],
}

BATCH = 256
LR = 0.001
MAX_EPOCHS = 50
PATIENCE = 7

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

torch.set_num_threads(
    min(4, os.cpu_count() or 1)
)


# ------------------------------------------
# Model
# ------------------------------------------

class AE(nn.Module):

    def __init__(self, dims):

        super().__init__()

        a, b, z = dims

        self.net = nn.Sequential(
            nn.Linear(3, a),
            nn.ReLU(),
            nn.Linear(a, b),
            nn.ReLU(),
            nn.Linear(b, z),

            nn.Linear(z, b),
            nn.ReLU(),
            nn.Linear(b, a),
            nn.ReLU(),
            nn.Linear(a, 3),
        )

    def forward(self, x):
        return self.net(x)


def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------
# Train
# ------------------------------------------

def train_ae(train_normal, dims, seed):

    seed_all(seed)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(train_normal))

    n_hold = int(len(idx) * 0.1)

    hold_idx = idx[:n_hold]
    fit_idx = idx[n_hold:]

    scaler = StandardScaler()
    scaler.fit(train_normal[fit_idx])

    ztrain = scaler.transform(
        train_normal
    ).astype(np.float32)

    tr = torch.from_numpy(ztrain[fit_idx])
    ho = torch.from_numpy(ztrain[hold_idx])

    loader = DataLoader(
        TensorDataset(tr),
        batch_size=BATCH,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = AE(dims).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    strikes = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        for (xb,) in loader:

            xb = xb.to(DEVICE)

            optimizer.zero_grad()

            recon = model(xb)
            loss = ((recon - xb) ** 2).mean()

            loss.backward()
            optimizer.step()

        model.eval()

        hold_sum = 0.0

        with torch.no_grad():

            for start in range(0, len(ho), 2048):

                xb = ho[start:start+2048].to(DEVICE)

                recon = model(xb)

                error = ((recon - xb) ** 2).mean()

                hold_sum += error.item() * len(xb)

        hold_loss = hold_sum / len(ho)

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

    return model, scaler, best_epoch


# ------------------------------------------
# Validation scores by file
# ------------------------------------------

@torch.no_grad()
def evaluate_scores(model, scaler, val):

    model.eval()

    raw_parts = []
    mean_parts = []

    for f in val:

        x = scaler.transform(
            f["x"]
        ).astype(np.float32)

        xb = torch.from_numpy(x).to(DEVICE)

        recon = model(xb).cpu().numpy()

        score = ((recon - x) ** 2).mean(axis=1)

        raw_parts.append(score)

        smooth = (
            pd.Series(score)
            .rolling(30, min_periods=1)
            .mean()
            .to_numpy()
        )

        mean_parts.append(smooth)

    return {
        "raw": np.concatenate(raw_parts),
        "mean30": np.concatenate(mean_parts),
    }


def evaluate_mode(y, val, scores, threshold=None):

    if threshold is None:
        threshold = core.choose_threshold(
            y, scores
        )

    pred = (scores >= threshold).astype(int)

    m = core.metrics(y, pred)

    _, hits, events, delay = core.pa_and_events(
        val, pred
    )

    return {
        **m,
        "threshold": threshold,
        "hits": hits,
        "events": events,
        "mean_delay": delay,
    }


# ------------------------------------------
# Q1 + Q3
# ------------------------------------------

def seed_and_delay_analysis(train, val):

    normal = np.concatenate([
        f["x"][f["y"] == 0]
        for f in train
    ])

    y = np.concatenate([
        f["y"] for f in val
    ])

    results = []

    for seed in SEEDS:

        for arch, dims in ARCHS.items():

            print(f"\nTraining {arch}, seed={seed}")

            model, scaler, epoch = train_ae(
                normal, dims, seed
            )

            score_dict = evaluate_scores(
                model, scaler, val
            )

            raw = evaluate_mode(
                y, val, score_dict["raw"]
            )

            mean30 = evaluate_mode(
                y, val, score_dict["mean30"]
            )

            # 동일 threshold를 사용할 때의
            # 후처리 효과도 추가 확인
            raw_same_threshold = evaluate_mode(
                y,
                val,
                score_dict["raw"],
                threshold=mean30["threshold"],
            )

            params = sum(
                p.numel()
                for p in model.parameters()
            )

            row = {
                "architecture": arch,
                "seed": seed,
                "params": params,
                "best_epoch": epoch,

                "raw_f1": raw["f1"],
                "raw_precision": raw["precision"],
                "raw_recall": raw["recall"],
                "raw_FP": raw["FP"],
                "raw_FN": raw["FN"],
                "raw_delay": raw["mean_delay"],
                "raw_threshold": raw["threshold"],

                "mean30_f1": mean30["f1"],
                "mean30_precision": mean30["precision"],
                "mean30_recall": mean30["recall"],
                "mean30_FP": mean30["FP"],
                "mean30_FN": mean30["FN"],
                "mean30_delay": mean30["mean_delay"],
                "mean30_threshold": mean30["threshold"],

                "raw_at_mean30_threshold_f1":
                    raw_same_threshold["f1"],
                "raw_at_mean30_threshold_delay":
                    raw_same_threshold["mean_delay"],
            }

            results.append(row)

            print(
                f"Raw F1={raw['f1']:.4f}"
                f" Delay={raw['mean_delay']:.2f}"
            )

            print(
                f"Mean30 F1={mean30['f1']:.4f}"
                f" Delay={mean30['mean_delay']:.2f}"
            )

    result = pd.DataFrame(results)

    result.to_csv(
        OUT / "01_seed_and_delay.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = (
        result.groupby("architecture")
        .agg(
            mean_f1=("mean30_f1", "mean"),
            std_f1=("mean30_f1", "std"),
            mean_raw_delay=("raw_delay", "mean"),
            mean_smooth_delay=("mean30_delay", "mean"),
        )
    )

    summary.to_csv(
        OUT / "02_seed_summary.csv",
        encoding="utf-8-sig",
    )

    paired = result.pivot(
        index="seed",
        columns="architecture",
        values="mean30_f1",
    )

    paired["delta"] = (
        paired["AE_32_16_B3"]
        - paired["AE_64_32_B8"]
    )

    paired.to_csv(
        OUT / "03_paired_seed_difference.csv",
        encoding="utf-8-sig",
    )

    print("\n=== Q1: SEED SUMMARY ===")
    print(summary.to_string())

    print("\n=== Q1: PAIRED F1 DIFFERENCE ===")
    print(paired.to_string())

    print(
        "\nMean delta:",
        paired["delta"].mean()
    )

    print(
        "Std delta:",
        paired["delta"].std()
    )

    print("\n=== Q3: DELAY COMPARISON ===")

    final_ae = result[
        result["architecture"] == "AE_32_16_B3"
    ]

    print(
        final_ae[
            [
                "seed",
                "raw_f1",
                "mean30_f1",
                "raw_delay",
                "mean30_delay",
                "raw_at_mean30_threshold_delay",
            ]
        ].to_string(index=False)
    )


# ------------------------------------------
# Q2: Normal train/test distribution
# ------------------------------------------

def distribution_analysis(train):

    manifest = pd.read_csv(
        core.MANIFEST,
        encoding="utf-8-sig",
    )

    tests = []

    for r in manifest.itertuples(index=False):

        if r.split != "test":
            continue

        rel = str(r.file).replace("\\", "/")

        df = pd.read_csv(
            core.DATA / rel,
            sep=";",
        )

        x = df[
            core.SENSORS
        ].to_numpy(dtype=float)

        y = df["anomaly"].to_numpy(dtype=int)

        tests.append({
            "file": rel,
            "group": r.group,
            "x": x,
            "y": y,
        })

    rows = []

    for group in ["other", "valve1", "valve2"]:

        train_parts = [
            f["x"][f["y"] == 0]
            for f in train
            if f["group"] == group
        ]

        test_parts = [
            f["x"][f["y"] == 0]
            for f in tests
            if f["group"] == group
        ]

        if not train_parts or not test_parts:
            continue

        tr = np.concatenate(train_parts)
        te = np.concatenate(test_parts)

        for j, sensor in enumerate(core.SENSORS):

            train_values = tr[:, j]
            test_values = te[:, j]

            med_train = np.median(train_values)
            med_test = np.median(test_values)

            train_sd = max(
                float(np.std(train_values)), 1e-12
            )

            q01, q99 = np.quantile(
                train_values,
                [0.01, 0.99],
            )

            outside = np.mean(
                (test_values < q01)
                | (test_values > q99)
            )

            rows.append({
                "group": group,
                "sensor": sensor,

                "train_normal_count": len(tr),
                "test_normal_count": len(te),

                "train_median": med_train,
                "test_median": med_test,

                "median_shift_train_sd":
                    abs(med_test-med_train)/train_sd,

                "test_outside_train_1_99_rate":
                    outside,
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "04_group_normal_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n=== Q2: DISTRIBUTION SHIFT ===")

    print(
        df.sort_values(
            "median_shift_train_sd",
            ascending=False,
        ).to_string(index=False)
    )


# ------------------------------------------
# Main
# ------------------------------------------

def main():

    print("=" * 65)
    print("SKAB STEP14 - REVIEW ANSWER ANALYSIS")
    print("Q1/Q3: VALIDATION EXPERIMENTS")
    print("Q2: POST-HOC TEST DISTRIBUTION ANALYSIS")
    print("=" * 65)

    train, val = core.load_data()

    seed_and_delay_analysis(train, val)

    distribution_analysis(train)

    print("\nSTEP14 COMPLETE")
    print("Results:", OUT)


if __name__ == "__main__":
    main()
