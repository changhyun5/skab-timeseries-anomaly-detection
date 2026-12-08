"""SKAB Project 3 - Step 1: Dataset audit / EDA (NO model training)

Usage:
    1) Edit DEFAULT_DATA_DIR below, then press Run in PyCharm; OR
    2) python skab_eda_step1.py --data-dir "C:/.../SKAB-master/data"

Packages:
    pip install pandas numpy matplotlib

The script reads SKAB's semicolon-separated CSVs recursively, produces a
file-level manifest, label/event statistics, sensor summaries and figures.
No scaler is fitted and no training/test split is chosen at this stage.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Change ONLY this directory to match your downloaded dataset.
# Point to the folder that contains anomaly-free/, valve1/, valve2/, other/.
DEFAULT_DATA_DIR = Path(r"C:\Users\CENOTech\PycharmProjects\PythonProject28\data\SKAB-master\data")

LABEL_COLS = {"anomaly", "changepoint"}
META_COLS = {"datetime", "anomaly", "changepoint"}
EXPECTED_GROUPS = {"anomaly-free", "valve1", "valve2", "other"}


def read_skab_csv(path: Path) -> pd.DataFrame:
    # The SKAB originals use semicolons, unlike many comma-separated CSVs.
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig", low_memory=False)
    if df.shape[1] == 1:
        # Tolerate user-modified standard-comma CSVs.
        df = pd.read_csv(path, sep=",", encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def number(v):
    return round(float(v), 6) if pd.notna(v) and np.isfinite(v) else np.nan


def safe_rate(numerator, denominator):
    return round(100.0 * numerator / denominator, 3) if denominator else np.nan


def find_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive start/end indices for contiguous True runs."""
    x = np.asarray(flags, dtype=bool)
    if not len(x):
        return []
    bounds = np.diff(np.r_[False, x, False].astype(np.int8))
    starts = np.flatnonzero(bounds == 1)
    ends = np.flatnonzero(bounds == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def main(data_dir: Path, output_dir: Path) -> None:
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Cannot find DATA folder: {data_dir}\n"
            "Pass --data-dir to the directory containing anomaly-free/ valve1/ valve2/ other/."
        )
    files = sorted(data_dir.rglob("*.csv"))
    # Don't accidentally ingest output files from a prior run.
    files = [p for p in files if output_dir not in p.parents]
    if not files:
        raise RuntimeError(f"No CSV files found recursively beneath {data_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows, sensor_rows, interval_rows, class_frames, failures = [], [], [], [], []
    example_df, example_name = None, None
    label_source_counts = {"original": 0, "folder_derived_normal": 0, "missing": 0}
    sensor_set = set()
    all_file_frames = []

    print("=" * 68)
    print("SKAB STEP 1 - DATASET AUDIT (NO MODEL TRAINING)")
    print("Data folder:", data_dir)
    print("Discovered CSVs:", len(files))
    print("Output folder:", output_dir)
    print("=" * 68)

    for k, path in enumerate(files, 1):
        rel_path = path.relative_to(data_dir).as_posix()
        group = path.relative_to(data_dir).parts[0] if len(path.relative_to(data_dir).parts) > 1 else "root"
        try:
            raw = read_skab_csv(path)
            if raw.empty:
                raise ValueError("Empty CSV")
            if "datetime" not in raw.columns:
                raise ValueError(f"Missing 'datetime' column: {list(raw.columns)}")

            n_rows = len(raw)
            sensor_cols = [c for c in raw.columns if c not in META_COLS]
            if not sensor_cols:
                raise ValueError("No sensor columns found")
            sensor_set.update(sensor_cols)

            t = pd.to_datetime(raw["datetime"], errors="coerce")
            t_ok = t.dropna()
            deltas = t.diff().dt.total_seconds()
            valid_intervals = deltas[deltas > 0]
            median_gap = valid_intervals.median() if len(valid_intervals) else np.nan
            gaps_gt_1_5 = int((deltas > median_gap * 1.5).sum()) if pd.notna(median_gap) else 0
            n_nonpositive_gaps = int((deltas <= 0).sum())
            date_dup = int(t.duplicated(keep="first").sum())
            invalid_dt = int(t.isna().sum())

            # Folder-derived labels are only for descriptive EDA: NEVER treat them
            # as original per-row annotations, and NEVER feed them into X.
            if "anomaly" in raw.columns:
                labels = pd.to_numeric(raw["anomaly"], errors="coerce")
                source = "original"
            elif group == "anomaly-free":
                labels = pd.Series(np.zeros(n_rows, dtype=float), index=raw.index)
                source = "folder_derived_normal"
            else:
                labels = pd.Series(np.full(n_rows, np.nan), index=raw.index)
                source = "missing"
            label_source_counts[source] += 1

            if "changepoint" in raw.columns:
                cp = pd.to_numeric(raw["changepoint"], errors="coerce")
            else:
                cp = pd.Series(np.full(n_rows, np.nan), index=raw.index)

            n_normal = int((labels == 0).sum())
            n_anomaly = int((labels == 1).sum())
            n_label_missing = int(labels.isna().sum())
            n_label_other = int((labels.notna() & ~labels.isin([0, 1])).sum())
            n_cp = int((cp == 1).sum())
            event_runs = find_runs((labels == 1).to_numpy())

            # Physical-order intervals; do not concatenate separated experiments.
            for rid, (start, end) in enumerate(event_runs, 1):
                interval_rows.append({
                    "file": rel_path,
                    "group": group,
                    "event_in_file": rid,
                    "start_index": start,
                    "end_index": end,
                    "event_length_rows": end - start + 1,
                    "start_time": str(t.iloc[start]),
                    "end_time": str(t.iloc[end]),
                    "event_duration_seconds": number((t.iloc[end] - t.iloc[start]).total_seconds()) if pd.notna(t.iloc[start]) and pd.notna(t.iloc[end]) else np.nan,
                })

            features = raw[sensor_cols].apply(pd.to_numeric, errors="coerce")
            missing_count = int(features.isna().sum().sum())
            n_cells = n_rows * len(sensor_cols)
            constant_cols = [c for c in sensor_cols if features[c].nunique(dropna=True) <= 1]
            raw_dup_rows = int(raw.duplicated().sum())
            summary_rows.append({
                "file": rel_path,
                "group": group,
                "rows": n_rows,
                "sensor_columns": len(sensor_cols),
                "label_source": source,
                "normal_rows": n_normal,
                "anomaly_rows": n_anomaly,
                "unknown_label_rows": n_label_missing + n_label_other,
                "anomaly_pct_of_known": safe_rate(n_anomaly, n_normal + n_anomaly),
                "anomaly_events": len(event_runs),
                "changepoint_count": n_cp,
                "missing_sensor_cells": missing_count,
                "missing_sensor_pct": safe_rate(missing_count, n_cells),
                "constant_sensors": ", ".join(constant_cols),
                "duplicate_full_rows": raw_dup_rows,
                "duplicate_timestamps": date_dup,
                "invalid_datetime": invalid_dt,
                "nonpositive_time_steps": n_nonpositive_gaps,
                "large_time_gaps": gaps_gt_1_5,
                "median_time_step_sec": number(median_gap),
                "min_datetime": str(t_ok.min()) if len(t_ok) else "",
                "max_datetime": str(t_ok.max()) if len(t_ok) else "",
                "raw_columns": " | ".join(raw.columns),
            })

            for sensor in sensor_cols:
                v = features[sensor]
                sensor_rows.append({
                    "file": rel_path,
                    "group": group,
                    "sensor": sensor,
                    "rows": n_rows,
                    "missing": int(v.isna().sum()),
                    "missing_pct": safe_rate(int(v.isna().sum()), n_rows),
                    "unique": int(v.nunique(dropna=True)),
                    "min": number(v.min()),
                    "mean": number(v.mean()),
                    "std": number(v.std()),
                    "median": number(v.median()),
                    "max": number(v.max()),
                })

            # EDA only: use the observed labels and folder-derived normal state
            # for descriptive class distribution. Do not fit scalers or models.
            tmp = features.copy()
            tmp["__class__"] = labels.to_numpy()
            tmp["__group__"] = group
            class_frames.append(tmp)

            if example_df is None and group != "anomaly-free" and n_anomaly > 0:
                example_df = raw.copy()
                example_name = rel_path

            print(f"[{k:02d}/{len(files)}] {rel_path:<31} rows={n_rows:>6,} "
                  f"anomaly={n_anomaly:>5,} missing={missing_count:>5,} events={len(event_runs)}")

        except Exception as exc:
            failures.append({"file": rel_path, "error": repr(exc)})
            print(f"[{k:02d}/{len(files)}] ERROR {rel_path}: {exc}")

    if not summary_rows:
        raise RuntimeError("No usable CSV files. Check delimiter, encoding, and data directory.")

    summary = pd.DataFrame(summary_rows)
    quality = pd.DataFrame(sensor_rows)
    intervals = pd.DataFrame(interval_rows, columns=[
        "file", "group", "event_in_file", "start_index", "end_index",
        "event_length_rows", "start_time", "end_time", "event_duration_seconds"
    ])
    pd.DataFrame(failures, columns=["file", "error"]).to_csv(output_dir / "00_failed_files.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "01_file_summary.csv", index=False, encoding="utf-8-sig")
    quality.to_csv(output_dir / "02_sensor_quality.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(output_dir / "04_anomaly_intervals.csv", index=False, encoding="utf-8-sig")

    classes = pd.concat(class_frames, ignore_index=True, sort=False)
    numeric_cols = sorted(sensor_set)
    class_stats = []
    for sensor in numeric_cols:
        vals = pd.to_numeric(classes[sensor], errors="coerce")
        for cl, name in [(0, "normal"), (1, "anomaly")]:
            z = vals[classes["__class__"] == cl].dropna()
            class_stats.append({
                "sensor": sensor, "class": name, "rows": int(len(z)),
                "mean": number(z.mean()), "std": number(z.std()),
                "median": number(z.median()), "q05": number(z.quantile(.05)),
                "q95": number(z.quantile(.95)),
            })
    pd.DataFrame(class_stats).to_csv(output_dir / "03_sensor_class_statistics.csv", index=False, encoding="utf-8-sig")

    # Group summary with only known 0/1 labels in denominators
    group_rows = []
    for grp, s in summary.groupby("group", sort=True):
        total_normal = int(s.normal_rows.sum())
        total_anomaly = int(s.anomaly_rows.sum())
        group_rows.append({
            "group": grp, "files": int(len(s)), "total_rows": int(s.rows.sum()),
            "normal_rows": total_normal,
            "anomaly_rows": total_anomaly,
            "anomaly_pct_known": safe_rate(total_anomaly, total_anomaly + total_normal),
            "unknown_label_rows": int(s.unknown_label_rows.sum()),
            "anomaly_events": int(s.anomaly_events.sum()),
            "missing_sensor_cells": int(s.missing_sensor_cells.sum()),
        })
    groups = pd.DataFrame(group_rows)
    groups.to_csv(output_dir / "05_group_summary.csv", index=False, encoding="utf-8-sig")

    # --- Figure A: anomaly count by experiment folder ---
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.arange(len(groups))
    width = .39
    ax.bar(xs - width/2, groups["normal_rows"], width, label="Normal", color="#159bb5")
    ax.bar(xs + width/2, groups["anomaly_rows"], width, label="Anomaly", color="#dc5666")
    ax.set_xticks(xs, groups["group"])
    ax.set_ylabel("Labeled rows (count)")
    ax.set_title("SKAB: Normal vs anomaly counts by experiment group")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output_dir / "06_label_balance.png", dpi=180)
    plt.close(fig)

    # --- Figure B: one labeled anomalous experiment with event shading ---
    if example_df is not None:
        sensors = [c for c in example_df.columns if c not in META_COLS]
        preferred = ["Pressure", "Current", "Accelerometer1RMS", "Temperature", "Volume Flow RateRMS", "RateRMS"]
        chosen = [s for s in preferred if s in sensors][:4]
        chosen += [s for s in sensors if s not in chosen][:max(0, 4-len(chosen))]
        chosen = chosen[:4]
        y = pd.to_numeric(example_df["anomaly"], errors="coerce").eq(1).to_numpy()
        runs = find_runs(y)
        fig, axs = plt.subplots(len(chosen), 1, figsize=(12, 7), sharex=True)
        axs = np.array([axs]).ravel() if len(chosen) == 1 else axs
        for ax, c in zip(axs, chosen):
            values = pd.to_numeric(example_df[c], errors="coerce")
            ax.plot(np.arange(len(values)), values, lw=1, color="#0b8ea8")
            for st, en in runs:
                ax.axvspan(st, en + 1, color="#e2566c", alpha=.18)
            ax.set_ylabel(c, fontsize=9)
            ax.grid(alpha=.18)
        axs[-1].set_xlabel("Row index within this experiment (not across files)")
        fig.suptitle(f"SKAB experiment: {example_name} (red shade = anomaly ground truth)")
        fig.tight_layout()
        fig.savefig(output_dir / "07_anomaly_example.png", dpi=180)
        plt.close(fig)

    # --- Figure C: compare up to 4 sensors' raw value distributions ---
    ranked = sorted(numeric_cols, key=lambda s: (0 if s in ["Pressure", "Current", "Accelerometer1RMS", "Temperature"] else 1, s))
    chosen = ranked[:4]
    if chosen:
        fig, axs = plt.subplots(2, 2, figsize=(10, 7))
        for ax, c in zip(axs.flat, chosen):
            vals = pd.to_numeric(classes[c], errors="coerce")
            norm = vals[classes["__class__"].eq(0)].dropna().to_numpy(dtype=float)
            anom = vals[classes["__class__"].eq(1)].dropna().to_numpy(dtype=float)
            if not len(norm) or not len(anom):
                ax.text(.1, .5, "Insufficient labeled values", transform=ax.transAxes)
                continue
            # Avoid extremes obscuring the central distribution; bounds only
            # for visualization, not an applied filter to the original data.
            pooled = np.r_[norm, anom]
            lo, hi = np.quantile(pooled, [.005, .995])
            if hi <= lo:
                hi = lo + 1
            bins = np.linspace(lo, hi, 35)
            ax.hist(norm, bins=bins, density=True, alpha=.48, label="Normal", color="#159bb5")
            ax.hist(anom, bins=bins, density=True, alpha=.48, label="Anomaly", color="#dc5666")
            ax.set_title(c, fontsize=10)
            ax.grid(alpha=.13)
        for ax in list(axs.flat)[len(chosen):]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=9)
        fig.suptitle("Normal vs anomaly: selected sensor distributions (0.5-99.5% view)")
        fig.tight_layout()
        fig.savefig(output_dir / "08_sensor_distribution.png", dpi=180)
        plt.close(fig)

    row_total = int(summary.rows.sum())
    normal_total = int(summary.normal_rows.sum())
    anomaly_total = int(summary.anomaly_rows.sum())
    unknown_total = int(summary.unknown_label_rows.sum())
    all_missing = int(summary.missing_sensor_cells.sum())
    total_sensor_cells = int((summary.rows * summary.sensor_columns).sum())
    report_lines = [
        "SKAB EDA / DATASET AUDIT (NO MODEL TRAINING)",
        "=" * 58,
        f"Root: {data_dir}",
        f"CSV found: {len(files)} | successfully read: {len(summary)} | failed: {len(failures)}",
        f"Total rows: {row_total:,}",
        f"Discovered sensor columns ({len(sensor_set)}): {', '.join(sorted(sensor_set))}",
        f"Total normal rows (known/derived from anomaly-free): {normal_total:,}",
        f"Total anomaly rows (original labels): {anomaly_total:,}",
        f"Rows with unknown/invalid label: {unknown_total:,}",
        f"Anomaly proportion among known 0/1 labels: {safe_rate(anomaly_total, normal_total + anomaly_total):.3f}%",
        f"Anomaly segments (contiguous 1-runs per file): {int(summary.anomaly_events.sum())}",
        f"Changepoint flagged rows: {int(summary.changepoint_count.sum())}",
        f"Sensor missing cells: {all_missing:,}/{total_sensor_cells:,} = {safe_rate(all_missing, total_sensor_cells):.4f}%",
        f"Duplicate datetime rows (sum per file): {int(summary.duplicate_timestamps.sum())}",
        f"Invalid datetime rows: {int(summary.invalid_datetime.sum())}",
        f"CSV labels: {label_source_counts}",
        "",
        "GROUP OVERVIEW:",
        groups.to_string(index=False),
        "",
        "IMPORTANT:",
        "- Labels are used ONLY for EDA statistics and visualization here.",
        "- The anomaly-free folder is treated as normal BY METADATA, not original annotation.",
        "- Never use 'anomaly' or 'changepoint' as input features.",
        "- Do not concatenate different experiments as if they were one continuous time series.",
        "- Select training/validation/test files BEFORE fitting scaler or choosing thresholds.",
        "- PA vs no-PA, F1, Precision, Recall, AUPRC will be handled in later experiments.",
    ]
    (output_dir / "00_overview.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print("\n" + "=" * 68)
    print("COMPLETE")
    print(f"CSV success: {len(summary)}/{len(files)} | total rows: {row_total:,}")
    print(f"Known/derived normal: {normal_total:,} | labeled anomalies: {anomaly_total:,}")
    print(f"Anomaly rate among known labels: {safe_rate(anomaly_total, normal_total + anomaly_total):.3f}%")
    print(f"Anomaly segments: {int(summary.anomaly_events.sum())}")
    print(f"Missing sensor cells: {all_missing:,} ({safe_rate(all_missing, total_sensor_cells):.4f}%)")
    print(f"Saved files to: {output_dir}")
    print("For next-step analysis, share: 00_overview.txt, 01_file_summary.csv,")
    print("03_sensor_class_statistics.csv, 04_anomaly_intervals.csv,")
    print("05_group_summary.csv, and PNG figures. No need to upload all raw CSVs.")
    if failures:
        print("WARNING: Some files failed. Inspect 00_failed_files.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SKAB step-1 EDA and data quality audit")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path containing SKAB CSV subfolders")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output path; default: sibling skab_eda_results")
    args = parser.parse_args()
    data_root = args.data_dir.expanduser().resolve()
    dest = args.output_dir.expanduser().resolve() if args.output_dir else data_root.parent / "skab_eda_results"
    try:
        main(data_root, dest)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
