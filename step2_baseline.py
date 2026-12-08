"""SKAB Project 3 — Step 2: file-level split + initial baseline evaluation.

This script evaluates VALIDATION data only. Held-out TEST experiment files are
never used for model selection or threshold tuning.

Supervision disclosure:
  * For normal-only fitting, anomaly==0 labels are used to FILTER training rows.
  * Isolation Forest does not receive anomaly labels in its fit() call.
  * Validation anomaly labels ARE used to select the detection threshold.
  * Therefore this is a semi-supervised/one-class anomaly-detection protocol,
    not a claim of fully label-free unsupervised learning.

Required: pip install numpy pandas scikit-learn matplotlib
"""

from __future__ import annotations

import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score, precision_recall_curve,
    precision_score, recall_score, f1_score, confusion_matrix,
)
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_DIR = Path(os.environ.get(
    'SKAB_DATA_DIR',
    r'C:\Users\CENOTech\PycharmProjects\PythonProject28\data\SKAB-master\data'
))
OUTPUT_DIR = Path(os.environ['SKAB_OUTPUT_DIR']) if os.environ.get('SKAB_OUTPUT_DIR') else None

SENSORS = [
    'Accelerometer1RMS', 'Accelerometer2RMS', 'Current', 'Pressure',
    'Temperature', 'Thermocouple', 'Voltage', 'Volume Flow RateRMS',
]


def resolve_dir() -> Path:
    for candidate in [DATA_DIR, Path(__file__).parent / 'data' / 'SKAB-master' / 'data',
                      Path(__file__).parent / 'SKAB-master' / 'data']:
        if candidate.exists() and (candidate / 'anomaly-free').exists():
            return candidate.resolve()
    raise FileNotFoundError(
        f'SKAB data path not found: {DATA_DIR}\n'
        'Set DATA_DIR at the top of this file to the directory containing '
        'anomaly-free, valve1, valve2, other.'
    )


def read_experiment(path: Path):
    frame = pd.read_csv(path, sep=';')
    missing = [c for c in SENSORS if c not in frame.columns]
    if missing:
        raise ValueError(f'{path} missing sensor columns: {missing}')
    x = frame[SENSORS].to_numpy(dtype=np.float64)
    if 'anomaly' in frame:
        y = frame['anomaly'].to_numpy(dtype=np.int64)
    elif path.parent.name == 'anomaly-free':
        y = np.zeros(len(frame), dtype=np.int64)
    else:
        raise ValueError(f'{path}: no anomaly column')
    if not np.isfinite(x).all():
        raise ValueError(f'{path}: non-finite sensor values detected')
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f'{path}: label must be 0 or 1')
    return x, y


def stable_file_split(data_dir: Path):
    """Stratify at entire experiment-file level (not row level)."""
    rng = np.random.default_rng(SEED)
    files = []
    for group in ['other', 'valve1', 'valve2']:
        group_files = sorted((data_dir / group).glob('*.csv'), key=lambda p: int(p.stem))
        if len(group_files) < 3:
            raise ValueError(f'{group} should contain >=3 CSV files')
        indices = rng.permutation(len(group_files))
        n_val = max(1, int(round(len(group_files) * .2)))
        n_test = max(1, int(round(len(group_files) * .2)))
        for rank, idx in enumerate(indices):
            split = ('test' if rank < n_test else
                     'validation' if rank < n_test + n_val else 'train')
            files.append((group_files[idx], group, split))
    clean_files = sorted((data_dir / 'anomaly-free').glob('*.csv'))
    if len(clean_files) != 1:
        raise ValueError('Expected one anomaly-free CSV in standard SKAB dataset')
    files.append((clean_files[0], 'anomaly-free', 'train'))
    return files


def get_metrics(y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
    }
    if scores is not None:
        result['auprc_average_precision'] = (
            average_precision_score(y_true, scores) if len(np.unique(y_true)) == 2 else np.nan
        )
    return result


def threshold_by_val_f1(y_true, scores):
    """Select threshold for greatest unadjusted validation F1.
    For any exact ties, select candidate with larger precision.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    f1_values = 2 * precisions[:-1] * recalls[:-1] / (
        precisions[:-1] + recalls[:-1] + 1e-12
    )
    top = np.flatnonzero(np.isclose(f1_values, f1_values.max(), atol=1e-12))
    if len(top) > 1:
        best_i = int(top[np.argmax(precisions[top])])
    else:
        best_i = int(top[0])
    return float(thresholds[best_i]), precisions, recalls, thresholds, f1_values


def point_adjust_per_file(y_true, y_pred, lengths):
    """True-event segment PA, separately applied within EACH experiment file.
    This uses ground truth at evaluation time, hence is not deployable online.
    """
    y_adj = y_pred.copy()
    offset = 0
    for length in lengths:
        gt = y_true[offset:offset+length]
        pred = y_adj[offset:offset+length]
        # Find starts/ends of positive runs. End indices are exclusive.
        padded = np.r_[0, gt, 0]
        starts = np.flatnonzero(np.diff(padded) == 1)
        ends = np.flatnonzero(np.diff(padded) == -1)
        for start, end in zip(starts, ends):
            if np.any(pred[start:end] == 1):
                pred[start:end] = 1
        y_adj[offset:offset+length] = pred
        offset += length
    assert offset == len(y_true)
    return y_adj


def main():
    data_dir = resolve_dir()
    output_dir = OUTPUT_DIR or data_dir.parent / 'skab_step2_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    print('=' * 72, flush=True)
    print('SKAB STEP 2 | FILE-LEVEL SPLIT + VAL ONLY BASELINE', flush=True)
    print('DATA:', data_dir, flush=True)
    print('OUTPUT:', output_dir, flush=True)
    print('=' * 72, flush=True)

    split_files = stable_file_split(data_dir)
    manifest = []
    train_normal = []
    val_x, val_y, val_lengths, val_groups, val_names = [], [], [], [], []

    for file_path, group, split in split_files:
        x, y = read_experiment(file_path)
        manifest.append({
            'file': str(file_path.relative_to(data_dir)).replace('\\', '/'),
            'group': group, 'split': split,
            'rows': len(y), 'normal_rows': int((y == 0).sum()),
            'anomaly_rows': int((y == 1).sum()),
        })
        if split == 'train':
            # Explicit label use: select only anomaly==0 for fit/scaler.
            train_normal.append(x[y == 0])
        elif split == 'validation':
            val_x.append(x)
            val_y.append(y)
            val_lengths.append(len(y))
            val_groups.extend([group] * len(y))
            val_names.append(str(file_path.relative_to(data_dir)))
        # 'test': Metadata recorded in split manifest only. Not scored/tuned.

    manifest_df = pd.DataFrame(manifest).sort_values(['split', 'group', 'file'])
    manifest_df.to_csv(output_dir / '01_split_manifest.csv', index=False, encoding='utf-8-sig')
    print('\nSPLIT COUNTS:')
    print(manifest_df.groupby(['split', 'group']).agg(
        files=('file', 'count'), rows=('rows', 'sum'),
        anomaly_rows=('anomaly_rows', 'sum')).to_string(), flush=True)

    x_train = np.concatenate(train_normal)
    x_val = np.concatenate(val_x)
    y_val = np.concatenate(val_y)
    groups_val = np.array(val_groups)
    print(f'\nTRAIN normal-only samples: {len(x_train):,}', flush=True)
    print(f'VALIDATION samples: {len(y_val):,} | positives: {y_val.sum():,}', flush=True)
    print('HELD-OUT TEST: not scored or used for model selection.', flush=True)
    print('Label use: train normal filtering YES; fit labels NO; val threshold labels YES.', flush=True)

    scaler = StandardScaler().fit(x_train)
    x_train_s = scaler.transform(x_train)
    x_val_s = scaler.transform(x_val)

    print('\nTraining Isolation Forest...', flush=True)
    iforest = IsolationForest(n_estimators=200, max_samples=256,
                              contamination='auto', random_state=SEED, n_jobs=-1)
    iforest.fit(x_train_s)
    # sklearn score_samples higher = more normal, so change sign.
    scores_if = -iforest.score_samples(x_val_s)
    scores_z = np.max(np.abs(x_val_s), axis=1)  # simple statistical baseline

    rows = []
    group_rows = []
    curves = {}
    for name, scores in [('IsolationForest', scores_if), ('MaxAbsZscore', scores_z)]:
        threshold, p, r, ths, f1_by_threshold = threshold_by_val_f1(y_val, scores)
        y_pred = (scores >= threshold).astype(np.int64)
        y_pa = point_adjust_per_file(y_val, y_pred, val_lengths)
        base = get_metrics(y_val, y_pred, scores)
        pa = get_metrics(y_val, y_pa)
        rows.append({'model': name, 'metric_protocol': 'WITHOUT_PA',
                     'threshold': threshold, **base})
        rows.append({'model': name, 'metric_protocol': 'WITH_PA',
                     'threshold': threshold, 'auprc_average_precision': np.nan,
                     **pa})
        curves[name] = (ths, f1_by_threshold, p, r)
        print(f'\n{name}: threshold={threshold:.6f}', flush=True)
        print(f' WITHOUT PA: F1={base["f1"]:.4f}, Precision={base["precision"]:.4f}, '
              f'Recall={base["recall"]:.4f}, AUPRC(AP)={base["auprc_average_precision"]:.4f}', flush=True)
        print(f' WITH PA   : F1={pa["f1"]:.4f}, Precision={pa["precision"]:.4f}, '
              f'Recall={pa["recall"]:.4f} [evaluation adjustment ONLY]', flush=True)

        # Per-group validation metrics without PA for diagnosing generalization.
        for group in ['other', 'valve1', 'valve2']:
            ix = groups_val == group
            if not ix.any():
                continue
            gm = get_metrics(y_val[ix], y_pred[ix])
            gm['model'], gm['group'], gm['observations'] = name, group, int(ix.sum())
            group_rows.append(gm)

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / '02_validation_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(group_rows).to_csv(output_dir / '03_validation_by_group.csv', index=False, encoding='utf-8-sig')

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (ths, fs, p, r) in curves.items():
        ax.plot(r, p, label=name, linewidth=2)
    prevalence = float(y_val.mean())
    ax.axhline(prevalence, linestyle='--', linewidth=1, label=f'Random AP baseline={prevalence:.3f}')
    ax.set(xlabel='Recall', ylabel='Precision', title='Validation Precision-Recall Curves',
           xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=.25)
    ax.legend(loc='best')
    fig.tight_layout()
    fig.savefig(output_dir / '04_validation_pr_curves.png', dpi=170)
    plt.close(fig)

    # Threshold scales are different between models; separate axes avoid a
    # misleading joint threshold comparison.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, (name, (ths, fs, p, r)) in zip(axes, curves.items()):
        if len(ths) > 2000:
            ids = np.linspace(0, len(ths)-1, 2000).astype(int)
        else:
            ids = np.arange(len(ths))
        ax.plot(ths[ids], fs[ids], linewidth=1.5)
        ax.set(title=name, xlabel='Anomaly-score threshold', ylabel='F1 without PA')
        ax.grid(alpha=.25)
    fig.suptitle('Validation F1 vs Threshold (separate score scales)')
    fig.tight_layout()
    fig.savefig(output_dir / '05_val_f1_by_threshold.png', dpi=170)
    plt.close(fig)

    summary = {
        'seed': SEED, 'split_policy': 'stratified by experiment CSV across other/valve1/valve2',
        'train_normal_rows': int(len(x_train)), 'validation_rows': int(len(y_val)),
        'validation_positives': int(y_val.sum()),
        'test_usage': 'held out (not evaluated)',
        'training_labels_used': 'YES, to filter normal samples',
        'model_fit_labels_used': 'NO',
        'validation_labels_used_for_threshold': 'YES',
        'threshold_criterion': 'maximize validation F1 WITHOUT PA',
        'PA_protocol': 'segment adjustment within true anomaly intervals, per CSV',
        'AUPRC_protocol': 'Average Precision of raw unadjusted anomaly scores',
        'results': results.to_dict(orient='records'),
    }
    with (output_dir / '00_readme_results.json').open('w', encoding='utf-8') as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print('\n' + '=' * 72)
    print('SAVED: 00_readme_results.json, 01_split_manifest.csv, 02_validation_metrics.csv,',
          '03_validation_by_group.csv, 04_validation_pr_curves.png,',
          '05_val_f1_by_threshold.png', sep='\n', flush=True)
    print('NEXT: train Autoencoder with SAME split + scaler; reserve TEST for final.', flush=True)
    print('=' * 72, flush=True)


if __name__ == '__main__':
    main()
