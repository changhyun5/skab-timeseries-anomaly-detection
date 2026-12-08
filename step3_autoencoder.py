"""SKAB Project 3 — STEP 3: pointwise Autoencoder (validation ONLY).

Matches STEP 2's exact experiment-file split by reading its saved manifest.
Fits StandardScaler only on normal rows from TRAIN experiment files.
Uses no anomaly labels in AE loss; uses TRAIN labels only for normal filtering;
uses VALIDATION anomaly labels to select AE variant and score threshold.
TEST experiment files are not read, predicted, or scored in this script.

Outputs in SKAB-master/skab_step3_results/. All reported numbers here are
VALIDATION results; do not call them final TEST results.

Requirements: pip install numpy pandas matplotlib scikit-learn torch
"""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Tiny fully-connected networks are often faster on CPU with fewer worker threads.
if not torch.cuda.is_available():
    torch.set_num_threads(min(4, os.cpu_count() or 1))

# =============================================================
# 0. PATHS AND EXPERIMENT SETTINGS
# =============================================================
SEED = 42
DATA_DIR = Path(os.environ.get(
    'SKAB_DATA_DIR',
    r'C:\Users\CENOTech\PycharmProjects\PythonProject28\data\SKAB-master\data'
))
# The manifest is the source of truth: do NOT make another random split.
STEP2_DIR = Path(os.environ['SKAB_STEP2_DIR']) if 'SKAB_STEP2_DIR' in os.environ else None
OUTPUT_DIR = Path(os.environ['SKAB_STEP3_DIR']) if 'SKAB_STEP3_DIR' in os.environ else None

SENSORS = [
    'Accelerometer1RMS', 'Accelerometer2RMS', 'Current', 'Pressure',
    'Temperature', 'Thermocouple', 'Voltage', 'Volume Flow RateRMS',
]

BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MAX_EPOCHS = 50
PATIENCE = 7
TRAIN_HOLDOUT_FRACTION = 0.10  # normal-only internal training monitoring set

# 4 prespecified candidate architectures (same data, scaler and training rules)
CANDIDATES = [
    {'name': 'AE_32_16_B2', 'hidden1': 32, 'hidden2': 16, 'bottleneck': 2},
    {'name': 'AE_32_16_B4', 'hidden1': 32, 'hidden2': 16, 'bottleneck': 4},
    {'name': 'AE_64_32_B6', 'hidden1': 64, 'hidden2': 32, 'bottleneck': 6},
    {'name': 'AE_64_32_B8', 'hidden1': 64, 'hidden2': 32, 'bottleneck': 8},
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dir() -> Path:
    candidates = [
        DATA_DIR,
        Path(__file__).parent / 'data' / 'SKAB-master' / 'data',
        Path(__file__).parent / 'SKAB-master' / 'data',
    ]
    for candidate in candidates:
        if candidate.exists() and (candidate / 'anomaly-free').is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        'Cannot find SKAB data directory. Update DATA_DIR to the folder '
        'containing anomaly-free, other, valve1, valve2.'
    )


def read_experiment(path: Path):
    df = pd.read_csv(path, sep=';')
    missing = [col for col in SENSORS if col not in df.columns]
    if missing:
        raise ValueError(f'Missing sensor columns in {path}: {missing}')
    x = df[SENSORS].to_numpy(dtype=np.float64)
    if 'anomaly' in df.columns:
        y = df['anomaly'].to_numpy(dtype=np.int64)
    elif path.parent.name == 'anomaly-free':
        y = np.zeros(len(df), dtype=np.int64)
    else:
        raise ValueError(f'No anomaly labels in {path}')
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError(f'Non-finite values or invalid labels in {path}')
    return x, y


class PointwiseAutoencoder(nn.Module):
    """Feedforward reconstruction network: 8 -> hidden1 -> hidden2 -> bottleneck -> ... -> 8.
    This is a pointwise baseline: it does NOT yet learn temporal windows.
    """
    def __init__(self, n_features=8, hidden1=32, hidden2=16, bottleneck=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, bottleneck),
            nn.Linear(bottleneck, hidden2), nn.ReLU(),
            nn.Linear(hidden2, hidden1), nn.ReLU(),
            nn.Linear(hidden1, n_features),
        )

    def forward(self, x):
        return self.net(x)


def train_ae(config, x_train_s, device):
    """Return best weights from an internal holdout of TRAIN normal data."""
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(x_train_s))
    n_holdout = max(1, int(len(perm) * TRAIN_HOLDOUT_FRACTION))
    internal_val_idx, fit_idx = perm[:n_holdout], perm[n_holdout:]

    train_tensor = torch.from_numpy(x_train_s[fit_idx].astype(np.float32))
    holdout_tensor = torch.from_numpy(x_train_s[internal_val_idx].astype(np.float32))
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=BATCH_SIZE,
                              shuffle=True, generator=generator, num_workers=0)
    holdout_loader = DataLoader(TensorDataset(holdout_tensor), batch_size=BATCH_SIZE,
                                shuffle=False, num_workers=0)

    model = PointwiseAutoencoder(n_features=len(SENSORS), **{
        key: config[key] for key in ('hidden1', 'hidden2', 'bottleneck')
    }).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss(reduction='mean')

    best_loss = float('inf')
    best_epoch = 0
    best_weights = None
    bad_epochs = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_sum = 0.0
        train_n = 0
        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), xb)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.item()) * len(xb)
            train_n += len(xb)

        model.eval()
        val_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for (xb,) in holdout_loader:
                xb = xb.to(device)
                loss = criterion(model(xb), xb)
                val_sum += float(loss.item()) * len(xb)
                val_n += len(xb)
        train_mse = train_sum / train_n
        val_mse = val_sum / val_n
        history.append({'candidate': config['name'], 'epoch': epoch,
                        'train_reconstruction_mse': train_mse,
                        'holdout_normal_reconstruction_mse': val_mse})
        if val_mse < best_loss - 1e-8:
            best_loss = val_mse
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 5 == 0 or bad_epochs >= PATIENCE:
            print(f'  Epoch {epoch:02d}: train MSE={train_mse:.6f} | '
                  f'normal holdout MSE={val_mse:.6f}', flush=True)
        if bad_epochs >= PATIENCE:
            print('  Early stopping.', flush=True)
            break

    if best_weights is None:
        raise RuntimeError('No best model weights saved.')
    model.load_state_dict(best_weights)
    return model, best_weights, best_epoch, best_loss, history


@torch.no_grad()
def reconstruction_scores(model, x_scaled, device, batch_size=2048):
    model.eval()
    tensor = torch.from_numpy(x_scaled.astype(np.float32))
    loader = DataLoader(TensorDataset(tensor), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    pieces = []
    for (xb,) in loader:
        xb = xb.to(device)
        reconstructed = model(xb)
        # larger squared reconstruction error = more anomalous
        score = torch.mean((xb - reconstructed) ** 2, dim=1)
        pieces.append(score.cpu().numpy())
    return np.concatenate(pieces).astype(np.float64)


def threshold_by_val_f1(y_true, scores):
    # EXACTLY the same threshold method as Step 2.
    p, r, thresholds = precision_recall_curve(y_true, scores)
    f1_values = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    best = np.flatnonzero(np.isclose(f1_values, f1_values.max(), atol=1e-12))
    idx = int(best[np.argmax(p[best])]) if len(best) > 1 else int(best[0])
    return float(thresholds[idx]), p, r, thresholds, f1_values


def point_adjust_per_file(y_true, y_pred, lengths):
    adjusted = y_pred.copy()
    offset = 0
    for n in lengths:
        gt = y_true[offset:offset+n]
        pred = adjusted[offset:offset+n]
        padded = np.r_[0, gt, 0]
        starts = np.flatnonzero(np.diff(padded) == 1)
        ends = np.flatnonzero(np.diff(padded) == -1)
        for start, end in zip(starts, ends):
            if np.any(pred[start:end] == 1):
                pred[start:end] = 1
        adjusted[offset:offset+n] = pred
        offset += n
    assert offset == len(y_true)
    return adjusted


def metrics(y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
    }
    if scores is not None:
        result['auprc_average_precision'] = float(average_precision_score(y_true, scores))
    return result


def main():
    set_seed(SEED)
    data_dir = resolve_dir()
    step2_dir = STEP2_DIR or data_dir.parent / 'skab_step2_results'
    output_dir = OUTPUT_DIR or data_dir.parent / 'skab_step3_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = step2_dir / '01_split_manifest.csv'
    baseline_metrics_path = step2_dir / '02_validation_metrics.csv'
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f'Missing {manifest_path}\nRun Step 2 first: its file-level split '
            'must be reused unchanged for a fair model comparison.'
        )

    manifest = pd.read_csv(manifest_path)
    required = {'file', 'group', 'split', 'rows', 'anomaly_rows'}
    if not required.issubset(manifest.columns):
        raise ValueError('Step 2 manifest missing required columns: ' + str(required - set(manifest.columns)))
    if set(manifest['split']) != {'train', 'validation', 'test'}:
        raise ValueError('Manifest must contain train, validation, and test.')
    if manifest['file'].duplicated().any():
        raise ValueError('Duplicate file names in Step 2 manifest.')

    train_normals = []
    val_xs, val_ys, val_lengths, val_groups, val_files = [], [], [], [], []
    for row in manifest.itertuples(index=False):
        # TEST files are deliberately NOT OPENED, even for diagnostics.
        if row.split == 'test':
            continue
        file = data_dir / row.file
        if not file.is_file():
            raise FileNotFoundError(f'Manifest experiment not found: {file}')
        x, y = read_experiment(file)
        if len(y) != int(row.rows) or int(y.sum()) != int(row.anomaly_rows):
            raise ValueError(f'Manifest differs from CSV: {row.file}. Stop to avoid split mismatch.')
        if row.split == 'train':
            # LABEL USE DISCLOSURE: filtering anomaly==0 is supervised selection.
            train_normals.append(x[y == 0])
        elif row.split == 'validation':
            val_xs.append(x)
            val_ys.append(y)
            val_lengths.append(len(y))
            val_groups.extend([row.group] * len(y))
            val_files.extend([row.file] * len(y))

    x_train = np.concatenate(train_normals)
    x_val = np.concatenate(val_xs)
    y_val = np.concatenate(val_ys)
    groups_val = np.asarray(val_groups)
    if (len(x_train) != 23483 or len(y_val) != 7425 or int(y_val.sum()) != 2373):
        raise ValueError('Unexpected Step 2 sample counts. Check CSV files/manifest!')

    scaler = StandardScaler().fit(x_train)  # same fit population as Step 2
    x_train_s = scaler.transform(x_train)
    x_val_s = scaler.transform(x_val)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 74, flush=True)
    print('SKAB STEP 3 | POINTWISE AUTOENCODER | VALIDATION ONLY', flush=True)
    print('Device:', device, '| Train normal:', len(x_train), '| Validation:', len(y_val),
          '| Val positives:', int(y_val.sum()), flush=True)
    print('Using split:', manifest_path, flush=True)
    print('Test files are NOT read or scored. Labels: normal train filtering YES, '
          'AE fit NO, val model/threshold selection YES.', flush=True)
    print('=' * 74, flush=True)

    results = []
    histories = []
    trained = {}
    for cfg in CANDIDATES:
        print(f'\nTraining {cfg["name"]} ...', flush=True)
        model, state, best_epoch, best_normal_loss, hist = train_ae(cfg, x_train_s, device)
        histories.extend(hist)
        scores = reconstruction_scores(model, x_val_s, device)
        threshold, p, r, ths, f1_curve = threshold_by_val_f1(y_val, scores)
        pred = (scores >= threshold).astype(np.int64)
        pred_pa = point_adjust_per_file(y_val, pred, val_lengths)
        base = metrics(y_val, pred, scores)
        adjusted = metrics(y_val, pred_pa)
        print(f'  Chosen threshold={threshold:.6f} | Best normal holdout epoch={best_epoch}', flush=True)
        print(f'  WITHOUT PA: F1={base["f1"]:.4f} Precision={base["precision"]:.4f} '
              f'Recall={base["recall"]:.4f} AUPRC={base["auprc_average_precision"]:.4f}', flush=True)
        print(f'  WITH PA   : F1={adjusted["f1"]:.4f} Precision={adjusted["precision"]:.4f} '
              f'Recall={adjusted["recall"]:.4f}', flush=True)
        results.append({**cfg, 'best_epoch': best_epoch,
                        'normal_holdout_mse': best_normal_loss, 'threshold': threshold,
                        'without_pa_f1': base['f1'], 'without_pa_precision': base['precision'],
                        'without_pa_recall': base['recall'],
                        'without_pa_auprc': base['auprc_average_precision'],
                        'with_pa_f1': adjusted['f1'], 'with_pa_precision': adjusted['precision'],
                        'with_pa_recall': adjusted['recall'], 'without_pa_FP': base['FP'],
                        'without_pa_FN': base['FN']})
        trained[cfg['name']] = {
            'cfg': cfg, 'model': model, 'state': state, 'scores': scores,
            'threshold': threshold, 'metrics': base, 'metrics_pa': adjusted,
            'precision_curve': p, 'recall_curve': r,
            'thresholds_curve': ths, 'f1_curve': f1_curve,
        }

    candidate_df = pd.DataFrame(results).sort_values(
        ['without_pa_f1', 'without_pa_auprc'], ascending=[False, False]
    )
    candidate_df.to_csv(output_dir / '01_autoencoder_candidates.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(histories).to_csv(output_dir / '02_train_loss_history.csv', index=False, encoding='utf-8-sig')

    best_name = str(candidate_df.iloc[0]['name'])
    best = trained[best_name]
    best_scores = best['scores']
    best_pred = (best_scores >= best['threshold']).astype(np.int64)
    best_pa = point_adjust_per_file(y_val, best_pred, val_lengths)

    # Same table schema as Step 2, allowing straightforward side-by-side comparison.
    best_metrics = pd.DataFrame([
        {'model': f'Autoencoder_{best_name}', 'metric_protocol': 'WITHOUT_PA',
         'threshold': best['threshold'], **best['metrics']},
        {'model': f'Autoencoder_{best_name}', 'metric_protocol': 'WITH_PA',
         'threshold': best['threshold'], 'auprc_average_precision': np.nan,
         **best['metrics_pa']},
    ])
    best_metrics.to_csv(output_dir / '03_best_validation_metrics.csv', index=False, encoding='utf-8-sig')

    # Comparison is meaningful because file split, scaler population, metric and PA are identical.
    if baseline_metrics_path.is_file():
        baseline_df = pd.read_csv(baseline_metrics_path)
        compared = pd.concat([baseline_df, best_metrics], ignore_index=True)
    else:
        print('Step2 validation metrics CSV not found; only AE metrics will be saved.', flush=True)
        compared = best_metrics
    compared.to_csv(output_dir / '04_all_models_validation_comparison.csv',
                    index=False, encoding='utf-8-sig')

    group_rows = []
    for group in ['other', 'valve1', 'valve2']:
        mask = groups_val == group
        if not mask.any():
            continue
        gm = metrics(y_val[mask], best_pred[mask], best_scores[mask])
        group_rows.append({'model': f'Autoencoder_{best_name}', 'group': group,
                           'observations': int(mask.sum()), 'anomaly_rows': int(y_val[mask].sum()),
                           **gm, 'false_positive_rate': gm['FP'] / max(1, gm['FP'] + gm['TN'])})
    pd.DataFrame(group_rows).to_csv(output_dir / '05_best_validation_by_group.csv',
                                    index=False, encoding='utf-8-sig')

    # Store per-sample predictions (for validating exact per-file PA and later diagnostics).
    pd.DataFrame({
        'file': val_files, 'group': groups_val, 'anomaly_true': y_val,
        'anomaly_score': best_scores, 'pred_without_pa': best_pred, 'pred_with_pa': best_pa,
    }).to_csv(output_dir / '06_best_validation_predictions.csv', index=False, encoding='utf-8-sig')

    # Plot 1: normal-only train learning curves of the four candidates.
    fig, ax = plt.subplots(figsize=(9, 5))
    hist_df = pd.DataFrame(histories)
    for name in [c['name'] for c in CANDIDATES]:
        subset = hist_df[hist_df.candidate == name]
        ax.plot(subset.epoch, subset.holdout_normal_reconstruction_mse, label=name)
    ax.set(xlabel='Epoch', ylabel='Normal holdout MSE',
           title='Autoencoder training — internal normal-only holdout')
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / '07_autoencoder_training_curves.png', dpi=175)
    plt.close(fig)

    # Plot 2: PR curve of selected AE. The random baseline is val anomaly prevalence.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(best['recall_curve'], best['precision_curve'], label=best_name, linewidth=2)
    ax.axhline(float(y_val.mean()), linestyle='--', color='gray',
               label=f'Random AP baseline={y_val.mean():.3f}')
    ax.set(xlabel='Recall', ylabel='Precision',
           title='Autoencoder — Validation Precision-Recall (WITHOUT PA)',
           xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / '08_autoencoder_pr_curve.png', dpi=175)
    plt.close(fig)

    # Plot 3: selected AE's unadjusted F1 vs score threshold.
    ts = best['thresholds_curve']; fs = best['f1_curve']
    ids = np.linspace(0, len(ts)-1, min(1800, len(ts))).astype(int)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ts[ids], fs[ids], linewidth=1.4)
    ax.axvline(best['threshold'], color='tab:red', linestyle='--',
               label=f'Validation best={best["threshold"]:.5f}')
    ax.set(xlabel='Reconstruction MSE threshold', ylabel='F1 (WITHOUT PA)',
           title=f'{best_name}: Validation F1 vs Threshold')
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / '09_autoencoder_f1_threshold.png', dpi=175)
    plt.close(fig)

    torch.save({
        'model_state_dict': best['state'], 'architecture': best['cfg'],
        'sensors': SENSORS, 'scaler_mean': scaler.mean_.copy(),
        'scaler_scale': scaler.scale_.copy(),
        'validation_threshold': best['threshold'], 'seed': SEED,
        'selection_criterion': 'Validation F1 WITHOUT PA',
        'normal_train_filter_labels_used': True,
        'labels_used_by_autoencoder_fit': False,
        'validation_labels_used_for_model_and_threshold': True,
    }, output_dir / '10_best_autoencoder.pth')

    summary = {
        'selected_autoencoder': best_name,
        'selection_basis': 'best F1 WITHOUT PA on validation; ties use higher AUPRC',
        'test_policy': 'TEST FILES NOT OPENED',
        'manifest': str(manifest_path), 'training_normal_rows': int(len(x_train)),
        'validation_rows': int(len(y_val)), 'validation_positives': int(y_val.sum()),
        'normal_train_selection_labels_used': True,
        'model_loss_uses_anomaly_labels': False,
        'internal_early_stop_uses_normal_only_holdout': True,
        'validation_labels_used_for_config_and_threshold': True,
        'point_adjustment': 'per-file ground truth interval, evaluation only',
        'auprc': 'sklearn average_precision_score on raw scores, WITHOUT PA',
        'best_validation_without_pa': best['metrics'],
        'best_validation_with_pa': best['metrics_pa'],
    }
    with (output_dir / '00_experiment_protocol.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 74, flush=True)
    print('SELECTED AE:', best_name, '(VALIDATION selection)', flush=True)
    print('WITHOUT PA: ', best['metrics'], flush=True)
    print('WITH PA:    ', best['metrics_pa'], flush=True)
    print('Saved files to:', output_dir, flush=True)
    print('01_autoencoder_candidates.csv, 03_best_validation_metrics.csv,', flush=True)
    print('04_all_models_validation_comparison.csv, 05_best_validation_by_group.csv,', flush=True)
    print('07_autoencoder_training_curves.png, 08_autoencoder_pr_curve.png,', flush=True)
    print('09_autoencoder_f1_threshold.png, 10_best_autoencoder.pth', flush=True)
    print('Test remains held out. No test score reported.', flush=True)
    print('=' * 74, flush=True)


if __name__ == '__main__':
    main()
