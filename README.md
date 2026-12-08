# skab-timeseries-anomaly-detection
Leakage-free time-series anomaly detection on SKAB industrial pump sensor data using Autoencoders, causal temporal features, and post-test error/ablation diagnostics.
# SKAB Industrial Time-Series Anomaly Detection

End-to-end anomaly detection pipeline on the **Skoltech Anomaly Benchmark (SKAB)** water circulation system dataset. This project focuses on **strict data leakage prevention**, **causal post-processing**, **sensor ablation**, and **controlled post-evaluation diagnostics** using PyTorch Autoencoders.

## Key Engineering Highlights
- **Zero Data Leakage Protocol:** File-level split (`21 Train / 7 Validation / 7 Test`) enforced via a fixed manifest. Test files are strictly isolated during EDA, feature selection, architecture search, and threshold tuning.
- **Sensor & Architecture Optimization:** Reduced 8 raw sensors down to 3 key physical sensors (`Volume Flow RateRMS`, `Temperature`, `Thermocouple`) with a compact bottleneck Autoencoder (`AE_32_16_B3`) and causal `Mean30` smoothing.
- **Rigorous Evaluation:** Evaluated both **Without Point Adjustment (raw point-wise F1)** and **With Point Adjustment (PA)** alongside event detection delay (in samples) and AUPRC.
- **Post-Hoc & Ablation Studies:** Investigated GMM baselines, Causal Window Autoencoders, causal temporal feature engineering (`delta`, `rolling mean/std`), multi-seed stability, and normal distribution shifts across valve/operating groups.

## Project Pipeline

| Step | Script | Description |
| :--- | :--- | :--- |
| **Step 1–3** | `data_step1.py` ~ `step3_autoencoder.py` | Data integrity audit, file-level split (`21/7/7`), Z-score, Isolation Forest & baseline AE |
| **Step 4–6** | `step4_optimize.py` ~ `step6_architecture.py` | Threshold optimization, 8-to-3 sensor ablation, bottleneck architecture & `Mean30` tuning |
| **Step 7** | `step7_final_test.py`, `picture_ppt.py` | Single-run locked Final Test evaluation and presentation figure generation |
| **Step 8–9** | `step8_analysis.py`, `step9_data_re.py` | Post-test group/event error diagnostics & Train/Val-only deep EDA (autocorrelation, intervals) |
| **Step 10–11** | `step10_gmm.py`, `step11_window_ae.py` | Validation-only comparison with Gaussian Mixture Models (GMM) and Causal Window AE |
| **Step 12–13** | `step12_feature_ae.py`, `step13_final_controlled_ae.py` | Causal temporal features (`DELTA5`, `ROLL15`, `COMBINED`) with 3-sensor reconstruction scoring |
| **Step 14** | `step14_review_analysis.py` | Multi-seed stability check, train/test normal distribution shift, and `Raw` vs `Mean30` delay analysis |

## Environment & Dependencies
- Python 3.9+
- `numpy`, `pandas`, `scikit-learn`, `torch`, `matplotlib`, `joblib`, `pillow`

```bash
pip install numpy pandas scikit-learn torch matplotlib joblib pillow
