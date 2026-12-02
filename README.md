# Short-Horizon Return Prediction Pipeline (i-RAGE Challenge)

Memory-optimized Python data engineering, microstructure feature extraction, and multi-model benchmarking pipeline built for **high-frequency limit order book (LOB) return prediction** (~4+ GB Parquet dataset, **2.4M+ samples** across train and **410,139** test rows).

---

## Overview

High-frequency order book datasets exhibit low single-feature signal-to-noise ratios (`|r| < 0.03`), high dimensionality, and strict RAM constraints. This repository implements an end-to-end experimentation and validation workflow covering:

1. **Chunked Columnar Ingestion:** Reads multi-gigabyte `train.parquet` and `test.parquet` files via `pyarrow.parquet` in 50–100 column batches with explicit `float32` downcasting, NaN sanitization, and garbage collection (`gc.collect()`) to avoid out-of-memory failures.
2. **Order-Book Microstructure Feature Engineering:** Extracts bid/ask (`S01`/`S02`), 11-level depth (`S03_D02`), and multi-lag difference (`LagT1`/`LagT2`/`LagT3`) interactions—including order-flow imbalance (OFI), book pressure, and microprice signals.
3. **Leak-Free Cross-Validation & Benchmarking:** Evaluates gradient-boosted trees (`LightGBM`, `CatBoost`), regularized linear models (`Ridge`), and multi-loss objectives (`MSE`, `Huber`, `Fair`) under `GroupKFold` (`CV_GROUP`) splits.
4. **Distribution Diagnostics & Automated Verification:** Compares predicted vs. target variance (`scaling_diagnostics.json` identifying 44x variance shrinkage under L2/MSE regularization on noisy targets) and runs automated pre-release sanity checks on schema, row counts, duplicates, and NaN/Inf values.

---

## Pipeline Architecture

```text
train.parquet / test.parquet (4+ GB, 2.4M+ total rows)
   │
   ├── 1. Schema & Integrity Checks (check_schema.py, check_data.py, check_duplicates.py, adv_val.py)
   │      └── Column parity, ID uniqueness, missingness audit, adversarial train/test drift check
   │
   ├── 2. Memory-Safe Feature Pipeline (final_pipeline.py, improved_memory_pipeline.py)
   │      ├── Batched PyArrow column reads (50-col chunks -> float32)
   │      ├── Correlation screening & LOB microstructure interactions
   │      └── GroupKFold cross-validation (CV_GROUP)
   │
   ├── 3. Model & Calibration Benchmarking (catboost_pipeline.py, multi_strategies.py)
   │      ├── LightGBM (MSE / Huber / Fair) + CatBoost + Ridge ensembles
   │      └── Variance-matching, quantile mapping, rank transformation & clipped scaling
   │
   └── 4. Snapshot Verification (verify_deliverables.py, scaling_diagnostics.json)
          └── Asserts 410,139 test IDs, finite predictions, and distribution alignment
```

---

## Key Repository Files

| File | Purpose |
| :--- | :--- |
| `final_pipeline.py` | End-to-end LOB microstructure feature engineering + `GroupKFold` LightGBM training pipeline |
| `improved_memory_pipeline.py` | Batched PyArrow low-RAM pipeline with `TargetScaler`, correlation filtering, and multi-loss evaluation |
| `catboost_pipeline.py` | CatBoost gradient-boosting benchmark and blend generation |
| `multi_strategies.py` | Benchmarks 5 post-processing & calibration strategies (std scaling, quantile mapping, rank matching, clipped scaling, ensemble) |
| `check_schema.py` / `check_data.py` / `check_duplicates.py` | Automated dataset schema, missing-value, and duplicate-row validation scripts |
| `adv_val.py` | Adversarial validation checking feature distribution shift between train and test splits |
| `verify_deliverables.py` | Automated pre-submission verification suite validating row counts (`410,139`), schema, and diagnostics |
| `scaling_diagnostics.json` | Logged distribution statistics comparing raw model output (`std = 0.000833`) against target distribution (`std = 0.036660`) |

---

## Running the Pipeline & Validation Checks

### Prerequisites
```bash
pip install numpy pandas pyarrow scikit-learn lightgbm catboost
```

### Execute Pipeline & Verify Outputs
Place `train.parquet` and `test.parquet` in the repository root, then run:

```bash
# 1. Run dataset schema and integrity checks
python check_schema.py
python check_duplicates.py

# 2. Train memory-optimized microstructure pipeline
python final_pipeline.py

# 3. Generate calibrated strategy benchmarks and run verification tests
python multi_strategies.py
python verify_deliverables.py
```

---

## Author

**Devansh Khandar**  
B.Tech in Electronics & Telecommunication (Honors in AI/ML), DJ Sanghvi College of Engineering  
[Portfolio](https://devanshkhandar-portfolio.vercel.app/) | [LinkedIn](https://www.linkedin.com/in/devansh-khandar-9573a521a/)
