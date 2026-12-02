# AIS Anomalous Track Detection (2021)

AIS 선박 항적 특징값으로 이상항적을 이진 분류한 실험 노트북 — 2021년 7월 작업 기록.

A July 2021 experiment notebook: binary classification of anomalous vessel tracks from AIS-derived features.

## Data (not included)

About 1.02M track segments (6-minute windows, April 2021) read from an internal PostgreSQL database, joined with an AIS ship-type table (968,234 rows after the join).

| Feature | Description |
|---|---|
| `change_cnt`, `change_cnt2` | Course-change counts within the window (two thresholds) |
| `min_cog`, `max_cog` | Min / max course-over-ground change |
| `avg_sog`, `min_sog`, `max_sog` | Speed-over-ground statistics |
| `nm` | AIS ship type, one-hot encoded (37 categories) |
| `abnormal` | Label: `ab` → 1, `no` → 0 (normal 938,149 / abnormal 30,085) |

Missing COG values were filled with 0, and features were scaled with `MinMaxScaler`. The data used a 70/30 train/test split.

## Models

- **Logistic regression** — test accuracy 0.99986
- **DNN** (Keras: Dense 20 → 10 → 1, ReLU/sigmoid, RMSprop, 50 epochs) — test loss ≈ 7.6e-11

The near-perfect scores suggest the label was derived from rules on these same features, so the models mostly re-learn those rules.

## Privacy / de-identification

- DB host, credentials and table names are replaced with environment variables (`DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_PORT`) and generic table names.
- Vessel identifiers (MMSI) in cell outputs are replaced with pseudonyms (`VESSEL_0001`, …).
- Server paths are removed. No raw data or trained model files are included.

## Requirements

Python 3.7, pandas, numpy, psycopg2, scikit-learn, TensorFlow 2.x (Keras), seaborn.
