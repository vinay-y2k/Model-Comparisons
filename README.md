# NYC TLC Taxi Fare Prediction Benchmark

An empirical machine learning benchmark evaluating **Ridge Regression** against **LightGBM (`LGBMRegressor`)** on **2,690,803 real-world NYC Taxi & Limousine Commission (TLC) Yellow Taxi bookings**. Both models are assessed using a reproducible 5-criteria rubric computed programmatically from held-out test metrics.

![NYC TLC Fare Prediction Benchmark Dashboard](fare_benchmark_dashboard.png)

---

## 1. Dataset & Feature Engineering

- **Source:** NYC TLC Yellow Taxi Trip Records (`yellow_tripdata_2024-01.parquet`)
- **Dataset Scale:** **2,690,803** cleaned bookings split 80/20 into **2,152,642 training** and **538,161 test trips**
- **Data Cleaning:** Filtered voided meters and sensor anomalies (`fare_amount` \$3–\$250, `trip_distance` 0.1–100 miles, valid TLC zones 1–263)
- **Input Features (7):**
  - Categorical: `PULocationID`, `DOLocationID` (all 263 NYC taxi zones)
  - Numerical: `trip_distance`, `passenger_count`, `pickup_hour`, `pickup_dow`, `is_weekend`

---

## 2. Preset 5-Criteria Evaluation Rubric (50-Point Scale)

Before training, five evaluation criteria were defined and scored programmatically on a **1–10 scale** (50 points maximum):

1. **Overall Accuracy (R²):** Goodness-of-fit across standard metered trips.
2. **Non-Linear & Flat-Rate Capture (MAE):** Captures rush-hour congestion and regulated JFK/Newark airport flat rates without manual interaction features.
3. **Training Speed:** Scales efficiently across 2.15M+ training rows.
4. **Tail & Outlier Control (Top-1% MAE):** Minimizes large dollar errors on long-haul and high-fare bookings.
5. **Interpretability:** Ease of auditing how zones, distance, and time drive predicted fares.

---

## 3. Experimental Results (538,161 Test Trips)

| Metric / Criterion                 | Ridge Regression (L2 Linear) | LGBMRegressor (`lightgbm`) |           Difference            |
| :--------------------------------- | :--------------------------: | :------------------------: | :-----------------------------: |
| **Train Time (2.15M Rows)**        |          **4.61 s**          |           5.01 s           |         +0.40 s (+8.7%)         |
| **Mean Absolute Error (MAE)**      |            \$2.37            |         **\$1.59**         | **-32.9% error** (-\$0.78/trip) |
| **Root Mean Squared Error (RMSE)** |            \$4.11            |         **\$3.16**         | **-23.1% error** (-\$0.95/trip) |
| **R² Score**                       |            0.9332            |         **0.9603**         |           **+0.0271**           |
| **Top-1% High-Fare MAE**           |            \$6.25            |         **\$2.92**         | **-53.3% error** (-\$3.33/trip) |
| **Overall Accuracy (1–10)**        |              7               |           **9**            |               +2                |
| **Non-Linear & Flat-Rate (1–10)**  |              3               |           **7**            |               +4                |
| **Training Speed (1–10)**          |            **9**             |           **9**            |                0                |
| **Tail & Outlier Control (1–10)**  |              4               |           **9**            |               +5                |
| **Interpretability (1–10)**        |            **9**             |             7              |               -2                |
| **Total Rubric Score**             |         **32 / 50**          |        **41 / 50**         |          **+9 points**          |

### Visual Diagnostic Takeaways

- **LGBMRegressor (`41/50`):** Keeps predictions tightly concentrated within \(\pm\$3\) (green) along the ideal `y = x` line across all fare tiers, accurately isolating the regulated **\$70 JFK airport flat-rate cluster** via native categorical zone splits.
- **Ridge Regression (`32/50`):** Exhibits wider outlier dispersion (orange) on congested mid-tier trips and smears **\$70 airport flat-rate bookings** vertically across **\$55–\$85** due to its additive linear mileage weights.

---

## 4. Final Recommendation

**Deploy `LGBMRegressor` (41/50 vs. 32/50).** While Ridge Regression trains slightly faster (**4.61s vs. 5.01s**), `LGBMRegressor` processes over **2.15 million training trips in ~5 seconds** while cutting average fare error by **32.9% (\$1.59 vs. \$2.37 MAE)** and slashing Top-1% long-haul error by **53.3% (\$2.92 vs. \$6.25 MAE)**. Trading just **0.40 seconds** of offline training time to save **\$0.78 per standard booking** and **\$3.33 on high-fare airport trips** makes `LGBMRegressor` the clear winner for production deployment.

---

## 5. Repository Structure & Reproduction

```text
├── train_models.py               # Trains models on NYC TLC data & exports locked artifacts
├── plot_dashboard.py             # Reads saved artifacts & renders the 300-DPI PNG dashboard
├── benchmark_results.json        # Locked-in evaluation metrics & baseline errors
├── diagnostic_sample.parquet     # 3,000-trip visual subsample for scatter diagnostics
├── fare_benchmark_dashboard.png  # 300-DPI executive dashboard graphic
└── README.md
```

### Quickstart

1. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn lightgbm pyarrow matplotlib
   ```
2. **Train models and export evaluation artifacts:**
   ```bash
   python train_models.py
   ```
3. **Generate the 300-DPI dashboard graphic (without retraining):**
   ```bash
   python plot_dashboard.py
   ```
