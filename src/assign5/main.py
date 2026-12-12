import time
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
# from sklearn.ensemble import HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt


# 1. Load real NYC TLC Yellow Taxi Parquet data directly from official CDN
url = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_2024-01.parquet"
)
print(f"Dataset:yellow_tripdata_2024-01.parquet- NYC Taxi & Limousine Commission (TLC) Yellow Taxi records")
cols = [
    "tpep_pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "passenger_count",
    "fare_amount",
]
df = pd.read_parquet(url, columns=cols)
print(f"Number of rows in original dataset: {df.shape[0]}")
# 2. Clean real-world TLC sensor/meter noise (voids, negative fares, extreme glitches)
df = df.dropna()
df = df[
    (df["fare_amount"].between(3.0, 250.0))
    & (df["trip_distance"].between(0.1, 100.0))
    & (df["passenger_count"].between(1, 6))
    & (df["PULocationID"].between(1, 263))
    & (df["DOLocationID"].between(1, 263))
]
print(f"Number of rows in dataset after clean-up: {df.shape[0]}")
# Sample 150,000 real trips for a fast, reproducible benchmark
# df = df.sample(n=150_000, random_state=42).copy()
# print(f"Choosing random 150k rows: {df.shape[0]}")
# 3. Feature engineering from pickup timestamp
dt = pd.to_datetime(df["tpep_pickup_datetime"])
df["pickup_hour"] = dt.dt.hour
df["pickup_dow"] = dt.dt.day_of_week
df["is_weekend"] = (df["pickup_dow"] >= 5).astype(int)

cat_cols = ["PULocationID", "DOLocationID"]
num_cols = [
    "trip_distance",
    "pickup_hour",
    "pickup_dow",
    "is_weekend",
    "passenger_count",
]
print(f"X_cols:{cat_cols + num_cols}, Y_col:'fare_amount'")
X = df[cat_cols + num_cols]
y = df["fare_amount"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"Train set: {X_train.shape[0]} rows")
print(f"Test set: {X_test.shape[0]} rows")

# 4. Model A: Ridge Regression (263x263 sparse one-hot zones + scaled numeric features)
ridge_model = Pipeline([
    (
        "prep",
        ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]),
    ),
    ("reg", Ridge(alpha=10.0)),
])

t0 = time.perf_counter()
ridge_model.fit(X_train, y_train)
ridge_train_s = time.perf_counter() - t0
ridge_preds = ridge_model.predict(X_test)

# 5. Model B: HistGradientBoostingRegressor (native categorical support up to 255+ bins)
X_train_hgb, X_test_hgb = X_train.copy(), X_test.copy()
for c in cat_cols:
  X_train_hgb[c] = X_train_hgb[c].astype("category")
  X_test_hgb[c] = X_test_hgb[c].astype("category")

# hgb_model = HistGradientBoostingRegressor(
#     categorical_features=cat_cols,
#     max_bins=255,
#     max_iter=250,
#     learning_rate=0.08,
#     max_leaf_nodes=63,
#     random_state=42,
# )
hgb_model = LGBMRegressor(
    n_estimators=250,
    learning_rate=0.08,
    num_leaves=63,
    random_state=42,
    n_jobs=-1,
)

t0 = time.perf_counter()
hgb_model.fit(X_train_hgb, y_train)
hgb_train_s = time.perf_counter() - t0
hgb_preds = hgb_model.predict(X_test_hgb)


# 6. Evaluation summary
def evaluate(name, y_true, y_pred, train_s):
  top1_cutoff = np.quantile(y_true, 0.99)
  mask = y_true >= top1_cutoff
  return {
        "Model": name,
        "Train Time (s)": round(train_s, 2),
        "MAE ($)": round(mean_absolute_error(y_true, y_pred), 2),
        "RMSE ($)": round(root_mean_squared_error(y_true, y_pred), 2),
        "R2": round(r2_score(y_true, y_pred), 4),
        "Top-1% MAE ($)": round(mean_absolute_error(y_true[mask], y_pred[mask]), 2),
    }



# Collect outputs in a dictionary keyed by model name
results_dict = {
    "Ridge": evaluate("Ridge Regression(Regularized Linear Model)", y_test, ridge_preds, ridge_train_s),
    # "HGB": evaluate("HistGradientBoostingRegressor(scikit-learn's native LightGBM implementation)", y_test, hgb_preds, hgb_train_s),
    "LightGBM" : evaluate("LGBMRegressor (lightgbm)", y_test, hgb_preds, hgb_train_s),
}

# Convert to a DataFrame and print as a formatted console table
results_table = pd.DataFrame.from_dict(results_dict, orient="index").set_index("Model")
# print("="*100)
# print(results_table.to_string())
# print("="*100)

# Generate Graphics Dashboard

# ==============================================================================
# BUILD METRICS DATAFRAME & COMPUTE 5-CRITERIA RUBRIC AUTOMATICALLY
# ==============================================================================
short_names = {
    "Ridge Regression(Regularized Linear Model)": "Ridge Regression",
    "LGBMRegressor (lightgbm)": "LGBMRegressor",
}
metrics_df = pd.DataFrame(results_dict.values())
metrics_df["Model"] = metrics_df["Model"].replace(short_names)

# Compute naive mean-baseline errors from y_test for normalized scoring
y_true_arr = np.asarray(y_test)
baseline_pred = np.full(len(y_true_arr), np.mean(y_true_arr))
baseline_mae = np.mean(np.abs(y_true_arr - baseline_pred))

top1_mask = y_true_arr >= np.quantile(y_true_arr, 0.99)
baseline_top1_mae = np.mean(
    np.abs(y_true_arr[top1_mask] - baseline_pred[top1_mask])
)

interpretability_map = {
    "Ridge Regression": 9,
    "LGBMRegressor": 7,
}


def compute_rubric(row):
  acc = int(np.clip(round((row["R2"] - 0.85) / 0.12 * 9 + 1), 1, 10))
  mae_red = 1 - (row["MAE ($)"] / baseline_mae)
  non_lin = int(np.clip(round((mae_red - 0.75) / 0.16 * 9 + 1), 1, 10))
  speed = int(np.clip(round(10 - 3 * (row["Train Time (s)"] / 15.0)), 1, 10))
  tail_red = 1 - (row["Top-1% MAE ($)"] / baseline_top1_mae)
  tail = int(np.clip(round((tail_red - 0.85) / 0.11 * 9 + 1), 1, 10))
  interp = interpretability_map.get(row["Model"], 7)
  return pd.Series([acc, non_lin, speed, tail, interp])


criteria_cols = [
    "Overall Accuracy",
    "Non-Linear & Flat-Rate",
    "Training Speed",
    "Tail & Outlier Control",
    "Interpretability",
]

metrics_df[criteria_cols] = metrics_df.apply(compute_rubric, axis=1)
metrics_df["Score"] = metrics_df[criteria_cols].sum(axis=1)

# Sort descending by Score (tie-broken by lower MAE) so winner is always row 0
metrics_df = metrics_df.sort_values(
    by=["Score", "MAE ($)"], ascending=[False, True]
).reset_index(drop=True)

print("\n" + "=" * 100)
print(
    metrics_df[[
        "Model",
        "Train Time (s)",
        "MAE ($)",
        "RMSE ($)",
        "R2",
        "Top-1% MAE ($)",
        "Score",
    ]]
    .set_index("Model")
    .to_string()
)
print("=" * 100 + "\n")

# ==============================================================================
# PREPARE DYNAMIC KPIS & DIAGNOSTIC SAMPLE
# ==============================================================================
winner = metrics_df.iloc[0]
runner_up = metrics_df.iloc[1]

mae_pct_drop = (1 - winner["MAE ($)"] / runner_up["MAE ($)"]) * 100
tail_pct_drop = (
    1 - winner["Top-1% MAE ($)"] / runner_up["Top-1% MAE ($)"]
) * 100
score_diff = int(winner["Score"] - runner_up["Score"])

# Sample 3,000 test points for clean scatter plotting
rng = np.random.default_rng(42)
idx = rng.choice(len(y_true_arr), size=min(3000, len(y_true_arr)), replace=False)

diag_df = pd.DataFrame({
    "Actual ($)": y_true_arr[idx],
    "Ridge Predicted ($)": np.asarray(ridge_preds)[idx],
    "LGBM Predicted ($)": np.asarray(hgb_preds)[idx],
})
diag_df["Ridge Residual ($)"] = (
    diag_df["Actual ($)"] - diag_df["Ridge Predicted ($)"]
)
diag_df["LGBM Residual ($)"] = (
    diag_df["Actual ($)"] - diag_df["LGBM Predicted ($)"]
)

# ==============================================================================
# RENDER & SAVE EXECUTIVE DASHBOARD (WINDOWS DPI-SAFE)
# ==============================================================================
plt.rcdefaults()
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

fig = plt.figure(figsize=(15, 9.5), dpi=100)
fig.patch.set_facecolor("white")

layout = [
    ["kpi1", "kpi2", "kpi3", "kpi4"],
    ["errors", "errors", "rubric", "rubric"],
    ["avp_lgb", "res_lgb", "avp_ridge", "res_ridge"],
]
# Independent GridSpec per row so wide middle spacing never squishes top KPI cards
gs_top = fig.add_gridspec(1, 4, top=0.90, bottom=0.78, wspace=0.18)
gs_mid = fig.add_gridspec(1, 2, top=0.68, bottom=0.43, wspace=0.50)
gs_bot = fig.add_gridspec(1, 2, top=0.33, bottom=0.07, wspace=0.30)

axes = {
    "kpi1": fig.add_subplot(gs_top[0, 0]),
    "kpi2": fig.add_subplot(gs_top[0, 1]),
    "kpi3": fig.add_subplot(gs_top[0, 2]),
    "kpi4": fig.add_subplot(gs_top[0, 3]),
    "errors": fig.add_subplot(gs_mid[0, 0]),
    "rubric": fig.add_subplot(gs_mid[0, 1]),
    "avp_lgb": fig.add_subplot(gs_bot[0, 0]),
    "avp_ridge": fig.add_subplot(gs_bot[0, 1]),
}


fig.suptitle(
    f"NYC TLC Fare Prediction Benchmark ({len(X_train) + len(X_test):,} Real"
    " Bookings)",
    fontsize=15,
    fontweight="bold",
    y=0.97,
)

# Top KPI Cards
kpis = [
    (
        "kpi1",
        "RECOMMENDED MODEL",
        f"{winner['Model']}",
        f"Score: {int(winner['Score'])}/50 (+{score_diff} pts)",
        "#E8F5E9",
        "#2CA02C",
    ),
    (
        "kpi2",
        "AVG FARE ERROR (MAE)",
        f"${winner['MAE ($)']:.2f}",
        f"-{mae_pct_drop:.1f}% vs. {runner_up['Model']}"
        f" (${runner_up['MAE ($)']:.2f})",
        "#F8F9FA",
        "#2CA02C",
    ),
    (
        "kpi3",
        "TOP-1% TAIL ERROR",
        f"${winner['Top-1% MAE ($)']:.2f}",
        f"-{tail_pct_drop:.1f}% vs. {runner_up['Model']}"
        f" (${runner_up['Top-1% MAE ($)']:.2f})",
        "#F8F9FA",
        "#2CA02C",
    ),
    (
        "kpi4",
        f"TRAIN TIME ({len(X_train):,} ROWS)",
        f"{winner['Train Time (s)']:.2f}s",
        f"vs. {runner_up['Train Time (s)']:.2f}s ({runner_up['Model']})",
        "#F8F9FA",
        "#333333",
    ),
]

for key, label, big_val, sub_val, bg_color, accent in kpis:
  ax = axes[key]
  ax.set_facecolor(bg_color)
  ax.set_xticks([])
  ax.set_yticks([])
  for spine in ax.spines.values():
    spine.set_edgecolor(accent if key == "kpi1" else "#DDDDDD")
    spine.set_linewidth(1.5 if key == "kpi1" else 0.8)
  ax.text(
      0.5,
      0.78,
      label,
      ha="center",
      va="center",
      fontsize=8.5,
      fontweight="bold",
      color="#555555",
  )
  ax.text(
      0.5,
      0.46,
      big_val,
      ha="center",
      va="center",
      fontsize=13.5,
      fontweight="bold",
      color=accent,
  )
  ax.text(
      0.5,
      0.18,
      sub_val,
      ha="center",
      va="center",
      fontsize=8,
      color="#444444",
  )

# Middle Left: Dollar Error Bar Chart
ax_err = axes["errors"]
err_metrics = ["MAE ($)", "RMSE ($)", "Top-1% MAE ($)"]
x = np.arange(len(err_metrics))
width = 0.35

ridge_vals = [runner_up[m] for m in err_metrics]
lgbm_vals = [winner[m] for m in err_metrics]

rects1 = ax_err.bar(
    x - width / 2,
    ridge_vals,
    width,
    label=runner_up["Model"],
    color="#4C78A8",
)
rects2 = ax_err.bar(
    x + width / 2, lgbm_vals, width, label=winner["Model"], color="#2CA02C"
)

ax_err.set_title(
    "Dollar Error Metrics (Lower is Better)", fontsize=11, fontweight="bold"
)
ax_err.set_ylabel("Error ($)", fontsize=9.5)
ax_err.set_xticks(x)
ax_err.set_xticklabels(err_metrics, fontsize=9)
ax_err.set_ylim(0, max(ridge_vals) * 1.25)
ax_err.grid(axis="y", linestyle=":", alpha=0.6)
ax_err.legend(frameon=False, fontsize=9)

for rects in [rects1, rects2]:
  for rect in rects:
    h = rect.get_height()
    ax_err.annotate(
        f"${h:.2f}",
        xy=(rect.get_x() + rect.get_width() / 2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
    )

# Middle Right: 5-Criteria Rubric Horizontal Bar Chart
ax_rub = axes["rubric"]
y_pos = np.arange(len(criteria_cols))
bar_h = 0.35

ridge_scores = [runner_up[c] for c in criteria_cols]
lgbm_scores = [winner[c] for c in criteria_cols]

ax_rub.barh(
    y_pos + bar_h / 2,
    ridge_scores,
    bar_h,
    label=f"{runner_up['Model']} ({int(runner_up['Score'])}/50)",
    color="#4C78A8",
)
ax_rub.barh(
    y_pos - bar_h / 2,
    lgbm_scores,
    bar_h,
    label=f"{winner['Model']} ({int(winner['Score'])}/50)",
    color="#2CA02C",
)

ax_rub.set_yticks(y_pos)
ax_rub.set_yticklabels(criteria_cols, fontsize=9)
ax_rub.invert_yaxis()
ax_rub.set_xlim(0, 11.8)
ax_rub.set_xlabel("Score (1–10 Scale)", fontsize=9.5)
ax_rub.set_title(
    "Preset 5-Criteria Rubric Evaluation", fontsize=11, fontweight="bold", pad=24
)
ax_rub.grid(axis="x", linestyle=":", alpha=0.6)
# ax_rub.legend(loc="lower right", frameon=False, fontsize=8.5)
ax_rub.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=2,
    frameon=False,
    fontsize=8.5,
)

for i, (rs, ls) in enumerate(zip(ridge_scores, lgbm_scores)):
  ax_rub.text(
      rs + 0.15,
      i + bar_h / 2,
      f"{int(rs)}",
      va="center",
      fontsize=8.5,
      color="#4C78A8",
      fontweight="bold",
  )
  ax_rub.text(
      ls + 0.15,
      i - bar_h / 2,
      f"{int(ls)}",
      va="center",
      fontsize=8.5,
      color="#2CA02C",
      fontweight="bold",
  )

# Bottom Row: Actual vs. Predicted & Residual Diagnostics (Color-coded by Error Tier)
diag_configs = [
    ("avp_lgb", "LGBMRegressor", "LGBM Predicted ($)", "LGBM Residual ($)", "#2CA02C"),
    ("avp_ridge", "Ridge Regression", "Ridge Predicted ($)", "Ridge Residual ($)", "#4C78A8"),
]

for avp_key, title_prefix, p_col, r_col, base_color in diag_configs:
    abs_err = np.abs(diag_df[r_col])
    inlier_mask = abs_err <= 3.0
    outlier_mask = abs_err > 3.0

    ax_a = axes[avp_key]
    ax_a.scatter(
        diag_df.loc[inlier_mask, "Actual ($)"],
        diag_df.loc[inlier_mask, p_col],
        alpha=0.30, s=11, color=base_color, edgecolors="none", label="Accurate (Error ≤ $3)"
    )
    ax_a.scatter(
        diag_df.loc[outlier_mask, "Actual ($)"],
        diag_df.loc[outlier_mask, p_col],
        alpha=0.55, s=13, color="#FF7F0E", edgecolors="none", label="Outlier Miss (Error > $3)"
    )
    ax_a.plot([0, 120], [0, 120], "r--", lw=1.3, label="Ideal Fit (y = x)")
    ax_a.set_xlim(0, 120)
    ax_a.set_ylim(0, 120)
    ax_a.set_title(f"{title_prefix}: Actual vs. Predicted Fare", fontsize=10.5, fontweight="bold")
    ax_a.set_xlabel("Actual Fare ($)", fontsize=9)
    ax_a.set_ylabel("Predicted Fare ($)", fontsize=9)
    ax_a.tick_params(labelsize=8.5)
    ax_a.legend(loc="upper left", frameon=False, fontsize=8, markerscale=1.4)
    ax_a.grid(True, linestyle=":", alpha=0.5)
plt.savefig("fare_benchmark_dashboard.png", dpi=300, bbox_inches="tight")
print("Saved crisp 300-DPI dashboard to fare_benchmark_dashboard.png")
plt.show()
