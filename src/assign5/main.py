import time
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
print("="*100)
print(results_table.to_string())
print("="*100)
