# =============================================================
# ✅ TRAIN IMPROVED LIGHTGBM MODEL FOR OXYGEN FORECASTING
# =============================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import json
import warnings
warnings.filterwarnings("ignore")

# =============================================================
# 1️⃣ Load and Preprocess Data
# =============================================================
df = pd.read_csv("oxygen.csv")
df.columns = [c.lower().strip() for c in df.columns]
print(" Data shape:", df.shape)
print(" Columns:", list(df.columns))

date_col = next((c for c in df.columns if c == "date"), None)
if date_col is None:
    raise ValueError("No 'Date' column found in dataset.")

df["date"] = pd.to_datetime(df[date_col])
df = df.sort_values("date").reset_index(drop=True)
df.ffill(inplace=True)
df.bfill(inplace=True)

# =============================================================
# 2️⃣ Feature Engineering
# =============================================================
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

for col in ["admissions_from_ed", "discharges", "total_oxygen_capacity", "is_public_holiday", "is_outbreak_period"]:
    if col not in df.columns:
        df[col] = 0

df["admissions_discharge_ratio"] = df["admissions_from_ed"] / (df["discharges"] + 1)
df["usage_capacity_ratio"] = df["oxygen_used"] / (df["total_oxygen_capacity"] + 1)
df["net_admissions"] = df["admissions_from_ed"] - df["discharges"]

for lag in [1, 2, 3, 7]:
    df[f"lag_{lag}"] = df["oxygen_used"].shift(lag)

for w in [3, 7]:
    df[f"rolling_mean_{w}"] = df["oxygen_used"].rolling(window=w, min_periods=1).mean()
    df[f"rolling_std_{w}"] = df["oxygen_used"].rolling(window=w, min_periods=1).std().fillna(0)

df = df.dropna().reset_index(drop=True)

# =============================================================
# 3️⃣ Feature Selection
# =============================================================
features = [
    "day_of_week", "month", "year", "week_of_year", "is_weekend",
    "admissions_from_ed", "discharges", "is_public_holiday",
    "is_outbreak_period", "total_oxygen_capacity", "net_admissions",
    "admissions_discharge_ratio", "usage_capacity_ratio",
    "lag_1", "lag_2", "lag_3", "lag_7",
    "rolling_mean_3", "rolling_mean_7", "rolling_std_3", "rolling_std_7"
]
features = [f for f in features if f in df.columns]

X = df[features]
y = df[["oxygen_used"]]

print(f" Using {len(features)} features")
print(f" Training samples: {len(df)}")

# =============================================================
# 4️⃣ Scale Target
# =============================================================
scaler = MinMaxScaler()
y_scaled = scaler.fit_transform(y)

# =============================================================
# 5️⃣ Split Train/Validation
# =============================================================
X_train, X_val, y_train, y_val = train_test_split(X, y_scaled, test_size=0.2, shuffle=False)
print(f"Train size: {X_train.shape}, Validation size: {X_val.shape}")

# =============================================================
# 6️⃣ LightGBM Model
# =============================================================
base_params = {
    "objective": "regression",
    "metric": "mae",
    "boosting_type": "gbdt",
    "random_state": 42,
    "verbosity": -1,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.9,
}

final_model = lgb.LGBMRegressor(**base_params)
final_model.fit(
    X_train, y_train.ravel(),
    eval_set=[(X_val, y_val.ravel())],
    eval_metric="mae",
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
)

# =============================================================
# 7️⃣ Evaluate
# =============================================================
y_pred_scaled = final_model.predict(X_val)
y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1))
y_true = scaler.inverse_transform(y_val)

rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
mae_val = float(mean_absolute_error(y_true, y_pred))
mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100)

print(f"\n Validation RMSE: {rmse:.3f}")
print(f" Validation MAE: {mae_val:.3f}")
print(f" MAPE: {mape:.2f}%")

metrics = {"rmse": round(rmse, 2), "mae": round(mae_val, 2), "mape": round(mape, 2), "n_test": len(y_true)}

# =============================================================
# 8️⃣ Save Model + Scaler + Features + Metrics
# =============================================================
joblib.dump(final_model, "hybrid_lgb_model.pkl")
joblib.dump(scaler, "oxy_scaler.pkl")
joblib.dump(features, "oxy_features.pkl")
json.dump(metrics, open("oxy_metrics.json", "w"), indent=2)

print("\n Files saved:")
print("   - hybrid_lgb_model.pkl")
print("   - oxy_scaler.pkl")
print("   - oxy_features.pkl")
print("   - oxy_metrics.json")
print(" Training complete!")