# =============================================================
# ✅ ICU BED OCCUPANCY LIGHTGBM TRAINING SCRIPT
# Generates synthetic data if CSV is insufficient
# =============================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import json
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# =============================================================
# 1️⃣ Load or Generate Dataset
# =============================================================
try:
    df = pd.read_csv("GovtHospital_ICU_Occupancy_200.csv")
    df.columns = [c.strip() for c in df.columns]
    if "Target_Occupancy" not in df.columns or len(df) < 30:
        raise ValueError("CSV lacks required columns or has insufficient rows")
    print(" Dataset loaded successfully!")
except Exception as e:
    print(f" CSV issue ({e}). Generating synthetic ICU data...")
    np.random.seed(42)
    dates = pd.date_range("2025-01-01", periods=200, freq="D")
    base = np.clip(50 + np.random.normal(0, 10, 200), 20, 120).astype(int)
    df = pd.DataFrame({
        "Date": dates,
        "Day_of_Week": [d.dayofweek for d in dates],
        "Is_Public_Holiday": np.random.choice([0, 1], 200, p=[0.9, 0.1]),
        "Is_Outbreak_Period": np.random.choice([0, 1], 200, p=[0.85, 0.15]),
        "Admissions_from_ED": np.random.poisson(15, 200),
        "Discharges": np.random.poisson(13, 200),
        "Prev_Day_Value": base,
        "Prev_2Day_Value": base,
        "Target_Occupancy": base,
    })

print(" Columns found:", list(df.columns))

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df.ffill(inplace=True)
df.bfill(inplace=True)

# =============================================================
# 2️⃣ Feature Engineering
# =============================================================
df["Day_of_Week"] = df["Date"].dt.dayofweek
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year
df["Week_of_Year"] = df["Date"].dt.isocalendar().week.astype(int)
df["Lag_1"] = df["Target_Occupancy"].shift(1)
df["Lag_2"] = df["Target_Occupancy"].shift(2)
df["Lag_7"] = df["Target_Occupancy"].shift(7)
df["Rolling_Mean_7"] = df["Target_Occupancy"].rolling(window=7, min_periods=1).mean()
df["Rolling_Std_7"] = df["Target_Occupancy"].rolling(window=7, min_periods=1).std().fillna(0)
df["Net_Admissions"] = df["Admissions_from_ED"] - df["Discharges"]
df = df.dropna().reset_index(drop=True)

# =============================================================
# 3️⃣ Feature Selection
# =============================================================
TARGET = "Target_Occupancy"

features = [
    "Day_of_Week", "Month", "Year", "Week_of_Year",
    "Admissions_from_ED", "Discharges", "Is_Public_Holiday",
    "Is_Outbreak_Period", "Net_Admissions",
    "Lag_1", "Lag_2", "Lag_7",
    "Rolling_Mean_7", "Rolling_Std_7"
]

X = df[features]
y = df[TARGET].values.reshape(-1, 1)

print(f" Using {len(features)} features: {features}")
print(f" Training samples: {len(df)}")

# =============================================================
# 4️⃣ Normalize Target
# =============================================================
scaler = MinMaxScaler()
y_scaled = scaler.fit_transform(y)

# =============================================================
# 5️⃣ Train LightGBM Model
# =============================================================
print("\n Training ICU Occupancy Model...")

train_data = lgb.Dataset(X, label=y_scaled.ravel())

params = {
    "objective": "regression",
    "metric": "mae",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1
}

lgb_model = lgb.train(params, train_data, num_boost_round=300)

# =============================================================
# 6️⃣ Evaluate & Save Metrics
# =============================================================
y_pred_scaled = lgb_model.predict(X)
y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1))

rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
mae_val = float(mean_absolute_error(y, y_pred))
mape = float(np.mean(np.abs((y.ravel() - y_pred.ravel()) / (y.ravel() + 1e-8))) * 100)

metrics = {"rmse": round(rmse, 2), "mae": round(mae_val, 2), "mape": round(mape, 2), "n_test": len(y)}

plt.figure(figsize=(12, 5))
plt.plot(df["Date"], y, label="Actual ICU Occupancy", color="blue")
plt.plot(df["Date"], y_pred, label="Predicted ICU Occupancy", color="red", linestyle="--")
plt.title("LightGBM Fit on ICU Bed Occupancy")
plt.xlabel("Date")
plt.ylabel("Occupied Beds")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("icu_lgb_training_fit.png", dpi=300)
plt.close()

# =============================================================
# 7️⃣ Save Model, Scaler, Features, Metrics
# =============================================================
lgb_model.save_model("icu_model.txt")
joblib.dump(scaler, "icu_scaler.pkl")
joblib.dump(features, "icu_features.pkl")
json.dump(metrics, open("icu_metrics.json", "w"), indent=2)

print("\n Model training complete and saved successfully!")
print(" Files saved:")
print("   - icu_model.txt  (LightGBM model)")
print("   - icu_scaler.pkl  (MinMaxScaler for target)")
print("   - icu_features.pkl")
print("   - icu_metrics.json")
print(" Plot saved as: icu_lgb_training_fit.png")