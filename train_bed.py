# =============================================================
# ✅ UPDATED LIGHTGBM TRAINING SCRIPT (for Bed_Occupancy_Cleaned.csv)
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
# 1️⃣ Load Dataset
# =============================================================
df = pd.read_csv("Bed_Occupancy_Cleaned.csv")
print(" Dataset loaded successfully!")
print(" Columns found:", list(df.columns))

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df.ffill(inplace=True)
df.bfill(inplace=True)

# =============================================================
# 2️⃣ Feature Engineering
# =============================================================
df["Lag_1"] = df["Target"].shift(1)
df["Lag_2"] = df["Target"].shift(2)
df["Lag_7"] = df["Target"].shift(7)
df["Rolling_Mean_7"] = df["Target"].rolling(window=7, min_periods=1).mean()
df["Rolling_Std_7"] = df["Target"].rolling(window=7, min_periods=1).std().fillna(0)
df["Net_Admissions"] = df["Admissions_from_ED"] - df["Discharges"]
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year
df["Week_of_Year"] = df["Date"].dt.isocalendar().week.astype(int)
df = df.dropna().reset_index(drop=True)

# =============================================================
# 3️⃣ Feature Selection
# =============================================================
target_col = "Target"

features = [
    "Day_of_Week", "Month", "Year", "Week_of_Year",
    "Admissions_from_ED", "Discharges", "Is_Public_Holiday",
    "Is_Outbreak_Period", "Net_Admissions",
    "Lag_1", "Lag_2", "Lag_7",
    "Rolling_Mean_7", "Rolling_Std_7"
]

X = df[features]
y = df[target_col].values.reshape(-1, 1)

print(f" Using {len(features)} features: {features}")

# =============================================================
# 4️⃣ Normalize target
# =============================================================
scaler = MinMaxScaler()
y_scaled = scaler.fit_transform(y)

# =============================================================
# 5️⃣ Train LightGBM Model
# =============================================================
print("\n Training LightGBM model...")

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
plt.plot(df["Date"], y, label="Actual", color="blue")
plt.plot(df["Date"], y_pred, label="Predicted", color="red", linestyle="--")
plt.title("LightGBM Fit on Hospital Bed Occupancy")
plt.xlabel("Date")
plt.ylabel("Beds Occupied")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("lgb_training_fit.png", dpi=300)
plt.close()

# =============================================================
# 7️⃣ Save Model, Scaler, Features, Metrics
# =============================================================
lgb_model.save_model("lgb_model.txt")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(features, "bed_features.pkl")
json.dump(metrics, open("bed_metrics.json", "w"), indent=2)

print("\n Model training complete and saved successfully!")
print(" Files saved:")
print("   - lgb_model.txt  (LightGBM model)")
print("   - scaler.pkl     (MinMaxScaler for target)")
print("   - bed_features.pkl")
print("   - bed_metrics.json")
print(" Plot saved as: lgb_training_fit.png")
