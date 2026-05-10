# =============================================================
# ✅ ICU BED OCCUPANCY FORECAST SCRIPT (Next 7 Days)
# Compatible with: GovtHospital_ICU_Occupancy_200.csv
# Model + Scaler: icu_model.txt, icu_scaler.pkl
# =============================================================

import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
from datetime import timedelta
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# =============================================================
# 🔹 Load Model and Scaler
# =============================================================
print("🔄 Loading trained ICU LightGBM model and scaler...")
lgb_model = lgb.Booster(model_file="icu_model.txt")
scaler = joblib.load("icu_scaler.pkl")

# =============================================================
# 🔹 Load Test Dataset
# =============================================================
print("📂 Loading latest ICU dataset for forecasting...")
test_df = pd.read_csv("GovtHospital_ICU_Occupancy_200.csv")
test_df["Date"] = pd.to_datetime(test_df["Date"])
test_df = test_df.sort_values("Date").reset_index(drop=True)
print(f"✅ Dataset loaded successfully: {test_df.shape}")

# Fill missing values if any
test_df.ffill(inplace=True)
test_df.bfill(inplace=True)

# =============================================================
# 🔹 Derived & Time Features
# =============================================================
test_df["Net_Admissions"] = test_df["Admissions_from_ED"] - test_df["Discharges"]
test_df["Day_of_Week"] = test_df["Date"].dt.dayofweek
test_df["Month"] = test_df["Date"].dt.month
test_df["Year"] = test_df["Date"].dt.year
test_df["Week_of_Year"] = test_df["Date"].dt.isocalendar().week.astype(int)

# Initialize rolling features
if "Prev_Day_Value" in test_df.columns:
    test_df["Lag_1"] = test_df["Prev_Day_Value"]
    test_df["Lag_2"] = test_df["Prev_2Day_Value"]
else:
    test_df["Lag_1"] = test_df["Target_Occupancy"].shift(1)
    test_df["Lag_2"] = test_df["Target_Occupancy"].shift(2)
test_df["Lag_7"] = test_df["Target_Occupancy"].shift(7, fill_value=test_df["Target_Occupancy"].iloc[0])
test_df["Rolling_Mean_7"] = test_df["Target_Occupancy"].rolling(window=7, min_periods=1).mean()
test_df["Rolling_Std_7"] = test_df["Target_Occupancy"].rolling(window=7, min_periods=1).std().fillna(0)

# =============================================================
# 🔹 Feature Set (same as training)
# =============================================================
features = [
    "Day_of_Week", "Month", "Year", "Week_of_Year",
    "Admissions_from_ED", "Discharges", "Is_Public_Holiday",
    "Is_Outbreak_Period", "Net_Admissions",
    "Lag_1", "Lag_2", "Lag_7",
    "Rolling_Mean_7", "Rolling_Std_7"
]

# =============================================================
# 🔹 Forecast for Next 7 Days
# =============================================================
last_known_date = test_df["Date"].iloc[-1]
last_known_occ = test_df["Target_Occupancy"].iloc[-1]
print(f"📆 Starting forecast from: {last_known_date.date()} | Last known occupancy: {last_known_occ}")

predictions = []
dates = []

# Initialize rolling window with last 7 occupancy values
recent_values = list(test_df["Target_Occupancy"].tail(7).values)
mean_admit = np.mean(test_df["Admissions_from_ED"])
mean_discharge = np.mean(test_df["Discharges"])

for i in range(7):
    next_date = last_known_date + timedelta(days=i + 1)

    new_row = {
        "Day_of_Week": next_date.dayofweek,
        "Month": next_date.month,
        "Year": next_date.year,
        "Week_of_Year": next_date.isocalendar().week,
        "Admissions_from_ED": mean_admit,
        "Discharges": mean_discharge,
        "Is_Public_Holiday": 1 if next_date.weekday() >= 5 else 0,
        "Is_Outbreak_Period": 0,
        "Net_Admissions": mean_admit - mean_discharge,
        "Lag_1": recent_values[-1],
        "Lag_2": recent_values[-2],
        "Lag_7": recent_values[0],
        "Rolling_Mean_7": np.mean(recent_values),
        "Rolling_Std_7": np.std(recent_values)
    }

    # Convert to DataFrame for model input
    new_input = pd.DataFrame([new_row])[features]

    # Predict (scale → inverse transform)
    scaled_pred = lgb_model.predict(new_input.values)
    predicted_value = scaler.inverse_transform(np.array(scaled_pred).reshape(-1, 1))[0][0]

    predictions.append(predicted_value)
    dates.append(next_date.strftime("%Y-%m-%d"))

    # Update rolling window
    recent_values.append(predicted_value)
    recent_values.pop(0)

# =============================================================
# 🔹 Save and Plot Results
# =============================================================
output_df = pd.DataFrame({"Date": dates, "Predicted_ICU_Occupancy": predictions})
output_df.to_csv("Predicted_ICU_Next7.csv", index=False)
print("💾 Predictions saved to 'Predicted_ICU_Next7.csv'")

# =============================================================
# 🔹 Plot Forecast
# =============================================================
plt.figure(figsize=(9, 5))
plt.plot(dates, predictions, marker='o', color='orange', label="Predicted ICU Occupancy (Next 7 Days)")
plt.title("7-Day ICU Bed Occupancy Forecast")
plt.xlabel("Date")
plt.ylabel("Predicted Occupied Beds")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig("icu_forecast_plot.png")
