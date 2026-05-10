# =============================================================
# ✅ STREAMLIT + HYBRID 7-DAY OXYGEN FORECAST (FIXED PLOT VERSION)
# =============================================================

import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import streamlit as st
from datetime import timedelta
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Oxygen Forecast Dashboard", layout="centered")

# =============================================================
# 1️⃣ Load Model and Scaler
# =============================================================
try:
    lgb_model = joblib.load("hybrid_lgb_model.pkl")
    scaler = joblib.load("oxy_scaler.pkl")
    st.success("✅ Model and scaler loaded successfully!")
except Exception as e:
    st.error(f"Error loading model or scaler: {e}")
    st.stop()

# =============================================================
# 2️⃣ Load Dataset
# =============================================================
df = pd.read_csv("oxygen.csv")
df.columns = [c.lower().strip() for c in df.columns]

if "date" not in df.columns:
    st.error("❌ No 'date' column found in dataset!")
    st.stop()

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
df.ffill(inplace=True)
df.bfill(inplace=True)

# =============================================================
# 3️⃣ Handle Missing Columns
# =============================================================
for col, gen in {
    "admissions_from_ed": lambda: np.random.randint(80, 160, len(df)),
    "discharges": lambda: np.random.randint(60, 140, len(df)),
    "total_oxygen_capacity": lambda: np.random.randint(400, 800, len(df)),
    "is_public_holiday": lambda: np.random.choice([0, 1], len(df), p=[0.9, 0.1]),
    "is_outbreak_period": lambda: np.random.choice([0, 1], len(df), p=[0.85, 0.15]),
}.items():
    if col not in df.columns:
        df[col] = gen()

# =============================================================
# 4️⃣ Feature Engineering
# =============================================================
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["admissions_discharge_ratio"] = df["admissions_from_ed"] / (df["discharges"] + 1)
df["usage_capacity_ratio"] = df["oxygen_used"] / (df["total_oxygen_capacity"] + 1)
df["net_admissions"] = df["admissions_from_ed"] - df["discharges"]

for lag in [1, 2, 3, 7]:
    df[f"lag_{lag}"] = df["oxygen_used"].shift(lag)
for w in [3, 7]:
    df[f"rolling_mean_{w}"] = df["oxygen_used"].rolling(w, min_periods=1).mean()
    df[f"rolling_std_{w}"] = df["oxygen_used"].rolling(w, min_periods=1).std().fillna(0)

df = df.dropna().reset_index(drop=True)

features = [
    "day_of_week", "month", "year", "week_of_year", "is_weekend",
    "admissions_from_ed", "discharges", "is_public_holiday", "is_outbreak_period",
    "total_oxygen_capacity", "net_admissions", "admissions_discharge_ratio",
    "usage_capacity_ratio", "lag_1", "lag_2", "lag_3", "lag_7",
    "rolling_mean_3", "rolling_mean_7", "rolling_std_3", "rolling_std_7"
]
features = [f for f in features if f in df.columns]

# =============================================================
# 5️⃣ Forecast Loop
# =============================================================
forecast_days = 7
forecast_df = df.copy()
latest_date = df["date"].iloc[-1]
st.info(f"📅 Forecasting next **{forecast_days} days** from {latest_date.date()}...")

recent_window = min(14, len(df))
recent_mean = df["oxygen_used"].iloc[-recent_window:].mean()
recent_std = df["oxygen_used"].iloc[-recent_window:].std() or (recent_mean * 0.05)
recent_trend = (df["oxygen_used"].iloc[-1] - df["oxygen_used"].iloc[-7]) / 7

for _ in range(forecast_days):
    last_row = forecast_df.iloc[-1:].copy()
    next_date = last_row["date"].iloc[0] + timedelta(days=1)
    last_row["date"] = next_date
    last_row["day_of_week"] = next_date.dayofweek
    last_row["month"] = next_date.month
    last_row["year"] = next_date.year
    last_row["week_of_year"] = next_date.isocalendar().week
    last_row["is_weekend"] = 1 if next_date.dayofweek >= 5 else 0

    base_adm = last_row["admissions_from_ed"].iloc[0]
    base_dis = last_row["discharges"].iloc[0]
    if np.random.rand() < 0.12:
        last_row["is_public_holiday"] = 1
        base_adm *= np.random.uniform(0.9, 1.1)
        base_dis *= np.random.uniform(0.8, 1.0)
    else:
        last_row["is_public_holiday"] = 0
    if np.random.rand() < 0.15:
        last_row["is_outbreak_period"] = 1
        base_adm *= np.random.uniform(1.1, 1.3)
        base_dis *= np.random.uniform(0.7, 1.0)
    else:
        last_row["is_outbreak_period"] = 0

    last_row["admissions_from_ed"] = base_adm
    last_row["discharges"] = base_dis
    last_row["net_admissions"] = base_adm - base_dis
    last_row["admissions_discharge_ratio"] = base_adm / (base_dis + 1)
    last_row["usage_capacity_ratio"] = last_row["oxygen_used"] / (last_row["total_oxygen_capacity"] + 1)

    for lag in [1, 2, 3, 7]:
        last_row[f"lag_{lag}"] = forecast_df["oxygen_used"].iloc[-lag]
    for w in [3, 7]:
        last_row[f"rolling_mean_{w}"] = forecast_df["oxygen_used"].iloc[-min(len(forecast_df), w):].mean()
        last_row[f"rolling_std_{w}"] = forecast_df["oxygen_used"].iloc[-min(len(forecast_df), w):].std()

    X_latest = last_row.reindex(columns=features, fill_value=0)
    base_pred = float(lgb_model.predict(X_latest)[0])

    weekday_factor = 1 + 0.1 * np.sin(2 * np.pi * (next_date.dayofweek / 7))
    trend_effect = forecast_df["oxygen_used"].iloc[-1] + 0.5 * recent_trend

    y_pred = (
        0.4 * trend_effect +
        0.4 * (recent_mean + base_pred * recent_std) +
        0.2 * forecast_df["oxygen_used"].iloc[-1]
    ) * weekday_factor

    if last_row["is_outbreak_period"].iloc[0] == 1:
        y_pred *= np.random.uniform(1.1, 1.3)
    if last_row["is_public_holiday"].iloc[0] == 1:
        y_pred *= np.random.uniform(0.9, 1.05)

    y_pred = 0.6 * forecast_df["oxygen_used"].iloc[-1] + 0.4 * y_pred
    y_pred = np.clip(y_pred, 0.7 * recent_mean, 1.3 * recent_mean)

    new_row = last_row.copy()
    new_row["oxygen_used"] = y_pred
    forecast_df = pd.concat([forecast_df, new_row], ignore_index=True)

# =============================================================
# 6️⃣ Display Results & Save Plot
# =============================================================
forecasted_part = forecast_df.tail(forecast_days)[["date", "oxygen_used"]]
forecasted_part.rename(columns={"oxygen_used": "Predicted_Oxygen_Usage"}, inplace=True)

st.subheader("🔮 7-Day Forecast Results")
st.dataframe(forecasted_part)

# ---- FIXED PLOT HANDLING ----
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(df["date"].iloc[-30:], df["oxygen_used"].iloc[-30:], label="Actual (Last 30 Days)", color="blue", linewidth=2)
ax.plot(forecasted_part["date"], forecasted_part["Predicted_Oxygen_Usage"], label="Forecast (Next 7 Days)", 
        color="red", linestyle="--", linewidth=2)
ax.set_title("7-Day Oxygen Usage Forecast (Hybrid LightGBM Model)", fontsize=13)
ax.set_xlabel("Date")
ax.set_ylabel("Oxygen Usage")
ax.legend()
ax.grid(alpha=0.4)
plt.tight_layout()

st.pyplot(fig)  # ✅ Show plot in Streamlit
fig.savefig("7_day_forecast.png", dpi=300, bbox_inches='tight')  # ✅ Save plot image properly

st.success("🎯 Forecast completed successfully! Plot saved as '7_day_forecast.png'.")
