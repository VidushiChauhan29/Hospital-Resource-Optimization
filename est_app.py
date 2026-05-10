import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import lightgbm as lgb
import joblib
import json
import io
from datetime import timedelta
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Hospital Resource Dashboard", page_icon="🏥", layout="wide")

def load_css():
    st.markdown("""<style>
    html, body, #root, .stApp { background:#FFFFFF!important; color:#111827!important; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif!important }
    h1 { font-size:1.8rem!important; font-weight:700!important; color:#111827!important; margin-bottom:0.25rem!important }
    h2, h3 { font-size:1.3rem!important; font-weight:600!important; color:#111827!important }
    p, li, span, div, label { color:#111827!important }
    .st-bk, .st-bv, .st-bw, .st-c1, .st-c2, .st-c3, .st-c4 { color:#111827!important }
    .stTabs [data-baseweb="tab"] { font-weight:600!important; font-size:0.95rem!important; color:#111827!important; background:#FFFFFF!important }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color:#1E40AF!important; background:#DBEAFE!important; border-bottom:2px solid #1E40AF!important }
    div[data-testid="stExpander"] { background:#FFFFFF!important; border:1px solid #D1D5DB!important; border-radius:8px!important; margin-bottom:1rem!important }
    div[data-testid="stExpander"] > div[data-testid="stExpanderContent"] { background:#FFFFFF!important }
    div[data-testid="stExpander"] details summary { font-size:1.05rem!important; font-weight:600!important; color:#111827!important; background:#FFFFFF!important }
    div[data-testid="stExpander"] details { background:#FFFFFF!important }
    .stButton>button, .stButton>button[kind], button[data-testid="baseButton-secondary"], button[data-testid="baseButton-primary"] { background:#2563EB!important; color:#FFFFFF!important; border:none!important; border-radius:6px!important; padding:0.4rem 1.2rem!important; font-weight:600!important; font-size:0.9rem!important }
    .stButton>button:hover, .stButton>button[kind]:hover { background:#1D4ED8!important }
    .stDownloadButton>button { background:#2563EB!important; color:#FFFFFF!important; border:none!important; border-radius:6px!important; padding:0.4rem 1.2rem!important; font-weight:600!important; font-size:0.9rem!important }
    .stDownloadButton>button:hover { background:#1D4ED8!important }
    button[kind="secondary"], button[kind="secondary"][data-testid], .st-emotion-cache-1ldsgrv { background:#2563EB!important; color:#FFFFFF!important; border:none!important }
    button[kind="secondary"]:hover { background:#1D4ED8!important }
    div[data-testid="stMetric"] { background:#FFFFFF!important; border:1px solid #D1D5DB!important; border-radius:8px!important; padding:12px 14px!important }
    div[data-testid="stMetricValue"] { font-size:1.6rem!important; font-weight:700!important; color:#111827!important }
    div[data-testid="stMetricLabel"] { color:#111827!important; font-size:0.85rem!important; font-weight:600!important }
    .section-header { font-size:0.72rem!important; text-transform:uppercase!important; letter-spacing:0.04em!important; color:#111827!important; margin-top:1rem!important; margin-bottom:0.15rem!important; font-weight:700!important }
    .eval-card { background:#FFFFFF!important; border:1px solid #D1D5DB!important; border-radius:8px!important; padding:12px!important; text-align:center!important }
    .eval-val { font-size:1.5rem!important; font-weight:700!important; color:#111827!important }
    .eval-label { font-size:0.8rem!important; font-weight:600!important; color:#111827!important; margin-top:2px!important }
    .eval-sub { font-size:0.68rem!important; color:#4B5563!important; margin-top:1px!important; line-height:1.2!important }
    .alert-critical { background:#FEF2F2!important; border-left:4px solid #DC2626!important; border-radius:6px!important; padding:12px 16px!important; margin:10px 0!important; color:#991B1B!important; font-size:0.9rem!important }
    .alert-warning { background:#FFFBEB!important; border-left:4px solid #D97706!important; border-radius:6px!important; padding:12px 16px!important; margin:10px 0!important; color:#92400E!important; font-size:0.9rem!important }
    .alert-ok { background:#ECFDF5!important; border-left:4px solid #059669!important; border-radius:6px!important; padding:12px 16px!important; margin:10px 0!important; color:#065F46!important; font-size:0.9rem!important }
    section[data-testid="stSidebar"] { background:#F3F4F6!important }
    section[data-testid="stSidebar"] * { color:#111827!important }
    section[data-testid="stSidebar"] .stCaption { color:#111827!important; font-size:0.8rem!important }
    section[data-testid="stSidebar"] p { color:#111827!important }
    section[data-testid="stSidebar"] label { color:#111827!important; font-weight:600!important }
    .stCaption { color:#111827!important; font-size:0.8rem!important }
    .st-bx, .st-bz, .st-cv { background:#FFFFFF!important }
    div[role="alert"] { background:#FFFFFF!important; color:#111827!important; border:1px solid #D1D5DB!important }
    .stAlert { background:#FFFFFF!important; color:#111827!important }
    div[data-testid="stFileUploader"] { background:#FFFFFF!important; color:#111827!important }
    div[data-testid="stFileUploader"] section { background:#FFFFFF!important; color:#111827!important }
    .stInfo, .stSuccess, .stWarning, .stError { background:#FFFFFF!important; color:#111827!important }
    div[data-testid="stFileUploadDropzone"] { background:#F9FAFB!important; color:#111827!important; border:2px dashed #9CA3AF!important; border-radius:8px!important; padding:16px!important }
    div[data-testid="stFileUploadDropzone"] span { color:#111827!important; font-weight:500!important }
    div[data-testid="stFileUploadDropzone"] small { color:#111827!important }
    div[data-testid="stFileUploadDropzone"] button, div[data-testid="stFileUploader"] button, button[data-testid="stFileUploaderButton"] { background:#2563EB!important; color:#FFFFFF!important; border:none!important; border-radius:6px!important; padding:4px 16px!important; font-weight:600!important; font-size:0.85rem!important }
    div[data-testid="stFileUploadDropzone"] button:hover { background:#1D4ED8!important }
    .st-b8, .st-b9 { background:#FFFFFF!important }
    div[data-testid="stWidgetLabel"] { color:#111827!important; font-weight:600!important }
    .st-bo, .st-bp, .st-bq, .st-br, .row-widget { background:#FFFFFF!important }
    div[data-testid="stNumberInput"] button { background:#E5E7EB!important; color:#111827!important; border:1px solid #D1D5DB!important; font-size:1.1rem!important; font-weight:700!important }
    div[data-testid="stNumberInput"] button svg, div[data-testid="stNumberInput"] button path { fill:#111827!important; color:#111827!important; stroke:#111827!important }
    div[data-testid="stNumberInput"] button:hover { background:#D1D5DB!important }
    div[data-testid="stNumberInput"] input { background:#FFFFFF!important; color:#111827!important; border:1px solid #D1D5DB!important; font-size:1rem!important }
    div[data-baseweb="select"] { background:#FFFFFF!important; color:#111827!important }
    div[data-baseweb="select"] div { background:#FFFFFF!important; color:#111827!important }
    div[data-baseweb="base-input"] { background:#FFFFFF!important }
    div[data-baseweb="base-input"] input { color:#111827!important; background:#FFFFFF!important }
    div[data-testid="stSlider"] { padding-top:0.5rem!important; padding-bottom:0.5rem!important }
    div[data-testid="stSlider"] div[data-baseweb="slider"] { background:transparent!important }
    div[data-testid="stSlider"] div[role="slider"] { background:#2563EB!important; border:2px solid #FFFFFF!important }
    div[data-baseweb="tab-panel"] { background:#FFFFFF!important }
    div[data-baseweb="tab-panel"] p { color:#111827!important }
    div[data-testid="stSpinner"] { background:#FFFFFF!important; color:#111827!important }
    div[data-testid="stStatusWidget"] { background:#FFFFFF!important; color:#111827!important }
    header, header[data-testid="stHeader"] { display:none!important }
    #MainMenu { display:none!important }
    footer { display:none!important }
    button { font-size:0.9rem!important }
    @media(max-width:640px){ div[data-testid="stMetric"]{padding:8px!important} div[data-testid="stMetricValue"]{font-size:1.2rem!important} }
    </style>""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    M = {}
    for key, mfile, sfile, ffile, mfile2 in [
        ("bed","lgb_model.txt","scaler.pkl","bed_features.pkl","bed_metrics.json"),
        ("icu","icu_model.txt","icu_scaler.pkl","icu_features.pkl","icu_metrics.json"),
    ]:
        try:
            M[f"{key}_model"]   = lgb.Booster(model_file=mfile)
            M[f"{key}_scaler"]  = joblib.load(sfile)
            M[f"{key}_features"]= joblib.load(ffile)
            M[f"{key}_metrics"] = json.load(open(mfile2))
            M[f"{key}_ok"] = True
        except Exception as e:
            M[f"{key}_ok"] = False; M[f"{key}_err"] = str(e)
    try:
        M["oxy_model"]   = joblib.load("hybrid_lgb_model.pkl")
        M["oxy_scaler"]  = joblib.load("oxy_scaler.pkl")
        M["oxy_features"]= joblib.load("oxy_features.pkl")
        M["oxy_metrics"] = json.load(open("oxy_metrics.json"))
        M["oxy_ok"] = True
    except Exception as e:
        M["oxy_ok"] = False; M["oxy_err"] = str(e)
    return M

def engineer_bed(df, target_col):
    df = df.copy()
    dc = next((c for c in df.columns if c.lower()=="date"), df.columns[0])
    df[dc] = pd.to_datetime(df[dc])
    df = df.sort_values(dc).reset_index(drop=True)
    df.ffill(inplace=True); df.bfill(inplace=True)
    df["Month"] = df[dc].dt.month
    df["Year"]  = df[dc].dt.year
    df["Week_of_Year"] = df[dc].dt.isocalendar().week.astype(int)
    if "Day_of_Week" not in df.columns:
        df["Day_of_Week"] = df[dc].dt.dayofweek
    df["Lag_1"] = df[target_col].shift(1)
    df["Lag_2"] = df[target_col].shift(2)
    df["Lag_7"] = df[target_col].shift(7)
    df["Rolling_Mean_7"] = df[target_col].rolling(7, min_periods=1).mean()
    df["Rolling_Std_7"]  = df[target_col].rolling(7, min_periods=1).std().fillna(0)
    for col in ["Admissions_from_ED","Discharges","Is_Public_Holiday","Is_Outbreak_Period"]:
        if col not in df.columns: df[col] = 0
    df["Net_Admissions"] = df["Admissions_from_ED"] - df["Discharges"]
    df = df.dropna().reset_index(drop=True)
    return df, dc

def engineer_oxy(df):
    df = df.copy(); df.columns = [c.lower().strip() for c in df.columns]
    dc = next((c for c in df.columns if "date" in c), df.columns[0])
    df[dc] = pd.to_datetime(df[dc])
    df = df.sort_values(dc).reset_index(drop=True)
    df.ffill(inplace=True); df.bfill(inplace=True)
    target = "oxygen_used"
    if target not in df.columns:
        for alt in ["oxygen_used","o2_used","oxygen used"]:
            if alt in df.columns: df[target] = df[alt]; break
    df["day_of_week"] = df[dc].dt.dayofweek
    df["month"] = df[dc].dt.month
    df["year"]  = df[dc].dt.year
    df["week_of_year"] = df[dc].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    for col in ["admissions_from_ed","discharges","total_oxygen_capacity","is_public_holiday","is_outbreak_period"]:
        if col not in df.columns: df[col] = 0
    df["net_admissions"] = df["admissions_from_ed"] - df["discharges"]
    df["admissions_discharge_ratio"] = df["admissions_from_ed"] / (df["discharges"] + 1)
    df["usage_capacity_ratio"] = df[target] / (df["total_oxygen_capacity"] + 1)
    for lag in [1,2,3,7]:
        df[f"lag_{lag}"] = df[target].shift(lag)
    for w in [3,7]:
        df[f"rolling_mean_{w}"] = df[target].rolling(w, min_periods=1).mean()
        df[f"rolling_std_{w}"]  = df[target].rolling(w, min_periods=1).std().fillna(0)
    df = df.dropna().reset_index(drop=True)
    return df, dc

def forecast_bed(df, dc, tc, model, scaler, features, days):
    recent = list(df[tc].tail(max(7, days)).values)
    ma = df["Admissions_from_ED"].mean() if "Admissions_from_ED" in df.columns else 30
    md = df["Discharges"].mean()          if "Discharges"         in df.columns else 28
    ld = pd.to_datetime(df[dc].iloc[-1])
    std = df[tc].tail(14).std()
    preds, lo, hi, dates = [], [], [], []
    for i in range(days):
        nd = ld + timedelta(days=i+1)
        row = {"Day_of_Week":nd.dayofweek,"Month":nd.month,"Year":nd.year,
               "Week_of_Year":nd.isocalendar().week,"Admissions_from_ED":ma,"Discharges":md,
               "Is_Public_Holiday":1 if nd.weekday()>=5 else 0,"Is_Outbreak_Period":0,
               "Net_Admissions":ma-md,"Lag_1":recent[-1],
               "Lag_2":recent[-2] if len(recent)>=2 else recent[-1],
               "Lag_7":recent[-7] if len(recent)>=7 else recent[0],
               "Rolling_Mean_7":np.mean(recent[-7:]),"Rolling_Std_7":np.std(recent[-7:])}
        inp = pd.DataFrame([row])[features]
        p = float(scaler.inverse_transform(model.predict(inp.values).reshape(-1,1))[0][0])
        p = max(0, p)
        preds.append(p); lo.append(max(0,p-std)); hi.append(p+std); dates.append(nd)
        recent.append(p)
        if len(recent) > 14: recent.pop(0)
    return pd.DataFrame({"Date":dates,"Predicted":preds,"Lower":lo,"Upper":hi})

def forecast_oxy(df, dc, model, scaler, features, days):
    fdf = df.copy(); target = "oxygen_used"
    ld  = pd.to_datetime(df[dc].iloc[-1])
    std = df[target].tail(14).std()
    preds, lo, hi, dates = [], [], [], []
    for i in range(days):
        lr   = fdf.iloc[-1:].copy()
        nd   = ld + timedelta(days=i+1)
        lr[dc] = nd; lr["day_of_week"] = nd.dayofweek
        lr["month"] = nd.month; lr["year"] = nd.year
        lr["week_of_year"] = nd.isocalendar().week
        lr["is_weekend"] = 1 if nd.dayofweek>=5 else 0
        for lag in [1,2,3,7]:
            if len(fdf)>=lag: lr[f"lag_{lag}"] = float(fdf[target].iloc[-lag])
        for w in [3,7]:
            win = fdf[target].iloc[-w:].values
            lr[f"rolling_mean_{w}"] = float(np.mean(win))
            lr[f"rolling_std_{w}"]  = float(np.std(win))
        X = lr.reindex(columns=features, fill_value=0)
        p = float(scaler.inverse_transform(model.predict(X).reshape(-1, 1))[0][0])
        p = max(0, p)
        preds.append(p); lo.append(max(0,p-std)); hi.append(p+std); dates.append(nd)
        nr = lr.copy(); nr[target] = p
        fdf = pd.concat([fdf, nr], ignore_index=True)
    return pd.DataFrame({"Date":dates,"Predicted":preds,"Lower":lo,"Upper":hi})

def stat_fallback(df, dc, tc, days):
    vals = df[tc].values.astype(float)
    ld   = pd.to_datetime(df[dc].iloc[-1])
    m    = np.mean(vals[-14:]); s = np.std(vals[-14:])
    return pd.DataFrame({
        "Date":[ld+timedelta(days=i+1) for i in range(days)],
        "Predicted":np.full(days,m),"Lower":np.full(days,m-s),"Upper":np.full(days,m+s)
    })

def show_metrics(metrics, label, unit="units"):
    with st.expander(f"📊 Model Evaluation Metrics — {label}", expanded=False):
        st.markdown(f"<p style='color:#6B7280;font-size:0.82rem;margin-bottom:0.8rem'>How well the model predicts {unit}. Lower error = better fit. All metrics are computed on a held-out 20% test set.</p>", unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        with c1:
            st.markdown(f"<div class='eval-card'><div class='eval-val'>{metrics['rmse']:.2f}</div><div class='eval-label'>RMSE</div><div class='eval-sub'>Root Mean Sq. Error — penalizes large errors heavily</div></div>", unsafe_allow_html=True)
        with c2:
            st.markdown(f"<div class='eval-card'><div class='eval-val'>{metrics['mae']:.2f}</div><div class='eval-label'>MAE</div><div class='eval-sub'>Mean Absolute Error — avg prediction error in {unit}</div></div>", unsafe_allow_html=True)
        with c3:
            st.markdown(f"<div class='eval-card'><div class='eval-val'>{metrics['mape']:.2f}%</div><div class='eval-label'>MAPE</div><div class='eval-sub'>Mean Absolute % Error — avg % deviation from actual</div></div>", unsafe_allow_html=True)
        with c4:
            n = metrics.get("n_test","—")
            st.markdown(f"<div class='eval-card'><div class='eval-val'>{n}</div><div class='eval-label'>Test Samples</div><div class='eval-sub'>Data points in hold-out 20% test set</div></div>", unsafe_allow_html=True)

def bed_alert(fc, capacity):
    mx = fc["Predicted"].max()
    md = fc.loc[fc["Predicted"].idxmax(),"Date"].strftime("%b %d")
    if capacity and mx >= 0.9*capacity:
        pct = mx/capacity*100
        st.markdown(f'<div class="alert-critical">🚨 <strong>CRITICAL ALERT</strong> — Predicted occupancy reaches <strong>{mx:.0f} beds ({pct:.0f}% of capacity)</strong> on {md}. Consider patient transfers or admissions freeze.</div>',unsafe_allow_html=True)
    elif capacity and mx >= 0.75*capacity:
        pct = mx/capacity*100
        st.markdown(f'<div class="alert-warning">⚠️ <strong>WARNING</strong> — Peak forecast is <strong>{mx:.0f} beds ({pct:.0f}% of capacity)</strong> on {md}. Monitor and prepare contingency plans.</div>',unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-ok">✅ <strong>NORMAL</strong> — Peak occupancy forecast: <strong>{mx:.0f} beds</strong> on {md}. Resources appear adequate.</div>',unsafe_allow_html=True)

def oxy_alert(fc, capacity):
    mx = fc["Predicted"].max()
    mx_date = fc.loc[fc["Predicted"].idxmax(),"Date"].strftime("%b %d")
    pct_used = mx/capacity*100
    if pct_used >= 80:
        st.markdown(f'<div class="alert-critical">🚨 <strong>CRITICAL ALERT</strong> — Oxygen demand on {mx_date} forecast at <strong>{mx:,.0f} L ({pct_used:.0f}% of capacity)</strong>. Immediate resupply required.</div>',unsafe_allow_html=True)
    elif pct_used >= 60:
        st.markdown(f'<div class="alert-warning">⚠️ <strong>WARNING</strong> — Peak oxygen demand: <strong>{mx:,.0f} L ({pct_used:.0f}% of capacity)</strong> on {mx_date}. Schedule resupply within 48h.</div>',unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-ok">✅ <strong>NORMAL</strong> — Peak oxygen usage forecast: <strong>{mx:,.0f} L ({pct_used:.0f}% of capacity)</strong>. Supply appears sufficient.</div>',unsafe_allow_html=True)

def plot_ci(hist_df, fc, dc, tc, title, ylabel, capacity=None):
    hd = pd.to_datetime(hist_df[dc]).iloc[-30:]
    hv = hist_df[tc].iloc[-30:].astype(float)
    fig = go.Figure()
    # CI band
    fig.add_trace(go.Scatter(
        x=list(fc["Date"].dt.strftime("%Y-%m-%d")) + list(fc["Date"].dt.strftime("%Y-%m-%d")[::-1]),
        y=list(fc["Upper"]) + list(fc["Lower"][::-1]),
        fill="toself", fillcolor="rgba(239,68,68,0.12)",
        line=dict(color="rgba(0,0,0,0)"), name="Confidence Band", hoverinfo="skip"
    ))
    # Historical
    fig.add_trace(go.Scatter(
        x=hd.dt.strftime("%Y-%m-%d"), y=hv,
        mode="lines+markers", name="Historical",
        line=dict(color="#3B82F6", width=2), marker=dict(size=5)
    ))
    # Forecast
    fig.add_trace(go.Scatter(
        x=fc["Date"].dt.strftime("%Y-%m-%d"), y=fc["Predicted"].round(1),
        mode="lines+markers", name="LightGBM Forecast",
        line=dict(color="#EF4444", dash="dash", width=2.5),
        marker=dict(size=7, symbol="diamond"),
        hovertemplate="<b>%{x}</b><br>Predicted: %{y:.1f}<extra></extra>"
    ))
    if capacity:
        fig.add_hline(y=capacity*0.9, line_dash="dot", line_color="#DC2626",
                      annotation_text="⚠️ 90% Capacity", annotation_position="top right")
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis_title="Date", yaxis_title=ylabel, template="plotly_white", height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified"
    )
    return fig

def dl_btn(df, fname):
    st.download_button("⬇️ Download Forecast CSV",
        df.to_csv(index=False).encode("utf-8"), fname, "text/csv")

def syn_bed():
    np.random.seed(42)
    dates = pd.date_range("2025-01-01", periods=180, freq="D")
    base  = np.clip(80 + np.random.normal(0,8,180), 50, 120)
    return pd.DataFrame({"Date":dates,"Day_of_Week":[d.dayofweek for d in dates],
        "Is_Public_Holiday":0,"Is_Outbreak_Period":0,
        "Admissions_from_ED":np.random.poisson(35,180),
        "Discharges":np.random.poisson(33,180),
        "Prev_Day_Value":base,"Prev_2Day_Value":base,"Target":base.astype(int)})

def syn_oxy():
    np.random.seed(44)
    dates = pd.date_range("2025-01-01", periods=50, freq="D")
    base  = np.clip(15000 + np.random.normal(0,2000,50), 8000, 25000)
    return pd.DataFrame({"Date":dates,"Total_Oxygen_Capacity":50000,
        "Oxygen_Used":base.astype(int),
        "Admissions_from_ED":np.random.poisson(45,50),
        "Discharges":np.random.poisson(42,50),
        "Is_Public_Holiday":0,"Is_Outbreak_Period":0,
        "Prev_Day_Usage":base,"Prev_2Day_Usage":base,
        "Target_Oxygen_Usage":base.astype(int)})

# ─── APP ───────────────────────────────────────────────────────────────────────
load_css()
M = load_models()

st.title("🏥 Hospital Resource Management Dashboard")
st.markdown("<p style='color:#4B5563;font-size:0.88rem;margin-top:-0.3rem'>AI-powered 7–30 day forecasts for ICU beds, general ward beds, and oxygen supply using LightGBM · Upload your own CSV or use synthetic demo data to get started.</p>", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Settings")
    st.caption("Configure forecast parameters and resource limits for the hospital dashboard.")

    forecast_days = st.slider("📅 Forecast Horizon", 7, 30, 7,
        help="Number of days ahead to generate forecasts. Longer horizons have wider confidence bands.")

    st.markdown("<div class='section-header'>Resource Capacity Limits</div>", unsafe_allow_html=True)
    st.caption("Set the maximum available capacity for each resource. These determine alert thresholds.")

    icu_cap = st.number_input("🛏️ ICU Bed Capacity", 50, 500, 200, 10,
        help="Maximum number of ICU beds available. Alert triggers at 90% occupancy.")
    bed_cap = st.number_input("🏨 General Bed Capacity", 50, 1000, 150, 10,
        help="Maximum number of general ward beds available. Alert triggers at 90% occupancy.")
    oxy_cap = st.number_input("💨 Oxygen Capacity (L)", 10000, 200000, 50000, 5000,
        help="Maximum oxygen supply capacity in litres. Alert triggers at 80% usage.")

    st.markdown("---")
    st.caption("🔴 Alert thresholds: ≥90% bed/ICU occupancy · ≥80% oxygen usage")

tab_icu, tab_bed, tab_oxy = st.tabs(["🛏️ ICU Bed Forecast", "🏨 General Bed Forecast", "💨 Oxygen Supply Forecast"])

# ── ICU ──────────────────────────────────────────────────────────────────────
with tab_icu:
    st.header("ICU Bed Occupancy Forecast")
    if M.get("icu_ok"): show_metrics(M["icu_metrics"], "ICU LightGBM", "ICU beds")

    with st.expander("Generate ICU Forecast", icon="🔮", expanded=True):
        icu_file = st.file_uploader("Upload ICU CSV  (Date, Target, Admissions_from_ED, Discharges)", type="csv", key="icu")
        if icu_file:
            raw = pd.read_csv(icu_file); raw.columns=[c.strip() for c in raw.columns]
            st.success(f"Loaded {len(raw):,} rows from {icu_file.name}")
        else:
            st.info("No file uploaded — using synthetic demo data"); raw = syn_bed()

        if st.button("Generate ICU Forecast", key="icu_btn"):
            with st.spinner("Running LightGBM model…"):
                tc = next((c for c in raw.columns if c.lower() in ["target","target_occupancy","icu_beds","occupancy"]),
                          raw.select_dtypes(include="number").columns[-1])
                df, dc = engineer_bed(raw, tc)
                if M.get("icu_ok"):
                    fc = forecast_bed(df, dc, tc, M["icu_model"], M["icu_scaler"], M["icu_features"], forecast_days)
                    ml = "LightGBM"
                else:
                    st.warning(f"ICU model unavailable ({M.get('icu_err','')}). Using statistical baseline.")
                    fc = stat_fallback(df, dc, tc, forecast_days); ml = "Baseline"

            bed_alert(fc, icu_cap)

            st.markdown("<div class='section-header'>Forecast Summary</div>", unsafe_allow_html=True)
            cur = float(df[tc].iloc[-1])
            delta = fc['Predicted'].mean()-cur
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("🏥 Current Occupancy", f"{cur:.0f} beds",
                      help="Latest recorded ICU bed occupancy count")
            c2.metric(f"📊 {forecast_days}-Day Avg Forecast", f"{fc['Predicted'].mean():.0f} beds",
                      help=f"Average predicted ICU bed occupancy over the next {forecast_days} days")
            c3.metric("🔺 Peak Forecast", f"{fc['Predicted'].max():.0f} beds",
                      help="Highest predicted ICU bed occupancy during the forecast period")
            c4.metric("📈 Net Change vs Now", f"{delta:+.0f} beds", delta_color="inverse",
                      help="Difference between the forecast average and current occupancy. Negative means declining trend.")

            st.plotly_chart(
                plot_ci(df, fc, dc, tc, f"ICU Occupancy — {forecast_days}-Day {ml} Forecast", "ICU Beds", icu_cap),
                use_container_width=True
            )
            st.caption("The shaded band shows the confidence interval (±1 standard deviation). The dashed red line is the LightGBM predicted values.")
            disp = fc.copy()
            disp["Date"] = disp["Date"].dt.strftime("%Y-%m-%d")
            disp = disp.rename(columns={"Predicted":"Predicted Beds","Lower":"Lower Bound","Upper":"Upper Bound"}).round(1)
            st.subheader("📋 Daily Forecast Breakdown")
            st.dataframe(disp, use_container_width=True, hide_index=True)
            dl_btn(disp, f"icu_forecast_{forecast_days}d.csv")

# ── GENERAL BED ──────────────────────────────────────────────────────────────
with tab_bed:
    st.header("General Bed Occupancy Forecast")
    if M.get("bed_ok"): show_metrics(M["bed_metrics"], "General Bed LightGBM", "general beds")

    with st.expander("Generate Bed Forecast", icon="🔮", expanded=True):
        bed_file = st.file_uploader("Upload Bed CSV  (Date, Target, Admissions_from_ED, Discharges)", type="csv", key="bed")
        if bed_file:
            raw = pd.read_csv(bed_file); raw.columns=[c.strip() for c in raw.columns]
            st.success(f"Loaded {len(raw):,} rows from {bed_file.name}")
        else:
            st.info("No file uploaded — using synthetic demo data"); raw = syn_bed()

        if st.button("Generate Bed Forecast", key="bed_btn"):
            with st.spinner("Running LightGBM model…"):
                tc = next((c for c in raw.columns if c.lower() in ["target","bed_occupancy","occupancy","beds"]),
                          raw.select_dtypes(include="number").columns[-1])
                df, dc = engineer_bed(raw, tc)
                if M.get("bed_ok"):
                    fc = forecast_bed(df, dc, tc, M["bed_model"], M["bed_scaler"], M["bed_features"], forecast_days)
                    ml = "LightGBM"
                else:
                    st.warning(f"Bed model unavailable ({M.get('bed_err','')}). Using statistical baseline.")
                    fc = stat_fallback(df, dc, tc, forecast_days); ml = "Baseline"

            bed_alert(fc, bed_cap)
            st.markdown("<div class='section-header'>Forecast Summary</div>", unsafe_allow_html=True)
            cur = float(df[tc].iloc[-1])
            delta = fc['Predicted'].mean()-cur
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("🏥 Current Occupancy", f"{cur:.0f} beds",
                      help="Latest recorded general bed occupancy count")
            c2.metric(f"📊 {forecast_days}-Day Avg Forecast", f"{fc['Predicted'].mean():.0f} beds",
                      help=f"Average predicted general bed occupancy over the next {forecast_days} days")
            c3.metric("🔺 Peak Forecast", f"{fc['Predicted'].max():.0f} beds",
                      help="Highest predicted general bed occupancy during the forecast period")
            c4.metric("📈 Net Change vs Now", f"{delta:+.0f} beds", delta_color="inverse",
                      help="Difference between the forecast average and current occupancy. Negative means declining trend.")

            st.plotly_chart(
                plot_ci(df, fc, dc, tc, f"General Bed Occupancy — {forecast_days}-Day {ml} Forecast", "Beds Occupied", bed_cap),
                use_container_width=True
            )
            st.caption("The shaded band shows the confidence interval (±1 standard deviation). The dashed red line is the LightGBM predicted values.")
            disp = fc.copy()
            disp["Date"] = disp["Date"].dt.strftime("%Y-%m-%d")
            disp = disp.rename(columns={"Predicted":"Predicted Beds","Lower":"Lower Bound","Upper":"Upper Bound"}).round(1)
            st.subheader("📋 Daily Forecast Breakdown")
            st.dataframe(disp, use_container_width=True, hide_index=True)
            dl_btn(disp, f"bed_forecast_{forecast_days}d.csv")

# ── OXYGEN ────────────────────────────────────────────────────────────────────
with tab_oxy:
    st.header("Oxygen Supply Forecast")
    if M.get("oxy_ok"): show_metrics(M["oxy_metrics"], "Oxygen LightGBM", "litres")

    with st.expander("Generate Oxygen Forecast", icon="🔮", expanded=True):
        oxy_file = st.file_uploader("Upload Oxygen CSV  (Date, Oxygen_Used, Total_Oxygen_Capacity)", type="csv", key="oxy")
        if oxy_file:
            raw = pd.read_csv(oxy_file)
            st.success(f"Loaded {len(raw):,} rows from {oxy_file.name}")
        else:
            st.info("No file uploaded — using synthetic demo data"); raw = syn_oxy()

        if st.button("Generate Oxygen Forecast", key="oxy_btn"):
            with st.spinner("Running LightGBM model…"):
                df, dc = engineer_oxy(raw)
                tc  = "oxygen_used"
                cap_col = next((c for c in df.columns if "capacity" in c), None)
                cap = float(df[cap_col].iloc[0]) if cap_col and df[cap_col].max()>0 else oxy_cap
                if M.get("oxy_ok"):
                    fc = forecast_oxy(df, dc, M["oxy_model"], M["oxy_scaler"], M["oxy_features"], forecast_days)
                    ml = "LightGBM"
                else:
                    st.warning(f"Oxygen model unavailable ({M.get('oxy_err','')}). Using statistical baseline.")
                    fc = stat_fallback(df, dc, tc, forecast_days); ml = "Baseline"

            oxy_alert(fc, int(cap))
            st.markdown("<div class='section-header'>Forecast Summary</div>", unsafe_allow_html=True)
            cur = float(df[tc].iloc[-1])
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("💨 Current Usage", f"{cur:,.0f} L",
                      help="Latest recorded oxygen usage in litres")
            c2.metric(f"📊 {forecast_days}-Day Avg Forecast", f"{fc['Predicted'].mean():,.0f} L",
                      help=f"Average predicted oxygen usage over the next {forecast_days} days")
            c3.metric("🔺 Peak Forecast", f"{fc['Predicted'].max():,.0f} L",
                      help="Highest predicted oxygen usage during the forecast period")
            c4.metric("🏭 Total Capacity", f"{cap:,.0f} L",
                      help="Maximum oxygen supply capacity. Usage above 80% triggers a warning.")

            st.plotly_chart(
                plot_ci(df, fc, dc, tc, f"Oxygen Usage — {forecast_days}-Day {ml} Forecast", "Oxygen Used (L)", cap),
                use_container_width=True
            )
            st.caption("The shaded band shows the confidence interval (±1 standard deviation). The dashed red line is the LightGBM predicted values.")
            disp = fc.copy()
            disp["Date"] = disp["Date"].dt.strftime("%Y-%m-%d")
            disp = disp.rename(columns={"Predicted":"Predicted (L)","Lower":"Lower Bound","Upper":"Upper Bound"})
            disp[["Predicted (L)","Lower Bound","Upper Bound"]] = disp[["Predicted (L)","Lower Bound","Upper Bound"]].round(0).astype(int)
            st.subheader("📋 Daily Forecast Breakdown")
            st.dataframe(disp, use_container_width=True, hide_index=True)
            dl_btn(disp, f"oxygen_forecast_{forecast_days}d.csv")
