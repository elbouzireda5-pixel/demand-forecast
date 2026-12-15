
PRIMARY_COLOR = "#a5c7a9"       
BACKGROUND_COLOR = "#297567"   
SIDEBAR_COLOR = "#7cf293"       
TEXT_COLOR = "#1c2445"       
FOOTER_NAMES = "Realise par : EL HANNAT Wael - Elbouzi Reda - Mouzakki Abderahman - El Hazibi Mohammed Houssam - El Attab Yahya"

import numpy as np

# Fix compatibility old Streamlit + new NumPy
for _name, _val in [
    ("object", object), ("object_", object),
    ("bool", bool), ("bool_", bool),
    ("int", int), ("int_", int),
    ("float", float), ("float_", float),
    ("str", str), ("str_", str),
    ("long", int), ("unicode", str),
]:
    if not hasattr(np, _name):
        setattr(np, _name, _val)

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

def get_freq(index):
    if len(index) < 2:
        return "D"
    d = pd.Series(index).diff().dropna().median().total_seconds() / 86400
    if d <= 1.5:
        return "D"
    if d <= 8:
        return "W"
    if d <= 32:
        return "M"
    if d <= 95:
        return "Q"
    return "Y"

def future_index(series, horizon):
    freq = get_freq(series.index)
    try:
        return pd.date_range(series.index[-1], periods=horizon + 1, freq=freq)[1:]
    except Exception:
        return pd.date_range(series.index[-1], periods=horizon + 1, freq="D")[1:]

def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = (np.abs(y) + np.abs(p)) / 2.0
    denom = np.where(denom == 0, 1.0, denom)
    return float(np.mean(np.abs(y - p) / denom) * 100)

def evaluate(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "MAE": float(np.mean(np.abs(y - p))),
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "sMAPE (%)": smape(y, p),
    }

def demo_data(n=365):
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    t = np.arange(n)
    y = 100 + 0.08 * t + 15 * np.sin(2 * np.pi * t / 7) + 8 * np.sin(2 * np.pi * t / 30.4) + rng.normal(0, 4, n)
    return pd.DataFrame({"date": dates, "demande": np.maximum(y, 0)})

def m_naive(s, h):
    idx = future_index(s, h)
    return pd.Series([s.iloc[-1]] * h, index=idx), None, None

def m_seasonal_naive(s, h):
    idx = future_index(s, h)
    season = min(7, len(s))
    vals = [s.iloc[-season + (i % season)] for i in range(h)]
    return pd.Series(vals, index=idx), None, None

def m_ma(s, h):
    idx = future_index(s, h)
    w = min(7, len(s))
    return pd.Series([s.iloc[-w:].mean()] * h, index=idx), None, None

def m_holt(s, h):
    y = s.values.astype(float)
    alpha, beta = 0.4, 0.2
    level = y[0]
    trend = y[1] - y[0] if len(y) > 1 else 0.0
    fitted = []
    for v in y:
        prev = level
        level = alpha * v + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
        fitted.append(level + trend)
    idx = future_index(s, h)
    fc = [level + (i + 1) * trend for i in range(h)]
    resid_std = float(np.std(y - np.array(fitted))) if len(y) > 1 else 0.0
    ci = 1.96 * resid_std * np.sqrt(np.arange(1, h + 1))
    return pd.Series(fc, index=idx), pd.Series(np.array(fc) - ci, index=idx), pd.Series(np.array(fc) + ci, index=idx)

def m_linear(s, h):
    y = s.values.astype(float)
    x = np.arange(len(y))
    coef = np.polyfit(x, y, 1)
    idx = future_index(s, h)
    fc = np.polyval(coef, np.arange(len(y), len(y) + h))
    fitted = np.polyval(coef, x)
    resid_std = float(np.std(y - fitted))
    ci = 1.96 * resid_std * np.sqrt(np.arange(1, h + 1))
    return pd.Series(fc, index=idx), pd.Series(fc - ci, index=idx), pd.Series(fc + ci, index=idx)

MODELS = {
    "Naive": m_naive,
    "Seasonal Naive": m_seasonal_naive,
    "Moyenne mobile": m_ma,
    "Holt": m_holt,
    "Tendance lineaire": m_linear,
}

try:
    st.set_page_config(page_title="Prevision de la demande", layout="wide")
except Exception:
    pass

# ============================================================
# CUSTOM COLORS (CSS)
# ============================================================
st.markdown(f"""
<style>
    .stApp {{
        background-color: {BACKGROUND_COLOR};
        color: {TEXT_COLOR};
    }}
    section[data-testid="stSidebar"], [data-testid="stSidebar"] {{
        background-color: {SIDEBAR_COLOR};
    }}
    h1, h2, h3 {{
        color: {PRIMARY_COLOR} !important;
    }}
    .stButton > button, .stDownloadButton > button {{
        background-color: {PRIMARY_COLOR};
        color: white;
        border-radius: 8px;
    }}
    .footer-box {{
        margin-top: 40px;
        padding: 18px;
        text-align: center;
        background-color: {SIDEBAR_COLOR};
        border-top: 4px solid {PRIMARY_COLOR};
        border-radius: 8px;
        font-weight: bold;
        color: {TEXT_COLOR};
        font-size: 16px;
    }}
</style>
""", unsafe_allow_html=True)

st.title("Plateforme de prevision de la demande")

with st.sidebar:
    source = st.radio("Source", ["Demonstration", "Upload CSV"])
    df_raw = demo_data() if source == "Demonstration" else None
    if source == "Upload CSV":
        up = st.file_uploader("Fichier CSV", type=["csv"])
        if up is not None:
            df_raw = pd.read_csv(up)

    date_col = value_col = None
    if df_raw is not None:
        cols = list(df_raw.columns)
        date_col = st.selectbox("Colonne date", cols, index=cols.index("date") if "date" in cols else 0)
        value_col = st.selectbox("Colonne valeur", cols, index=cols.index("demande") if "demande" in cols else min(1, len(cols) - 1))

    test_ratio = st.slider("Part du jeu de test", 0.1, 0.5, 0.2, 0.05)
    horizon = st.number_input("Horizon de prevision", 1, 365, 30)
    selected = st.multiselect("Modeles", list(MODELS.keys()), default=["Seasonal Naive", "Holt"])

if df_raw is None:
    st.info("Choisis une source de donnees.")
    st.stop()

df = df_raw[[date_col, value_col]].copy()
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
df = df.dropna().sort_values(date_col).drop_duplicates(subset=[date_col])
series = df.set_index(date_col)[value_col].astype(float)

st.subheader("Historique")
fig, ax = plt.subplots(figsize=(12, 3))
ax.plot(series.index, series.values, color=PRIMARY_COLOR)
st.pyplot(fig)

if len(series) < 15:
    st.warning("Serie trop courte (min ~15 points).")
    st.stop()

n_test = max(1, int(len(series) * test_ratio))
train, test = series.iloc[:-n_test], series.iloc[-n_test:]

results = {}
for name in selected:
    try:
        fc, _, _ = MODELS[name](train, n_test)
        fc = fc.reindex(test.index).interpolate().bfill().ffill()
        results[name] = evaluate(test.values, fc.values)
    except Exception as e:
        results[name] = {"MAE": np.nan, "RMSE": np.nan, "sMAPE (%)": np.nan}
        st.warning(f"{name} : {e}")

if results:
    metrics = pd.DataFrame(results).T.reset_index()
    metrics.columns = ["Modele", "MAE", "RMSE", "sMAPE (%)"]
    metrics = metrics.sort_values("RMSE").round(2)

    st.subheader("Evaluation")
    st.dataframe(metrics)

    best = metrics.iloc[0]["Modele"]
    st.success(f"Meilleur modele : {best}")

    fc, lo, hi = MODELS[best](series, int(horizon))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(series.index, series.values, label="Historique", color=PRIMARY_COLOR)
    ax.plot(fc.index, fc.values, label=f"Prevision ({best})", color="#f97316")
    if lo is not None:
        ax.fill_between(fc.index, lo.values, hi.values, color="#f97316", alpha=0.2, label="IC 95%")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    out = pd.DataFrame({"date": fc.index, "prevision": fc.values})
    st.subheader("Resultats de prevision")
    st.dataframe(out)

    if hasattr(st, "download_button"):
        st.download_button(
            "Telecharger CSV",
            out.to_csv(index=False).encode("utf-8"),
            "prevision.csv",
            "text/csv",
        )

# ============================================================
# FOOTER WITH YOUR NAMES
# ============================================================
st.markdown(f'<div class="footer-box">{FOOTER_NAMES}</div>', unsafe_allow_html=True)