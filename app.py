import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# ============================================================
# CONFIGURATION
# ============================================================
PRIMARY_COLOR = "#a5c7a9"
BACKGROUND_COLOR = "#297567"
SIDEBAR_COLOR = "#7cf293"
TEXT_COLOR = "#1c2445"
FOOTER_NAMES = (
    "Réalisé par : EL HANNAT Wael - Elbouzi Reda - Mouzakki "
    "Abderahman - El Hazibi Mohammed Houssam - El Attab Yahya"
)

st.set_page_config(page_title="Prévision de la demande", layout="wide")

# ============================================================
# DATA
# ============================================================
def demo_data(n=365):
    """Create a reproducible daily demand series for demonstration."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    t = np.arange(n)
    demand = (
        100
        + 0.08 * t
        + 15 * np.sin(2 * np.pi * t / 7)
        + 8 * np.sin(2 * np.pi * t / 30.4)
        + rng.normal(0, 4, n)
    )
    return pd.DataFrame({"date": dates, "demande": np.maximum(demand, 0)})


def infer_frequency(index):
    """Infer a practical frequency from the median interval between dates."""
    dates = pd.DatetimeIndex(index).sort_values()
    if len(dates) < 2:
        return "D"
    median_days = pd.Series(dates).diff().dropna().dt.total_seconds().median() / 86400
    if median_days <= 1.5:
        return "D"
    if median_days <= 8:
        return "W"
    if median_days <= 32:
        return "MS"
    if median_days <= 95:
        return "QS"
    if median_days <= 370:
        return "YS"
    return "D"


def seasonal_period(freq):
    """Common seasonal cycle for the inferred data frequency."""
    return {"D": 7, "W": 52, "MS": 12, "QS": 4, "YS": 1}.get(freq, 1)


def make_future_index(series, horizon):
    freq = infer_frequency(series.index)
    try:
        if freq == "D":
            return pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                                 periods=horizon, freq="D")
        if freq == "W":
            return pd.date_range(series.index[-1], periods=horizon + 1, freq="W")[1:]
        if freq == "MS":
            start = series.index[-1].to_period("M") + 1
            return pd.period_range(start, periods=horizon, freq="M").to_timestamp()
        if freq == "QS":
            start = series.index[-1].to_period("Q") + 1
            return pd.period_range(start, periods=horizon, freq="Q").to_timestamp()
        if freq == "YS":
            start = series.index[-1].to_period("Y") + 1
            return pd.period_range(start, periods=horizon, freq="Y").to_timestamp()
    except Exception:
        pass
    return pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                         periods=horizon, freq="D")


# ============================================================
# FORECASTING MODELS
# All models return forecast values as arrays. The same functions
# are used for testing and for the final forecast.
# ============================================================
def forecast_naive(values, horizon, period=7):
    return np.repeat(float(values[-1]), horizon)


def forecast_seasonal_naive(values, horizon, period=7):
    period = max(1, min(int(period), len(values)))
    last_season = np.asarray(values[-period:], dtype=float)
    return np.resize(last_season, horizon)


def forecast_moving_average(values, horizon, period=7):
    window = min(7, len(values))
    return np.repeat(float(np.mean(values[-window:])), horizon)


def forecast_holt(values, horizon, period=7):
    """Double exponential smoothing with one-step-ahead fitted values."""
    y = np.asarray(values, dtype=float)
    alpha, beta = 0.4, 0.2
    level = float(y[0])
    trend = float(y[1] - y[0]) if len(y) > 1 else 0.0
    for observation in y[1:]:
        previous_level = level
        level = alpha * observation + (1 - alpha) * (level + trend)
        trend = beta * (level - previous_level) + (1 - beta) * trend
    return np.array([level + step * trend for step in range(1, horizon + 1)])


def forecast_linear(values, horizon, period=7):
    y = np.asarray(values, dtype=float)
    x = np.arange(len(y))
    coefficients = np.polyfit(x, y, 1)
    future_x = np.arange(len(y), len(y) + horizon)
    return np.polyval(coefficients, future_x)


def forecast_random_forest(values, horizon, period=7):
    """Train a Random Forest on lag features, then forecast recursively."""
    y = np.asarray(values, dtype=float)
    if len(y) < 15:
        raise ValueError("Random Forest nécessite au moins 15 observations.")

    # Use short lags, and add a seasonal lag only when enough history exists.
    lags = [1, 2, 3]
    if period >= 4 and len(y) >= period + 10:
        lags.append(int(period))
    lags = sorted(set(lags))
    max_lag = max(lags)

    def make_features(history):
        features = [float(history[-lag]) for lag in lags]
        features.append(float(np.mean(history[-min(3, len(history)):])) )
        features.append(float(np.mean(history[-min(7, len(history)):])) )
        return features

    X, target = [], []
    for i in range(max_lag, len(y)):
        X.append(make_features(y[:i]))
        target.append(float(y[i]))

    if len(X) < 8:
        raise ValueError("Pas assez d'observations pour entraîner Random Forest.")

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(np.asarray(X), np.asarray(target))

    history = list(y.astype(float))
    predictions = []
    for _ in range(horizon):
        next_value = float(model.predict([make_features(history)])[0])
        predictions.append(next_value)
        history.append(next_value)
    return np.asarray(predictions)


MODELS = {
    "Naive": forecast_naive,
    "Seasonal Naive": forecast_seasonal_naive,
    "Moyenne mobile": forecast_moving_average,
    "Holt": forecast_holt,
    "Tendance linéaire": forecast_linear,
    "Random Forest (Machine Learning)": forecast_random_forest,
}


# ============================================================
# EVALUATION
# ============================================================
def smape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual) + np.abs(predicted)
    values = np.divide(
        2 * np.abs(actual - predicted),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
    return float(np.mean(values) * 100)


def evaluate(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    errors = actual - predicted
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "sMAPE (%)": smape(actual, predicted),
    }


def clean_uploaded_data(raw, date_column, value_column):
    data = raw[[date_column, value_column]].copy()
    initial_count = len(data)
    data[date_column] = pd.to_datetime(data[date_column], errors="coerce")
    data[value_column] = pd.to_numeric(data[value_column], errors="coerce")
    data = data.dropna(subset=[date_column, value_column]).sort_values(date_column)
    invalid_count = initial_count - len(data)
    duplicate_count = int(data.duplicated(subset=[date_column], keep="last").sum())
    data = data.drop_duplicates(subset=[date_column], keep="last")
    data = data.rename(columns={date_column: "date", value_column: "demande"})
    return data.set_index("date")["demande"].astype(float), invalid_count, duplicate_count


# ============================================================
# STYLE - keep the original green / teal identity
# ============================================================
st.markdown(
    f"""
    <style>
      .stApp {{ background-color: {BACKGROUND_COLOR}; color: white; }}
      section[data-testid="stSidebar"], [data-testid="stSidebar"] {{
        background-color: {SIDEBAR_COLOR};
      }}
      h1, h2, h3 {{ color: {PRIMARY_COLOR} !important; }}
      div[data-testid="stMetric"] {{
        background: rgba(255,255,255,0.10);
        border: 1px solid rgba(255,255,255,0.18);
        padding: 12px;
        border-radius: 10px;
      }}
      .stButton > button, .stDownloadButton > button {{
        background-color: {PRIMARY_COLOR};
        color: {TEXT_COLOR};
        border-radius: 8px;
        border: 0;
      }}
      .footer-box {{
        margin-top: 35px; padding: 16px; text-align: center;
        background-color: {SIDEBAR_COLOR};
        border-top: 4px solid {PRIMARY_COLOR};
        border-radius: 8px; font-weight: bold;
        color: {TEXT_COLOR}; font-size: 14px;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Plateforme de prévision de la demande")
st.caption("Mini-projet – Supply Chain Management")

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("Paramètres")
    source = st.radio("Source des données", ["Démonstration", "Upload CSV"])
    raw_data = demo_data() if source == "Démonstration" else None

    if source == "Upload CSV":
        uploaded_file = st.file_uploader("Choisir un fichier CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                raw_data = pd.read_csv(uploaded_file)
            except Exception as error:
                st.error(f"Impossible de lire le fichier CSV : {error}")

    date_column = value_column = None
    if raw_data is not None and not raw_data.empty:
        columns = list(raw_data.columns)
        date_default = columns.index("date") if "date" in columns else 0
        value_default = columns.index("demande") if "demande" in columns else min(1, len(columns) - 1)
        date_column = st.selectbox("Colonne date", columns, index=date_default)
        value_column = st.selectbox("Colonne valeur (demande)", columns, index=value_default)

    test_ratio = st.slider("Part du jeu de test", 0.1, 0.5, 0.2, 0.05)
    horizon = st.number_input("Horizon de prévision", min_value=1, max_value=365, value=30)
    selected_models = st.multiselect(
        "Modèles à comparer",
        list(MODELS.keys()),
        default=["Seasonal Naive", "Holt", "Random Forest (Machine Learning)"],
    )

if raw_data is None:
    st.info("Choisissez une source de données dans le menu à gauche.")
    st.stop()

if raw_data.empty or date_column is None or value_column is None:
    st.warning("Le fichier ne contient pas de données exploitables.")
    st.stop()

if date_column == value_column:
    st.error("Veuillez choisir deux colonnes différentes pour la date et la demande.")
    st.stop()

series, invalid_rows, duplicate_rows = clean_uploaded_data(raw_data, date_column, value_column)

if invalid_rows:
    st.warning(f"{invalid_rows} ligne(s) ignorée(s) : date ou valeur invalide/manquante.")
if duplicate_rows:
    st.info(f"{duplicate_rows} date(s) en double détectée(s) : seule la dernière valeur a été conservée.")
if len(series) and (series < 0).any():
    st.error("La demande contient des valeurs négatives. Vérifiez votre fichier : la demande doit être positive ou nulle.")
    st.stop()

if len(series) < 15:
    st.warning(f"Série trop courte : {len(series)} observation(s). Il faut au minimum 15 points.")
    st.stop()

# ============================================================
# HISTORICAL DATA AND KPIs
# ============================================================
st.subheader("1. Historique de la demande")
kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric("Nombre d'observations", f"{len(series):,}".replace(",", " "))
kpi2.metric("Demande moyenne", f"{series.mean():.2f}")
kpi3.metric("Fréquence détectée", infer_frequency(series.index))

fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(series.index, series.values, color=PRIMARY_COLOR, linewidth=1.8)
ax.set_ylabel("Demande")
ax.grid(alpha=0.25)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

if not selected_models:
    st.warning("Sélectionnez au moins un modèle dans le menu à gauche.")
    st.stop()

# ============================================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================
n_test = max(1, int(len(series) * test_ratio))
train = series.iloc[:-n_test]
test = series.iloc[-n_test:]
freq = infer_frequency(series.index)
period = seasonal_period(freq)

if len(train) < 2:
    st.warning("Pas assez de données pour entraîner les modèles.")
    st.stop()

st.subheader("2. Évaluation et comparaison des modèles")
st.caption(
    f"Découpage chronologique : {len(train)} observation(s) pour l'entraînement "
    f"et {len(test)} pour le test. Fréquence estimée : {freq}. "
    "Random Forest apprend à partir des valeurs passées (lags et moyennes mobiles)."
)

results = []
for model_name in selected_models:
    try:
        predictions = MODELS[model_name](train.values, len(test), period)
        if len(predictions) != len(test) or not np.isfinite(predictions).all():
            raise ValueError("Le modèle a produit des prévisions invalides.")
        scores = evaluate(test.values, predictions)
        results.append({"Modèle": model_name, **scores})
    except Exception as error:
        st.warning(f"{model_name} : évaluation impossible ({error}).")

if not results:
    st.error("Aucun modèle n'a pu être évalué.")
    st.stop()

metrics = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
st.dataframe(metrics.round(2), use_container_width=True, hide_index=True)

best_model = metrics.iloc[0]["Modèle"]
best_row = metrics.iloc[0]
st.success(f"Meilleur modèle selon le RMSE : {best_model}")

m1, m2, m3 = st.columns(3)
m1.metric("MAE du meilleur modèle", f"{best_row['MAE']:.2f}")
m2.metric("RMSE du meilleur modèle", f"{best_row['RMSE']:.2f}")
m3.metric("sMAPE", f"{best_row['sMAPE (%)']:.2f} %")

st.info(
    f"Interprétation : selon le test réalisé, **{best_model}** obtient le RMSE le plus faible. "
    "Cela signifie qu'il présente la meilleure performance parmi les modèles sélectionnés "
    "sur cette période de test."
)

# ============================================================
# FINAL FORECAST
# ============================================================
st.subheader("3. Prévision de la demande")
final_predictions = MODELS[best_model](series.values, int(horizon), period)
future_dates = make_future_index(series, int(horizon))
forecast = pd.Series(final_predictions, index=future_dates, name="Prévision")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(series.index, series.values, label="Historique", color=PRIMARY_COLOR, linewidth=1.8)
ax.plot(forecast.index, forecast.values, label=f"Prévision ({best_model})",
        color="#f97316", linewidth=2)
ax.axvline(series.index[-1], color="white", linestyle="--", alpha=0.7, label="Début des prévisions")
ax.set_ylabel("Demande")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

out = pd.DataFrame({"date": forecast.index, "prevision": forecast.values})
st.subheader("4. Résultats de prévision")
st.dataframe(out.round(2), use_container_width=True, hide_index=True)

csv_data = out.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "Télécharger les prévisions (CSV)",
    data=csv_data,
    file_name="prevision_demande.csv",
    mime="text/csv",
)

# ============================================================
# FOOTER
# ============================================================
st.markdown(f'<div class="footer-box">{FOOTER_NAMES}</div>', unsafe_allow_html=True)
