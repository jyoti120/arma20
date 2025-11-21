import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima

# -----------------------------
# Streamlit Page Setup
# -----------------------------
st.set_page_config(page_title="Dabur ARIMA Model", layout="wide")
st.title("ARIMA Forecasting App – Dabur India Ltd (DABUR.NS)")

st.sidebar.header("PROJECT SETTINGS")
project = st.sidebar.selectbox(
    "Select Project",
    ["Project 1 (2010–2018)", "Project 2 (2021–2025)"]
)

ticker = "DABUR.NS"

# -----------------------------
# Select Dates Based on Project
# -----------------------------
if project == "Project 1 (2010–2018)":
    start_date = "2010-01-01"
    end_date   = "2018-12-31"
    forecast_years = 12   # 12 months forecast
    forecast_title = "Forecast 2019"

else:
    start_date = "2021-01-01"
    end_date   = "2025-12-31"
    forecast_years = 12
    forecast_title = "Forecast 2026"

# -----------------------------
# DOWNLOAD DATA
# -----------------------------
st.subheader("Downloading Data…")
df = yf.download(ticker, start=start_date, end=end_date)

if df.empty:
    st.error("No data found. Check ticker or internet connection.")
    st.stop()

df = df["Close"].resample("M").last()
df = df.dropna()

st.write("Data Loaded:")
st.line_chart(df)

# -----------------------------
# GRAPH 1 — PRICE CHANGE
# -----------------------------
st.subheader("Graph 1 — Price Change (Monthly Close)")

fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=df.index, y=df.values, mode='lines', name="Price"))
fig1.update_layout(title="Monthly Closing Price", xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig1, use_container_width=True)

# -----------------------------
# ARIMA MODEL (auto)
# -----------------------------
st.subheader("Fitting ARIMA Model Automatically…")

arima_model = auto_arima(
    df,
    seasonal=False,
    trace=False,
    error_action="ignore",
    suppress_warnings=True
)

order = arima_model.order
st.success(f"Selected ARIMA Order: {order}")

# Fit final ARIMA
model = ARIMA(df, order=order)
model_fit = model.fit()

# Fitted values
fitted = model_fit.fittedvalues

# -----------------------------
# GRAPH 2 — FITTED VS ORIGINAL
# -----------------------------
st.subheader("Graph 2 — ARIMA Fitted vs Original")

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=df.index, y=df.values, mode='lines', name='Original'))
fig2.add_trace(go.Scatter(x=fitted.index, y=fitted.values, mode='lines', name='ARIMA Fitted'))
fig2.update_layout(title="Original Price vs ARIMA Fitted", xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# FORECAST
# -----------------------------
st.subheader("Graph 3 — Forecast")

future = model_fit.get_forecast(steps=forecast_years)
forecast = future.predicted_mean
conf_int = future.conf_int()

future_dates = pd.date_range(df.index[-1] + pd.offsets.MonthEnd(1),
                             periods=forecast_years, freq="M")

fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=df.index, y=df.values, mode="lines", name="Historical"))
fig3.add_trace(go.Scatter(x=future_dates, y=forecast.values, mode="lines+markers", name="Forecast"))

fig3.add_trace(go.Scatter(
    x=future_dates,
    y=conf_int.iloc[:, 0],
    mode='lines',
    line=dict(width=0),
    showlegend=False
))
fig3.add_trace(go.Scatter(
    x=future_dates,
    y=conf_int.iloc[:, 1],
    mode='lines',
    fill='tonexty',
    fillcolor='rgba(
