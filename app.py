import streamlit as st
import pandas as pd
from prophet import Prophet
import plotly.express as px

# Load Data
@st.cache_data
def load_data():
    yearly = pd.read_csv("cleaned_accidents.csv")
    monthly = pd.read_csv("synthetic_monthly_accidents.csv")
    return yearly, monthly

yearly_data, monthly_data = load_data()

# Sidebar toggle
st.sidebar.title("Dashboard Options")
view = st.sidebar.radio("Select Analysis View", ["Yearly", "Monthly"])

# Helper: Forecast with Prophet
def forecast_with_prophet(df, date_col, value_col, periods, freq):
    data = df[[date_col, value_col]].rename(columns={date_col: "ds", value_col: "y"})
    model = Prophet()
    model.fit(data)
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)
    return forecast

# Main UI
if view == "Yearly":
    st.title("📊 Yearly Accident Analysis & Forecast")

    metrics = ["accidents", "fatalities", "injured"]
    for m in metrics:
        st.subheader(f"Yearly {m.capitalize()} Forecast")

        forecast = forecast_with_prophet(yearly_data, "year", m, periods=3, freq="Y")

        fig = px.line(forecast, x="ds", y="yhat", title=f"Forecasted {m.capitalize()}")
        fig.add_scatter(x=yearly_data["year"], y=yearly_data[m],
                        mode="markers+lines", name="Actual")
        st.plotly_chart(fig, use_container_width=True)

        # KPI Cards
        next_val = forecast.iloc[-3:][["ds", "yhat"]].head(1)
        st.metric(label=f"Predicted {m.capitalize()} in {next_val['ds'].dt.year.values[0]}",
                  value=int(next_val['yhat'].values[0]))

        # Forecast Table
        st.write("Forecast Results:")
        st.dataframe(forecast.tail(5)[["ds", "yhat", "yhat_lower", "yhat_upper"]])

        # Download Button
        csv = forecast.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Download {m.capitalize()} Forecast CSV",
            data=csv,
            file_name=f"{m}_yearly_forecast.csv",
            mime="text/csv",
        )

elif view == "Monthly":
    st.title("📊 Monthly Accident Analysis & Forecast")

    metrics = ["accidents", "fatalities", "injured"]
    for m in metrics:
        st.subheader(f"Monthly {m.capitalize()} Forecast")

        forecast = forecast_with_prophet(monthly_data, "date", m, periods=12, freq="M")

        fig = px.line(forecast, x="ds", y="yhat", title=f"Forecasted {m.capitalize()}")
        fig.add_scatter(x=monthly_data["date"], y=monthly_data[m],
                        mode="markers+lines", name="Actual")
        st.plotly_chart(fig, use_container_width=True)

        # KPI Cards
        next_val = forecast.iloc[-12:][["ds", "yhat"]].head(1)
        st.metric(label=f"Predicted {m.capitalize()} in {next_val['ds'].dt.strftime('%b %Y').values[0]}",
                  value=int(next_val['yhat'].values[0]))

        # Forecast Table
        st.write("Forecast Results:")
        st.dataframe(forecast.tail(5)[["ds", "yhat", "yhat_lower", "yhat_upper"]])

        # Download Button
        csv = forecast.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Download {m.capitalize()} Forecast CSV",
            data=csv,
            file_name=f"{m}_monthly_forecast.csv",
            mime="text/csv",
        )
