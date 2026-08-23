import streamlit as st
import pandas as pd
import numpy as np
import os
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt



st.set_page_config(page_title="Grocery Demand Forecast", layout="wide")

# ---------------- Sidebar ----------------
st.sidebar.title("Deamnd Forecast System")

# Load dataset
data = pd.read_csv("grocery_demand_dataset_10_items.csv")
data["date"] = pd.to_datetime(data["date"])

# Detect available models automatically
models = [f for f in os.listdir("models") if f.startswith("gru")]

items = [m.split("_")[1].split(".")[0] for m in models]

selected_item = st.sidebar.selectbox("Select Item", items)

st.sidebar.markdown("---")
st.sidebar.write("Deep Learning Models")
st.sidebar.write("GRU & LSTM")

# ---------------- Title ----------------
st.title("Grocery Demand Forecast Dashboard")

# ---------------- Tabs ----------------
tab1, tab2, tab3 = st.tabs(["Forecast", "Sales Analysis", "Model Comparison"])

# =========================================================
# TAB 1 - FORECAST
# =========================================================
with tab1:

    st.subheader("Demand Forecast")

    input_method = st.checkbox("Upload CSV instead of manual input")

    sales = []

    if input_method:

        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded_file:

            df = pd.read_csv(uploaded_file)

            if "sales" not in df.columns:
                st.error("CSV must contain 'sales' column")
            else:
                sales = df["sales"].values

    else:

        st.write("Enter Last 30 Days Sales")

        cols = st.columns(5)

        for i in range(30):
            with cols[i % 5]:
                val = st.number_input(f"Day {i+1}", min_value=0, step=1)
                sales.append(val)

    import numpy as np
from sklearn.preprocessing import MinMaxScaler

# -------- PREDICTION --------
if st.button("Predict Demand"):

    if len(sales) != 30:
        st.error("Please provide exactly 30 values")

    else:

        scaler = MinMaxScaler()

        data_scaled = scaler.fit_transform(np.array(sales).reshape(-1,1))

        temp_input = data_scaled.flatten().tolist()

        model = load_model(f"models/gru_{selected_item}.keras")

        # -------- NEXT DAY --------
        x_input = np.array(temp_input[-30:]).reshape(1,30,1)
        next_day = model.predict(x_input)

        next_day_value = scaler.inverse_transform(next_day)[0][0]

        st.success(f"Next Day Prediction: {next_day_value:.2f} units")

        # -------- NEXT 7 DAYS --------
        future = []

        for i in range(7):

            x_input = np.array(temp_input[-30:])
            x_input = x_input.reshape(1,30,1)

            pred = model.predict(x_input)

            temp_input.append(pred[0][0])

            future.append(pred[0][0])

        future_values = scaler.inverse_transform(np.array(future).reshape(-1,1))

        # -------- DISPLAY --------
        st.subheader("Next 7 Days Forecast")

        for i, val in enumerate(future_values.flatten(), start=1):
            st.write(f"Day {30+i}: {val:.2f} units")

        # -------- GRAPH --------
        full_series = list(sales) + list(future_values.flatten())
        
        days = list(range(1,31)) + list(range(31,38))

        chart_df = pd.DataFrame({
            "Day": days,
            "Sales/Forecast": full_series
        })

        st.line_chart(chart_df.set_index("Day"))

# =========================================================
# TAB 2 - SALES ANALYSIS
# =========================================================
with tab2:

    st.subheader("Sales Trend Over Time")

    df_item = data[data["item"] == selected_item].sort_values("date")

    fig, ax = plt.subplots()

    ax.plot(df_item["date"], df_item["sales"], color="blue")

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")

    st.pyplot(fig)

    st.subheader("Total Sales by Item")

    item_sales = data.groupby("item")["sales"].sum()

    fig2, ax2 = plt.subplots()

    item_sales.plot(kind="bar", ax=ax2)

    st.pyplot(fig2)

# =========================================================
# TAB 3 - MODEL COMPARISON
# =========================================================
with tab3:

    st.subheader("LSTM vs GRU Model Accuracy")

    mae = pd.read_csv("mae_comparison.csv")

    fig3, ax3 = plt.subplots()

    mae.set_index("Item")[["LSTM_MAE","GRU_MAE"]].plot(kind="bar", ax=ax3)

    st.pyplot(fig3)

    st.write("Lower MAE indicates better prediction accuracy.")