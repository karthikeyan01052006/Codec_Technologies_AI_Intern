import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Page Configuration
st.set_page_config(page_title="AI Stock Predictor", layout="wide")
st.title("📈 AI Stock Price Prediction Engine")
st.write("Enter any stock ticker symbol to analyze historical data and train a live LSTM prediction model.")

# Sidebar Controls
st.sidebar.header("User Settings")
ticker_input = st.sidebar.text_input("Stock Ticker Symbol", value="NVDA").upper()
epochs_input = st.sidebar.slider("Training Epochs", min_value=5, max_value=30, value=15)

if st.sidebar.button("Predict Stock Price"):
    st.write(f"### Fetching historical data for **{ticker_input}**...")
    
    # 1. Download Data
    df = yf.download(ticker_input, start="2019-01-01", end="2024-01-01")
    
    if df.empty:
        st.error(f"Could not find stock data for '{ticker_input}'. Please check the ticker symbol.")
    else:
        st.success(f"Successfully loaded data for {ticker_input}!")
        
        # Display Raw Data Summary
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Recent Historical Data")
            st.dataframe(df.tail(5))
            
        with col2:
            st.subheader("Price History Overview")
            fig_hist, ax_hist = plt.subplots(figsize=(6, 3))
            ax_hist.plot(df['Close'], color='green')
            ax_hist.set_ylabel("Price ($)")
            st.pyplot(fig_hist)
            
        # 2. Preprocess & Scale Data
        data = df[['Close']].values
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        X, y = [], []
        for i in range(60, len(scaled_data)):
            X.append(scaled_data[i-60:i, 0])
            y.append(scaled_data[i, 0])

        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))

        train_size = int(len(X) * 0.8)
        X_train, y_train = X[:train_size], y[:train_size]
        X_test, y_test = X[train_size:], y[train_size:]

        # 3. Train Model
        st.write("### Training LSTM Neural Network...")
        progress_bar = st.progress(0)
        
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
            Dropout(0.2),
            LSTM(units=50, return_sequences=False),
            Dropout(0.2),
            Dense(units=25),
            Dense(units=1)
        ])
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        # Train model
        model.fit(X_train, y_train, epochs=epochs_input, batch_size=32, verbose=0)
        progress_bar.progress(100)
        st.success("Model Training Completed!")

        # 4. Predict & Plot
        predictions = model.predict(X_test)
        predictions_actual = scaler.inverse_transform(predictions)
        y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

        st.subheader("AI Prediction vs Actual Stock Price")
        fig_pred, ax_pred = plt.subplots(figsize=(10, 4))
        ax_pred.plot(y_test_actual, color='blue', label='Actual Stock Price')
        ax_pred.plot(predictions_actual, color='red', label='AI Predicted Price')
        ax_pred.set_xlabel('Days')
        ax_pred.set_ylabel('Stock Price ($)')
        ax_pred.legend()
        st.pyplot(fig_pred)
