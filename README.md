# Traffic Congestion Prediction for Smart Mobility

A deep learning system for hourly traffic volume forecasting using LSTM, BiLSTM, and classical ML models on real-world data.

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 4.16 | 5.93 | **0.9430** |
| BiLSTM | 6.49 | 9.39 | **0.8568** |
| Random Forest | 9.01 | 12.61 | 0.7420 |
| XGBoost | 10.10 | 13.97 | 0.6831 |
| LSTM | 12.79 | 16.90 | 0.5365 |

## Dataset
- 48,120 hourly traffic records across 4 junctions (Nov 2015 – Jun 2017)
- Features: DateTime, Junction ID, Vehicle Count

## Methodology
- 24-hour sequence window → predict next hour vehicle count
- Lag features: Lag_1, Lag_2, Lag_24, Lag_168
- Rolling averages: 3h, 24h
- MinMaxScaler normalization, 70/15/15 train/val/test split
- Early Stopping + ReduceLROnPlateau callbacks

## Tech Stack
Python, TensorFlow/Keras, Scikit-learn, XGBoost, Pandas, NumPy, Matplotlib
