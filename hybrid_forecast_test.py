import pandas as pd
import numpy as np

df = pd.read_csv("da_sales_transactions.csv")
df["Date"] = pd.to_datetime(df["Date"])

weekly = (
    df.groupby(pd.Grouper(key="Date", freq="W"))["Transaction_ID"]
    .nunique()
    .asfreq("W-SUN", fill_value=0)
    .astype(float)
)

def forecast(history, window, horizon=12):
    history = list(history)
    predictions = []
    for _ in range(horizon):
        seasonal = history[-52]
        recent = np.mean(history[-window:])
        pred = seasonal
        predictions.append(pred)
        history.append(pred)
    return np.array(predictions)

def mape(actual, predicted):
    return np.mean(np.abs((actual - predicted) / actual)) * 100

# Use earlier rolling windows to select the hybrid settings.
folds = [(52, 64), (64, 76), (76, 88)]
results = []

for window in [4, 8, 12, 26, 52]:
    for weight in np.arange(0, 1.01, 0.1):
        fold_errors = []

        for start, end in folds:
            train = weekly.iloc[:start]
            actual = weekly.iloc[start:end].values

            seasonal_history = list(train)
            moving_history = list(train)
            seasonal_preds = []
            moving_preds = []

            for _ in range(12):
                s = seasonal_history[-52]
                ma = np.mean(moving_history[-window:])
                seasonal_preds.append(s)
                moving_preds.append(ma)
                seasonal_history.append(s)
                moving_history.append(ma)

            hybrid = (
                weight * np.array(seasonal_preds)
                + (1 - weight) * np.array(moving_preds)
            )
            fold_errors.append(mape(actual, hybrid))

        results.append({
            "Window": window,
            "Seasonal Weight": round(weight, 1),
            "CV MAPE (%)": np.mean(fold_errors)
        })

cv = pd.DataFrame(results).sort_values("CV MAPE (%)")
print("\nROLLING VALIDATION RESULTS — TOP 10")
print(cv.head(10).to_string(index=False))

best = cv.iloc[0]
window = int(best["Window"])
weight = float(best["Seasonal Weight"])

# Evaluate selected hybrid on the final 12 weeks.
train = weekly.iloc[:-12]
actual = weekly.iloc[-12:].values

seasonal_history = list(train)
moving_history = list(train)
seasonal_preds = []
moving_preds = []

for _ in range(12):
    s = seasonal_history[-52]
    ma = np.mean(moving_history[-window:])
    seasonal_preds.append(s)
    moving_preds.append(ma)
    seasonal_history.append(s)
    moving_history.append(ma)

hybrid = (
    weight * np.array(seasonal_preds)
    + (1 - weight) * np.array(moving_preds)
)

baseline = np.array(seasonal_preds)

print("\nSELECTED HYBRID MODEL")
print("Moving average window:", window)
print("Seasonal weight:", weight)
print("Rolling CV MAPE:", round(best["CV MAPE (%)"], 2), "%")
print("Final 12-week MAPE:", round(mape(actual, hybrid), 2), "%")
print("Original seasonal MAPE:", round(mape(actual, baseline), 2), "%")

print("\nACTUAL VS HYBRID FORECAST")
comparison = pd.DataFrame({
    "Date": weekly.index[-12:],
    "Actual": actual,
    "Hybrid Forecast": np.round(hybrid, 2),
    "Seasonal Forecast": baseline
})
print(comparison.to_string(index=False))

comparison.to_csv("hybrid_forecast_validation.csv", index=False)
cv.to_csv("hybrid_model_cv_results.csv", index=False)
print("\nSaved hybrid validation files.")
