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

train = weekly.iloc[:-12]
test = weekly.iloc[-12:]

def mape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return np.mean(np.abs((actual - predicted) / actual)) * 100

results = []

# Last observed week
results.append(("Naive - previous week", [train.iloc[-1]] * len(test)))

# Seasonal-naive alternatives
for lag in [4, 8, 13, 26, 52]:
    predictions = []
    history = list(train)
    for _ in range(len(test)):
        predictions.append(history[-lag])
        history.append(predictions[-1])
    results.append((f"Seasonal naive - lag {lag}", predictions))

# Moving averages
for window in [4, 8, 12, 26, 52]:
    predictions = []
    history = list(train)
    for _ in range(len(test)):
        pred = np.mean(history[-window:])
        predictions.append(pred)
        history.append(pred)
    results.append((f"Moving average - {window} weeks", predictions))

# Exponential smoothing with different smoothing factors
for alpha in np.arange(0.1, 1.0, 0.1):
    predictions = []
    level = train.iloc[0]
    for value in train.iloc[1:]:
        level = alpha * value + (1 - alpha) * level

    for _ in range(len(test)):
        predictions.append(level)
        # A forecast without new actual data remains at the same level.
    results.append((f"Exponential smoothing alpha={alpha:.1f}", predictions))

# Compare models
rows = []
for name, predictions in results:
    rows.append({
        "Model": name,
        "MAPE (%)": round(mape(test.values, predictions), 2),
        "MAE (orders)": round(np.mean(np.abs(test.values - predictions)), 2)
    })

comparison = pd.DataFrame(rows).sort_values("MAPE (%)")
print("\nWEEKLY FORECAST MODEL COMPARISON")
print(comparison.to_string(index=False))

best_name = comparison.iloc[0]["Model"]
best_mape = comparison.iloc[0]["MAPE (%)"]
print(f"\nBest model: {best_name}")
print(f"Weekly validation MAPE: {best_mape}%")
print(f"Acceptance target (<20%): {'MET' if best_mape < 20 else 'NOT MET'}")

print("\nACTUAL VALIDATION DATA")
print(test.to_string())

comparison.to_csv("forecast_model_comparison.csv", index=False)
print("\nSaved: forecast_model_comparison.csv")
