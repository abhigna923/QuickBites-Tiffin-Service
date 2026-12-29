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

def mape(actual, predicted):
    return np.mean(np.abs((actual - predicted) / actual)) * 100

def make_forecast(history, model, window=None, damping=0.8):
    h = np.array(history, dtype=float)

    if model == "Moving average":
        return np.repeat(np.mean(h[-window:]), 12)

    if model == "Linear trend":
        y = h[-window:]
        x = np.arange(len(y))
        slope, intercept = np.polyfit(x, y, 1)
        future_x = np.arange(len(y), len(y) + 12)
        return np.maximum(0, intercept + slope * future_x)

    if model == "Damped trend":
        y = h[-window:]
        x = np.arange(len(y))
        slope, intercept = np.polyfit(x, y, 1)
        level = intercept + slope * (len(y) - 1)
        damped_steps = np.cumsum([damping ** i for i in range(1, 13)])
        return np.maximum(0, level + slope * damped_steps)

    if model == "Seasonal naive":
        return np.array([h[-52 + i] for i in range(12)])

    if model == "Recent level adjustment":
        seasonal = np.array([h[-52 + i] for i in range(12)])
        recent_mean = np.mean(h[-12:])
        historical_mean = np.mean(h[-52:])
        adjustment = recent_mean / historical_mean
        return np.maximum(0, seasonal * adjustment)

results = []

# Three rolling validation periods, followed by a separate final holdout.
folds = [(52, 64), (64, 76), (76, 88)]

for window in [8, 12, 26, 52]:
    for model in ["Moving average", "Linear trend", "Damped trend"]:
        errors = []

        for start, end in folds:
            history = weekly.iloc[:start].values
            actual = weekly.iloc[start:end].values
            predicted = make_forecast(history, model, window)
            errors.append(mape(actual, predicted))

        results.append({
            "Model": model,
            "Window": window,
            "CV MAPE": np.mean(errors)
        })

for model in ["Seasonal naive", "Recent level adjustment"]:
    errors = []
    for start, end in folds:
        history = weekly.iloc[:start].values
        actual = weekly.iloc[start:end].values
        predicted = make_forecast(history, model)
        errors.append(mape(actual, predicted))

    results.append({
        "Model": model,
        "Window": "-",
        "CV MAPE": np.mean(errors)
    })

cv = pd.DataFrame(results).sort_values("CV MAPE")
print("\nROLLING VALIDATION — MODEL RANKING")
print(cv.to_string(index=False))

print("\nFINAL 12-WEEK HOLDOUT RESULTS")
train = weekly.iloc[:-12].values
actual = weekly.iloc[-12:].values

final_results = []

for _, row in cv.iterrows():
    model = row["Model"]
    window = None if row["Window"] == "-" else int(row["Window"])
    predicted = make_forecast(train, model, window)
    final_results.append({
        "Model": model,
        "Window": row["Window"],
        "MAPE": round(mape(actual, predicted), 2),
        "MAE": round(np.mean(np.abs(actual - predicted)), 2)
    })

final = pd.DataFrame(final_results).sort_values("MAPE")
print(final.to_string(index=False))

cv.to_csv("trend_model_cv.csv", index=False)
final.to_csv("trend_model_final_validation.csv", index=False)
print("\nSaved trend model comparison files.")
