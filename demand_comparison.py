
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

sales = pd.read_csv("da_sales_transactions.csv")
sales["Date"] = pd.to_datetime(sales["Date"])

weekly = (
    sales.set_index("Date")
    .resample("W-SUN")
    .agg(
        Orders=("Transaction_ID", "nunique"),
        Units=("Units", "sum")
    )
    .asfreq("W-SUN", fill_value=0)
)

def mape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return np.mean(np.abs((actual - predicted) / actual)) * 100

results = []

for target in ["Orders", "Units"]:
    series = weekly[target].astype(float)
    train = series.iloc[:-12]
    test = series.iloc[-12:]

    models = {
        "Last week": np.repeat(train.iloc[-1], 12),
        "4-week average": np.repeat(train.iloc[-4:].mean(), 12),
        "8-week average": np.repeat(train.iloc[-8:].mean(), 12),
        "Seasonal naive": train.iloc[-52:-40].values
    }

    models["Damped Holt"] = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=True,
        initialization_method="estimated"
    ).fit().forecast(12).values

    for model, prediction in models.items():
        results.append({
            "Demand Measure": target,
            "Model": model,
            "MAPE (%)": round(mape(test.values, prediction), 2)
        })

print("\nWEEKLY DEMAND COMPARISON")
print(
    pd.DataFrame(results)
    .sort_values("MAPE (%)")
    .to_string(index=False)
)
