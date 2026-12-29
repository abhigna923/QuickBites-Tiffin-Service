
import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import (
    SimpleExpSmoothing,
    ExponentialSmoothing
)

sales = pd.read_csv("da_sales_transactions.csv")
sales["Date"] = pd.to_datetime(sales["Date"])

weekly = (
    sales.set_index("Date")
    .resample("W-SUN")["Units"]
    .sum()
    .asfreq("W-SUN", fill_value=0)
)

train = weekly.iloc[:-12]
test = weekly.iloc[-12:]

def mape(actual, predicted):
    return np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

models = {}

models["Last week"] = np.repeat(train.iloc[-1], 12)
models["4-week average"] = np.repeat(train.iloc[-4:].mean(), 12)
models["8-week average"] = np.repeat(train.iloc[-8:].mean(), 12)
models["12-week average"] = np.repeat(train.iloc[-12:].mean(), 12)
models["Seasonal naive (52 weeks)"] = train.iloc[-52:-40].values

ses = SimpleExpSmoothing(
    train,
    initialization_method="estimated"
).fit()

models["Simple Exponential Smoothing"] = ses.forecast(12).values

holt = ExponentialSmoothing(
    train,
    trend="add",
    damped_trend=True,
    initialization_method="estimated"
).fit()

models["Damped Holt"] = holt.forecast(12).values

results = []

for name, prediction in models.items():
    results.append({
        "Model": name,
        "MAPE (%)": round(mape(test.values, prediction), 2)
    })

print("\nFORECAST MODEL COMPARISON")
print(pd.DataFrame(results).sort_values("MAPE (%)").to_string(index=False))

comparison = pd.DataFrame({
    "Week Ending": test.index,
    "Actual Units": test.values
})

for name, prediction in models.items():
    comparison[name] = np.round(prediction, 2)

print("\nACTUAL VS PREDICTED UNITS")
print(comparison.to_string(index=False))
