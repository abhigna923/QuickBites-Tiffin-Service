import pandas as pd
import numpy as np

df = pd.read_csv("da_sales_transactions.csv")
df["Date"] = pd.to_datetime(df["Date"])

daily = (
    df.groupby("Date")["Transaction_ID"]
    .nunique()
    .asfreq("D", fill_value=0)
)

weekly = daily.resample("W-SUN").sum()

def mape(a, p):
    return np.mean(np.abs((a-p)/a))*100

# Test weekly forecasts built from daily average demand.
results = []

for days in [28, 56, 84, 182, 364]:
    predictions = []
    actuals = []

    for start in range(len(weekly)-12, len(weekly)):
        history_end = weekly.index[start-1]
        daily_history = daily.loc[:history_end].tail(days)
        prediction = daily_history.mean() * 7
        predictions.append(prediction)
        actuals.append(weekly.iloc[start])

    results.append({
        "Daily lookback": days,
        "Weekly MAPE": round(mape(np.array(actuals), np.array(predictions)), 2),
        "MAE": round(np.mean(np.abs(np.array(actuals)-np.array(predictions))), 2)
    })

print(pd.DataFrame(results).sort_values("Weekly MAPE").to_string(index=False))
