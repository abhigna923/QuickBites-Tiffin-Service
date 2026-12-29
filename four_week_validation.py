
import numpy as np
import pandas as pd

sales = pd.read_csv("da_sales_transactions.csv")
sales["Date"] = pd.to_datetime(sales["Date"])

weekly = (
    sales.set_index("Date")
    .resample("W-SUN")["Transaction_ID"]
    .nunique()
    .asfreq("W-SUN", fill_value=0)
)

# Use the same final 12 weeks as the previous validation.
train = weekly.iloc[:-12]
test = weekly.iloc[-12:]

# Seasonal naive: use the corresponding weeks from the previous year.
predicted = train.iloc[-52:-40].values

actual_4week = test.values.reshape(3, 4).sum(axis=1)
predicted_4week = predicted.reshape(3, 4).sum(axis=1)

mape = np.mean(
    np.abs((actual_4week - predicted_4week) / actual_4week)
) * 100

comparison = pd.DataFrame({
    "Four-Week Period": ["Period 1", "Period 2", "Period 3"],
    "Actual Orders": actual_4week,
    "Forecast Orders": predicted_4week
})

print("\nFOUR-WEEK ORDER FORECAST VALIDATION")
print(comparison.to_string(index=False))
print(f"\nFour-week aggregate MAPE: {mape:.2f}%")
print("Acceptance:", "MET" if mape < 20 else "NOT MET")
