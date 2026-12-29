
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# QUICKBITES - WEEK 2 FINAL ANALYSIS
# Demand Forecasting and Customer LTV Segmentation
# --------------------------------------------------

BASE = Path(__file__).parent
OUTPUT = BASE / "week2_final_outputs"
OUTPUT.mkdir(exist_ok=True)

sales = pd.read_csv(BASE / "da_sales_transactions.csv")
customers = pd.read_csv(BASE / "da_customer_profiles.csv")

sales["Date"] = pd.to_datetime(sales["Date"])
customers["Total_Revenue"] = pd.to_numeric(
    customers["Total_Revenue"], errors="coerce"
)

# --------------------------------------------------
# 1. DAILY AND WEEKLY DEMAND
# --------------------------------------------------

daily_orders = (
    sales.groupby("Date")["Transaction_ID"]
    .nunique()
    .asfreq("D", fill_value=0)
)

weekly_orders = daily_orders.resample("W-SUN").sum()

# Last 12 weeks reserved for final validation
development = weekly_orders.iloc[:-12]
test = weekly_orders.iloc[-12:]

# Seasonal-naive forecast: corresponding week from
# the previous year
validation_forecast = development.iloc[-52:-40].values

actual = test.values
weekly_mape = np.mean(
    np.abs((actual - validation_forecast) / actual)
) * 100

# Four-week aggregate validation
actual_four_week = [
    test.iloc[i:i + 4].sum()
    for i in range(0, 12, 4)
]

forecast_four_week = [
    validation_forecast[i:i + 4].sum()
    for i in range(0, 12, 4)
]

four_week_mape = np.mean(
    np.abs(
        (np.array(actual_four_week) -
         np.array(forecast_four_week)) /
        np.array(actual_four_week)
    )
) * 100

validation = pd.DataFrame({
    "Week": test.index,
    "Actual_Orders": actual,
    "Forecast_Orders": validation_forecast
})

validation.to_csv(
    OUTPUT / "forecast_validation.csv", index=False
)

# --------------------------------------------------
# 2. NEXT FOUR WEEKS FORECAST
# --------------------------------------------------

forecast_dates = pd.date_range(
    weekly_orders.index[-1] + pd.Timedelta(days=7),
    periods=4,
    freq="W-SUN"
)

next_forecast = weekly_orders.iloc[-52:-48].values

forecast_df = pd.DataFrame({
    "Week": forecast_dates,
    "Forecast_Orders": np.rint(next_forecast).astype(int)
})

forecast_df.to_csv(
    OUTPUT / "four_week_demand_forecast.csv", index=False
)

# --------------------------------------------------
# 3. CUSTOMER LTV SEGMENTATION
# --------------------------------------------------

customers = customers.dropna(
    subset=["Total_Revenue"]
).copy()

customers["LTV_Segment"] = pd.qcut(
    customers["Total_Revenue"].rank(method="first"),
    q=3,
    labels=["Low Value", "Medium Value", "High Value"]
)

ltv_summary = customers.groupby(
    "LTV_Segment", observed=False
).agg(
    Customer_Count=("Customer_ID", "count"),
    Average_Revenue=("Total_Revenue", "mean"),
    Total_Revenue=("Total_Revenue", "sum"),
    Average_Orders=("Total_Orders", "mean")
).reset_index()

customers.to_csv(
    OUTPUT / "customer_ltv_segments.csv", index=False
)

ltv_summary.to_csv(
    OUTPUT / "ltv_segment_summary.csv", index=False
)

# --------------------------------------------------
# 4. DEMAND FORECAST CHART
# --------------------------------------------------

plt.figure(figsize=(12, 5))
plt.plot(
    weekly_orders.index,
    weekly_orders.values,
    label="Historical weekly orders"
)
plt.plot(
    test.index,
    validation_forecast,
    linestyle="--",
    label="Validation forecast"
)
plt.plot(
    forecast_df["Week"],
    forecast_df["Forecast_Orders"],
    marker="o",
    linestyle=":",
    label="Next four-week forecast"
)
plt.title("QuickBites Weekly Demand Forecast")
plt.xlabel("Week")
plt.ylabel("Number of Orders")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "demand_forecast.png", dpi=200)
plt.close()

# --------------------------------------------------
# 5. CUSTOMER LTV CHART
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.bar(
    ltv_summary["LTV_Segment"].astype(str),
    ltv_summary["Average_Revenue"]
)
plt.title("Average Historical Revenue by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Historical Revenue")
plt.tight_layout()
plt.savefig(OUTPUT / "customer_ltv_segments.png", dpi=200)
plt.close()

# --------------------------------------------------
# 6. INSIGHTS REPORT
# --------------------------------------------------

report = f"""
QUICKBITES TIFFIN SERVICE
WEEK 2 ANALYSIS REPORT

1. DEMAND FORECAST

Weekly MAPE: {weekly_mape:.2f}%
Four-week aggregate MAPE: {four_week_mape:.2f}%

Acceptance target: MAPE below 20%.

Weekly MAPE acceptance:
{"MET" if weekly_mape < 20 else "NOT MET"}

Four-week aggregate MAPE:
{"Below 20%" if four_week_mape < 20 else "Above 20%"}

The four-week aggregate metric is reported separately.
It must not be treated as proof that weekly MAPE passed.

2. NEXT FOUR WEEKS FORECAST

{forecast_df.to_string(index=False)}

3. CUSTOMER LTV SEGMENTATION

{ltv_summary.to_string(index=False)}

4. BUSINESS INSIGHTS

- Customers are divided into three revenue-based tiers.
- High-value customers represent the highest historical revenue tier.
- Demand has shown fluctuations and a recent declining trend.
- Forecast results should be treated as planning estimates.
- Historical customer revenue is used as an LTV proxy;
  it is not a prediction of future lifetime profit.

5. DATA LIMITATIONS

- The supplied sales dataset covers approximately two years,
  rather than the six-month period described in the brief.
- The dataset contains no explicit cancellation-reason field.
- Weekly forecast MAPE does not currently meet the target.
- More frequent and consistent order history is recommended.

"""

(OUTPUT / "week2_insights.txt").write_text(
    report, encoding="utf-8"
)

print("WEEK 2 ANALYSIS COMPLETED")
print("Weekly MAPE:", round(weekly_mape, 2), "%")
print("Four-week aggregate MAPE:", round(four_week_mape, 2), "%")
print("\nForecast:")
print(forecast_df.to_string(index=False))
print("\nLTV Summary:")
print(ltv_summary.to_string(index=False))
print("\nOutput folder:", OUTPUT)
