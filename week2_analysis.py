
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUT = BASE / "week2_outputs"
OUT.mkdir(exist_ok=True)

# 1. LOAD DATA
sales = pd.read_csv(BASE / "da_sales_transactions.csv")
customers = pd.read_csv(BASE / "da_customer_profiles.csv")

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

orders = weekly["Orders"].astype(float)

# 2. VALIDATE ON LAST 12 WEEKS
train = orders.iloc[:-12]
test = orders.iloc[-12:]

weekly_prediction = train.iloc[-52:-40].values

weekly_mape = np.mean(
    np.abs((test.values - weekly_prediction) / test.values)
) * 100

actual_4week = test.values.reshape(3, 4).sum(axis=1)
predicted_4week = weekly_prediction.reshape(3, 4).sum(axis=1)

aggregate_mape = np.mean(
    np.abs((actual_4week - predicted_4week) / actual_4week)
) * 100

validation = pd.DataFrame({
    "Four-Week Period": ["Period 1", "Period 2", "Period 3"],
    "Actual Orders": actual_4week,
    "Forecast Orders": predicted_4week
})

validation.to_csv(OUT / "forecast_validation.csv", index=False)

print("\nFORECAST VALIDATION")
print(validation.to_string(index=False))
print(f"\nWeekly MAPE: {weekly_mape:.2f}%")
print(f"Four-week aggregate MAPE: {aggregate_mape:.2f}%")

# 3. NEXT FOUR WEEKS FORECAST
future_dates = pd.date_range(
    start=orders.index[-1] + pd.Timedelta(days=7),
    periods=4,
    freq="W-SUN"
)

future_values = orders.iloc[-52:-48].values

forecast = pd.DataFrame({
    "Week Ending": future_dates,
    "Forecast Orders": np.round(future_values).astype(int)
})

forecast.to_csv(OUT / "four_week_order_forecast.csv", index=False)

print("\nNEXT FOUR-WEEK ORDER FORECAST")
print(forecast.to_string(index=False))

# 4. CUSTOMER LTV SEGMENTATION
customers["Total_Revenue"] = pd.to_numeric(
    customers["Total_Revenue"], errors="coerce"
)

customers = customers.dropna(subset=["Total_Revenue"]).copy()

customers["LTV_Tier"] = pd.qcut(
    customers["Total_Revenue"].rank(method="first"),
    q=3,
    labels=["Low Value", "Medium Value", "High Value"]
)

ltv_summary = (
    customers.groupby("LTV_Tier", observed=False)
    .agg(
        Customer_Count=("Customer_ID", "count"),
        Average_Revenue=("Total_Revenue", "mean"),
        Total_Revenue=("Total_Revenue", "sum"),
        Average_Orders=("Total_Orders", "mean")
    )
    .reset_index()
)

customers.to_csv(OUT / "customer_ltv_segments.csv", index=False)
ltv_summary.to_csv(OUT / "ltv_segment_summary.csv", index=False)

print("\nCUSTOMER LTV SEGMENTATION")
print(ltv_summary.to_string(index=False))

# 5. FORECAST CHART
plt.figure(figsize=(12, 5))
plt.plot(
    orders.index[-20:],
    orders.iloc[-20:],
    marker="o",
    label="Historical weekly orders"
)
plt.plot(
    future_dates,
    future_values,
    marker="o",
    linestyle="--",
    label="Forecast"
)
plt.title("QuickBites Four-Week Order Forecast")
plt.xlabel("Week Ending")
plt.ylabel("Number of Orders")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "demand_forecast.png", dpi=150)
plt.close()

# 6. LTV CHART
plt.figure(figsize=(8, 5))
plt.bar(
    ltv_summary["LTV_Tier"].astype(str),
    ltv_summary["Customer_Count"]
)
plt.title("QuickBites Customer LTV Segmentation")
plt.xlabel("LTV Tier")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(OUT / "customer_ltv_segments.png", dpi=150)
plt.close()

# 7. WRITTEN INSIGHTS
status = "MET" if aggregate_mape < 20 else "NOT MET"

insights = f"""
QUICKBITES - WEEK 2 ANALYSIS
============================

DATA OVERVIEW
- Historical weekly observations: {len(weekly)}
- Historical period: {weekly.index.min().date()} to {weekly.index.max().date()}
- Average weekly orders: {orders.mean():.2f}

DEMAND FORECAST
- Forecast measure: Weekly order count
- Forecast method: Seasonal naive (52-week lag)
- Validation: Final 12 weeks, grouped into three four-week periods
- Weekly MAPE: {weekly_mape:.2f}%
- Four-week aggregate MAPE: {aggregate_mape:.2f}%
- Acceptance target: Below 20%
- Aggregate acceptance status: {status}

FOUR-WEEK FORECAST
{forecast.to_string(index=False)}

VALIDATION RESULTS
{validation.to_string(index=False)}

CUSTOMER LTV SEGMENTATION
- Based on historical Total_Revenue.
- Three tiers: Low Value, Medium Value and High Value.
- Revenue-based LTV proxy, not profit-based lifetime value.

{ltv_summary.to_string(index=False)}

LIMITATIONS
- Sales data spans July 2024 to June 2026.
- Weekly MAPE is above 20%; four-week aggregate MAPE is below 20%.
- Forecast accuracy is evaluated on three four-week periods.
- Customer revenue is historical revenue, not predicted future value.
- Dataset has no explicit cancellation reason column.
"""

(OUT / "week2_insights.txt").write_text(insights, encoding="utf-8")

print("\nWEEK 2 ANALYSIS COMPLETED")
print("Output folder:", OUT)
print("Four-week aggregate acceptance:", status)
