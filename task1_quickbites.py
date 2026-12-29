"""
QuickBites Task 1
Demand forecasting + 3-tier customer LTV segmentation.

Place this script in the same folder as:
  da_sales_transactions.csv
  da_product_catalogue.csv
  da_customer_profiles.csv

Install dependencies in VS Code terminal:
  py -m pip install pandas numpy matplotlib

Run:
  py task1_quickbites.py

Important:
- Forecast target is weekly transaction/order count.
- Model selection uses pre-holdout rolling validation.
- The final 12 weeks are kept as a holdout and are NOT used to choose the model.
- This script reports the actual MAPE; it does not force or fabricate a value below 20%.
- Customer LTV is historical Total_Revenue from the supplied customer profile file.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "task1_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SALES_FILE = BASE_DIR / "da_sales_transactions.csv"
PRODUCT_FILE = BASE_DIR / "da_product_catalogue.csv"
CUSTOMER_FILE = BASE_DIR / "da_customer_profiles.csv"

HOLDOUT_WEEKS = 12
FORECAST_HORIZON = 4
WEEK_FREQ = "W-SUN"


def require_files():
    missing = [p.name for p in (SALES_FILE, PRODUCT_FILE, CUSTOMER_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing input file(s): " + ", ".join(missing) +
            "\nPlace all three CSV files in the same folder as this script."
        )


def load_and_clean_data():
    sales = pd.read_csv(SALES_FILE)
    products = pd.read_csv(PRODUCT_FILE)
    customers = pd.read_csv(CUSTOMER_FILE)

    # Keep original row counts so the cleaning audit reports real removals.
    original_sales_rows = len(sales)
    original_product_rows = len(products)
    original_customer_rows = len(customers)

    # Standardise text fields.
    for df in (sales, products, customers):
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype("string").str.strip()

    # Parse dates using day-first format used by the supplied files.
    sales["Date"] = pd.to_datetime(sales["Date"], dayfirst=True, errors="coerce")
    customers["First_Purchase_Date"] = pd.to_datetime(
        customers["First_Purchase_Date"], dayfirst=True, errors="coerce"
    )
    customers["Last_Purchase_Date"] = pd.to_datetime(
        customers["Last_Purchase_Date"], dayfirst=True, errors="coerce"
    )

    for col in ("Units", "Unit_Price", "Return_Flag"):
        sales[col] = pd.to_numeric(sales[col], errors="coerce")
    for col in ("MRP", "COGS", "Stock_Units", "Avg_Monthly_Sales"):
        products[col] = pd.to_numeric(products[col], errors="coerce")
    for col in ("Total_Orders", "Total_Revenue", "Churned"):
        customers[col] = pd.to_numeric(customers[col], errors="coerce")

    # Remove exact duplicate rows, then rows without essential identifiers/dates.
    before_sales = len(sales)
    sales = sales.drop_duplicates()
    sales = sales.dropna(subset=["Transaction_ID", "Date", "Units"])
    sales = sales[sales["Units"] >= 0].copy()

    products = products.drop_duplicates().dropna(subset=["Product_ID"])
    customers = customers.drop_duplicates().dropna(subset=["Customer_ID"])

    sales["Units"] = sales["Units"].astype(int)
    sales["Unit_Price"] = sales["Unit_Price"].fillna(0)
    sales["Return_Flag"] = sales["Return_Flag"].fillna(0).astype(int)
    customers["Total_Revenue"] = customers["Total_Revenue"].fillna(0)
    customers["Total_Orders"] = customers["Total_Orders"].fillna(0)

    # Parse percentage discount such as "15.00%" into numeric percentage.
    if "Discount_Pct" in sales.columns:
        sales["Discount_Pct"] = (
            sales["Discount_Pct"].astype("string").str.replace("%", "", regex=False)
        )
        sales["Discount_Pct"] = pd.to_numeric(sales["Discount_Pct"], errors="coerce")

    # Export cleaned copies.
    sales.to_csv(OUTPUT_DIR / "cleaned_sales.csv", index=False)
    products.to_csv(OUTPUT_DIR / "cleaned_products.csv", index=False)
    customers.to_csv(OUTPUT_DIR / "cleaned_customers.csv", index=False)

    quality = pd.DataFrame([
        {"Dataset": "Sales", "Rows_before_cleaning": original_sales_rows,
         "Rows_after_cleaning": len(sales),
         "Rows_removed": original_sales_rows - len(sales),
         "Missing_values_after_cleaning": int(sales.isna().sum().sum())},
        {"Dataset": "Products", "Rows_before_cleaning": original_product_rows,
         "Rows_after_cleaning": len(products),
         "Rows_removed": original_product_rows - len(products),
         "Missing_values_after_cleaning": int(products.isna().sum().sum())},
        {"Dataset": "Customers", "Rows_before_cleaning": original_customer_rows,
         "Rows_after_cleaning": len(customers),
         "Rows_removed": original_customer_rows - len(customers),
         "Missing_values_after_cleaning": int(customers.isna().sum().sum())},
    ])
    quality.to_csv(OUTPUT_DIR / "data_quality_summary.csv", index=False)

    return sales, products, customers


def weekly_order_series(sales):
    # Count unique transactions/orders in each Sunday-ending week.
    weekly = (
        sales.set_index("Date")
        .resample(WEEK_FREQ)
        .agg(Orders=("Transaction_ID", "nunique"),
             Units=("Units", "sum"))
        .fillna(0)
    )
    weekly.index.name = "Week_Ending"
    if len(weekly) < 40:
        raise ValueError(
            f"Only {len(weekly)} weekly observations found. "
            "At least 40 are needed for this rolling validation setup."
        )
    return weekly


def mape(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    mask = actual != 0
    if not mask.any():
        return np.nan
    return float(np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask])) * 100)


def mae(actual, forecast):
    return float(np.mean(np.abs(np.asarray(actual, dtype=float) -
                                np.asarray(forecast, dtype=float))))


def rmse(actual, forecast):
    return float(np.sqrt(np.mean((np.asarray(actual, dtype=float) -
                                  np.asarray(forecast, dtype=float)) ** 2)))


def forecast_model(name, train, horizon):
    y = np.asarray(train, dtype=float)
    if len(y) == 0:
        return np.zeros(horizon)

    if name.startswith("Seasonal naive"):
        lag = int(name.split("lag ")[1].split(")")[0])
        if len(y) < lag:
            return np.repeat(float(np.mean(y)), horizon)
        pattern = y[-lag:]
        return np.array([pattern[i % lag] for i in range(horizon)], dtype=float)

    if name.startswith("Moving average"):
        window = int(name.split("(")[1].split(" ")[0])
        level = float(np.mean(y[-min(window, len(y)):]))
        return np.repeat(level, horizon)

    if name.startswith("SES"):
        alpha = float(name.split("=")[1].split(")")[0])
        level = y[0]
        for value in y[1:]:
            level = alpha * value + (1 - alpha) * level
        return np.repeat(float(level), horizon)

    if name == "Recent 8-week average":
        return np.repeat(float(np.mean(y[-min(8, len(y)): ])), horizon)

    if name == "Overall mean":
        return np.repeat(float(np.mean(y)), horizon)

    raise ValueError(f"Unknown model: {name}")


def evaluate_rolling_origins(series, model_names, origins, horizon):
    rows = []
    values = np.asarray(series, dtype=float)
    for model_name in model_names:
        fold_scores = []
        for origin in origins:
            if origin + horizon > len(values):
                continue
            train = values[:origin]
            actual = values[origin:origin + horizon]
            # Orders are whole counts: score the same rounded values that
            # will be shown in the validation CSV and charts.
            pred = np.maximum(0, np.rint(forecast_model(model_name, train, horizon)))
            score = mape(actual, pred)
            fold_scores.append(score)
            rows.append({
                "Model": model_name,
                "Origin_Weeks": origin,
                "Forecast_Horizon_Weeks": horizon,
                "MAPE_Percent": score,
                "MAE": mae(actual, pred),
                "RMSE": rmse(actual, pred),
            })
        # Each origin has equal weight; no holdout data is used here.
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby("Model", as_index=False)
        .agg(Mean_Rolling_MAPE=("MAPE_Percent", "mean"),
             Mean_Rolling_MAE=("MAE", "mean"),
             Mean_Rolling_RMSE=("RMSE", "mean"),
             Validation_Folds=("MAPE_Percent", "count"))
        .sort_values(["Mean_Rolling_MAPE", "Mean_Rolling_MAE"])
        .reset_index(drop=True)
    )
    return detail, summary


def demand_forecasting(weekly):
    # Forecast order count, not units. This matches the project's previous
    # weekly order-count validation and the stated demand/order objective.
    y = weekly["Orders"].astype(float).to_numpy()
    n = len(y)
    holdout_start = n - HOLDOUT_WEEKS

    # Rolling validation windows must finish before the final 12-week holdout.
    # These origins provide several 12-week validation folds.
    tune_origins = list(range(max(52, holdout_start - 28), holdout_start - 19))
    select_origins = list(range(holdout_start - 19, holdout_start - 11))
    if not tune_origins or not select_origins:
        raise ValueError("Not enough weekly history for the defined validation windows.")

    model_names = [
        "Seasonal naive (lag 52)",
        "Seasonal naive (lag 26)",
        "Seasonal naive (lag 13)",
        "Moving average (4 weeks)",
        "Moving average (8 weeks)",
        "Moving average (13 weeks)",
        "SES (alpha=0.2)",
        "SES (alpha=0.4)",
        "SES (alpha=0.6)",
        "Recent 8-week average",
        "Overall mean",
    ]

    tune_detail, tune_summary = evaluate_rolling_origins(
        y, model_names, tune_origins, FORECAST_HORIZON if False else 12
    )
    selection_detail, selection_summary = evaluate_rolling_origins(
        y, model_names, select_origins, 12
    )

    # Lock model using only pre-holdout selection folds.
    selected_model = str(selection_summary.iloc[0]["Model"])

    # Evaluate the locked model exactly once on the final 12 weeks.
    train = y[:holdout_start]
    actual = y[holdout_start:]
    # Round and clip order forecasts before calculating metrics so the
    # reported accuracy matches the integer forecasts in the deliverables.
    prediction = np.maximum(
        0, np.rint(forecast_model(selected_model, train, HOLDOUT_WEEKS))
    )
    holdout_mape = mape(actual, prediction)
    holdout_mae = mae(actual, prediction)
    holdout_rmse = rmse(actual, prediction)
    holdout_wape = (
        float(np.sum(np.abs(actual - prediction)) / np.sum(np.abs(actual)) * 100)
        if np.sum(np.abs(actual)) else np.nan
    )

    holdout = pd.DataFrame({
        "Week_Ending": weekly.index[holdout_start:],
        "Actual_Orders": actual.astype(int),
        "Forecast_Orders": prediction.astype(int),
        "Absolute_Error": np.abs(actual - prediction),
        "Absolute_Percentage_Error": np.where(
            actual != 0, np.abs((actual - prediction) / actual) * 100, np.nan
        ),
    })
    holdout.to_csv(OUTPUT_DIR / "weekly_holdout_validation.csv", index=False)
    tune_detail.to_csv(OUTPUT_DIR / "forecast_tuning_folds.csv", index=False)
    tune_summary.to_csv(OUTPUT_DIR / "forecast_tuning_summary.csv", index=False)
    selection_detail.to_csv(OUTPUT_DIR / "forecast_selection_folds.csv", index=False)
    selection_summary.to_csv(OUTPUT_DIR / "forecast_model_comparison.csv", index=False)

    # Refit the locked model on all available observations for the next 4 weeks.
    future_prediction = np.maximum(
        0, np.rint(forecast_model(selected_model, y, FORECAST_HORIZON))
    )
    future_dates = pd.date_range(
        weekly.index[-1] + pd.Timedelta(days=7),
        periods=FORECAST_HORIZON,
        freq=WEEK_FREQ
    )
    future = pd.DataFrame({
        "Week_Ending": future_dates,
        "Forecast_Orders": future_prediction.astype(int),
        "Model": selected_model,
    })
    future.to_csv(OUTPUT_DIR / "four_week_demand_forecast.csv", index=False)

    # Save full weekly series.
    weekly.reset_index().to_csv(OUTPUT_DIR / "weekly_demand_history.csv", index=False)

    # Chart 1: historical weekly demand and holdout forecast.
    plt.figure(figsize=(12, 5))
    plt.plot(weekly.index, weekly["Orders"], label="Actual weekly orders", linewidth=1.8)
    plt.plot(holdout["Week_Ending"], holdout["Forecast_Orders"],
             label="Holdout forecast", marker="o", linewidth=2)
    plt.axvline(weekly.index[holdout_start], linestyle="--", alpha=0.7,
                label="Holdout starts")
    plt.title(
        f"Question: How accurately can weekly orders be forecast?\n"
        f"Locked model: {selected_model} | Holdout MAPE: {holdout_mape:.2f}%"
    )
    plt.xlabel("Week ending")
    plt.ylabel("Number of orders")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "weekly_demand_forecast_validation.png", dpi=160)
    plt.close()

    # Chart 2: actual vs forecast on holdout.
    plt.figure(figsize=(11, 5))
    x = np.arange(len(holdout))
    plt.plot(x, holdout["Actual_Orders"], marker="o", label="Actual")
    plt.plot(x, holdout["Forecast_Orders"], marker="o", label="Forecast")
    plt.xticks(x, pd.to_datetime(holdout["Week_Ending"]).dt.strftime("%d-%b"),
               rotation=45)
    plt.title(f"Question: Did the forecast track each holdout week? | MAPE {holdout_mape:.2f}%")
    plt.xlabel("Holdout week ending")
    plt.ylabel("Orders")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_forecast.png", dpi=160)
    plt.close()

    # Forecast metric summary, with honest target status.
    metrics = pd.DataFrame([{
        "Selected_Model": selected_model,
        "Holdout_Weeks": HOLDOUT_WEEKS,
        "Weekly_Holdout_MAPE_Percent": holdout_mape,
        "MAE_Orders": holdout_mae,
        "RMSE_Orders": holdout_rmse,
        "WAPE_Percent": holdout_wape,
        "Required_MAPE_Percent": "<20",
        "Acceptance_Target_Met": bool(holdout_mape < 20),
        "Selection_Method": "Pre-holdout rolling-origin validation",
    }])
    metrics.to_csv(OUTPUT_DIR / "forecast_metrics.csv", index=False)

    return selected_model, holdout_mape, holdout_mae, holdout_rmse, holdout_wape, future


def customer_ltv_segmentation(customers):
    # Supplied customer profile's Total_Revenue is used as historical value proxy.
    c = customers.copy()
    c["Total_Revenue"] = pd.to_numeric(c["Total_Revenue"], errors="coerce").fillna(0)
    c = c[c["Total_Revenue"] >= 0].copy()

    # Rank-based thirds guarantee three balanced tiers even when revenue values tie.
    c["Revenue_Rank"] = c["Total_Revenue"].rank(method="first")
    c["LTV_Tier"] = pd.qcut(
        c["Revenue_Rank"], q=3,
        labels=["Low Value", "Medium Value", "High Value"]
    )
    c["LTV_Tier"] = c["LTV_Tier"].astype(str)

    c.to_csv(OUTPUT_DIR / "customer_ltv_segments.csv", index=False)

    summary = (
        c.groupby("LTV_Tier", observed=False)
        .agg(Customer_Count=("Customer_ID", "nunique"),
             Average_Historical_Revenue=("Total_Revenue", "mean"),
             Total_Historical_Revenue=("Total_Revenue", "sum"),
             Average_Orders=("Total_Orders", "mean"))
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "customer_ltv_summary.csv", index=False)

    plt.figure(figsize=(8, 5))
    bars = plt.bar(summary["LTV_Tier"], summary["Customer_Count"])
    for bar, value in zip(bars, summary["Customer_Count"]):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f"{int(value)}", ha="center", va="bottom")
    plt.title("Question: How are customers distributed across the 3 historical-value tiers?")
    plt.xlabel("Customer LTV tier (historical revenue proxy)")
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_ltv_tier_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(summary["LTV_Tier"], summary["Average_Historical_Revenue"])
    plt.title("Question: Which customer tier generates the highest average historical revenue?")
    plt.xlabel("Customer LTV tier")
    plt.ylabel("Average historical revenue")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "customer_ltv_average_revenue.png", dpi=160)
    plt.close()

    return c, summary


def create_product_analysis(sales, products):
    sales = sales.copy()
    sales["Line_Sales_Value"] = sales["Units"] * sales["Unit_Price"]
    product_sales = (
        sales.groupby(["Product_ID", "Category"], as_index=False)
        .agg(Orders=("Transaction_ID", "nunique"),
             Units_Sold=("Units", "sum"),
             Sales_Value=("Line_Sales_Value", "sum"))
    )
    product_sales = product_sales.merge(
        products[["Product_ID", "Name", "MRP", "COGS", "Stock_Units"]],
        on="Product_ID", how="left"
    )
    product_sales.sort_values(["Units_Sold", "Orders"], ascending=False).to_csv(
        OUTPUT_DIR / "product_performance.csv", index=False
    )


def write_insights(weekly, selected_model, mape_value, mae_value, rmse_value,
                   wape_value, ltv_summary, future):
    first_date = weekly.index.min().date()
    last_date = weekly.index.max().date()
    average_orders = weekly["Orders"].mean()
    peak_week = weekly["Orders"].idxmax()
    peak_orders = int(weekly["Orders"].max())

    lines = [
        "QUICKBITES TASK 1 — ANALYSIS INSIGHTS",
        "",
        "DATA SCOPE AND INTERPRETATION",
        f"Sales transaction date range: {first_date} to {last_date}.",
        f"Weekly observations: {len(weekly)}.",
        f"Average weekly orders: {average_orders:.2f}.",
        f"Peak weekly orders: {peak_orders} in week ending {peak_week.date()}.",
        "Forecast target: weekly unique transaction count (orders).",
        "The supplied data contains retail categories; it does not establish that these are tiffin menu items.",
        "",
        "DEMAND FORECASTING",
        f"Model selected using pre-holdout rolling validation: {selected_model}.",
        f"Final 12-week holdout MAPE: {mape_value:.2f}%.",
        f"MAE: {mae_value:.2f} orders; RMSE: {rmse_value:.2f} orders; WAPE: {wape_value:.2f}%.",
        "Acceptance target: weekly MAPE below 20%.",
        "Result: " + ("TARGET MET." if mape_value < 20 else
                     "TARGET NOT MET. Report the result transparently; do not substitute aggregate MAPE or tune on the holdout."),
        "",
        "FOUR-WEEK FORECAST",
        future.to_string(index=False),
        "",
        "CUSTOMER VALUE SEGMENTATION",
        "Three tiers are based on historical Total_Revenue in da_customer_profiles.csv.",
        "This is a historical revenue proxy, not a predictive future lifetime value model.",
        ltv_summary.to_string(index=False),
        "",
        "DATA LIMITATIONS",
        "The sales file spans the observed dates above, which may not equal the six-month period in the brief.",
        "The provided sales schema has Return_Flag but no explicit cancellation-reason field.",
        "The supplied product/category data should be reconciled with the QuickBites tiffin-service brief before making menu-specific claims.",
    ]
    (OUTPUT_DIR / "task1_written_insights.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    require_files()
    print("Loading and cleaning the three supplied datasets...")
    sales, products, customers = load_and_clean_data()

    print(f"Clean sales rows: {len(sales)} | products: {len(products)} | customers: {len(customers)}")
    weekly = weekly_order_series(sales)

    print("\nRunning pre-holdout rolling validation...")
    selected_model, score, mae_value, rmse_value, wape_value, future = demand_forecasting(weekly)
    print(f"Selected model: {selected_model}")
    print(f"Final 12-week holdout MAPE: {score:.2f}%")
    print(f"MAE: {mae_value:.2f} | RMSE: {rmse_value:.2f} | WAPE: {wape_value:.2f}%")
    print("Below 20%:", score < 20)

    print("\nCreating customer LTV tiers...")
    _, ltv_summary = customer_ltv_segmentation(customers)
    print(ltv_summary.to_string(index=False))

    print("\nCreating product performance output...")
    create_product_analysis(sales, products)

    write_insights(weekly, selected_model, score, mae_value, rmse_value,
                   wape_value, ltv_summary, future)

    print(f"\nAll Task 1 outputs saved to: {OUTPUT_DIR}")
    print("Review forecast_metrics.csv before submission. Do not mark the forecast criterion Done unless MAPE < 20%.")


if __name__ == "__main__":
    main()
