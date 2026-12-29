
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent

sales = pd.read_csv(BASE_DIR / "da_sales_transactions.csv")
products = pd.read_csv(BASE_DIR / "da_product_catalogue.csv")
customers = pd.read_csv(BASE_DIR / "da_customer_profiles.csv")

datasets = {
    "Sales Transactions": sales,
    "Product Catalogue": products,
    "Customer Profiles": customers
}

print("\n========== DATA QUALITY AUDIT ==========")

# 1. Dataset overview
for name, df in datasets.items():
    print(f"\n--- {name} ---")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())

# 2. Date range checks
date_columns = {
    "Sales Transactions": ["Date"],
    "Customer Profiles": ["First_Purchase_Date", "Last_Purchase_Date"]
}

for name, columns in date_columns.items():
    df = datasets[name]
    print(f"\n--- {name}: Date Audit ---")

    for col in columns:
        dates = pd.to_datetime(df[col], errors="coerce")
        print(
            col,
            "| Invalid:", dates.isna().sum(),
            "| From:", dates.min(),
            "| To:", dates.max()
        )

# 3. Numeric outlier detection using IQR
outlier_results = []

for name, df in datasets.items():
    for col in df.select_dtypes(include="number").columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = ((df[col] < lower) | (df[col] > upper)).sum()

        outlier_results.append({
            "Dataset": name,
            "Column": col,
            "Lower Bound": lower,
            "Upper Bound": upper,
            "Outlier Count": count
        })

outlier_df = pd.DataFrame(outlier_results)
outlier_df.to_csv(BASE_DIR / "outlier_report.csv", index=False)

print("\n--- OUTLIER REPORT ---")
print(outlier_df.to_string(index=False))

# 4. Business rule checks
checks = {
    "Sales: Units <= 0": (sales["Units"] <= 0).sum(),
    "Sales: Unit_Price <= 0": (sales["Unit_Price"] <= 0).sum(),
    "Sales: Invalid Discount": (
        (sales["Discount_Pct"] < 0) |
        (sales["Discount_Pct"] > 100)
    ).sum(),
    "Sales: Invalid Return_Flag": (
        ~sales["Return_Flag"].isin([0, 1])
    ).sum(),
    "Products: MRP <= 0": (products["MRP"] <= 0).sum(),
    "Products: COGS < 0": (products["COGS"] < 0).sum(),
    "Customers: Negative Orders": (customers["Total_Orders"] < 0).sum(),
    "Customers: Negative Revenue": (customers["Total_Revenue"] < 0).sum(),
    "Customers: Invalid Churned": (
        ~customers["Churned"].isin([0, 1])
    ).sum()
}

print("\n--- BUSINESS RULE VALIDATION ---")
for check, count in checks.items():
    print(f"{check}: {count}")

# 5. Referential integrity
print("\n--- ID RELATIONSHIP CHECKS ---")

print(
    "Sales Product IDs missing from catalogue:",
    (~sales["Product_ID"].isin(products["Product_ID"])).sum()
)

print(
    "Sales Customer IDs missing from profiles:",
    (~sales["Customer_ID"].isin(customers["Customer_ID"])).sum()
)

print("\nAudit complete.")
print("Saved: outlier_report.csv")
