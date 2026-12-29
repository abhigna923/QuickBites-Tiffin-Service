
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "cleaned_data"
OUTPUT_DIR.mkdir(exist_ok=True)

files = {
    "sales": "da_sales_transactions.csv",
    "products": "da_product_catalogue.csv",
    "customers": "da_customer_profiles.csv"
}

data = {}

# Load original datasets
for name, filename in files.items():
    data[name] = pd.read_csv(BASE_DIR / filename)

before = {}

for name, df in data.items():
    before[name] = {
        "Rows Before": len(df),
        "Columns Before": len(df.columns),
        "Missing Before": int(df.isnull().sum().sum()),
        "Duplicates Before": int(df.duplicated().sum())
    }

# 1. Sales cleaning
sales = data["sales"].copy()

sales["Date"] = pd.to_datetime(
    sales["Date"], errors="coerce"
)

sales["Category"] = sales["Category"].str.strip().str.title()
sales["Channel"] = sales["Channel"].str.strip().str.title()
sales["City"] = sales["City"].str.strip().str.title()

sales = sales.drop_duplicates()

# 2. Product cleaning
products = data["products"].copy()

products["Category"] = (
    products["Category"].str.strip().str.title()
)
products["Name"] = products["Name"].str.strip()

products = products.drop_duplicates()

# 3. Customer cleaning
customers = data["customers"].copy()

customers["First_Purchase_Date"] = pd.to_datetime(
    customers["First_Purchase_Date"], errors="coerce"
)

customers["Last_Purchase_Date"] = pd.to_datetime(
    customers["Last_Purchase_Date"], errors="coerce"
)

for col in ["City", "Gender", "Age_Band", "Acquisition_Channel"]:
    customers[col] = customers[col].str.strip()

customers = customers.drop_duplicates()

# Validate numeric business rules
assert (sales["Units"] > 0).all()
assert (sales["Unit_Price"] > 0).all()
assert sales["Discount_Pct"].between(0, 100).all()
assert sales["Return_Flag"].isin([0, 1]).all()

assert (products["MRP"] > 0).all()
assert (products["COGS"] >= 0).all()

assert (customers["Total_Orders"] >= 0).all()
assert (customers["Total_Revenue"] >= 0).all()
assert customers["Churned"].isin([0, 1]).all()

# Save cleaned datasets
cleaned = {
    "sales": sales,
    "products": products,
    "customers": customers
}

report = []

for name, df in cleaned.items():
    filename = f"cleaned_{name}.csv"
    df.to_csv(OUTPUT_DIR / filename, index=False)

    report.append({
        "Dataset": name,
        **before[name],
        "Rows After": len(df),
        "Columns After": len(df.columns),
        "Missing After": int(df.isnull().sum().sum()),
        "Duplicates After": int(df.duplicated().sum())
    })

report_df = pd.DataFrame(report)

report_df.to_csv(
    BASE_DIR / "before_after_quality_report.csv",
    index=False
)

print("\nDATA CLEANING COMPLETED")
print(report_df.to_string(index=False))
print("\nCleaned datasets saved in:", OUTPUT_DIR)
