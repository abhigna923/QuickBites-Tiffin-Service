
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent

files = {
    "Sales Transactions": "da_sales_transactions.csv",
    "Product Catalogue": "da_product_catalogue.csv",
    "Customer Profiles": "da_customer_profiles.csv"
}

inventory = []

for dataset_name, filename in files.items():
    path = DATA_DIR / filename
    df = pd.read_csv(path)

    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_name}")
    print("=" * 60)

    print("\nShape:", df.shape)
    print("\nColumns and data types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nFirst 5 rows:")
    print(df.head())

    for column in df.columns:
        inventory.append({
            "Dataset": dataset_name,
            "Filename": filename,
            "Column": column,
            "Data Type": str(df[column].dtype),
            "Missing Values": df[column].isnull().sum(),
            "Missing Percentage": round(
                df[column].isnull().mean() * 100, 2
            ),
            "Unique Values": df[column].nunique()
        })

inventory_df = pd.DataFrame(inventory)

inventory_df.to_csv(
    DATA_DIR / "data_inventory.csv",
    index=False
)

print("\nInventory saved as data_inventory.csv")
