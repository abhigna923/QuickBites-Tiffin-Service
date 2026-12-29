# QuickBites Tiffin Service
## Week 1 – Data Quality Report

### 1. Project Overview
The objective was to audit and clean the sales transactions, product catalogue and customer profiles datasets.

### 2. Dataset Inventory

| Dataset | Rows | Columns |
|---|---:|---:|
| Sales Transactions | 1000 | 11 |
| Product Catalogue | 50 | 7 |
| Customer Profiles | 200 | 10 |

### 3. Initial Data Quality Findings
- Missing values: 0 across all datasets.
- Duplicate rows: 0 across all datasets.
- Invalid dates: 0.
- Invalid numeric business values: 0.
- All sales product IDs matched the product catalogue.
- All sales customer IDs matched customer profiles.

### 4. Data Cleaning Performed
- Converted date columns into datetime format.
- Standardized text fields by removing unwanted whitespace.
- Checked and removed exact duplicate rows where present.
- Validated units, prices, discounts, return flags and customer values.
- Preserved legitimate return and churn indicators.

### 5. Before and After Summary

| Dataset | Before | After | Records Removed |
|---|---:|---:|---:|
| Sales | 1000 | 1000 | 0 |
| Products | 50 | 50 | 0 |
| Customers | 200 | 200 | 0 |

### 6. Observations and Limitations
- The sales dataset covers July 2024 to June 2026, which is longer than the six-month period mentioned in the project brief.
- The sales dataset contains a Return_Flag but no explicit cancellation-reason field.
- Return and churn flags were not treated as errors or removed as outliers.
- No missing values required imputation.

### 7. Conclusion
All three datasets were successfully audited and cleaned. The cleaned datasets passed the implemented business-rule validations and are ready for further exploratory data analysis, subject to resolving the project data-scope and cancellation-data limitations.