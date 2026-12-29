# Forecast validation protocol

Data files: sales=C:\Users\abhigna\Downloads\Quickbites\da_sales_transactions.csv, products=C:\Users\abhigna\Downloads\Quickbites\da_product_catalogue.csv, customers=C:\Users\abhigna\Downloads\Quickbites\da_customer_profiles.csv
Raw transaction dates: 2024-07-02 to 2026-06-28; complete weeks used: 103
Validation: 12 non-overlapping 4-week training-only origins; 12-week untouched holdout.
Selected (rolling-only): Mean 8; rolling MAPE: 40.54%
Independent holdout weekly MAPE: 35.60%; MAE: 2.4792; RMSE: 2.7679; WAPE: 29.4554%
Acceptance criterion (<20% weekly MAPE): NOT MET
Zero share of training weeks: 0.0%; Croston/TSB tested only if >=20% zero weeks.
MAPE convention: undefined (NaN) when ANY actual week is zero; WAPE and MAE retained. No zero-demand week is silently excluded. Forecasts scored as real values before rounding.
Peak weekday: Thursday (167 orders); peak month: 2025-08 (62 orders).
Four-week forecast:
Week_Ending  Forecast_Orders  Unrounded_Forecast  Model
 2026-07-05                8                8.25 Mean 8
 2026-07-12                8                8.25 Mean 8
 2026-07-19                8                8.25 Mean 8
 2026-07-26                8                8.25 Mean 8
Historic-revenue LTV tiers:               size          mean      sum
LTV_Segment                              
High Value      67  42021.567164  2815445
Low Value       67   8625.880597   577934
Medium Value    66  24230.939394  1599242
Cancellation reasons: NOT AVAILABLE. No cancellation reason field is supplied. Return_Flag records returns, not cancellations. No root-cause chart is defensible.
Return_Flag value counts: {'0': 903, '1': 97}
Data limitations: category labels are generic retail, not a tiffin menu; reported demand is recorded transactions, not approximately 300 real-world daily service customers; source period is not six months. A <20% score cannot be promised on this dataset.
