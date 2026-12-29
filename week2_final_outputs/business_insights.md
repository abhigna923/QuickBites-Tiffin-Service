QUICKBITES — FINAL ANALYSIS INSIGHTS

1. What the data actually describes
Sales cover 2024-07-02 to 2026-06-28: 1000 transactions on 505 dates.
The brief asks for six months of tiffin orders. The file spans almost two years and the categories are general merchandise (Apparel, Sports, Beauty, Health, Books, Electronics, Home, Grocery), not a tiffin menu.
The product catalogue categories (Electronics, Beauty, Home, Apparel, Grocery) do not match the transaction categories, and catalogue names are placeholders (Product_1, Product_2, ...).
All figures below use the supplied files without replacing them.

2. Demand pattern
Busiest weekday by average daily orders: Thursday (1.61 orders).
Quietest weekday: Monday (1.20 orders).
Highest complete month: 2025-08 (62 orders).
Lowest complete month: 2025-12 (27 orders).
Weekly orders range from 3 to 22 (mean 9.62, SD 3.96).
Thursday is the strongest weekday. August is the strongest month and December is the weakest. The pattern is a mild seasonal level shift, not a sharp weekly cycle that repeats cleanly year to year.

3. Products
Top product by units: P37 (Electronics), 26 units.
Top category by revenue: Apparel at INR 1,199,523.
Order counts are spread across categories. No category dominates volume the way a hero tiffin SKU would.

4. Returns, not cancellations
Return_Flag is 1 on 97 of 1000 transactions (9.7%).
There is no cancellation-reason column, no cancellation timestamp, and no reason code. Return_Flag is not a cancellation cause. A cancellation root-cause chart cannot be produced from this extract.
Highest return rate by category: Grocery at 13.7%.
Highest return rate by channel: Website at 11.2%.

5. Historical revenue tiers (LTV proxy)
Segments are three equal-count tiers of customer-file Total_Revenue. This is historical revenue, not a forecast of future lifetime value.
- Low Value: 67 customers, average revenue INR 8,625.88, total INR 577,934 (11.6%), average orders 11.00, average revenue per order INR 1,596.
- Medium Value: 66 customers, average revenue INR 24,230.94, total INR 1,599,242 (32.0%), average orders 11.92, average revenue per order INR 4,316.
- High Value: 67 customers, average revenue INR 42,021.57, total INR 2,815,445 (56.4%), average orders 11.69, average revenue per order INR 5,805.
Order frequency is almost the same across tiers. The revenue gap is spend per order, not how often customers buy.

6. Forecast
Operational model: Seasonal naive (lag 52).
Pre-holdout challenger: Shrink seasonal naive to 4-week median (w=0.60).
Challenger selection-window weekly MAPE: 22.42%.
Challenger final-holdout weekly MAPE: 29.01%.
Seasonal-naive baseline final-holdout weekly MAPE: 25.17%.
Operational final-holdout weekly MAPE: 25.17%.
Operational holdout MAE: 1.92 orders. RMSE: 2.96. WAPE: 22.77%.
Acceptance threshold of weekly MAPE below 20%: NOT MET.
The challenger was locked using only pre-holdout origins. It replaces the baseline only if its holdout MAPE is lower. It was not lower, so the operational forecast stays seasonal naive.
Lowest holdout weekly MAPE among family finalists: 22.29%. That figure is still above 20%, so the miss is not caused by keeping the baseline.
The four-week aggregate percentage error is not used as the acceptance metric.
Next four weeks:
- Week ending 2026-07-05: 12.0 orders
- Week ending 2026-07-12: 14.0 orders
- Week ending 2026-07-19: 6.0 orders
- Week ending 2026-07-26: 12.0 orders

7. Planning implications
Use the four-week forecast as a baseline staffing and prep level, with a buffer of about two to three orders either side in a typical week. The holdout errors are about that size.
Protect the high-revenue third of customers. They contribute most of the historical revenue without placing more orders.
Do not build a cancellation-reason programme from this extract. Collect an explicit reason code if that analysis is required.
Do not treat the catalogue as the live tiffin menu until the client confirms the correct extract.
