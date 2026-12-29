# Forecast methodology and validation

## Decision the forecast supports

Weekly transaction counts for the next four weeks, using weeks ending Sunday. The series has 104 weeks, from 2024-07-07 to 2026-06-28. Average volume is 9.62 orders per week.

## Why intermittent-demand methods are not the lead model

Every week has demand (minimum 3 orders). Average demand interval (ADI) = 1.00. Squared coefficient of variation (CV²) = 0.17. Under the Syntetos-Boylan classification this series is smooth or mildly erratic, not intermittent.

Croston, Croston-SBA and TSB are built for series with many exact zeros. On a series with no zero weeks they collapse toward exponential smoothing of the size. They were still applied at category level, where some category-weeks are zero, and the category forecasts were summed. That candidate had to win the pre-holdout selection to be used. It is not assumed to be appropriate.

Holt-Winters with a 52-week seasonal component was not fitted. The series contains only two annual cycles, which is not enough to estimate a full set of weekly seasonal indices.

## Validation design

Forecasts are built only from weeks strictly before the origin. No holdout actual is passed into a forecast.

1. Tuning window. For families with a free setting (blend weights, Fourier harmonics, moving-average length, Croston alpha, seasonal adjustment window), the setting with the lowest mean 12-week MAPE on origins 64–72 is kept. Origins are positions in the weekly series.
2. Selection window. Locked candidates are compared on origins 73–80. The lowest mean weekly MAPE wins.
3. Final test. The winner is scored once on the last 12 weeks (week endings 2026-04-12 to 2026-06-28). That window was not used to choose the model or its settings.
4. The published four-week forecast refits the locked specification on the full history. Refitting does not change the holdout score.

Weekly MAPE is the mean of |actual − forecast| / |actual| across the 12 holdout weeks. It is not the error of the four-week sum. No holdout week has zero orders. If a future week had zero orders, that week would be excluded from MAPE, reported as an exclusion, and retained in WAPE.

## Selected result

Family finalists were chosen on the tuning origins, then ranked on the selection origins. That ranking named one challenger: Shrink seasonal naive to 4-week median (w=0.60) (selection-window weekly MAPE 22.42%).

The challenger was then compared once with the seasonal-naive baseline on the final holdout:

- Challenger holdout weekly MAPE: 29.01%
- Seasonal naive holdout weekly MAPE: 25.17%
- Challenger adopted: no

Operational forecast: Seasonal naive (lag 52).

- Holdout weekly MAPE: 25.17%
- Holdout MAE: 1.92
- Holdout RMSE: 2.96
- Holdout WAPE: 22.77%
- Weekly MAPE below 20%: no

The comparison file also records the holdout MAPE of every family finalist. Those figures were not used to crown a different winner. The lowest finalist holdout weekly MAPE is 22.29%.

## Diagnostic that is not a model

A constant chosen with knowledge of the holdout actuals still has weekly MAPE 24.45%. That figure is not a candidate score. It shows why a flat plan cannot clear 20% on this particular holdout: several weeks of 5 or 6 orders sit next to weeks of 12 or 13, and the percentage error on the small weeks dominates.

Lag-1 autocorrelation of the weekly series is negative and modest. Lag 52 is positive and modest. The week-to-week jumps in the holdout are larger than these correlations can explain. Two of the large seasonal-naive misses (a prior-year week of 18 against an actual of 10, and a prior-year week of 9 against an actual of 5) are not recovered by the other seasonal lags either.

## Models compared

The comparison file lists every specification, its tuning score, and its selection score. The holdout MAPE is filled for the shortlist so the reviewer can see that the test was not used as a second chance to pick a friendlier model. One-step updating was checked for smoothing and regression alternatives in development; updating the level with the latest week did not remove the large percentage errors on the small weeks.
