
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import (
    SimpleExpSmoothing,
    ExponentialSmoothing
)
from statsmodels.tsa.arima.model import ARIMA

sales = pd.read_csv("da_sales_transactions.csv")
sales["Date"] = pd.to_datetime(sales["Date"])

weekly = (
    sales.set_index("Date")
    .resample("W-SUN")["Transaction_ID"]
    .nunique()
    .asfreq("W-SUN", fill_value=0)
    .astype(float)
)

# Keep final 12 weeks untouched for final evaluation.
development = weekly.iloc[:-12]

def mape(actual, predicted):
    return np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

def forecasts(train, horizon):
    result = {
        "Last week": np.repeat(train.iloc[-1], horizon),
        "4-week average": np.repeat(train.iloc[-4:].mean(), horizon),
        "8-week average": np.repeat(train.iloc[-8:].mean(), horizon),
        "12-week average": np.repeat(train.iloc[-12:].mean(), horizon)
    }

    if len(train) >= 56:
        result["Seasonal naive"] = train.iloc[-56:-52].values
        result["Seasonal naive"] = np.resize(
            result["Seasonal naive"], horizon
        )

    try:
        model = SimpleExpSmoothing(
            train,
            initialization_method="estimated"
        ).fit()
        result["Simple exponential smoothing"] = model.forecast(
            horizon
        ).values
    except Exception:
        pass

    try:
        model = ExponentialSmoothing(
            train,
            trend="add",
            damped_trend=True,
            initialization_method="estimated"
        ).fit()
        result["Damped Holt"] = model.forecast(horizon).values
    except Exception:
        pass

    for order in [(1, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 0)]:
        try:
            model = ARIMA(train, order=order).fit()
            result[f"ARIMA {order}"] = model.forecast(
                horizon
            ).values
        except Exception:
            pass

    return result

# Six expanding-window validation folds, each forecasting 4 weeks.
fold_results = []

for fold in range(6):
    train_end = 56 + fold * 4
    train = development.iloc[:train_end]
    actual = development.iloc[train_end:train_end + 4]

    if len(actual) != 4:
        continue

    for name, prediction in forecasts(train, 4).items():
        fold_results.append({
            "Model": name,
            "Fold": fold + 1,
            "MAPE": mape(actual.values, prediction)
        })

folds = pd.DataFrame(fold_results)

summary = (
    folds.groupby("Model")["MAPE"]
    .agg(["mean", "std"])
    .sort_values("mean")
)

print("\nROLLING VALIDATION RESULTS")
print(summary.round(2).to_string())

best_model = summary.index[0]
print("\nBest model:", best_model)

# Evaluate selected model on untouched final 12 weeks.
final_train = weekly.iloc[:-12]
final_test = weekly.iloc[-12:]

final_prediction = forecasts(final_train, 12)[best_model]

comparison = pd.DataFrame({
    "Week Ending": final_test.index,
    "Actual Orders": final_test.values.astype(int),
    "Predicted Orders": np.round(final_prediction, 2)
})

print("\nFINAL HOLDOUT RESULTS")
print(comparison.to_string(index=False))

final_mape = mape(final_test.values, final_prediction)

print(f"\nFinal weekly MAPE: {final_mape:.2f}%")
print("Acceptance:", "MET" if final_mape < 20 else "NOT MET")

comparison.to_csv("rolling_forecast_validation.csv", index=False)
summary.to_csv("rolling_model_comparison.csv")
