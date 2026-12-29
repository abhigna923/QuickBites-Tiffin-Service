
import numpy as np
import pandas as pd

sales = pd.read_csv("da_sales_transactions.csv")
sales["Date"] = pd.to_datetime(sales["Date"])

weekly = (
    sales.set_index("Date")
    .resample("W-SUN")["Transaction_ID"]
    .nunique()
    .asfreq("W-SUN", fill_value=0)
    .astype(float)
)

def mape(actual, predicted):
    return np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

def seasonal_forecast(train, alpha=0):
    # Previous year's corresponding 12 weeks
    seasonal = train.iloc[-52:-40].values.copy()

    # Recent demand level compared with the same period last year
    recent_level = train.iloc[-8:].mean()
    previous_level = train.iloc[-60:-52].mean()

    ratio = recent_level / previous_level if previous_level else 1

    # Adjust seasonal forecast gradually
    adjustment = 1 + alpha * (ratio - 1)

    return np.maximum(0, seasonal * adjustment)

def make_candidates(train):
    candidates = {
        "Seasonal naive": seasonal_forecast(train, 0),
        "Seasonal adjusted 25%": seasonal_forecast(train, 0.25),
        "Seasonal adjusted 50%": seasonal_forecast(train, 0.50),
        "Seasonal adjusted 75%": seasonal_forecast(train, 0.75),
        "Seasonal adjusted 100%": seasonal_forecast(train, 1.0),
        "8-week average": np.repeat(train.iloc[-8:].mean(), 12),
        "12-week average": np.repeat(train.iloc[-12:].mean(), 12)
    }

    seasonal = seasonal_forecast(train, 0)
    recent_average = np.repeat(train.iloc[-8:].mean(), 12)

    for weight in [0.25, 0.50, 0.75]:
        candidates[f"Seasonal blend {weight}"] = (
            weight * seasonal +
            (1 - weight) * recent_average
        )

    return candidates

# ------------------------------------------------
# 1. INTERNAL VALIDATION FOR MODEL SELECTION
# ------------------------------------------------

development = weekly.iloc[:-12]
inner_train = development.iloc[:-12]
inner_test = development.iloc[-12:]

selection_results = []

for name, prediction in make_candidates(inner_train).items():
    selection_results.append({
        "Model": name,
        "Validation MAPE": mape(inner_test.values, prediction)
    })

selection = pd.DataFrame(selection_results).sort_values(
    "Validation MAPE"
)

print("\nINTERNAL VALIDATION RESULTS")
print(selection.to_string(index=False))

best_model = selection.iloc[0]["Model"]
print("\nSelected model:", best_model)

# ------------------------------------------------
# 2. FINAL HOLDOUT EVALUATION
# ------------------------------------------------

final_train = weekly.iloc[:-12]
final_test = weekly.iloc[-12:]

final_candidates = make_candidates(final_train)
final_prediction = final_candidates[best_model]

final_mape = mape(final_test.values, final_prediction)

print("\nFINAL 12-WEEK HOLDOUT RESULTS")
comparison = pd.DataFrame({
    "Week Ending": final_test.index,
    "Actual Orders": final_test.values.astype(int),
    "Predicted Orders": np.round(final_prediction, 2)
})

print(comparison.to_string(index=False))
print(f"\nFinal weekly MAPE: {final_mape:.2f}%")
print("Acceptance:", "MET" if final_mape < 20 else "NOT MET")

comparison.to_csv("improved_forecast_validation.csv", index=False)
selection.to_csv("improved_forecast_model_comparison.csv", index=False)
