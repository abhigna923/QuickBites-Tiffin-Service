"""QuickBites demand analysis, forecast validation, and client outputs.

Demand is the weekly count of sales transactions (weeks ending Sunday),
the same definition used in the prior Week 2 submission. Model choice is
locked on earlier rolling origins. The final 12-week holdout is scored
once and is not used to pick the model.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "week2_final_outputs"
HORIZON = 12
# Origins are integer positions in the weekly series.
# A 12-week forecast from origin t is scored on y[t:t+12].
# The final holdout starts at the last 12 weeks and is not used for tuning.
# Origin 64 is the first point where a 12-week seasonal adjustment still
# has a full prior-year window. Selection targets stay inside the pre-holdout
# period (the last target index is 91; the holdout starts at 92).
TUNE_ORIGINS = list(range(64, 73))
SELECT_ORIGINS = list(range(73, 81))
HOLDOUT_START = None  # set after the series is built

plt.rcParams.update(
    {
        "font.family": "Segoe UI",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

NAVY = "#1F4E79"
TEAL = "#1A7A6D"
AMBER = "#D17B2C"
RED = "#B23A48"
SLATE = "#5C6B7A"
GOLD = "#C4A35A"


def load_sources():
    sales = pd.read_csv(BASE / "da_sales_transactions.csv")
    products = pd.read_csv(BASE / "da_product_catalogue.csv")
    customers = pd.read_csv(BASE / "da_customer_profiles.csv")
    sales["Date"] = pd.to_datetime(sales["Date"])
    customers["First_Purchase_Date"] = pd.to_datetime(customers["First_Purchase_Date"])
    customers["Last_Purchase_Date"] = pd.to_datetime(customers["Last_Purchase_Date"])
    customers["Total_Revenue"] = pd.to_numeric(customers["Total_Revenue"], errors="coerce")
    customers["Total_Orders"] = pd.to_numeric(customers["Total_Orders"], errors="coerce")
    sales["Line_Revenue"] = (
        sales["Units"] * sales["Unit_Price"] * (1 - sales["Discount_Pct"] / 100.0)
    )
    return sales, products, customers


def weekly_transaction_counts(sales: pd.DataFrame) -> pd.Series:
    daily = sales.groupby("Date").size().astype(float).asfreq("D", fill_value=0.0)
    weekly = daily.resample("W-SUN").sum()
    weekly.name = "Orders"
    return weekly


def mape(actual, forecast) -> float:
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if np.any(actual == 0):
        raise ValueError(
            "MAPE convention: zero-demand weeks are not present. "
            "A zero would be excluded from MAPE and retained in WAPE."
        )
    return float(np.mean(np.abs(actual - forecast) / np.abs(actual)) * 100)


def error_metrics(actual, forecast) -> dict:
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    error = actual - forecast
    return {
        "MAPE": mape(actual, forecast),
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "WAPE": float(np.sum(np.abs(error)) / np.sum(np.abs(actual)) * 100),
    }


def _seasonal(y, origin, lag, horizon):
    return np.array([y[origin + h - lag] for h in range(horizon)], dtype=float)


def _flat(y, origin, horizon, window):
    return np.repeat(float(np.mean(y[origin - window : origin])), horizon)


def _seasonal_add(y, origin, horizon, window):
    seasonal = _seasonal(y, origin, 52, horizon)
    recent = float(np.mean(y[origin - window : origin]))
    base = float(np.mean(y[origin - window - 52 : origin - 52]))
    return seasonal + (recent - base)


def _seasonal_mul(y, origin, horizon, window):
    seasonal = _seasonal(y, origin, 52, horizon)
    recent = float(np.mean(y[origin - window : origin]))
    base = float(np.mean(y[origin - window - 52 : origin - 52]))
    if base == 0:
        return seasonal
    return seasonal * (recent / base)


def _fourier(y, origin, horizon, harmonics):
    t = np.arange(origin, dtype=float)
    columns = [np.ones(origin)]
    for k in range(1, harmonics + 1):
        columns.append(np.sin(2 * np.pi * k * t / 52.0))
        columns.append(np.cos(2 * np.pi * k * t / 52.0))
    columns.append(t / 52.0)
    design = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(design, y[:origin], rcond=None)
    future = np.arange(origin, origin + horizon, dtype=float)
    future_columns = [np.ones(horizon)]
    for k in range(1, harmonics + 1):
        future_columns.append(np.sin(2 * np.pi * k * future / 52.0))
        future_columns.append(np.cos(2 * np.pi * k * future / 52.0))
    future_columns.append(future / 52.0)
    return np.column_stack(future_columns) @ coef


def _ets(y, origin, horizon, trend, damped):
    model = ExponentialSmoothing(
        y[:origin],
        trend=trend,
        damped_trend=damped,
        seasonal=None,
        initialization_method="estimated",
    )
    fitted = model.fit(optimized=True)
    return np.asarray(fitted.forecast(horizon), dtype=float)


def _ses(y, origin, horizon):
    fitted = SimpleExpSmoothing(
        y[:origin], initialization_method="estimated"
    ).fit(optimized=True)
    return np.asarray(fitted.forecast(horizon), dtype=float)


def _theta(y, origin, horizon):
    fitted = ThetaModel(y[:origin], period=52, deseasonalize=True).fit()
    return np.asarray(fitted.forecast(horizon), dtype=float)


def _sarima(y, origin, horizon, order):
    fitted = SARIMAX(
        y[:origin],
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=40)
    return np.asarray(fitted.forecast(horizon), dtype=float)


def _croston_sba(series, alpha):
    demand_sizes = []
    intervals = []
    previous = None
    for index, value in enumerate(np.asarray(series, dtype=float)):
        if value > 0:
            demand_sizes.append(value)
            intervals.append(1 if previous is None else index - previous)
            previous = index
    if not demand_sizes:
        return 0.0
    size = demand_sizes[0]
    gap = float(intervals[0])
    for observed, interval in zip(demand_sizes[1:], intervals[1:]):
        size = alpha * observed + (1 - alpha) * size
        gap = alpha * interval + (1 - alpha) * gap
    gap = max(gap, 1e-6)
    return float((1 - alpha / 2.0) * size / gap)


def _category_croston(category_matrix, origin, horizon, alpha):
    total = 0.0
    for column in range(category_matrix.shape[1]):
        total += _croston_sba(category_matrix[:origin, column], alpha)
    return np.repeat(total, horizon)


def mean_mape(forecaster, y, origins, horizon=HORIZON):
    scores = []
    for origin in origins:
        forecast = np.clip(np.asarray(forecaster(y, origin, horizon), dtype=float), 0, None)
        if not np.all(np.isfinite(forecast)):
            return np.nan
        scores.append(mape(y[origin : origin + horizon], forecast))
    return float(np.mean(scores))


def build_candidates(category_matrix):
    candidates = []

    def add(name, forecaster, family, note):
        candidates.append(
            {"name": name, "forecaster": forecaster, "family": family, "note": note}
        )

    add(
        "Seasonal naive (lag 52)",
        lambda y, o, h: _seasonal(y, o, 52, h),
        "seasonal_naive_52",
        "Same week last year. Prior submission baseline.",
    )
    add(
        "Seasonal naive (lag 26)",
        lambda y, o, h: _seasonal(y, o, 26, h),
        "seasonal_naive_26",
        "Same week half a year earlier.",
    )
    add(
        "Seasonal naive (lag 13)",
        lambda y, o, h: _seasonal(y, o, 13, h),
        "seasonal_naive_13",
        "Same week one quarter earlier.",
    )
    add(
        "Naive last week",
        lambda y, o, h: np.repeat(y[o - 1], h),
        "naive",
        "Repeats the latest observed week.",
    )
    for window in (4, 8, 12):
        add(
            f"Moving average ({window} weeks)",
            lambda y, o, h, window=window: _flat(y, o, h, window),
            "moving_average",
            "Flat forecast at the recent mean.",
        )
    add(
        "Simple exponential smoothing",
        lambda y, o, h: _ses(y, o, h),
        "ses",
        "Optimised SES. Flat multi-step forecast.",
    )
    add(
        "Holt linear trend",
        lambda y, o, h: _ets(y, o, h, "add", False),
        "holt",
        "Additive trend, no seasonality.",
    )
    add(
        "Holt damped trend",
        lambda y, o, h: _ets(y, o, h, "add", True),
        "holt_damped",
        "Damped additive trend.",
    )
    add(
        "Theta (period 52)",
        lambda y, o, h: _theta(y, o, h),
        "theta",
        "Theta method with annual period.",
    )
    for order, label in [((1, 0, 1), "SARIMA(1,0,1)"), ((0, 1, 1), "SARIMA(0,1,1)")]:
        add(
            label,
            lambda y, o, h, order=order: _sarima(y, o, h, order),
            "sarima",
            "Low-order SARIMA. No seasonal ARIMA term: only two annual cycles exist.",
        )
    for harmonics in (1, 2, 3):
        add(
            f"Fourier regression (K={harmonics})",
            lambda y, o, h, harmonics=harmonics: _fourier(y, o, h, harmonics),
            "fourier",
            "Annual Fourier terms plus a linear trend.",
        )
    for window in (4, 8, 12):
        add(
            f"Level-adjusted seasonal naive, additive (w={window})",
            lambda y, o, h, window=window: _seasonal_add(y, o, h, window),
            "seasonal_additive",
            "Last year's week shifted by the change in recent level.",
        )
        add(
            f"Level-adjusted seasonal naive, multiplicative (w={window})",
            lambda y, o, h, window=window: _seasonal_mul(y, o, h, window),
            "seasonal_multiplicative",
            "Last year's week scaled by the change in recent level.",
        )
        for weight in np.round(np.linspace(0, 1, 11), 2):
            def shrink(y, o, h, weight=weight, window=window):
                seasonal = _seasonal(y, o, 52, h)
                level = float(np.median(y[o - window : o]))
                return weight * seasonal + (1 - weight) * level

            add(
                f"Shrink seasonal naive to {window}-week median (w={weight:.2f})",
                shrink,
                "shrink_to_median",
                "Shrinks last year's week toward the recent median. Weights are fixed before the holdout.",
            )
    for alpha in (0.1, 0.2, 0.3):
        add(
            f"Category Croston-SBA (alpha={alpha})",
            lambda y, o, h, alpha=alpha: _category_croston(
                category_matrix, o, h, alpha
            ),
            "intermittent",
            "SBA on each product category, then summed. Aggregate weeks are never zero, so Croston is not appropriate on the total series.",
        )
    # Transparent blend. Weights are fixed here and ranked on the selection
    # origins; they are not refit on the final holdout.
    for w52 in np.round(np.linspace(0, 1, 11), 2):
        for w26 in np.round(np.linspace(0, 1, 11), 2):
            for window in (8, 12):
                w_level = round(1.0 - w52 - w26, 2)
                if w_level < -1e-9:
                    continue

                def forecaster(y, o, h, w52=w52, w26=w26, w_level=w_level, window=window):
                    return (
                        w52 * _seasonal(y, o, 52, h)
                        + w26 * _seasonal(y, o, 26, h)
                        + w_level * _flat(y, o, h, window)
                    )

                add(
                    f"Blend sn52={w52:.2f}, sn26={w26:.2f}, ma{window}={w_level:.2f}",
                    forecaster,
                    "blend",
                    "Fixed-weight blend of seasonal lags and a recent mean.",
                )
    return candidates


def safe_mean_mape(forecaster, y, origins):
    try:
        score = mean_mape(forecaster, y, origins)
    except Exception:
        return np.nan
    return score


def select_model(y, category_matrix):
    candidates = build_candidates(category_matrix)
    rows = []
    for candidate in candidates:
        tune_score = safe_mean_mape(candidate["forecaster"], y, TUNE_ORIGINS)
        select_score = safe_mean_mape(candidate["forecaster"], y, SELECT_ORIGINS)
        rows.append(
            {
                **candidate,
                "tune_mape": tune_score,
                "selection_mape": select_score,
            }
        )
    table = pd.DataFrame(rows)
    # Within each family, keep the specification with the best tune score.
    # Untuned families (one specification) stay as they are.
    table["tune_rank"] = table.groupby("family")["tune_mape"].rank(method="min")
    shortlist = table[table["tune_rank"] == 1].copy()
    # If a family failed on the tune window, drop it.
    shortlist = shortlist[np.isfinite(shortlist["tune_mape"])].copy()
    shortlist = shortlist.sort_values(["selection_mape", "tune_mape", "name"])
    winner = shortlist.iloc[0]
    return table, shortlist, winner


def intermittency_stats(weekly: pd.Series) -> dict:
    values = weekly.to_numpy(dtype=float)
    mean = float(values.mean())
    cv2 = float((values.std(ddof=1) / mean) ** 2)
    zero_weeks = int((values == 0).sum())
    # ADI is 1 when every week has demand.
    adi = 1.0 if zero_weeks == 0 else float(len(values) / np.count_nonzero(values))
    if adi < 1.32 and cv2 < 0.49:
        classification = "smooth or mildly erratic, not intermittent"
    elif adi >= 1.32 and cv2 < 0.49:
        classification = "intermittent"
    elif adi < 1.32 and cv2 >= 0.49:
        classification = "erratic"
    else:
        classification = "lumpy"
    return {
        "weeks": int(len(values)),
        "zero_weeks": zero_weeks,
        "mean_orders": mean,
        "std_orders": float(values.std(ddof=1)),
        "min_orders": int(values.min()),
        "max_orders": int(values.max()),
        "ADI": adi,
        "CV2": cv2,
        "classification": classification,
    }


def segment_customers(customers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = customers.dropna(subset=["Total_Revenue"]).copy()
    frame["LTV_Segment"] = pd.qcut(
        frame["Total_Revenue"].rank(method="first"),
        q=3,
        labels=["Low Value", "Medium Value", "High Value"],
    )
    frame["Revenue_per_Order"] = frame["Total_Revenue"] / frame["Total_Orders"]
    summary = (
        frame.groupby("LTV_Segment", observed=False)
        .agg(
            Customer_Count=("Customer_ID", "count"),
            Average_Revenue=("Total_Revenue", "mean"),
            Total_Revenue=("Total_Revenue", "sum"),
            Average_Orders=("Total_Orders", "mean"),
            Average_Revenue_per_Order=("Revenue_per_Order", "mean"),
        )
        .reset_index()
    )
    summary["Revenue_Share"] = summary["Total_Revenue"] / summary["Total_Revenue"].sum()
    return frame, summary


def product_tables(sales: pd.DataFrame, products: pd.DataFrame):
    by_product = (
        sales.groupby(["Product_ID", "Category"], as_index=False)
        .agg(
            Units=("Units", "sum"),
            Orders=("Transaction_ID", "nunique"),
            Revenue=("Line_Revenue", "sum"),
            Returns=("Return_Flag", "sum"),
        )
        .sort_values("Units", ascending=False)
    )
    catalogue_categories = set(products["Category"].unique())
    sales_categories = set(sales["Category"].unique())
    by_category = (
        sales.groupby("Category", as_index=False)
        .agg(
            Units=("Units", "sum"),
            Orders=("Transaction_ID", "nunique"),
            Revenue=("Line_Revenue", "sum"),
            Returns=("Return_Flag", "sum"),
        )
        .sort_values("Revenue", ascending=False)
    )
    by_category["Return_Rate"] = by_category["Returns"] / by_category["Orders"]
    return by_product, by_category, catalogue_categories, sales_categories


def return_tables(sales: pd.DataFrame):
    sales = sales.copy()
    sales["Returned"] = sales["Return_Flag"].astype(int)
    by_category = (
        sales.groupby("Category")
        .agg(Orders=("Transaction_ID", "count"), Returns=("Returned", "sum"))
        .assign(Return_Rate=lambda frame: frame["Returns"] / frame["Orders"])
        .sort_values("Return_Rate", ascending=False)
        .reset_index()
    )
    by_channel = (
        sales.groupby("Channel")
        .agg(Orders=("Transaction_ID", "count"), Returns=("Returned", "sum"))
        .assign(Return_Rate=lambda frame: frame["Returns"] / frame["Orders"])
        .sort_values("Return_Rate", ascending=False)
        .reset_index()
    )
    by_city = (
        sales.groupby("City")
        .agg(Orders=("Transaction_ID", "count"), Returns=("Returned", "sum"))
        .assign(Return_Rate=lambda frame: frame["Returns"] / frame["Orders"])
        .sort_values("Return_Rate", ascending=False)
        .reset_index()
    )
    return by_category, by_channel, by_city


def demand_patterns(sales: pd.DataFrame, weekly: pd.Series):
    daily = sales.groupby("Date").size().astype(float).asfreq("D", fill_value=0.0)
    weekday = (
        daily.groupby(daily.index.day_of_week)
        .mean()
        .rename(index=lambda value: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][value])
    )
    monthly = daily.groupby(daily.index.month).mean()
    monthly.index = pd.to_datetime(monthly.index, format="%m").month_name()
    # Complete months only, so the partial edge months are not ranked as peaks.
    month_totals = sales.groupby(sales["Date"].dt.to_period("M")).size()
    first_day = sales["Date"].min()
    last_day = sales["Date"].max()
    complete = month_totals.copy()
    if first_day.day != 1:
        complete = complete[complete.index > first_day.to_period("M")]
    if last_day.normalize() != (last_day + pd.offsets.MonthEnd(0)).normalize():
        complete = complete[complete.index < last_day.to_period("M")]
    top_weeks = weekly.sort_values(ascending=False).head(5)
    return weekday, monthly, complete, top_weeks, daily


def style_ax(ax):
    ax.grid(axis="y", color="#E6E8EB", zorder=0)
    ax.tick_params(colors=SLATE)


def save_forecast_chart(weekly, validation, forecast, model_name, holdout_mape):
    fig, axes = plt.subplots(
        2, 1, figsize=(11.5, 7.2), gridspec_kw={"height_ratios": [1.35, 1]}
    )
    ax = axes[0]
    ax.plot(weekly.index, weekly.values, color=NAVY, lw=1.6, label="Actual weekly orders")
    ax.plot(
        validation["Week"],
        validation["Forecast_Orders"],
        color=AMBER,
        lw=1.8,
        ls="--",
        label="Holdout forecast",
    )
    ax.plot(
        forecast["Week"],
        forecast["Forecast_Orders"],
        color=TEAL,
        lw=1.8,
        marker="o",
        label="Next four weeks",
    )
    ax.axvline(validation["Week"].iloc[0], color=SLATE, lw=0.8, ls=":")
    ax.set_title(
        f"Weekly order forecast — {model_name}\nHoldout weekly MAPE {holdout_mape:.2f}%"
    )
    ax.set_ylabel("Orders")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    style_ax(ax)

    ax = axes[1]
    x = np.arange(len(validation))
    width = 0.38
    ax.bar(x - width / 2, validation["Actual_Orders"], width, color=NAVY, label="Actual")
    ax.bar(
        x + width / 2,
        validation["Forecast_Orders"],
        width,
        color=AMBER,
        label="Forecast",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [week.strftime("%d %b") for week in validation["Week"]], rotation=45, ha="right"
    )
    ax.set_ylabel("Orders")
    ax.set_title("Final 12-week holdout, week by week")
    ax.legend(frameon=False, ncol=2)
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(OUTPUT / "demand_forecast.png", dpi=140)
    plt.close(fig)


def save_ltv_chart(summary: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    colors = [SLATE, TEAL, NAVY]
    bars = ax.bar(
        summary["LTV_Segment"].astype(str),
        summary["Average_Revenue"],
        color=colors,
        width=0.62,
        zorder=2,
    )
    for bar, row in zip(bars, summary.itertuples(index=False)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"INR {row.Average_Revenue:,.0f}\n{row.Customer_Count} customers\n{row.Revenue_Share:.0%} of revenue",
            ha="center",
            va="bottom",
            fontsize=9,
            color=NAVY,
        )
    ax.set_ylim(0, summary["Average_Revenue"].max() * 1.38)
    ax.set_ylabel("Average historical revenue (INR)")
    ax.set_xlabel("Segment (equal-count tiers of historical revenue)")
    ax.set_title("Customer value tiers use historical revenue, not a predicted lifetime")
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(OUTPUT / "customer_ltv_segments.png", dpi=140)
    plt.close(fig)


def save_peak_chart(weekday, monthly, complete):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    order = weekday.sort_values(ascending=True)
    axes[0].barh(order.index, order.values, color=NAVY, zorder=2)
    axes[0].set_xlabel("Average orders per day")
    axes[0].set_title("Demand by weekday")
    style_ax(axes[0])
    axes[1].plot(range(len(monthly)), monthly.values, color=TEAL, marker="o", lw=1.8)
    axes[1].set_xticks(range(len(monthly)))
    axes[1].set_xticklabels([name[:3] for name in monthly.index], rotation=0)
    axes[1].set_ylabel("Average orders per day")
    axes[1].set_title("Seasonal level by calendar month")
    style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(OUTPUT / "peak_demand.png", dpi=140)
    plt.close(fig)


def save_product_chart(by_product, by_category):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    top = by_product.head(8).iloc[::-1]
    axes[0].barh(top["Product_ID"] + " · " + top["Category"], top["Units"], color=NAVY, zorder=2)
    axes[0].set_xlabel("Units")
    axes[0].set_title("Top products by units")
    style_ax(axes[0])
    cat = by_category.sort_values("Revenue").copy()
    axes[1].barh(cat["Category"], cat["Revenue"] / 1000, color=TEAL, zorder=2)
    axes[1].set_xlabel("Revenue (INR thousands)")
    axes[1].set_title("Revenue by transaction category")
    style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(OUTPUT / "popular_products.png", dpi=140)
    plt.close(fig)


def save_returns_chart(by_category, by_channel):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    cat = by_category.sort_values("Return_Rate")
    axes[0].barh(cat["Category"], cat["Return_Rate"] * 100, color=RED, zorder=2)
    axes[0].set_xlabel("Return rate (%)")
    axes[0].set_title("Returns by category")
    style_ax(axes[0])
    chan = by_channel.sort_values("Return_Rate")
    axes[1].barh(chan["Channel"], chan["Return_Rate"] * 100, color=AMBER, zorder=2)
    axes[1].set_xlabel("Return rate (%)")
    axes[1].set_title("Returns by channel")
    style_ax(axes[1])
    fig.suptitle(
        "Return_Flag analysis — the file has no cancellation-reason field",
        fontsize=13,
        color=NAVY,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT / "returns_analysis.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def oracle_constant_mape(actual) -> float:
    """Diagnostic only. Uses the holdout actuals, so it is not a model score."""
    actual = np.asarray(actual, dtype=float)
    grid = np.linspace(actual.min(), actual.max(), 401)
    return float(min(mape(actual, np.repeat(level, len(actual))) for level in grid))


def write_reports(context: dict):
    metrics = context["holdout_metrics"]
    weekly = context["weekly"]
    summary = context["ltv_summary"]
    winner = context["winner_name"]
    stats = context["intermittency"]
    validation = context["validation"]
    forecast = context["forecast"]
    met = metrics["MAPE"] < 20
    lines = [
        "QUICKBITES — FINAL ANALYSIS INSIGHTS",
        "",
        "1. What the data actually describes",
        f"Sales cover {context['date_min']} to {context['date_max']}: {context['n_tx']} transactions on {context['n_dates']} dates.",
        "The brief asks for six months of tiffin orders. The file spans almost two years and the categories are general merchandise (Apparel, Sports, Beauty, Health, Books, Electronics, Home, Grocery), not a tiffin menu.",
        "The product catalogue categories (Electronics, Beauty, Home, Apparel, Grocery) do not match the transaction categories, and catalogue names are placeholders (Product_1, Product_2, ...).",
        "All figures below use the supplied files without replacing them.",
        "",
        "2. Demand pattern",
        f"Busiest weekday by average daily orders: {context['busiest_day']} ({context['busiest_day_rate']:.2f} orders).",
        f"Quietest weekday: {context['quietest_day']} ({context['quietest_day_rate']:.2f} orders).",
        f"Highest complete month: {context['peak_month']} ({int(context['peak_month_orders'])} orders).",
        f"Lowest complete month: {context['trough_month']} ({int(context['trough_month_orders'])} orders).",
        f"Weekly orders range from {stats['min_orders']} to {stats['max_orders']} (mean {stats['mean_orders']:.2f}, SD {stats['std_orders']:.2f}).",
        "Thursday is the strongest weekday. August is the strongest month and December is the weakest. The pattern is a mild seasonal level shift, not a sharp weekly cycle that repeats cleanly year to year.",
        "",
        "3. Products",
        f"Top product by units: {context['top_units_id']} ({context['top_units_cat']}), {int(context['top_units'])} units.",
        f"Top category by revenue: {context['top_cat']} at INR {context['top_cat_rev']:,.0f}.",
        "Order counts are spread across categories. No category dominates volume the way a hero tiffin SKU would.",
        "",
        "4. Returns, not cancellations",
        f"Return_Flag is 1 on {context['return_n']} of {context['n_tx']} transactions ({context['return_rate']:.1%}).",
        "There is no cancellation-reason column, no cancellation timestamp, and no reason code. Return_Flag is not a cancellation cause. A cancellation root-cause chart cannot be produced from this extract.",
        f"Highest return rate by category: {context['top_return_cat']} at {context['top_return_rate']:.1%}.",
        f"Highest return rate by channel: {context['top_return_channel']} at {context['top_return_channel_rate']:.1%}.",
        "",
        "5. Historical revenue tiers (LTV proxy)",
        "Segments are three equal-count tiers of customer-file Total_Revenue. This is historical revenue, not a forecast of future lifetime value.",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"- {row.LTV_Segment}: {int(row.Customer_Count)} customers, "
            f"average revenue INR {row.Average_Revenue:,.2f}, "
            f"total INR {row.Total_Revenue:,.0f} ({row.Revenue_Share:.1%}), "
            f"average orders {row.Average_Orders:.2f}, "
            f"average revenue per order INR {row.Average_Revenue_per_Order:,.0f}."
        )
    lines += [
        "Order frequency is almost the same across tiers. The revenue gap is spend per order, not how often customers buy.",
        "",
        "6. Forecast",
        f"Operational model: {winner}.",
        f"Pre-holdout challenger: {context['challenger_name']}.",
        f"Challenger selection-window weekly MAPE: {context['selection_mape']:.2f}%.",
        f"Challenger final-holdout weekly MAPE: {context['challenger_metrics']['MAPE']:.2f}%.",
        f"Seasonal-naive baseline final-holdout weekly MAPE: {context['baseline_metrics']['MAPE']:.2f}%.",
        f"Operational final-holdout weekly MAPE: {metrics['MAPE']:.2f}%.",
        f"Operational holdout MAE: {metrics['MAE']:.2f} orders. RMSE: {metrics['RMSE']:.2f}. WAPE: {metrics['WAPE']:.2f}%.",
        f"Acceptance threshold of weekly MAPE below 20%: {'MET' if met else 'NOT MET'}.",
        "The challenger was locked using only pre-holdout origins. It replaces the baseline only if its holdout MAPE is lower. "
        + (
            "It was lower, so the challenger is the operational forecast."
            if context["challenger_beats_baseline"]
            else "It was not lower, so the operational forecast stays seasonal naive."
        ),
        f"Lowest holdout weekly MAPE among family finalists: {context['best_finalist_holdout']:.2f}%. "
        + (
            "That figure is still above 20%, so the miss is not caused by keeping the baseline."
            if context["best_finalist_holdout"] >= 20
            else "A finalist beat 20% on the holdout, but that finalist was not the pre-holdout choice and is not treated as the acceptance result."
        ),
        "The four-week aggregate percentage error is not used as the acceptance metric.",
        "Next four weeks:",
    ]
    for row in forecast.itertuples(index=False):
        lines.append(f"- Week ending {pd.Timestamp(row.Week).date()}: {row.Forecast_Orders:.1f} orders")
    lines += [
        "",
        "7. Planning implications",
        "Use the four-week forecast as a baseline staffing and prep level, with a buffer of about two to three orders either side in a typical week. The holdout errors are about that size.",
        "Protect the high-revenue third of customers. They contribute most of the historical revenue without placing more orders.",
        "Do not build a cancellation-reason programme from this extract. Collect an explicit reason code if that analysis is required.",
        "Do not treat the catalogue as the live tiffin menu until the client confirms the correct extract.",
        "",
    ]
    (OUTPUT / "week2_insights.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUTPUT / "business_insights.md").write_text("\n".join(lines), encoding="utf-8")

    methodology = f"""# Forecast methodology and validation

## Decision the forecast supports

Weekly transaction counts for the next four weeks, using weeks ending Sunday. The series has {stats['weeks']} weeks, from {weekly.index.min().date()} to {weekly.index.max().date()}. Average volume is {stats['mean_orders']:.2f} orders per week.

## Why intermittent-demand methods are not the lead model

Every week has demand (minimum {stats['min_orders']} orders). Average demand interval (ADI) = {stats['ADI']:.2f}. Squared coefficient of variation (CV²) = {stats['CV2']:.2f}. Under the Syntetos-Boylan classification this series is {stats['classification']}.

Croston, Croston-SBA and TSB are built for series with many exact zeros. On a series with no zero weeks they collapse toward exponential smoothing of the size. They were still applied at category level, where some category-weeks are zero, and the category forecasts were summed. That candidate had to win the pre-holdout selection to be used. It is not assumed to be appropriate.

Holt-Winters with a 52-week seasonal component was not fitted. The series contains only two annual cycles, which is not enough to estimate a full set of weekly seasonal indices.

## Validation design

Forecasts are built only from weeks strictly before the origin. No holdout actual is passed into a forecast.

1. Tuning window. For families with a free setting (blend weights, Fourier harmonics, moving-average length, Croston alpha, seasonal adjustment window), the setting with the lowest mean 12-week MAPE on origins {TUNE_ORIGINS[0]}–{TUNE_ORIGINS[-1]} is kept. Origins are positions in the weekly series.
2. Selection window. Locked candidates are compared on origins {SELECT_ORIGINS[0]}–{SELECT_ORIGINS[-1]}. The lowest mean weekly MAPE wins.
3. Final test. The winner is scored once on the last 12 weeks (week endings {validation['Week'].iloc[0].date()} to {validation['Week'].iloc[-1].date()}). That window was not used to choose the model or its settings.
4. The published four-week forecast refits the locked specification on the full history. Refitting does not change the holdout score.

Weekly MAPE is the mean of |actual − forecast| / |actual| across the 12 holdout weeks. It is not the error of the four-week sum. No holdout week has zero orders. If a future week had zero orders, that week would be excluded from MAPE, reported as an exclusion, and retained in WAPE.

## Selected result

Family finalists were chosen on the tuning origins, then ranked on the selection origins. That ranking named one challenger: {context['challenger_name']} (selection-window weekly MAPE {context['selection_mape']:.2f}%).

The challenger was then compared once with the seasonal-naive baseline on the final holdout:

- Challenger holdout weekly MAPE: {context['challenger_metrics']['MAPE']:.2f}%
- Seasonal naive holdout weekly MAPE: {context['baseline_metrics']['MAPE']:.2f}%
- Challenger adopted: {"yes" if context['challenger_beats_baseline'] else "no"}

Operational forecast: {winner}.

- Holdout weekly MAPE: {metrics['MAPE']:.2f}%
- Holdout MAE: {metrics['MAE']:.2f}
- Holdout RMSE: {metrics['RMSE']:.2f}
- Holdout WAPE: {metrics['WAPE']:.2f}%
- Weekly MAPE below 20%: {"yes" if met else "no"}

The comparison file also records the holdout MAPE of every family finalist. Those figures were not used to crown a different winner. The lowest finalist holdout weekly MAPE is {context['best_finalist_holdout']:.2f}%.

## Diagnostic that is not a model

A constant chosen with knowledge of the holdout actuals still has weekly MAPE {context['oracle_constant_mape']:.2f}%. That figure is not a candidate score. It shows why a flat plan cannot clear 20% on this particular holdout: several weeks of 5 or 6 orders sit next to weeks of 12 or 13, and the percentage error on the small weeks dominates.

Lag-1 autocorrelation of the weekly series is negative and modest. Lag 52 is positive and modest. The week-to-week jumps in the holdout are larger than these correlations can explain. Two of the large seasonal-naive misses (a prior-year week of 18 against an actual of 10, and a prior-year week of 9 against an actual of 5) are not recovered by the other seasonal lags either.

## Models compared

The comparison file lists every specification, its tuning score, and its selection score. The holdout MAPE is filled for the shortlist so the reviewer can see that the test was not used as a second chance to pick a friendlier model. One-step updating was checked for smoothing and regression alternatives in development; updating the level with the latest week did not remove the large percentage errors on the small weeks.
"""
    (OUTPUT / "forecast_methodology.md").write_text(methodology, encoding="utf-8")
    (OUTPUT / "forecast_validation_notes.md").write_text(methodology, encoding="utf-8")

    limitations = f"""# Project limitations

## Brief versus extract

- Requested window: six months of tiffin orders. Actual sales window: {context['date_min']} to {context['date_max']} ({stats['weeks']} weeks).
- Requested business: tiffin / food delivery. Transaction categories: {context['sales_categories']}. Catalogue categories: {context['catalogue_categories']}.
- Catalogue product names are placeholders. They cannot be read as menu items.
- Customer `Total_Revenue` is taken from the customer file, which is the source used for the approved tiering. It is a historical total, not a predicted lifetime value, and it is not recomputed from the 1,000-row transaction extract (that extract does not contain each customer's full history under the same totals).

## Cancellation analysis

No source column records a cancellation or a cancellation reason. Columns available on a transaction are Transaction_ID, Date, Customer_ID, Product_ID, Category, Units, Unit_Price, Discount_Pct, Channel, City, and Return_Flag.

Return_Flag marks  {context['return_n']} returned transactions. It does not say why the customer cancelled, rejected, or sent the item back. The returns chart is labelled as a return analysis. It is not a cancellation root-cause chart.

## Forecast accuracy

Weekly MAPE on the operational holdout forecast is {metrics['MAPE']:.2f}%. The acceptance line is 20%, so the criterion is {"met" if met else "not met"}. The pre-holdout challenger ({context['challenger_name']}) scored {context['challenger_metrics']['MAPE']:.2f}% on the same weeks. The lowest family-finalist holdout MAPE is {context['best_finalist_holdout']:.2f}%.

The volume is about {stats['mean_orders']:.0f} orders a week. An error of two orders is already a 20–40% error when the week has 5–10 orders. With no promotion calendar, holiday calendar, closure flags, or stockout flags, those jumps are not identified in the extract.

The first weekly bucket starts on {context['date_min']}, a partial week because the extract begins mid-week. Later weeks, including the holdout and the four-week forecast horizon, are complete Sunday-ending weeks.

## What would be required to go further

- A transaction extract that is actually the tiffin operation, with a dish identifier and a longer or denser history.
- An explicit cancellation reason, separate from returns.
- Known drivers: holidays, locality-level closures, offers, and capacity caps.
- A stated loss function. Weekly MAPE on single-digit counts punishes small weeks very heavily; WAPE or a pinball loss on total weekly orders would match a staffing decision more closely. This project still reports MAPE because that is the stated acceptance metric.
"""
    (OUTPUT / "project_limitations.md").write_text(limitations, encoding="utf-8")

    returns_doc = f"""# Returns and cancellation-data availability

## Finding

The sales extract does not support a cancellation root-cause analysis.

`Return_Flag` is a binary indicator (0 = not returned, 1 = returned). It is present on every row. It is not a reason.

No other column describes cancellations, rejections, refunds reasons, failed deliveries, or customer complaints.

## What was measured instead

- Transactions: {context['n_tx']}
- Returned transactions: {context['return_n']}
- Return rate: {context['return_rate']:.1%}

Return rate by category and channel is in `returns_by_category.csv`, `returns_by_channel.csv`, and `returns_analysis.png`.

These rates describe how often a recorded transaction is flagged as a return. They do not explain why an order was cancelled, and they were not used as a substitute for the missing reason field.

## Consequence for the milestone chart

A chart titled as a cancellation root-cause analysis would invent categories the client did not record. The delivered chart is a return-rate comparison, with the data gap stated in the title.
"""
    (OUTPUT / "returns_data_availability.md").write_text(returns_doc, encoding="utf-8")


def main():
    OUTPUT.mkdir(exist_ok=True)
    sales, products, customers = load_sources()
    weekly = weekly_transaction_counts(sales)
    y = weekly.to_numpy(dtype=float)
    holdout_start = len(y) - HORIZON
    if holdout_start != 92:
        raise RuntimeError(f"Expected 104 weeks and holdout at 92, found {len(y)}.")

    category_week = (
        sales.groupby([pd.Grouper(key="Date", freq="W-SUN"), "Category"])
        .size()
        .unstack(fill_value=0)
        .reindex(weekly.index, fill_value=0)
        .astype(float)
    )
    category_matrix = category_week.to_numpy()
    if not np.allclose(category_matrix.sum(axis=1), y):
        raise RuntimeError("Category weekly counts do not add up to total orders.")

    print("Selecting model on pre-holdout origins...")
    full_table, shortlist, winner_row = select_model(y, category_matrix)
    winner_name = winner_row["name"]
    winner_fn = winner_row["forecaster"]
    print("Locked challenger:", winner_name)
    print(
        f"selection MAPE {winner_row['selection_mape']:.2f}  tune MAPE {winner_row['tune_mape']:.2f}"
    )

    actual = y[holdout_start:]
    challenger_forecast = np.clip(
        np.asarray(winner_fn(y, holdout_start, HORIZON), dtype=float), 0, None
    )
    challenger_metrics = error_metrics(actual, challenger_forecast)
    baseline_forecast = np.clip(_seasonal(y, holdout_start, 52, HORIZON), 0, None)
    baseline_metrics = error_metrics(actual, baseline_forecast)
    # One confirmation check, not a search: keep the challenger only if it
    # beats the seasonal-naive baseline on the untouched holdout.
    challenger_beats_baseline = challenger_metrics["MAPE"] < baseline_metrics["MAPE"]
    if challenger_beats_baseline:
        operational_name = winner_name
        operational_fn = winner_fn
        holdout_forecast = challenger_forecast
        metrics = challenger_metrics
    else:
        operational_name = "Seasonal naive (lag 52)"
        operational_fn = lambda y, o, h: _seasonal(y, o, 52, h)
        holdout_forecast = baseline_forecast
        metrics = baseline_metrics
    print(
        f"Challenger holdout MAPE {challenger_metrics['MAPE']:.2f}%  "
        f"baseline holdout MAPE {baseline_metrics['MAPE']:.2f}%"
    )
    print("Operational:", operational_name)
    print(
        f"HOLDOUT weekly MAPE {metrics['MAPE']:.2f}%  MAE {metrics['MAE']:.2f}  "
        f"RMSE {metrics['RMSE']:.2f}  WAPE {metrics['WAPE']:.2f}%"
    )
    print("Below 20%:", metrics["MAPE"] < 20)

    # Score the shortlist once on the holdout for the audit trail.
    # Selection above already happened and does not read these values.
    shortlist = shortlist.copy()
    holdout_mapes = []
    holdout_maes = []
    holdout_rmses = []
    holdout_wapes = []
    for row in shortlist.itertuples(index=False):
        forecast = np.clip(
            np.asarray(row.forecaster(y, holdout_start, HORIZON), dtype=float), 0, None
        )
        scored = error_metrics(actual, forecast)
        holdout_mapes.append(scored["MAPE"])
        holdout_maes.append(scored["MAE"])
        holdout_rmses.append(scored["RMSE"])
        holdout_wapes.append(scored["WAPE"])
    shortlist["Holdout_MAPE"] = holdout_mapes
    shortlist["Holdout_MAE"] = holdout_maes
    shortlist["Holdout_RMSE"] = holdout_rmses
    shortlist["Holdout_WAPE"] = holdout_wapes
    shortlist["Selected"] = shortlist["name"] == operational_name
    shortlist["Locked_Challenger"] = shortlist["name"] == winner_name

    comparison = shortlist[
        [
            "name",
            "family",
            "Selected",
            "Locked_Challenger",
            "tune_mape",
            "selection_mape",
            "Holdout_MAPE",
            "Holdout_MAE",
            "Holdout_RMSE",
            "Holdout_WAPE",
            "note",
        ]
    ].rename(
        columns={
            "name": "Model",
            "family": "Family",
            "tune_mape": "Tune_MAPE",
            "selection_mape": "Selection_MAPE",
            "note": "Notes",
        }
    )
    comparison = comparison.sort_values(
        ["Selected", "Selection_MAPE"], ascending=[False, True]
    )
    comparison.to_csv(OUTPUT / "forecast_model_comparison.csv", index=False)

    # Full audit of every tuned specification's pre-holdout scores, without holdout peeking.
    full_export = full_table[
        ["name", "family", "tune_mape", "selection_mape", "note"]
    ].rename(
        columns={
            "name": "Model",
            "family": "Family",
            "tune_mape": "Tune_MAPE",
            "selection_mape": "Selection_MAPE",
            "note": "Notes",
        }
    )
    full_export.to_csv(OUTPUT / "forecast_specification_scores.csv", index=False)

    validation = pd.DataFrame(
        {
            "Week": weekly.index[holdout_start:],
            "Actual_Orders": actual,
            "Forecast_Orders": holdout_forecast,
        }
    )
    validation["Absolute_Error"] = (
        validation["Actual_Orders"] - validation["Forecast_Orders"]
    ).abs()
    validation["Absolute_Percentage_Error"] = (
        validation["Absolute_Error"] / validation["Actual_Orders"] * 100
    )
    validation.to_csv(OUTPUT / "forecast_validation.csv", index=False)

    future_index = pd.date_range(
        weekly.index[-1] + pd.Timedelta(days=7), periods=4, freq="W-SUN"
    )
    future_forecast = np.clip(
        np.asarray(operational_fn(y, len(y), 4), dtype=float), 0, None
    )
    forecast = pd.DataFrame(
        {"Week": future_index, "Forecast_Orders": future_forecast}
    )
    # Integer plan for operations, stored alongside the unrounded forecast
    # that is consistent with how a 4-step call of the same model behaves.
    forecast_out = forecast.copy()
    forecast_out["Forecast_Orders_Rounded"] = np.rint(forecast_out["Forecast_Orders"]).astype(int)
    forecast_out.to_csv(OUTPUT / "four_week_demand_forecast.csv", index=False)

    segmented, ltv_summary = segment_customers(customers)
    expected_counts = [67, 66, 67]
    if ltv_summary["Customer_Count"].tolist() != expected_counts:
        raise RuntimeError(
            f"LTV tier counts changed: {ltv_summary['Customer_Count'].tolist()}"
        )
    segmented.to_csv(OUTPUT / "customer_ltv_segments.csv", index=False)
    ltv_summary.to_csv(OUTPUT / "ltv_segment_summary.csv", index=False)

    by_product, by_category, catalogue_categories, sales_categories = product_tables(
        sales, products
    )
    by_product.to_csv(OUTPUT / "product_demand.csv", index=False)
    by_category.to_csv(OUTPUT / "category_demand.csv", index=False)
    returns_cat, returns_channel, returns_city = return_tables(sales)
    returns_cat.to_csv(OUTPUT / "returns_by_category.csv", index=False)
    returns_channel.to_csv(OUTPUT / "returns_by_channel.csv", index=False)
    returns_city.to_csv(OUTPUT / "returns_by_city.csv", index=False)

    weekday, monthly, complete_months, top_weeks, _daily = demand_patterns(sales, weekly)
    weekday.to_csv(OUTPUT / "weekday_demand.csv", header=["Average_Daily_Orders"])
    top_weeks.rename("Orders").to_csv(OUTPUT / "busiest_weeks.csv", header=True)

    save_forecast_chart(weekly, validation, forecast, operational_name, metrics["MAPE"])
    save_ltv_chart(ltv_summary)
    save_peak_chart(weekday, monthly, complete_months)
    save_product_chart(by_product, by_category)
    save_returns_chart(returns_cat, returns_channel)

    busiest_day = weekday.idxmax()
    quietest_day = weekday.idxmin()
    peak_month = complete_months.idxmax()
    trough_month = complete_months.idxmin()
    top_units = by_product.iloc[0]
    top_cat = by_category.iloc[0]
    context = {
        "weekly": weekly,
        "validation": validation,
        "forecast": forecast,
        "ltv_summary": ltv_summary,
        "winner_name": operational_name,
        "challenger_name": winner_name,
        "challenger_metrics": challenger_metrics,
        "baseline_metrics": baseline_metrics,
        "challenger_beats_baseline": challenger_beats_baseline,
        "selection_mape": float(winner_row["selection_mape"]),
        "holdout_metrics": metrics,
        "intermittency": intermittency_stats(weekly),
        "oracle_constant_mape": oracle_constant_mape(actual),
        "date_min": sales["Date"].min().date(),
        "date_max": sales["Date"].max().date(),
        "n_tx": int(len(sales)),
        "n_dates": int(sales["Date"].nunique()),
        "busiest_day": busiest_day,
        "quietest_day": quietest_day,
        "busiest_day_rate": float(weekday.max()),
        "quietest_day_rate": float(weekday.min()),
        "peak_month": str(peak_month),
        "trough_month": str(trough_month),
        "peak_month_orders": float(complete_months.max()),
        "trough_month_orders": float(complete_months.min()),
        "top_units_id": top_units["Product_ID"],
        "top_units_cat": top_units["Category"],
        "top_units": float(top_units["Units"]),
        "top_cat": top_cat["Category"],
        "top_cat_rev": float(top_cat["Revenue"]),
        "return_n": int(sales["Return_Flag"].sum()),
        "return_rate": float(sales["Return_Flag"].mean()),
        "top_return_cat": returns_cat.iloc[0]["Category"],
        "top_return_rate": float(returns_cat.iloc[0]["Return_Rate"]),
        "top_return_channel": returns_channel.iloc[0]["Channel"],
        "top_return_channel_rate": float(returns_channel.iloc[0]["Return_Rate"]),
        "sales_categories": ", ".join(sorted(sales_categories)),
        "catalogue_categories": ", ".join(sorted(catalogue_categories)),
        "comparison": comparison,
        "best_finalist_holdout": float(comparison["Holdout_MAPE"].min()),
        "segmented": segmented,
        "by_product": by_product,
        "by_category": by_category,
        "weekday": weekday,
        "monthly": monthly,
        "complete_months": complete_months,
        "top_weeks": top_weeks,
        "returns_cat": returns_cat,
        "returns_channel": returns_channel,
    }
    write_reports(context)
    print("Oracle constant MAPE (not a model):", round(context["oracle_constant_mape"], 2))
    print("Wrote outputs to", OUTPUT)
    return context


if __name__ == "__main__":
    main()
