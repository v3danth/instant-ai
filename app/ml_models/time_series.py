import pandas as pd
import plotly.graph_objects as go
from dateutil.relativedelta import relativedelta
from prophet import Prophet

from app.data_preparation_ulits.aggregate import aggregate_columns_by_date
from app.data_preparation_ulits.one_hot_encode import apply_one_hot_encoding

# pandas 3 removed the "M" alias for month end.
MONTH_END = "ME"

# Settings for the KPI model; evals/forecast_eval.py backtests them.
PROPHET_CONFIG = {
    "n_changepoints": 100,
    "changepoint_prior_scale": 0.2,
    "seasonality_mode": "multiplicative",
    "yearly_seasonality": True,
    "weekly_seasonality": True,
    # One row per day carries no intra-day cycle to learn; fitting one
    # only adds noise (backtest: 12.3% -> 7.2% monthly WAPE).
    "daily_seasonality": False,
}


def rate_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns whose every value is a proportion (0..1), such as a
    discount. Summing those per day counts orders instead of measuring the
    rate: two orders at 20% would read as 40%."""
    numeric = df.select_dtypes(include="number")
    return [c for c in numeric.columns if numeric[c].dropna().between(0, 1).all()]


def daily_series(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """One row per date: categories become counts, rates are averaged and
    other numbers (amounts such as units or revenue) are summed."""
    df = df.copy()
    df[date_column] = pd.to_datetime(df[date_column])
    rates = rate_columns(df)
    encoded, _ = apply_one_hot_encoding(df.drop(columns=rates))
    daily = aggregate_columns_by_date(encoded, date_column=date_column)
    if not rates:
        return daily
    return daily.merge(df.groupby(date_column)[rates].mean().reset_index(), on=date_column)


def fit_kpi_model(daily: pd.DataFrame, date_column: str, kpi: str, regressors: list) -> Prophet:
    model = Prophet(**PROPHET_CONFIG)
    for regressor in regressors:
        model.add_regressor(regressor)
    return model.fit(prepare_prophet_data(daily.copy(), date_column, kpi, regressors))


def original_and_modified(
    model: Prophet,
    baseline_model: Prophet | None,
    future: pd.DataFrame,
    adjusted: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily forecast as things are and with the user's adjustments.

    Regressors must themselves be forecast, and their error carried straight
    into the KPI (backtest: 15.7% monthly WAPE with them, 7.2% without). So
    the regressor model only supplies the relative effect of an adjustment,
    applied to `baseline_model`, the forecast without regressors. With no
    baseline model both forecasts come from `model` as before.
    """
    as_is = model.predict(future)
    what_if = model.predict(adjusted)
    if baseline_model is None:
        return as_is, what_if
    original = baseline_model.predict(future[["ds"]])
    effect = (what_if["yhat"] / as_is["yhat"].where(as_is["yhat"] != 0)).fillna(1.0)
    return original, original.assign(yhat=original["yhat"] * effect)


def time_series_analysis(
    directory_project: str,
    input_file_path_raw_data_csv: str,
    kpi: str,
    no_of_months,
    date_column: str,
    adjustments: dict,
    regressors: list,
):
    df = pd.read_csv(input_file_path_raw_data_csv)
    df[date_column] = pd.to_datetime(df[date_column])

    start_date = df[date_column].max()
    end_date = start_date + relativedelta(months=no_of_months)
    forecast_periods = (end_date - start_date).days + 30

    daily = daily_series(df, date_column)
    model = fit_kpi_model(daily, date_column, kpi, regressors)
    baseline_model = fit_kpi_model(daily, date_column, kpi, []) if regressors else None
    forecasted_regressors_df = forecast_regressors_for_date_range(
        start_date, end_date, daily, regressors, date_column, forecast_periods
    )
    df_new = adjust_columns(daily, forecasted_regressors_df, adjustments)

    return plot_actual_vs_forecast(
        historical_data=daily,
        forecasted_values_df=forecasted_regressors_df,
        modified_forecast_df=df_new,
        model=model,
        kpi=kpi,
        date_column=date_column,
        past_months=no_of_months,
        forecast_months=no_of_months,
        baseline_model=baseline_model,
    )


def prepare_prophet_data(df, date_column, target_column, regressors):
    """#DATA FOR TRAINING
    df -> Time series data (from Aggragator)
    date_column -> hard code
    target_column -> one KPI (user input)
    regressors -> feature ranking algo
    """
    df[date_column] = pd.to_datetime(df[date_column])

    df_prophet = df[[date_column, target_column]].rename(
        columns={date_column: "ds", target_column: "y"}
    )

    for regressor in regressors:
        if regressor in df.columns:
            df_prophet[regressor] = df[regressor]
        else:
            raise ValueError(f"Regressor '{regressor}' not found in the dataframe.")

    return df_prophet


def forecast_regressors_for_date_range(
    start_date, end_date, training_data, regressors, date_column, forecast_periods=180
):
    """
    date -> user input date
    training_data -> time series data df
    regressors -> feature ranking algo
    forecast_periods -> user input days
    """
    future_regressor_values = {}

    for regressor in regressors:
        df_regressor = training_data[[date_column, regressor]].rename(
            columns={date_column: "ds", regressor: "y"}
        )

        regressor_model = Prophet(changepoint_prior_scale=0.7)
        regressor_model.fit(df_regressor)

        last_date = df_regressor["ds"].max()
        future_regressor = regressor_model.make_future_dataframe(periods=forecast_periods)
        forecast_regressor = regressor_model.predict(future_regressor)

        future_values = forecast_regressor[
            (forecast_regressor["ds"] > last_date)
            & (forecast_regressor["ds"] >= start_date)
            & (forecast_regressor["ds"] <= end_date)
        ][["ds", "yhat"]]

        future_regressor_values[regressor] = future_values.set_index("ds")

    future_df = pd.DataFrame({"ds": pd.date_range(start=start_date, end=end_date)})

    for regressor in regressors:
        regressor_values = future_regressor_values[regressor]

        future_df = future_df.merge(
            regressor_values["yhat"], left_on="ds", right_index=True, how="left"
        )

        future_df[regressor] = future_df["yhat"].fillna(future_df["yhat"].mean())
        future_df = future_df.drop(columns="yhat").rename(columns={regressor: regressor})

    return future_df


def plot_actual_vs_forecast(
    historical_data,
    forecasted_values_df,
    modified_forecast_df,
    model,
    kpi,
    date_column,
    past_months=12,
    forecast_months=12,
    baseline_model=None,
):
    history = historical_data.assign(
        **{date_column: pd.to_datetime(historical_data[date_column])}
    ).set_index(date_column)
    # Whole calendar months: a window counted back from the last day would
    # start with a stub of a few days that plots as a near-zero month.
    last_actual_data = history.resample(MONTH_END).sum().tail(past_months)
    forecast_original, forecast_modified = original_and_modified(
        model, baseline_model, forecasted_values_df, modified_forecast_df
    )
    forecast_original_monthly = forecast_original.set_index("ds")[["yhat"]].resample(MONTH_END).sum()
    forecast_modified_monthly = forecast_modified.set_index("ds")[["yhat"]].resample(MONTH_END).sum()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=last_actual_data.index,
            y=last_actual_data[kpi],
            mode="lines+markers",
            name=f"Actual Revenue (Last {past_months} Months)",
            line=dict(color="green"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_original_monthly.index[:forecast_months],
            y=forecast_original_monthly["yhat"][:forecast_months],
            mode="lines+markers",
            name=f"Forecasted Revenue (Original, Next {forecast_months} Months)",
            line=dict(color="blue"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_modified_monthly.index[:forecast_months],
            y=forecast_modified_monthly["yhat"][:forecast_months],
            mode="lines+markers",
            name=f"Forecasted Revenue (Modified, Next {forecast_months} Months)",
            line=dict(color="red"),
        )
    )
    fig.update_layout(
        title="Revenue Comparison: Actual vs. Forecast (Original & Modified)",
        xaxis_title="Date",
        yaxis_title="Monthly Revenue",
        template="plotly_white",
    )
    return fig


def adjust_columns(df, forecasted_regressors_df, adjustments):
    """
    Adjusts numeric columns in a DataFrame based on given rules.

    - "+23%" increases column values by 23%.
    - "-10%" decreases column values by 10%.
    - "+5" adds 5 to column values.
    - "-2" subtracts 2 from column values.

    Parameters:
    df (pd.DataFrame): Input DataFrame
    adjustments (dict): Column adjustments with percentage/absolute changes

    Returns:
    pd.DataFrame: Updated DataFrame
    """
    df = forecasted_regressors_df.copy()  # renamed from forecasted_values_df

    for col, adjustment in adjustments.items():
        if col not in df.columns:
            print(f"Warning: Column '{col}' not found in DataFrame, skipping.")
            continue

        if isinstance(adjustment, str):
            if adjustment.endswith("%"):
                # Percentage change
                percent_value = float(adjustment.strip("%")) / 100.0
                df[col] = df[col] * (1 + percent_value)
            else:
                # Absolute change
                abs_value = float(adjustment)
                df[col] = df[col] + abs_value

    return df
