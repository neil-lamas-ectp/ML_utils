import plotly.graph_objects as go
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import time
from functools import wraps
from typing import Any
from datetime import datetime


def timeit(func):
    """Decorator to measure execution time of a function."""

    @wraps(func)  # Preserves function metadata (name, docstring, etc.)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)  # Call the original function
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        time_str = format_time(elapsed)
        print(f"Time taken by {func.__name__}: {time_str}")        
        return result
    return wrapper


def get_dist_to_next_month_and_quarter(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    debug_dir: Path,
) -> pd.DataFrame:
    """Return calendar-day distances to the next month and quarter starts."""
    next_month = map_first_day_tenor(
        start_date=start_date,
        end_date=end_date,
        tenor="m+1",
        margin_days_roll=0,
        debug_dir=debug_dir,
    )
    next_quarter = map_first_day_tenor(
        start_date=start_date,
        end_date=end_date,
        tenor="q+1",
        margin_days_roll=0,
        debug_dir=debug_dir,
    )

    return pd.DataFrame({
        "DAYS_TO_NEXT_MONTH": (next_month - next_month.index.to_series()).dt.days,
        "DAYS_TO_NEXT_QUARTER": (next_quarter - next_quarter.index.to_series()).dt.days,
    })


def make_rel_tenor(
    df: pd.DataFrame,
    rel_tenors: list[str],
    rolling_offset: int,
    value_col: str,
    debug_dir: Path,
    is_debug: bool = True,
) -> pd.DataFrame:
    """
    For each date, map the absolute period to a relative tenor.

    `df` contains long-form `date`, `period`, and `value_col` data. Returns a
    date-indexed DataFrame with relative tenors as columns and matching values.
    """
    df = df.copy()

    start_date = pd.Timestamp(df["date"].min())
    end_date = pd.Timestamp(df["date"].max())

    # init tenor and ensures type for future data storing
    df["tenor"] = pd.Series(pd.NA, index=df.index, dtype="string")

    for tenor in rel_tenors:
        tenor_periods = map_tenor_period(
            start_date,
            end_date,
            tenor,
            rolling_offset,
            debug_dir,
            is_debug,
        )
        mask = df["period"].eq(df["date"].map(tenor_periods))
        df.loc[mask, "tenor"] = tenor

    res = (
        df.dropna(subset=["tenor"])
        .drop_duplicates(["date", "tenor"])
        .pivot(index="date", columns="tenor", values=value_col)
        .sort_index()
    )

    return res


def reindex_ffill(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    return data.reindex(
        pd.date_range(data.index.min(), data.index.max())
    ).ffill()


def shift_non_nan(s: pd.Series, i: int) -> pd.Series:
    s_clean = s.dropna()
    shifted = s_clean.shift(i)
    return shifted.reindex(s.index)


def shift_non_nan_df(df: pd.DataFrame, i: int) -> pd.DataFrame:
    return df.apply(shift_non_nan, i=i)


def dicts_equal_ignore_keys(d1, d2, ignore_keys):
    f1 = {k: v for k, v in d1.items() if k not in ignore_keys}
    f2 = {k: v for k, v in d2.items() if k not in ignore_keys}
    return f1 == f2


def dicts_equal_spec_keys(d1, d2, keys):
    f1 = {k: v for k, v in d1.items() if k in keys}
    f2 = {k: v for k, v in d2.items() if k in keys}
    return f1 == f2


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Compute the symmetric Mean Absolute Percentage Error (sMAPE) to avoid division by zero which can happen with relative error
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    return np.abs(y_true - y_pred) / np.maximum((np.abs(y_true) + np.abs(y_pred)) / 2, 1e-8) * 100


# def create_new_dir(dir, base_name):
#     i = 0
#     while True:
#         new_path = dir / f"{base_name}_{i}"
#         if not new_path.exists():
#             break
#         i += 1
#         # Check if directory is empty
#         if new_path.exists() and not any(new_path.iterdir()):
#             break  # Directory exists but is empty        
#     Path(new_path).mkdir(exist_ok=True)
#     return new_path


def create_new_dir(dir, base_name, extra="") -> Path:
    dir = Path(dir)
    dir.mkdir(exist_ok=True, parents=True)  # make sure base dir exists
    
    # Find all existing dirs starting with base_name
    existing = [d for d in dir.iterdir() if d.is_dir() and d.name.startswith(base_name + "_")]

    # Extract experiment numbers
    nums = []
    for d in existing:
        try:
            # Expect format: base_name_extra_i or base_name_i
            parts = d.name.split("_")
            num = int(parts[-1])  # last part is the counter
            nums.append(num)
        except ValueError:
            pass  # skip if last part isn't an integer

    i = max(nums) + 1 if nums else 0

    # Build new folder name
    if extra:
        new_name = f"{base_name}_{extra}_{i}"
    else:
        new_name = f"{base_name}_{i}"

    new_path = dir / new_name
    new_path.mkdir(exist_ok=True)
    
    return new_path


def create_new_filename(dir, base_name, extension):
    i = 0
    while True:
        new_path = dir / f"{base_name}_{i}.{extension}"
        if not new_path.exists():
            break
        i += 1
    return new_path


def convert_to_polars_date(date_val):
    """Convert any date type to Polars Date."""
    if isinstance(date_val, pd.Timestamp):
        return date_val.date()  # Returns datetime.date
    elif isinstance(date_val, np.datetime64):
        return pd.Timestamp(date_val).date()
    elif isinstance(date_val, str):
        return pd.to_datetime(date_val).date()
    elif isinstance(date_val, datetime):
        return date_val.date()
    else:
        return date_val
        

def format_time(elapsed) -> str:
    # Format time with appropriate units
    if elapsed < 60:
        time_str = f"{elapsed:.3f} seconds"
    elif elapsed < 3600:
        minutes = int(elapsed // 60)
        seconds = elapsed % 60
        time_str = f"{minutes}m {seconds:.1f}s"
    else:
        hours = int(elapsed // 3600)
        minutes = int((elapsed % 3600) // 60)
        seconds = elapsed % 60
        time_str = f"{hours}h {minutes}m {seconds:.1f}s"
    return time_str


def parse_relative_tenor(tenor: str) -> tuple[str, int]:
    """Parse relative tenors such as M+0, M+1, Q+2, and Y+1."""
    tenor = tenor.strip().upper()
    if len(tenor) < 2:
        raise ValueError(f"Invalid relative tenor: {tenor}")

    tenor_type = tenor[0]
    if tenor_type not in "MQY":
        raise ValueError(f"Invalid relative tenor type: {tenor_type}")

    offset_text = tenor[1:].replace(" ", "")
    if not offset_text.startswith("+") or not offset_text[1:].isdigit():
        raise ValueError(f"Relative tenor must use an explicit + offset: {tenor}")
    offset = int(offset_text[1:])

    return tenor_type, offset



def _load_baltic_exchange_holidays(year) -> pd.DatetimeIndex:
    calendar_path = Path(__file__).resolve().parent / "data" / f"{year}_baltic_exchange_calendar.csv"
    if not calendar_path.is_file():
        raise FileNotFoundError(f"Baltic Exchange calendar not found: {calendar_path}")

    calendar = pd.read_csv(calendar_path)
    required_columns = {"start", "end"}
    missing_columns = required_columns.difference(calendar.columns)
    if missing_columns:
        raise ValueError(
            f"Calendar must contain {sorted(required_columns)} columns: {calendar_path}"
        )

    holiday_dates = []
    for start, end in zip(calendar["start"], calendar["end"]):
        holiday_dates.extend(pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D"))

    return pd.DatetimeIndex(holiday_dates).drop_duplicates()


def _shift_baltic_bdays(date: pd.Timestamp, periods: int, holidays: pd.DatetimeIndex) -> pd.Timestamp:
    cursor = date.normalize()
    direction = 1 if periods >= 0 else -1
    remaining = abs(periods)

    while remaining:
        cursor += pd.Timedelta(days=direction)
        if cursor.weekday() < 5 and cursor not in holidays:
            remaining -= 1

    year_holidays = holidays[holidays.year == cursor.year].sort_values()
    holiday_groups = []
    for holiday in year_holidays:
        if not holiday_groups or holiday - holiday_groups[-1][-1] > pd.Timedelta(days=1):
            holiday_groups.append([holiday])
        else:
            holiday_groups[-1].append(holiday)

    if holiday_groups:
        first_holiday = holiday_groups[-1][0]
        rollover = first_holiday - pd.Timedelta(days=1)
        while rollover.weekday() >= 5 or rollover in holidays:
            rollover -= pd.Timedelta(days=1)

        rollover = rollover.normalize()
        if rollover.year == cursor.year and cursor >= rollover:
            return pd.Timestamp(cursor.year + 1, 1, 1)

    return cursor


def map_first_day_tenor(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    tenor: str,
    margin_days_roll: int,
    debug_dir: Path,
    is_debug: bool = False,
) -> pd.Series:
    """
    Map a relative tenor to the first day of the active period.

    Examples:
        - M+0, roll=0 on 29 Sep 2026 gives 01 Sep 2026
        - M+0, roll=0 on 30 Sep 2026 gives 01 Oct 2026        
        - M+0, roll=1 on 29 Sep 2026 gives 01 Oct 2026
        - M+1, roll=1 on 23 Dec 2026 gives 01 Feb 2027
        - Q+1, roll=5 on 7 Jan 2026 gives 01 Apr 2026
    """
    tenor_type, n = parse_relative_tenor(tenor)
    
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    if start > end:
        raise ValueError("start_date must be on or before end_date")

    baltic_holidays = pd.DatetimeIndex([
        holiday
        for year in range(start.year, end.year + 1)
        for holiday in _load_baltic_exchange_holidays(year)
    ]).drop_duplicates()

    calendar_days = pd.date_range(start, end, freq="B")
    days = calendar_days[~calendar_days.isin(baltic_holidays)]
    days_shifted = pd.DatetimeIndex([
        _shift_baltic_bdays(date, margin_days_roll, baltic_holidays)
        for date in days
    ])

    days_shifted = pd.DatetimeIndex(days_shifted)

    values = []

    for d in days_shifted:
        if tenor_type == "M":
            value = pd.Timestamp(d.year, d.month, 1) + pd.DateOffset(months=n)
        elif tenor_type == "Q":
            quarter_month = 3 * ((d.month - 1) // 3) + 1
            value = pd.Timestamp(d.year, quarter_month, 1) + pd.DateOffset(months=3 * n)
        else:
            value = pd.Timestamp(d.year + n, 1, 1)

        values.append(value)
    
    mapped = pd.Series(values, index=days, dtype="datetime64[ns]")

    full_calendar = pd.date_range(start, end, freq="D")
    mapped = mapped.reindex(full_calendar).ffill()

    # Debugging: Save the mapped tenor periods to a CSV for inspection
    if is_debug:
        tenor_mapping_dir = debug_dir / "tenor_period_mapping"
        tenor_mapping_dir.mkdir(parents=True, exist_ok=True)
        mapped.to_csv(
            tenor_mapping_dir / f"{tenor}_roll{margin_days_roll}_mapped_periods.csv",
            header=["period"],
        )

    return mapped


def map_tenor_period(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    tenor: str,
    margin_days_roll: int,
    debug_dir: Path,
    is_debug: bool = False,
) -> pd.Series:
    """
    Rolling with first day of tenor accounting for days where BPI index is published (weekdays - Baltic holidays)
    For instance, 
        - M+2 on 04 Jan 2000 will have value 01 March 2000,
        - Q+1 on 7th Jan 2026 will give 01 April 2026,
        - Y+1 on 22nd of April 2025 will give 01-01-2026
    """
    first_day_tenor = map_first_day_tenor(start_date, end_date, tenor, margin_days_roll, debug_dir, is_debug)
    series=first_day_tenor.copy()

    tenor_type, _ = parse_relative_tenor(tenor)
    if tenor_type == 'M':
        series = first_day_tenor.dt.strftime('%b %y')
    elif tenor_type == 'Q':
        series = 'Q' + first_day_tenor.dt.quarter.astype(str) + ' ' + first_day_tenor.dt.strftime('%y')
    elif tenor_type == 'Y':
        series = 'Cal ' + first_day_tenor.dt.strftime('%y')

    return series


def period_to_months(tenor: str):
    tenor = tenor.strip()
    
    # Extract year (assume 2-digit -> 20xx)
    year = int(tenor.split()[-1])
    if year < 0 or year > 99:
        raise ValueError(f"Invalid year in tenor: {tenor}")    
    year += 2000

    # Month mapping
    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
        "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
        "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
    }
    
    # --- Case 1: Calendar ---
    if tenor.startswith("Cal"):
        return [
            pd.Timestamp(year=year, month=m, day=1).strftime("%b%y")
            for m in range(1, 13)
        ]

    # --- Case 2: Quarter ---
    elif tenor.startswith("Q"):
        q = int(tenor[1])
        start_month = 3 * (q - 1) + 1
        return [
            pd.Timestamp(year=year, month=m, day=1).strftime("%b%y")
            for m in range(start_month, start_month + 3)
        ]

    # --- Case 3: Single month ---
    month_str = tenor[:3]
    if month_str in month_map:
        m = month_map[month_str]
        return [
            pd.Timestamp(year=year, month=m, day=1).strftime("%b%y")
        ]

    raise ValueError(f"Unrecognized period format: {tenor}")


def rolling_frontward_eff_ewm(
        series: pd.Series, 
        span: int, 
        m: int = 0, 
        n: int = 0,
        min_win_ratio: int = 1
    ) -> pd.Series:
    """
    Forward-looking EWM over next n valid points starting from the m-th next,
    with weights decaying according to index distance.
    
    series: pd.Series (can contain NaNs)
    n: number of valid points to include (default 0 = all future points)
    m: start from m-th next valid point (1-based)
    span: EWM span to control decay
    """
    min_win = n // min_win_ratio

    if n == 0:
        n = len(series)

    arr = series.to_numpy(dtype=float)
    result = np.full_like(arr, np.nan)
    alpha = 2 / (span + 1)

    valid_idx = series.index[~series.isna()]

    for t_pos, t in enumerate(series.index):
        # All future valid indices
        future_idx = valid_idx[valid_idx >= t]

        start_idx = m
        if len(future_idx) >= start_idx + 1 + min_win:
            end_idx = min(start_idx + n, len(future_idx))
            selected_idx = future_idx[start_idx:end_idx]
            selected_values = series.loc[selected_idx].to_numpy()

            # Compute distances according to index
            if pd.api.types.is_datetime64_any_dtype(series.index):
                distances = (selected_idx - t) / pd.Timedelta(days=1)
            elif pd.api.types.is_numeric_dtype(series.index):
                distances = selected_idx - t
            else:
                raise TypeError(f"Unsupported index type: {series.index.dtype}")

            # decay weights
            weights = (1 - alpha) ** distances

            result[t_pos] = np.sum(weights * selected_values) / np.sum(weights)

    return pd.Series(result, index=series.index)


def rolling_frontward_ewm(series: pd.Series, span: int) -> pd.Series:
    return series[::-1].ewm(span=span).mean()[::-1]


def rolling_frontward_nan_mean(series: pd.Series, start: int, end: int) -> pd.Series:
    """
    Forward-looking mean for a pandas Series: mean of series[t+start : t+end+1] for each t.
    NaN values are ignored (weight zero). Last indices naturally become NaN.
    """
    arr = series.to_numpy(dtype=float).reshape(-1)
    windows = np.lib.stride_tricks.sliding_window_view(arr[start:], end - start + 1)        
    lookahead_mean = np.full(len(arr), np.nan, dtype=float)
    lookahead_mean[:len(windows)] = np.nanmean(windows, axis=1)  # ignores NaNs
    
    return pd.Series(lookahead_mean, index=series.index)


def rolling_frontward_eff_mean(
        series: pd.Series, 
        n: int, 
        is_ret_log: bool,
        m: int=0,
        min_win_ratio: int = 1,
    ) -> tuple[pd.Series, pd.Series]:
    """
    For each time t, take the n next available (non-NaN) points
    starting from the m-th next non-NaN point.
    For example: m=1, n=3 on Thursday will return [Friday, Monday, Tuesday]
    
    series: 1D array-like (can contain NaNs)
    n: number of points to average
    m: start from the m-th next non-NaN point
    """
    min_win = n // min_win_ratio

    arr = np.asarray(series, dtype=float).flatten()
							 
    y_values = []
    y_indices = []
    y_estimate_values = []
    y_estimate_indices = []

    # Indices of non-NaN values
    valid_idx = np.where(~np.isnan(arr))[0]

    for t in range(len(arr)):
        # Indices after current time
        future_idx = valid_idx[valid_idx >= t]

        # Start from m-th future non-NaN point
        start_idx = m

        # Full window with n next values
        if len(future_idx) >= start_idx + 1 + min_win:
            end_idx = min(start_idx + n, len(future_idx))
            selected_idx = future_idx[start_idx:end_idx]

            if is_ret_log:
                value = np.nansum(arr[selected_idx])
            else:
                value = np.nanmean(arr[selected_idx])

            y_indices.append(series.index[t])
            y_values.append(value)

        # Filling window for the last observations where fewer than n values remain
        else:
            selected_idx = future_idx[start_idx:]

            if len(selected_idx) > 0:
                if is_ret_log:
                    value = np.nansum(arr[selected_idx])
                else:
                    value = np.nanmean(arr[selected_idx])

                y_estimate_indices.append(series.index[t])
                y_estimate_values.append(value)

    y = pd.Series(y_values, index=y_indices, dtype=float)
    y_estimate_end = pd.Series(
        y_estimate_values,
        index=y_estimate_indices,
        dtype=float,
    )

    return y, y_estimate_end


def z_score(x):
    return (x - np.mean(x)) / np.std(x)


def normalize_to_one(series):
    return series / series.abs().max()


def rolling_normalize(df, window=252):
    return df / df.abs().rolling(window, min_periods=1).max()


"""
PLOTING FUNCTIONS
"""

def _format_time_axis(ax, maxticks=15):
    """
    Apply common formatting for time series x-axis.
    """
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=maxticks))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    ax.grid(True, alpha=0.7)


def _shade_missing_business_days(ax, series, alpha_missing=0.2):
    """
    Shade missing business days (NaNs) on the given axis.
    """
    import pandas as pd
    
    series = series.squeeze()
    cal_date_range = pd.date_range(series.index.min(), series.index.max(), freq='B')
    
    nan_mask = series.isna() & series.index.isin(cal_date_range)
    
    for dt in series.index[nan_mask]:
        ax.axvspan(dt, dt + pd.Timedelta(days=1), color='red', alpha=alpha_missing, zorder=0)


def plot_series(
        series, 
        filename, 
        title=None, 
        is_show_missing=True,
        maxticks=15, 
        marker_size=2, 
        alpha_missing=0.2,
        start="2024-01-01",
    ):
    """
    Plots a single time series (pandas Series) and saves to file.
    Highlights missing business days as a semi-transparent red region.
    """
    series = series.squeeze()
    
    fig, ax = plt.subplots(figsize=(10,5))
    
    series_trunc = series.loc[start:].dropna()
    series_trunc = series_trunc.squeeze()

    ax.plot(series_trunc.index, series_trunc.values, marker='o', linestyle='-', markersize=marker_size)
    
    if is_show_missing:
        _shade_missing_business_days(ax, series_trunc, alpha_missing)
        ax.axvspan(
            series_trunc.index.min(),
            series_trunc.index.min(),
            color="red",
            alpha=alpha_missing,
            label="Missing B-days",
        )

    if title:
        ax.set_title(title)
    
    _format_time_axis(ax, maxticks=maxticks)
    
    fig.savefig(filename, bbox_inches='tight')
    plt.close(fig)


def plot_multiple_series(
        series_list, 
        filename, 
        title=None, 
        is_show_missing=True, 
        marker_size=2, 
        alpha_missing=0.2,
        start="2024-01-01",
    ):
    """
    Plots multiple time series (pandas Series) on the same figure and saves to file.
    series_list: list of (series, label) tuples
    """
    
    fig, ax = plt.subplots(figsize=(10,5))

    for i, (series, label) in enumerate(series_list):
        series_trunc = series.loc[start:].dropna()
        series_trunc = series_trunc.squeeze()
        
        ax.plot(series_trunc.index, series_trunc.values, label=label, marker='o', linestyle='-', markersize=marker_size)
        
        if is_show_missing:
            _shade_missing_business_days(ax, series_trunc, alpha_missing)
    
    # Make missing days legend
    if is_show_missing:
        ax.axvspan(
            series_trunc.index.min(),
            series_trunc.index.min(),
            color="red",
            alpha=alpha_missing,
            label="Missing B-days",
        )

    if title:
        ax.set_title(title)
    
    if any(label for _, label in series_list):
        ax.legend()
    
    _format_time_axis(ax)
    
    fig.savefig(filename, bbox_inches='tight')
    plt.close(fig)


# def plot_with_signals(adj_prices, ema, signal, column, output_dir):
#     price = adj_prices[column]
#     ema_col = ema[column]
#     sig = signal[column]

#     plt.figure(figsize=(12, 6))
    
#     # price
#     plt.plot(price.index, price.values, label="Price")

#     # EMA
#     plt.plot(ema_col.index, ema_col.values, linestyle="--", label="EMA (20)")

#     # upward crosses (green X)
#     up = sig == 1
#     plt.scatter(
#         price.index[up],
#         price[up],
#         marker='x',
#         s=100,
#         color='green',
#         label='Bullish cross'
#     )

#     # downward crosses (red X)
#     down = sig == -1
#     plt.scatter(
#         price.index[down],
#         price[down],
#         marker='x',
#         s=100,
#         color='red',
#         label='Bearish cross'
#     )

#     plt.title(f"{column} - Price with EMA Cross Signals")
#     plt.legend()
#     plt.grid(True)

#     file_path = output_dir + f"/figs/{column}_ema.svg"

#     plt.savefig(file_path, bbox_inches="tight")
#     plt.close()


def align_yaxis_zero(ax1, ax2, pad_frac=0.2):
    y1min, y1max = ax1.get_ylim()
    y2min, y2max = ax2.get_ylim()

    def zero_frac(ymin, ymax):
        return (0 - ymin) / (ymax - ymin)

    z1 = zero_frac(y1min, y1max)

    span2 = y2max - y2min
    new_y2min = 0 - z1 * span2
    new_y2max = new_y2min + span2

    # add whitespace padding (key fix)
    pad = pad_frac * (new_y2max - new_y2min)

    ax2.set_ylim(new_y2min - pad, new_y2max + pad)


def save_interactive_plot(
    df,
    cfg,
    out_name,
    x_col,
    y_col,
    z_col,
    color_col = None,
    title="Interactive 3D Plot",
    special_last_y=None,
):
    
    """
    df: pandas DataFrame
    x_col, y_col: categorical or numeric
    z_col: numeric
    """

    xs_raw = df[x_col].tolist()
    ys_raw = df[y_col].tolist()
    zs = df[z_col].tolist()

    # ============================================================
    # SAFE AXIS ENCODER
    # ============================================================
    def encode_axis(vals, special_last=None):
        vals = list(vals)

        numeric = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        categorical = [v for v in vals if v not in numeric]

        numeric_sorted = sorted(set(numeric))
        categorical_sorted = sorted(set(categorical), key=str)

        ordered = numeric_sorted

        if special_last:
            ordered += [v for v in categorical_sorted if v not in special_last]
            ordered += [v for v in special_last if v in categorical_sorted]
        else:
            ordered += categorical_sorted

        mp = {v: i for i, v in enumerate(ordered)}
        return [mp[v] for v in vals], ordered

    # ============================================================
    # ENCODE AXES
    # ============================================================
    xs, x_ticks = encode_axis(xs_raw)
    ys, y_ticks = encode_axis(ys_raw, special_last=special_last_y)

    # ============================================================
    # PLOT
    # ============================================================
    data: list[Any] = []

    xs = np.array(xs)
    ys = np.array(ys)
    zs = np.array(zs)

    if color_col is not None:
        if isinstance(color_col, list):
            color_vals = df[color_col].astype(str).agg(" | ".join, axis=1)
        else:
            color_vals = df[color_col].astype(str)
        # color_vals = df[color_col].astype(str).tolist()
        unique_vals = sorted(set(color_vals), key=str)

        for v in unique_vals:
            mask = df[color_col].astype(str) == v

            data.append(
                go.Scatter3d(
                    x=xs[mask],
                    y=ys[mask],
                    z=zs[mask],
                    mode="markers",
                    name=str(v),
                    marker=dict(size=5),
                )
            )
    else:
        data = [
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="markers",
                marker=dict(
                    size=5,
                    color=zs,
                    colorscale="Viridis",
                    opacity=0.8,
                ),
            )
        ]

    # Add 0 flat surface
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    plane = go.Mesh3d(
        x=[x_min, x_max, x_max, x_min],
        y=[y_min, y_min, y_max, y_max],
        z=[0, 0, 0, 0],
        color="lightgray",
        opacity=0.5,
        name="Sharpe = 0",
    )

    data.append(plane)

    fig = go.Figure(data=data)

    # ============================================================
    # AXES
    # ============================================================
    x_label = x_col
    y_label = y_col
    z_label = z_col
    scene = {
        "xaxis": {"title": x_label},
        "yaxis": {"title": y_label},
        "zaxis": {"title": z_label},
    }

    if x_ticks is not None:
        scene["xaxis"].update(
            tickvals=list(range(len(x_ticks))),
            ticktext=x_ticks,
        )

    if y_ticks is not None:
        scene["yaxis"].update(
            tickvals=list(range(len(y_ticks))),
            ticktext=y_ticks,
        )

    fig.update_layout(scene=scene, title=title)

    # ============================================================
    # SAVE
    # ============================================================
    parts = out_name.rsplit(".", 1)
    suffix = f"_{x_col}_{y_col}"
    if color_col is not None:
        suffix += f"_{color_col}"
    base = parts[0]
    ext = parts[1] if len(parts) > 1 else ""
    filename = f"{base}{suffix}.{ext}" if ext else f"{base}{suffix}"

    out_path = cfg.fig_dir / filename
    fig.write_html(out_path)

    print(f"Saved interactive plot: {out_path}")