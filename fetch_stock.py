import finpy_tse as fpy
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
  import jdatetime

  HAS_JDATETIME = True
except ImportError:
  HAS_JDATETIME = False


def parse_jdate(s: str):
  parts = [int(p) for p in str(s).strip().split("-")]
  if len(parts) != 3:
    return None
  return jdatetime.date(parts[0], parts[1], parts[2]) if HAS_JDATETIME else tuple(parts)


def period_return(series: pd.Series, end_idx: int, days_back: int, approx_rows: int):
  """Returns (pct_return, actual_start_date) if enough history exists, else (None, None)."""
  if end_idx <= 0 or len(series) < 2:
    return None, None

  end_label = series.index[end_idx]
  end_val = series.iloc[end_idx]
  if pd.isna(end_val) or end_val == 0:
    return None, None

  start_pos = None
  if HAS_JDATETIME:
    d_end = parse_jdate(end_label)
    d_first = parse_jdate(series.index[0])
    if d_end and d_first:
      # Subtract calendar days in Jalali safely via Gregorian timedelta
      g_target = d_end.togregorian() - pd.Timedelta(days=days_back)
      j_target = jdatetime.date.fromgregorian(date=g_target)
      if j_target < d_first:
        return None, None
      # Find the closest trading date on or before j_target
      candidates = [
          i
          for i, lbl in enumerate(series.index[: end_idx + 1])
          if (d_i := parse_jdate(lbl)) is not None and d_i <= j_target
      ]
      if candidates:
        start_pos = candidates[-1]

  if start_pos is None:
    if end_idx < approx_rows:
      return None, None
    start_pos = end_idx - approx_rows

  start_val = series.iloc[start_pos]
  if pd.isna(start_val) or start_val == 0:
    return None, None

  pct = ((end_val - start_val) / start_val) * 100.0
  return pct, series.index[start_pos]


start = input("Enter the start date (e.g. 1401-01-01): ").strip()
end = input("Enter the end date (e.g. 1403-06-30): ").strip()
stock = input("Enter the stock Name: ").strip()

usd = fpy.Get_USD_RIAL(start_date=start, end_date=end)
df = fpy.Get_Price_History(
    stock=stock,
    start_date=start,
    end_date=end,
    adjust_price=False,
    show_weekday=True,
)

# Normalize index and numeric columns
df = df.copy()
df.index = df.index.astype(str)
df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

usd = usd.copy()
usd.index = usd.index.astype(str)
usd_candidates = [
    c
    for c in usd.columns
    if any(k in str(c).lower() for k in ["close", "price", "usd", "rate", "دلار"])
]
usd_col = (
    usd_candidates[0]
    if usd_candidates
    else usd.select_dtypes(include=np.number).columns[0]
)
usd[usd_col] = pd.to_numeric(usd[usd_col], errors="coerce")

# Align stock and USD on common trading dates
combined = pd.DataFrame({"Close": df["Close"], "USD": usd[usd_col]}).dropna()
combined = combined[combined["USD"] > 0].sort_index()
combined["Price_in_USD"] = combined["Close"] / combined["USD"]

# Calculate returns up to the end of the selected range
last_idx = len(combined) - 1
periods = [
    ("1-Month Return (سود یک ماهه)", 30, 21),
    ("3-Month Return (سود سه ماهه)", 90, 63),
    ("1-Year Return (سود یک ساله)", 365, 252),
]

summary_lines = [
    f"Stock: {stock}  |  Range: {combined.index[0]} -> {combined.index[last_idx]}",
    "-" * 72,
]

for title, cal_days, row_step in periods:
  r_rial, d_rial = period_return(
      combined["Close"], last_idx, cal_days, row_step
  )
  r_usd, d_usd = period_return(
      combined["Price_in_USD"], last_idx, cal_days, row_step
  )
  if r_rial is None:
    summary_lines.append(
        f"{title:<34}: Not enough data in selected range"
    )
  else:
    usd_str = f"{r_usd:+.2f}% (USD)" if r_usd is not None else "N/A"
    summary_lines.append(
        f"{title:<34}: {r_rial:+.2f}% (Rial)  |  {usd_str}   [from {d_rial}]"
    )

# Full DataFrame / selected range return (start -> end)
full_rial = (
    (combined["Close"].iloc[last_idx] - combined["Close"].iloc[0])
    / combined["Close"].iloc[0]
) * 100.0
full_usd = (
    (combined["Price_in_USD"].iloc[last_idx] - combined["Price_in_USD"].iloc[0])
    / combined["Price_in_USD"].iloc[0]
) * 100.0
summary_lines.append(
    f"{'Start-to-End Return (سود کل بازه)':<34}:"
    f" {full_rial:+.2f}% (Rial)  |  {full_usd:+.2f}% (USD)  "
    f" [{combined.index[0]} -> {combined.index[last_idx]}]"
)

# --- Single Page Layout: Two Plots + Summary Panel ---
x = np.arange(len(combined))
dates = combined.index.tolist()
step = max(1, len(dates) // 10)

fig = plt.figure(figsize=(12, 9))
gs = GridSpec(
    3, 1, height_ratios=[1.15, 1.15, 0.85], hspace=0.45, figure=fig
)

# Top plot: Stock Price per Time
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(x, combined["Close"], marker="o", markersize=2.5, linewidth=1.5)
ax1.set_title(f"{stock} Close Price Over Time")
ax1.set_ylabel("Close Price (Rial)")
ax1.set_xticks(x[::step])
ax1.set_xticklabels(dates[::step], rotation=25, ha="right")
ax1.grid(True, linestyle="--", alpha=0.4)

# Middle plot: Stock Price / USD Price per Time
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(
    x,
    combined["Price_in_USD"],
    marker="o",
    markersize=2.5,
    linewidth=1.5,
    color="darkorange",
)
ax2.set_title(f"{stock} Price / USD Over Time")
ax2.set_xlabel("J-Date")
ax2.set_ylabel("Price / USD")
ax2.set_xticks(x[::step])
ax2.set_xticklabels(dates[::step], rotation=25, ha="right")
ax2.grid(True, linestyle="--", alpha=0.4)

# Bottom panel: Return Results on the Same Page
ax_txt = fig.add_subplot(gs[2, 0])
ax_txt.axis("off")
ax_txt.text(
    0.01,
    0.95,
    "\n".join(summary_lines),
    transform=ax_txt.transAxes,
    va="top",
    ha="left",
    fontsize=9.5,
    family="monospace",
    bbox=dict(
        boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"
    ),
)

plt.tight_layout()
plt.show()