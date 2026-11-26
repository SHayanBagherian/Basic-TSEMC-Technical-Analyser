import os
import pickle
import sqlite3
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import pandas as pd
import numpy as np
import finpy_tse as fpy
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import jdatetime

DB_FILE = "portfolio_v2.db"
CACHE_FILE = "price_cache_v2.pkl"
TRADING_DAYS_PER_YEAR = 240.0


def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            trade_type TEXT NOT NULL, -- 'BUY' or 'SELL'
            quantity INTEGER NOT NULL,
            total_amount REAL NOT NULL,
            trade_date TEXT NOT NULL    -- YYYY-MM-DD
        )
    """)
    conn.commit()
    conn.close()


def shift_jalali_month(year: int, month: int, delta_months: int) -> tuple[int, int]:
    total_months = (year * 12 + (month - 1)) + delta_months
    new_year = total_months // 12
    new_month = (total_months % 12) + 1
    return new_year, new_month


def shift_jalali_days(date_str: str, delta_days: int) -> str:
    try:
        y, m, d = map(int, date_str.split("-"))
        jd = jdatetime.date(y, m, d) + jdatetime.timedelta(days=delta_days)
        return jd.strftime("%Y-%m-%d")
    except Exception:
        return date_str


def get_period_ranges(today_j: jdatetime.date) -> dict[str, tuple[str, str]]:
    today_str = today_j.strftime("%Y-%m-%d")

    cur_start = jdatetime.date(today_j.year, today_j.month, 1).strftime("%Y-%m-%d")

    p1_y, p1_m = shift_jalali_month(today_j.year, today_j.month, -1)
    p1_start = jdatetime.date(p1_y, p1_m, 1).strftime("%Y-%m-%d")
    p1_end = cur_start

    p2_y, p2_m = shift_jalali_month(today_j.year, today_j.month, -2)
    p2_start = jdatetime.date(p2_y, p2_m, 1).strftime("%Y-%m-%d")
    p2_end = p1_start

    p3_y, p3_m = shift_jalali_month(today_j.year, today_j.month, -3)
    p3_start = jdatetime.date(p3_y, p3_m, 1).strftime("%Y-%m-%d")
    p3_end = p2_start

    year_start = jdatetime.date(today_j.year, 1, 1).strftime("%Y-%m-%d")

    return {
        "این ماه": (cur_start, today_str),
        "ماه قبل": (p1_start, p1_end),
        "دو ماه پیش": (p2_start, p2_end),
        "سه ماه پیش": (p3_start, p3_end),
        "امسال": (year_start, today_str),
    }


class FastTSEPortfolioApp:
    def __init__(self, root):
        self.root = root
        self.root.title("پرتفوی سریع بورس ایران")
        self.root.geometry("1360x840")

        self.today_j_date = jdatetime.date.today()
        self.today_jalali = self.today_j_date.strftime("%Y-%m-%d")
        self.cache_lock = threading.Lock()
        self.price_cache = self.load_disk_cache()
        self.is_busy = False
        self.is_analysis_busy = False
        self.latest_export_df = pd.DataFrame()
        self.latest_report_data = None
        self.current_holdings_qty = {}

        self.setup_ui()
        self.load_trades()
        self._update_analysis_controls_visibility()

        self.root.after(100, lambda: self.start_refresh(force_download=False))

    def load_disk_cache(self):
        if os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE, "rb") as f:
                    data = pickle.load(f)
                    if isinstance(data, dict):
                        return data
            except Exception:
                return {}
        return {}

    def save_disk_cache(self):
        try:
            with self.cache_lock:
                with open(CACHE_FILE, "wb") as f:
                    pickle.dump(self.price_cache, f)
        except Exception:
            pass

    def _download_raw_history(self, symbol: str, start_date: str, end_date: str) -> pd.Series:
        if start_date > end_date:
            return pd.Series(dtype=float)
        try:
            df = fpy.Get_Price_History(
                stock=symbol,
                start_date=start_date,
                end_date=end_date,
                ignore_date=False,
                adjust_price=True,
                show_weekday=False,
                double_date=False
            )
            if df is not None and not df.empty:
                df = df.reset_index()
                date_col = "J-Date" if "J-Date" in df.columns else df.columns[0]
                price_col = "Close" if "Close" in df.columns else "Final"
                s = df.set_index(date_col)[price_col].astype(float).sort_index()
                s = s[~s.index.duplicated(keep="last")]
                return s
        except Exception as e:
            print(f"خطا در دریافت {symbol} ({start_date} تا {end_date}): {e}")
        return pd.Series(dtype=float)

    def get_symbol_series(self, symbol: str, start_date: str, end_date: str, force_download: bool = False) -> pd.Series:
        symbol = symbol.strip()
        if not symbol:
            return pd.Series(dtype=float)

        with self.cache_lock:
            entry = self.price_cache.get(symbol)

        if force_download or entry is None or entry.get("series") is None or entry["series"].empty:
            s_new = self._download_raw_history(symbol, start_date, end_date)
            if not s_new.empty:
                with self.cache_lock:
                    self.price_cache[symbol] = {
                        "min_req": start_date,
                        "max_req": end_date,
                        "series": s_new,
                    }
                self.save_disk_cache()
                return s_new[(s_new.index >= start_date) & (s_new.index <= end_date)]
            return pd.Series(dtype=float)

        cached_s: pd.Series = entry["series"]
        cached_min: str = entry.get("min_req", cached_s.index.min())
        cached_max: str = entry.get("max_req", cached_s.index.max())

        parts = [cached_s]
        updated = False
        new_min = cached_min
        new_max = cached_max

        if start_date < cached_min:
            left_end = shift_jalali_days(cached_min, -1)
            if start_date <= left_end:
                s_left = self._download_raw_history(symbol, start_date, left_end)
                if not s_left.empty:
                    parts.append(s_left)
            new_min = start_date
            updated = True

        if end_date > cached_max:
            right_start = shift_jalali_days(cached_max, 1)
            if right_start <= end_date:
                s_right = self._download_raw_history(symbol, right_start, end_date)
                if not s_right.empty:
                    parts.append(s_right)
            new_max = end_date
            updated = True

        if updated:
            merged = pd.concat(parts).sort_index()
            merged = merged[~merged.index.duplicated(keep="last")]
            with self.cache_lock:
                self.price_cache[symbol] = {
                    "min_req": new_min,
                    "max_req": new_max,
                    "series": merged,
                }
            self.save_disk_cache()
            cached_s = merged

        return cached_s[(cached_s.index >= start_date) & (cached_s.index <= end_date)]

    def setup_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        self.tab_portfolio = ttk.Frame(self.notebook)
        self.tab_report = ttk.Frame(self.notebook)
        self.tab_analysis = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_portfolio, text="پورتفوی")
        self.notebook.add(self.tab_report, text="گزارش مالی")
        self.notebook.add(self.tab_analysis, text="تحلیل")

        self._build_portfolio_tab()
        self._build_report_tab()
        self._build_analysis_tab()

    def _build_portfolio_tab(self):
        right_frame = ttk.Frame(self.tab_portfolio, padding=8)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)

        input_group = ttk.LabelFrame(right_frame, text="ثبت خرید / فروش", padding=8)
        input_group.pack(fill=tk.X, pady=4)

        ttk.Label(input_group, text="نماد:").grid(row=0, column=1, sticky=tk.E, pady=2)
        self.entry_symbol = ttk.Entry(input_group, width=18, justify="right")
        self.entry_symbol.grid(row=0, column=0, pady=2)

        ttk.Label(input_group, text="نوع:").grid(row=1, column=1, sticky=tk.E, pady=2)
        self.combo_type = ttk.Combobox(input_group, values=["خرید", "فروش"], width=15, state="readonly", justify="right")
        self.combo_type.current(0)
        self.combo_type.grid(row=1, column=0, pady=2)

        ttk.Label(input_group, text="تعداد:").grid(row=2, column=1, sticky=tk.E, pady=2)
        self.entry_qty = ttk.Entry(input_group, width=18)
        self.entry_qty.grid(row=2, column=0, pady=2)

        ttk.Label(input_group, text="مبلغ کل (با کارمزد):").grid(row=3, column=1, sticky=tk.E, pady=2)
        self.entry_total = ttk.Entry(input_group, width=18)
        self.entry_total.grid(row=3, column=0, pady=2)

        ttk.Label(input_group, text="تاریخ (YYYY-MM-DD):").grid(row=4, column=1, sticky=tk.E, pady=2)
        self.entry_date = ttk.Entry(input_group, width=18)
        self.entry_date.insert(0, self.today_jalali)
        self.entry_date.grid(row=4, column=0, pady=2)

        ttk.Button(input_group, text="ثبت معامله", command=self.add_trade).grid(
            row=5, column=0, columnspan=2, pady=5, sticky=tk.EW
        )

        holdings_group = ttk.LabelFrame(right_frame, text="پورتفوی (موجودی فعلی)", padding=4)
        holdings_group.pack(fill=tk.X, pady=4)

        h_cols = ("pnl", "mkt_val", "last_px", "avg_px", "qty", "symbol")
        self.holdings_tree = ttk.Treeview(holdings_group, columns=h_cols, show="headings", height=6)
        h_headers = {
            "symbol": "نماد",
            "qty": "تعداد",
            "avg_px": "میانگین خرید",
            "last_px": "آخرین قیمت",
            "mkt_val": "ارزش بازار",
            "pnl": "سود/زیان",
        }
        h_widths = [82, 72, 66, 62, 54, 48]
        for col, w in zip(h_cols, h_widths):
            self.holdings_tree.heading(col, text=h_headers[col])
            self.holdings_tree.column(col, width=w, anchor=tk.CENTER)
        self.holdings_tree.pack(fill=tk.X)

        list_group = ttk.LabelFrame(right_frame, text="معاملات ثبت‌شده", padding=4)
        list_group.pack(fill=tk.BOTH, expand=True, pady=4)

        cols = ("date", "unit", "total", "qty", "type", "symbol", "id")
        self.tree = ttk.Treeview(list_group, columns=cols, show="headings", height=9)
        headers = {
            "id": "کد", "symbol": "نماد", "type": "نوع", "qty": "تعداد",
            "total": "مبلغ کل", "unit": "فی", "date": "تاریخ"
        }
        widths = [68, 58, 72, 46, 36, 52, 26]
        for col, w in zip(cols, widths):
            self.tree.heading(col, text=headers[col])
            self.tree.column(col, width=w, anchor=tk.CENTER)
        self.tree.pack(fill=tk.BOTH, expand=True)

        ttk.Button(list_group, text="حذف ردیف انتخابی", command=self.delete_trade).pack(fill=tk.X, pady=4)

        left_frame = ttk.Frame(self.tab_portfolio, padding=8)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        control_bar = ttk.LabelFrame(left_frame, text="بازه زمانی، نماد و خروجی", padding=6)
        control_bar.pack(fill=tk.X, pady=4)

        ttk.Label(control_bar, text="از:").pack(side=tk.RIGHT, padx=3)
        self.filter_start = ttk.Entry(control_bar, width=11)
        self.filter_start.insert(0, "1404-01-01")
        self.filter_start.pack(side=tk.RIGHT, padx=3)

        ttk.Label(control_bar, text="تا:").pack(side=tk.RIGHT, padx=3)
        self.filter_end = ttk.Entry(control_bar, width=11)
        self.filter_end.insert(0, self.today_jalali)
        self.filter_end.pack(side=tk.RIGHT, padx=3)

        ttk.Label(control_bar, text="نماد:").pack(side=tk.RIGHT, padx=3)
        self.combo_chart_symbol = ttk.Combobox(control_bar, width=11, state="readonly", justify="right")
        self.combo_chart_symbol.pack(side=tk.RIGHT, padx=3)
        self.combo_chart_symbol.bind("<<ComboboxSelected>>", lambda e: self.start_refresh(force_download=False))

        self.btn_calc = ttk.Button(control_bar, text="محاسبه سریع", command=lambda: self.start_refresh(force_download=False))
        self.btn_calc.pack(side=tk.LEFT, padx=3)

        self.btn_fetch = ttk.Button(control_bar, text="بروزرسانی از بورس", command=lambda: self.start_refresh(force_download=True))
        self.btn_fetch.pack(side=tk.LEFT, padx=3)

        self.btn_export = ttk.Button(control_bar, text="خروجی کامل CSV", command=self.export_full_csv)
        self.btn_export.pack(side=tk.LEFT, padx=3)

        stats_frame = ttk.Frame(left_frame, padding=4)
        stats_frame.pack(fill=tk.X)

        self.lbl_portfolio_value = ttk.Label(stats_frame, text="ارزش فعلی پورتفوی: 0 ریال", font=("Tahoma", 9, "bold"))
        self.lbl_portfolio_value.pack(side=tk.RIGHT, padx=8)

        self.lbl_net_profit = ttk.Label(stats_frame, text="سود خالص کل تا امروز: 0 ریال", font=("Tahoma", 9, "bold"))
        self.lbl_net_profit.pack(side=tk.RIGHT, padx=8)

        self.lbl_period_profit = ttk.Label(stats_frame, text="سود/زیان بازه انتخابی: 0 ریال", font=("Tahoma", 9, "bold"))
        self.lbl_period_profit.pack(side=tk.RIGHT, padx=8)

        self.lbl_today_profit = ttk.Label(stats_frame, text="سود/زیان آخرین روز: 0 ریال", font=("Tahoma", 9, "bold"))
        self.lbl_today_profit.pack(side=tk.RIGHT, padx=8)

        self.lbl_status = ttk.Label(stats_frame, text="آماده", font=("Tahoma", 8))
        self.lbl_status.pack(side=tk.LEFT, padx=6)

        self.fig, (self.ax1, self.ax2, self.ax3) = plt.subplots(3, 1, figsize=(8, 6.8), dpi=90)
        self.fig.tight_layout(pad=2.2)

        self.canvas = FigureCanvasTkAgg(self.fig, master=left_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_report_tab(self):
        container = ttk.Frame(self.tab_report, padding=12)
        container.pack(fill=tk.BOTH, expand=True)

        summary_frame = ttk.LabelFrame(container, text="خلاصه وضعیت پورتفوی", padding=10)
        summary_frame.pack(fill=tk.X, pady=(0, 10))

        self.rep_lbl_value = ttk.Label(
            summary_frame, text="ارزش فعلی پورتفوی: 0 ریال", font=("Tahoma", 11, "bold")
        )
        self.rep_lbl_value.pack(side=tk.RIGHT, padx=16)

        self.rep_lbl_total_pnl = ttk.Label(
            summary_frame, text="سود/زیان خالص کل تا امروز: 0 ریال", font=("Tahoma", 11, "bold")
        )
        self.rep_lbl_total_pnl.pack(side=tk.RIGHT, padx=16)

        periods_frame = ttk.LabelFrame(
            container, text="میزان درآمد (سود و زیان) در بازه‌های زمانی", padding=8
        )
        periods_frame.pack(fill=tk.X, pady=(0, 10))

        p_cols = ("pnl", "end_d", "start_d", "period")
        self.periods_tree = ttk.Treeview(periods_frame, columns=p_cols, show="headings", height=6)
        p_headers = {
            "period": "بازه زمانی",
            "start_d": "شروع بازه",
            "end_d": "پایان بازه",
            "pnl": "میزان درآمد / سود و زیان (ریال)",
        }
        p_widths = [180, 140, 140, 140]
        for col, w in zip(p_cols, p_widths):
            self.periods_tree.heading(col, text=p_headers[col])
            self.periods_tree.column(col, width=w, anchor=tk.CENTER)
        self.periods_tree.pack(fill=tk.X)

        sym_frame = ttk.LabelFrame(container, text="میزان درآمد و ضرر به تفکیک هر سهم", padding=8)
        sym_frame.pack(fill=tk.BOTH, expand=True)

        s_cols = ("pnl", "mkt_val", "sell_sum", "buy_sum", "qty", "symbol")
        self.sym_report_tree = ttk.Treeview(sym_frame, columns=s_cols, show="headings", height=10)
        s_headers = {
            "symbol": "نماد",
            "qty": "موجودی فعلی",
            "buy_sum": "مجموع خرید (ریال)",
            "sell_sum": "مجموع فروش (ریال)",
            "mkt_val": "ارزش بازار فعلی (ریال)",
            "pnl": "سود / ضرر سهم (ریال)",
        }
        s_widths = [160, 150, 150, 140, 120, 110]
        for col, w in zip(s_cols, s_widths):
            self.sym_report_tree.heading(col, text=s_headers[col])
            self.sym_report_tree.column(col, width=w, anchor=tk.CENTER)
        self.sym_report_tree.pack(fill=tk.BOTH, expand=True)

    def _build_analysis_tab(self):
        container = ttk.Frame(self.tab_analysis, padding=10)
        container.pack(fill=tk.BOTH, expand=True)

        toolbar = ttk.LabelFrame(container, text="ابزارهای تحلیل تکنیکال و آماری", padding=8)
        toolbar.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(toolbar, text="نماد:").pack(side=tk.RIGHT, padx=(6, 2))
        self.ana_sym1 = ttk.Combobox(toolbar, width=12, justify="right")
        self.ana_sym1.pack(side=tk.RIGHT, padx=4)

        ttk.Label(toolbar, text="از تاریخ:").pack(side=tk.RIGHT, padx=(8, 2))
        self.ana_start = ttk.Entry(toolbar, width=11)
        self.ana_start.insert(0, "1404-01-01")
        self.ana_start.pack(side=tk.RIGHT, padx=4)

        ttk.Label(toolbar, text="تا تاریخ:").pack(side=tk.RIGHT, padx=(8, 2))
        self.ana_end = ttk.Entry(toolbar, width=11)
        self.ana_end.insert(0, self.today_jalali)
        self.ana_end.pack(side=tk.RIGHT, padx=4)

        ttk.Label(toolbar, text="ابزار / چارت:").pack(side=tk.RIGHT, padx=(8, 2))
        self.ana_tool_combo = ttk.Combobox(
            toolbar,
            width=40,
            state="readonly",
            justify="right",
            values=[
                "همه ابزارها (داشبورد کامل)",
                "1- بازده روزانه و توزیع نرمال (Mean & Risk)",
                "2- همبستگی دو نماد دلخواه (Correlation)",
                "3- خط رگرسیون در بازه انتخابی (Regression)",
                "4- فیبوناچی اصلاحی بازه انتخابی (Fibonacci)",
                "5- چولگی بازده روزانه (Skewness)",
                "6- نوسان‌پذیری تک‌دارایی و چنددارایی (Volatility)",
            ],
        )
        self.ana_tool_combo.current(0)
        self.ana_tool_combo.pack(side=tk.RIGHT, padx=4)
        self.ana_tool_combo.bind("<<ComboboxSelected>>", self._on_analysis_tool_changed)

        self.corr_frame = ttk.Frame(toolbar)
        ttk.Label(self.corr_frame, text="نماد دوم:").pack(side=tk.RIGHT, padx=(6, 2))
        self.ana_sym2 = ttk.Combobox(self.corr_frame, width=12, justify="right")
        self.ana_sym2.pack(side=tk.RIGHT, padx=2)

        self.range_tool_frame = ttk.Frame(toolbar)
        ttk.Label(self.range_tool_frame, text="شروع بازه ابزار:").pack(side=tk.RIGHT, padx=(6, 2))
        self.ana_sub_start = ttk.Entry(self.range_tool_frame, width=11)
        self.ana_sub_start.pack(side=tk.RIGHT, padx=2)
        ttk.Label(self.range_tool_frame, text="پایان بازه ابزار:").pack(side=tk.RIGHT, padx=(6, 2))
        self.ana_sub_end = ttk.Entry(self.range_tool_frame, width=11)
        self.ana_sub_end.pack(side=tk.RIGHT, padx=2)

        self.btn_run_ana = ttk.Button(toolbar, text="اجرای تحلیل", command=self.run_analysis)
        self.btn_run_ana.pack(side=tk.LEFT, padx=4)

        self.ana_status_lbl = ttk.Label(toolbar, text="آماده", font=("Tahoma", 8))
        self.ana_status_lbl.pack(side=tk.LEFT, padx=6)

        metrics_bar = ttk.LabelFrame(container, text="نتایج عددی و پارامترهای کلیدی", padding=6)
        metrics_bar.pack(fill=tk.X, pady=(0, 6))

        self.ana_metrics_lbl = ttk.Label(
            metrics_bar,
            text="نماد و بازه زمانی را انتخاب کرده و «اجرای تحلیل» را بزنید.",
            font=("Tahoma", 9, "bold"),
            justify="right",
        )
        self.ana_metrics_lbl.pack(side=tk.RIGHT, padx=6)

        self.ana_fig = plt.figure(figsize=(10, 6.5), dpi=92)
        self.ana_canvas = FigureCanvasTkAgg(self.ana_fig, master=container)
        self.ana_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _update_analysis_controls_visibility(self):
        mode = self.ana_tool_combo.get()

        if "همبستگی" in mode:
            self.corr_frame.pack(side=tk.RIGHT, padx=4)
        else:
            self.corr_frame.pack_forget()

        if "رگرسیون" in mode or "فیبوناچی" in mode:
            if not self.ana_sub_start.get().strip():
                self.ana_sub_start.insert(0, self.ana_start.get().strip())
            if not self.ana_sub_end.get().strip():
                self.ana_sub_end.insert(0, self.ana_end.get().strip())
            self.range_tool_frame.pack(side=tk.RIGHT, padx=4)
        else:
            self.range_tool_frame.pack_forget()

    def _on_analysis_tool_changed(self, _event=None):
        self._update_analysis_controls_visibility()
        self.run_analysis()

    def add_trade(self):
        symbol = self.entry_symbol.get().strip()
        t_type = "BUY" if self.combo_type.get() == "خرید" else "SELL"
        date_str = self.entry_date.get().strip()

        try:
            qty = int(self.entry_qty.get())
            total_amt = float(self.entry_total.get())
            if not symbol or qty <= 0 or total_amt <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("خطا", "مقادیر نماد، تعداد و مبلغ کل را صحیح وارد کنید.")
            return

        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute(
            "INSERT INTO trades (symbol, trade_type, quantity, total_amount, trade_date) VALUES (?, ?, ?, ?, ?)",
            (symbol, t_type, qty, total_amt, date_str)
        )
        conn.commit()
        conn.close()

        self.entry_qty.delete(0, tk.END)
        self.entry_total.delete(0, tk.END)
        self.load_trades()
        self.start_refresh(force_download=False)

    def delete_trade(self):
        selected = self.tree.selection()
        if not selected:
            return
        trade_id = self.tree.item(selected[0])["values"][6]
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("DELETE FROM trades WHERE id=?", (trade_id,))
        conn.commit()
        conn.close()
        self.load_trades()
        self.start_refresh(force_download=False)

    def load_trades(self):
        for row in self.tree.get_children():
            self.tree.delete(row)

        conn = sqlite3.connect(DB_FILE)
        df = pd.read_sql_query("SELECT * FROM trades ORDER BY trade_date ASC", conn)
        conn.close()

        symbols = sorted(df["symbol"].unique().tolist()) if not df.empty else []

        prev_sym = self.combo_chart_symbol.get()
        self.combo_chart_symbol["values"] = symbols
        if symbols:
            if prev_sym in symbols:
                self.combo_chart_symbol.set(prev_sym)
            else:
                self.combo_chart_symbol.current(0)

        self.ana_sym1["values"] = symbols
        self.ana_sym2["values"] = symbols
        if symbols:
            if not self.ana_sym1.get().strip():
                self.ana_sym1.set(symbols[0])
            if not self.ana_sym2.get().strip():
                self.ana_sym2.set(symbols[1] if len(symbols) > 1 else symbols[0])

        for _, r in df.iterrows():
            t_label = "خرید" if r["trade_type"] == "BUY" else "فروش"
            unit_avg = r["total_amount"] / r["quantity"]
            self.tree.insert("", tk.END, values=(
                r["trade_date"], f"{unit_avg:,.0f}", f"{r['total_amount']:,.0f}",
                r["quantity"], t_label, r["symbol"], r["id"]
            ))

    def start_refresh(self, force_download=False):
        if self.is_busy:
            return
        self.is_busy = True
        self.btn_calc.config(state=tk.DISABLED)
        self.btn_fetch.config(state=tk.DISABLED)
        self.btn_export.config(state=tk.DISABLED)
        self.lbl_status.config(text="در حال محاسبه...")

        start_date = self.filter_start.get().strip()
        end_date = self.filter_end.get().strip()
        selected_sym = self.combo_chart_symbol.get().strip()

        threading.Thread(
            target=self._compute_worker,
            args=(start_date, end_date, selected_sym, force_download),
            daemon=True
        ).start()

    @staticmethod
    def _period_pnl_from_series(cum_series: pd.Series, start_d: str, end_d: str) -> float:
        if cum_series.empty:
            return 0.0
        in_period = cum_series[(cum_series.index >= start_d) & (cum_series.index <= end_d)]
        if in_period.empty:
            return 0.0
        before = cum_series[cum_series.index < start_d]
        base_val = float(before.iloc[-1]) if not before.empty else 0.0
        return float(in_period.iloc[-1]) - base_val

    def _compute_worker(self, start_date, end_date, selected_sym, force_download):
        try:
            conn = sqlite3.connect(DB_FILE)
            trades = pd.read_sql_query("SELECT * FROM trades ORDER BY trade_date ASC", conn)
            conn.close()

            if trades.empty:
                self.latest_export_df = pd.DataFrame()
                self.latest_report_data = None
                self.current_holdings_qty = {}
                self.root.after(0, lambda: self._finish_empty("هیچ معامله‌ای ثبت نشده است."))
                return

            all_symbols = sorted(trades["symbol"].unique().tolist())
            first_buy_trades = trades[trades["trade_type"] == "BUY"]
            first_trade_date = (
                first_buy_trades["trade_date"].min()
                if not first_buy_trades.empty
                else trades["trade_date"].min()
            )

            period_defs = get_period_ranges(self.today_j_date)
            earliest_report_date = min(v[0] for v in period_defs.values())
            fetch_start_date = min(first_trade_date, start_date, earliest_report_date)
            max_target_date = max(end_date, self.today_jalali)

            sym_series_map = {}
            all_dates_set = set()
            for sym in all_symbols:
                s = self.get_symbol_series(sym, fetch_start_date, max_target_date, force_download=force_download)
                if not s.empty:
                    sym_series_map[sym] = s
                    all_dates_set.update(s.index.tolist())

            if not all_dates_set:
                self.latest_export_df = pd.DataFrame()
                self.latest_report_data = None
                self.current_holdings_qty = {}
                self.root.after(0, lambda: self._finish_empty("دیتای قیمتی یافت نشد."))
                return

            all_dates = sorted(list(all_dates_set))
            price_df = pd.DataFrame(index=all_dates)
            for sym, s in sym_series_map.items():
                price_df[sym] = s.reindex(all_dates).ffill()

            buy_cum_cost = pd.Series(0.0, index=all_dates)
            sell_cum_rev = pd.Series(0.0, index=all_dates)
            holdings_df = pd.DataFrame(0.0, index=all_dates, columns=all_symbols)

            for _, t in trades.iterrows():
                sym = t["symbol"]
                t_date = t["trade_date"]
                mask = holdings_df.index >= t_date
                if t["trade_type"] == "BUY":
                    buy_cum_cost.loc[mask] += float(t["total_amount"])
                    holdings_df.loc[mask, sym] += float(t["quantity"])
                else:
                    sell_cum_rev.loc[mask] += float(t["total_amount"])
                    holdings_df.loc[mask, sym] -= float(t["quantity"])

            market_val = (holdings_df * price_df.reindex(columns=all_symbols).fillna(0.0)).sum(axis=1)
            cum_net_profit = (sell_cum_rev + market_val) - buy_cum_cost
            daily_pnl = cum_net_profit.diff().fillna(cum_net_profit)

            last_holdings = holdings_df.iloc[-1]
            self.current_holdings_qty = {sym: float(last_holdings.get(sym, 0.0)) for sym in all_symbols}
            last_prices = price_df.reindex(columns=all_symbols).ffill().iloc[-1].fillna(0.0)
            current_portfolio_value = float((last_holdings * last_prices).sum())

            holdings_rows = []
            symbol_report_rows = []

            for sym in all_symbols:
                sym_trades = trades[trades["symbol"] == sym]
                sym_buys = sym_trades[sym_trades["trade_type"] == "BUY"]
                sym_sells = sym_trades[sym_trades["trade_type"] == "SELL"]

                buy_qty = float(sym_buys["quantity"].sum()) if not sym_buys.empty else 0.0
                buy_amt = float(sym_buys["total_amount"].sum()) if not sym_buys.empty else 0.0
                sell_amt = float(sym_sells["total_amount"].sum()) if not sym_sells.empty else 0.0

                cur_qty = float(last_holdings.get(sym, 0.0))
                cur_px = float(last_prices.get(sym, 0.0))
                cur_mkt_val = cur_qty * cur_px
                sym_pnl = (sell_amt + cur_mkt_val) - buy_amt
                avg_buy_px = (buy_amt / buy_qty) if buy_qty > 0 else 0.0

                symbol_report_rows.append({
                    "symbol": sym,
                    "qty": cur_qty,
                    "buy_sum": buy_amt,
                    "sell_sum": sell_amt,
                    "mkt_val": cur_mkt_val,
                    "pnl": sym_pnl,
                })

                if cur_qty > 0:
                    holdings_rows.append({
                        "symbol": sym,
                        "qty": cur_qty,
                        "avg_px": avg_buy_px,
                        "last_px": cur_px,
                        "mkt_val": cur_mkt_val,
                        "pnl": sym_pnl,
                    })

            period_report_rows = []
            for label, (p_start, p_end) in period_defs.items():
                p_pnl = self._period_pnl_from_series(cum_net_profit, p_start, p_end)
                period_report_rows.append({
                    "period": label,
                    "start_date": p_start,
                    "end_date": p_end,
                    "pnl": p_pnl,
                })

            export_mask = cum_net_profit.index >= first_trade_date
            export_dates = cum_net_profit.index[export_mask]
            export_data = {
                "تاریخ": export_dates,
                "سود_زیان_تجمعی_کل_ریال": cum_net_profit.loc[export_mask].round(0).values,
                "سود_زیان_روزانه_ریال": daily_pnl.loc[export_mask].round(0).values,
                "ارزش_بازار_سهام_موجود_ریال": market_val.loc[export_mask].round(0).values,
                "مجموع_پرداختی_خرید_ریال": buy_cum_cost.loc[export_mask].round(0).values,
                "مجموع_دریافتی_فروش_ریال": sell_cum_rev.loc[export_mask].round(0).values,
            }
            for sym in all_symbols:
                if sym in price_df.columns:
                    export_data[f"آخرین_قیمت_{sym}_ریال"] = price_df.loc[export_mask, sym].values
                export_data[f"تعداد_سهام_{sym}"] = holdings_df.loc[export_mask, sym].values

            self.latest_export_df = pd.DataFrame(export_data)

            period_mask = (cum_net_profit.index >= start_date) & (cum_net_profit.index <= end_date)
            period_dates = cum_net_profit.index[period_mask].tolist()
            period_cum = cum_net_profit.loc[period_mask]
            period_daily = daily_pnl.loc[period_mask]

            if not period_cum.empty:
                base_val = (
                    cum_net_profit.loc[cum_net_profit.index < start_date].iloc[-1]
                    if (cum_net_profit.index < start_date).any()
                    else 0.0
                )
                period_net_change = float(period_cum.iloc[-1] - base_val)
                period_curve = period_cum - base_val
            else:
                period_net_change = 0.0
                period_curve = pd.Series(dtype=float)

            net_profit_today = float(cum_net_profit.iloc[-1])
            last_day_pnl = float(daily_pnl.iloc[-1])

            sym_chart_s = pd.Series(dtype=float)
            buy_pts_x, buy_pts_y = [], []
            sell_pts_x, sell_pts_y = [], []

            if selected_sym and selected_sym in sym_series_map:
                full_s = sym_series_map[selected_sym]
                sym_chart_s = full_s[(full_s.index >= start_date) & (full_s.index <= end_date)]
                sym_trades = trades[
                    (trades["symbol"] == selected_sym) &
                    (trades["trade_date"] >= start_date) &
                    (trades["trade_date"] <= end_date)
                ]
                for _, tr in sym_trades.iterrows():
                    td = tr["trade_date"]
                    valid_dates = [d for d in sym_chart_s.index if d >= td]
                    if valid_dates:
                        pt_d = valid_dates[0]
                        pt_p = tr["total_amount"] / tr["quantity"]
                        if tr["trade_type"] == "BUY":
                            buy_pts_x.append(pt_d)
                            buy_pts_y.append(pt_p)
                        else:
                            sell_pts_x.append(pt_d)
                            sell_pts_y.append(pt_p)

            payload = {
                "selected_sym": selected_sym,
                "sym_chart_s": sym_chart_s,
                "buy_pts": (buy_pts_x, buy_pts_y),
                "sell_pts": (sell_pts_x, sell_pts_y),
                "period_dates": period_dates,
                "period_daily": period_daily,
                "period_curve": period_curve,
                "current_portfolio_value": current_portfolio_value,
                "net_profit_today": net_profit_today,
                "period_net_change": period_net_change,
                "last_day_pnl": last_day_pnl,
                "holdings_rows": holdings_rows,
                "period_report_rows": period_report_rows,
                "symbol_report_rows": symbol_report_rows,
            }
            self.latest_report_data = payload
            self.root.after(0, lambda: self._render_charts(payload))

        except Exception as e:
            self.root.after(0, lambda: self._finish_empty(f"خطا: {e}"))

    # ================= محاسبه نوسان‌پذیری تک‌دارایی و چنددارایی =================
    def _calc_volatility_metrics(self, primary_sym: str, s1: pd.Series, start_d: str, end_d: str) -> dict:
        ret1 = s1.pct_change().dropna() * 100.0
        single_daily_vol = float(ret1.std(ddof=1)) if len(ret1) > 1 else 0.0
        single_annual_vol = single_daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR)

        candidate_syms = list(self.ana_sym1["values"]) if self.ana_sym1["values"] else []
        if primary_sym not in candidate_syms:
            candidate_syms.append(primary_sym)

        price_map = {}
        last_px_map = {}
        for sym in candidate_syms:
            ser = s1 if sym == primary_sym else self.get_symbol_series(sym, start_d, end_d, force_download=False)
            if not ser.empty and len(ser) >= 2:
                price_map[sym] = ser
                last_px_map[sym] = float(ser.iloc[-1])

        per_asset_annual_vol = {}
        for sym, ser in price_map.items():
            r_s = ser.pct_change().dropna() * 100.0
            per_asset_annual_vol[sym] = float(r_s.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r_s) > 1 else 0.0

        multi_daily_vol = single_daily_vol
        multi_annual_vol = single_annual_vol
        weight_mode = "تک‌نماد"

        if len(price_map) >= 2:
            multi_px_df = pd.DataFrame(price_map).sort_index().ffill()
            multi_ret_df = multi_px_df.pct_change().dropna(how="all") * 100.0
            valid_cols = [c for c in multi_ret_df.columns if multi_ret_df[c].dropna().shape[0] >= 2]
            if len(valid_cols) >= 2:
                ret_mat = multi_ret_df[valid_cols].fillna(0.0)
                cov_mat = ret_mat.cov(ddof=1).values  # ماتریس کوواریانس بازده روزانه (%)

                # وزن‌دهی بر اساس ارزش بازار فعلی؛ در صورت صفر بودن موجودی، وزن مساوی
                mkt_weights = np.array([
                    max(0.0, self.current_holdings_qty.get(c, 0.0)) * last_px_map.get(c, 0.0)
                    for c in valid_cols
                ], dtype=float)
                if mkt_weights.sum() > 0:
                    w = mkt_weights / mkt_weights.sum()
                    weight_mode = "وزن ارزش بازار"
                else:
                    w = np.full(len(valid_cols), 1.0 / len(valid_cols), dtype=float)
                    weight_mode = "وزن مساوی"

                port_var_daily = float(w.T @ cov_mat @ w)
                multi_daily_vol = float(np.sqrt(max(0.0, port_var_daily)))
                multi_annual_vol = multi_daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR)
                per_asset_annual_vol = {c: per_asset_annual_vol.get(c, 0.0) for c in valid_cols}

        return {
            "single_daily_vol": single_daily_vol,
            "single_annual_vol": single_annual_vol,
            "multi_daily_vol": multi_daily_vol,
            "multi_annual_vol": multi_annual_vol,
            "weight_mode": weight_mode,
            "per_asset_annual_vol": per_asset_annual_vol,
        }

    # ================= منطق صفحه تحلیل =================
    def run_analysis(self):
        if self.is_analysis_busy:
            return
        sym1 = self.ana_sym1.get().strip()
        sym2 = self.ana_sym2.get().strip()
        start_d = self.ana_start.get().strip()
        end_d = self.ana_end.get().strip()
        sub_start = self.ana_sub_start.get().strip() or start_d
        sub_end = self.ana_sub_end.get().strip() or end_d
        mode = self.ana_tool_combo.get()

        if not sym1:
            messagebox.showwarning("هشدار", "لطفاً نام نماد را وارد یا انتخاب کنید.")
            return

        self.is_analysis_busy = True
        self.btn_run_ana.config(state=tk.DISABLED)
        self.ana_status_lbl.config(text="در حال دریافت و تحلیل...")

        threading.Thread(
            target=self._analysis_worker,
            args=(sym1, sym2, start_d, end_d, sub_start, sub_end, mode),
            daemon=True,
        ).start()

    def _analysis_worker(self, sym1: str, sym2: str, start_d: str, end_d: str, sub_start: str, sub_end: str, mode: str):
        try:
            s1 = self.get_symbol_series(sym1, start_d, end_d, force_download=False)
            if s1.empty or len(s1) < 2:
                self.root.after(0, lambda: self._finish_analysis_error("دیتای کافی برای نماد در این بازه یافت نشد."))
                return

            ret1 = s1.pct_change().dropna() * 100.0
            mean_ret = float(ret1.mean()) if not ret1.empty else 0.0
            median_ret = float(ret1.median()) if not ret1.empty else 0.0
            risk_daily = float(ret1.std(ddof=1)) if len(ret1) > 1 else 0.0
            risk_annual = risk_daily * np.sqrt(TRADING_DAYS_PER_YEAR)
            skew_val = float(ret1.skew()) if len(ret1) > 2 else 0.0

            vol_info = self._calc_volatility_metrics(sym1, s1, start_d, end_d)

            s2 = pd.Series(dtype=float)
            corr_val = np.nan
            aligned_rets = pd.DataFrame()
            norm_prices = pd.DataFrame()
            if sym2 and ("همه" in mode or "همبستگی" in mode):
                s2 = self.get_symbol_series(sym2, start_d, end_d, force_download=False)
                if not s2.empty and len(s2) >= 2:
                    ret2 = s2.pct_change().dropna() * 100.0
                    aligned_rets = pd.DataFrame({"r1": ret1, "r2": ret2}).dropna()
                    if len(aligned_rets) >= 2:
                        corr_val = float(aligned_rets["r1"].corr(aligned_rets["r2"]))
                    both_px = pd.DataFrame({"p1": s1, "p2": s2}).dropna()
                    if not both_px.empty:
                        norm_prices = (both_px / both_px.iloc[0]) * 100.0

            eff_sub_start = min(sub_start, sub_end)
            eff_sub_end = max(sub_start, sub_end)
            tool_s = s1[(s1.index >= eff_sub_start) & (s1.index <= eff_sub_end)]
            if tool_s.empty or len(tool_s) < 2:
                tool_s = s1
                eff_sub_start = start_d
                eff_sub_end = end_d

            x_idx = np.arange(len(tool_s), dtype=float)
            y_vals = tool_s.values.astype(float)
            slope, intercept = np.polyfit(x_idx, y_vals, 1)
            reg_line = slope * x_idx + intercept
            ss_res = float(np.sum((y_vals - reg_line) ** 2))
            ss_tot = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
            r_squared = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

            high_val = float(tool_s.max())
            low_val = float(tool_s.min())
            diff = high_val - low_val
            fib_ratios = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
            fib_levels = {r: high_val - (diff * r) for r in fib_ratios}

            res = {
                "sym1": sym1,
                "sym2": sym2,
                "start_d": start_d,
                "end_d": end_d,
                "sub_start": eff_sub_start,
                "sub_end": eff_sub_end,
                "mode": mode,
                "s1": s1,
                "tool_s": tool_s,
                "ret1": ret1,
                "mean_ret": mean_ret,
                "median_ret": median_ret,
                "risk_daily": risk_daily,
                "risk_annual": risk_annual,
                "skew_val": skew_val,
                "vol_info": vol_info,
                "corr_val": corr_val,
                "aligned_rets": aligned_rets,
                "norm_prices": norm_prices,
                "reg_line": reg_line,
                "slope": float(slope),
                "r_squared": r_squared,
                "high_val": high_val,
                "low_val": low_val,
                "fib_levels": fib_levels,
            }
            self.root.after(0, lambda: self._render_analysis(res))
        except Exception as e:
            self.root.after(0, lambda: self._finish_analysis_error(f"خطا در تحلیل: {e}"))

    def _finish_analysis_error(self, msg: str):
        self.ana_status_lbl.config(text=msg)
        self.ana_metrics_lbl.config(text=msg)
        self.is_analysis_busy = False
        self.btn_run_ana.config(state=tk.NORMAL)

    def _plot_return_and_normal(self, ax_ret, ax_norm, res):
        ret1 = res["ret1"]
        mean_r = res["mean_ret"]
        risk_d = res["risk_daily"]

        colors = ["green" if v >= 0 else "red" for v in ret1.values]
        ax_ret.bar(ret1.index, ret1.values, color=colors, width=0.75)
        ax_ret.axhline(mean_r, color="blue", linestyle="--", linewidth=1.1, label=f"Mean: {mean_r:.2f}%")
        ax_ret.axhline(0, color="black", linewidth=0.7)
        ax_ret.set_title(f"Return per Day (%) - {res['sym1']}")
        ax_ret.legend(loc="best", fontsize=8)
        ax_ret.tick_params(axis="x", rotation=30, labelsize=7)
        ax_ret.xaxis.set_major_locator(plt.MaxNLocator(8))
        ax_ret.grid(True, linestyle="--", alpha=0.35)

        if len(ret1) >= 2 and risk_d > 0:
            ax_norm.hist(ret1.values, bins=min(25, max(8, len(ret1) // 3)), density=True, alpha=0.55, color="#4a90e2", edgecolor="white")
            x_grid = np.linspace(ret1.min() - risk_d, ret1.max() + risk_d, 200)
            pdf = (1.0 / (risk_d * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - mean_r) / risk_d) ** 2)
            ax_norm.plot(x_grid, pdf, color="darkred", linewidth=1.8, label="Normal PDF")
            ax_norm.axvline(mean_r, color="blue", linestyle="--", linewidth=1.2, label=f"Mean={mean_r:.2f}%")
            ax_norm.axvline(mean_r + risk_d, color="orange", linestyle=":", linewidth=1.1, label=f"±1 Risk ({risk_d:.2f}%)")
            ax_norm.axvline(mean_r - risk_d, color="orange", linestyle=":", linewidth=1.1)
            ax_norm.set_title(f"Normal Distribution (Mean={mean_r:.2f}%, Risk={risk_d:.2f}%)")
            ax_norm.legend(loc="best", fontsize=7.5)
            ax_norm.grid(True, linestyle="--", alpha=0.35)
        else:
            ax_norm.set_title("Normal Distribution (Insufficient variance)")

    def _plot_correlation(self, ax, res):
        aligned = res["aligned_rets"]
        corr_v = res["corr_val"]
        if not aligned.empty and not np.isnan(corr_v):
            ax.scatter(aligned["r1"], aligned["r2"], alpha=0.65, s=22, color="#2b5c8f")
            m, b = np.polyfit(aligned["r1"].values, aligned["r2"].values, 1)
            xs = np.linspace(aligned["r1"].min(), aligned["r1"].max(), 50)
            ax.plot(xs, m * xs + b, color="crimson", linewidth=1.3)
            ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
            ax.axvline(0, color="gray", linewidth=0.6, linestyle="--")
            ax.set_xlabel(f"{res['sym1']} Daily Return (%)")
            ax.set_ylabel(f"{res['sym2']} Daily Return (%)")
            ax.set_title(f"Correlation ({res['sym1']} vs {res['sym2']}): r = {corr_v:.3f}")
            ax.grid(True, linestyle="--", alpha=0.35)
        else:
            ax.set_title("Correlation: Not enough overlapping data for 2 symbols")

    def _plot_regression(self, ax, res):
        ts = res["tool_s"]
        reg_line = res["reg_line"]
        ax.plot(ts.index, ts.values, linewidth=1.2, label="Close Price", color="#1f77b4")
        ax.plot(
            ts.index,
            reg_line,
            color="darkorange",
            linestyle="--",
            linewidth=1.8,
            label=f"Regression (Slope={res['slope']:,.1f}, R²={res['r_squared']:.2f})",
        )
        ax.set_title(f"Linear Regression [{res['sub_start']} to {res['sub_end']}] - {res['sym1']}")
        ax.legend(loc="best", fontsize=8)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax.xaxis.set_major_locator(plt.MaxNLocator(8))
        ax.grid(True, linestyle="--", alpha=0.35)

    def _plot_fibonacci(self, ax, res):
        ts = res["tool_s"]
        fib_levels = res["fib_levels"]
        ax.plot(ts.index, ts.values, linewidth=1.3, color="#222222", label="Price")
        fib_colors = ["#d62728", "#ff7f0e", "#2ca02c", "#17becf", "#1f77b4", "#9467bd", "#8c564b"]
        for (ratio, lvl), c in zip(fib_levels.items(), fib_colors):
            ax.axhline(lvl, linestyle="--", linewidth=1.0, color=c, alpha=0.85)
            ax.text(
                0.01,
                lvl,
                f" {ratio * 100:.1f}% ({lvl:,.0f})",
                transform=ax.get_yaxis_transform(),
                fontsize=7.5,
                color=c,
                va="bottom",
            )
        ax.set_title(
            f"Fibonacci [{res['sub_start']} to {res['sub_end']}] - {res['sym1']} "
            f"(High: {res['high_val']:,.0f} | Low: {res['low_val']:,.0f})"
        )
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax.xaxis.set_major_locator(plt.MaxNLocator(8))
        ax.grid(True, linestyle=":", alpha=0.3)

    def _plot_skewness(self, ax, res):
        ret1 = res["ret1"]
        skew_v = res["skew_val"]
        mean_r = res["mean_ret"]
        med_r = res["median_ret"]
        if len(ret1) >= 3:
            ax.hist(ret1.values, bins=min(25, max(8, len(ret1) // 3)), alpha=0.6, color="#7b68ee", edgecolor="white")
            ax.axvline(mean_r, color="blue", linestyle="--", linewidth=1.3, label=f"Mean: {mean_r:.2f}%")
            ax.axvline(med_r, color="green", linestyle="-.", linewidth=1.3, label=f"Median: {med_r:.2f}%")
            skew_dir = "Right (+)" if skew_v > 0.1 else ("Left (-)" if skew_v < -0.1 else "Symmetric")
            ax.set_title(f"Return Skewness: {skew_v:.3f} ({skew_dir})")
            ax.legend(loc="best", fontsize=7.5)
            ax.grid(True, linestyle="--", alpha=0.35)
        else:
            ax.set_title("Skewness: Insufficient data")

    def _plot_volatility(self, ax, res):
        vi = res["vol_info"]
        per_map = vi["per_asset_annual_vol"]
        labels = list(per_map.keys()) + ["Portfolio"]
        vals = [per_map[k] for k in per_map.keys()] + [vi["multi_annual_vol"]]
        colors = ["#4a90e2" if k != res["sym1"] else "#ff7f0e" for k in per_map.keys()] + ["#2ca02c"]

        ax.bar(labels, vals, color=colors, width=0.55)
        ax.set_ylabel("Annualized Vol (%)")
        ax.set_title(
            f"Volatility: Single ({res['sym1']})={vi['single_annual_vol']:.1f}% | "
            f"Multi={vi['multi_annual_vol']:.1f}%"
        )
        ax.tick_params(axis="x", rotation=25, labelsize=7.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    def _render_analysis(self, res):
        self.ana_fig.clear()
        mode = res["mode"]
        vi = res["vol_info"]

        if mode.startswith("1-"):
            ax1 = self.ana_fig.add_subplot(2, 1, 1)
            ax2 = self.ana_fig.add_subplot(2, 1, 2)
            self._plot_return_and_normal(ax1, ax2, res)
        elif mode.startswith("2-"):
            ax1 = self.ana_fig.add_subplot(1, 2, 1)
            ax2 = self.ana_fig.add_subplot(1, 2, 2)
            self._plot_correlation(ax1, res)
            norm_p = res["norm_prices"]
            if not norm_p.empty:
                ax2.plot(norm_p.index, norm_p["p1"], label=f"{res['sym1']} (Base=100)")
                ax2.plot(norm_p.index, norm_p["p2"], label=f"{res['sym2']} (Base=100)")
                ax2.set_title("Normalized Price Comparison (Base = 100)")
                ax2.legend(loc="best", fontsize=8)
                ax2.tick_params(axis="x", rotation=30, labelsize=7)
                ax2.xaxis.set_major_locator(plt.MaxNLocator(8))
                ax2.grid(True, linestyle="--", alpha=0.35)
        elif mode.startswith("3-"):
            ax1 = self.ana_fig.add_subplot(1, 1, 1)
            self._plot_regression(ax1, res)
        elif mode.startswith("4-"):
            ax1 = self.ana_fig.add_subplot(1, 1, 1)
            self._plot_fibonacci(ax1, res)
        elif mode.startswith("5-"):
            ax1 = self.ana_fig.add_subplot(2, 1, 1)
            ax2 = self.ana_fig.add_subplot(2, 1, 2)
            self._plot_return_and_normal(ax1, ax2, res)
            self._plot_skewness(ax2, res)
        elif mode.startswith("6-"):
            ax1 = self.ana_fig.add_subplot(1, 2, 1)
            ax2 = self.ana_fig.add_subplot(1, 2, 2)
            self._plot_volatility(ax1, res)
            ret1 = res["ret1"]
            roll_vol = ret1.rolling(window=min(14, max(2, len(ret1) // 3))).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
            roll_vol = roll_vol.dropna()
            if not roll_vol.empty:
                ax2.plot(roll_vol.index, roll_vol.values, color="#1f77b4", linewidth=1.4)
                ax2.set_title(f"Rolling Annualized Volatility (%) - {res['sym1']}")
                ax2.tick_params(axis="x", rotation=30, labelsize=7)
                ax2.xaxis.set_major_locator(plt.MaxNLocator(8))
                ax2.grid(True, linestyle="--", alpha=0.35)
        else:
            gs = self.ana_fig.add_gridspec(2, 3)
            ax_ret = self.ana_fig.add_subplot(gs[0, 0])
            ax_norm = self.ana_fig.add_subplot(gs[0, 1])
            ax_corr = self.ana_fig.add_subplot(gs[0, 2])
            ax_reg = self.ana_fig.add_subplot(gs[1, 0])
            ax_skew = self.ana_fig.add_subplot(gs[1, 1])
            ax_vol = self.ana_fig.add_subplot(gs[1, 2])
            self._plot_return_and_normal(ax_ret, ax_norm, res)
            self._plot_correlation(ax_corr, res)
            self._plot_regression(ax_reg, res)
            self._plot_skewness(ax_skew, res)
            self._plot_volatility(ax_vol, res)

        fib_summary = " | ".join([f"{int(r*100) if r in (0, 0.5, 1) else round(r*100,1)}%: {v:,.0f}" for r, v in res["fib_levels"].items()])
        corr_txt = f"{res['corr_val']:.3f}" if not np.isnan(res["corr_val"]) else "نامشخص"
        summary_text = (
            f"میانگین بازده: {res['mean_ret']:.3f}%  |  "
            f"نوسان تک‌نماد ({res['sym1']}): روزانه {vi['single_daily_vol']:.3f}% (سالانه {vi['single_annual_vol']:.1f}%)  |  "
            f"نوسان چنددارایی [{vi['weight_mode']}]: روزانه {vi['multi_daily_vol']:.3f}% (سالانه {vi['multi_annual_vol']:.1f}%)  |  "
            f"چولگی: {res['skew_val']:.3f}  |  همبستگی: {corr_txt}\n"
            f"رگرسیون: شیب {res['slope']:,.1f} (R²={res['r_squared']:.2f})  |  "
            f"فیبوناچی [{res['sub_start']} تا {res['sub_end']}]: {fib_summary}"
        )
        self.ana_metrics_lbl.config(text=summary_text)
        self.ana_status_lbl.config(text="تحلیل انجام شد")

        self.ana_fig.tight_layout(pad=1.5)
        self.ana_canvas.draw()
        self.is_analysis_busy = False
        self.btn_run_ana.config(state=tk.NORMAL)

    # ================= خروجی CSV و رندر صفحه اصلی =================
    def export_full_csv(self):
        if self.latest_export_df.empty:
            messagebox.showwarning("هشدار", "داده‌ای برای خروجی گرفتن وجود ندارد. ابتدا معاملات را ثبت و محاسبه کنید.")
            return

        default_name = f"tse_portfolio_export_{self.today_jalali}.csv"
        file_path = filedialog.asksaveasfilename(
            title="ذخیره فایل خروجی کامل CSV",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not file_path:
            return

        try:
            self.latest_export_df.to_csv(file_path, index=False, encoding="utf-8-sig")
            messagebox.showinfo("موفق", f"فایل CSV با موفقیت از تاریخ اولین خرید ذخیره شد:\n{file_path}")
        except Exception as e:
            messagebox.showerror("خطا در ذخیره فایل", str(e))

    def _clear_report_tables(self):
        for tree in (self.holdings_tree, self.periods_tree, self.sym_report_tree):
            for row in tree.get_children():
                tree.delete(row)

    def _finish_empty(self, msg):
        self._clear_report_tables()
        self.lbl_portfolio_value.config(text="ارزش فعلی پورتفوی: 0 ریال")
        self.rep_lbl_value.config(text="ارزش فعلی پورتفوی: 0 ریال")
        self.rep_lbl_total_pnl.config(text="سود/زیان خالص کل تا امروز: 0 ریال")
        self.lbl_status.config(text=msg)
        self.is_busy = False
        self.btn_calc.config(state=tk.NORMAL)
        self.btn_fetch.config(state=tk.NORMAL)
        self.btn_export.config(state=tk.NORMAL)

    def _render_charts(self, p):
        self.ax1.clear()
        s1 = p["sym_chart_s"]
        if not s1.empty:
            self.ax1.plot(s1.index, s1.values, linewidth=1.2, label=f"{p['selected_sym']} Last Price")
            bx, by = p["buy_pts"]
            sx, sy = p["sell_pts"]
            if bx:
                self.ax1.scatter(bx, by, marker="^", s=65, color="green", zorder=5, label="Buy")
            if sx:
                self.ax1.scatter(sx, sy, marker="v", s=65, color="red", zorder=5, label="Sell")
            self.ax1.set_title(f"Price & Buy/Sell Points: {p['selected_sym']} (Rials)")
            self.ax1.legend(loc="best", fontsize=8)
            self.ax1.tick_params(axis="x", rotation=35, labelsize=8)
            self.ax1.xaxis.set_major_locator(plt.MaxNLocator(10))
            self.ax1.grid(True, linestyle="--", alpha=0.4)
        else:
            self.ax1.set_title(f"No price data in range for {p['selected_sym']}")

        self.ax2.clear()
        pd_s = p["period_daily"]
        if not pd_s.empty:
            colors = ["green" if v >= 0 else "red" for v in pd_s.values]
            self.ax2.bar(pd_s.index, pd_s.values, color=colors, width=0.7)
            self.ax2.axhline(0, linewidth=0.8, color="black", linestyle="--")
            self.ax2.set_title("Daily Profit / Loss (Rials)")
            self.ax2.tick_params(axis="x", rotation=35, labelsize=8)
            self.ax2.xaxis.set_major_locator(plt.MaxNLocator(10))
            self.ax2.grid(True, linestyle="--", alpha=0.4)

        self.ax3.clear()
        pc_s = p["period_curve"]
        if not pc_s.empty:
            self.ax3.plot(pc_s.index, pc_s.values, linewidth=1.4)
            self.ax3.axhline(0, linewidth=0.8, color="black", linestyle="--")
            self.ax3.set_title("Profit / Loss in Selected Date Range (Rials)")
            self.ax3.tick_params(axis="x", rotation=35, labelsize=8)
            self.ax3.xaxis.set_major_locator(plt.MaxNLocator(10))
            self.ax3.grid(True, linestyle="--", alpha=0.4)

        port_val = p["current_portfolio_value"]
        net_prof = p["net_profit_today"]

        self.lbl_portfolio_value.config(text=f"ارزش فعلی پورتفوی: {port_val:,.0f} ریال")
        self.lbl_net_profit.config(text=f"سود خالص کل تا امروز: {net_prof:,.0f} ریال")
        self.lbl_period_profit.config(text=f"سود/زیان بازه انتخابی: {p['period_net_change']:,.0f} ریال")
        self.lbl_today_profit.config(text=f"سود/زیان آخرین روز: {p['last_day_pnl']:,.0f} ریال")
        self.lbl_status.config(text="بروز شد")

        self.rep_lbl_value.config(text=f"ارزش فعلی پورتفوی: {port_val:,.0f} ریال")
        self.rep_lbl_total_pnl.config(text=f"سود/زیان خالص کل تا امروز: {net_prof:,.0f} ریال")

        self._clear_report_tables()

        for h in p["holdings_rows"]:
            self.holdings_tree.insert("", tk.END, values=(
                f"{h['pnl']:,.0f}",
                f"{h['mkt_val']:,.0f}",
                f"{h['last_px']:,.0f}",
                f"{h['avg_px']:,.0f}",
                f"{h['qty']:,.0f}",
                h["symbol"],
            ))

        for pr in p["period_report_rows"]:
            self.periods_tree.insert("", tk.END, values=(
                f"{pr['pnl']:,.0f}",
                pr["end_date"],
                pr["start_date"],
                pr["period"],
            ))

        for sr in p["symbol_report_rows"]:
            self.sym_report_tree.insert("", tk.END, values=(
                f"{sr['pnl']:,.0f}",
                f"{sr['mkt_val']:,.0f}",
                f"{sr['sell_sum']:,.0f}",
                f"{sr['buy_sum']:,.0f}",
                f"{sr['qty']:,.0f}",
                sr["symbol"],
            ))

        self.fig.tight_layout(pad=1.8)
        self.canvas.draw()

        self.is_busy = False
        self.btn_calc.config(state=tk.NORMAL)
        self.btn_fetch.config(state=tk.NORMAL)
        self.btn_export.config(state=tk.NORMAL)


if __name__ == "__main__":
    init_db()
    root = tk.Tk()
    app = FastTSEPortfolioApp(root)
    root.mainloop()