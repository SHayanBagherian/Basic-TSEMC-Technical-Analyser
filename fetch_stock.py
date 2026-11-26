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
CACHE_FILE = "price_cache.pkl"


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


class FastTSEPortfolioApp:
    def __init__(self, root):
        self.root = root
        self.root.title("پرتفوی سریع بورس ایران")
        self.root.geometry("1260x780")

        self.today_jalali = jdatetime.date.today().strftime("%Y-%m-%d")
        self.price_cache = self.load_disk_cache()
        self.is_busy = False
        self.latest_export_df = pd.DataFrame()

        self.setup_ui()
        self.load_trades()

        self.root.after(150, lambda: self.start_refresh(force_download=False))

    def load_disk_cache(self):
        if os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return {}
        return {}

    def save_disk_cache(self):
        try:
            with open(CACHE_FILE, "wb") as f:
                pickle.dump(self.price_cache, f)
        except Exception:
            pass

    def setup_ui(self):
        # فریم سمت راست: ثبت معامله و جدول
        right_frame = ttk.Frame(self.root, padding=8)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)

        input_group = ttk.LabelFrame(right_frame, text="ثبت خرید / فروش", padding=8)
        input_group.pack(fill=tk.X, pady=4)

        ttk.Label(input_group, text="نماد:").grid(row=0, column=1, sticky=tk.E, pady=3)
        self.entry_symbol = ttk.Entry(input_group, width=18, justify="right")
        self.entry_symbol.grid(row=0, column=0, pady=3)

        ttk.Label(input_group, text="نوع:").grid(row=1, column=1, sticky=tk.E, pady=3)
        self.combo_type = ttk.Combobox(input_group, values=["خرید", "فروش"], width=15, state="readonly", justify="right")
        self.combo_type.current(0)
        self.combo_type.grid(row=1, column=0, pady=3)

        ttk.Label(input_group, text="تعداد:").grid(row=2, column=1, sticky=tk.E, pady=3)
        self.entry_qty = ttk.Entry(input_group, width=18)
        self.entry_qty.grid(row=2, column=0, pady=3)

        ttk.Label(input_group, text="مبلغ کل (با کارمزد):").grid(row=3, column=1, sticky=tk.E, pady=3)
        self.entry_total = ttk.Entry(input_group, width=18)
        self.entry_total.grid(row=3, column=0, pady=3)

        ttk.Label(input_group, text="تاریخ (YYYY-MM-DD):").grid(row=4, column=1, sticky=tk.E, pady=3)
        self.entry_date = ttk.Entry(input_group, width=18)
        self.entry_date.insert(0, self.today_jalali)
        self.entry_date.grid(row=4, column=0, pady=3)

        ttk.Button(input_group, text="ثبت معامله", command=self.add_trade).grid(
            row=5, column=0, columnspan=2, pady=6, sticky=tk.EW
        )

        list_group = ttk.LabelFrame(right_frame, text="معاملات ثبت‌شده", padding=4)
        list_group.pack(fill=tk.BOTH, expand=True, pady=4)

        cols = ("date", "unit", "total", "qty", "type", "symbol", "id")
        self.tree = ttk.Treeview(list_group, columns=cols, show="headings", height=14)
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

        # فریم سمت چپ: کنترل‌ها، آمار ریالی و ۳ چارت
        left_frame = ttk.Frame(self.root, padding=8)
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

        # نوار وضعیت و آمارهای ریالی
        stats_frame = ttk.Frame(left_frame, padding=4)
        stats_frame.pack(fill=tk.X)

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

        for _, r in df.iterrows():
            t_label = "خرید" if r["trade_type"] == "BUY" else "فروش"
            unit_avg = r["total_amount"] / r["quantity"]
            self.tree.insert("", tk.END, values=(
                r["trade_date"], f"{unit_avg:,.0f}", f"{r['total_amount']:,.0f}",
                r["quantity"], t_label, r["symbol"], r["id"]
            ))

    def get_symbol_series(self, symbol, start_date, end_date, force_download=False):
        cache_key = f"{symbol}_{end_date}"
        if not force_download and cache_key in self.price_cache:
            s = self.price_cache[cache_key]
            return s[s.index >= start_date]

        try:
            df = fpy.Get_Price_History(
                stock=symbol,
                start_date="1398-01-01",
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
                s = df.set_index(date_col)[price_col].sort_index()
                s = s[~s.index.duplicated(keep="last")]
                self.price_cache[cache_key] = s
                self.save_disk_cache()
                return s[s.index >= start_date]
        except Exception as e:
            print(f"خطا در دریافت {symbol}: {e}")
        return pd.Series(dtype=float)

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

    def _compute_worker(self, start_date, end_date, selected_sym, force_download):
        try:
            conn = sqlite3.connect(DB_FILE)
            trades = pd.read_sql_query("SELECT * FROM trades ORDER BY trade_date ASC", conn)
            conn.close()

            if trades.empty:
                self.latest_export_df = pd.DataFrame()
                self.root.after(0, lambda: self._finish_empty("هیچ معامله‌ای ثبت نشده است."))
                return

            all_symbols = trades["symbol"].unique().tolist()
            first_buy_trades = trades[trades["trade_type"] == "BUY"]
            first_trade_date = (
                first_buy_trades["trade_date"].min()
                if not first_buy_trades.empty
                else trades["trade_date"].min()
            )
            max_target_date = max(end_date, self.today_jalali)

            sym_series_map = {}
            all_dates_set = set()
            for sym in all_symbols:
                s = self.get_symbol_series(sym, "1398-01-01", max_target_date, force_download=force_download)
                if not s.empty:
                    sym_series_map[sym] = s
                    all_dates_set.update(s.index.tolist())

            if not all_dates_set:
                self.latest_export_df = pd.DataFrame()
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

            # آماده‌سازی دیتافریم خروجی کامل از بازه اولین خرید تا امروز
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

            # فیلتر بازه زمانی نمایش در چارت‌ها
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
                "net_profit_today": net_profit_today,
                "period_net_change": period_net_change,
                "last_day_pnl": last_day_pnl,
            }
            self.root.after(0, lambda: self._render_charts(payload))

        except Exception as e:
            self.root.after(0, lambda: self._finish_empty(f"خطا: {e}"))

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

    def _finish_empty(self, msg):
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

        self.lbl_net_profit.config(text=f"سود خالص کل تا امروز: {p['net_profit_today']:,.0f} ریال")
        self.lbl_period_profit.config(text=f"سود/زیان بازه انتخابی: {p['period_net_change']:,.0f} ریال")
        self.lbl_today_profit.config(text=f"سود/زیان آخرین روز: {p['last_day_pnl']:,.0f} ریال")
        self.lbl_status.config(text="بروز شد")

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