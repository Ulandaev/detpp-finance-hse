"""
Визуализация кривых доходности стратегий.

Запуск из experiments/btc/:
    python scripts/plot_backtest.py

Сохраняет: results/equity_curves.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR    = Path(__file__).parent.parent / "data"

# Модели и их параметры отображения
# ── Новые модели (основное сравнение) ──────────────────────────────────────────
MODELS = {
    # 4 класса, CE
    "detection":             dict(label="Detection CE 4cls",          color="#e63946", lw=1.8, ls="-",  zorder=5),
    "detection_hybrid":      dict(label="DetectionHybrid CE 4cls",    color="#c1121f", lw=2.2, ls="-",  zorder=6),
    # 4 класса, Penalty Matrix
    "detection_pm":          dict(label="Detection PM 4cls",          color="#f4a261", lw=1.8, ls="--", zorder=5),
    "detection_hybrid_pm":   dict(label="DetectionHybrid PM 4cls",    color="#e76f51", lw=2.2, ls="--", zorder=6),
    # 8 классов, CE
    "detection_8cls":        dict(label="Detection CE 8cls",          color="#457b9d", lw=1.8, ls="-",  zorder=4),
    "detection_hybrid_8cls": dict(label="DetectionHybrid CE 8cls",    color="#1d3557", lw=2.2, ls="-",  zorder=4),
    # 8 классов, Penalty Matrix
    "detection_pm_8cls":     dict(label="Detection PM 8cls",          color="#2a9d8f", lw=1.8, ls="--", zorder=4),
    "detection_hybrid_pm_8cls": dict(label="DetectionHybrid PM 8cls", color="#264653", lw=2.2, ls="--", zorder=4),
}


def load_equity(model_name: str):
    """Загружает бэктест и строит нарастающую кривую доходности."""
    path = RESULTS_DIR / f"backtest_{model_name}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if len(df) == 0:
        return None
    df = df.sort_values("entry_time").reset_index(drop=True)
    df["cum_pnl"] = (df["pnl_usdt"] / 10000).cumsum()  # накопленный PnL в долях от начального капитала
    df["trade_no"] = np.arange(1, len(df) + 1)
    return df


def load_btc_price():
    """Восстанавливает ценовой ряд из test parquet."""
    test_path = DATA_DIR / "test.parquet"
    if not test_path.exists():
        return None
    test_df = pd.read_parquet(test_path)

    all_ts, all_labels = [], []
    for _, row in test_df.iterrows():
        all_ts.extend(row["timestamps"])
        all_labels.extend(row["labels"])

    ts_arr  = np.array(all_ts)
    lbl_arr = np.array(all_labels)
    unique_idx = np.unique(ts_arr, return_index=True)[1]
    ts_unique  = ts_arr[unique_idx]
    lbl_unique = lbl_arr[unique_idx]

    midpoints  = np.array([-0.00062, -0.00015, +0.00015, +0.00062])
    log_ret    = midpoints[lbl_unique]
    prices     = 80000.0 * np.exp(np.cumsum(log_ret))

    return pd.DataFrame({"timestamp_hours": ts_unique, "price": prices})


def main():
    fig = plt.figure(figsize=(14, 9))
    gs  = gridspec.GridSpec(3, 2, figure=fig,
                            height_ratios=[2.5, 1.2, 1.2],
                            hspace=0.45, wspace=0.35)

    ax_equity  = fig.add_subplot(gs[0, :])   # кривые доходности — во всю ширину
    ax_price   = fig.add_subplot(gs[1, :])   # цена BTC
    ax_ntr     = fig.add_subplot(gs[2, 0])   # число сделок
    ax_summary = fig.add_subplot(gs[2, 1])   # текстовая таблица

    # ── 1. Кривые доходности ────────────────────────────────────────────────
    ax_equity.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6)

    for model_name, style in MODELS.items():
        df = load_equity(model_name)
        if df is None:
            continue
        # Строим по номеру сделки (сравнение без временного смещения)
        ax_equity.plot(
            df["trade_no"], df["cum_pnl"] * 100,
            label=style["label"],
            color=style["color"],
            lw=style["lw"],
            zorder=style["zorder"],
        )
        # Финальное значение
        final = df["cum_pnl"].iloc[-1] * 100
        ax_equity.annotate(
            f"{final:+.2f}%",
            xy=(df["trade_no"].iloc[-1], final),
            xytext=(4, 0), textcoords="offset points",
            fontsize=8, color=style["color"], va="center",
        )

    ax_equity.set_title("Кривая накопленной доходности стратегий", fontsize=13, fontweight="bold")
    ax_equity.set_xlabel("Номер сделки")
    ax_equity.set_ylabel("Накопленный PnL (%)")
    ax_equity.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax_equity.grid(True, alpha=0.3)

    # ── 2. Цена BTC ──────────────────────────────────────────────────────────
    price_df = load_btc_price()
    if price_df is not None:
        # Нормируем к первой цене
        p0 = price_df["price"].iloc[0]
        ax_price.plot(
            price_df["timestamp_hours"],
            (price_df["price"] / p0 - 1) * 100,
            color="#1d3557", lw=1.2, alpha=0.8,
        )
        ax_price.set_title("Цена BTC (синтетическая, нарастающий %)", fontsize=10)
        ax_price.set_xlabel("Время (часы с начала эпохи)")
        ax_price.set_ylabel("Изменение (%)")
        ax_price.axhline(0, color="gray", lw=0.6, ls="--")
        ax_price.grid(True, alpha=0.25)

    # ── 3. Число сделок ───────────────────────────────────────────────────────
    names, counts, colors_ = [], [], []
    for model_name, style in MODELS.items():
        df = load_equity(model_name)
        if df is None:
            continue
        names.append(style["label"])
        counts.append(len(df))
        colors_.append(style["color"])

    bars = ax_ntr.barh(names, counts, color=colors_, edgecolor="white", height=0.6)
    for bar, cnt in zip(bars, counts):
        ax_ntr.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    str(cnt), va="center", fontsize=9)
    ax_ntr.set_title("Число сделок", fontsize=10)
    ax_ntr.set_xlabel("Количество")
    ax_ntr.grid(axis="x", alpha=0.3)

    # ── 4. Сводная таблица ────────────────────────────────────────────────────
    ax_summary.axis("off")
    summary_path = RESULTS_DIR / "backtest_summary.csv"
    if summary_path.exists():
        s = pd.read_csv(summary_path)
        # Оставляем только нужные строки
        keep = list(MODELS.keys())
        s = s[s["model"].isin(keep)].copy()
        s["Sharpe"]   = s["sharpe_ratio"].map(lambda x: f"{x:.1f}")
        s["Win%"]     = (s["win_rate"] * 100).map(lambda x: f"{x:.0f}%")
        s["Max DD"]   = (s["max_drawdown"] * 100).map(lambda x: f"{x:.1f}%")
        s["Total PnL"] = (s["total_pnl_pct"] * 100).map(lambda x: f"{x:+.1f}%")
        s["Model"]    = s["model"].map(lambda m: MODELS[m]["label"] if m in MODELS else m)

        table_data = s[["Model", "Sharpe", "Win%", "Max DD", "Total PnL"]].values.tolist()
        col_labels = ["Модель", "Sharpe", "Win%", "Max DD", "Total PnL"]

        tbl = ax_summary.table(
            cellText=table_data,
            colLabels=col_labels,
            cellLoc="center", loc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1, 1.6)

        # Выделяем строку DEF
        for (row, col), cell in tbl.get_celld().items():
            if row == 0:
                cell.set_facecolor("#1d3557")
                cell.set_text_props(color="white", fontweight="bold")
            elif row > 0 and table_data[row - 1][0].startswith("DEF"):
                cell.set_facecolor("#ffe8e8")
                cell.set_text_props(fontweight="bold")

    ax_summary.set_title("Сводная таблица", fontsize=10, pad=12)

    # ── Сохранение ────────────────────────────────────────────────────────────
    out_path = RESULTS_DIR / "equity_curves.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
