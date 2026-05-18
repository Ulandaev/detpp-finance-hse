"""
Кривые накопленной доходности стратегий по времени (USDT).

Запуск из experiments/btc/:
    python scripts/plot_equity.py

Сохраняет: results/equity_time.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT        = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"
DATA_DIR    = ROOT / "data"

# ── Параметры ─────────────────────────────────────────────────────────────────
MODELS = {
    "detection_hybrid": dict(label="DEF (наш метод)", color="#e63946", lw=2.5, zorder=5),
    "next_item":        dict(label="Next Item (IFTPP)", color="#457b9d", lw=1.5, zorder=3),
    "rmtpp":            dict(label="RMTPP",             color="#2a9d8f", lw=1.5, zorder=3),
    "diffusion_gru":    dict(label="Diffusion GRU",     color="#f4a261", lw=1.5, zorder=3),
    "hypro_rmtpp":      dict(label="HYPRO",             color="#8338ec", lw=1.5, zorder=3),
}


# ── Реальные цены BTC из bars.parquet ─────────────────────────────────────────
def load_real_prices() -> pd.DataFrame:
    """
    Читает тестовые Volume Bars из bars.parquet,
    возвращает DataFrame с колонками [datetime, price].
    """
    bars = pd.read_parquet(DATA_DIR / "bars.parquet")
    bars = bars[bars["split"] == "test"].copy()
    bars["datetime"] = pd.to_datetime(bars["timestamp_hours"] * 3600, unit="s")
    return bars[["datetime", "close"]].rename(columns={"close": "price"}).reset_index(drop=True)


def hours_to_dt(hours: float) -> pd.Timestamp:
    """Конвертирует 'часы с Unix-эпохи' → datetime."""
    return pd.to_datetime(hours * 3600, unit="s")


# ── Кривая доходности модели ───────────────────────────────────────────────────
def build_equity_curve(model_name: str, price_df: pd.DataFrame):
    """
    Читает бэктест-файл, в котором уже хранится колонка capital (USDT).
    Возвращает (datetimes, equity_usdt).
    """
    path = RESULTS_DIR / f"backtest_{model_name}.csv"
    if not path.exists():
        return None, None

    trades = pd.read_csv(path)
    if len(trades) == 0:
        return None, None

    trades = trades.sort_values("entry_time").reset_index(drop=True)
    trades["exit_dt"] = trades["exit_time"].apply(hours_to_dt)

    # Стартовая точка — первый момент тест-периода, капитал 10 000 USDT
    times  = [price_df["datetime"].iloc[0]]
    equity = [10_000.0]

    for _, row in trades.iterrows():
        times.append(row["exit_dt"])
        equity.append(row["capital"])

    return pd.to_datetime(times), np.array(equity)


# ── Buy & Hold ─────────────────────────────────────────────────────────────────
def build_bnh_curve(price_df: pd.DataFrame):
    """Buy & Hold: купили 1 BTC в начале, держим всё тест-время."""
    p0     = price_df["price"].iloc[0]
    cap0   = 10_000.0
    equity = cap0 / p0 * price_df["price"].values  # в USDT
    return price_df["datetime"].values, equity


# ── Основной график ────────────────────────────────────────────────────────────
def main():
    print("Загружаем реальные цены BTC...")
    price_df = load_real_prices()
    print(f"  {len(price_df)} секундных баров, "
          f"{price_df['datetime'].iloc[0]} — {price_df['datetime'].iloc[-1]}")

    fig, ax = plt.subplots(figsize=(14, 7))

    # Buy & Hold
    bnh_times, bnh_eq = build_bnh_curve(price_df)
    ax.plot(bnh_times, bnh_eq,
            label="Buy & Hold (BTC)", color="#adb5bd",
            lw=1.5, ls="--", zorder=2, alpha=0.85)

    # Базовая линия — начальный капитал
    ax.axhline(10_000, color="gray", lw=0.7, ls=":", alpha=0.5)

    # Стратегии
    for model_name, style in MODELS.items():
        times, equity = build_equity_curve(model_name, price_df)
        if times is None:
            continue

        ax.step(times, equity,
                where="post",
                label=style["label"],
                color=style["color"],
                lw=style["lw"],
                zorder=style["zorder"])

        # Финальное значение в USDT
        final = equity[-1]
        pct   = (final / 10_000 - 1) * 100
        ax.annotate(
            f"{pct:+.1f}%",
            xy=(times[-1], final),
            xytext=(6, 0), textcoords="offset points",
            fontsize=9, color=style["color"],
            fontweight="bold", va="center",
        )

    # ── Оформление ─────────────────────────────────────────────────────────────
    ax.set_title("Кривая доходности стратегий — BTC/USDT тест-период\n"
                 "Начальный капитал: 10 000 USDT",
                 fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("Капитал (USDT)", fontsize=11)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    fig.autofmt_xdate(rotation=0, ha="center")

    ax.legend(loc="upper left", fontsize=10, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Подпись: зона тест-периода
    x_start = price_df["datetime"].iloc[0]
    x_end   = price_df["datetime"].iloc[-1]
    ax.set_xlim(x_start, x_end)

    plt.tight_layout()

    out_path = RESULTS_DIR / "equity_time.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
