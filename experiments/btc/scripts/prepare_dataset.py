"""
Строит Volume Bars из тиков BTC/USDT и сохраняет в формат HoTPP (parquet).

Что делает:
  1. Читает все zip-архивы aggTrades из data/raw/
  2. Строит Volume Bars: каждый бар закрывается когда накоплено VOLUME_THRESHOLD BTC
  3. Вычисляет лог-доходность каждого бара: r = log(close / prev_close)
  4. Делит r на NUM_CLASSES квантильных бинов → метка события
  5. Нарезает на последовательности (окна) длиной SEQ_LEN
  6. Сохраняет train/val/test parquet в data/

Формат parquet (один ряд = одна последовательность):
  id         : int   — номер последовательности
  timestamps : array of float — время закрытия баров в часах от первого бара
  labels     : array of int   — квантильный класс лог-доходности (0..NUM_CLASSES-1)

Запуск:
    python experiments/btc/scripts/prepare_dataset.py

Параметры можно менять в секции CONFIG ниже.
"""

import argparse
import json
import zipfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

# ─── CONFIG ────────────────────────────────────────────────────────────────────
VOLUME_THRESHOLD = 10.0   # BTC на один бар (меньше = больше баров)
SEQ_LEN = 128             # длина одной последовательности (событий)
SEQ_STRIDE = 64           # шаг между последовательностями
TRAIN_FRAC = 0.7          # доля train от всех баров
VAL_FRAC = 0.15           # доля val; остаток → test
# ───────────────────────────────────────────────────────────────────────────────

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"


# ── Шаг 1: Читаем тики ────────────────────────────────────────────────────────

def read_zip(zip_path: Path) -> pd.DataFrame:
    """Читает один дневной zip-архив aggTrades."""
    with zipfile.ZipFile(zip_path) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            df = pd.read_csv(f, header=None, names=[
                "agg_id", "price", "qty",
                "first_id", "last_id",
                "timestamp", "is_buyer_maker", "is_best"
            ])
    df["price"] = df["price"].astype("float32")
    df["qty"] = df["qty"].astype("float32")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="us")
    return df[["timestamp", "price", "qty"]]


# ── Шаг 2: Строим Volume Bars ─────────────────────────────────────────────────

def build_volume_bars(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """
    Из потока тиков строит Volume Bars.

    Каждый бар закрывается когда суммарный объём достиг threshold BTC.
    Возвращает DataFrame с колонками:
      timestamp — время закрытия бара (момент последнего тика бара)
      open, high, low, close — цены
      volume — фактический объём бара (≥ threshold)
    """
    bars = []
    cum_vol = 0.0
    bar_open = None
    bar_high = -np.inf
    bar_low = np.inf

    for ts, price, qty in zip(df["timestamp"], df["price"], df["qty"]):
        if bar_open is None:
            bar_open = price

        cum_vol += qty
        if price > bar_high:
            bar_high = price
        if price < bar_low:
            bar_low = price
        bar_close = price

        if cum_vol >= threshold:
            bars.append({
                "timestamp": ts,
                "open": bar_open,
                "high": float(bar_high),
                "low": float(bar_low),
                "close": float(bar_close),
                "volume": float(cum_vol),
            })
            cum_vol = 0.0
            bar_open = None
            bar_high = -np.inf
            bar_low = np.inf

    return pd.DataFrame(bars)


# ── Шаг 3: Назначаем метки ────────────────────────────────────────────────────

def assign_labels(bars: pd.DataFrame, n_classes: int, train_end: int):
    """
    Вычисляет лог-доходность r = log(close_i / close_{i-1}).
    Делит r на n_classes равных по частоте бинов (квантили только по train).

    Возвращает bars с новой колонкой 'label' (0..n_classes-1)
    и массив границ quantiles для последующего применения к val/test.
    """
    bars = bars.copy()
    bars["log_return"] = np.log(bars["close"] / bars["close"].shift(1))
    bars = bars.dropna().reset_index(drop=True)

    # Квантили только по обучающей части — важно для исключения data leakage
    train_end_adj = min(train_end, len(bars) - 1)
    train_returns = bars["log_return"].iloc[:train_end_adj]
    quantiles = np.quantile(train_returns, np.linspace(0, 1, n_classes + 1))
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf

    bars["label"] = pd.cut(
        bars["log_return"],
        bins=quantiles,
        labels=range(n_classes),
        include_lowest=True,
    ).astype(int)

    return bars, quantiles


# ── Шаг 4: Нарезаем на последовательности ────────────────────────────────────

def make_sequences(bars: pd.DataFrame, seq_len: int, stride: int):
    """
    Нарезает DataFrame баров на последовательности (окна).

    Возвращает список словарей:
      id         — порядковый номер
      timestamps — список времён в часах от Unix epoch
      labels     — список меток
    """
    sequences = []
    n = len(bars)

    for start in range(0, n - seq_len + 1, stride):
        chunk = bars.iloc[start: start + seq_len]
        timestamps = (
            (chunk["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds() / 3600.0
        ).tolist()
        labels = chunk["label"].tolist()
        sequences.append({
            "id": len(sequences),
            "timestamps": timestamps,
            "labels": labels,
        })

    return sequences


# ── Шаг 5: Сохраняем parquet ──────────────────────────────────────────────────

def save_parquet(sequences: list, path: Path):
    """
    Сохраняет список последовательностей в parquet.
    Каждый ряд = одна последовательность.
    Колонки: id (int64), timestamps (list<float>), labels (list<int>)
    """
    ids = [s["id"] for s in sequences]
    timestamps = [s["timestamps"] for s in sequences]
    labels = [s["labels"] for s in sequences]

    table = pa.table({
        "id": pa.array(ids, type=pa.int64()),
        "timestamps": pa.array(timestamps, type=pa.list_(pa.float64())),
        "labels": pa.array(labels, type=pa.list_(pa.int64())),
    })
    pq.write_table(table, path)
    print(f"  saved {len(sequences)} sequences → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Prepare BTC/USDT Volume Bars dataset.")
    parser.add_argument("--num-classes", type=int, default=4,
                        help="Number of quantile label classes (default: 4)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: data/ for 4 classes, data_Ncls/ for others)")
    args = parser.parse_args()

    num_classes = args.num_classes
    base_dir = Path(__file__).parent.parent
    if args.output_dir:
        data_dir = Path(args.output_dir)
    elif num_classes == 4:
        data_dir = base_dir / "data"
    else:
        data_dir = base_dir / f"data_{num_classes}cls"

    # 1. Собираем все тики
    zip_files = sorted(RAW_DIR.glob("BTCUSDT-aggTrades-*.zip"))
    if not zip_files:
        print(f"ERROR: No zip files found in {RAW_DIR}")
        print("Run download_data.py first.")
        return

    print(f"Found {len(zip_files)} zip files. Reading ticks...")
    all_ticks = []
    for zf in zip_files:
        print(f"  reading {zf.name}...")
        all_ticks.append(read_zip(zf))

    ticks = pd.concat(all_ticks, ignore_index=True)
    ticks = ticks.sort_values("timestamp").reset_index(drop=True)
    print(f"Total ticks: {len(ticks):,}")

    # 2. Строим Volume Bars
    print(f"\nBuilding volume bars (threshold={VOLUME_THRESHOLD} BTC)...")
    bars = build_volume_bars(ticks, VOLUME_THRESHOLD)
    print(f"Total bars: {len(bars):,}")
    print(f"Avg bar duration: {bars['timestamp'].diff().dt.total_seconds().mean():.1f} sec")

    # 3. Разбиваем по времени на train/val/test
    n = len(bars)
    train_end = int(n * TRAIN_FRAC)
    val_end = int(n * (TRAIN_FRAC + VAL_FRAC))

    train_bars = bars.iloc[:train_end].copy()
    val_bars = bars.iloc[train_end:val_end].copy()
    test_bars = bars.iloc[val_end:].copy()

    print(f"\nSplit:")
    print(f"  train: {len(train_bars):,} bars  ({train_bars['timestamp'].iloc[0].date()} — {train_bars['timestamp'].iloc[-1].date()})")
    print(f"  val:   {len(val_bars):,} bars  ({val_bars['timestamp'].iloc[0].date()} — {val_bars['timestamp'].iloc[-1].date()})")
    print(f"  test:  {len(test_bars):,} bars  ({test_bars['timestamp'].iloc[0].date()} — {test_bars['timestamp'].iloc[-1].date()})")

    # 4. Назначаем метки (квантили только по train)
    print(f"\nAssigning {num_classes} quantile labels...")

    train_bars, quantiles = assign_labels(train_bars, num_classes, train_end=len(train_bars))
    np.save(data_dir / "label_quantiles.npy", quantiles) if data_dir.exists() else None
    print(f"  quantile boundaries: {[f'{q*100:.3f}%' for q in quantiles[1:-1]]}")

    # Применяем те же квантили к val и test
    for split_bars in [val_bars, test_bars]:
        split_bars["log_return"] = np.log(split_bars["close"] / split_bars["close"].shift(1))
        split_bars.dropna(inplace=True)
        split_bars.reset_index(drop=True, inplace=True)
        split_bars["label"] = pd.cut(
            split_bars["log_return"],
            bins=quantiles,
            labels=range(num_classes),
            include_lowest=True,
        ).astype(int)

    # Считаем распределение меток по train
    label_counts = train_bars["label"].value_counts().sort_index()
    print(f"  label distribution (train): {label_counts.to_dict()}")

    # 5. Нарезаем на последовательности и сохраняем
    print(f"\nMaking sequences (len={SEQ_LEN}, stride={SEQ_STRIDE})...")

    data_dir.mkdir(parents=True, exist_ok=True)
    for name, split_bars in [("train", train_bars), ("val", val_bars), ("test", test_bars)]:
        seqs = make_sequences(split_bars, SEQ_LEN, SEQ_STRIDE)
        save_parquet(seqs, data_dir / f"{name}.parquet")

    # 6. Сохраняем label_stats.json — нужен для PenaltyMatrixLoss
    # Средняя логдоходность каждого класса по train (только train, без утечки данных)
    class_means = [
        float(train_bars.loc[train_bars["label"] == k, "log_return"].mean())
        for k in range(num_classes)
    ]
    label_stats = {
        "num_classes": num_classes,
        "class_means": class_means,
        "class_boundaries": [float(q) for q in quantiles],
    }
    with open(data_dir / "label_stats.json", "w") as f:
        json.dump(label_stats, f, indent=2)
    print(f"\nLabel stats (class means from train):")
    for k, m in enumerate(class_means):
        print(f"  class {k}: mean log-return = {m:.6f}")

    # 7. Сохраняем квантили и все бары с реальными ценами для бэктеста и графиков
    np.save(data_dir / "label_quantiles.npy", quantiles)
    print(f"\nSaving bars with real prices...")
    all_bars = pd.concat([train_bars, val_bars, test_bars], ignore_index=True)
    all_bars["timestamp_hours"] = (
        (all_bars["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds() / 3600.0
    )
    all_bars["split"] = (
        ["train"] * len(train_bars) +
        ["val"]   * len(val_bars) +
        ["test"]  * len(test_bars)
    )
    bars_table = pa.table({
        "timestamp_hours": pa.array(all_bars["timestamp_hours"].tolist(), type=pa.float64()),
        "close":           pa.array(all_bars["close"].tolist(),           type=pa.float64()),
        "open":            pa.array(all_bars["open"].tolist(),            type=pa.float64()),
        "high":            pa.array(all_bars["high"].tolist(),            type=pa.float64()),
        "low":             pa.array(all_bars["low"].tolist(),             type=pa.float64()),
        "volume":          pa.array(all_bars["volume"].tolist(),          type=pa.float64()),
        "label":           pa.array(all_bars["label"].tolist(),           type=pa.int64()),
        "split":           pa.array(all_bars["split"].tolist(),           type=pa.string()),
    })
    pq.write_table(bars_table, data_dir / "bars.parquet")
    print(f"  saved {len(all_bars):,} bars → {data_dir / 'bars.parquet'}")

    print(f"\nDone! Dataset ready in {data_dir}/")
    print(f"  label_quantiles.npy — границы бинов")
    print(f"  label_stats.json    — средние логдоходности по классам (для PenaltyMatrixLoss)")
    print(f"  bars.parquet        — все бары с реальными ценами (для бэктеста и графиков)")


if __name__ == "__main__":
    main()
