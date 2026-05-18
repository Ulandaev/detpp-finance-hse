"""
Inference и бэктест для DEF модели на BTC/USDT данных.

Что делает:
  1. Загружает обученную модель из checkpoints/
  2. Прогоняет на тестовых последовательностях
  3. Для каждой последовательности получает торговый сигнал
  4. Симулирует сделки (бэктест)
  5. Считает финансовые метрики: Sharpe Ratio, Win Rate, Drawdown, PnL

Запуск из папки experiments/btc/:
    python ../../scripts/inference.py --model detection_hybrid
    python ../../scripts/inference.py --model next_item
    python ../../scripts/inference.py --model all   (сравнение всех)

Результаты сохраняются в results/backtest_<model>.csv и results/backtest_summary.yaml
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

warnings.filterwarnings("ignore")

# ─── Пути ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent          # experiments/btc/
DATA_DIR = ROOT / "data"                     # переопределяется через --data-dir
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# ─── Параметры бэктеста ──────────────────────────────────────────────────────
COMMISSION = 0.0004          # 0.04% за сделку (Binance taker fee туда + обратно)
HORIZON_BARS = 36            # ~15 минут = ~36 баров при медиане 25 сек
SIGNAL_THRESHOLD = 0.03      # минимальный |сигнал| для входа (после центрирования)
PRESENCE_THRESHOLD = 0.3     # минимальный ô для активного события
INITIAL_CAPITAL = 10_000.0   # стартовый капитал в USDT
POSITION_FRACTION = 0.5      # фиксированная доля капитала на сделку

# ─── Средние доходности классов ───────────────────────────────────────────────
# Загружаются из label_stats.json при старте (см. load_class_means)
CLASS_MEANS: np.ndarray = None


def load_class_means(data_dir: Path) -> np.ndarray:
    """Загружает средние логдоходности классов из label_stats.json."""
    import json
    stats_path = data_dir / "label_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(
            f"{stats_path} не найден. Запустите prepare_dataset.py."
        )
    with open(stats_path) as f:
        stats = json.load(f)
    means = np.array(stats["class_means"])
    print(f"Class means loaded ({len(means)} classes): {means.round(6)}")
    return means


# ─── Загрузка модели ─────────────────────────────────────────────────────────

def load_model(model_name: str):
    """Загружает обученную модель из чекпоинта через hydra конфиг."""
    import hydra
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    import os

    GlobalHydra.instance().clear()
    config_dir = str(ROOT / "configs")

    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name=model_name)

    model = hydra.utils.instantiate(cfg.module)

    ckpt_path = CKPT_DIR / f"{model_name}.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Чекпоинт не найден: {ckpt_path}\n"
            f"Сначала обучите модель: python -m hotpp.train --config-dir configs --config-name {model_name}"
        )

    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded: {ckpt_path}")
    return model, cfg


# ─── Загрузка тестовых данных ─────────────────────────────────────────────────

def load_sequences(split: str = "test"):
    """Загружает последовательности из parquet (train/val/test)."""
    from hotpp.data import HotppDataset
    path = str(DATA_DIR / f"{split}.parquet")
    dataset = HotppDataset(path, min_length=0, max_length=None, position="last")
    return [batch for batch in dataset]


def load_test_sequences():
    return load_sequences("test")


def compute_signal_bias(model, model_name: str) -> float:
    """
    Вычисляет среднее значение сигнала на val-сете.
    Используется для центрирования сигнала перед бэктестом.
    """
    val_path = RESULTS_DIR / f"signals_val_{model_name}.csv"
    if val_path.exists():
        val_sig = pd.read_csv(val_path)
        bias = float(val_sig["signal"].mean())
        print(f"Signal bias (val): {bias:.4f}")
        return bias

    print("Computing signal bias on val set...")
    val_sequences = load_sequences("val")
    val_signals = run_inference(model, val_sequences, model_name)
    val_signals.to_csv(val_path, index=False)
    bias = float(val_signals["signal"].mean())
    print(f"Signal bias (val): {bias:.4f}")
    return bias


# ─── Inference ────────────────────────────────────────────────────────────────

def run_inference(model, sequences, model_name: str):
    """
    Прогоняет модель на каждой тестовой последовательности.

    Возвращает список записей:
      last_timestamp : float  — время последнего наблюдённого события (часы)
      signal         : float  — торговый сигнал [-1, +1]
      expected_return: float  — ожидаемая доходность (%)
      n_active       : int    — число активных голов (ô > threshold)
    """
    from hotpp.data import PaddedBatch

    records = []

    with torch.no_grad():
        for seq in sequences:
            # Готовим батч из одной последовательности (B=1)
            timestamps = torch.tensor(seq["timestamps"], dtype=torch.float32).unsqueeze(0)
            labels = torch.tensor(seq["labels"], dtype=torch.long).unsqueeze(0)
            lengths = torch.tensor([len(seq["timestamps"])], dtype=torch.long)

            x = PaddedBatch({"timestamps": timestamps, "labels": labels}, lengths)

            try:
                outputs, states = model(x, return_states=False)
            except Exception:
                continue

            # Получаем K предсказаний на последнем шаге последовательности
            # outputs: (B=1, L, K*P) — берём последний шаг
            last_ts = seq["timestamps"][-1]

            # Пробуем получить predict_next_k из лосса модели
            try:
                predictions = model._loss.predict_next_k(
                    outputs, states,
                    fields=["timestamps", "labels"],
                    logits_fields_mapping={"labels": "labels_logits"}
                )
                # predictions.payload:
                #   timestamps     : (B, L, K)      — предсказанные времена (дельта от последнего)
                #   labels_logits  : (B, L, K, C)   — логиты классов
                #   _presence      : (B, L, K) bool  — активна ли голова
                #   _presence_prob : (B, L, K) float — вероятность присутствия

                # Берём только последний шаг последовательности (L-1)
                L = lengths[0].item()
                last_idx = L - 1

                pres_prob = predictions.payload.get("_presence_prob", None)
                times     = predictions.payload["timestamps"]      # (1, L, K)
                logits    = predictions.payload["labels_logits"]   # (1, L, K, C)

                if pres_prob is None:
                    # Для не-detection моделей: используем равные веса
                    K = times.shape[-1]
                    pres_prob = torch.ones(1, L, K) * 0.5

                pres = pres_prob[0, last_idx].numpy()         # (K,)
                t_pred = times[0, last_idx].numpy()           # (K,) — дельта в часах
                label_probs = torch.softmax(
                    logits[0, last_idx], dim=-1
                ).numpy()                                      # (K, C)

                # Фильтруем по presence threshold
                active_mask = pres > PRESENCE_THRESHOLD
                n_active = active_mask.sum()

                if n_active == 0:
                    signal = 0.0
                else:
                    active_pres   = pres[active_mask]        # (n,)
                    active_lprobs = label_probs[active_mask] # (n, C)

                    # Вероятность роста и падения (взвешено по presence)
                    # long_prob  = P(класс 2 или 3) — ожидаем рост
                    # short_prob = P(класс 0 или 1) — ожидаем падение
                    w = active_pres / active_pres.sum()

                    # Взвешенный сигнал: E[log_return] = Σ_l p_l * μ_l
                    # Нормируем на max(|μ|) → signal ∈ [-1, +1]
                    # Классы с μ ≈ 0 (средние) почти не влияют на сигнал.
                    expected_ret = active_lprobs @ CLASS_MEANS  # (n,)
                    max_abs = float(np.abs(CLASS_MEANS).max())
                    signal = float(np.sum(w * expected_ret)) / max_abs

                records.append({
                    "last_timestamp": last_ts,
                    "signal": signal,
                    "n_active": int(n_active),
                })

            except Exception as e:
                # Для моделей без predict_next_k (next_item, rmtpp и тд)
                # используем predict_next — предсказание одного следующего события
                try:
                    next_pred = model._loss.predict_next(
                        outputs, states,
                        fields=["timestamps", "labels"],
                        logits_fields_mapping={"labels": "labels_logits"}
                    )
                    L = lengths[0].item()
                    last_idx = L - 1
                    logits_1 = next_pred.payload["labels_logits"][0, last_idx]  # (C,)
                    lp = torch.softmax(logits_1, dim=-1).numpy()
                    max_abs = float(np.abs(CLASS_MEANS).max())
                    signal = float(lp @ CLASS_MEANS) / max_abs
                    records.append({
                        "last_timestamp": last_ts,
                        "signal": signal,
                        "n_active": 1,
                    })
                except Exception:
                    continue

    return pd.DataFrame(records)


# ─── Бэктест ─────────────────────────────────────────────────────────────────

def backtest(signals_df: pd.DataFrame, bars_df: pd.DataFrame,
             signal_bias: float = 0.0) -> pd.DataFrame:
    """
    Симулирует торговлю с фиксированным размером позиции.

    Логика:
      - signal_adj = signal - signal_bias  (убираем систематическое смещение)
      - direction = sign(signal_adj)
      - position_fraction = POSITION_FRACTION (фиксированная доля капитала)
      - PnL_usdt = capital * position_fraction * (price_return - COMMISSION)

    bars_df должен содержать колонки: timestamp_hours, close
    signal_bias — среднее сигнала по val-сету для устранения смещения
    """
    trades = []
    capital = INITIAL_CAPITAL

    bar_times  = bars_df["timestamp_hours"].values
    bar_closes = bars_df["close"].values

    for _, row in signals_df.iterrows():
        signal = row["signal"] - signal_bias   # центрируем

        # Нет уверенного сигнала — пропускаем
        if abs(signal) < SIGNAL_THRESHOLD:
            continue

        direction          = 1 if signal > 0 else -1
        position_fraction  = POSITION_FRACTION

        # Находим индекс бара ближайшего к last_timestamp
        entry_idx = np.searchsorted(bar_times, row["last_timestamp"])
        exit_idx  = entry_idx + HORIZON_BARS

        if exit_idx >= len(bar_closes):
            continue

        entry_price = bar_closes[entry_idx]
        exit_price  = bar_closes[exit_idx]

        # Доходность позиции в долях
        price_return = direction * (exit_price - entry_price) / entry_price
        net_return   = price_return - COMMISSION

        # PnL в USDT
        position_usdt = capital * position_fraction
        pnl_usdt      = position_usdt * net_return
        capital       += pnl_usdt

        trades.append({
            "entry_time":       bar_times[entry_idx],
            "exit_time":        bar_times[exit_idx],
            "direction":        direction,
            "position_fraction": position_fraction,
            "entry_price":      entry_price,
            "exit_price":       exit_price,
            "net_return":       net_return,
            "pnl_usdt":         pnl_usdt,
            "capital":          capital,
            "signal":           signal,
        })

    return pd.DataFrame(trades)


# ─── Финансовые метрики ──────────────────────────────────────────────────────

def compute_metrics(trades_df: pd.DataFrame, model_name: str) -> dict:
    """Считает финансовые метрики по списку сделок."""
    if len(trades_df) == 0:
        return {"model": model_name, "n_trades": 0}

    returns = trades_df["net_return"].values
    capital = trades_df["capital"].values

    # Итоговый PnL в USDT и %
    final_capital = capital[-1]
    total_pnl_usdt = final_capital - INITIAL_CAPITAL
    total_pnl_pct  = total_pnl_usdt / INITIAL_CAPITAL

    # Sharpe по сделкам (аннуализированный)
    # Считаем реальный период теста в днях из временных меток сделок
    test_days = (trades_df["exit_time"].max() - trades_df["entry_time"].min()) / 24.0
    test_days = max(test_days, 1.0)
    periods_per_year = len(returns) * (365.0 / test_days)
    sharpe = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(periods_per_year)

    # Max Drawdown по кривой капитала
    eq = np.concatenate([[INITIAL_CAPITAL], capital])
    running_max  = np.maximum.accumulate(eq)
    drawdowns    = (eq - running_max) / running_max
    max_drawdown = drawdowns.min()

    # Win Rate
    win_rate = (returns > 0).mean()

    # Profit Factor
    wins   = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    profit_factor = wins / losses if losses > 0 else np.inf

    return {
        "model":           model_name,
        "n_trades":        len(trades_df),
        "final_capital":   float(final_capital),
        "total_pnl_usdt":  float(total_pnl_usdt),
        "total_pnl_pct":   float(total_pnl_pct),
        "sharpe_ratio":    float(sharpe),
        "win_rate":        float(win_rate),
        "profit_factor":   float(profit_factor),
        "max_drawdown":    float(max_drawdown),
        "long_trades":     int((trades_df["direction"] == 1).sum()),
        "short_trades":    int((trades_df["direction"] == -1).sum()),
    }


# ─── Buy & Hold baseline ─────────────────────────────────────────────────────

def buy_and_hold_metrics(bars_df: pd.DataFrame) -> dict:
    """Метрики стратегии Buy & Hold за тестовый период."""
    first_price = bars_df["close"].iloc[0]
    last_price  = bars_df["close"].iloc[-1]
    total_return = (last_price - first_price) / first_price
    final_capital = INITIAL_CAPITAL * (1 + total_return)
    return {
        "model":          "buy_and_hold",
        "n_trades":       1,
        "final_capital":  float(final_capital),
        "total_pnl_usdt": float(final_capital - INITIAL_CAPITAL),
        "total_pnl_pct":  float(total_return),
        "sharpe_ratio":   float("nan"),
        "win_rate":       float(total_return > 0),
        "profit_factor":  float("nan"),
        "max_drawdown":   float("nan"),
        "long_trades":    1,
        "short_trades":   0,
    }


# ─── Подготовка bars с временем в часах ──────────────────────────────────────

def load_bars_with_hours(split: str = "test") -> pd.DataFrame:
    """Загружает volume bars с реальными ценами из bars.parquet."""
    bars_path = DATA_DIR / "bars.parquet"
    if not bars_path.exists():
        raise FileNotFoundError(
            f"Файл {bars_path} не найден.\n"
            "Запустите prepare_dataset.py заново для генерации bars.parquet."
        )
    bars = pd.read_parquet(bars_path)
    if split != "all":
        bars = bars[bars["split"] == split].reset_index(drop=True)
    return bars


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_single(model_name: str):
    print(f"\n{'='*60}")
    print(f" Inference: {model_name}")
    print(f"{'='*60}")

    model, cfg = load_model(model_name)
    sequences = load_test_sequences()
    print(f"Test sequences: {len(sequences)}")

    signals_df = run_inference(model, sequences, model_name)
    print(f"Signals computed: {len(signals_df)}")

    if len(signals_df) == 0:
        print("No signals generated!")
        return None

    # Вычисляем смещение сигнала по val-сету
    signal_bias = compute_signal_bias(model, model_name)

    # Сохраняем сигналы
    sig_path = RESULTS_DIR / f"signals_{model_name}.csv"
    signals_df.to_csv(sig_path, index=False)
    print(f"Signals saved: {sig_path}")
    print(f"Signal stats: mean={signals_df.signal.mean():.4f}, "
          f"long={( signals_df.signal - signal_bias >  SIGNAL_THRESHOLD).sum()}, "
          f"short={(signals_df.signal - signal_bias < -SIGNAL_THRESHOLD).sum()}")

    bars_df = load_bars_with_hours()
    trades_df = backtest(signals_df, bars_df, signal_bias=signal_bias)
    print(f"Trades: {len(trades_df)}")

    if len(trades_df) > 0:
        trades_path = RESULTS_DIR / f"backtest_{model_name}.csv"
        trades_df.to_csv(trades_path, index=False)
        print(f"Trades saved: {trades_path}")

    metrics = compute_metrics(trades_df, model_name)

    print(f"\n--- Финансовые метрики: {model_name} ---")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:20s}: {v:.4f}")
        else:
            print(f"  {k:20s}: {v}")

    return metrics


def run_all():
    """Запускает inference для всех обученных моделей и строит сравнительную таблицу."""
    model_names = ["most_popular", "next_item", "rmtpp", "nhp", "ode", "next_k", "diffusion_gru", "hypro_rmtpp", "detection_hybrid"]
    all_metrics = []

    bars_df = load_bars_with_hours()
    bnh = buy_and_hold_metrics(bars_df)
    all_metrics.append(bnh)

    for name in model_names:
        ckpt = CKPT_DIR / f"{name}.ckpt"
        if not ckpt.exists():
            print(f"Skipping {name}: no checkpoint")
            continue
        try:
            m = run_single(name)
            if m:
                all_metrics.append(m)
        except Exception as e:
            print(f"Error for {name}: {e}")

    # Сводная таблица
    summary_df = pd.DataFrame(all_metrics)
    summary_path = RESULTS_DIR / "backtest_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"\n{'='*80}")
    print("СВОДНАЯ ТАБЛИЦА")
    print(f"{'='*80}")
    cols = ["model", "n_trades", "final_capital", "total_pnl_pct", "sharpe_ratio", "win_rate", "max_drawdown"]
    print(summary_df[cols].to_string(index=False))
    print(f"\nСохранено: {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="detection_hybrid",
                        help="Имя модели или 'all' для всех")
    parser.add_argument("--data-dir", default="data",
                        help="Директория с данными (default: data, для 8 классов: data_8cls)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Переопределяем глобальные пути на основе аргументов
    DATA_DIR = ROOT / args.data_dir
    CLASS_MEANS = load_class_means(DATA_DIR)

    if args.model == "all":
        run_all()
    else:
        run_single(args.model)
