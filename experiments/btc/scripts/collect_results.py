"""
Собирает результаты всех экспериментов из results/*.yaml
и печатает сравнительную таблицу.

Запуск из корня проекта:
    python experiments/btc/scripts/collect_results.py
"""

import yaml
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"

# Метрики которые нас интересуют и их отображаемые имена
METRICS = {
    "test/T-mAP":                    "T-mAP ↑",
    "test/optimal-transport-distance":"OTD ↓",
    "test/next-item-accuracy":        "Next-acc ↑",
    "test/next-item-mae":             "Next-MAE ↓",
    "test/horizon-max-f-score":       "F-score ↑",
    "test/mean-predicted-length":     "Pred len",
    "test/mean-target-length":        "True len",
}

# Порядок моделей в таблице
MODEL_ORDER = ["most_popular", "next_item", "next_k", "detection", "detection_hybrid"]
MODEL_NAMES = {
    "most_popular":      "Most Popular (baseline)",
    "next_item":         "Next Item / autoregressive",
    "next_k":            "Next-K (pairwise loss)",
    "detection":         "DEF",
    "detection_hybrid":  "DEF + next-item (hybrid)",
}


def load_result(yaml_path):
    with open(yaml_path) as f:
        return yaml.safe_load(f)


def main():
    results = {}
    for yaml_path in RESULTS_DIR.glob("*.yaml"):
        name = yaml_path.stem
        data = load_result(yaml_path)
        if data:
            results[name] = data

    if not results:
        print(f"Нет результатов в {RESULTS_DIR}")
        print("Сначала запустите: bash experiments/btc/run_all.sh")
        return

    # Заголовок
    col_w = 28
    metric_w = 12
    header = f"{'Модель':<{col_w}}" + "".join(f"{m:>{metric_w}}" for m in METRICS.values())
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    # Строки таблицы
    for model_key in MODEL_ORDER:
        if model_key not in results:
            continue
        data = results[model_key]
        name = MODEL_NAMES.get(model_key, model_key)
        row = f"{name:<{col_w}}"
        for metric_key in METRICS:
            val = data.get(metric_key, None)
            if val is None:
                row += f"{'—':>{metric_w}}"
            elif "accuracy" in metric_key or "T-mAP" in metric_key or "f-score" in metric_key:
                row += f"{val*100:>{metric_w-1}.1f}%"
            elif "mae" in metric_key or "distance" in metric_key or "length" in metric_key:
                row += f"{val:>{metric_w}.3f}"
            else:
                row += f"{val:>{metric_w}.4f}"
        print(row)

    print("=" * len(header))
    print("\nT-mAP: выше = лучше | OTD: ниже = лучше | Next-acc: выше = лучше")
    print("Pred len / True len: чем ближе друг к другу — тем лучше калибровка")


if __name__ == "__main__":
    main()
