#!/bin/bash
# Запускает все эксперименты последовательно.
# Использует окружение detpp-btc (оригинальный hotpp-benchmark с PyPI 0.6.8).
#
# Запуск из корня проекта:
#   bash experiments/btc/run_all.sh
#
# Или одну модель:
#   bash experiments/btc/run_all.sh detection_hybrid

set -e

PYTHON=~/miniconda3/envs/detpp-btc/bin/python

cd experiments/btc

run_model() {
    local name=$1
    echo ""
    echo "================================================================"
    echo " $name"
    echo "================================================================"
    $PYTHON -m hotpp.train --config-dir configs --config-name "$name"
}

# Если передан аргумент — запускаем только его
if [ -n "$1" ]; then
    run_model "$1"
    exit 0
fi

# Иначе запускаем все по порядку
run_model most_popular        # ~1  мин  — случайный baseline, 0 эпох
run_model next_item           # ~5  мин  — autoregressive (IFTPP-style)
run_model rmtpp               # ~5  мин  — intensity-based autoregressive
run_model nhp                 # ~15 мин  — Neural Hawkes Process (медленно!)
run_model ode                 # ~15 мин  — ODE-GRU (медленно!)
run_model next_k              # ~5  мин  — pairwise loss (без matching)
run_model diffusion_gru       # ~15 мин  — diffusion baseline
run_model hypro_rmtpp         # ~10 мин  — HYPRO (нужен готовый rmtpp.ckpt!)
run_model detection_hybrid    # ~10 мин  — DEF (наш метод)

echo ""
echo "================================================================"
echo " Все эксперименты завершены. Результаты в experiments/btc/results/"
echo " Таблица: $PYTHON experiments/btc/scripts/collect_results.py"
echo "================================================================"
