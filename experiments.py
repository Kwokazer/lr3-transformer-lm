"""
experiments.py — Автоматический запуск серий экспериментов.

Реализует план экспериментов A–E из отчёта:
  A: число слоёв (n_layers)
  B: число голов (n_heads)
  C: размерность модели (d_model)
  D: тип позиционного кодирования
  E: длина контекста (bptt)
  F: сравнение Transformer vs LSTM

Каждый эксперимент запускается 3 раза с разными seed для
статистической достоверности (требование ЛР3).
"""

import json
import os
from copy import deepcopy

from config import ExperimentConfig, ModelConfig, TrainConfig, DataConfig
from train import run_experiment


# Базовая конфигурация (общая для всех экспериментов)
BASE_MODEL = ModelConfig(
    model_type="Transformer",
    d_model=256,
    n_heads=8,
    n_layers=4,
    d_ff=512,
    dropout=0.2,
    pos_encoding="sinusoidal",
)

BASE_TRAIN = TrainConfig(
    epochs=15,        # сокращённые эпохи для серии экспериментов
    batch_size=32,
    bptt=128,
    lr=3e-4,
    seed=42,
)

SEEDS = [42, 123, 456]  # 3 прогона для статистики


def make_configs(experiment_name: str) -> list[ExperimentConfig]:
    """Генерирует список конфигураций для заданного эксперимента."""
    configs = []

    if experiment_name == "A_layers":
        # Эксперимент A: число слоёв
        for n_layers in [1, 2, 4, 6, 8]:
            for seed in SEEDS:
                m = deepcopy(BASE_MODEL)
                m.n_layers = n_layers
                t = deepcopy(BASE_TRAIN)
                t.seed = seed
                configs.append(ExperimentConfig(
                    name=f"A_layers{n_layers}_s{seed}",
                    model=m, train=t, data=DataConfig(),
                ))

    elif experiment_name == "B_heads":
        # Эксперимент B: число голов (d_model=256 должен делиться на n_heads)
        for n_heads in [1, 2, 4, 8, 16]:
            for seed in SEEDS:
                m = deepcopy(BASE_MODEL)
                m.n_heads = n_heads
                t = deepcopy(BASE_TRAIN)
                t.seed = seed
                configs.append(ExperimentConfig(
                    name=f"B_heads{n_heads}_s{seed}",
                    model=m, train=t, data=DataConfig(),
                ))

    elif experiment_name == "C_dmodel":
        # Эксперимент C: размерность модели
        for d_model in [64, 128, 256, 512]:
            for seed in SEEDS:
                m = deepcopy(BASE_MODEL)
                m.d_model = d_model
                m.d_ff = d_model * 2
                # Уменьшаем число голов если d_model < n_heads * 8
                m.n_heads = min(8, d_model // 8) if d_model >= 8 else 1
                t = deepcopy(BASE_TRAIN)
                t.seed = seed
                configs.append(ExperimentConfig(
                    name=f"C_d{d_model}_s{seed}",
                    model=m, train=t, data=DataConfig(),
                ))

    elif experiment_name == "D_posenc":
        # Эксперимент D: тип позиционного кодирования
        for pos in ["sinusoidal", "learned"]:
            for seed in SEEDS:
                m = deepcopy(BASE_MODEL)
                m.pos_encoding = pos
                t = deepcopy(BASE_TRAIN)
                t.seed = seed
                configs.append(ExperimentConfig(
                    name=f"D_{pos}_s{seed}",
                    model=m, train=t, data=DataConfig(),
                ))

    elif experiment_name == "E_context":
        # Эксперимент E: длина контекста
        for bptt in [64, 128, 256, 512]:
            for seed in SEEDS:
                m = deepcopy(BASE_MODEL)
                t = deepcopy(BASE_TRAIN)
                t.bptt = bptt
                t.seed = seed
                configs.append(ExperimentConfig(
                    name=f"E_ctx{bptt}_s{seed}",
                    model=m, train=t, data=DataConfig(),
                ))

    elif experiment_name == "F_comparison":
        # Эксперимент F: Transformer vs LSTM vs GRU
        for model_type in ["Transformer", "LSTM", "GRU"]:
            for seed in SEEDS:
                m = deepcopy(BASE_MODEL)
                m.model_type = model_type
                if model_type in ("LSTM", "GRU"):
                    m.n_layers = 2  # стандарт для RNN
                t = deepcopy(BASE_TRAIN)
                t.seed = seed
                configs.append(ExperimentConfig(
                    name=f"F_{model_type}_s{seed}",
                    model=m, train=t, data=DataConfig(),
                ))

    elif experiment_name == "baseline":
        # Одиночный baseline
        configs.append(ExperimentConfig(
            name="baseline",
            model=deepcopy(BASE_MODEL),
            train=deepcopy(BASE_TRAIN),
            data=DataConfig(),
        ))

    else:
        raise ValueError(f"Unknown experiment: {experiment_name}")

    return configs


def run_experiment_series(experiment_name: str, save_dir: str = "results") -> list[dict]:
    """Запускает серию экспериментов и сохраняет сводку."""
    configs = make_configs(experiment_name)
    print(f"\n{'#'*60}")
    print(f"# Experiment series: {experiment_name} ({len(configs)} runs)")
    print(f"{'#'*60}")

    all_results = []
    for i, cfg in enumerate(configs):
        cfg.train.save_path = save_dir
        print(f"\n--- Run {i+1}/{len(configs)}: {cfg.name} ---")
        try:
            result = run_experiment(cfg)
            all_results.append(result)
        except Exception as e:
            print(f"ERROR in {cfg.name}: {e}")
            all_results.append({"name": cfg.name, "error": str(e)})

    # Сохраняем сводку
    summary_path = os.path.join(save_dir, f"{experiment_name}_summary.json")
    os.makedirs(save_dir, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSummary saved to {summary_path}")

    return all_results


def aggregate_results(results: list[dict], group_key: str) -> dict:
    """Агрегирует результаты по группам (среднее ± std по seed'ам).

    Args:
        results: список dict'ов из run_experiment
        group_key: ключ для группировки (например, "n_layers", "n_heads")

    Returns:
        {group_value: {"mean_ppl": ..., "std_ppl": ..., "n_params": ..., ...}}
    """
    import numpy as np

    groups = {}
    for r in results:
        if "error" in r:
            continue
        key = r.get(group_key, "unknown")
        if key not in groups:
            groups[key] = []
        groups[key].append(r)

    aggregated = {}
    for key, runs in sorted(groups.items()):
        ppls = [r["test_ppl"] for r in runs]
        times = [r["avg_epoch_time"] for r in runs]
        aggregated[key] = {
            "mean_ppl": float(np.mean(ppls)),
            "std_ppl": float(np.std(ppls)),
            "min_ppl": float(np.min(ppls)),
            "max_ppl": float(np.max(ppls)),
            "n_params": runs[0]["n_params"],
            "mean_epoch_time": float(np.mean(times)),
            "n_runs": len(runs),
        }

    return aggregated


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run experiment series")
    parser.add_argument(
        "experiment",
        choices=["baseline", "A_layers", "B_heads", "C_dmodel",
                 "D_posenc", "E_context", "F_comparison", "all"],
        help="Which experiment to run",
    )
    parser.add_argument("--save-dir", type=str, default="results")
    args = parser.parse_args()

    if args.experiment == "all":
        for exp in ["A_layers", "B_heads", "C_dmodel", "D_posenc",
                     "E_context", "F_comparison"]:
            run_experiment_series(exp, args.save_dir)
    else:
        run_experiment_series(args.experiment, args.save_dir)
