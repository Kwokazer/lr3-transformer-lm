"""
run_all.py — Главный скрипт: запуск всех экспериментов и визуализация.

Использование:
    python run_all.py                    # всё
    python run_all.py --only baseline    # только baseline
    python run_all.py --only A_layers    # только эксперимент A
    python run_all.py --viz-only         # только визуализация (данные уже есть)
"""

import argparse
import os
import sys

from experiments import run_experiment_series, aggregate_results
from visualize import visualize_experiment, generate_attention_visualization
from config import ExperimentConfig, ModelConfig, TrainConfig, DataConfig
from data import Corpus


EXPERIMENTS = ["baseline", "A_layers", "B_heads", "C_dmodel",
               "D_posenc", "E_context", "F_comparison"]


def run_attention_visualization(results_dir: str = "results"):
    """Генерирует визуализацию карт внимания для baseline модели."""
    model_path = os.path.join(results_dir, "baseline", "best_model.pt")
    if not os.path.exists(model_path):
        print("[attention] Baseline model not found, skipping attention visualization")
        return

    corpus = Corpus("data")
    cfg = ExperimentConfig(
        name="baseline",
        model=ModelConfig(),
        train=TrainConfig(),
        data=DataConfig(),
    )
    generate_attention_visualization(
        model_path, cfg, corpus,
        save_path="plots/attention_maps.png",
        seq_start=100,
        seq_len=20,
    )


def main():
    parser = argparse.ArgumentParser(description="Run LR3 experiments")
    parser.add_argument(
        "--only", type=str, default=None,
        choices=EXPERIMENTS + ["all"],
        help="Run only specific experiment",
    )
    parser.add_argument("--viz-only", action="store_true",
                        help="Only generate visualizations (data already exists)")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    results_dir = args.results_dir

    if args.viz_only:
        # Только визуализация
        for exp in ["A_layers", "B_heads", "C_dmodel", "D_posenc",
                     "E_context", "F_comparison"]:
            visualize_experiment(exp, results_dir)
        run_attention_visualization(results_dir)
        print("\nAll visualizations generated in plots/")
        return

    # Определяем какие эксперименты запускать
    if args.only is None or args.only == "all":
        to_run = EXPERIMENTS
    else:
        to_run = [args.only]

    # Запуск
    for exp in to_run:
        print(f"\n{'='*60}")
        print(f"RUNNING: {exp}")
        print(f"{'='*60}")
        run_experiment_series(exp, results_dir)

    # Визуализация
    print(f"\n{'='*60}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'='*60}")

    for exp in to_run:
        if exp != "baseline":
            visualize_experiment(exp, results_dir)

    # Attention maps
    if "baseline" in to_run:
        run_attention_visualization(results_dir)

    print(f"\nAll done! Results in {results_dir}/, plots in plots/")


if __name__ == "__main__":
    main()
