"""
visualize.py — Визуализация результатов экспериментов.

Модули:
  1. Визуализация карт внимания (attention maps)
  2. Кривые обучения (training/validation loss)
  3. Характеристические карты (параметр → perplexity)
  4. Сравнительные таблицы

Ссылки:
  [1] Clark et al., "What Does BERT Look At?", ACL 2019
"""

import json
import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")  # для серверного рендеринга без GUI
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import torch
from model import TransformerLM, build_model
from data import Corpus, batchify, get_batch
from config import ExperimentConfig, ModelConfig, TrainConfig, DataConfig


# ============================================================
# 1. Визуализация карт внимания
# ============================================================

def plot_attention_maps(
    model: TransformerLM,
    tokens: torch.Tensor,
    token_labels: list[str],
    save_path: str = "plots/attention_maps.png",
    max_heads: int = 4,
    max_layers: int = 4,
):
    """Визуализирует карты внимания для заданной последовательности.

    Args:
        model: обученная TransformerLM
        tokens: (1, seq_len) — индексы токенов
        token_labels: список строк-меток для осей
        save_path: путь для сохранения
        max_heads: максимум голов для отображения
        max_layers: максимум слоёв для отображения
    """
    model.eval()
    with torch.no_grad():
        _ = model(tokens, save_attention=True)

    n_layers = min(len(model.attn_weights), max_layers)
    n_heads = min(model.n_heads, max_heads)

    fig, axes = plt.subplots(
        n_layers, n_heads,
        figsize=(4 * n_heads, 4 * n_layers),
        squeeze=False,
    )

    for layer_idx in range(n_layers):
        # attn_weights[layer]: (batch, n_heads, seq_len, seq_len)
        attn = model.attn_weights[layer_idx][0]  # первый элемент батча
        for head_idx in range(n_heads):
            ax = axes[layer_idx][head_idx]
            head_attn = attn[head_idx].numpy()

            im = ax.imshow(head_attn, cmap="viridis", aspect="auto", vmin=0, vmax=0.5)
            ax.set_title(f"Layer {layer_idx+1}, Head {head_idx+1}", fontsize=10)

            if len(token_labels) <= 20:
                ax.set_xticks(range(len(token_labels)))
                ax.set_yticks(range(len(token_labels)))
                ax.set_xticklabels(token_labels, rotation=45, ha="right", fontsize=7)
                ax.set_yticklabels(token_labels, fontsize=7)
            else:
                ax.set_xlabel("Key position")
                ax.set_ylabel("Query position")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Attention maps saved to {save_path}")


def generate_attention_visualization(
    model_path: str,
    cfg: ExperimentConfig,
    corpus: Corpus,
    save_path: str = "plots/attention_maps.png",
    seq_start: int = 0,
    seq_len: int = 20,
):
    """Загружает модель и генерирует визуализацию карт внимания."""
    device = torch.device("cpu")

    model = build_model(cfg.model, len(corpus.dictionary))
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    # Берём фрагмент тестовых данных
    test_data = batchify(corpus.test, 1, device)
    tokens = test_data[seq_start:seq_start + seq_len].t()  # (1, seq_len)

    # Получаем метки токенов
    token_labels = [corpus.dictionary.idx2word[idx.item()] for idx in tokens[0]]

    plot_attention_maps(model, tokens, token_labels, save_path)


# ============================================================
# 2. Кривые обучения
# ============================================================

def plot_training_curves(
    results_list: list[dict],
    title: str = "Training Curves",
    save_path: str = "plots/training_curves.png",
    metric: str = "val_losses",
):
    """Строит кривые обучения для нескольких экспериментов.

    Args:
        results_list: список dict'ов из run_experiment
        title: заголовок графика
        save_path: путь для сохранения
        metric: "val_losses" или "train_losses"
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for r in results_list:
        if "error" in r:
            continue
        label = r.get("name", "unknown")
        epochs = range(1, len(r["val_losses"]) + 1)

        # Loss
        ax1.plot(epochs, r["val_losses"], label=label, marker="o", markersize=3)
        # PPL
        ppls = [math.exp(l) for l in r["val_losses"]]
        ax2.plot(epochs, ppls, label=label, marker="o", markersize=3)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Loss")
    ax1.set_title(f"{title} — Loss")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Perplexity")
    ax2.set_title(f"{title} — Perplexity")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to {save_path}")


# ============================================================
# 3. Характеристические карты (bar charts)
# ============================================================

def plot_parameter_sweep(
    aggregated: dict,
    param_name: str,
    title: str = "Parameter Sweep",
    save_path: str = "plots/sweep.png",
):
    """Строит столбчатую диаграмму PPL ± std для разных значений параметра.

    Args:
        aggregated: результат aggregate_results()
        param_name: название оси X
    """
    keys = sorted(aggregated.keys())
    means = [aggregated[k]["mean_ppl"] for k in keys]
    stds = [aggregated[k]["std_ppl"] for k in keys]
    n_params = [aggregated[k]["n_params"] for k in keys]

    fig, ax1 = plt.subplots(figsize=(10, 5))

    x = range(len(keys))
    bars = ax1.bar(x, means, yerr=stds, capsize=5, color="steelblue", alpha=0.8)
    ax1.set_xlabel(param_name, fontsize=12)
    ax1.set_ylabel("Test Perplexity (↓ лучше)", fontsize=12)
    ax1.set_title(title, fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(k) for k in keys])
    ax1.grid(True, alpha=0.3, axis="y")

    # Подписи значений
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 2,
            f"{mean:.1f}±{std:.1f}\n({n_params[i]//1000}K)",
            ha="center", va="bottom", fontsize=9,
        )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Parameter sweep plot saved to {save_path}")


# ============================================================
# 4. Сравнительная таблица (в консоль + файл)
# ============================================================

def print_comparison_table(aggregated: dict, param_name: str):
    """Печатает сравнительную таблицу результатов."""
    header = f"{'Param':>12} | {'PPL (mean)':>12} | {'PPL (std)':>10} | {'#Params':>10} | {'Time/ep':>10}"
    print(f"\n{header}")
    print("-" * len(header))
    for key in sorted(aggregated.keys()):
        a = aggregated[key]
        print(
            f"{str(key):>12} | "
            f"{a['mean_ppl']:12.2f} | "
            f"{a['std_ppl']:10.2f} | "
            f"{a['n_params']:10,} | "
            f"{a['mean_epoch_time']:9.1f}s"
        )


# ============================================================
# 5. Сводная функция для визуализации всех экспериментов
# ============================================================

def visualize_experiment(experiment_name: str, results_dir: str = "results"):
    """Загружает результаты эксперимента и строит все графики."""
    from experiments import aggregate_results

    summary_path = os.path.join(results_dir, f"{experiment_name}_summary.json")
    if not os.path.exists(summary_path):
        print(f"Results not found: {summary_path}")
        return

    with open(summary_path) as f:
        results = json.load(f)

    plots_dir = "plots"

    # Определяем ключ группировки и подписи
    group_map = {
        "A_layers": ("n_layers", "Number of Layers"),
        "B_heads": ("n_heads", "Number of Attention Heads"),
        "C_dmodel": ("d_model", "Model Dimension (d_model)"),
        "D_posenc": ("pos_encoding", "Positional Encoding Type"),
        "E_context": ("bptt", "Context Length (BPTT)"),
        "F_comparison": ("model_type", "Model Architecture"),
    }

    if experiment_name in group_map:
        group_key, param_label = group_map[experiment_name]
        agg = aggregate_results(results, group_key)

        # Таблица
        print_comparison_table(agg, param_label)

        # Столбчатая диаграмма
        plot_parameter_sweep(
            agg, param_label,
            title=f"Experiment {experiment_name}: {param_label} vs Perplexity",
            save_path=os.path.join(plots_dir, f"{experiment_name}_sweep.png"),
        )

        # Кривые обучения (только средние seed'ы — seed=42)
        seed42_results = [r for r in results if "error" not in r and r.get("seed") == 42]
        if seed42_results:
            plot_training_curves(
                seed42_results,
                title=f"Experiment {experiment_name}",
                save_path=os.path.join(plots_dir, f"{experiment_name}_curves.png"),
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=str)
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    visualize_experiment(args.experiment, args.results_dir)
