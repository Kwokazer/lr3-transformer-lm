"""
train.py — Цикл обучения и валидации для языковых моделей.

Основано на PyTorch Official Examples (word_language_model/main.py)
с доработками:
  - Поддержка AdamW + cosine scheduler с warmup
  - Логирование метрик в JSON для последующего анализа
  - Единый интерфейс для Transformer и RNN моделей

Ссылки:
  [1] https://github.com/pytorch/examples/tree/main/word_language_model
"""

import math
import time
import json
import os
import torch
import torch.nn as nn

from config import ExperimentConfig
from model import TransformerLM, RNNLM, build_model
from data import Corpus, batchify, get_batch, get_corpus_stats


def train_epoch(
    model: nn.Module,
    train_data: torch.Tensor,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    cfg: ExperimentConfig,
    epoch: int,
    device: torch.device,
) -> float:
    """Одна эпоха обучения. Возвращает среднюю потерю."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    start_time = time.time()

    hidden = None
    if isinstance(model, RNNLM):
        hidden = model.init_hidden(cfg.train.batch_size, device)

    for i in range(0, train_data.size(0) - 1, cfg.train.bptt):
        data, targets = get_batch(train_data, i, cfg.train.bptt)

        optimizer.zero_grad()

        if isinstance(model, TransformerLM):
            output = model(data)
            output = output.reshape(-1, output.size(-1))
        else:
            # RNN: detach hidden state для TBPTT
            if isinstance(hidden, tuple):
                hidden = tuple(h.detach() for h in hidden)
            else:
                hidden = hidden.detach()
            output, hidden = model(data, hidden)
            output = output.reshape(-1, output.size(-1))

        loss = criterion(output, targets)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1

        if n_batches % cfg.train.log_interval == 0:
            cur_loss = total_loss / n_batches
            elapsed = time.time() - start_time
            ms_per_batch = elapsed * 1000 / n_batches
            print(
                f"  | epoch {epoch:3d} | {n_batches:5d} batches | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | "
                f"ms/batch {ms_per_batch:5.1f} | "
                f"loss {cur_loss:5.2f} | ppl {math.exp(cur_loss):8.2f}"
            )

    return total_loss / max(n_batches, 1)


def evaluate(
    model: nn.Module,
    eval_data: torch.Tensor,
    criterion: nn.Module,
    cfg: ExperimentConfig,
    device: torch.device,
) -> float:
    """Вычисляет потерю на валидационном/тестовом наборе."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    hidden = None
    if isinstance(model, RNNLM):
        hidden = model.init_hidden(cfg.train.batch_size, device)

    with torch.no_grad():
        for i in range(0, eval_data.size(0) - 1, cfg.train.bptt):
            data, targets = get_batch(eval_data, i, cfg.train.bptt)

            if isinstance(model, TransformerLM):
                output = model(data)
                output = output.reshape(-1, output.size(-1))
            else:
                output, hidden = model(data, hidden)
                output = output.reshape(-1, output.size(-1))

            total_loss += criterion(output, targets).item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def run_experiment(cfg: ExperimentConfig) -> dict:
    """Запускает полный эксперимент: обучение + оценка.

    Returns:
        dict с результатами: train_losses, val_losses, test_ppl, n_params, ...
    """
    print(f"\n{'='*60}")
    print(f"Experiment: {cfg.summary()}")
    print(f"{'='*60}")

    # Seed
    torch.manual_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    corpus = Corpus(cfg.data.data_dir)
    stats = get_corpus_stats(corpus)
    print(f"Vocab: {stats['vocab_size']}, Train: {stats['train_tokens']} tokens")

    train_data = batchify(corpus.train, cfg.train.batch_size, device)
    val_data = batchify(corpus.valid, cfg.train.batch_size, device)
    test_data = batchify(corpus.test, cfg.train.batch_size, device)

    # Model
    model = build_model(cfg.model, stats["vocab_size"]).to(device)
    n_params = model.count_parameters()
    print(f"Parameters: {n_params:,}")

    # Loss
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    if cfg.train.optimizer == "adam":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.train.lr, weight_decay=0.01
        )
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.train.lr)

    # Scheduler
    total_steps = (train_data.size(0) // cfg.train.bptt) * cfg.train.epochs
    if cfg.train.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=cfg.train.lr * 0.01
        )
    elif cfg.train.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    else:
        scheduler = None

    # Training loop
    train_losses = []
    val_losses = []
    val_ppls = []
    best_val_loss = float("inf")
    epoch_times = []

    for epoch in range(1, cfg.train.epochs + 1):
        epoch_start = time.time()

        train_loss = train_epoch(
            model, train_data, criterion, optimizer, scheduler, cfg, epoch, device
        )
        val_loss = evaluate(model, val_data, criterion, cfg, device)

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)

        train_ppl = math.exp(train_loss)
        val_ppl = math.exp(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_ppls.append(val_ppl)

        print(
            f"| end of epoch {epoch:3d} | time: {epoch_time:5.1f}s | "
            f"train loss {train_loss:5.2f} | train ppl {train_ppl:8.2f} | "
            f"val loss {val_loss:5.2f} | val ppl {val_ppl:8.2f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Сохраняем лучшую модель
            save_dir = os.path.join(cfg.train.save_path, cfg.name)
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))

    # Test
    # Загружаем лучшую модель
    save_dir = os.path.join(cfg.train.save_path, cfg.name)
    best_path = os.path.join(save_dir, "best_model.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, weights_only=True))

    test_loss = evaluate(model, test_data, criterion, cfg, device)
    test_ppl = math.exp(test_loss)
    print(f"\n| Test loss {test_loss:5.2f} | Test ppl {test_ppl:8.2f}")

    # Результаты
    results = {
        "name": cfg.name,
        "config": cfg.summary(),
        "model_type": cfg.model.model_type,
        "d_model": cfg.model.d_model,
        "n_heads": cfg.model.n_heads,
        "n_layers": cfg.model.n_layers,
        "d_ff": cfg.model.d_ff,
        "bptt": cfg.train.bptt,
        "pos_encoding": cfg.model.pos_encoding,
        "n_params": n_params,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_ppls": val_ppls,
        "test_loss": test_loss,
        "test_ppl": test_ppl,
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(best_val_loss),
        "avg_epoch_time": sum(epoch_times) / len(epoch_times),
        "vocab_size": stats["vocab_size"],
        "seed": cfg.train.seed,
    }

    # Сохраняем результаты в JSON
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


# ============================================================
# Запуск одиночного эксперимента из командной строки
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train language model")
    parser.add_argument("--model", type=str, default="Transformer", choices=["Transformer", "LSTM", "GRU"])
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--pos", type=str, default="sinusoidal", choices=["sinusoidal", "learned"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bptt", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", type=str, default="single_run")
    args = parser.parse_args()

    from config import ModelConfig, TrainConfig, DataConfig

    cfg = ExperimentConfig(
        name=args.name,
        model=ModelConfig(
            model_type=args.model,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            pos_encoding=args.pos,
        ),
        train=TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            bptt=args.bptt,
            lr=args.lr,
            seed=args.seed,
        ),
    )
    run_experiment(cfg)
