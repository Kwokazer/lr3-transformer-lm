"""
config.py — Единый файл конфигурации для всех экспериментов.
Все параметры модели, обучения и данных собраны здесь
для удобного изменения (требование ЛР3).
"""
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class ModelConfig:
    """Параметры архитектуры трансформера."""
    model_type: Literal["Transformer", "LSTM", "GRU"] = "Transformer"
    d_model: int = 256          # размерность эмбеддингов / скрытого состояния
    n_heads: int = 8            # число голов внимания
    n_layers: int = 4           # число слоёв (блоков)
    d_ff: int = 512             # размерность FFN (inner dim)
    dropout: float = 0.2        # dropout
    pos_encoding: Literal["sinusoidal", "learned"] = "sinusoidal"
    tie_weights: bool = True    # связывание весов embedding <-> output


@dataclass
class TrainConfig:
    """Параметры обучения."""
    epochs: int = 20
    batch_size: int = 32
    bptt: int = 128             # длина контекста (sequence length)
    lr: float = 3e-4            # скорость обучения
    clip: float = 1.0           # gradient clipping
    optimizer: Literal["adam", "sgd"] = "adam"
    scheduler: Literal["cosine", "step", "none"] = "cosine"
    warmup_steps: int = 200
    seed: int = 42
    log_interval: int = 100     # печатать каждые N батчей
    save_path: str = "results"  # куда сохранять результаты


@dataclass
class DataConfig:
    """Параметры данных."""
    dataset: str = "wikitext-2"  # название датасета
    data_dir: str = "data"       # директория для скачивания


@dataclass
class ExperimentConfig:
    """Полная конфигурация одного эксперимента."""
    name: str = "baseline"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def summary(self) -> str:
        """Краткое описание конфигурации для логов."""
        m = self.model
        t = self.train
        return (
            f"{self.name}: {m.model_type}, d={m.d_model}, "
            f"heads={m.n_heads}, layers={m.n_layers}, "
            f"dff={m.d_ff}, bptt={t.bptt}, lr={t.lr}, "
            f"pos={m.pos_encoding}"
        )
