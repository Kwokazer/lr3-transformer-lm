"""
model.py — Архитектуры моделей для языкового моделирования.

Основано на PyTorch Official Examples (word_language_model/model.py)
с доработками:
  - Сохранение весов внимания для визуализации (attention maps)
  - Поддержка sinusoidal и learned позиционного кодирования
  - Единый интерфейс для Transformer и RNN моделей

Ссылки:
  [1] https://github.com/pytorch/examples/tree/main/word_language_model
  [2] Vaswani et al., "Attention Is All You Need", NeurIPS 2017
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Позиционное кодирование
# ============================================================

class SinusoidalPositionalEncoding(nn.Module):
    """Синусоидальное позиционное кодирование [Vaswani et al., 2017].

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """Обучаемое позиционное кодирование (как в GPT-2)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        x = x + self.pe(positions)
        return self.dropout(x)


# ============================================================
# Transformer Language Model
# ============================================================

class TransformerLM(nn.Module):
    """Decoder-only Transformer для языкового моделирования.

    Архитектура:
      Token Embedding -> Positional Encoding -> N x TransformerDecoderLayer -> LayerNorm -> Linear

    Использует nn.TransformerEncoder с каузальной маской (decoder-only).
    Сохраняет веса внимания при need_weights=True для визуализации.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.2,
        pos_encoding: str = "sinusoidal",
        tie_weights: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers

        # Embedding
        self.embedding = nn.Embedding(vocab_size, d_model)

        # Positional encoding
        if pos_encoding == "sinusoidal":
            self.pos_encoder = SinusoidalPositionalEncoding(d_model, dropout)
        elif pos_encoding == "learned":
            self.pos_encoder = LearnedPositionalEncoding(d_model, dropout)
        else:
            raise ValueError(f"Unknown pos_encoding: {pos_encoding}")

        # Transformer blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-Norm (современный вариант)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Output head
        self.out_proj = nn.Linear(d_model, vocab_size)

        # Weight tying (embedding <-> output projection)
        if tie_weights:
            if d_model != self.embedding.embedding_dim:
                raise ValueError("Cannot tie weights: d_model != embedding_dim")
            self.out_proj.weight = self.embedding.weight

        # Initialize
        self._init_weights()

        # Storage for attention weights (populated during forward if requested)
        self.attn_weights = []

    def _init_weights(self):
        init_range = 0.1
        self.embedding.weight.data.uniform_(-init_range, init_range)
        self.out_proj.bias.data.zero_()
        if not hasattr(self.out_proj, '_is_tied'):
            self.out_proj.weight.data.uniform_(-init_range, init_range)

    def _generate_causal_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """Генерирует каузальную маску (верхнетреугольная матрица -inf)."""
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask

    def forward(
        self,
        src: torch.Tensor,
        save_attention: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            src: (batch, seq_len) — индексы токенов
            save_attention: если True, сохраняет веса внимания в self.attn_weights

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        seq_len = src.size(1)
        device = src.device

        # Каузальная маска
        causal_mask = self._generate_causal_mask(seq_len, device)

        # Embedding + positional encoding + scaling
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        # Transformer
        if save_attention:
            self.attn_weights = []
            # Проходим слой за слоём для сохранения весов внимания
            for layer in self.transformer.layers:
                # Self-attention с сохранением весов
                x_norm = layer.norm1(x)
                attn_out, weights = layer.self_attn(
                    x_norm, x_norm, x_norm,
                    attn_mask=causal_mask,
                    need_weights=True,
                    average_attn_weights=False,
                )
                x = x + attn_out
                # FFN
                x = x + layer._ff_block(layer.norm2(x))
                self.attn_weights.append(weights.detach().cpu())
            # Финальная нормализация
            if self.transformer.norm is not None:
                x = self.transformer.norm(x)
        else:
            x = self.transformer(x, mask=causal_mask, is_causal=True)

        # Output projection
        logits = self.out_proj(x)
        return logits

    def count_parameters(self) -> int:
        """Считает число обучаемых параметров."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# RNN Language Model (LSTM / GRU) — baseline для сравнения
# ============================================================

class RNNLM(nn.Module):
    """RNN-based Language Model (LSTM или GRU).

    Архитектура:
      Token Embedding -> Dropout -> N x RNN layers -> Dropout -> Linear

    Основано на PyTorch Official Examples [1].
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = "LSTM",
        tie_weights: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.rnn_type = rnn_type

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)

        if rnn_type == "LSTM":
            self.rnn = nn.LSTM(d_model, d_model, n_layers, dropout=dropout, batch_first=True)
        elif rnn_type == "GRU":
            self.rnn = nn.GRU(d_model, d_model, n_layers, dropout=dropout, batch_first=True)
        else:
            raise ValueError(f"Unknown rnn_type: {rnn_type}")

        self.out_proj = nn.Linear(d_model, vocab_size)

        if tie_weights:
            self.out_proj.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        init_range = 0.1
        self.embedding.weight.data.uniform_(-init_range, init_range)
        self.out_proj.bias.data.zero_()

    def forward(self, src: torch.Tensor, hidden=None) -> tuple:
        """
        Args:
            src: (batch, seq_len) — индексы токенов
            hidden: скрытое состояние RNN (None для инициализации нулями)

        Returns:
            logits: (batch, seq_len, vocab_size)
            hidden: обновлённое скрытое состояние
        """
        x = self.drop(self.embedding(src))
        output, hidden = self.rnn(x, hidden)
        output = self.drop(output)
        logits = self.out_proj(output)
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        """Инициализирует скрытое состояние нулями."""
        weight = next(self.parameters())
        if self.rnn_type == "LSTM":
            return (
                weight.new_zeros(self.n_layers, batch_size, self.d_model).to(device),
                weight.new_zeros(self.n_layers, batch_size, self.d_model).to(device),
            )
        else:
            return weight.new_zeros(self.n_layers, batch_size, self.d_model).to(device)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# Фабрика моделей
# ============================================================

def build_model(model_cfg, vocab_size: int) -> nn.Module:
    """Создаёт модель по конфигурации."""
    if model_cfg.model_type == "Transformer":
        return TransformerLM(
            vocab_size=vocab_size,
            d_model=model_cfg.d_model,
            n_heads=model_cfg.n_heads,
            n_layers=model_cfg.n_layers,
            d_ff=model_cfg.d_ff,
            dropout=model_cfg.dropout,
            pos_encoding=model_cfg.pos_encoding,
            tie_weights=model_cfg.tie_weights,
        )
    elif model_cfg.model_type in ("LSTM", "GRU"):
        return RNNLM(
            vocab_size=vocab_size,
            d_model=model_cfg.d_model,
            n_layers=model_cfg.n_layers,
            dropout=model_cfg.dropout,
            rnn_type=model_cfg.model_type,
            tie_weights=model_cfg.tie_weights,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_cfg.model_type}")
