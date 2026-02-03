"""
data.py — Загрузка и подготовка данных WikiText-2.

Основано на PyTorch Official Examples (word_language_model/data.py)
и PyTorch Tutorial (Language Modeling with nn.Transformer).

Использует torchtext для загрузки WikiText-2 с word-level токенизацией.
Если torchtext недоступен — скачивает данные напрямую.

Ссылки:
  [1] Merity et al., "Pointer Sentinel Mixture Models", 2016
  [2] https://github.com/pytorch/examples/tree/main/word_language_model
"""

import os
import torch
from collections import Counter
from typing import Tuple


class Dictionary:
    """Словарь: маппинг слово <-> индекс."""

    def __init__(self):
        self.word2idx = {}
        self.idx2word = []

    def add_word(self, word: str) -> int:
        if word not in self.word2idx:
            self.word2idx[word] = len(self.idx2word)
            self.idx2word.append(word)
        return self.word2idx[word]

    def __len__(self):
        return len(self.idx2word)


class Corpus:
    """Загружает и токенизирует WikiText-2.

    Атрибуты:
        dictionary: словарь
        train: 1D тензор индексов (обучающая выборка)
        valid: 1D тензор индексов (валидационная)
        test:  1D тензор индексов (тестовая)
    """

    def __init__(self, data_dir: str = "data"):
        self.dictionary = Dictionary()
        self.data_dir = data_dir

        # Пытаемся загрузить через torchtext / datasets
        train_txt, valid_txt, test_txt = self._load_raw_text()

        self.train = self._tokenize(train_txt)
        self.valid = self._tokenize(valid_txt)
        self.test = self._tokenize(test_txt)

    def _load_raw_text(self) -> Tuple[list, list, list]:
        """Загружает сырой текст WikiText-2."""
        # Способ 1: HuggingFace datasets
        try:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", cache_dir=self.data_dir)
            train = [line for line in ds["train"]["text"] if line.strip()]
            valid = [line for line in ds["validation"]["text"] if line.strip()]
            test = [line for line in ds["test"]["text"] if line.strip()]
            print(f"[data] Loaded WikiText-2 via HuggingFace datasets")
            return train, valid, test
        except Exception:
            pass

        # Способ 2: ручная загрузка
        wikitext_dir = os.path.join(self.data_dir, "wikitext-2")
        if not os.path.exists(wikitext_dir):
            print("[data] Downloading WikiText-2...")
            import urllib.request
            import zipfile
            url = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-v1.zip"
            zip_path = os.path.join(self.data_dir, "wikitext-2-v1.zip")
            os.makedirs(self.data_dir, exist_ok=True)
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(self.data_dir)
            os.remove(zip_path)

        train = self._read_file(os.path.join(wikitext_dir, "wiki.train.tokens"))
        valid = self._read_file(os.path.join(wikitext_dir, "wiki.valid.tokens"))
        test = self._read_file(os.path.join(wikitext_dir, "wiki.test.tokens"))
        print(f"[data] Loaded WikiText-2 from {wikitext_dir}")
        return train, valid, test

    def _read_file(self, path: str) -> list:
        """Читает файл, возвращает список непустых строк."""
        with open(path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def _tokenize(self, lines: list) -> torch.Tensor:
        """Токенизирует список строк в 1D тензор индексов."""
        # Первый проход: строим словарь
        for line in lines:
            for word in line.split() + ["<eos>"]:
                self.dictionary.add_word(word)

        # Второй проход: кодируем
        ids = []
        for line in lines:
            for word in line.split() + ["<eos>"]:
                ids.append(self.dictionary.word2idx[word])

        return torch.tensor(ids, dtype=torch.long)


def batchify(data: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    """Разбивает 1D тензор на батчи.

    Из [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] при batch_size=3:
    -> [[1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]]
    (10 отбрасывается)

    Returns: (seq_len, batch_size)
    """
    n_batch = data.size(0) // batch_size
    data = data[:n_batch * batch_size]
    data = data.view(batch_size, -1).t().contiguous()
    return data.to(device)


def get_batch(source: torch.Tensor, i: int, bptt: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Извлекает один батч из batchified данных.

    Args:
        source: (total_seq_len, batch_size)
        i: начальная позиция
        bptt: длина контекста

    Returns:
        input:  (batch_size, seq_len) — входная последовательность
        target: (batch_size * seq_len,) — целевые токены (сдвинуты на 1)
    """
    seq_len = min(bptt, len(source) - 1 - i)
    data = source[i:i + seq_len].t()         # (batch_size, seq_len)
    target = source[i + 1:i + 1 + seq_len].t().reshape(-1)  # (batch_size * seq_len,)
    return data, target


def get_corpus_stats(corpus: Corpus) -> dict:
    """Статистика по корпусу (для отчёта)."""
    return {
        "vocab_size": len(corpus.dictionary),
        "train_tokens": len(corpus.train),
        "valid_tokens": len(corpus.valid),
        "test_tokens": len(corpus.test),
    }
