# ЛР3: Реализация и исследование архитектуры трансформера

Программная реализация и экспериментальное исследование архитектуры
трансформера для задачи языкового моделирования на WikiText-2.

## Структура проекта

```
lr3-code/
├── config.py          # Конфигурация (все параметры в одном месте)
├── model.py           # TransformerLM + RNNLM (LSTM/GRU)
├── data.py            # Загрузка WikiText-2, токенизация, батчи
├── train.py           # Цикл обучения и оценки
├── experiments.py     # Серии экспериментов A–F
├── visualize.py       # Attention maps, графики, таблицы
├── run_all.py         # Главный скрипт запуска
├── requirements.txt   # Зависимости
└── README.md
```

## Быстрый старт

```bash
pip install -r requirements.txt

# Один эксперимент (baseline Transformer на WikiText-2)
python run_all.py --only baseline

# Конкретная серия (например, влияние числа слоёв)
python run_all.py --only A_layers

# Все эксперименты
python run_all.py

# Только визуализация (если данные уже есть)
python run_all.py --viz-only
```

## Запуск отдельной модели

```bash
# Transformer
python train.py --model Transformer --d-model 256 --n-heads 8 --n-layers 4 --epochs 20

# LSTM baseline
python train.py --model LSTM --d-model 256 --n-layers 2 --epochs 20

# С другими параметрами
python train.py --model Transformer --d-model 512 --n-heads 16 --n-layers 6 --bptt 256 --lr 1e-4
```

## Эксперименты

| Серия | Параметр | Значения | Прогонов |
|-------|----------|----------|----------|
| A | n_layers | 1, 2, 4, 6, 8 | 5×3=15 |
| B | n_heads | 1, 2, 4, 8, 16 | 5×3=15 |
| C | d_model | 64, 128, 256, 512 | 4×3=12 |
| D | pos_encoding | sinusoidal, learned | 2×3=6 |
| E | bptt (context) | 64, 128, 256, 512 | 4×3=12 |
| F | architecture | Transformer, LSTM, GRU | 3×3=9 |

Каждый запуск — 3 seed'а (42, 123, 456) для статистической достоверности.

## Основано на

- [PyTorch Official Examples: word_language_model](https://github.com/pytorch/examples/tree/main/word_language_model)
- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/)
- [nanoGPT (Andrej Karpathy)](https://github.com/karpathy/nanoGPT)
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017
