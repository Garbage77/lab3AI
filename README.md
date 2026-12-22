<img width="2700" height="750" alt="eda" src="https://github.com/user-attachments/assets/3f684536-32bf-4800-a3c4-ecc74ed3a740" /># Классификация русскоязычных новостей с помощью Qwen3-0.6B и LoRA

Лабораторная работа № 3, вариант 6. Модель Qwen3-0.6B адаптируется для тематической классификации новостей (11 классов). Сравниваются обучение одной классификационной головы (baseline) и LoRA с рангами r = 4, 8, 16, 32.

## Данные

[rus_news_classifier](https://huggingface.co/datasets/data-silence/rus_news_classifier): тексты новостей (`news`) и номер темы (`labels`). В обучающей части 57 530 примеров, в тестовой 14 383.

Классы: `climate`, `conflicts`, `culture`, `economy`, `gloss`, `health`, `politics`, `science`, `society`, `sports`, `travel`.

Из обучающей части удаляются точные дубликаты и тексты, встречающиеся в тестовой. Затем из неё стратифицированно отбираются обучающая и валидационная выборки (`seed=42`):

| Выборка | Текстов |
|---|---:|
| Обучающая | 20 000 |
| Валидационная | 2 000 |
| Тестовая | 14 383 |

Тексты обрезаются до 256 токенов (обрезается около 90% текстов), padding динамический, справа.

<img width="2700" height="750" alt="eda" src="https://github.com/user-attachments/assets/79c786d0-e9e3-4998-a273-a2a7fd70cfca" />

## Модель и обучение

Используется `AutoModelForSequenceClassification` из Transformers: вместо `lm_head` ставится линейный слой `score` на 11 классов, логиты берутся по последнему непустому токену. Адаптеры LoRA (библиотека PEFT) подключаются к `q_proj`, `k_proj`, `v_proj`, `o_proj`; остальные веса базовой модели заморожены.

| Конфигурация | Что обучается | Обучаемых параметров |
|---|---|---:|
| `r = 0` | только голова | 11 264 |
| `r = 4` | голова + LoRA | 1 158 144 |
| `r = 8` | голова + LoRA | 2 305 024 |
| `r = 16` | голова + LoRA | 4 598 784 |
| `r = 32` | голова + LoRA | 9 186 304 |

Общие настройки:

- `lora_alpha = 2r`, `lora_dropout = 0.05`.
- AdamW, `weight_decay=0.01`; learning rate 1e-3 для головы и 2e-4 для LoRA.
- Линейный планировщик с прогревом на первых 10% шагов.
- Batch size 16, 2 эпохи, ограничение нормы градиента 1.0.
- Смешанная точность fp16; для LoRA включён gradient checkpointing.
- После каждой эпохи считается macro-F1 на валидации и сохраняется `ckpt_r{r}.pt`.

Эксперименты проводились на Kaggle с GPU NVIDIA Tesla T4.

## Результаты

Метрики на полной тестовой выборке (14 383 текста):

| Конфигурация | Accuracy | Macro-F1 | Время обучения, мин | Пик видеопамяти, ГБ | Инференс, текстов/с |
|---|---:|---:|---:|---:|---:|
| Только голова | 0.536 | 0.528 | 15.6 | 3.1 | 47 |
| LoRA, r = 4 | 0.872 | 0.870 | 57.6 | 3.2 | 41 |
| LoRA, r = 8 | 0.875 | 0.874 | 57.6 | 3.2 | 41 |
| LoRA, r = 16 | 0.878 | 0.877 | 57.6 | 3.3 | 41 |
| LoRA, r = 32 | **0.881** | **0.879** | 57.7 | 3.3 | 41 |

- LoRA повышает macro-F1 примерно на 34 п. п. по сравнению с обучением одной головы.
- Увеличение ранга с 4 до 32 даёт лишь 0.9 п. п. Разница между соседними рангами сопоставима со статистической погрешностью, а запуски выполнены с одним seed.
- Время обучения, видеопамять и скорость инференса LoRA почти не зависят от ранга.
- Время обучения головы и LoRA напрямую не сравнимо: у LoRA градиенты проходят через базовую модель и включён gradient checkpointing.

### Сравнение конфигураций

<img width="2250" height="1950" alt="comparison" src="https://github.com/user-attachments/assets/6ef457a5-6172-4e25-95fa-09fde03711c7" />

### Графики обучения

<img width="2850" height="750" alt="curves" src="https://github.com/user-attachments/assets/8e43596d-b5c3-4235-8881-9646b7131067" />

### Анализ ошибок

Для анализа взят ранг r = 16 (лучший по валидационному macro-F1).

<img width="3000" height="1200" alt="errors" src="https://github.com/user-attachments/assets/c775c17b-89a7-426a-b75b-9fb9c2af6d1f" />

Лучше всего распознаются `sports` (F1 = 0.98), `gloss` (0.94), `culture` и `travel` (0.92). Самый трудный класс — `society` (F1 ≈ 0.69): он путается с `conflicts`, `politics` и `climate`. Также часто путаются `politics` и `conflicts`.

## Структура репозитория

```text
.
├── lab3ai.ipynb          # код: EDA, данные, модель, обучение, оценка, графики
├── ОтчётПоРаботе.docx    # отчёт по лабораторной работе
├── results/              # графики для README
└── README.md
```

При выполнении ноутбук создаёт в своей папке `results/` метрики (`r{r}.json`, `summary.csv`), контрольные точки (`ckpt_r{r}.pt`), адаптеры (`adapter_r{r}/`) и графики.

## Запуск

1. Создать новый ноутбук Kaggle и загрузить `lab3ai.ipynb`.
2. В настройках выбрать **Accelerator → GPU T4** и включить **Internet → On** (нужен для установки библиотек, загрузки модели и данных).
3. Выполнить ячейки по порядку.

Для быстрой проверки кода можно поставить `QUICK = True`, для полных экспериментов — `QUICK = False`.

### Запуск с нашими весами

1. Выполнить шаги 1–2 из раздела выше.
2. Через **Add Input** добавить датасет [`nikolayshamotaylov/lab3aidataset`](https://www.kaggle.com/datasets/nikolayshamotaylov/lab3aidataset).
3. Оставить `QUICK = False`.
4. Перед разделом «5. Эксперименты» добавить и выполнить ячейку:

```python
import glob, os, shutil

os.makedirs(OUT, exist_ok=True)
for pattern in ["ckpt_r*.pt", "r[0-9]*.json"]:
    for path in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True):
        shutil.copy(path, OUT)
        print("скопирован", path)

missing = [r for r in [0] + RANKS
           if not (os.path.exists(f"{OUT}/ckpt_r{r}.pt") or os.path.exists(f"{OUT}/r{r}.json"))]
assert not missing, f"Нет файлов для r = {missing}, иначе эти модели будут обучаться заново"
```

5. Выполнить остальные ячейки. Раздел «4. Прогноз времени» можно пропустить.

Как ноутбук использует файлы:

- если есть `r{r}.json`, берутся готовые метрики и предсказания, модель не запускается;
- если есть только `ckpt_r{r}.pt`, загружаются веса, обучение пропускается и выполняется оценка на тесте.

Чтобы заново посчитать метрики по весам, уберите `"r[0-9]*.json"` из списка `pattern` (в чистой сессии).

### Локальный запуск

Нужны Python 3 и NVIDIA GPU с CUDA. Установите PyTorch под своё устройство ([pytorch.org](https://pytorch.org/get-started/locally/)), затем остальные зависимости:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install jupyter transformers peft datasets accelerate numpy pandas scikit-learn matplotlib seaborn
jupyter notebook lab3ai.ipynb
```

## Источники

- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [rus_news_classifier](https://huggingface.co/datasets/data-silence/rus_news_classifier)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [PEFT](https://huggingface.co/docs/peft)
- [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)
