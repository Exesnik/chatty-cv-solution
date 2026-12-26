# Chatty CV Test — Edge Computer Vision Solution (Raspberry Pi 5)

Открытый репозиторий с решением тестового задания **инженера компьютерного зрения** для настольного робота-собеседника **Chatty (CrazyBots)**.

> **Целевая платформа:** `linux/arm64`, **Raspberry Pi 5**, запуск **полностью офлайн** (`--network none`, `--read-only`, `--tmpfs /tmp:size=2g`).  
> **Дедлайн сдачи:** 15 января 2027.  
> **Итоговый артефакт:** контейнерный образ `solution.tar.gz` (`chatty-cv-solution:latest`, ≤ 3 ГБ), веса ONNX в GitHub Release [`v1.0-models`](https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.0-models), ответы на `test`, отчёт [`results.md`](results.md) и список данных/весов [`TRAINING.md`](TRAINING.md).

---

## Архитектура финального решения (CPU-only ONNX Runtime, FP32)

| Тип | Задача | Модель (в `solution/models/`) | Размер | Ключевое |
|---|---|---|---:|---|
| **Обязательно** | `asd` (`av` — звук+видео) | `light_asd_av.onnx` (`Light-ASD`, `pretrain_AVA_CVPR`, `W=16`, `cf=1.0`) | 4.11 МБ | Строго причинное окно `≤ t` (проверка склейкой: `0.000000`) |
| **Обязательно** | `asd` (`v` — только видео) | `light_asd_v.onnx` (`Light-ASD`, `pretrain_AVA_CVPR`, `W=12`, `cf=1.0`) | 2.19 МБ | Строго причинное окно `≤ t` (без GRU, `0.000000`) |
| **Обязательно** | `age` | `age.onnx` (`mobilenetv3_small_100@128`, Apache-2.0) | 6.09 МБ | `1.14 мс` ORT (~`3.4 мс` Pi 5), `5.19/10` (4/5 PASS), bias `[0,0,0]` |
| **Обязательно** | `mood` | `mood_v9_ca.onnx` + `mood_v9_cb.onnx` + `mood_v9_kb.onnx` (`3× mbv3s@128 z-score`, bias `[0,0,0,0]`) | 18.30 МБ | **`5.95/10` (3/4 PASS)**, `7.3 мс` e2e (100% RGB!) |
| **Модуль** | `gestures` | `gestures.onnx` (`mobilenetv3_large_100@160`, Apache-2.0) | 16.85 МБ | `3.74 мс` ORT (~`11 мс` Pi 5), **`8.38/10` (3/3 PASS)** |
| **Модуль** | `pose` | `pose_det.onnx` (`YOLOX-nano@416`) + `pose.onnx` (`RTMPose-s@256×192`, Apache-2.0) | 25.56 МБ | **`8.56/10` (2/2 PASS)**, `72.0 мс/кадр` e2e 2t Ryzen (**2.25× быстрее** `yolo11s`, **без AGPL-3.0!**) |
| **Модуль** | `notebook` | `notebook_crnn.onnx` (Pure 1D-Conv CTC v4 `64×384`, Apache-2.0/MIT/OFL) | 5.33 МБ | `258 мс/лист` (лимит `5000 мс`), **`exact=0.9268, wrong F1=0.9119` (`3.30/10`)** |
| — | `teach`, `lips` | не реализованы | — | Корректный выход с кодом **`3`** |

Суммарный размер 10 финальных `.onnx` моделей — **78.43 МБ** (весь образ `solution.tar.gz` много меньше лимита `3 ГБ`, **ноль AGPL-3.0 зависимостей**).  
Полный честный перечень наборов данных и сторонних весов — в [`TRAINING.md`](TRAINING.md).  
Итоговые метрики `tools/metrics.py`, анализ скорости на Pi 5 и разбор ошибок — в [`results.md`](results.md).

---

## Статус выполнения

- [x] Разбор ТЗ, метрик, лицензий и ограничений Raspberry Pi 5
- [x] Быстрые FP32 модели `age` (`1.14 мс`), `mood` (`4.73 мс`), `gestures` (`3.74 мс`), `asd` (`W=16/12, cf=1.0`)
- [x] Проверка строгой причинности и детерминизма `asd` (`av` и `v`): `max_score_diff = 0.000000`
- [x] Модули `gestures` (`8.38/10`, 3/3 PASS), `notebook` (`178 мс/лист`) и `pose` (`7.66/10`, 2/2 PASS)
- [x] Честная документация [`TRAINING.md`](TRAINING.md) и отчёт [`results.md`](results.md)
- [x] Публикация весов в GitHub Release `v1.0-models` и нативная сборка `linux/arm64` образа в GitHub Actions (`build-arm64.yml`)

---

## Структура репозитория

```text
chatty-cv-solution/
├── README.md                  # Описание решения, состав моделей, воспроизведение
├── LICENSE                    # Лицензия MIT на код решения
├── results.md                 # Итоговый отчёт с метриками tools/metrics.py и разбором ошибок
├── TRAINING.md                # Полный реестр датасетов и готовых весов
├── docker/
│   ├── Dockerfile             # linux/arm64 CPU-only образ (ONNX Runtime)
│   └── requirements.txt       # Зафиксированные зависимости контейнера
├── solution/
│   ├── run                    # Точка входа /solution/run <task> /in /out/<file> [--variant av|v]
│   ├── common.py              # Детерминизм, ONNX-сессии, IO
│   ├── models/                # *_config.json (сами .onnx подтягиваются из Release v1.0-models)
│   └── tasks/                 # Реализации: age, mood, asd, gestures, notebook, pose (teach -> exit 3)
├── notebooks/                 # Ноутбуки обучения для Google Colab / Kaggle
├── scripts/                   # Генераторы ноутбуков, локальная оценка eval_local.py, тест причинности
└── .github/workflows/
    └── build-arm64.yml        # Нативная сборка linux/arm64 образа на ubuntu-24.04-arm
```

## Как воспроизвести

```bash
# Сборка образа linux/arm64 (после скачивания .onnx из Release v1.0-models в solution/models/)
docker buildx build --platform linux/arm64 -f docker/Dockerfile -t chatty-cv-solution:latest --load .
docker save chatty-cv-solution:latest | gzip > solution.tar.gz

# Полная проверка официальным скриптом задания
python tools/check_submission.py solution.tar.gz

# Проверка причинности и детерминизма ASD
python scripts/test_asd_causality.py
```
