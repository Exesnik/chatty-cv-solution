# Chatty CV Test — Edge Computer Vision Solution (Raspberry Pi 5)

Открытый репозиторий с решением тестового задания инженера компьютерного зрения для настольного робота-собеседника Chatty (CrazyBots).

- Целевая платформа: `linux/arm64`, Raspberry Pi 5, полностью офлайн (`--network none --read-only --tmpfs /tmp:size=2g`).
- Дедлайн сдачи: 15 января 2027.
- Актуальный релиз сдачи: [`v1.1-submission`](https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.1-submission) (`solution.tar.gz` `374.3 MiB`, `test_outputs.zip`).
- Веса ONNX: [`v1.1-models`](https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.1-models) (11 файлов, `64.18 МБ`).
- Базовый релиз `v1.0` (сохранён без изменений): тег `v1.0` (`0b1c9f9`), [`v1.0-submission`](https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.0-submission).

## Состав решения `v1.1` (реальные замеры ARM64 `Neoverse-N2`, Docker `run 51990757858`)

| тип | задача | модель | размер | качество на test (ARM64) | время ARM64 (чистое) |
|---|---|---|---:|---|---|
| обязательно | `asd` (`av`) | `light_asd_av.onnx` (`Light-ASD`, `W=16`, `cf=1.0`, `ema=0.85`) | 4.11 МБ | `6.66/10` (6/7 PASS) | `154.01 мс/шаг` (ORT) |
| обязательно | `asd` (`v`) | `light_asd_vis_ring_fast.onnx` + `light_asd_v_head.onnx` (`W=12`, кольцевой кэш) | 2.19 МБ | `6.82/10` (6/7 PASS) | `65.50 мс/шаг` (ORT, `-43%`) |
| обязательно | `age` | `age_v10s.onnx` + `age_v4_c.onnx` (`2x mbv3s@128` z-score) | 12.18 МБ | `5.56/10` (4/5 PASS) | `5.82 мс/лицо` (`0.58x`) |
| обязательно | `mood` | `mood_v9_cb.onnx` + `mood_v9_ka.onnx` (`2x mbv3s@128` z-score) | 12.19 МБ | `5.70/10` (3/4 PASS) | `4.61 мс/лицо` (`0.46x`) |
| модуль 1 | `gestures` | `gestures.onnx` (`mbv3l@160`, Apache-2.0) | 16.85 МБ | `8.38/10` (3/3 PASS) | `10.05 мс/кадр` (`0.34x`) |
| модуль 2 | `pose` | `pose_det.onnx` (`YOLOX-nano@416`) + `pose.onnx` (`RTMPose-s QDQ S8S8`, Apache-2.0) | 11.33 МБ | `7.69` ARM64 / `7.87` x86 (2/2 PASS) | `61.42 мс/кадр` (`1.02x`) |
| модуль 3 | `notebook` | `notebook_crnn.onnx` (Pure 1D-Conv CTC v4 `64x384`) | 5.33 МБ | `3.21` ARM64 / `3.30` x86 | `200.60 мс/лист` (`0.04x`) |
| не сдаётся | `teach`, `lips` | не реализованы | — | код выхода `3` | — |

В образе нет AGPL-3.0 зависимостей. Подробный разбор метрик, скорости и лицензий лежит в [`results.md`](results.md), полный список датасетов и сторонних весов (включая калибровку INT8 на `data/pose/dev/`) в [`TRAINING.md`](TRAINING.md).

## Структура репозитория

```text
chatty-cv-solution/
├── README.md                  # Описание решения, состав моделей, воспроизведение
├── LICENSE                    # Лицензия MIT на код решения
├── results.md                 # Итоговый отчёт с ARM64-замерами и метриками tools/metrics.py
├── TRAINING.md                # Полный реестр датасетов и готовых весов
├── docker/
│   ├── Dockerfile             # linux/arm64 CPU-only образ (ONNX Runtime)
│   └── requirements.txt       # Зафиксированные зависимости контейнера
├── solution/
│   ├── run                    # Точка входа /solution/run <task> /in /out/<file> [--variant av|v]
│   ├── common.py              # Детерминизм, ONNX-сессии, IO
│   ├── models/                # *_config.json (.onnx лежат в Release v1.1-models)
│   └── tasks/                 # age, mood, asd (включая ring cache), gestures, notebook, pose
├── notebooks/                 # Ноутбуки обучения для Google Colab / Kaggle
├── scripts/                   # Генераторы ноутбуков, локальная оценка, тест причинности ASD
└── .github/workflows/
    ├── build-arm64.yml        # Нативная сборка linux/arm64 образа на ubuntu-24.04-arm
    ├── bench-arm64.yml        # Офлайн-бенчмарк в Docker с лимитами SUBMISSION.md
    └── bench-v11-arm64.yml    # Сравнительный микробенчмарк кандидатов v1.1 на Neoverse-N2
```

## Как воспроизвести

```bash
# Скачать веса v1.1-models в solution/models/ и собрать linux/arm64 образ
gh release download v1.1-models --repo Exesnik/chatty-cv-solution --dir solution/models --pattern "*.onnx" --clobber
docker buildx build --platform linux/arm64 -f docker/Dockerfile -t chatty-cv-solution:latest --load .
docker save chatty-cv-solution:latest | gzip > solution.tar.gz

# Проверка причинности и детерминизма ASD
python scripts/test_asd_causality.py

# Проверка официальным скриптом задания
python tools/check_submission.py solution.tar.gz
```
