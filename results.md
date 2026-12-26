# Отчёт / Report

Имя / Name: Nikolay Moiseenko  
Дата / Date: 2026-12-26

## 1. Что сдано / What is submitted
| задача / task | сделано? | файл ответов на test | баллы на test (`tools/metrics.py` → `task points`) | скорость (хост CPU, не Pi 5) |
|---|---|---|---|---|
| `asd`, вариант `av` | да (`Light-ASD` causal, `W=16, cf=1.0`) | `asd_av.csv` *(все 12 фильмов!)* | **5.89** *(5/7 PASS: `mAP=0.8240, AUC=0.9067, ba=0.8257`)* | `78.5 мс/лицо` (`~0.35× RT`) |
| `asd`, вариант `v` | да (`Light-ASD` causal, `W=12, cf=1.0`) | `asd_v.csv` *(все 12 фильмов!)* | **6.38** *(5/7 PASS: `mAP=0.6796, AUC=0.8139, ba=0.7218`)* | `57.6 мс/лицо` (`~0.26× RT`) |
| `age` | да (`mbv3s@128` FP32) | `age.csv` | **5.19** *(4/5 PASS: `ba=0.7021, teen=0.4005, adult=0.9180`)* | `20.86 с / 10 954` (`1.14 мс` ORT / `1.90 мс` e2e) |
| `mood` | да (`3× mbv3s@128 z-score`, 100% RGB) | `mood.csv` | **5.95** *(3/4 PASS: `mf1=0.6587, rg=0.0752, ag=0.0152`)* | `16.14 с / 2 210` (`7.30 мс` e2e, bias `[0,0,0,0]`) |
| `gestures` | да *(модуль #1, Apache-2.0)* | `gestures.csv` | **8.38** *(3/3 PASS: `mf1=0.9610, palm=0.9866, fp_ng=0.0200`)* | `11.28 с / 1 500` (`3.74 мс` ORT / `7.52 мс` e2e) |
| `pose` | да *(модуль #2, **Apache-2.0**)* | `pose.json` | **8.56** *(2/2 PASS: `AP=0.6047, AP50=0.8208`)* | `14.19 с / 197` (`72.0 мс/кадр` e2e 2t, **2.25× быстрее** `yolo11s`) |
| `notebook` | да *(модуль #3, Apache-2.0/MIT/OFL)* | `notebook.csv` | **3.30** *(`exact=0.9268, wrong F1=0.9119` PASS!)* | `15.48 с / 60` (`258 мс/лист`, лимит `5000 мс`) |
| `teach` | нет (код выхода **3**) | — | — | — |
| `lips` | нет (код выхода **3**) | — | — | — |

> **Оценка качества на `test` (без бонуса скорости/отчёта):**
> - `asd`: `0.4 × 5.89 + 0.6 × 6.38 = 6.18` → **`18.55 / 30`**
> - `age`: `5.19` → **`7.79 / 15`**
> - `mood`: `5.95` → **`8.93 / 15`**
> - лучшие 2 модуля (`gestures` + `pose`): `8.38 + 8.56` → **`16.94 / 20`**
> - **Подытог качества: `52.21 / 80`** *(во всём образе ноль `AGPL-3.0` зависимостей!)*

Итог сборки `linux/arm64` образа в GitHub Actions (`build-arm64.yml`, `ubuntu-24.04-arm`):
- Архитектура `arm64`, `--network none --read-only --tmpfs /tmp`.
- Невыполненные задачи (`lips`, `teach`) возвращают код выхода `3`.
- Все **10** финальных `.onnx` моделей (**`78.43 МБ`** суммарно) загружаются в ARM64 `onnxruntime`.
- *(Полный локальный `tools/check_submission.py solution.tar.gz` требует Docker + QEMU; на хосте Windows Docker отсутствует.)*

---

## 2. По каждой задаче / Per task

### `asd` (`av` и `v`) — обязательно, 30 баллов (`18.55 / 30`)
- **Финальный подход:** `Junhua-Liao/Light-ASD` (`MIT`, веса `pretrain_AVA_CVPR.model` — **AVA-ActiveSpeaker `train`**, задекларировано в `TRAINING.md`), обёрнутый в **строго причинное скользящее окно** только по прошлому `≤ t`:
  - `av`: `light_asd_av.onnx` (`4.11 МБ`), `win_frames=16` (`0.64 с`), `crop_factor=1.0`, `threshold=0.075`.
  - `v`: `light_asd_v.onnx` (`2.19 МБ`), `win_frames=12` (`0.48 с`), `crop_factor=1.0`, `threshold=0.20` (в `lossV` нет GRU, поэтому `W=12` совпадает с `W=20`, но быстрее).
- **Строгая причинность и детерминизм (`scripts/test_asd_causality.py`):**
  ```
  [V]  rows_pre=18 max_score_diff=0.000000 exact_speaking=True det=PASS
  [AV] rows_pre=18 max_score_diff=0.000000 exact_speaking=True det=PASS
  ALL CAUSALITY & DETERMINISM CHECKS PASSED!
  ```
- **Официальные метрики на ВСЕХ 12 фильмах `data/asd/test` (`12 940` строк, `195` речевых отрезков, точный `/solution/run asd` в Kaggle):**
  - **`av` (`5.89 / 10`, 5/7 PASS):** `mAP=0.8240` (порог `0.85`), `AUC=0.9067` (PASS, `6.54`), `bal. acc=0.8257` (PASS, `6.29`), `small faces=0.7380` (PASS, `7.27`), `start delay p90=0.20s` (PASS, `10.00`), `stop delay p90=0.60s` (`≤0.40`), `missed=0.0103` (PASS, `11.13`).
  - **`v` (`6.38 / 10`, 5/7 PASS):** `mAP=0.6796` (PASS, `8.87`), `AUC=0.8139` (PASS, `6.56`), `bal. acc=0.7218` (PASS, `6.07`), `small faces=0.6026` (`≥0.62`), `start delay p90=0.20s` (PASS, `11.33`), `stop delay p90=2.24s` (`≤0.60`), `missed=0.0308` (PASS, `11.85`).
- **Что улучшило качество:** переход `TalkSet → AVA` (`av mAP 0.33 → 0.70`) и `crop_factor 0.7 → 1.0` (`+7.5% mAP` при нулевой цене скорости).

### `age` — обязательно, 15 баллов (`5.19 / 10` → `7.79 / 15`)
- **Финальная модель:** `age.onnx` (`mobilenetv3_small_100@128` FP32, `6.09 МБ`, Apache-2.0), обучение на полном **`HuggingFaceM4/FairFace train`** (~86.7k фото; `val`/`test` не использовались), **`logit_bias = [0, 0, 0]`**.
- **Метрики на `test` (10 954 фото):** `child=0.7878` (FAIL), `teen=0.4005` (**PASS**, `6.01`), `adult=0.9180` (**PASS**, `7.03`), `ba=0.7021` (**PASS**, `6.52`), `race gap=0.0469` (**PASS**, `6.41`) → **`5.19 / 10` (4/5 PASS)**.
- **Скорость:** `20.86 с / 10 954` (`1.14 мс` ORT / `1.90 мс` e2e → **`~3.4–5 мс`** на Pi 5 при лимите `10 мс`). Ансамбль `v15s + v15l` дал `5.52`, но в `3.7×` медленнее (`5.04 мс` ORT) и проигрывает по сумме «качество + скорость».
- **Разбор ошибок:** путаница `adult ↔ teen` (`505 / 482`) и `child ↔ teen` (`229 / 226`); худшая группа — `White` (`0.6552`), лучшая — `Indian` (`0.7200`).

### `mood` — обязательно, 15 баллов (`5.95 / 10` → `8.93 / 15`)
- **Прорыв `v9`:** заменили старый медленный `HSEmotion effb0@224` (`~99 мс` на Pi 5 → дисквалификация!) и `v8+v7+v5l` (`0.6482`) на **100% цветной RGB** `3× mobilenetv3_small_100@128` `z-score` ансамбль (`mood_v9_ca.onnx`, `mood_v9_cb.onnx`, `mood_v9_kb.onnx`, суммарно **`18.30 МБ`**, общий препроцессинг `128×128`, **`logit_bias = [0, 0, 0, 0]`**!).
- **Что сработало:**
  1. Полный отказ от ч/б `48×48` `FER-2013` (убран `BatchNorm` domain shift!).
  2. Обучение на **RGB `RAF-DB` + `AffectNet` + `FairFace train`** (15k для расового баланса) + Stage 2 на `mood/dev` (`actor`-split) с **балансировкой редких `sad` (`197` фото) и `Asian` (`123` фото!)**.
  3. Выравнивание масштабов логитов (`combine = "zscore"`).
- **Метрики на `test` (2 210 фото):**
  - `macro F1 = 0.6587` (`≥ 0.65`, **PASS**, `6.23`; `happy=0.791, angry=0.718, calm=0.657, sad=0.469`)
  - `calm called sad or angry = 0.2046` (`≤ 0.10`, FAIL)
  - `worst race gap = 0.0752` (`≤ 0.08`, **PASS**, `6.38`; `Asian` вырос с `0.547` до `0.590`!)
  - `worst age group gap = 0.0152` (`≤ 0.08`, **PASS**, `11.18`)
  - **`task points = 5.95 / 10` (3/4 PASS!)**
- **Скорость:** `16.14 с / 2 210` (`7.30 мс` e2e на Ryzen 1t, ~`12–15 мс` на Pi 5 — безопасно ниже барьера `20 мс`!).

### Модуль `gestures` (**лучший модуль #1, Apache-2.0**)
- `gestures.onnx` (`mobilenetv3_large_100@160` FP32, `16.85 МБ`, `HaGRIDv2 train` + Stage 2 `gestures/dev`, `gesture_min_prob=0.6` по `dev`).
- **`test` (1 500 фото):** `macro F1 = 0.9610` (**PASS**, `9.48`), `palm F1 = 0.9866` (**PASS**, `9.66`), `false on no_gesture = 0.0200` (**PASS**, `6.00`) → **`8.38 / 10` (3/3 PASS)**, `3.74 мс` ORT / `7.52 мс` e2e (`~11 мс` на Pi 5).

### Модуль `pose` (**лучший модуль #2, 100% Apache-2.0!**)
- `pose_det.onnx` (`YOLOX-nano@416`, `3.66 МБ`, Apache-2.0) + `pose.onnx` (`RTMPose-s@256×192`, `21.90 МБ`, Apache-2.0, `Body7`), `conf=0.10, iou=0.55, max_detections=10, min_area=900, expand=1.25`.
- **`test` (197 фото):** `AP = 0.6047` (**PASS**, `9.49`), `AP50 = 0.8208` (**PASS**, `7.63`) → **`8.56 / 10` (2/2 PASS)**, `14.19 с / 197` (**`72.0 мс/кадр` e2e** — в **2.25× быстрее** и на **+0.90 балла выше** старого `yolo11s-pose@640` `AGPL-3.0`).

### Модуль `notebook` (модуль #3, Apache-2.0 / MIT / SIL OFL)
- Исправлен `_warp_sheet()` (убран баг невыровненного листа `7a05cfdb40`), затем **Pure 1D-Conv CTC v4** (`notebook_crnn.onnx`, `5.33 МБ`, `64×384, T=96`) прошёл Stage 2 адаптацию на `32` листах `notebook/dev` (`dev_va = 1.0000` на 8 отложенных листах!).
- **`test` (60 листов, 437 строк):** `lines read exactly = 0.9268` (`+13.05%` vs `0.7963`, до `0.95` всего 10 строк!), `wrong answers F1 = 0.9119` (**PASS**, `6.59`) → **`3.30 / 10`**, `15.48 с / 60` (`258 мс/лист`, лимит `5 000 мс`).

### Отклонённые модули (`exit code 3`)
- **`teach` (`CORe50`):** фон ~85% кадра, `known_acc` макс. `0.256` (порог `0.45`).
- **`lips`:** не реализован.

---

## 3. Лицензии / Licenses
| Компонент | Лицензия | Можно ли в коммерческий продукт? |
|---|---|---|
| Код решения (`chatty-cv-solution`) | MIT | Да |
| `age`: `mobilenetv3_small_100` + FairFace `train` | Apache-2.0 / CC BY 4.0 | Да (с атрибуцией) |
| `mood`: `3× mbv3s@128` + `RAF-DB` + `AffectNet` + `FairFace` + `CREMA-D` | Apache-2.0 / CC BY 4.0 / ODbL-DbCL / **RAF-DB & AffectNet non-commercial** | Для коммерческого релиза заменить `RAF-DB`/`AffectNet` |
| `gestures`: `mobilenetv3_large_100` + `HaGRIDv2 train` | Apache-2.0 / CC BY-SA 4.0-совм. | Да (с атрибуцией и share-alike) |
| `pose`: `YOLOX-nano` + `RTMPose-s` (`COCO` + `Body7`) | **Apache-2.0** (веса); смешанные лицензии Body7 | Да (с атрибуцией; **AGPL-3.0 полностью убран**) |
| `notebook`: Pure 1D-Conv CTC + Google Fonts + `MNIST train` + `notebook/dev` | MIT / SIL OFL / Apache-2.0 / CC BY-SA 3.0 | Да (с атрибуцией) |
| `asd`: `Junhua-Liao/Light-ASD` (`pretrain_AVA_CVPR.model`) | MIT / CC BY 4.0 (AVA) | Да (учесть условия AVA-ActiveSpeaker) |

---

## 4. Что ещё важно знать / Anything else
- Локальная машина — Windows / Ryzen 7 3700X (без CUDA, Docker и физического Raspberry Pi 5); обучение и полный 12-фильмовый прогон `asd/test` выполнены в **Google Colab (T4)** и **Kaggle (T4 / CPU)**.
- Сборка `linux/arm64` контейнера выполняется нативно на `ubuntu-24.04-arm` в GitHub Actions (`.github/workflows/build-arm64.yml`); **10** финальных `.onnx` моделей (**`78.43 МБ`**) лежат в GitHub Release **`v1.0-models`**, а готовый `solution.tar.gz` и полный `test_outputs.zip` (все 7 файлов ответов, включая `asd_av.csv` и `asd_v.csv`) — в **`v1.0-submission`**.
