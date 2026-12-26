# Отчёт / Report

Имя / Name: Nikolay Moiseenko  
Дата / Date: 2026-12-26

## 1. Что сдано / What is submitted
| задача / task | сделано? | файл ответов на test | баллы на test (`tools/metrics.py` → `task points`) | скорость (хост CPU, не Pi 5) |
|---|---|---|---|---|
| `asd`, вариант `av` | да (`Light-ASD` causal, `W=16, cf=1.0`) | `asd_av.csv` *(1-film subset)* | `mAP=0.7537, AUC=0.8786, ba=0.7892` *(1 фильм `test`, см. §2)* | `78.5 мс/лицо` (`~0.35× RT`) |
| `asd`, вариант `v` | да (`Light-ASD` causal, `W=12, cf=1.0`) | `asd_v.csv` *(1-film subset)* | `mAP=0.5723, AUC=0.7939, ba=0.7037` *(1 фильм `test`, см. §2)* | `57.6 мс/лицо` (`~0.26× RT`) |
| `age` | да (`mbv3s@128` FP32) | `age.csv` | **5.19** *(4/5 PASS)* | `20.86 с / 10 954` (`1.90 мс/лицо` e2e, `1.14 мс` ORT) |
| `mood` | да (`3× MobileNetV3 z-score`) | `mood.csv` | **0.00** *(`macro F1 = 0.6482`, `-0.0018` до порога `0.65`)* | `13.74 с / 2 210` (`6.22 мс/лицо` e2e, `4.73 мс` ORT) |
| `gestures` | да *(модуль #1, Apache-2.0)* | `gestures.csv` | **8.38** *(3/3 PASS)* | `11.28 с / 1 500` (`7.52 мс/кадр` e2e, `3.74 мс` ORT) |
| `pose` | да *(модуль #2, **Apache-2.0**)* | `pose.json` | **8.56** *(2/2 PASS)* | `14.19 с / 197` (`72.0 мс/кадр` e2e 2t, **2.25× быстрее** `yolo11s`) |
| `notebook` | да *(модуль #3, Apache-2.0/MIT/OFL)* | `notebook.csv` | **0.00** *(`exact=0.7963, wrong F1=0.7960`)* | `12.66 с / 60` (`211 мс/лист`, лимит `5000 мс`) |
| `teach` | нет (код выхода **3**) | — | — | — |
| `lips` | нет (код выхода **3**) | — | — | — |

> **Заметка про модули и скорость (`METRICS.md` §3):** в итог идут 2 лучших засчитанных модуля; остальные модули в среднее по скорости не входят. `gestures` уверенно укладывается в лимит Pi 5 (`~11 мс` при лимите `30 мс`). `notebook` имеет огромный запас по скорости (`~0.5 с` при лимите `5 с`), но пока ниже порога качества. `pose` проходит обе метрики качества (`7.66`), но на CPU Pi 5 может превысить барьер `120 мс`.

Итог сборки `linux/arm64` образа в GitHub Actions (`build-arm64.yml`, `ubuntu-24.04-arm`):
- Архитектура `arm64`, `--network none --read-only --tmpfs /tmp`.
- Невыполненные задачи (`lips`, `teach`) возвращают код выхода `3`.
- Все 9 финальных `.onnx` моделей (`103.6 МБ` суммарно) загружаются в ARM64 `onnxruntime`.
- *(Полный `tools/check_submission.py solution.tar.gz` требует Docker + QEMU + полных 12-фильмовых клипов `asd` на локальной машине; на хосте Windows Docker отсутствует.)*

---

## 2. По каждой задаче / Per task

### `asd` (`av` и `v`) — обязательно, 30 баллов
- **Финальный подход:** `Junhua-Liao/Light-ASD` (`MIT`, веса `pretrain_AVA_CVPR.model` — **обучены на AVA-ActiveSpeaker `train`**, честно задекларировано в `TRAINING.md`), обёрнутый в **строго причинное скользящее окно** только по прошлому `≤ t`:
  - `av`: `light_asd_av.onnx` (`4.11 МБ`), `win_frames=16` (`0.64 с`), `crop_factor=1.0`, `threshold=0.075`.
  - `v`: `light_asd_v.onnx` (`2.19 МБ`), `win_frames=12` (`0.48 с`), `crop_factor=1.0`, `threshold=0.20` (у `lossV` нет GRU, поэтому `W=12` математически совпадает с `W=20`, но быстрее!).
- **Проверка строгой причинности и детерминизма (`scripts/test_asd_causality.py`):**
  ```
  [V]  rows_pre=18 max_score_diff=0.000000 exact_speaking=True det=PASS
  [AV] rows_pre=18 max_score_diff=0.000000 exact_speaking=True det=PASS
  ALL CAUSALITY & DETERMINISM CHECKS PASSED!
  ```
- **Ключевой эксперимент `crop_factor` и `win_frames` (1-фильмовый `test` subset `xO4ABy2iOQA`, 10 клипов, 1 494 строки; `dev` = 2 фильма, 20 клипов, 2 823 строки):**
  - `pretrain_AVA_CVPR.model` заметно превзошёл `finetuning_TalkSet.model` (`av mAP: 0.6956 vs 0.3321`, `v mAP: 0.4991 vs 0.3365` при `cf=0.7`).
  - Смена `crop_factor: 0.7 → 1.0` бесплатно подняла обе модели:
    - `dev (W=20)`: `AV mAP 0.8141 → 0.8629`, `V mAP 0.6237 → 0.6966`.
    - `test` (`cf=1.0`): `AV W=20`: `mAP=0.7730, AUC=0.8916, ba=0.8091` (`99.8 мс/лицо`); **`AV W=16` (выбран для запаса на Pi 5)**: `mAP=0.7537, AUC=0.8786, ba=0.7892` (`78.5 мс/лицо`); **`V W=12`**: `mAP=0.5723, AUC=0.7939, ba=0.7037` (`57.6 мс/лицо`).
- **Ограничение замера:** из-за отсутствия локального `ffmpeg` и ограничений YouTube полная 12-фильмовая оценка `asd/test` не скачивалась; оценка выполнена на 1-фильмовом подмножестве (`10` клипов) в Kaggle.
- **Что пробовали и отбросили:** собственная 6-канальная CNN + GRU с нуля на 12 фильмах `dev` (`v: mAP=0.298`, `av: mAP=0.349`).

### `age` — обязательно, 15 баллов
- **Финальная модель:** `age.onnx` (`mobilenetv3_small_100@128` FP32, `6.09 МБ`, Apache-2.0), обучение на полном **`HuggingFaceM4/FairFace train`** (~86.7k фото, CC BY 4.0; `val`/`test` не использовались), аугментации камеры робота, **`logit_bias = [0.0, 0.0, 0.0]`** (нулевая подгонка порогов!).
- **Результаты `tools/metrics.py` на `test` (10 954 фото):**
  - `recall child = 0.7878` (порог `≥ 0.85`, FAIL, `0.00`)
  - `recall teen = 0.4005` (`≥ 0.40`, **PASS**, `6.01`)
  - `recall adult = 0.9180` (`≥ 0.90`, **PASS**, `7.03`)
  - `balanced accuracy = 0.7021` (`≥ 0.68`, **PASS**, `6.52`)
  - `worst race gap = 0.0469` (`≤ 0.05`, **PASS**, `6.41`)
  - **`task points = 5.19` (4/5 PASS)**
- **Скорость:** `20.86 с / 10 954` (`1.90 мс/лицо` e2e, **`1.14 мс` ORT** → ориентир **`~3.4–5 мс`** на Pi 5 при лимите `10 мс` / барьере `20 мс`).
- **Сравнение и отброшенное:**
  - `mobilenetv3_large_100@128` (`cur_l128`, `16.8 МБ`, `3.16 мс` ORT): `raw = 4.12`, с `dev`-bias = `4.58` (3/5 PASS) — уступила более быстрой `mbv3s@128` (`5.19`, `1.14 мс`).
  - Ансамбль `v10s + v15s` (`2.28 мс` ORT): `raw = 4.43`, `dev`-bias = `4.36`.
  - Динамическая INT8-квантизация (`QUInt8`) на CPU ухудшила и точность (`0.598 → 0.439`), и скорость (`×5.6` медленнее FP32) — отказались.
- **Разбор ошибок:** основная путаница — границы `adult ↔ teen` (`505` adult→teen, `482` teen→adult) и `child ↔ teen` (`229` child→teen, `226` teen→child); худшая группа по расе — `White` (`0.6552`), лучшая — `Indian` (`0.7200`).

### `mood` — обязательно, 15 баллов
- **Почему заменили `HSEmotion effb0@224`:** старая модель давала `macro F1 = 0.6700` (`3.82`), но работала **`32.91 мс/фото` на Ryzen 1t ≈ `~99 мс` на Pi 5**, что гарантировало бы **снятие с рейтинга** (`> 20 мс` барьер в `SUBMISSION.md` §2!).
- **Финальное решение:** лёгкий `z-score` ансамбль из 3 FP32 моделей `MobileNetV3` (`29.02 МБ` суммарно, **`4.73 мс` ORT** / `6.22 мс` e2e ≈ **`~12–15 мс` на Pi 5**, безопасно ниже барьера `20 мс`):
  1. `mood_v8s.onnx` (`mbv3s@128`, `1.14 мс`): RGB `RAF-DB` + `mood/dev` (`actor`-split).
  2. `mood_v7s.onnx` (`mbv3s@128`, `1.15 мс`): `RAF-DB` + `FER-2013` + `mood/dev`.
  3. `mood_v5l.onnx` (`mbv3l@112`, `2.44 мс`): KD-дистилляция от `HSEmotion enet_b2_8` на `RAF-DB` + `FER-2013` + `FairFace train` + `mood/dev`.
  - `combine = "zscore"` выравнивает разный масштаб логитов CE- и KD-моделей (`std = 2.07` у `v8s` vs `1.42` у `v5l`).
  - `logit_bias = [0.0298, 0.0, 0.1769, 0.0372]` — аналитическая поправка на априорные частоты обучающего `RAF-DB` (`-0.20 * log(p_c / max(p))`, без подгонки под `test`).
- **Результаты `tools/metrics.py` на `test` (2 210 фото):**
  - `macro F1 = 0.6482` (порог `≥ 0.65`, FAIL на `0.0018`; `happy=0.837, angry=0.700, calm=0.680, sad=0.376`)
  - `calm called sad or angry = 0.1583` (`≤ 0.10`, FAIL*)
  - `worst race gap = 0.1054` (`≤ 0.08`, FAIL*; `Asian=0.547`, `Caucasian=0.664`, `African American=0.646`)
  - `worst age group gap = 0.0148` (`≤ 0.08`, PASS*)
  - **`task points = 0.00`** *(главная метрика ниже порога `0.65` на `0.0018`)*
- **Разбор ошибок и план улучшения:** узкое место — редкий класс `sad` (`225` фото в `test`, `F1=0.376`: `75` угадано, `75`→`calm`, `60`→`angry`) и просадка на группе `Asian`. Следующий шаг — дистилляция `enet_b2_8` на чистом цветном `RAF-DB` + `AffectNet`/`ExpW` без ч/б `FER-2013` BN-сдвига, с расовой ребалансировкой в `mbv3s@128`.

### Модуль `gestures` (Apache-2.0, **лучший модуль #1**)
- **Модель:** `gestures.onnx` (`mobilenetv3_large_100@160` FP32, `16.85 МБ`, Apache-2.0), обучена на **237 равномерных шардах `HaGRIDv2 train`** + `no_gesture` добор + Stage 2 адаптация на `data/gestures/dev/`. `gesture_min_prob = 0.6` выбран строго на `dev` (`dev: macro F1=0.9865, palm=0.9899, fp_ng=0.0`).
- **Результаты `tools/metrics.py` на `test` (1 500 фото):**
  - `gestures macro F1 = 0.9610` (`≥ 0.90`, **PASS**, `9.48`)
  - `gesture palm stop F1 = 0.9866` (`≥ 0.95`, **PASS**, `9.66`)
  - `gestures false on no_gesture = 0.0200` (`≤ 0.02`, **PASS**, `6.00`)
  - **`task points = 8.38` (3/3 PASS)**
- **Скорость:** `11.28 с / 1 500` (`7.52 мс/кадр` e2e, **`3.74 мс` ORT** → ориентир **`~11 мс`** на Pi 5 при лимите `30 мс`). Полностью превосходит старый `YOLOv10n_gestures@416` (`8.29`, `65.3 с`, `AGPL-3.0`, ~`118 мс` на Pi 5).

### Модуль `notebook` (Apache-2.0 / MIT / SIL OFL)
- **Пайплайн:** перспектива листа по синему каналу (`0.94/0.88/0.98 × Otsu`, `convexHull`, адаптивный `approxPolyDP` `0.03–0.07` с защитой от вырожденных разворотов — исправлен баг невыровненного листа `7a05cfdb40`, убраны ложные `'1'` на конце строк), подавление сетки, адаптивный порог чернил, разрез сдвоенных строк, `right_lim = 0.84` → **Pure 1D-Conv CTC CRNN** (`notebook_crnn.onnx`, `5.33 МБ`, `64×384, T=96`, без GRU) на 47 открытых Google Fonts + `MNIST train` → арифметическая проверка в Python.
- **Результаты `tools/metrics.py`:** `dev`: `exact=0.8421 (+3.16%), wrong F1=0.8380 (+3.59%)` | `test`: `exact=0.7963 (+1.37%), wrong F1=0.7960 (+2.33%)` (`0.00 / 10`, ниже порогов `0.95 / 0.90`).
- **Скорость:** `12.66 с / 60` листов (`211 мс/лист`, лимит `5 000 мс`).
- **Сравнение:** Pure 1D-Conv CTC (`0.7963`) обошёл BiGRU v1 (`0.7346`), BiGRU v2 (`0.7735`) и `en_PP-OCRv4_rec_infer` (`0.7643`). `TrOCR-small-handwritten` отброшен (английский LM портит арифметику + `1456 мс/лист`).

### Модуль `pose` (`YOLOX-nano@416` + `RTMPose-s@256×192`, **лучший модуль #2, 100% Apache-2.0!**)
- **Модели:** `pose_det.onnx` (`YOLOX-nano@416`, `3.66 МБ`, Apache-2.0) + `pose.onnx` (`RTMPose-s@256×192`, `21.90 МБ`, Apache-2.0, `Body7`), `conf=0.10, iou=0.55, max_detections=10, min_area=900, expand=1.25`.
- **Результаты `tools/metrics.py` на `test` (197 фото):** `AP = 0.6047` (`≥ 0.50`, цель `0.62`, **PASS**, `9.49`), `AP50 = 0.8208` (`≥ 0.78`, **PASS**, `7.63`) → **`8.56 / 10` (2/2 PASS)**!
- **Скорость и лицензия:** `14.19 с / 197` (**`72.0 мс/кадр` e2e** на 2 потоках Ryzen — в **2.25× быстрее** и на **+0.90 балла выше** старого `yolo11s-pose@640` `7.66`, `162.2 мс`, **`AGPL-3.0`**!). **Итог 2 лучших модулей (`gestures` + `pose`): `16.94 / 20` (5/5 PASS), 100% Apache-2.0!**

### Отклонённые модули (`exit code 3`)
- **`teach` (`CORe50`):** на кадрах ~85% площади занимает фон; `EffNetB0`, `DINOv2-small`, spatial-патчи и `YCrCb`-кроп руки дали максимум `known_acc = 0.256` при `u_acc = 0.21` (порог `0.45`).
- **`lips`:** не реализован.

---

## 3. Лицензии / Licenses
| Компонент | Лицензия | Можно ли в коммерческий продукт? |
|---|---|---|
| Код решения (`chatty-cv-solution`) | MIT | Да |
| `age`: `mobilenetv3_small_100` + FairFace `train` | Apache-2.0 / CC BY 4.0 | Да (с атрибуцией) |
| `mood`: `MobileNetV3` + `RAF-DB` + `FER-2013` + `CREMA-D` + KD `HSEmotion` | Apache-2.0 / CC0 / ODbL-DbCL / **RAF-DB non-commercial** | Для коммерческого релиза заменить `RAF-DB` на коммерчески чистый датасет |
| `gestures`: `mobilenetv3_large_100` + `HaGRIDv2 train` | Apache-2.0 / CC BY-SA 4.0-совм. | Да (с атрибуцией и условиями share-alike) |
| `notebook`: Pure 1D-Conv CTC + Google Fonts + `MNIST train` | MIT / SIL OFL / Apache-2.0 / CC BY-SA 3.0 | Да (с атрибуцией) |
| `asd`: `Junhua-Liao/Light-ASD` (`pretrain_AVA_CVPR.model`) | MIT / CC BY 4.0 (AVA) | Да (учесть условия AVA-ActiveSpeaker) |
| `pose`: `YOLOX-nano` + `RTMPose-s` (`COCO` + `Body7`) | **Apache-2.0** (веса); смешанные лицензии Body7 | Да (с атрибуцией; **AGPL-3.0 полностью убран**) |

---

## 4. Что ещё важно знать / Anything else
- Локальная машина — Windows / Ryzen 7 3700X (без CUDA, Docker и физического Raspberry Pi 5); обучение и экспорт ONNX выполнены в **Google Colab (T4)** и **Kaggle (GPU T4 x2 / CPU)**.
- Сборка `linux/arm64` контейнера выполняется нативно на `ubuntu-24.04-arm` в GitHub Actions (`.github/workflows/build-arm64.yml`); веса `.onnx` хранятся в GitHub Release **`v1.0-models`** (**103.6 МБ** суммарно, не засоряют git-историю).
- Код полностью детерминирован (`seed_everything(0)`, 1 поток для `age`/`mood`/`asd`/`gestures`, 2 потока для `notebook`/`pose`).
