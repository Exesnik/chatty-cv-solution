# Отчёт / Report

Имя / Name: Nikolay Moiseenko  
Дата / Date: 2026-12-25 *(обновляется по завершении финальной проверки `Light-ASD` и `solution.tar.gz`)*

## 1. Что сдано / What is submitted
| задача / task | сделано? | файл ответов на test | баллы на test (строка `task points` в выводе metrics.py) |
|---|---|---|---|
| asd, вариант av | да (`Light-ASD` causal) | asd_av.csv | *(оценка `09_light_asd_eval` в процессе)* |
| asd, вариант v | да (`Light-ASD` causal) | asd_v.csv | *(оценка `09_light_asd_eval` в процессе)* |
| age | да | age.csv | **4.51** *(3/5 PASS: `ba=0.7251`, `teen=0.4767`, `gap=0.0316`)* |
| mood | да | mood.csv | **3.82** *(2/4 PASS: `macro_F1=0.6700`, `age_gap=0.0458`)* |
| gestures | да *(модуль #1)* | gestures.csv | **8.29** *(3/3 PASS: `macro_F1=0.9624`, `palm=0.9832`, `fp_ng=0.0200`)* |
| pose | да *(модуль #2)* | pose.json | **7.66** *(2/2 PASS: `AP=0.5508`, `AP50=0.8207`)* |
| notebook | нет (код выхода 3) | — | — |
| teach | нет (код выхода 3) | — | — |
| lips | нет (код выхода 3) | — | — |

Итог `tools/check_submission.py` на test (вставьте последние строки вывода / paste the last lines):
```
(будет заполнено после финального прогона solution.tar.gz)
```

## 2. По каждой задаче / Per task

### asd (`av` и `v`)
- **Финальный подход:** `Junhua-Liao/Light-ASD` (`MIT License`, `4.11 МБ` `av` / `2.19 МБ` `v` в ONNX FP32), обёрнутый в **строго причинное скользящее окно `W=20` кадров (0.8 с, только прошлое `≤ t`)** — берётся только последний таймстеп `[-1]`. Для ONNX-совместимости `MaxPool3d` в `audio_encoder` заменён на математически эквивалентный `MaxPool2d`.
- **Локальная скорость (1 поток CPU, Ryzen 7 3700X):** `v` — `106 мс/лицо` (`~0.48×` реального времени при 4.5 лицах/с), `av` — `109 мс/лицо` (`~0.49×`).
- **Что пробовали и отбросили (v1 baseline):** собственная лёгкая 6-канальная CNN + GRU с нуля на 12 фильмах `dev` (0.64 МБ) — работала быстро и причинно, но на `test` дала только `v: mAP=0.298, AUC=0.514, bal_acc=0.529` и `av: mAP=0.349, AUC=0.602, bal_acc=0.578` из-за малого объёма обучения.

### age
- **Подход:** `mobilenetv3_large_100` (FP32 ONNX, `16.03 МБ`, `128×128`), обучение на полном **`HuggingFaceM4/FairFace train`** (~86.7k фото, CC BY 4.0; `val`/`test` не использовались) с симуляцией малого лица камеры робота (`24–120 px`, размытие, шум, JPEG) и мягким взвешиванием классов; `logit_bias = [1.0, 0.7, 0.0]` откалиброван на `dev`.
- **Результаты на `test`:** `bal. acc = 0.7251` (PASS), `recall teen = 0.4767` (PASS), `worst race gap = 0.0316` (PASS), `recall child = 0.8154`, `recall adult = 0.8832` → **`4.51`**.
- **Что пробовали и не сработало:**
  - `mobilenetv3_small_100` на одном `data/age/dev/` (4.8k фото) → FP32 `bal_acc = 0.5984`.
  - **Динамическая INT8-квантизация (`quantize_dynamic QUInt8`)** уронила `bal_acc` с `0.5984` до `0.4391` и замедлила инференс в `5.6×` (`115.3 с` вместо `20.4 с`!) — полностью отказались от неё в пользу FP32.
- **Разбор ошибок:** основная часть ошибок — граница `teen` vs `adult` (`791` adult → teen, `390` teen → adult) и `child` vs `teen` (`233` child → teen) при малых лицах (`< 40 px`). Дальнейшее улучшение — ord-regression / `160px` `EfficientNet-B0` + температурная калибровка по группам.

### mood
- **Подход:** `HSEmotion enet_b0_8_best_afew.pt` (`tf_efficientnet_b0`, `Apache-2.0`, AffectNet, `224×224`, FP32 ONNX `15.35 МБ`), перенос `state_dict` в свежий `timm` (фикс `conv_s2d`), инициализация 4-классовой головы из 8-классовых весов AffectNet (`calm←Neutral`, `happy←Happiness`, `sad←Sadness`, `angry←mean(Anger, Disgust)`), дообучение на `data/mood/dev/` с разбиением строго по `actor` и взвешиванием редкого `sad`.
- **Результаты на `test`:** `macro F1 = 0.6700` (PASS, `happy=0.834, angry=0.719, calm=0.710, sad=0.416`), `age group gap = 0.0458` (PASS), `calm→sad/angry = 0.1737`, `race gap = 0.1326` → **`3.82`**.
- **Что пробовали и не сработало:**
  - `mobilenetv3_small_100` (v1) → `macro F1 = 0.5518` (FP32) / `0.2510` (INT8).
  - `timm tf_efficientnet_b0` без FER pretrain (v2) → `macro F1 = 0.5415`, `sad F1 = 0.157`.
  - Уменьшение входа `HSEmotion` до `160×160` (`macro F1 = 0.5177`) и `128×128` (`0.4452`) резко уронило точность, так как модель предобучена строго на `224×224`.
- **Узкое место:** скорость `224×224` на 1 потоке CPU (`~31.8 мс/фото` на Ryzen; лимит Pi 5 `10 мс/фото`) и переобучение на `dev` (`dev F1=0.91` vs `test F1=0.67`). Следующий шаг — дистилляция в `MobileNetV3-Small @ 128px` на `AffectNet`/`FER` + балансировка по расам.

### Модули: `gestures` и `pose` *(2 лучших из 5)*
- **`gestures` (`YOLOv10n_gestures@416`, `8.83 МБ`, `conf=0.86`):** `macro F1 = 0.9624` (PASS), `palm F1 = 0.9832` (PASS), `false on no_gesture = 0.0200` (PASS) → **`8.29` (3/3 PASS)**.
  - *Сравнение:* `640px` (`thr=0.83`) дал `macro F1 = 0.9744, palm = 0.9899, fp_ng = 0.0333` (`6.75`), но в `2.6×` медленнее. Обучение `mobilenetv3_small_100` на `dev` (800 фото) дало только `0.576`.
- **`pose` (`yolo11s-pose@640`, `38.15 МБ`, `conf=0.02, iou=0.65`):** `AP = 0.5508` (PASS), `AP50 = 0.8207` (PASS) → **`7.66` (2/2 PASS)**.
  - *Инсайт:* на `416px` снижение `conf_threshold` `0.20 → 0.02` и `iou=0.65` бесплатно подняло `AP` с `0.4859` до `0.5102` и `AP50` с `0.7253` до `0.7747`.
- **Отклонённый модуль `teach` (`CORe50`):** на снимках ~85% площади занимает фон, а предмет в руке мал и сбоку. Проверяем глобальный `EffNetB0`, `DINOv2-small`, spatial-патчи и `YCrCb`-кроп руки (максимум `raw=0.486`, `known_acc=0.256` при `u_acc=0.21`), поэтому в сдачу идут `gestures` + `pose` (**`15.95 / 20`**, 5/5 PASS).

## 3. Лицензии / Licenses
| Компонент | Лицензия | Можно ли в коммерческий продукт? |
|---|---|---|
| Код решения (`chatty-cv-solution`) | MIT | Да |
| `age`: `mobilenetv3_large_100` + FairFace `train` | Apache-2.0 / CC BY 4.0 | Да (с атрибуцией) |
| `mood`: `HSEmotion enet_b0_8_best_afew.pt` + CREMA-D | Apache-2.0 / ODbL-DbCL | Да (с атрибуцией; проверить условия AffectNet) |
| `asd`: `Junhua-Liao/Light-ASD` | MIT | Да (проверить условия TalkSet/AVA при коммерческом релизе) |
| `pose`: `Ultralytics yolo11s-pose.pt` | **AGPL-3.0** | **Ограничение:** требует открытия кода при распространении либо покупки коммерческой лицензии Ultralytics *(для продакшена альтернатива — Apache-2.0 `RTMPose`)* |
| `gestures`: `hukenovs/hagrid YOLOv10n_gestures.pt` | HaGRID (CC BY-SA 4.0-совм.) / AGPL-3.0 | **Ограничение:** требует атрибуции / share-alike и учёта лицензии YOLOv10 *(для продакшена переобучить Apache-2.0 архитектуру)* |

## 4. Что ещё важно знать / Anything else
- Локальная машина — Windows / Ryzen 7 3700X / AMD RX 7800 XT (без CUDA и без физического Raspberry Pi 5); обучение и экспорт выполнялись в **Google Colab (T4)** и **Kaggle (GPU T4 x2 / CPU)**.
- Финальный образ `linux/arm64` собирается **нативно** на раннере `ubuntu-24.04-arm` в GitHub Actions (`build-arm64.yml`); суммарный вес всех 6 финальных `.onnx` моделей — **~84.5 МБ** (весь образ существенно ниже лимита `3 ГБ`).
