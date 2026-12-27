# Отчёт / Report

Имя / Name: Nikolay Moiseenko  
Дата / Date: 2026-12-27  
Версия сдачи: тег `v1.2` (предыдущие точки `v1.0` — `0b1c9f9`, `v1.1` — `1815b2e` сохранены). Реальные ARM64-замеры в офлайн-контейнере сняты в GitHub Actions (`run 52142895578`, `v1.2-submission`).

## 1. Что сдано (`v1.2`)

| задача | статус | файл на test | баллы на test (ARM64) | время Neoverse-N2 (чистое / с запуском) | чистый ORT ARM64 |
|---|---|---|---|---|---|
| asd, вариант av | да (Light-ASD, W=25, QDQ S8S8 ring_exact, thr=0.11, ema=0.85) | asd_av.csv (12 фильмов) | 6.70 (6/7 PASS) | (микрозамер) | 46.84 мс/шаг лица |
| asd, вариант v | да (Light-ASD, W=12, FP32 ring_fast, thr=0.30, ema=0.55) | asd_v.csv (12 фильмов) | 6.82 (6/7 PASS) | (микрозамер) | 66.94 мс/шаг лица |
| age | да (age_v5_kd_a + age_v4_c, 2x mbv3s@128, z-score) | age.csv | 7.18 (5/5 PASS) | 5.82 / 6.17 мс/лицо (0.58x) | 5.56 мс/лицо |
| mood | да (2x mbv3s@128 FP32, z-score) | mood.csv | 5.70 (3/4 PASS) | 4.70 / 6.47 мс/лицо (0.47x) | 5.59 мс/лицо |
| gestures | да (модуль 1, Apache-2.0) | gestures.csv | 8.38 (3/3 PASS) | 10.23 / 12.84 мс/кадр (0.34x) | 10.56 мс/кадр |
| pose | да (модуль 2, YOLOX-nano + RTMPose-s QDQ S8S8) | pose.json | 7.69 ARM64 / 7.87 x86 (2/2 PASS) | 63.71 / 83.59 мс/кадр (1.06x) | 29.20 + 3.35x12.34 = 70.55 мс |
| notebook | да (модуль 3, OFL/MIT/Apache-2.0) | notebook.csv | 3.21 ARM64 / 3.30 x86 | 203.54 / 268.80 мс/лист (0.04x) | 27.90 мс/строка |
| teach | нет (код выхода 3) | нет | нет | нет | нет |
| lips | нет (код выхода 3) | нет | нет | нет | нет |

Суммарный балл по качеству без скорости и отчёта на ARM64 составляет `55.71` из `80` (`55.89` на x86): `asd` `20.32` из `30` (`0.4x6.70 + 0.6x6.82 = 6.77`), `age` `10.77` из `15`, `mood` `8.55` из `15`, два лучших модуля `gestures` и `pose` `16.07` из `20`. Все 12 ONNX-моделей весят `62.60 МБ` (против `78.43 МБ` в `v1.0`). Архив `solution.tar.gz` весит `372.9 MiB` (`390 991 884` байт), AGPL-3.0 зависимостей нет.

Динамика по версиям:

| версия | качество ARM64 (из 80) | `age` | `asd av` (ORT ARM64) | `asd v` (ORT ARM64) | `pose` (чистое ARM64) | `mood` (чистое ARM64) | архив |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1.0` | `53.93` | `5.19` (4/5) | `6.66` (`156.60 мс`) | `6.82` (`114.26 мс`) | `8.56` (`94.31 мс`) | `5.95` (`7.16 мс`) | `388 MiB` |
| `v1.1` | `53.23` | `5.56` (4/5) | `6.66` (`154.01 мс`) | `6.82` (`65.50 мс`) | `7.69` (`61.42 мс`) | `5.70` (`4.61 мс`) | `374.3 MiB` |
| `v1.2` | **`55.71`** | **`7.18` (5/5)** | **`6.70` (`46.84 мс`)** | **`6.82` (`66.94 мс`)** | **`7.69` (`63.71 мс`)** | **`5.70` (`4.70 мс`)** | **`372.9 MiB`** |

## 2. Замер в Docker на реальном ARM64 (`ubuntu-24.04-arm`)

Проверка запускалась через `.github/workflows/bench-arm64.yml` (`run 52142895578`) на сервере `aarch64`, 4 ядра, `Neoverse-N2` (с аппаратным `asimddp` / `SDOT`, как и `Cortex-A76` в Raspberry Pi 5). Образ `solution.tar.gz` из `v1.2-submission` работал офлайн с точными флагами `SUBMISSION.md`: `--network none --read-only --tmpfs /tmp:size=2g`, `--cpus 1 --memory 1g` для `age`, `mood`, `gestures` и `--cpus 2 --memory 2g` для `pose` и `notebook`.

Пустой запуск контейнера занял `3.92 с`. Невыполненные задачи `lips` и `teach` вернули код выхода `3`.

Оценка времени на Raspberry Pi 5 (при запасе `1.5x` к `Neoverse-N2`):
- `age` (`5.82 мс` net): около `8.7 мс` при лимите `10 мс` (барьер `20 мс`).
- `mood` (`4.70 мс` net): около `7.1 мс` при лимите `10 мс` (барьер `20 мс`).
- `gestures` (`10.23 мс` net): около `15.3 мс` при лимите `30 мс` (барьер `60 мс`).
- `pose` (`63.71 мс` net): около `95 мс` при лимите `60 мс` (уверенно ниже барьера `120 мс`).
- `notebook` (`203.54 мс` net): около `305 мс` при лимите `5 000 мс`.
- `asd av` (`46.84 мс` ORT): около `70 мс` (`0.32x RT` при `~222 мс`/шаг лица).
- `asd v` (`66.94 мс` ORT): около `100 мс` (`0.45x RT`).

Метрики `age`, `mood` и `gestures` внутри ARM64-контейнера совпали с локальными x86-прогонами до четвёртого знака.

## 3. Что изменилось в `v1.2` и разбор по задачам

### age (`7.18 / 10`, все 5/5 PASS)

В `chatty-23-age-distill-v5` обучили двух сильных учителей (`tf_efficientnetv2_s.in21k_ft_in1k` и `convnext_small.fb_in22k_ft_in1k` на `224x224`) строго на `HuggingFaceM4/FairFace train`, затем дистиллировали мягкие логиты в быстрый `mobilenetv3_small_100@128`. Лучшая пара без раздувания времени: `age_v5_kd_a.onnx` + `age_v4_c.onnx` (z-score, `5.56 мс` ORT ARM64). Без смещения она давала `6.08/10` (`child=0.8084`, `teen=0.4911`, `adult=0.9011`, `ba=0.7335`, `race_gap=0.0209`).

Затем в `chatty-32-age-honest-bias` подобрали мягкий `logit_bias = [0.25, -0.175, 0.0]` строго на внутренней 5k-выборке из `FairFace train` (`age/test` и `FairFace val` не использовались). На `test` (10 954 фото, подтверждено и на x86, и в ARM64-контейнере): `child=0.8585` (PASS, `6.34`), `teen=0.4115` (PASS, `6.15`), `adult=0.9062` (PASS, `6.35`), `balanced accuracy=0.7254` (PASS, `7.07`), `worst race gap=0.0203` (PASS, `9.96`). Разброс по всем 7 расам уложился в `0.7051..0.7465`. Для независимой пары `a+c` (без пересечения с `va_idx`) аналогичный сдвиг `child +0.35/+0.45` также даёт 5/5 PASS (`6.84`/`7.00`).

### asd (`av` и `v`, `20.32 / 30`)

В `chatty-22-asd-split-w20` проверили окна `W=12, 16, 20, 25` на всех 12 фильмах `data/asd/dev`: у `av` метрики росли монотонно (`mAP 0.8001 -> 0.8081 -> 0.8115 -> 0.8122`, `AUC 0.9048 -> 0.9103 -> 0.9126 -> 0.9142`, максимум `balanced accuracy` при `W=25` составил `0.8526` на `thr=0.11`). Для `v` все четыре окна дали ровно `0.6773 / 0.8453`.

В `chatty-30-qdq-asd-gest` статическая квантизация `QDQ S8S8` (калибровка на серых лицах из `data/mood/dev/`) сжала оба кольцевых энкодера `Light-ASD` с `2.19` до `0.61 МБ` с косинусной близостью `0.99948` (`exact`) и `0.99968` (`fast`). На ARM64 `Neoverse-N2` это ускорило `av W=25` с `154.01` до **`46.84 мс/шаг`** (`3.29x` быстрее `v1.1`).

Проверка на всех 12 фильмах `data/asd/test` (12 940 строк, 195 речевых отрезков):
- `av` (`W=25`, `asd_ring_exact_qdq.onnx` + `light_asd_av_head.onnx`, `thr=0.11`, `ema=0.85`, `6.70/10`, 6/7 PASS): `mAP=0.8346` (FAIL, было `0.8261`), `AUC=0.9124` (PASS, `6.99`), `balanced accuracy=0.8370` (PASS, `6.85`), `small faces=0.7153` (PASS, `6.51`), `start delay p90=0.20 s` (PASS, `10.00`), `stop delay p90=0.40 s` (PASS, `6.00`), `missed=0.0205` (PASS, `10.54`).
- `v` (`W=12`, `light_asd_vis_ring_fast.onnx` + `light_asd_v_head.onnx`, `thr=0.30`, `ema=0.55`, `6.82/10`, 6/7 PASS): `mAP=0.7095` (PASS, `9.35`), `AUC=0.8370` (PASS, `7.48`), `balanced accuracy=0.7245` (PASS, `6.18`), `small faces=0.5591` (FAIL), `start delay p90=0.40 s` (PASS, `8.67`), `stop delay p90=0.60 s` (PASS, `6.00`), `missed=0.0974` (PASS, `10.07`). Вариант `QDQ` для `v` провалил `stop delay` (`0.70 s` -> `5.95/10`), поэтому для `v` оставили FP32.

Проверка причинности и детерминизма (`scripts/test_asd_causality.py`):

```text
[V]  rows_pre=18 max_score_diff=0.000000 exact_speaking=True det=PASS
[AV] rows_pre=18 max_score_diff=0.000000 exact_speaking=True det=PASS
ALL CAUSALITY & DETERMINISM CHECKS PASSED!
```

### mood (`5.70 / 10`, 3/4 PASS)

Пара `mood_v9_cb.onnx` + `mood_v9_ka.onnx` (`12.19 МБ`, z-score, `bias=[0,0,0,0]`, `4.70 мс` net ARM64). На `test` (2 210 фото): `macro F1=0.6536` (PASS, `6.10`), `calm called sad or angry=0.2104` (FAIL), `worst race gap=0.0790` (PASS, `6.08`), `worst age group gap=0.0221` (PASS, `10.63`). Квантизация `QDQ S8S8` для MobileNetV3 (`age`, `mood`, `gestures`) в `chatty-30` ожидаемо сломала точность (`0.00`) и была отклонена.

### gestures (модуль 1, `8.38 / 10`, 3/3 PASS)

`mobilenetv3_large_100@160` FP32 (`16.85 МБ`, `10.23 мс` net ARM64). На `test` (1 500 фото): `macro F1=0.9610` (`9.48`), `palm stop F1=0.9866` (`9.66`), `false on no_gesture=0.0200` (`6.00`).

### pose (модуль 2, `7.69` ARM64 / `7.87` x86, 2/2 PASS)

`pose_det.onnx` (`YOLOX-nano@416` FP32, `3.66 МБ`) + `pose.onnx` (`RTMPose-s@256x192` QDQ S8S8, `7.67 МБ`, калибровка на `data/pose/dev/`). На `test` (197 фото): `AP=0.5749` (`8.50`) и `AP50=0.8020` (`6.88`) на ARM64 (`0.5772` / `0.8093` на x86).

### notebook (модуль 3, `3.21` ARM64 / `3.30` x86)

`Pure 1D-Conv CTC v4` (`5.33 МБ`, `203.54 мс/лист` net ARM64). На `test` (60 листов, 437 строк): `exact=0.9245` ARM64 (`0.9268` x86, FAIL), `wrong answers F1=0.9084` ARM64 (`0.9119` x86, PASS `6.42`).

### Не реализованы (код выхода 3)

- `teach` (`CORe50`): максимум `known_acc=0.256` при пороге `0.45`.
- `lips`: в зачёт идут только два лучших модуля (`gestures` `8.38` и `pose` `7.69`).

## 4. Лицензии

| компонент | лицензия | коммерческое использование |
|---|---|---|
| код решения (`chatty-cv-solution`) | MIT | да |
| `age`: `2x mobilenetv3_small_100` + `FairFace train` | Apache-2.0 / CC BY 4.0 | да, с атрибуцией |
| `mood`: `2x mbv3s@128` + `RAF-DB` + `AffectNet` + `FairFace` + `CREMA-D` | Apache-2.0 / CC BY 4.0 / ODbL-DbCL / non-commercial (`RAF-DB`, `AffectNet`) | для коммерческого продукта заменить `RAF-DB` и `AffectNet` |
| `gestures`: `mobilenetv3_large_100` + `HaGRIDv2 train` | Apache-2.0 / CC BY-SA 4.0-совм. | да, с атрибуцией и share-alike |
| `pose`: `YOLOX-nano` + `RTMPose-s QDQ` (`COCO`, `Body7`) | Apache-2.0 (веса), смешанные лицензии датасетов `Body7` | да, с атрибуцией; AGPL-3.0 в образе нет |
| `notebook`: `Pure 1D-Conv CTC` + Google Fonts + `MNIST train` + `notebook/dev` | MIT / SIL OFL / Apache-2.0 / CC BY-SA 3.0 | да, с атрибуцией |
| `asd`: `Light-ASD` (`pretrain_AVA_CVPR.model`) | MIT / CC BY 4.0 (AVA) | да, с учётом условий AVA |

## 5. Что ещё в очереди

- `chatty-24-mood-distill-v11` (GPU Kaggle, `QUEUED`): дистилляция двух учителей (`EffNetV2-S` + `ConvNeXt-S`) со штрафом за `calm -> sad/angry` в быстрый `mbv3s@128`, цель снизить `calm_to_neg` ниже `0.10` (`4/4 PASS`).

## 6. Ссылки и воспроизведение

- Репозиторий: https://github.com/Exesnik/chatty-cv-solution (теги: `v1.0` — `0b1c9f9`, `v1.1` — `1815b2e`, `v1.2` — текущий)
- Релиз `v1.2` со сдачей (`solution.tar.gz` `372.9 MiB` и `test_outputs.zip`): https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.2-submission
- Релиз `v1.2` с 12 ONNX-моделями (`62.60 MB`): https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.2-models
- Сборка `linux/arm64` `v1.2`: `.github/workflows/build-arm64.yml` (`run 52142510276`)
- Реальный ARM64-бенчмарк в Docker `v1.2`: `.github/workflows/bench-arm64.yml` (`run 52142895578`)
- Локальная машина: Windows, Ryzen 7 3700X (без CUDA, Docker и физического Raspberry Pi 5); обучение, квантизация и 12-фильмовые прогоны `asd` выполнены в Google Colab (T4) и Kaggle (T4 / CPU).
